// v5's softmax: S5's SETTLED lever, carried forward, with two things added that are not softmax levers.
//
// v4 shipped six softmax arms because the softmax was its subject. It is not v5's subject, and re-opening it
// here would put a softmax arm and a tile arm in one binary — the exact failure `flash_v4.cu`'s header warns
// about, where a difference between two configurations no longer names one mechanism (INV-3, EV-53, EV-61).
// So v5 carries **one** exponential: `ex2.approx.ftz.f32` with log2(e) folded into the host-side score scale,
// which is v4's `kDefaultArm = kFastExp2`, the arm the human decision gate registered. That is what makes v5's
// baseline configuration bitwise v4 rather than bitwise v3.
//
// Two additions, neither of which is a change to the arithmetic:
//
// 1. **`MaskMode` is a compile-time parameter of the FUNCTION**, not of the kernel. The three specialisations
//    are reached by a CTA-uniform runtime switch in the kernel body, so the fully-unrolled element loop is
//    never predicated and no kernel instantiation is added. `None` emits no comparison and no select at all —
//    which is the point, since v4 evaluated `key >= Nkv || (causal && key > qi[h])` on every element of every
//    block including the interior ones where nothing can be masked.
//
// 2. **`nts_lim` bounds the element loop at runtime**, for the per-warp diagonal n-tile skip. It is `NT_S` for
//    every policy except `TieredNarrow`, so the loop is compile-time-countable and stays unrolled; the cost to
//    the other policies is `NT_S` integer comparisons per key block against roughly 600 instructions of real
//    work. Expressed as an early `break` inside `#pragma unroll` rather than as a dynamic loop bound
//    deliberately: a dynamic bound would defeat the unrolling that keeps `sacc` and `oacc` register-resident
//    (E-8, E-13), and whether ptxas actually keeps the unroll is measured by `profile/s6/regcheck_v5.py` rather
//    than assumed.
//
// 3. **The identity-rescale skip is a RUNTIME bool.** In v4 it was a template parameter, because there it
//    distinguished two arms. Here it distinguishes nothing about the shipped kernel; it exists because S5
//    measured it at −0.17 % and recorded, in its handoff, that "at higher occupancy, or with the branch hoisted
//    out of the PV loop, it could turn positive — it is the cheapest experiment in the repo to re-run", and
//    raising occupancy is exactly what this session does. As a runtime bool it costs zero instantiations, so
//    re-running S5's cheapest experiment is free. EV-89 is the warning attached to it: once the exponential is
//    ONE instruction, ptxas if-converts the guard to a predicate, a predicated instruction issues regardless of
//    its guard, and the saving does not exist dynamically even though the predicate is false just as often.
#pragma once

#include <cmath>

namespace fa5090_v7 {

// Which predicates the element loop applies. The value set is exhaustive over the three cases a key block can
// be in, and it crosses no Python boundary — the kernel's `causal_policy` selector does, and it is separate.
//
// Note that `causal` does NOT appear in the softmax's signature any more. It cannot: `Full` means "tail AND
// causal" and is only ever selected when the launch is causal, `Tail` means "tail only", and `None` means
// neither. The mode fully determines the predicate, which is what lets the loop be specialised on it.
enum class MaskMode : int {
    None = 0,   // interior: every key in the block is live for every row in the tile. No predicate.
    Tail = 1,   // ragged tail only: `key >= Nkv`. Selected for a non-causal launch's last block, and for a
                // causal launch's blocks that are strictly below the diagonal but overhang Nkv.
    Full = 2,   // tail AND causal. The diagonal block under the tiered policies.
    // v4's expression verbatim: `key >= Nkv || (causal && key > qi[h])`, with `causal` a RUNTIME bool. One
    // specialisation covers every block of every launch, which is the point — see below.
    Runtime = 3,
};

// ---------------------------------------------------------------------------------------------------
// Why `Runtime` exists, and it is a measured correction rather than a design flourish.
//
// The first version of v5 had only the three static modes and selected among them with a CTA-uniform runtime
// switch per key block. It is correct, it is bitwise v4, and it was **13 % slower than v4 at the primary config
// and 23 % slower at D=64** (0/8 paired alternations won). `cuobjdump` gave the reason: v5's t64x64/D=128 body
// was **3,200** SASS instructions against v4's fast_exp2 at **1,408**, a 2.27x explosion — three copies of the
// hottest loop, and the compiler duplicated the pack and PV work that follows the switch into each branch.
//
// So the interior fast path costs three copies of the element loop, and `profile/s6/prereg.json` P6 predicts its
// saving at under 2 %. A lever whose code-size cost is larger than its instruction saving is a lever that has to
// be OPTIONAL, and the way to make it optional without paying for it is to decide at compile time whether the
// kernel has it at all. `Runtime` is the mode a kernel built WITHOUT the tiered mask uses: one specialisation,
// v4's exact expression, v4's code size.
//
// The general lesson, which is this session's sharpest so far: making an axis a runtime argument does not make it
// free. It makes it free of INSTANTIATIONS, and it charges the difference to code size in every instantiation —
// including the ones that never take the branch.
// ---------------------------------------------------------------------------------------------------

// `ex2.approx.ftz.f32` — ONE `MUFU.EX2` and nothing else. v4's, verbatim, including the reasons.
//
// Written as inline PTX rather than reached through `exp2f` or `--use_fast_math` because a compiler flag is a
// translation-unit property: it would change every configuration at once, including the one whose whole job is
// to be bitwise v4. `.ftz` is explicit here rather than a side effect of a global flag.
//
// Two spec-guaranteed edge cases the masking path depends on: `ex2.approx.ftz.f32(-inf) = +0.0`, so a masked key
// contributes exactly nothing and a fully-masked block is bitwise-neutral; and `ex2.approx.ftz.f32(0) = 1.0`
// exactly, so the identity-rescale shortcut below is bitwise-neutral too. Both are asserted on device in
// `tests/gpu/test_v5.py` rather than trusted.
__device__ __forceinline__ float ex2_approx_ftz(float x) {
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

// The online softmax over one warp's `BR/WARPS × BC` score tile.
//
// `sacc` arrives holding raw QK^T dot products and leaves holding probabilities; the C-fragment layout is
// untouched, because PV reads it back as A-fragments without a shuffle. `m`, `l` and `oacc` are this lane's two
// rows of running state, updated in place. NT_S and NT_O are deduced from the accumulators, so a retile cannot
// silently pass the wrong extent — which matters far more in v5 than it did in v4, because NT_S now varies
// across the built configurations.
//
// Everything the block mutates is passed BY REFERENCE and nothing is returned: the online softmax *is* the
// mutation of the running state plus the in-place rewrite of `sacc`. Returning it by value would copy
// (NT_S + NT_O) * 4 floats of accumulator per key block — the state E-8/E-13 keeps in registers precisely so it
// is never copied.
struct Softmax {
    // Scores are carried in log2 domain, because this exponential is base 2 and the host folds log2(e) into the
    // score scale. Every exponential takes a DIFFERENCE of like-scaled quantities and the final 1/l is a ratio,
    // so the base cancels and nothing else in the kernel needs to know.
    static constexpr bool kLog2Domain = true;

    template <MaskMode M, bool NARROW, int NT_S, int NT_O>
    static __device__ __forceinline__ void apply(float (&sacc)[NT_S][4], float (&oacc)[NT_O][4],
                                                 float (&m)[2], float (&l)[2], const int (&qi)[2],
                                                 float scale, int k0, int col_pair, int Nkv, bool causal,
                                                 int nts_lim, bool skip_identity_rescale) {
        // ---- scale, mask, row-max ---------------------------------------------------------------
        // An mma tile cannot `break` out of the ragged tail, so keys past Nkv are masked explicitly and the
        // causal diagonal is masked per element. What `MaskMode` changes is only WHICH of those two predicates
        // is emitted; the arithmetic on a live element is identical in all three.
        float tmax[2] = {-INFINITY, -INFINITY};
        #pragma unroll
        for (int t = 0; t < NT_S; t++) {
            // The per-warp diagonal n-tile skip. Guarded by `if constexpr` so a kernel built WITHOUT the narrow
            // lever emits no comparison at all: with `NARROW` false the bound is `NT_S`, the test is
            // compile-time false, and the loop is exactly v4's.
            if constexpr (NARROW) { if (t >= nts_lim) break; }
            #pragma unroll
            for (int h = 0; h < 2; h++) {
                #pragma unroll
                for (int e = 0; e < 2; e++) {
                    const int key = k0 + t * 8 + col_pair + e;
                    float s = sacc[t][h * 2 + e] * scale;
                    if constexpr (M == MaskMode::Runtime) {
                        // v4's expression verbatim, `causal` a runtime bool. One specialisation, one copy.
                        if (key >= Nkv || (causal && key > qi[h])) s = -INFINITY;
                    } else if constexpr (M == MaskMode::Full) {
                        if (key >= Nkv || key > qi[h]) s = -INFINITY;
                    } else if constexpr (M == MaskMode::Tail) {
                        if (key >= Nkv) s = -INFINITY;
                    }
                    sacc[t][h * 2 + e] = s;
                    tmax[h] = fmaxf(tmax[h], s);
                }
            }
        }
        // A C-fragment row is held by exactly one lane quad, so a row-wise reduction is two shuffles.
        #pragma unroll
        for (int off = 1; off < 4; off <<= 1) {
            tmax[0] = fmaxf(tmax[0], __shfl_xor_sync(0xffffffffu, tmax[0], off));
            tmax[1] = fmaxf(tmax[1], __shfl_xor_sync(0xffffffffu, tmax[1], off));
        }

        // ---- running max, correction factor -----------------------------------------------------
        float corr[2], m_eff[2];
        bool identity = true;
        #pragma unroll
        for (int h = 0; h < 2; h++) {
            const float m_new = fmaxf(m[h], tmax[h]);
            // If an entire tile is masked while m is still -inf, exp(-inf - -inf) would be NaN. A finite
            // *effective* max makes both exponentials evaluate to exactly 0 — so l and the accumulators stay 0 —
            // while the stored running max remains -inf for the next block. A finite mask sentinel instead of
            // -inf would be wrong: exp(s - s) = 1 would give a masked key weight 1.
            //
            // Unlike v4, this is REACHABLE in v5: a `TieredNarrow` warp whose every n-tile is masked, and a
            // `SplitKv` partial whose key range contains no live key for these rows, both arrive here with
            // tmax = -inf. v4's comment said "in practice unreachable"; that is no longer true, and the branch
            // is the same one.
            m_eff[h] = (m_new == -INFINITY) ? 0.f : m_new;
            // The identity test is `m[h] == m_eff[h]`, NOT `m_new == m[h]`, and the difference is the
            // fully-masked tile. When `m_new` is -inf the effective max is forced to 0, and the correction
            // factor must then be exp(-inf - 0) = ZERO, not one. `m_new == m[h]` is true in that case
            // (-inf == -inf) and would wrongly take the shortcut; `m[h] == m_eff[h]` is false (-inf != 0) and
            // correctly does not. Comparing against `m_eff` also makes the test exactly "is the exponent zero",
            // which is the real precondition.
            const bool id_h = (m[h] == m_eff[h]);
            identity &= id_h;
            // exp2(0) == 1.0f exactly, so substituting the literal is bitwise-neutral — which is what lets this
            // be a runtime flag whose two settings are gated by `torch.equal` rather than by tolerance.
            corr[h] = (skip_identity_rescale && id_h) ? 1.0f : ex2_approx_ftz(m[h] - m_eff[h]);
            m[h] = m_new;
        }

        // ---- exponentiate, row-sum --------------------------------------------------------------
        float psum[2] = {0.f, 0.f};
        #pragma unroll
        for (int t = 0; t < NT_S; t++) {
            if (t >= nts_lim) break;
            #pragma unroll
            for (int h = 0; h < 2; h++) {
                #pragma unroll
                for (int e = 0; e < 2; e++) {
                    const float p = ex2_approx_ftz(sacc[t][h * 2 + e] - m_eff[h]);
                    sacc[t][h * 2 + e] = p;
                    psum[h] += p;
                }
            }
        }
        #pragma unroll
        for (int off = 1; off < 4; off <<= 1) {
            psum[0] += __shfl_xor_sync(0xffffffffu, psum[0], off);
            psum[1] += __shfl_xor_sync(0xffffffffu, psum[1], off);
        }
        // Left as `l * corr + psum` even when `corr` is the literal 1.0f: `fmaf(l, 1.0f, psum)` and `l + psum`
        // give the same bits, but keeping ONE expression keeps the two settings of the skip flag provably
        // identical instead of merely arguably so.
        #pragma unroll
        for (int h = 0; h < 2; h++) l[h] = l[h] * corr[h] + psum[h];

        // ---- rescale the running output accumulators onto the new max ---------------------------
        // Warp-uniform, not per-lane: a lane holds two rows with independent `corr`, so a per-lane branch would
        // diverge — and a divergent branch containing a barrier is what `synccheck` exists to catch (AGENTS.md
        // names it). `__any_sync` collapses it to one decision per warp; the cost is one `VOTE` against the
        // 4*NT_O `FMUL`s it can skip. Note the vote is only taken when the flag is on, so the flag's `false`
        // setting costs nothing at all.
        if (skip_identity_rescale && !__any_sync(0xffffffffu, !identity)) return;
        #pragma unroll
        for (int t = 0; t < NT_O; t++) {
            oacc[t][0] *= corr[0];
            oacc[t][1] *= corr[0];
            oacc[t][2] *= corr[1];
            oacc[t][3] *= corr[1];
        }
    }
};

}  // namespace fa5090_v7
