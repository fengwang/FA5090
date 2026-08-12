// v4's ONE lever (INV-3): the online softmax, lifted out of the kernel body so that the arms E-17 asks
// for are values of a template parameter rather than six successive edits to one function.
//
// `PreciseSoftmax` is what S4 shipped, MOVED here — every float op in the same order, the same `expf`,
// the same `fmaxf`, the same `-INFINITY` guard, the same comments. That distinction is the whole point of
// this file: it is the in-binary control arm, and the gate on the claim is bitwise equality with v3 over
// the whole envelope (`tests/gpu/test_v4.py`). A control that is only "the same algorithm, rewritten"
// cannot carry an attribution — if it disagrees with v3 by one ULP, every later arm's delta is measured
// against a baseline that already moved, and the session's headline number would be the sum of two
// changes. So: a move, proven bitwise, before any arithmetic is touched (EV-53, EV-61).
//
// Why a policy struct rather than a plain function: arm 4 (overlap the exponential with the next mma)
// has to interleave with the PV loop, so the kernel needs a *type* it can ask questions of, not a call
// it makes once. Arms 1, 2, 3 and 5 fit `apply(...)` as it stands.
//
// Everything the block mutates is passed BY REFERENCE and nothing is returned: the online softmax *is*
// the mutation of the running state (`m`, `l`, `oacc`) plus the in-place rewrite of `sacc` from scores to
// probabilities. Returning it by value would copy (NT_S + NT_O) * 4 floats of register-resident
// accumulator per key block — the state E-8/E-13 keeps in registers precisely so it is never copied.
#pragma once

#include <cmath>

namespace fa5090 {

// Which exponential / rescale strategy an instantiation uses. This crosses the Python boundary as v4's
// arm selector (`arm_ids()` in flash_v4.cu), so the VALUES are part of the interface: renumbering must
// fail a test rather than silently profile a different arm than the one named.
enum class SoftmaxKind {
    Precise = 0,       // S4's `expf`, verbatim. The control arm; bitwise equal to v3.
    FastExp2 = 1,      // `ex2.approx.ftz.f32`, with log2(e) folded into the score scale on the host.
    DeferRescale = 2,  // skip the `oacc` rescale on blocks where the running max did not move. EXACT.
    Combined = 3,      // arms 1 and 2 together — the candidate for `kDefaultArm`.
    Overlap = 4,       // arm 3, with the `oacc` rescale issued INSIDE the PV mma loop. See the note below.
    AblateExp = 5,     // exponential replaced by a cheap stand-in. NOT a correct kernel; it measures the
                       // ceiling on what any exp optimisation can win, which is the number that decides
                       // whether arms 1-4 were worth it.
};

// ---------------------------------------------------------------------------------------------------
// A structural finding about arm 4, recorded here because it contradicts the framing the session
// inherited and it is load-bearing for how the arm is built.
//
// The contract asks for "overlap `exp2` with the next `mma`" (E-17). **Within a key block, against the PV
// mma, that is impossible** — and not for a scheduling reason, for a data-dependency reason: PV's A
// operand *is* the exponentiated score tile. `pf[s]` is a bit-for-bit relabeling of `sacc[2s]`/`sacc[2s+1]`
// AFTER the exponential has rewritten them from scores to probabilities, and the innermost PV loop needs
// every `pf[s]` on its first output tile. There is no ordering of one block's work in which an
// exponential issues under a PV mma that does not consume it.
//
// What CAN move under the PV mma is the **accumulator rescale**. `oacc[t] *= corr` only has to precede the
// first mma that accumulates into `oacc[t]`, so the NT_O*4 multiplies can be split across the PV loop's
// NT_O/2 iterations — eight multiplies issued between every eight `HMMA`s instead of sixty-four issued in
// a block before the loop starts. Each accumulator's own operation order is unchanged, and different
// accumulators are independent, so this reordering is **bitwise-neutral**: arm 4 must be bitwise equal to
// arm 3, which is a far stronger gate than the tolerance one it would otherwise get.
//
// Overlapping the exponential itself therefore needs cross-BLOCK software pipelining (block kb+1's scores
// exponentiated under block kb's PV mma), which costs a second `sacc` at 186 registers/thread already, or
// warp specialisation — which is S6's occupancy lever, not this session's (INV-3). Recorded as a bound on
// the lever rather than attempted: docs/session_6/design.md D-c.
// ---------------------------------------------------------------------------------------------------

// ---------------------------------------------------------------------------------------------------
// The two primitives the arms are built from.
// ---------------------------------------------------------------------------------------------------

// `ex2.approx.ftz.f32` — ONE `MUFU.EX2` and nothing else.
//
// Written as inline PTX rather than reached through `exp2f` or `--use_fast_math`, for three reasons.
// (1) Precision: nvcc lowers precise `expf(x)` to SIX instructions — `FFMA.SAT`, `FFMA` by log2(e),
// `FADD` of the exponent bias, `IMAD.SHL` to build 2^k, `MUFU.EX2`, `FMUL` by 2^k — so FIVE of the six
// are on the FMA/ALU pipes and only one is on the XU pipe. That is the opposite of what E-17's "SFU-bound"
// framing predicts, and it is why this arm's win shows up in the instruction count rather than in SFU
// relief. (2) A compiler flag would change ALL SIX ARMS AT ONCE, including the control, which would make
// every delta in this session unattributable — the approximation has to be visible in the source diff and
// selectable per arm. (3) `.ftz` is explicit here rather than a side effect of a global flag.
//
// Edge cases that the masking path depends on, both guaranteed by the PTX spec:
// `ex2.approx.ftz.f32(-inf) = +0.0` (so a masked key contributes exactly nothing) and
// `ex2.approx.ftz.f32(0) = 1.0` exactly (so `DeferRescale`'s identity test below stays exact when the two
// levers are combined). Both are asserted on device in tests/gpu/test_v4_softmax.py rather than trusted.
__device__ __forceinline__ float ex2_approx_ftz(float x) {
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

// The ablation stand-in (arm 5). ONE `FFMA.SAT` — the same instruction, with the same saturation
// modifier, that precise `expf`'s own lowering opens with — so the census difference against arm 3 is
// "one MUFU.EX2 became one FFMA" and nothing else. Saturating matters: it maps the `-INFINITY` mask
// sentinel to 0 and bounds the result to [0,1], which keeps `l` positive and the arithmetic in a normal
// range. An ablation whose numbers were inf or NaN would still time correctly, but it would be one more
// thing a reviewer has to rule out as the cause of the delta.
//
// The slope is arbitrary — this function is NOT an approximation of anything and the arm's outputs are
// wrong on purpose. It exists because sm_120 exposes `smsp__inst_executed_pipe_xu` (a COUNT) and no
// `sm__pipe_xu_cycles_active` (a share), so converting the exponential's instruction share into a TIME
// share requires removing the instruction and measuring the difference.
__device__ __forceinline__ float ablate_stand_in(float x) {
    return __saturatef(fmaf(x, 0.0625f, 1.0f));
}

// ---------------------------------------------------------------------------------------------------
// Arm 0 — the control. S4's block, moved verbatim from flash_v3.cu lines 462-531.
// ---------------------------------------------------------------------------------------------------
struct PreciseSoftmax {
    static constexpr SoftmaxKind kKind = SoftmaxKind::Precise;
    static constexpr const char* name() { return "precise"; }
    // Scores stay in natural-log domain: this arm exponentiates with base e.
    static constexpr bool kLog2Domain = false;
    // This arm applies the `oacc` rescale itself, inside `apply`. Only arm 4 defers it into the PV loop.
    static constexpr bool kFuseRescaleIntoPV = false;

    // `sacc` arrives holding raw QK^T dot products and leaves holding probabilities (the C-fragment
    // layout is untouched, because PV reads it back as A-fragments without a shuffle). `m`, `l` and
    // `oacc` are this lane's two rows of running state and are updated in place. NT_S / NT_O are
    // deduced from the accumulators, so a retile cannot silently pass the wrong extent.
    template <int NT_S, int NT_O>
    static __device__ __forceinline__ void apply(float (&sacc)[NT_S][4], float (&oacc)[NT_O][4],
                                                 float (&m)[2], float (&l)[2], const int (&qi)[2],
                                                 float scale, int k0, int col_pair, int Nkv,
                                                 bool causal) {
        // ---- online softmax over this warp's 16 x BC score tile ----------------------------------
        // Scale and mask in place while tracking each row's tile max. An mma tile cannot `break` out of
        // the ragged tail, so keys past Nkv are masked explicitly (and the causal diagonal is masked
        // per element, not per block).
        float tmax[2] = {-INFINITY, -INFINITY};
        #pragma unroll
        for (int t = 0; t < NT_S; t++) {
            #pragma unroll
            for (int h = 0; h < 2; h++) {
                #pragma unroll
                for (int e = 0; e < 2; e++) {
                    const int key = k0 + t * 8 + col_pair + e;
                    float s = sacc[t][h * 2 + e] * scale;
                    if (key >= Nkv || (causal && key > qi[h])) s = -INFINITY;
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

        float corr[2], m_eff[2];
        #pragma unroll
        for (int h = 0; h < 2; h++) {
            const float m_new = fmaxf(m[h], tmax[h]);
            // If an entire tile is masked while m is still -inf, expf(-inf - -inf) would be NaN. Using a
            // finite *effective* max makes both exponentials evaluate to exactly 0 — so l and the
            // accumulators stay 0 — while the stored running max remains -inf for the next block. A
            // finite mask sentinel instead of -inf would be wrong: expf(s - s) = 1 would give a masked
            // key weight 1. (In practice this is unreachable: block 0 always contains key 0, which is
            // unmasked for every query row, so m is finite from the first block onward.)
            m_eff[h] = (m_new == -INFINITY) ? 0.f : m_new;
            corr[h] = expf(m[h] - m_eff[h]);   // precise expf; fast-math is S5's lever (INV-7)
            m[h] = m_new;
        }

        float psum[2] = {0.f, 0.f};
        #pragma unroll
        for (int t = 0; t < NT_S; t++) {
            #pragma unroll
            for (int h = 0; h < 2; h++) {
                #pragma unroll
                for (int e = 0; e < 2; e++) {
                    const float p = expf(sacc[t][h * 2 + e] - m_eff[h]);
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
        #pragma unroll
        for (int h = 0; h < 2; h++) l[h] = l[h] * corr[h] + psum[h];

        // Rescale the running output accumulators onto the new max (rows lo in c0,c1; hi in c2,c3).
        #pragma unroll
        for (int t = 0; t < NT_O; t++) {
            oacc[t][0] *= corr[0];
            oacc[t][1] *= corr[0];
            oacc[t][2] *= corr[1];
            oacc[t][3] *= corr[1];
        }
    }
};

// ---------------------------------------------------------------------------------------------------
// Arms 1-5, as one parameterised body.
//
// The five remaining arms are three independent binary choices over the SAME block: which exponential
// (`Exp`), whether the `oacc` rescale is skipped when it is the identity (`kSkipIdentityRescale`), and
// whether it is issued inside the PV loop instead of before it (`kFuseRescaleIntoPV`). Writing them as
// one template rather than five structs is what makes "arm 3 is arms 1 and 2 together" a fact about the
// code instead of a claim in a write-up — the two levers cannot drift apart, and a reviewer can see that
// arm 3 differs from arm 1 in exactly one template argument.
//
// Arm 0 is deliberately NOT an instantiation of this template. It is a separate struct holding S4's block
// verbatim, because its job is to be bitwise v3, and a control that shares a body with the things it
// controls can be broken by an edit intended for one of them.
// ---------------------------------------------------------------------------------------------------
enum class ExpKind { Precise, Ex2Approx, Ablate };

template <ExpKind E>
__device__ __forceinline__ float softmax_exp(float x) {
    if constexpr (E == ExpKind::Precise)   return expf(x);
    if constexpr (E == ExpKind::Ex2Approx) return ex2_approx_ftz(x);
    if constexpr (E == ExpKind::Ablate)    return ablate_stand_in(x);
}

template <SoftmaxKind KIND, ExpKind E, bool SKIP_IDENTITY_RESCALE, bool FUSE_RESCALE_INTO_PV>
struct TunedSoftmax {
    static constexpr SoftmaxKind kKind = KIND;
    // `ex2` needs the scores in log2 domain, which the HOST arranges by folding log2(e) into `scale`
    // (flash_v4.cu, launch_one). Folding it there rather than multiplying per element is the difference
    // between 0 and NT_S*4 extra `FMUL`s per warp per key block — 32 at BC=64 — and it costs nothing,
    // because `scale` is already a runtime multiply the kernel has to do anyway. The running max `m` is
    // then carried in log2 domain too, which is self-consistent: every exponential in the block takes a
    // DIFFERENCE of quantities that are all scaled the same way, and the final 1/l normalisation is a
    // ratio, so the base cancels. Arm 5 inherits the log2 domain so that its only difference from arm 3
    // is the exponential itself.
    static constexpr bool kLog2Domain = (E != ExpKind::Precise);
    static constexpr bool kFuseRescaleIntoPV = FUSE_RESCALE_INTO_PV;

    static constexpr const char* name() {
        return KIND == SoftmaxKind::FastExp2     ? "fast_exp2"
             : KIND == SoftmaxKind::DeferRescale ? "defer_rescale"
             : KIND == SoftmaxKind::Combined     ? "combined"
             : KIND == SoftmaxKind::Overlap      ? "overlap"
                                                 : "ablate_exp";
    }

    // Everything except the `oacc` rescale. `corr` is written out so that the caller can apply the
    // rescale later (arm 4) or immediately (`apply`, below).
    //
    // `needs_rescale` is the WARP-UNIFORM answer to "does any row this warp holds need its accumulator
    // rescaled". It must be warp-uniform, not per-lane: a lane holds two rows with independent `corr`, so
    // a per-lane branch would diverge, and a divergent branch containing a barrier is exactly what
    // `synccheck` exists to catch (AGENTS.md names this explicitly). `__any_sync` collapses it to one
    // decision per warp; the cost is one `VOTE` against the 8*NT_O `FMUL`s it can skip.
    // Templated on NT_S only: this half of the block never touches `oacc`, so NT_O is not deducible here
    // and must not be a parameter — an unused, undeducible template argument makes every call site an
    // explicit-instantiation site for no benefit.
    template <int NT_S>
    static __device__ __forceinline__ void apply_pre(float (&sacc)[NT_S][4], float (&m)[2], float (&l)[2],
                                                    const int (&qi)[2], float scale, int k0, int col_pair,
                                                    int Nkv, bool causal, float (&corr)[2],
                                                    bool& needs_rescale) {
        float tmax[2] = {-INFINITY, -INFINITY};
        #pragma unroll
        for (int t = 0; t < NT_S; t++) {
            #pragma unroll
            for (int h = 0; h < 2; h++) {
                #pragma unroll
                for (int e = 0; e < 2; e++) {
                    const int key = k0 + t * 8 + col_pair + e;
                    float s = sacc[t][h * 2 + e] * scale;
                    if (key >= Nkv || (causal && key > qi[h])) s = -INFINITY;
                    sacc[t][h * 2 + e] = s;
                    tmax[h] = fmaxf(tmax[h], s);
                }
            }
        }
        #pragma unroll
        for (int off = 1; off < 4; off <<= 1) {
            tmax[0] = fmaxf(tmax[0], __shfl_xor_sync(0xffffffffu, tmax[0], off));
            tmax[1] = fmaxf(tmax[1], __shfl_xor_sync(0xffffffffu, tmax[1], off));
        }

        float m_eff[2];
        bool identity = true;
        #pragma unroll
        for (int h = 0; h < 2; h++) {
            const float m_new = fmaxf(m[h], tmax[h]);
            m_eff[h] = (m_new == -INFINITY) ? 0.f : m_new;
            // The identity test is `m[h] == m_eff[h]`, NOT `m_new == m[h]`, and the difference is the
            // fully-masked tile. When `m_new` is -inf the effective max is forced to 0, and arm 0 then
            // computes expf(-inf - 0) = 0 — a correction factor of ZERO, not one. `m_new == m[h]` is true
            // in that case (-inf == -inf) and would wrongly take the shortcut; `m[h] == m_eff[h]` is
            // false (-inf != 0) and correctly does not. Comparing against `m_eff` also makes the test
            // exactly "is the exponent zero", which is the real precondition.
            const bool id_h = (m[h] == m_eff[h]);
            identity &= id_h;
            if constexpr (SKIP_IDENTITY_RESCALE) {
                // exp(0) == 1.0f exactly for every exponential here, so substituting the literal is
                // bitwise-neutral AND saves the exponential itself on blocks where the max did not move.
                corr[h] = id_h ? 1.0f : softmax_exp<E>(m[h] - m_eff[h]);
            } else {
                corr[h] = softmax_exp<E>(m[h] - m_eff[h]);
            }
            m[h] = m_new;
        }

        float psum[2] = {0.f, 0.f};
        #pragma unroll
        for (int t = 0; t < NT_S; t++) {
            #pragma unroll
            for (int h = 0; h < 2; h++) {
                #pragma unroll
                for (int e = 0; e < 2; e++) {
                    const float p = softmax_exp<E>(sacc[t][h * 2 + e] - m_eff[h]);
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
        // Left as `l * corr + psum` even when `corr` is the literal 1.0f: `fmaf(l, 1.0f, psum)` and
        // `l + psum` give the same bits, but keeping ONE expression keeps the arm's `l` update provably
        // identical to arm 0's instead of merely arguably so.
        #pragma unroll
        for (int h = 0; h < 2; h++) l[h] = l[h] * corr[h] + psum[h];

        needs_rescale = SKIP_IDENTITY_RESCALE ? __any_sync(0xffffffffu, !identity) : true;
    }

    // `oacc[t] *= corr` for one PV output-tile pair. Arm 4 calls this from inside the PV loop, just before
    // the first mma that accumulates into these two tiles.
    static __device__ __forceinline__ void rescale_pair(float (&o0)[4], float (&o1)[4],
                                                        const float (&corr)[2], bool needs_rescale) {
        if (!needs_rescale) return;
        o0[0] *= corr[0]; o0[1] *= corr[0]; o0[2] *= corr[1]; o0[3] *= corr[1];
        o1[0] *= corr[0]; o1[1] *= corr[0]; o1[2] *= corr[1]; o1[3] *= corr[1];
    }

    // The whole block, rescale included. Used by arms 1, 2, 3 and 5.
    template <int NT_S, int NT_O>
    static __device__ __forceinline__ void apply(float (&sacc)[NT_S][4], float (&oacc)[NT_O][4],
                                                 float (&m)[2], float (&l)[2], const int (&qi)[2],
                                                 float scale, int k0, int col_pair, int Nkv,
                                                 bool causal) {
        static_assert(!FUSE_RESCALE_INTO_PV, "arm 4 must be driven through apply_pre + rescale_pair");
        float corr[2];
        bool needs_rescale;
        apply_pre(sacc, m, l, qi, scale, k0, col_pair, Nkv, causal, corr, needs_rescale);
        if (!needs_rescale) return;
        #pragma unroll
        for (int t = 0; t < NT_O; t++) {
            oacc[t][0] *= corr[0];
            oacc[t][1] *= corr[0];
            oacc[t][2] *= corr[1];
            oacc[t][3] *= corr[1];
        }
    }
};

// ---------------------------------------------------------------------------------------------------
// SoftmaxKind -> policy. Declared but not defined for a kind with no specialisation, so selecting one
// is a COMPILE error at the point of instantiation rather than a silent fall-back to `PreciseSoftmax`.
// That is deliberate: a missing specialisation that defaulted to arm 0 would let `forward_with_arm(...,
// 1)` return arm 0's numbers under arm 1's name, which is the one failure mode an A/B panel cannot
// survive. `check_arm` in flash_v4.cu rejects unimplemented arms on the host side for the same reason.
// ---------------------------------------------------------------------------------------------------
template <SoftmaxKind K>
struct SelectSoftmax;

template <> struct SelectSoftmax<SoftmaxKind::Precise> { using type = PreciseSoftmax; };

//                                                       exponential          skip-identity  fuse-into-PV
template <> struct SelectSoftmax<SoftmaxKind::FastExp2> {
    using type = TunedSoftmax<SoftmaxKind::FastExp2,     ExpKind::Ex2Approx,  false,         false>;
};
template <> struct SelectSoftmax<SoftmaxKind::DeferRescale> {
    using type = TunedSoftmax<SoftmaxKind::DeferRescale, ExpKind::Precise,    true,          false>;
};
template <> struct SelectSoftmax<SoftmaxKind::Combined> {
    using type = TunedSoftmax<SoftmaxKind::Combined,     ExpKind::Ex2Approx,  true,          false>;
};
template <> struct SelectSoftmax<SoftmaxKind::Overlap> {
    using type = TunedSoftmax<SoftmaxKind::Overlap,      ExpKind::Ex2Approx,  true,          true>;
};
template <> struct SelectSoftmax<SoftmaxKind::AblateExp> {
    using type = TunedSoftmax<SoftmaxKind::AblateExp,    ExpKind::Ablate,     true,          false>;
};

}  // namespace fa5090
