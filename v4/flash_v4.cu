// v4 — v3's shipped kernel with ONE lever changed: how the online softmax computes its exponentials.
//
// v3 settled the memory path. Its committed arm is 16 B `cp.async` staging at pipeline depth ONE, into
// the XOR-swizzled layout S3 settled, reaching 129.46 TFLOPS at N=2048/D=128. What remains is the
// hypothesis E-17 states: that with tensor cores and a staged memory path in place, attention is bound by
// the softmax — the SFU throughput of `expf` and the register traffic of rescaling the output
// accumulator on every key block. v4 is where that is tested and, if it holds, attacked.
//
// Everything except the softmax is v3's, and deliberately narrower than v3's:
//
//   * `smem_layout.cuh`, `cp_async.cuh` and `mma_sm120.cuh` are **byte-identical** copies of v3's
//     (asserted by `tests/core/test_v4_scope.py`). `smem_layout.cuh` therefore still DEFINES `RowMajor`
//     and `TmaSwizzle128`; v4 simply never names them. A layout policy that is defined and unreferenced
//     costs nothing and keeps the header a copy rather than a fork.
//   * ONE layout: `XorSwizzle`. S3's lever, settled by S3's evidence.
//   * ONE staging policy: 16 B `cp.async`, single-buffered. S4's lever, settled by S4's evidence — and
//     settled *against* the arm S4 set out to ship, which is why it is depth 1 here.
//   * No TMA. `tma.cuh` is not copied and the TMA arm is not carried forward: D-2 was answered in S4 and
//     re-answering it here would cost 8 of 24 instantiations to re-measure a settled question.
//
// Dropping v3's other six arms is not tidying, it is the same rule that keeps them alive in v3. An arm
// exists to make ONE mechanism's delta attributable (INV-6). v3's staging arms were the control panel for
// v3's lever; carrying them into v4 would put the softmax arms and the staging arms in the same binary,
// the same benchmark sweep and the same profiler comparison, and a difference between two of them would
// no longer name a single mechanism. v4's arms are softmax arms, and there are six of them.
//
// ---------------------------------------------------------------------------------------------------
// Six arms in one binary, one registered
// ---------------------------------------------------------------------------------------------------
// The softmax is a template policy (`softmax.cuh`) for the same reason staging and layout were: an
// in-binary control arm, compiled from the same source by the same compiler with the same flags, so a
// measured difference is attributable to the mechanism rather than to the build (EV-53, EV-61).
//
//   * `precise`       — S4's `expf`, moved verbatim. The control. Must be **bitwise** equal to v3.
//   * `fast_exp2`     — `ex2.approx.ftz.f32`, log2(e) folded into the HOST-side score scale so
//                       the base change costs zero instructions rather than one FMUL per element.
//   * `defer_rescale` — skip the `oacc` rescale on blocks where the running max did not move.
//   * `combined`      — both of the above, so additivity is measured rather than assumed.
//   * `overlap`       — issue the `oacc` RESCALE inside the PV mma loop rather than before it.
//                       NOT the exponentials: PV's A operand *is* the exponentiated score tile,
//                       so no ordering of one key block's work puts an exponential under a PV mma
//                       that does not consume it. Measured, and recorded in softmax.cuh.
//   * `ablate_exp`    — the exponential replaced by a cheap stand-in. NOT a correct kernel: it is the
//                       ceiling on what the entire softmax attack can win, and therefore the number that
//                       decides whether a small win from arms 1-4 is a null result or a near-optimum.
//
// All six are implemented and instantiated (6 arms x {fp16,bf16} x {D=64,128} = 24 kernels). They landed
// incrementally, and `ArmDesc::implemented` plus `check_arm` are what made a half-added arm raise on the
// host side rather than silently dispatch to arm 0 — the one failure an A/B panel cannot survive. The flag
// is retained because it is also the mechanism a future session needs to add a seventh arm safely.
//
// **The fast-math flags stay off the build.** `build.py` adds nothing to the frozen `COMMON_CUDA_CFLAGS`
// — no `--use_fast_math`, no `-ftz=true`, no `--prec-div`. A build flag applies to the whole translation
// unit, so it would change the control arm too, and the control arm's entire job is to be v3. The
// approximate exponential is reached per-arm, in the policy, as an instruction. INV-3 and INV-7 both.
//
// ---------------------------------------------------------------------------------------------------
// Shared memory: unchanged from v3's shipped arm (E-3, R-18, EV-21)
// ---------------------------------------------------------------------------------------------------
//   D=128: 49,152 B -> 2 CTAs/SM.   D=64: 24,576 B -> 4 CTAs/SM.
//
// One stage, so the 99 KB per-block ceiling is not close and pipeline depth is not a variable this
// session has. The ceiling check is kept anyway: it is derived from the layout's row pitch rather than
// from a literal, so it stays correct if a later session retiles, and a launch that does not fit must
// refuse rather than run degraded.
#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <climits>
#include <cmath>
#include <map>
#include <string>

#include "cp_async.cuh"
#include "mma_sm120.cuh"
#include "smem_layout.cuh"
#include "softmax.cuh"

namespace {

using fa5090::ldmatrix_elem_index;
using fa5090::ldmatrix_x4;
using fa5090::MmaTraits;
using fa5090::SoftmaxKind;
using fa5090::staging_elem_index;

constexpr int BR = 64;               // query rows per tile (v1/v2/v3's value, unchanged)
constexpr int BC = 64;               // key columns per streamed block (v1/v2/v3's value, unchanged)
constexpr int WARPS = BR / 16;       // 4 — one m16 query-row tile per warp
constexpr int NTHREADS = WARPS * 32; // 128
constexpr size_t ELEM_BYTES = 2;     // fp16 and bf16 alike; the layout is typed by width, not by dtype
constexpr size_t SMEM_CEILING = 99u * 1024u;   // E-3: portable sm_120 per-block ceiling, 101,376 B
constexpr int WINDOW_HALVES = fa5090::kLaneHalves;   // 8 halves = 16 B = one cp.async window

static_assert(BR % 16 == 0, "BR must be a whole number of m16 row-tiles");
static_assert(BC % 16 == 0, "BC must tile the k16 / n8 fragment grid");
static_assert(BR == BC,
              "the Q and K/V staging passes share one window count (CpAsyncStage::WINDOWS_PER_TILE) and "
              "one `staging_elem_index` instantiation. If a later session retiles with BR != BC, the "
              "staging policy needs two window counts and the probe needs to know which tile it is "
              "addressing");
static_assert(sizeof(__half) == ELEM_BYTES && sizeof(__nv_bfloat16) == ELEM_BYTES,
              "the layout arithmetic assumes a 2-byte element");

// Selectors crossing the Python boundary. `tests/gpu/test_v4_softmax.py` pins these values, so
// renumbering fails a test rather than silently probing the wrong arm. `LayoutId` keeps v3's numbering
// (1 == xor_swizzle) even though v4 has only the one layout: the value is reported by `arm_info`, and a
// renumber that made v4's "1" mean something else than v3's "1" would break every cross-version reading
// of the committed evidence.
enum LayoutId : int64_t { kXorSwizzle = 1 };
enum ArmId : int64_t {
    kPrecise = 0, kFastExp2 = 1, kDeferRescale = 2, kCombined = 3, kOverlap = 4, kAblateExp = 5
};
// What ships. Arm 1 `fast_exp2` — the measured-best CORRECT arm: 141.37 TFLOPS against the control's
// 129.65 at N=2048/D=128, 1.0902x by paired benchmark median over 40 alternations, won 40/40, and best at
// all three frozen bench configs. project_contract.md §1's corollary and S4's D-k: a successor should
// inherit the fastest correct kernel, not the predicted one.
//
// **This moved from `kPrecise` only after the human decision gate passed**
// (docs/session_6/decision_gate.md Q1, repo owner, 2026-07-28), because it swaps a bitwise-exact default
// for an APPROXIMATING one and INV-7 makes that a numerics decision rather than a performance one. The
// evidence the gate required: the full correctness gate re-run with the registered arm being arm 1 (96
// rows, all pass, worst headroom ratio 0.829 at D=64 causal against the FROZEN tolerance — never
// loosened), arms 1/3/4 bitwise identical to each other so the choice among them costs nothing on
// accuracy, and a 144-point accumulation sweep to N=16384 whose headroom ratio does not grow.
//
// Anything that pins the shipped arm must move with this line — `tests/gpu/test_v4.py::SHIPPED_ARM`,
// `tests/core/test_v4_evidence.py::REGISTERED_ARM`, `profile/s5/profile_v4.py::REGISTERED_ARM` — and the
// frozen-path NCU report must be REGENERATED, because `harness.ncu.profile` profiles the registered impl
// and `v4_ncu.json` claims to be "the shipped arm through the frozen harness path".
constexpr ArmId kDefaultArm = kFastExp2;
// The shipped arm must never be the ablation. `ablate_exp` is deliberately not numerically correct, and
// the only thing standing between it and every caller of `FLASH_V4.forward` is this constant — so the
// prohibition is a compile-time assertion rather than a comment or a test. A test can be skipped; a
// static_assert cannot, and it fires in the same edit that would have caused the harm.
static_assert(kDefaultArm != kAblateExp,
              "kDefaultArm must not be the exponential ablation: it is not a correct kernel");

// ---------------------------------------------------------------------------------------------------
// Staging. One policy, kept as a struct rather than inlined into the kernel so the *shape* of v3's
// "issue; commit; wait" pipeline survives in a form a later session can re-parameterise. `L::offset` (a
// pure Calculation) decides *where*; this decides *how*.
// ---------------------------------------------------------------------------------------------------

// What the policy needs to move one tile, grouped so the kernel body does not carry ten more locals.
// v3's `bars`/`maps` members are gone with the TMA arm.
template <typename T>
struct StageCtx {
    T* qs;                      // Q staging base
    T* kvs;                     // K base; V is one BC-row tile further on
    const T* q;
    const T* k;
    const T* v;
    long q_base;                // element offset of this (b, hq) query block
    long kv_base;               // element offset of this (b, hkv) key/value block
    int Nq;
    int Nkv;
    int q_row0;                 // q_tile * BR
    int tid;
};

// 16 B `cp.async` windows, single-buffered — v3's `cp_async_1`, the arm v3 ships. The ragged tail is
// zero-filled by the copy instruction's `src-size` operand rather than by a separate store, so the
// staging path has one code shape and one counter family (see cp_async.cuh).
//
// v3 carried a `NS` template parameter and a `stage` argument on `stage_kv`/`wait`. Both are gone: at
// NS == 1 the stage index is identically 0 and `wait` is `cp_async_wait_group<0>`, i.e. "the copy I just
// issued has landed". Keeping a parameter whose only legal value is 1 would advertise a pipeline depth
// this kernel does not have — and v3's depth-2 and depth-3 arms are still in v3's binary, which is where
// pipeline depth is a question with evidence attached.
template <typename T, int D, typename L>
struct CpAsyncStage {
    static constexpr int kStages = 1;
    static constexpr int RH = L::row_halves(D);
    static constexpr int WINDOWS_PER_TILE = BC * D / WINDOW_HALVES;
    static_assert(BR == BC, "WINDOWS_PER_TILE is shared between the Q and K/V passes");

    StageCtx<T> c;

    // One window per lane. The iteration space is the *logical* tile, so the global read pattern is
    // byte-for-byte independent of L and only the destination address is permuted.
    __device__ void stage_q() {
        for (int w = c.tid; w < WINDOWS_PER_TILE; w += NTHREADS) {
            const int r = w / (D / WINDOW_HALVES), e = (w % (D / WINDOW_HALVES)) * WINDOW_HALVES;
            const int row = c.q_row0 + r;
            // Clamp, then zero-fill. Address validity is a property of this arithmetic, not of the
            // instruction declining to read what it was told to ignore.
            const long src_row = (row < c.Nq) ? row : (long)(c.Nq - 1);
            T* dst = &c.qs[staging_elem_index<L>(w, D)];
            const T* src = &c.q[c.q_base + src_row * D + e];
            if (row < c.Nq) fa5090::cp_async_16b<false>(dst, src);
            else            fa5090::cp_async_16b<true>(dst, src);
        }
    }

    __device__ void stage_kv(int k0) {
        T* ks = c.kvs;
        T* vs = ks + BC * RH;
        for (int w = c.tid; w < WINDOWS_PER_TILE; w += NTHREADS) {
            const int r = w / (D / WINDOW_HALVES), e = (w % (D / WINDOW_HALVES)) * WINDOW_HALVES;
            const int key = k0 + r;
            const bool live = key < c.Nkv;
            const long src_row = live ? key : (long)(c.Nkv - 1);
            const int dst = staging_elem_index<L>(w, D);
            const T* ksrc = &c.k[c.kv_base + src_row * D + e];
            const T* vsrc = &c.v[c.kv_base + src_row * D + e];
            if (live) {
                fa5090::cp_async_16b<false>(&ks[dst], ksrc);
                fa5090::cp_async_16b<false>(&vs[dst], vsrc);
            } else {
                fa5090::cp_async_16b<true>(&ks[dst], ksrc);
                fa5090::cp_async_16b<true>(&vs[dst], vsrc);
            }
        }
    }

    __device__ void commit() { fa5090::cp_async_commit(); }
    __device__ void wait_q() { fa5090::cp_async_wait_group<0>(); }
    // Single-buffered, so "at most 0 groups outstanding" is the whole condition: the copy this iteration
    // issued is the copy this iteration is about to read.
    __device__ void wait() { fa5090::cp_async_wait_group<0>(); }
};

// ---------------------------------------------------------------------------------------------------
// The kernel. Written ONCE for every softmax policy; the policy is the only thing that varies between
// arms, so `precise` and any later arm differ by exactly the instructions inside `Softmax::apply`.
//
// Grid (num_q_tiles, Hq, B); block NTHREADS. Warp w owns query rows [q_tile*BR + 16w, +16).
// Q/K/V layout is [B, H, N, D], D contiguous. K and V share head count Hkv (GQA/MQA).
// ---------------------------------------------------------------------------------------------------
template <typename T, int D, typename L, typename Softmax>
__global__ void flash_v4_kernel(const T* __restrict__ q, const T* __restrict__ k,
                                const T* __restrict__ v, T* __restrict__ o,
                                int Nq, int Nkv, int Hq, int Hkv, float scale, bool causal) {
    using Tr = MmaTraits<T>;
    using Stage = CpAsyncStage<T, D, L>;
    static_assert(D % 16 == 0, "head_dim must tile the k16 / n8 fragment grid");
    // The swizzle XORs bits 3..5 of the column index, so a head dim that is not a multiple of 64 would
    // let `c ^ mask` escape its 64-half block, and the mod-128 bank argument needs 2D % 128 == 0.
    static_assert(D % 64 == 0, "head_dim must be a multiple of 64 for the swizzle to stay in-row");
    constexpr int NT_S = BC / 8;    // score n-tiles (8 keys each)
    constexpr int NK_QK = D / 16;   // QK^T k-steps (16 head-dim elements each)
    constexpr int NT_O = D / 8;     // output n-tiles (8 head-dim columns each)
    constexpr int NK_PV = BC / 16;  // PV k-steps (16 keys each)
    constexpr int RH = L::row_halves(D);

    // 16 B is `ldmatrix`'s requirement and `cp.async`'s window width; every tile base below is a multiple
    // of BR*RH or BC*RH halves = 8,192 B at D=64 and 16,384 B at D=128, so each tile inherits the
    // alignment and the bank phase of the buffer base.
    extern __shared__ __align__(128) char smem_raw[];
    T* Qs = reinterpret_cast<T*>(smem_raw);      // [BR rows of RH]
    T* KVs = Qs + BR * RH;                       // [BC rows] K then [BC rows] V

    const int q_tile = blockIdx.x, hq = blockIdx.y, b = blockIdx.z;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int group = Hq / Hkv;                     // GQA/MQA group size (1 == MHA)
    const int hkv = hq / group;                     // shared KV head for this query head (R-10)
    const long q_base = ((long)b * Hq + hq) * (long)Nq * D;      // start of this (b,hq) query rows
    const long kv_base = ((long)b * Hkv + hkv) * (long)Nkv * D;  // start of this (b,hkv) K and V rows

    // This lane's slot in the mma C/accumulator layout: two rows (8 apart) and one adjacent column pair.
    const int row_lo = warp * 16 + (lane >> 2);   // rows carried in c0,c1
    const int col_pair = (lane & 3) * 2;          // first of the two adjacent columns
    const int qi[2] = {q_tile * BR + row_lo, q_tile * BR + row_lo + 8};

    Stage stage{StageCtx<T>{Qs, KVs, q, k, v, q_base, kv_base, Nq, Nkv, q_tile * BR, tid}};

    // Stage this CTA's Q tile. Rows past Nq are zeroed so `ldmatrix` never reads uninitialised smem.
    stage.stage_q();
    stage.commit();
    stage.wait_q();
    __syncthreads();

    // Q's A-fragments are loop-invariant: load them once and keep them in registers for every key block.
    uint32_t qf[NK_QK][4];
    #pragma unroll
    for (int ks = 0; ks < NK_QK; ks++)
        ldmatrix_x4<false>(qf[ks], &Qs[ldmatrix_elem_index<L>(warp * 16, ks * 16, lane, D)]);

    // Per-row running state: fp32, register-resident (E-8, E-13). Each lane carries two rows.
    float oacc[NT_O][4];
    #pragma unroll
    for (int t = 0; t < NT_O; t++) {
        #pragma unroll
        for (int j = 0; j < 4; j++) oacc[t][j] = 0.f;
    }
    float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.f, 0.f};

    const int last_row = q_tile * BR + BR - 1;   // highest query row in this tile (causal skip)
    const int num_kb = (Nkv + BC - 1) / BC;
    // v2 `break`s out of this loop when `k0 > last_row`; v3 replaced that with a precomputed block count
    // because a pipeline must know at iteration kb whether block kb+1 exists. `kb*BC > last_row` iff
    // `kb > last_row/BC` for non-negative integers, so this selects exactly v2's block set. It depends
    // only on blockIdx and the kernel's scalar arguments, so it is CTA-uniform — non-uniformity here
    // would put the __syncthreads() below inside a divergent predicate, which is what synccheck exists
    // to catch. Kept in v3's form, not restored to a `break`: the form is what a later session needs to
    // re-deepen the pipeline, and changing it here would perturb the control arm.
    const int n_eff = causal ? min(num_kb, last_row / BC + 1) : num_kb;

    for (int kb = 0; kb < n_eff; kb++) {
        // Single-buffered: issue this block's copy, close the group, wait for it. v3's depth-1 arm does
        // exactly this — its `nxt = kb + NS - 1` is `kb` and its `nxt % NS` is 0 — and that degeneracy
        // being REAL rather than asserted is what EV-76 is about: an earlier v3 draft guarded the staging
        // block with `if constexpr (NS > 1)` and so never staged K/V at all at depth 1. It passed at
        // Nkv < BC, because with a single K block it read the shared memory the previous launch had left
        // in that slot — same layout, same data, right answer. A suite that only tested the smallest
        // config would have gone green.
        stage.stage_kv(kb * BC);
        stage.commit();
        stage.wait();
        __syncthreads();

        const int k0 = kb * BC;
        const T* Ks = KVs;
        const T* Vs = Ks + BC * RH;

        // ---- S = Q K^T on the tensor cores ------------------------------------------------------
        // K needs no transpose. S[i,j] = sum_d Q[i,d]*K[j,d] makes both operands k-major (a "TN" GEMM),
        // and a col-major B operand indexed by key j with contiguous d IS K's staged tile.
        // One ldmatrix.x4 yields the four quadrants of a 16x16 tile; read as B fragments they are two
        // n-tiles of 8 keys: (r0,r2) for the low 8 keys, (r1,r3) for the high 8.
        float sacc[NT_S][4];
        #pragma unroll
        for (int t = 0; t < NT_S; t++) {
            #pragma unroll
            for (int j = 0; j < 4; j++) sacc[t][j] = 0.f;
        }
        #pragma unroll
        for (int j2 = 0; j2 < NT_S / 2; j2++) {
            #pragma unroll
            for (int ks = 0; ks < NK_QK; ks++) {
                uint32_t r[4];
                ldmatrix_x4<false>(r, &Ks[ldmatrix_elem_index<L>(j2 * 16, ks * 16, lane, D)]);
                const uint32_t b_lo[2] = {r[0], r[2]};   // keys 16*j2     .. +7
                const uint32_t b_hi[2] = {r[1], r[3]};   // keys 16*j2 + 8 .. +15
                Tr::mma(sacc[2 * j2], qf[ks], b_lo);
                Tr::mma(sacc[2 * j2 + 1], qf[ks], b_hi);
            }
        }

        // ---- the lever (INV-3) ------------------------------------------------------------------
        // Scale, mask, row-max, exponentiate, update (m, l), rescale oacc. `sacc` goes in holding scores
        // and comes out holding probabilities. Arm 0's body is S4's block moved verbatim (softmax.cuh),
        // so `precise` is bitwise v3 and every other arm's delta is attributable to this one call.
        //
        // `corr`/`needs_rescale` exist only for the arm that defers the accumulator rescale into the PV
        // loop below. For every other arm the `if constexpr` takes the second branch, `apply` does the
        // rescale itself exactly as v3 did, and these two locals are dead and eliminated — so arm 0's
        // instruction stream is untouched by the existence of arm 4.
        float corr[2];
        bool needs_rescale = true;
        if constexpr (Softmax::kFuseRescaleIntoPV) {
            Softmax::apply_pre(sacc, m, l, qi, scale, k0, col_pair, Nkv, causal, corr, needs_rescale);
        } else {
            Softmax::apply(sacc, oacc, m, l, qi, scale, k0, col_pair, Nkv, causal);
        }

        // ---- P as mma A-fragments: a pure register relabeling ------------------------------------
        // The C layout of S is bit-for-bit the A layout that PV wants. For PV k-step s (keys
        // 16s..16s+15) the four A registers are S's n-tiles 2s and 2s+1, low/high row halves. No
        // shuffle, no smem round-trip — only the fp32 -> 16-bit pack the mma operand type forces.
        uint32_t pf[NK_PV][4];
        #pragma unroll
        for (int s = 0; s < NK_PV; s++) {
            pf[s][0] = Tr::pack(sacc[2 * s][0], sacc[2 * s][1]);          // rows 0-7 , k 0-7
            pf[s][1] = Tr::pack(sacc[2 * s][2], sacc[2 * s][3]);          // rows 8-15, k 0-7
            pf[s][2] = Tr::pack(sacc[2 * s + 1][0], sacc[2 * s + 1][1]);  // rows 0-7 , k 8-15
            pf[s][3] = Tr::pack(sacc[2 * s + 1][2], sacc[2 * s + 1][3]);  // rows 8-15, k 8-15
        }

        // ---- O += P V on the tensor cores -------------------------------------------------------
        // V is the one operand that needs transposing: PV wants B[k=key][n=head-dim] col-major while Vs
        // is staged row-major. `ldmatrix.trans` does it inside the load. The swizzle is invisible to
        // `.trans`: the transpose acts on the gathered 8x8 tile, and the swizzle changes where a row's
        // eight halves live, not which logical elements they are.
        // Read as B fragments the quadrants are two n-tiles of 8 head-dim columns: (r0,r1) then (r2,r3).
        #pragma unroll
        for (int d2 = 0; d2 < NT_O / 2; d2++) {
            // Arm 4's lever, and the ONLY part of the softmax that can legally move under this mma.
            //
            // `oacc[t] *= corr` has to precede the first mma that accumulates into `oacc[t]` — and
            // nothing more. So the NT_O*4 multiplies can be split across this loop's NT_O/2 iterations:
            // eight issued between every eight HMMAs, instead of sixty-four issued in one block before
            // the loop starts. Each accumulator's own order of operations is unchanged and different
            // accumulators are independent, so this is **bitwise-neutral** — which is why arm 4 is gated
            // by bitwise equality with arm 3 rather than by tolerance.
            //
            // The exponential cannot come with it. `pf[s]` IS the exponentiated `sacc`, and the inner
            // loop needs every `pf[s]` on this first output tile, so no ordering of one block's work puts
            // an exponential under a PV mma that does not consume it. See softmax.cuh's note.
            if constexpr (Softmax::kFuseRescaleIntoPV) {
                Softmax::rescale_pair(oacc[2 * d2], oacc[2 * d2 + 1], corr, needs_rescale);
            }
            #pragma unroll
            for (int s = 0; s < NK_PV; s++) {
                uint32_t r[4];
                ldmatrix_x4<true>(r, &Vs[ldmatrix_elem_index<L>(s * 16, d2 * 16, lane, D)]);
                const uint32_t b_lo[2] = {r[0], r[1]};   // head-dim cols 16*d2     .. +7
                const uint32_t b_hi[2] = {r[2], r[3]};   // head-dim cols 16*d2 + 8 .. +15
                Tr::mma(oacc[2 * d2], pf[s], b_lo);
                Tr::mma(oacc[2 * d2 + 1], pf[s], b_hi);
            }
        }
        // Write-after-read: every warp must finish reading this stage before iteration kb+1 issues a copy
        // into it. `wait` orders the copy against the data landing, never against the previous consumer,
        // so this barrier is load-bearing and its removal is mutant M1.
        __syncthreads();
    }

    // Epilogue: normalise and store. Each lane holds two adjacent head-dim values per n-tile, so one
    // packed 32-bit store per (row, n-tile) suffices. Global, not shared — no layout involvement.
    #pragma unroll
    for (int h = 0; h < 2; h++) {
        if (qi[h] >= Nq) continue;
        const float inv_l = 1.f / l[h];   // l >= 1 (every query has >= 1 unmasked key) -> safe
        #pragma unroll
        for (int t = 0; t < NT_O; t++) {
            T* dst = o + q_base + (long)qi[h] * D + t * 8 + col_pair;
            *reinterpret_cast<uint32_t*>(dst) =
                Tr::pack(oacc[t][h * 2] * inv_l, oacc[t][h * 2 + 1] * inv_l);
        }
    }
}

// ---------------------------------------------------------------------------------------------------
// Host: arm table, shared-memory budget, dispatch
// ---------------------------------------------------------------------------------------------------

// Per-CTA dynamic shared memory: Q once, then {K, V}. Derived from the layout's row pitch and the stage
// count, never from a literal stride or a hard-coded depth (R-18, EV-21). `stages` survives as a
// parameter although every v4 arm passes 1, because the alternative is a literal `BR + 2 * BC` and that
// is the shape the derivation exists to avoid.
template <typename L>
constexpr size_t smem_request(int D, int stages) {
    return fa5090::tile_smem_bytes<L>(BR + stages * 2 * BC, D, ELEM_BYTES);
}

struct ArmDesc {
    const char* name;
    SoftmaxKind softmax;
    int stages;
    LayoutId layout;
    bool implemented;   // false until this arm's SelectSoftmax specialisation lands
};

// The table is the arm list. Keeping it as data (rather than smeared across a switch) is what lets the
// budget, the register report and the tests enumerate arms without restating the set. All six are named
// here from the first commit so that the enumeration is complete while the implementations are not: an
// arm that exists in the plan but not in the table is an arm the tests cannot see is missing.
constexpr ArmDesc kArms[] = {
    {"precise",       SoftmaxKind::Precise,      1, kXorSwizzle, true},
    {"fast_exp2",     SoftmaxKind::FastExp2,     1, kXorSwizzle, true},
    {"defer_rescale", SoftmaxKind::DeferRescale, 1, kXorSwizzle, true},
    {"combined",      SoftmaxKind::Combined,     1, kXorSwizzle, true},
    {"overlap",       SoftmaxKind::Overlap,      1, kXorSwizzle, true},
    // NOT a correct kernel. `ablate_exp` replaces the exponential with a saturating FFMA so that
    // `MUFU.EX2` falls to zero while the dataflow shape and register allocation stay put; its outputs are
    // wrong by construction. It exists because sm_120 exposes `smsp__inst_executed_pipe_xu` (an
    // instruction COUNT) and has no `sm__pipe_xu_cycles_active` at any rollup, so turning the
    // exponential's instruction share into a TIME share means removing it and measuring the difference.
    //
    // Three gates keep it from being mistaken for a product: it is never `kDefaultArm` (static_assert
    // below), it is not registered as an impl so it cannot reach the comparator panel or the benchmark
    // sweep, and tests/gpu/test_v4_numerics.py asserts it FAILS the correctness gate — an ablation arm
    // that passed would not be ablating anything.
    {"ablate_exp",    SoftmaxKind::AblateExp,    1, kXorSwizzle, true},
};
constexpr int kNumArms = (int)(sizeof(kArms) / sizeof(kArms[0]));

const ArmDesc* arm_desc(int64_t arm) {
    return (arm >= 0 && arm < kNumArms) ? &kArms[arm] : nullptr;
}

// Range only. Split out from `check_arm` so `arm_info` can describe an arm that does not exist yet —
// otherwise the only way to learn that arm 3 is unimplemented would be to try to run it.
void check_arm_range(int64_t arm) {
    TORCH_CHECK(arm_desc(arm) != nullptr, "flash_v4: unknown softmax arm ", arm,
                " (accepted 0..", kNumArms - 1, "; see arm_ids())");
}

// Fail closed on the selector: an unknown arm must raise, never fall back to a default — and so must a
// named-but-unbuilt one. Silently running arm 0 under arm 3's name is the one failure an A/B panel
// cannot survive, because the result looks like a measurement.
void check_arm(int64_t arm) {
    check_arm_range(arm);
    TORCH_CHECK(kArms[arm].implemented, "flash_v4: softmax arm ", arm, " (", kArms[arm].name,
                ") is declared in the arm table but not yet implemented. Implemented arms: see "
                "arm_info(i)['implemented'] for i in 0..", kNumArms - 1, ".");
}

void check_head_dim(int64_t D) {
    TORCH_CHECK(D == 64 || D == 128,
                "flash_v4: head_dim must be 64 or 128 (envelope, prd.md §7); got ", D);
}

size_t arm_smem_request(int64_t arm, int D) {
    // Unreachable today (every caller runs check_arm first), but a null here would be a silent
    // out-of-bounds read of kArms rather than a raise. Sharded review T-5.
    TORCH_CHECK(arm_desc(arm) != nullptr, "flash_v4: arm_smem_request called with unknown arm ", arm);
    const ArmDesc* a = arm_desc(arm);
    switch (a->layout) {
        // Exhaustive, for the same reason `launch_by_arm` is: a `default:` here would route any future
        // layout to the XOR-swizzled budget, so a new enum value would be silently mis-sized rather
        // than rejected.
        case kXorSwizzle: return smem_request<fa5090::XorSwizzle>(D, a->stages);
    }
    TORCH_CHECK(false, "flash_v4: unhandled layout for arm ", arm);
    return 0;
}

template <typename T, int D, typename L, SoftmaxKind K>
void launch_one(const torch::Tensor& q, const torch::Tensor& k, const torch::Tensor& v,
                torch::Tensor& o, int B, int Hq, int Hkv, int Nq, int Nkv, float scale, bool causal,
                const char* arm_name) {
    using Softmax = typename fa5090::SelectSoftmax<K>::type;
    auto kern = flash_v4_kernel<T, D, L, Softmax>;

    // Fold log2(e) into the score scale for the arms that exponentiate base 2.
    //
    // This is where arm 1's saving actually comes from, and it is worth being precise about. `exp(x)` is
    // `exp2(x * log2(e))`, so a naive swap to `ex2.approx` would add one FMUL per score element —
    // NT_S*4 = 32 per warp per key block at BC=64. But the kernel already multiplies every score by
    // `scale` (the 1/sqrt(D) of attention), so premultiplying THAT single host-side constant by log2(e)
    // makes the domain change free: 32 multiplies become 0, and the running max `m` is simply carried in
    // log2 domain. Every exponential in the block takes a difference of like-scaled quantities and the
    // final 1/l is a ratio, so the base cancels and nothing else in the kernel needs to know.
    //
    // It is NOT numerically free, and that is reported rather than hidden (INV-7): `scale * log2(e)` is a
    // different float from `scale`, so the scores round differently before the exponential ever runs. The
    // error this contributes is part of what profile/s5/numerics_v4.py measures against the FROZEN
    // tolerance. M_LOG2E is used rather than a literal so the constant is the library's, not ours.
    const float scale_eff = Softmax::kLog2Domain ? (float)(scale * (double)M_LOG2E) : scale;

    const size_t smem = smem_request<L>(D, CpAsyncStage<T, D, L>::kStages);
    // A hard per-block launch limit, not merely an occupancy input (E-3, R-18, EV-21). v4's single stage
    // is far under it; the check stays because it is the thing that must refuse rather than degrade if a
    // later session's retile or re-deepened pipeline pushes past 99 KB.
    TORCH_CHECK(smem < SMEM_CEILING, "flash_v4: arm ", arm_name, " at head_dim ", D, " requests ", smem,
                " B of dynamic shared memory, which exceeds the ", SMEM_CEILING,
                " B sm_120 per-block ceiling (E-3, R-18).");

    dim3 grid((Nq + BR - 1) / BR, Hq, B), block(NTHREADS);
    // Opt in to the sm_120 dynamic-smem ceiling (default cap is 48 KB); benign for smaller tiles.
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    kern<<<grid, block, smem, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const T*>(q.data_ptr()), reinterpret_cast<const T*>(k.data_ptr()),
        reinterpret_cast<const T*>(v.data_ptr()), reinterpret_cast<T*>(o.data_ptr()),
        Nq, Nkv, Hq, Hkv, scale_eff, causal);
}

template <typename T, typename L, SoftmaxKind K>
void launch_by_head_dim(const torch::Tensor& q, const torch::Tensor& k, const torch::Tensor& v,
                        torch::Tensor& o, int B, int Hq, int Hkv, int Nq, int Nkv, int D, float scale,
                        bool causal, const char* arm_name) {
    if (D == 64) launch_one<T, 64, L, K>(q, k, v, o, B, Hq, Hkv, Nq, Nkv, scale, causal, arm_name);
    else         launch_one<T, 128, L, K>(q, k, v, o, B, Hq, Hkv, Nq, Nkv, scale, causal, arm_name);
}

template <typename T>
void launch_by_arm(int64_t arm, const torch::Tensor& q, const torch::Tensor& k,
                   const torch::Tensor& v, torch::Tensor& o, int B, int Hq, int Hkv, int Nq, int Nkv,
                   int D, float scale, bool causal) {
    const char* nm = kArms[arm].name;
    using XS = fa5090::XorSwizzle;
    switch (arm) {
        case kPrecise:
            launch_by_head_dim<T, XS, SoftmaxKind::Precise>(q, k, v, o, B, Hq, Hkv, Nq, Nkv, D, scale,
                                                            causal, nm); break;
        case kFastExp2:
            launch_by_head_dim<T, XS, SoftmaxKind::FastExp2>(q, k, v, o, B, Hq, Hkv, Nq, Nkv, D, scale,
                                                             causal, nm); break;
        case kDeferRescale:
            launch_by_head_dim<T, XS, SoftmaxKind::DeferRescale>(q, k, v, o, B, Hq, Hkv, Nq, Nkv, D,
                                                                 scale, causal, nm); break;
        case kCombined:
            launch_by_head_dim<T, XS, SoftmaxKind::Combined>(q, k, v, o, B, Hq, Hkv, Nq, Nkv, D, scale,
                                                             causal, nm); break;
        case kOverlap:
            launch_by_head_dim<T, XS, SoftmaxKind::Overlap>(q, k, v, o, B, Hq, Hkv, Nq, Nkv, D, scale,
                                                            causal, nm); break;
        case kAblateExp:
            launch_by_head_dim<T, XS, SoftmaxKind::AblateExp>(q, k, v, o, B, Hq, Hkv, Nq, Nkv, D, scale,
                                                              causal, nm); break;
        // No `default:` on purpose — `check_arm` above has already rejected anything out of range.
        //
        // `kArms` is *the* arm list, but this switch is a second, hand-written enumeration of it, and a
        // `default:` here would dispatch any newly added entry to whichever arm the fallback happened to
        // name: accepted by `check_arm`, budgeted by `arm_smem_bytes`, described by `arm_info`, and
        // silently the wrong kernel. Without one, `-Wswitch` flags the omission at compile time.
        // S4 sharded review, findings C1/A1.
    }
    // ...and the two enumerations must have the same size, which `-Wswitch` alone cannot check.
    static_assert(kNumArms == kAblateExp + 1,
                  "kArms and launch_by_arm's switch must enumerate the same set of arms; adding an entry "
                  "to kArms requires adding a case here");
}

// The introspection entry points below take int64_t from Python and index with int. Narrowing without a
// range check is how a 2^40 row count silently becomes 0 and returns an under-populated tensor instead of
// an error. These are test-only surfaces, but a public pybind signature is a public surface.
int narrow(int64_t v, const char* what) {
    TORCH_CHECK(v >= 0 && v <= (int64_t)INT_MAX,
                "flash_v4: ", what, " must be in [0, ", INT_MAX, "]; got ", v);
    return (int)v;
}

}  // namespace

// ---------------------------------------------------------------------------------------------------
// Host entry. Validates the envelope fail-closed, then dispatches on arm and dtype (EV-14, EV-41).
//
// The checks below deliberately duplicate guarantees that `AttnConfig` already enforces for callers that
// come through the `AttentionImpl` plug-in, because this pybind entry point is directly reachable
// (`fa5090.impls.v4._module().forward(...)`) and must not rely on a Python-side invariant. They are v3's
// block verbatim; four of them exist because an external review demonstrated the consequences of their
// absence:
//   * `Hkv > 0` before `Hq % Hkv` — the modulo is host-side *integer* division, so `heads_kv=0` raised
//     SIGFPE and killed the interpreter with exit 136. Not an exception; a process crash.
//   * `!causal || Nq == Nkv` — the kernel's per-element mask is `key > qi`, i.e. it assumes the standard
//     square lower-triangular mask. Causal cross-attention was silently *accepted* and silently wrong.
//   * every extent `> 0` — zero-length sequences were accepted and launched an empty/degenerate grid.
//   * the 16 B base-pointer alignment — see the check itself.
// ---------------------------------------------------------------------------------------------------
torch::Tensor forward_with_arm(torch::Tensor q, torch::Tensor k, torch::Tensor v, bool causal,
                               int64_t arm) {
    check_arm(arm);
    TORCH_CHECK(q.is_cuda() && k.is_cuda() && v.is_cuda(), "flash_v4: inputs must be CUDA tensors");
    TORCH_CHECK(q.device() == k.device() && q.device() == v.device(),
                "flash_v4: q/k/v must be on the same CUDA device (got ", q.device(), ", ", k.device(),
                ", ", v.device(), ")");
    TORCH_CHECK(q.is_contiguous() && k.is_contiguous() && v.is_contiguous(),
                "flash_v4: inputs must be contiguous");
    // A 16 B cp.async requires a 16 B-aligned SOURCE address, and cp_async.cuh's alignment argument
    // assumes the base pointer is aligned — `is_contiguous()` does not imply it. A tensor sliced off an
    // odd offset (`base[1:1+n].view(...)`) is contiguous with a 2 B-aligned data_ptr, and the resulting
    // fault is `cudaErrorMisalignedAddress`, which is **sticky**: every later CUDA call in the process
    // fails too, so it is not a recoverable exception. This is a precondition v3 introduced and v2 does
    // not have — and v4 has no synchronous arm at all, so it is now unconditional. Found by the S4
    // sharded review (security shard, S1); the same shape as the `heads_kv=0 -> SIGFPE -> exit 136`
    // defect this validation block exists for.
    TORCH_CHECK(((reinterpret_cast<uintptr_t>(q.data_ptr()) |
                  reinterpret_cast<uintptr_t>(k.data_ptr()) |
                  reinterpret_cast<uintptr_t>(v.data_ptr())) & 15u) == 0,
                "flash_v4: q/k/v data pointers must be 16 B aligned (the cp.async window width); got ",
                reinterpret_cast<uintptr_t>(q.data_ptr()) & 15u, ", ",
                reinterpret_cast<uintptr_t>(k.data_ptr()) & 15u, ", ",
                reinterpret_cast<uintptr_t>(v.data_ptr()) & 15u,
                " (mod 16). A contiguous tensor sliced off an odd offset is not 16 B aligned.");
    TORCH_CHECK(q.dim() == 4 && k.dim() == 4 && v.dim() == 4, "flash_v4: inputs must be [B, H, N, D]");
    TORCH_CHECK(q.scalar_type() == k.scalar_type() && q.scalar_type() == v.scalar_type(),
                "flash_v4: q/k/v must share dtype");

    const int B = q.size(0), Hq = q.size(1), Nq = q.size(2), D = q.size(3);
    const int Hkv = k.size(1), Nkv = k.size(2);
    // Positive extents FIRST: everything below divides by or indexes with these.
    TORCH_CHECK(B > 0 && Hq > 0 && Nq > 0 && D > 0,
                "flash_v4: q extents must all be positive, got [", B, ", ", Hq, ", ", Nq, ", ", D, "]");
    TORCH_CHECK(Hkv > 0 && Nkv > 0,
                "flash_v4: k/v extents must all be positive, got heads_kv=", Hkv, " seqlen_kv=", Nkv);
    TORCH_CHECK(k.size(0) == B && v.size(0) == B, "flash_v4: batch mismatch across q/k/v");
    TORCH_CHECK(v.size(1) == Hkv && v.size(2) == Nkv, "flash_v4: k and v must share [Hkv, Nkv]");
    TORCH_CHECK(k.size(3) == D && v.size(3) == D, "flash_v4: head_dim mismatch across q/k/v");
    TORCH_CHECK(Hq % Hkv == 0, "flash_v4: heads_q must be divisible by heads_kv (MHA/GQA/MQA); got ",
                Hq, " % ", Hkv);
    check_head_dim(D);
    TORCH_CHECK(!causal || Nq == Nkv,
                "flash_v4: causal masking requires seqlen_q == seqlen_kv (square self-attention); got ",
                Nq, " != ", Nkv, " (envelope, prd.md §7)");

    // Launch on the tensors' device, not merely the ambient current device.
    const c10::cuda::CUDAGuard device_guard(q.device());
    auto o = torch::empty_like(q);
    const float scale = 1.0f / std::sqrt((float)D);
    if (q.scalar_type() == torch::kHalf)
        launch_by_arm<__half>(arm, q, k, v, o, B, Hq, Hkv, Nq, Nkv, D, scale, causal);
    else if (q.scalar_type() == torch::kBFloat16)
        launch_by_arm<__nv_bfloat16>(arm, q, k, v, o, B, Hq, Hkv, Nq, Nkv, D, scale, causal);
    else
        TORCH_CHECK(false, "flash_v4: only fp16 and bf16 are supported (fp32 is the oracle's job)");

    TORCH_CHECK(cudaGetLastError() == cudaSuccess, "flash_v4: kernel launch failed");
    return o;
}

// The shipped path. `kDefaultArm` is the committed lever; if a later measurement shows a different
// softmax arm faster AND within the frozen tolerance, this constant is the one line that changes.
torch::Tensor forward(torch::Tensor q, torch::Tensor k, torch::Tensor v, bool causal) {
    return forward_with_arm(std::move(q), std::move(k), std::move(v), causal, kDefaultArm);
}

// ---------------------------------------------------------------------------------------------------
// Read-only introspection. Used only by tests and the evidence scripts, which assert *properties* rather
// than scanning this file for an `expf` (EV-37). No kernel is launched except by the shared-memory query,
// which needs a device only to read the driver's own accounting.
// ---------------------------------------------------------------------------------------------------

// All six names, including the unimplemented ones: the selector map is how a test discovers the arm set,
// and hiding an arm until it works would make "the panel is complete" unfalsifiable.
std::map<std::string, int64_t> arm_ids() {
    std::map<std::string, int64_t> out;
    for (int i = 0; i < kNumArms; i++) out[kArms[i].name] = i;
    return out;
}

// (softmax kind, stages, layout id, implemented) for an arm, so a test can enumerate the matrix without
// restating it. Range-checked only — describing an unimplemented arm is the point.
std::map<std::string, int64_t> arm_info(int64_t arm) {
    check_arm_range(arm);
    return {{"softmax", (int64_t)kArms[arm].softmax}, {"stages", kArms[arm].stages},
            {"layout", kArms[arm].layout}, {"implemented", kArms[arm].implemented ? 1 : 0},
            {"is_async", 1}};
}

int64_t tile_rows() { return BC; }

// The STATIC shared memory one arm's kernel actually allocates, read out of the driver rather than
// computed from `sizeof`. The distinction is load-bearing and it is what a `sizeof`-style model gets
// wrong: the static shared-memory allocation granularity on sm_120 is 128 B, and a declaration that
// ptxas proves dead is charged 0. v4 declares no static shared memory at all, so the expected answer is
// 0 for every arm — which is a claim worth reading from the driver rather than assuming, because it is
// one of the three terms the occupancy figure below rests on (S5 external review, F-10).
template <typename T, int D, typename L, SoftmaxKind K>
int64_t static_smem_of() {
    using Softmax = typename fa5090::SelectSoftmax<K>::type;
    cudaFuncAttributes attr{};
    const cudaError_t e = cudaFuncGetAttributes(&attr, flash_v4_kernel<T, D, L, Softmax>);
    TORCH_CHECK(e == cudaSuccess, "flash_v4: cudaFuncGetAttributes failed while measuring static shared "
                "memory: ", cudaGetErrorString(e), ". This query needs a usable CUDA device.");
    return (int64_t)attr.sharedSizeBytes;
}

template <typename L, SoftmaxKind K>
int64_t static_smem_by_head_dim(int D) {
    return D == 64 ? static_smem_of<__half, 64, L, K>()
                   : static_smem_of<__half, 128, L, K>();
}

// Static shared memory is a property of the *instantiation*, so this switch mirrors `launch_by_arm`'s. A
// second hand-written enumeration of `kArms` is a cost; it is paid rather than avoided because the
// alternative — deriving the figure from the arm's kind — is exactly the model F-10 found wrong.
// `-Wswitch` flags an omission here at compile time and the static_assert pins the set size, the same two
// guards `launch_by_arm` relies on. Only `__half` is queried: the staging path is typed by element
// *width*, so the bf16 instantiation allocates the same static bytes.
int64_t arm_static_smem_bytes(int64_t arm, int D) {
    using XS = fa5090::XorSwizzle;
    switch (arm) {
        case kPrecise:      return static_smem_by_head_dim<XS, SoftmaxKind::Precise>(D);
        case kFastExp2:     return static_smem_by_head_dim<XS, SoftmaxKind::FastExp2>(D);
        case kDeferRescale: return static_smem_by_head_dim<XS, SoftmaxKind::DeferRescale>(D);
        case kCombined:     return static_smem_by_head_dim<XS, SoftmaxKind::Combined>(D);
        case kOverlap:      return static_smem_by_head_dim<XS, SoftmaxKind::Overlap>(D);
        case kAblateExp:    return static_smem_by_head_dim<XS, SoftmaxKind::AblateExp>(D);
    }
    static_assert(kNumArms == kAblateExp + 1,
                  "kArms and arm_static_smem_bytes's switch must enumerate the same set of arms");
    TORCH_CHECK(false, "flash_v4: unhandled arm ", arm, " in the static shared-memory query");
    return 0;
}

int64_t device_attr(cudaDeviceAttr which, const char* what) {
    int dev = 0, value = 0;
    TORCH_CHECK(cudaGetDevice(&dev) == cudaSuccess,
                "flash_v4: no current CUDA device, so ", what, " cannot be read from the driver");
    const cudaError_t e = cudaDeviceGetAttribute(&value, which, dev);
    TORCH_CHECK(e == cudaSuccess, "flash_v4: cudaDeviceGetAttribute(", what, ") failed: ",
                cudaGetErrorString(e));
    return (int64_t)value;
}

// Per-CTA shared-memory accounting for an arm. Separate quantities, deliberately not one "total":
//
//   dynamic        what the launch REQUESTS (`launch__shared_mem_per_block_dynamic`).
//   total          the figure the launch-time ceiling check uses. Equal to `dynamic` in v4, which has no
//                  barrier objects; kept as its own key because v3's evidence reports it and the two
//                  versions' accounting is read side by side.
//   ceiling/fits   the 99 KB per-BLOCK limit, and whether this arm may launch at all.
//   static         what ptxas declared and the driver charges, from `cudaFuncGetAttributes`.
//   reserved       the flat driver reservation per block (`cudaDevAttrReservedSharedMemoryPerBlock`).
//   allocated      dynamic + static + reserved == `launch__shared_mem_per_block_allocated`. This is the
//                  OCCUPANCY-relevant figure, and the one an occupancy claim must be made from: `total`
//                  cannot see the static allocation or the driver reservation, and in S4 those two terms
//                  (1,152 B) were larger than the margin the conclusion turned on (256 B).
//   per_sm_budget  `cudaDevAttrMaxSharedMemoryPerMultiprocessor` (102,400 B on GB202), a per-SM budget —
//                  distinct from `ceiling`, which is per block.
//   ctas_per_sm    per_sm_budget / allocated, i.e. `launch__occupancy_limit_shared_mem`. 0 means the arm
//                  cannot launch at all.
std::map<std::string, int64_t> arm_smem_bytes(int64_t arm, int64_t head_dim) {
    check_arm(arm);
    check_head_dim(head_dim);
    const int D = narrow(head_dim, "head_dim");
    const int64_t dyn = (int64_t)arm_smem_request(arm, D);
    const int64_t stat = arm_static_smem_bytes(arm, D);
    const int64_t reserved = device_attr(cudaDevAttrReservedSharedMemoryPerBlock, "reserved smem/block");
    const int64_t budget = device_attr(cudaDevAttrMaxSharedMemoryPerMultiprocessor, "smem/SM budget");
    const int64_t allocated = dyn + stat + reserved;
    return {{"dynamic", dyn}, {"total", dyn},
            {"ceiling", (int64_t)SMEM_CEILING}, {"fits", (dyn < (int64_t)SMEM_CEILING) ? 1 : 0},
            {"static", stat}, {"reserved", reserved}, {"allocated", allocated},
            {"per_sm_budget", budget}, {"ctas_per_sm", allocated > 0 ? budget / allocated : 0}};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("forward", &forward,
          "v4 attention forward. Uses the REGISTERED softmax arm — kDefaultArm, currently `fast_exp2`: "
          "ex2.approx.ftz.f32 with log2(e) folded into the host-side score scale. It moved from `precise` "
          "when the human decision gate passed, so this entry point is an APPROXIMATING kernel and is no "
          "longer bitwise v3; arm 0 still is, and is reachable through forward_with_arm(). Inherited from "
          "v3 unchanged: 16 B cp.async staging at depth 1, XOR-swizzled shared memory, "
          "mma.sync.m16n8k16 + ldmatrix, fp32 accumulators. Query default_arm_name() rather than assuming.");
    m.def("forward_with_arm", &forward_with_arm,
          "v4 attention forward with an explicit softmax arm; see arm_ids(). All six are implemented. Arm 0 "
          "is S4's precise expf and remains the in-binary control (bitwise v3); arm 5 is the exponential "
          "ablation and is NOT numerically correct");
    // The single source of truth for "what does this binary actually ship", exported so documentation gates
    // can DERIVE the answer instead of restating it. External review F-04: the registered arm was stated in
    // a kernel constant, three test/driver constants, three docstrings, a handoff and three artifacts — and
    // when the decision gate moved it, several went stale in different directions, including a handoff that
    // contradicted itself twice in one file.
    m.def("default_arm_id", []() { return (int64_t)kDefaultArm; },
          "the arm id forward() uses — kDefaultArm. Derive, do not assume");
    m.def("default_arm_name", []() { return std::string(kArms[kDefaultArm].name); },
          "the arm NAME forward() uses. The single source of truth for the shipped-arm claim");
    m.def("arm_ids", &arm_ids, "map of softmax-arm name -> selector value (all six, all implemented)");
    m.def("arm_info", &arm_info, "softmax kind / stages / layout / implemented flag for one arm");
    m.def("tile_rows", &tile_rows, "BC, the key-block row count");
    m.def("arm_smem_bytes", &arm_smem_bytes,
          "per-CTA shared-memory accounting for an arm: dynamic (what the launch requests) against the "
          "99 KB per-BLOCK ceiling (fits), and separately dynamic + static + reserved = allocated "
          "against the per-SM budget, with the ctas_per_sm that implies");
}
