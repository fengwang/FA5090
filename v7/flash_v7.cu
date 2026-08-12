// v5 — v4's kernel with ONE THEME changed: how work is spread over the machine.
//
// v4 is correct, ships `fast_exp2`, and leaves a machine that is 82.66 % busy while it is running and 72.41 %
// busy over elapsed time (`profile/s5/v4_ncu.json`). Those are two different losses:
//
//   * 17.3 % of the tensor pipe's capacity is idle WHILE THE SM RUNS — too few warps to cover the softmax.
//     Measured occupancy is 15.69 % of 48 warps, i.e. 8 warps/SM, and the limit at D=128 is BOTH shared memory
//     (49,152 B -> 2 CTAs) and registers (171, where 168 would allow 3).
//   * 12.4 % of elapsed time the SM has NO resident warps at all — the grid does not fill or does not balance.
//     `launch__waves_per_multiprocessor` is 3.0118 at N=2048 (a fourth wave carrying four CTAs), and at N=512
//     the grid is 256 CTAs against 340 slots.
//
// So "fill the machine" is two quantities with two different limits: warps per SM, bounded by the register file,
// and SMs with work, bounded by the grid. v5 attacks both, plus the third thing the same measurement exposed —
// causal delivers 81 % of non-causal's efficiency, and the block skip that was supposed to explain that has
// existed since v2 and has never been measured.
//
// ---------------------------------------------------------------------------------------------------
// What is inherited, and what INV-3 costs here
// ---------------------------------------------------------------------------------------------------
// `mma_sm120.cuh`, `cp_async.cuh` and `smem_layout.cuh` are **byte-identical** copies of v4's (asserted by
// `tests/core/test_v5_scope.py`), as v4's three were of v3's. One layout: `XorSwizzle`, S3's lever. One staging
// policy: 16 B `cp.async`, single-buffered, S4's lever — settled *against* the arm S4 set out to ship, which is
// why it is depth 1. One exponential: `ex2.approx.ftz.f32` with log2(e) folded into the host-side score scale,
// which is v4's `kDefaultArm` and the arm the human decision gate registered. No TMA (D-2 was answered in S4).
//
// The contract grants this session a THEME rather than a lever — "one theme: filling the machine (autotune +
// skip + persistent), diffable vs v4" — and it is the only session where it does. What keeps the deltas
// attributable is that every lever is a separately selectable configuration of ONE binary, and that the baseline
// configuration is asserted BITWISE equal to v4 over the whole envelope, exactly as v4's arm 0 was asserted
// bitwise equal to v3.
//
// ---------------------------------------------------------------------------------------------------
// The axes, and why each is where it is
// ---------------------------------------------------------------------------------------------------
// TEMPLATE (a change of register extent, so it cannot be runtime):
//   * `Tile` — BR, BC, WARPS. `oacc[D/8][4]` and `sacc[BC/8][4]` are register-resident and fully unrolled by
//     design (E-8, E-13); runtime extents would push them to local memory and undo v1..v4. Six tiles x 2 dtypes
//     x 2 head dims = **24 instantiations**, exactly v4's count.
//
// RUNTIME (loop bounds and CTA-uniform predicates only — which is what v4's `causal` bool already is):
//   * `sched_kind`  — Grid / Persistent / SplitKv.
//   * `item_order`  — Linear / HeaviestFirst. Separate from `sched_kind` so "persistence helped" and "ordering
//                     helped" are two measurements.
//   * `splits`      — the split-KV factor.
//   * `causal_policy` — Off / Inherited / Tiered / TieredNarrow. `Off` is the control that has never existed.
//   * `rescale_skip`  — S5's `defer_rescale`, re-run at whatever occupancy this session reaches. S5 measured
//                     -0.17 % and recorded that it could turn positive at higher occupancy; as a runtime bool
//                     it costs zero instantiations, so re-running it is free.
//   * `l2_hint`     — the `.L2::256B` staging variant (D-3's second form).
//   * `coverage_mode` — the EV-20 counter path. Never reachable from `forward`.
//
// Templating the four runtime axes as well would be 216 instantiations, and the binding cost is not compile time
// but EVIDENCE: `profile/s6/regcheck_v5.py`, the SASS census and the per-configuration shared-memory accounting
// all iterate instantiations, and v4's 24 already dominate the test suite's runtime.
//
// ---------------------------------------------------------------------------------------------------
// Shared memory (E-3, R-18, EV-21)
// ---------------------------------------------------------------------------------------------------
// Per CTA: `(BR + 2*BC) * D * 2` bytes, derived from the layout's row pitch rather than from a literal, so it
// stays correct as the tile varies. At D=128: T0 49,152 -> 2 CTAs/SM; T1 32,768 -> 3; T2 24,576 -> 4;
// T3 65,536 -> 1; T4 49,152 -> 2; T5 81,920 -> 1. The 99 KB per-block ceiling check is a hard refusal, not an
// occupancy input: a launch that does not fit must decline rather than run degraded.
#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <climits>
#include <cmath>
#include <map>
#include <string>
#include <type_traits>
#include <vector>

#include "cp_async.cuh"
#include "mma_sm120.cuh"
#include "schedule.cuh"
#include "smem_layout.cuh"
#include "softmax.cuh"

// ---------------------------------------------------------------------------------------------------
// THE SEARCH BUILD (phase 3), and why it is a macro rather than a second source file.
//
// Phase 3 runs an autonomous compile-measure loop over this one file, hundreds of iterations deep, so COMPILE
// wall clock is a first-class cost. The inherited v5 dispatch instantiates 6 tiles x 2 dtypes x 2 head dims x
// 2 feature sets = 48 kernels, plus the fp16-only coverage pass, and the frozen phase-3 configuration uses
// exactly ONE of the (dtype, head_dim) cells: bfloat16 at head_dim 128, causal.
//
// `-DFA5090_V7_SEARCH=1` drops the cells that configuration cannot reach: fp16, head_dim 64, and the fp16-only
// coverage pass. 48 instantiations become 12 (6 tiles x 1 dtype x 1 head dim x 2 feature sets). Every runtime
// axis the search actually turns — tile, scheduler kind, item order, splits, causal policy, rescale skip, L2
// policy — is untouched, so the search build spans the same configuration space as the full build over the
// frozen shape.
//
// A macro rather than a fork because a fork is a second thing to keep correct: the search build must be the
// SAME kernel or its measurements do not transfer. Every dropped path becomes a fail-closed `TORCH_CHECK`
// rather than a silent fallback, so using the search build off-frozen-shape raises instead of quietly
// measuring something else. `FA5090_V7_SEARCH=0` (the default, and what the full build compiles) is
// behaviourally identical to v5.
// ---------------------------------------------------------------------------------------------------
#ifndef FA5090_V7_SEARCH
#define FA5090_V7_SEARCH 0
#endif

namespace {

using fa5090_v7::ItemOrder;
using fa5090_v7::ldmatrix_elem_index;
using fa5090_v7::ldmatrix_x4;
using fa5090_v7::MaskMode;
using fa5090_v7::MmaTraits;
using fa5090_v7::SchedKind;
using fa5090_v7::SchedShape;
using fa5090_v7::Softmax;
using fa5090_v7::staging_elem_index;
using fa5090_v7::WorkItem;

constexpr size_t ELEM_BYTES = 2;                       // fp16 and bf16 alike; the layout is typed by width
constexpr size_t SMEM_CEILING = 99u * 1024u;           // E-3: the portable sm_120 per-block ceiling, 101,376 B
constexpr int WINDOW_HALVES = fa5090_v7::kLaneHalves;     // 8 halves = 16 B = one cp.async window

// ---------------------------------------------------------------------------------------------------
// The tile, as a type. `WARPS = BR / 16` is not a free parameter: warp w owns query rows [16w, 16w+16), which
// is the m16 operand shape of `mma.sync.aligned.m16n8k16`. Decoupling them would mean splitting the BC
// dimension across warps and adding a cross-warp softmax reduction — a different session's lever.
//
// `MIN_CTAS` is the second argument to `__launch_bounds__`, i.e. the CTAs-per-SM the compiler must keep
// feasible. It is the ONLY way this session reaches a register target, and it is per instantiation and visible
// in the diff — which is why `-maxrregcount` is banned from the build (it would apply to all 24 at once,
// including the configuration whose job is to be bitwise v4).
// ---------------------------------------------------------------------------------------------------
template <int BR_, int BC_, int MIN_CTAS_>
struct TileCfg {
    static constexpr int BR = BR_;
    static constexpr int BC = BC_;
    static constexpr int WARPS = BR_ / 16;
    static constexpr int NTHREADS = WARPS * 32;
    static constexpr int MIN_CTAS = MIN_CTAS_;
    static_assert(BR_ % 16 == 0, "BR must be a whole number of m16 row-tiles");
    static_assert(BC_ % 16 == 0, "BC must tile the k16 / n8 fragment grid");
    static_assert(WARPS >= 1 && WARPS <= 32, "warps per CTA out of range");
};

// The six built tiles. `MIN_CTAS` is chosen as the CTAs-per-SM the shared-memory budget already permits, so the
// register file is asked for exactly what would otherwise be wasted:
//   T0 64x64  : 2 CTAs from smem; MIN_CTAS 1 leaves the compiler unconstrained, so this reproduces v4's 171.
//   T1 64x32  : 3 CTAs from smem (32,768 B); MIN_CTAS 3 forces <= 168 regs/thread, which is the hypothesis.
//   T2 32x32  : 4 CTAs from smem, only 2 warps each — same warps/SM as T0 by a different route.
//   T3 128x64 : 1 CTA, 8 warps; same warps/SM as T0 with half the K/V staging per output row.
//   T4 128x32 : 2 CTAs x 8 warps = 16 warps/SM IF the compiler reaches 128 regs. The stretch; a spill here is a
//               first-class finding (R-17), not a failure.
//   T5 64x128 : 1 CTA, 4 warps. The negative control — deliberately fewer warps, so "more shared memory per CTA
//               costs occupancy" is measured rather than asserted.
using Tile64x64  = TileCfg<64, 64, 1>;
using Tile64x32  = TileCfg<64, 32, 3>;
using Tile32x32  = TileCfg<32, 32, 4>;
using Tile128x64 = TileCfg<128, 64, 1>;
using Tile128x32 = TileCfg<128, 32, 2>;
using Tile64x128 = TileCfg<64, 128, 1>;

enum TileId : int64_t { kT64x64 = 0, kT64x32 = 1, kT32x32 = 2, kT128x64 = 3, kT128x32 = 4, kT64x128 = 5 };
constexpr int kNumTiles = 6;

// Selectors crossing the Python boundary. `tests/gpu/test_v5*.py` pin these values, so renumbering fails a test
// rather than silently probing a different configuration.
enum CausalPolicy : int64_t {
    kCausalOff = 0,           // no block skip at all. Correct, deliberately slower. THE CONTROL.
    kCausalInherited = 1,     // v4's `n_eff` skip, per-element mask on every computed block.
    kCausalTiered = 2,        // + per-block MaskMode: interior blocks emit no mask instruction.
    kCausalTieredNarrow = 3,  // + per-warp skip of fully-masked key n-tiles in the diagonal block.
};
constexpr int kNumCausalPolicies = 4;

enum L2Policy : int64_t {
    kL2Off = 0,
    kL2PersistWindow = 1,            // host-only: a stream access-policy window. Changes NO instruction.
    kL2PersistWindowSectorHint = 2,  // + `.L2::256B` on the staging copies (a second staging loop).
};
constexpr int kNumL2Policies = 3;

// What the shipped `forward` does. Populated from the measured search (`profile/s6/v5_autotune.json`) by the
// selector below; until that search has run, the baseline configuration is the default, which is bitwise v4.
// Anything that pins the shipped configuration must move with `select_config` — `tests/gpu/test_v5.py`,
// `tests/core/test_v5_evidence.py` and `profile/s6/profile_v5.py` all derive it from `default_config()` rather
// than restating it, so there is one source of truth (S5 external review F-04).

// ---------------------------------------------------------------------------------------------------
// FEATURE SETS, and they are a measured correction to this session's own first design.
//
// v5's four scheduling levers began as pure runtime arguments, on the reasoning that none of them changes a
// fragment extent so none of them needs an instantiation. That reasoning is right about registers and wrong
// about code, and the measurement said so: the baseline configuration was **bitwise v4 and 13 % slower** at the
// primary config, 23 % slower at D=64, 0 of 8 paired alternations won. `cuobjdump`: **3,200** SASS instructions
// against v4's **1,408**.
//
// Where it went: three static `MaskMode` specialisations of the hottest loop, two staging loops for the L2
// hint, two epilogues for the split path, and a per-warp `break` inside loops that exist to be unrolled — and
// the compiler duplicated the pack and PV work that follows the mask switch into each of its branches. Every
// instantiation paid for every optional path, including the ones it never takes.
//
// So the axes stay runtime-SELECTABLE and become compile-time PRESENT. Two sets:
//
//   * `FeatLean`  — no tiered mask (one `MaskMode::Runtime` specialisation, v4's exact expression), no narrow
//                   bound, no split epilogue, no L2-hint staging. This is what the baseline configuration and
//                   every pure tile/scheduler configuration compiles to, and its body should be v4's size.
//   * `FeatFull`  — everything. What a configuration that actually uses an optional path compiles to.
//
// 6 tiles x 2 dtypes x 2 head dims x 2 feature sets = **48 instantiations**, double v4's 24. That is the price,
// and it buys two things: the baseline stops paying for levers it does not use, and `FeatLean` against
// `FeatFull` at the same tile IS the measurement of what the optional paths cost — an in-binary arm rather than
// a second build (EV-53, EV-61).
//
// The general lesson: making an axis a runtime argument does not make it free. It makes it free of
// INSTANTIATIONS and charges the difference to code size in every one of them.
// ---------------------------------------------------------------------------------------------------
struct FeatLean {
    static constexpr bool kTieredMask = false;
    static constexpr bool kNarrow = false;
    static constexpr bool kSplit = false;
    static constexpr bool kL2Hint = false;
    static constexpr const char* name() { return "lean"; }
};

struct FeatFull {
    static constexpr bool kTieredMask = true;
    static constexpr bool kNarrow = true;
    static constexpr bool kSplit = true;
    static constexpr bool kL2Hint = true;
    static constexpr const char* name() { return "full"; }
};

// Which set a configuration NEEDS. A configuration that uses no optional path must resolve to `FeatLean`, or the
// whole point is lost; a test asserts exactly that for the baseline.
constexpr bool needs_full_features(int64_t causal_policy, int64_t splits, int64_t l2_policy) {
    return causal_policy >= 2 || splits > 1 || l2_policy == 2;
}

// Everything the kernel needs that is not a template parameter. Passed by value; POD.
struct RunCfg {
    int sched_kind;
    int item_order;
    int splits;
    int causal_policy;
    int rescale_skip;
    int l2_hint;
    int coverage_mode;
    long total_items;
};

// ---------------------------------------------------------------------------------------------------
// Staging. v3's "issue; commit; wait", with ONE change: the Q and K/V passes carry their own window counts.
//
// v4 declared a single `WINDOWS_PER_TILE = BC * D / WINDOW_HALVES` for both passes and guarded the sharing with
// `static_assert(BR == BC)` (flash_v4.cu:177-178). Its message named two blockers to a non-square tile; only one
// is real. `staging_elem_index<L>(w, D)` derives its row as `w / (D / kLaneHalves)`
// (smem_layout.cuh:188-191) and never sees BR or BC, so it serves both passes unchanged. Splitting the count is
// therefore the whole of the fork, and it lives here rather than in a header — which is why all three inherited
// headers are byte-identical copies.
// ---------------------------------------------------------------------------------------------------
template <typename T>
struct StageCtx {
    T* qs;
    T* kvs;
    const T* q;
    const T* k;
    const T* v;
    long q_base;
    long kv_base;
    int Nq;
    int Nkv;
    int q_row0;
    int tid;
};

// One 16 B window with the `.L2::256B` prefetch qualifier. Written here rather than in `cp_async.cuh` so that
// header stays a byte-identical copy: a PTX qualifier cannot be a runtime value, so the hinted form has to be a
// second instruction, and the choice between them is a CTA-uniform branch OUTSIDE the window loop.
template <bool ZeroFill>
__device__ __forceinline__ void cp_async_16b_l2hint(void* dst, const void* src) {
    const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
    if (ZeroFill) {
        asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], %2, %3;"
                     :: "r"(s), "l"(src), "n"(16), "n"(0) : "memory");
    } else {
        asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], %2, %3;"
                     :: "r"(s), "l"(src), "n"(16), "n"(16) : "memory");
    }
}

template <typename T, int D, typename L, typename Tile>
struct CpAsyncStage {
    static constexpr int kStages = 1;
    static constexpr int RH = L::row_halves(D);
    static constexpr int Q_WINDOWS = Tile::BR * D / WINDOW_HALVES;
    static constexpr int KV_WINDOWS = Tile::BC * D / WINDOW_HALVES;
    static constexpr int NTHREADS = Tile::NTHREADS;

    StageCtx<T> c;

    // One window per lane, strided by the CTA. The iteration space is the *logical* tile, so the global read
    // pattern is byte-for-byte independent of L and only the destination address is permuted.
    __device__ void stage_q() {
        for (int w = c.tid; w < Q_WINDOWS; w += NTHREADS) {
            const int r = w / (D / WINDOW_HALVES), e = (w % (D / WINDOW_HALVES)) * WINDOW_HALVES;
            const int row = c.q_row0 + r;
            // Clamp, then zero-fill. Address validity is a property of this arithmetic, not of the instruction
            // declining to read what it was told to ignore.
            const long src_row = (row < c.Nq) ? row : (long)(c.Nq - 1);
            T* dst = &c.qs[staging_elem_index<L>(w, D)];
            const T* src = &c.q[c.q_base + src_row * D + e];
            if (row < c.Nq) fa5090_v7::cp_async_16b<false>(dst, src);
            else            fa5090_v7::cp_async_16b<true>(dst, src);
        }
    }

    template <bool L2HINT>
    __device__ void stage_kv_impl(int k0) {
        T* ks = c.kvs;
        T* vs = ks + Tile::BC * RH;
        for (int w = c.tid; w < KV_WINDOWS; w += NTHREADS) {
            const int r = w / (D / WINDOW_HALVES), e = (w % (D / WINDOW_HALVES)) * WINDOW_HALVES;
            const int key = k0 + r;
            const bool live = key < c.Nkv;
            const long src_row = live ? key : (long)(c.Nkv - 1);
            const int dst = staging_elem_index<L>(w, D);
            const T* ksrc = &c.k[c.kv_base + src_row * D + e];
            const T* vsrc = &c.v[c.kv_base + src_row * D + e];
            if (live) {
                if constexpr (L2HINT) {
                    cp_async_16b_l2hint<false>(&ks[dst], ksrc);
                    cp_async_16b_l2hint<false>(&vs[dst], vsrc);
                } else {
                    fa5090_v7::cp_async_16b<false>(&ks[dst], ksrc);
                    fa5090_v7::cp_async_16b<false>(&vs[dst], vsrc);
                }
            } else {
                if constexpr (L2HINT) {
                    cp_async_16b_l2hint<true>(&ks[dst], ksrc);
                    cp_async_16b_l2hint<true>(&vs[dst], vsrc);
                } else {
                    fa5090_v7::cp_async_16b<true>(&ks[dst], ksrc);
                    fa5090_v7::cp_async_16b<true>(&vs[dst], vsrc);
                }
            }
        }
    }

    // `HINTABLE` is the feature set's `kL2Hint`. When it is false only the unhinted loop is emitted, so a
    // configuration that does not use the `.L2::256B` variant does not carry a second copy of the staging loop.
    template <bool HINTABLE>
    __device__ void stage_kv(int k0, bool l2_hint) {
        if constexpr (HINTABLE) {
            // One CTA-uniform branch per key block, outside the window loop, so both staging loops are
            // internally uniform and neither pays per window for the other's existence.
            if (l2_hint) stage_kv_impl<true>(k0);
            else         stage_kv_impl<false>(k0);
        } else {
            stage_kv_impl<false>(k0);
        }
    }

    __device__ void commit() { fa5090_v7::cp_async_commit(); }
    __device__ void wait_q() { fa5090_v7::cp_async_wait_group<0>(); }
    __device__ void wait() { fa5090_v7::cp_async_wait_group<0>(); }
};

// ---------------------------------------------------------------------------------------------------
// The kernel. Written once for every tile; the theme's four levers are runtime values.
//
// `blockIdx` is flattened to a work-item index and everything else comes from `schedule.cuh`'s pure functions,
// so the host can prove exact-once coverage over the whole envelope without a GPU (EV-20, R-11) and a counter
// pass proves this code reads the same model.
// ---------------------------------------------------------------------------------------------------
template <typename T, int D, typename L, typename Tile, typename Feat>
__global__ __launch_bounds__(Tile::NTHREADS, Tile::MIN_CTAS)
void flash_v7_kernel(const T* __restrict__ q, const T* __restrict__ k, const T* __restrict__ v,
                     T* __restrict__ o,
                     float* __restrict__ o_part, float* __restrict__ ml_part,
                     int* __restrict__ coverage,
                     int Nq, int Nkv, int Hq, int Hkv, int B, float scale, bool causal, RunCfg rc) {
    using Tr = MmaTraits<T>;
    using Stage = CpAsyncStage<T, D, L, Tile>;
    constexpr int BR = Tile::BR, BC = Tile::BC;
    constexpr int NT_S = BC / 8;      // score n-tiles (8 keys each)
    constexpr int NK_QK = D / 16;     // QK^T k-steps (16 head-dim elements each)
    constexpr int NT_O = D / 8;       // output n-tiles (8 head-dim columns each)
    constexpr int NK_PV = BC / 16;    // PV k-steps (16 keys each)
    constexpr int RH = L::row_halves(D);
    static_assert(D % 16 == 0, "head_dim must tile the k16 / n8 fragment grid");
    // The swizzle XORs bits 3..5 of the column index, so a head dim that is not a multiple of 64 would let
    // `c ^ mask` escape its 64-half block, and the mod-128 bank argument needs 2D % 128 == 0.
    static_assert(D % 64 == 0, "head_dim must be a multiple of 64 for the swizzle to stay in-row");

    extern __shared__ __align__(128) char smem_raw[];
    T* Qs = reinterpret_cast<T*>(smem_raw);
    T* KVs = Qs + BR * RH;

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    // This lane's slot in the mma C/accumulator layout: two rows (8 apart) and one adjacent column pair.
    const int row_lo = warp * 16 + (lane >> 2);
    const int col_pair = (lane & 3) * 2;

    const SchedShape shape{Nq, Nkv, Hq, Hkv, BR, BC};
    const SchedKind kind = (SchedKind)rc.sched_kind;
    const ItemOrder order = (ItemOrder)rc.item_order;
    const bool skip_rescale = rc.rescale_skip != 0;
    const bool l2_hint = rc.l2_hint != 0;

    // The flat CTA index and the grid-wide stride. For `Grid` and `SplitKv` the grid is exactly the item count,
    // so the loop below runs once and this reduces to v4's mapping; for `Persistent` the grid is sized to the
    // machine and the stride is what makes coverage complete.
    const long stride = (long)gridDim.x * (long)gridDim.y * (long)gridDim.z;
    const long first = (long)blockIdx.x + (long)blockIdx.y * (long)gridDim.x
                     + (long)blockIdx.z * (long)gridDim.x * (long)gridDim.y;

    // The block skip is a property of the SCHEDULE, not a second decision made in the loop below.
    //
    // The first version of this kernel computed `decode`'s range and then OVERRODE it for
    // `causal_policy == Off`, which gave the key-block range two sources of truth — and the EV-20 coverage
    // counter read the wrong one, so a mutant editing only the loop bound was invisible to it (the correctness
    // review's finding 1). Folding the policy into the `causal` flag `decode` already takes leaves exactly one
    // source: `Off` means "enumerate as though the mask did not permit a skip", which is what the control arm is.
    // The MASK still sees the real `causal` — that is a different question and it is asked separately below.
    const bool causal_skip = causal && rc.causal_policy != kCausalOff;

    for (long it = first; it < rc.total_items; it += stride) {
        const WorkItem w = fa5090_v7::decode(it, shape, B, causal_skip, kind, order, rc.splits);

        // A WAR hazard the grid version cannot have, and the reason this barrier exists.
        //
        // With one item per CTA, nothing follows the k-block loop. With several, item n+1's `stage_q` writes the
        // Q buffer that item n's warps read into `qf`. The k-block loop's trailing `__syncthreads()` covers the
        // usual case, but an item whose key range is EMPTY (a causal split with fewer live blocks than splits)
        // never enters that loop, so the only barrier between the two items would be the one after `wait_q` —
        // which is already too late. One barrier per item, amortised over its key blocks.
        __syncthreads();

        const int hkv = fa5090_v7::kv_head_of(w.hq, Hq, Hkv);
        const long q_base = ((long)w.b * Hq + w.hq) * (long)Nq * D;
        const long kv_base = ((long)w.b * Hkv + hkv) * (long)Nkv * D;
        const int q_row0 = w.q_tile * BR;
        const int qi[2] = {q_row0 + row_lo, q_row0 + row_lo + 8};

        Stage stage{StageCtx<T>{Qs, KVs, q, k, v, q_base, kv_base, Nq, Nkv, q_row0, tid}};
        stage.stage_q();
        stage.commit();
        stage.wait_q();
        __syncthreads();

        // Q's A-fragments are loop-invariant across key blocks: load once, keep in registers.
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

        // The key-block range comes from the schedule and from nowhere else, so the block skip, the split slice
        // and the `Off` control are one expression rather than three code paths. It depends only on the item
        // index and the kernel's scalar arguments, so it is CTA-uniform — non-uniformity here would put the
        // barriers below inside a divergent predicate, which is what synccheck exists to catch.
        //
        // The EV-20 counter lives INSIDE this loop, on purpose. Counting `w.kb_lo .. w.kb_hi` before the loop
        // would measure what `decode` returned rather than what the kernel iterates, and a mutant changing this
        // `for` statement would leave the coverage pass bit-identical — a gate that proves the device LINKS
        // `schedule.cuh` rather than that it OBEYS it. `rc.coverage_mode` is a kernel argument, so the branch is
        // uniform across the whole launch and the `continue` skips the barriers below uniformly.
        const long cov_base = rc.coverage_mode
            ? (((long)w.b * Hq + w.hq) * fa5090_v7::q_tiles(Nq, BR) + w.q_tile)
              * fa5090_v7::num_blocks(Nkv, BC)
            : 0;

        // -----------------------------------------------------------------------------------------
        // exp15: SPLIT the key-block loop at the causal diagonal.
        //
        // exp10 gave interior blocks MaskMode::None via a per-block `mode` branch inside ONE loop
        // body. That costs in two places the split here removes: (1) a uniform compare+branch per
        // block, and (2) register pressure — the compiler must keep BOTH the None and Runtime
        // softmax specializations' live ranges in the single body, which is why t1's spill went
        // 8 -> 16 B after exp10 and t0 collapsed (185 -> 166.8). The split makes the mask mode a
        // compile-time constant per loop, so the interior loop (the ~1022 of 1024 blocks at the
        // frozen config) compiles with ONLY the None path live.
        //
        // The boundary is exact when causal && Nkv % BC == 0 && q_row0 % BC == 0 (both hold at the
        // frozen config and the reduced tier): needs_causal = k0 + BC - 1 > q_row0 is false exactly
        // for kb <= q_row0/BC - 1, so blocks [kb_lo, q_row0/BC) need no mask predicate and blocks
        // [q_row0/BC, kb_hi) are the diagonal/tail region. Everything else (non-causal, tail,
        // tiered mask) falls back to the original branched loop.
        //
        // A generic lambda with an integral_constant tag makes the mode a TYPE-level constant per
        // instantiation, so `if constexpr` eliminates the branch for real — a runtime int parameter
        // would rely on the compiler folding it, which is exactly what the split exists to not do.
        const bool can_split = !Feat::kTieredMask && causal && (Nkv % BC == 0) && (q_row0 % BC == 0);
        const int kb_split = can_split ? (q_row0 / BC < w.kb_hi ? q_row0 / BC : w.kb_hi) : w.kb_lo;

        auto block_body = [&](auto mm, int kb) {
            constexpr int M = decltype(mm)::value;
            stage.template stage_kv<Feat::kL2Hint>(kb * BC, l2_hint);
            stage.commit();
            stage.wait();
            __syncthreads();

            const int k0 = kb * BC;
            const T* Ks = KVs;
            const T* Vs = Ks + BC * RH;

            // ---- mask classification, CTA-uniform ------------------------------------------------
            const bool needs_tail = (k0 + BC > Nkv);
            const bool needs_causal = causal && (k0 + BC - 1 > q_row0);

            // ---- the per-warp diagonal n-tile bound ----------------------------------------------
            int nts_lim = NT_S;
            if constexpr (Feat::kNarrow) if (rc.causal_policy == kCausalTieredNarrow && needs_causal) {
                const int hi_row = q_row0 + warp * 16 + 15;
                const int t_cnt = (hi_row >= k0) ? ((hi_row - k0) / 8 + 1) : 0;
                const int pairs = (t_cnt + 1) / 2;
                nts_lim = pairs * 2 < NT_S ? pairs * 2 : NT_S;
            }

            // ---- S = Q K^T on the tensor cores ---------------------------------------------------
            float sacc[NT_S][4];
            #pragma unroll
            for (int t = 0; t < NT_S; t++) {
                #pragma unroll
                for (int j = 0; j < 4; j++) sacc[t][j] = 0.f;
            }
            #pragma unroll
            for (int j2 = 0; j2 < NT_S / 2; j2++) {
                if constexpr (Feat::kNarrow) { if (2 * j2 >= nts_lim) break; }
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

            // ---- the online softmax --------------------------------------------------------------
            // `M` is a compile-time constant here: the interior instantiation is MaskMode::None and
            // the diagonal instantiation is MaskMode::Runtime — no runtime branch between them.
            if constexpr (M == (int)MaskMode::None) {
                Softmax::apply<MaskMode::None, Feat::kNarrow>(
                    sacc, oacc, m, l, qi, scale, k0, col_pair, Nkv, causal, nts_lim, skip_rescale);
            } else {
                Softmax::apply<MaskMode::Runtime, Feat::kNarrow>(
                    sacc, oacc, m, l, qi, scale, k0, col_pair, Nkv, causal, nts_lim, skip_rescale);
            }

            // ---- P as mma A-fragments: a pure register relabeling ---------------------------------
            uint32_t pf[NK_PV][4];
            #pragma unroll
            for (int s = 0; s < NK_PV; s++) {
                if constexpr (Feat::kNarrow) { if (2 * s >= nts_lim) break; }
                pf[s][0] = Tr::pack(sacc[2 * s][0], sacc[2 * s][1]);          // rows 0-7 , k 0-7
                pf[s][1] = Tr::pack(sacc[2 * s][2], sacc[2 * s][3]);          // rows 8-15, k 0-7
                pf[s][2] = Tr::pack(sacc[2 * s + 1][0], sacc[2 * s + 1][1]);  // rows 0-7 , k 8-15
                pf[s][3] = Tr::pack(sacc[2 * s + 1][2], sacc[2 * s + 1][3]);  // rows 8-15, k 8-15
            }

            // ---- O += P V on the tensor cores ----------------------------------------------------
            #pragma unroll
            for (int d2 = 0; d2 < NT_O / 2; d2++) {
                #pragma unroll
                for (int s = 0; s < NK_PV; s++) {
                    if constexpr (Feat::kNarrow) { if (2 * s >= nts_lim) break; }
                    uint32_t r[4];
                    ldmatrix_x4<true>(r, &Vs[ldmatrix_elem_index<L>(s * 16, d2 * 16, lane, D)]);
                    const uint32_t b_lo[2] = {r[0], r[1]};   // head-dim cols 16*d2     .. +7
                    const uint32_t b_hi[2] = {r[2], r[3]};   // head-dim cols 16*d2 + 8 .. +15
                    Tr::mma(oacc[2 * d2], pf[s], b_lo);
                    Tr::mma(oacc[2 * d2 + 1], pf[s], b_hi);
                }
            }
            // Write-after-read: every warp must finish reading this stage before iteration kb+1 issues a copy
            // into it. `wait` orders the copy against the data landing, never against the previous consumer, so
            // this barrier is load-bearing and its removal is a mutant.
            __syncthreads();
        };

        if (rc.coverage_mode) {
            for (int kb = w.kb_lo; kb < w.kb_hi; kb++)
                if (tid == 0) atomicAdd(&coverage[cov_base + kb], 1);
        } else if (can_split) {
            // Interior blocks: no mask predicate at all, MaskMode::None as a compile-time constant.
            using NONE_TAG = std::integral_constant<int, (int)MaskMode::None>;
            using RUNTIME_TAG = std::integral_constant<int, (int)MaskMode::Runtime>;
            for (int kb = w.kb_lo; kb < kb_split; kb++) block_body(NONE_TAG{}, kb);
            for (int kb = kb_split; kb < w.kb_hi; kb++) block_body(RUNTIME_TAG{}, kb);
        } else {
            for (int kb = w.kb_lo; kb < w.kb_hi; kb++) {
                const int k0 = kb * BC;
                const bool needs_tail = (k0 + BC > Nkv);
                const bool needs_causal = causal && (k0 + BC - 1 > q_row0);
                const int mode = Feat::kTieredMask
                                     ? ((rc.causal_policy <= kCausalInherited)
                                            ? (causal ? 2 : 1)
                                            : (needs_causal ? 2 : (needs_tail ? 1 : 0)))
                                     : ((needs_causal || needs_tail) ? 3 : 0);
                if (mode == 0)      block_body(std::integral_constant<int, (int)MaskMode::None>{}, kb);
                else                block_body(std::integral_constant<int, (int)MaskMode::Runtime>{}, kb);
            }
        }

        // ---- epilogue ------------------------------------------------------------------------------
        // The counting pass computes no probabilities, so `l` is still 0 and `1 / l` would be inf. Uniform.
        if (rc.coverage_mode) continue;
        if constexpr (Feat::kSplit) if (rc.splits > 1 && kind == SchedKind::SplitKv) {
            // Unnormalised, fp32, plus (m, l) — the combine pass divides. Storing partials in `cfg.dtype` would
            // add a rounding the single-CTA path does not have, which would be a numerics change smuggled in as
            // a scheduling change.
            const long prow = (((long)w.split * B + w.b) * Hq + w.hq) * (long)Nq;
            #pragma unroll
            for (int h = 0; h < 2; h++) {
                if (qi[h] >= Nq) continue;
                const long obase = (prow + qi[h]) * D;
                #pragma unroll
                for (int t = 0; t < NT_O; t++) {
                    o_part[obase + t * 8 + col_pair + 0] = oacc[t][h * 2];
                    o_part[obase + t * 8 + col_pair + 1] = oacc[t][h * 2 + 1];
                }
                // `m` and `l` are uniform across a lane quad after the shuffle reductions, so one lane writes.
                if (col_pair == 0) {
                    ml_part[(prow + qi[h]) * 2 + 0] = m[h];
                    ml_part[(prow + qi[h]) * 2 + 1] = l[h];
                }
            }
        }
        if (!(Feat::kSplit && rc.splits > 1 && kind == SchedKind::SplitKv)) {
            // Normalise and store. Each lane holds two adjacent head-dim values per n-tile, so one packed
            // 32-bit store per (row, n-tile) suffices. Global, not shared — no layout involvement.
            #pragma unroll
            for (int h = 0; h < 2; h++) {
                if (qi[h] >= Nq) continue;
                const float inv_l = 1.f / l[h];   // l >= 1: every query has at least one unmasked key
                #pragma unroll
                for (int t = 0; t < NT_O; t++) {
                    T* dst = o + q_base + (long)qi[h] * D + t * 8 + col_pair;
                    *reinterpret_cast<uint32_t*>(dst) =
                        Tr::pack(oacc[t][h * 2] * inv_l, oacc[t][h * 2 + 1] * inv_l);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------------
// The split-KV combine. A second `__global__` in the SAME translation unit, so it shares one compiler
// invocation with the partial kernel and no second extension exists (EV-53, EV-61).
//
// Deterministic by construction: splits are merged in ascending index order, never in arrival order. That is the
// whole reason this is two launches rather than a last-CTA-arrives combine behind an atomic counter — cross-CTA
// ordering would make bitwise determinism something to argue rather than something to read.
// ---------------------------------------------------------------------------------------------------
template <typename T, int D>
__global__ void flash_v7_combine(const float* __restrict__ o_part, const float* __restrict__ ml_part,
                                 T* __restrict__ o, int Nq, int Hq, int B, int splits) {
    const int row = blockIdx.x, hq = blockIdx.y, b = blockIdx.z, d = threadIdx.x;
    if (row >= Nq || d >= D) return;

    // Pass 1: the global max over splits. Read redundantly by every thread — `splits` scalar loads against D
    // strided loads of the partial itself, so a shared-memory reduction would cost more than it saves.
    float mm = -INFINITY;
    #pragma unroll 1
    for (int s = 0; s < splits; s++) {
        const long base = (((long)s * B + b) * Hq + hq) * (long)Nq + row;
        const float ls = ml_part[base * 2 + 1];
        if (ls != 0.f) mm = fmaxf(mm, ml_part[base * 2 + 0]);
    }
    // Every split empty is unreachable for a shape the grid contains (split 0 always owns block 0 when any block
    // is live), but a `-inf` max would make every weight NaN rather than the answer 0. Guarded, not argued.
    if (mm == -INFINITY) {
        o[(((long)b * Hq + hq) * (long)Nq + row) * D + d] = MmaTraits<T>::from_f(0.f);
        return;
    }

    float acc = 0.f, lsum = 0.f;
    #pragma unroll 1
    for (int s = 0; s < splits; s++) {
        const long base = (((long)s * B + b) * Hq + hq) * (long)Nq + row;
        const float ls = ml_part[base * 2 + 1];
        // A causal split can own an empty key range when `live_blocks < splits`; its `l` is 0 and its `m` is
        // -inf, and including it would multiply a zero accumulator by exp(-inf - mm) = 0 — harmless — but it
        // would also feed -inf into a max that has already been taken. Skipped explicitly so the intent is
        // legible and the empty case is a tested path rather than an accident of arithmetic.
        if (ls == 0.f) continue;
        // Scores are carried in log2 domain (the host folds log2(e) into `scale`), so the correction is exp2 and
        // it is the same instruction the kernel's softmax uses.
        const float wgt = fa5090_v7::ex2_approx_ftz(ml_part[base * 2 + 0] - mm);
        lsum += ls * wgt;
        acc = fmaf(o_part[base * (long)D + d] * wgt, 1.f, acc);
    }
    // `1/l` then multiply, matching the single-CTA epilogue's `inv_l` rather than dividing, so the two paths
    // differ only by the reassociation the split itself forces.
    const float inv_l = (lsum != 0.f) ? 1.f / lsum : 0.f;
    // `from_f` rather than a cast: `__float2half` is the same round-to-nearest the single-CTA epilogue's
    // `__floats2half2_rn` performs, so the two paths differ only by the reassociation the split forces — not
    // additionally by a rounding mode.
    o[(((long)b * Hq + hq) * (long)Nq + row) * D + d] = MmaTraits<T>::from_f(acc * inv_l);
}

// ---------------------------------------------------------------------------------------------------
// Host: the configuration table, the shared-memory budget, dispatch, and the selector.
// ---------------------------------------------------------------------------------------------------

struct TileDesc {
    const char* name;
    int br, bc, warps, nthreads, min_ctas;
};

// The table IS the tile list. Keeping it as data rather than smeared across a switch is what lets the budget,
// the register report and the tests enumerate tiles without restating the set.
constexpr TileDesc kTiles[] = {
    {"t64x64",  64,  64, 4, 128, 1},
    {"t64x32",  64,  32, 4, 128, 3},
    {"t32x32",  32,  32, 2,  64, 4},
    {"t128x64", 128, 64, 8, 256, 1},
    {"t128x32", 128, 32, 8, 256, 2},
    {"t64x128", 64, 128, 4, 128, 1},
};
static_assert(sizeof(kTiles) / sizeof(kTiles[0]) == kNumTiles, "kTiles must enumerate every TileId");

const TileDesc* tile_desc(int64_t t) {
    return (t >= 0 && t < kNumTiles) ? &kTiles[t] : nullptr;
}

void check_tile(int64_t t) {
    TORCH_CHECK(tile_desc(t) != nullptr, "flash_v7: unknown tile ", t,
                " (accepted 0..", kNumTiles - 1, "; see tile_ids())");
}

void check_head_dim(int64_t D) {
    TORCH_CHECK(D == 64 || D == 128,
                "flash_v7: head_dim must be 64 or 128 (envelope, prd.md §7); got ", D);
}

// Per-CTA dynamic shared memory: Q once, then {K, V}. Derived from the layout's row pitch and the stage count,
// never from a literal stride or a hard-coded depth (R-18, EV-21).
template <typename L>
constexpr size_t smem_request(int br, int bc, int D, int stages) {
    return fa5090_v7::tile_smem_bytes<L>(br + stages * 2 * bc, D, ELEM_BYTES);
}

size_t tile_smem_request(int64_t t, int D) {
    TORCH_CHECK(tile_desc(t) != nullptr, "flash_v7: tile_smem_request called with unknown tile ", t);
    const TileDesc* d = tile_desc(t);
    return smem_request<fa5090_v7::XorSwizzle>(d->br, d->bc, D, 1);
}

int64_t device_attr(cudaDeviceAttr which, const char* what) {
    int dev = 0, value = 0;
    TORCH_CHECK(cudaGetDevice(&dev) == cudaSuccess,
                "flash_v7: no current CUDA device, so ", what, " cannot be read from the driver");
    const cudaError_t e = cudaDeviceGetAttribute(&value, which, dev);
    TORCH_CHECK(e == cudaSuccess, "flash_v7: cudaDeviceGetAttribute(", what, ") failed: ",
                cudaGetErrorString(e));
    return (int64_t)value;
}

int narrow(int64_t v, const char* what) {
    TORCH_CHECK(v >= 0 && v <= (int64_t)INT_MAX,
                "flash_v7: ", what, " must be in [0, ", INT_MAX, "]; got ", v);
    return (int)v;
}

// The L2 access-policy window, saved and restored. The host-only form of D-3's lever: it changes no kernel
// instruction, so the register footprint is identical and any measured delta is attributable to L2 alone.
struct L2Guard {
    cudaStream_t stream{};
    // TWO flags, not one, and that is the whole fix (F-04's neighbour, F-10). The first version set a single
    // `active` only after BOTH the device limit and the stream attribute had been set — so if
    // `cudaDeviceSetLimit` succeeded and `cudaStreamSetAttribute` then failed, the `TORCH_CHECK` threw with
    // `active == false` and the destructor restored NOTHING, leaving a device-wide persisting-L2 carve-out in
    // place for every later launch in the process. That is the exact failure mode the destructor exists to
    // prevent, arriving through the one path the flag could not express.
    //
    // Each piece is marked the moment it is changed, so the destructor undoes whatever was actually done.
    bool limit_set = false;
    bool window_set = false;
    cudaStreamAttrValue saved{};
    size_t saved_limit = 0;

    void engage(cudaStream_t s, const void* base, size_t bytes) {
        stream = s;
        TORCH_CHECK(cudaStreamGetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &saved)
                        == cudaSuccess,
                    "flash_v7: could not read the stream's access-policy window, so it cannot be restored");
        TORCH_CHECK(cudaDeviceGetLimit(&saved_limit, cudaLimitPersistingL2CacheSize) == cudaSuccess,
                    "flash_v7: could not read cudaLimitPersistingL2CacheSize");
        const int64_t max_persist = device_attr(cudaDevAttrMaxPersistingL2CacheSize, "max persisting L2");
        const size_t window = bytes < (size_t)max_persist ? bytes : (size_t)max_persist;
        TORCH_CHECK(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, window) == cudaSuccess,
                    "flash_v7: could not set the persisting-L2 carve-out");
        limit_set = true;   // BEFORE the next call can throw
        cudaStreamAttrValue next{};
        next.accessPolicyWindow.base_ptr = const_cast<void*>(base);
        next.accessPolicyWindow.num_bytes = window;
        next.accessPolicyWindow.hitRatio = 1.0f;
        next.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
        next.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;
        TORCH_CHECK(cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &next)
                        == cudaSuccess,
                    "flash_v7: could not set the stream's access-policy window");
        window_set = true;
    }

    // A destructor rather than an explicit call: a `TORCH_CHECK` between engage and restore would otherwise
    // leave the stream configured for every later launch in the process, which is the kind of leak that makes a
    // measurement of the NEXT thing wrong.
    ~L2Guard() {
        // Restore in reverse order of acquisition, and each piece only if it was acquired. No early return on a
        // single flag: the partially-engaged state is a real state and it is the one that leaks.
        if (window_set) cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &saved);
        if (limit_set) cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, saved_limit);
    }
};

template <typename T, int D, typename L, typename Tile, typename Feat>
void launch_one(const torch::Tensor& q, const torch::Tensor& k, const torch::Tensor& v, torch::Tensor& o,
                torch::Tensor& o_part, torch::Tensor& ml_part, torch::Tensor& coverage,
                int B, int Hq, int Hkv, int Nq, int Nkv, float scale, bool causal, RunCfg rc,
                int64_t l2_policy, const char* tile_name) {
    using Stage = CpAsyncStage<T, D, L, Tile>;
    auto kern = flash_v7_kernel<T, D, L, Tile, Feat>;
    // The stage count comes from the staging POLICY, not from a literal: the alternative is a hard-coded
    // `BR + 2 * BC` and that is exactly the shape the derivation exists to avoid (R-18, EV-21). Pipeline depth is
    // S4's settled lever, so every v5 configuration is depth 1 — but a later session that re-deepens it changes
    // one constant in one place and this budget follows.
    const size_t smem = smem_request<L>(Tile::BR, Tile::BC, D, Stage::kStages);
    // A hard per-block launch limit, not merely an occupancy input (E-3, R-18, EV-21). A launch that does not
    // fit must refuse rather than degrade.
    TORCH_CHECK(smem < SMEM_CEILING, "flash_v7: tile ", tile_name, " at head_dim ", D, " requests ", smem,
                " B of dynamic shared memory, which exceeds the ", SMEM_CEILING,
                " B sm_120 per-block ceiling (E-3, R-18).");
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);

    const SchedShape shape{Nq, Nkv, Hq, Hkv, Tile::BR, Tile::BC};
    const SchedKind kind = (SchedKind)rc.sched_kind;
    rc.total_items = fa5090_v7::total_items(shape, B, kind, rc.splits);

    dim3 grid, block(Tile::NTHREADS);
    if (kind == SchedKind::Grid) {
        // v4's launch exactly, so the baseline configuration's grid is the baseline's grid too.
        grid = dim3(fa5090_v7::q_tiles(Nq, Tile::BR), Hq, B);
    } else if (kind == SchedKind::Persistent) {
        // Occupancy read from the driver rather than derived from smem alone: it accounts for the register
        // allocation too, which at D=128 is exactly as binding as shared memory.
        int per_sm = 0;
        TORCH_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kern, Tile::NTHREADS, smem)
                        == cudaSuccess,
                    "flash_v7: cudaOccupancyMaxActiveBlocksPerMultiprocessor failed");
        TORCH_CHECK(per_sm > 0, "flash_v7: tile ", tile_name, " at head_dim ", D,
                    " cannot host a single CTA per SM, so a persistent grid would be empty");
        const int sms = (int)device_attr(cudaDevAttrMultiProcessorCount, "SM count");
        grid = dim3((unsigned)fa5090_v7::grid_ctas(rc.total_items, kind, per_sm, sms), 1, 1);
    } else {
        TORCH_CHECK(rc.total_items <= (long)INT_MAX, "flash_v7: split grid too large");
        grid = dim3((unsigned)rc.total_items, 1, 1);
    }

    // K ONLY, and deliberately: a stream access-policy window is ONE contiguous range, and the harness allocates
    // q, k and v separately (fa5090/harness/inputs.py), so no single window can cover K and V. The spec said
    // "K/V" until an external review pointed out that the spec was describing something CUDA does not offer
    // per stream (F-11); it now says K, and `profile/s6/v5_l2.json::window_covers_K_only` says the same. D-3 is
    // therefore resolved for K-persistence and not for a K+V policy, which would be a different design rather
    // than a re-measurement.
    L2Guard l2;
    if (l2_policy != kL2Off) {
        l2.engage(at::cuda::getCurrentCUDAStream(),
                  k.data_ptr(), (size_t)B * Hkv * Nkv * D * ELEM_BYTES);
    }

    kern<<<grid, block, smem, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const T*>(q.data_ptr()), reinterpret_cast<const T*>(k.data_ptr()),
        reinterpret_cast<const T*>(v.data_ptr()), reinterpret_cast<T*>(o.data_ptr()),
        o_part.defined() ? o_part.data_ptr<float>() : nullptr,
        ml_part.defined() ? ml_part.data_ptr<float>() : nullptr,
        coverage.defined() ? coverage.data_ptr<int>() : nullptr,
        Nq, Nkv, Hq, Hkv, B, scale, causal, rc);

    if (rc.splits > 1 && kind == SchedKind::SplitKv && !rc.coverage_mode) {
        dim3 cgrid((unsigned)Nq, (unsigned)Hq, (unsigned)B), cblock((unsigned)D);
        flash_v7_combine<T, D><<<cgrid, cblock, 0, at::cuda::getCurrentCUDAStream()>>>(
            o_part.data_ptr<float>(), ml_part.data_ptr<float>(),
            reinterpret_cast<T*>(o.data_ptr()), Nq, Hq, B, rc.splits);
    }
}

// Dispatch. Two hand-written enumerations of `kTiles` follow — a cost, paid rather than avoided, because a
// `default:` in either would route a newly added tile to whichever case the fallback happened to name: accepted
// by `check_tile`, budgeted by `tile_smem_bytes`, described by `tile_info`, and silently the wrong kernel.
// Without one, `-Wswitch` flags the omission at compile time, and the `static_assert` pins the set size, which
// `-Wswitch` alone cannot check. This is S4's finding C1/A1, carried forward.
template <typename T, int D, typename L, typename Feat>
void launch_by_tile(int64_t tile, const torch::Tensor& q, const torch::Tensor& k, const torch::Tensor& v,
                    torch::Tensor& o, torch::Tensor& o_part, torch::Tensor& ml_part,
                    torch::Tensor& coverage, int B, int Hq, int Hkv, int Nq, int Nkv, float scale,
                    bool causal, RunCfg rc, int64_t l2_policy) {
    const char* nm = kTiles[tile].name;
    switch (tile) {
        case kT64x64:
            launch_one<T, D, L, Tile64x64, Feat>(q, k, v, o, o_part, ml_part, coverage, B, Hq, Hkv, Nq, Nkv,
                                           scale, causal, rc, l2_policy, nm); break;
        case kT64x32:
            launch_one<T, D, L, Tile64x32, Feat>(q, k, v, o, o_part, ml_part, coverage, B, Hq, Hkv, Nq, Nkv,
                                           scale, causal, rc, l2_policy, nm); break;
        case kT32x32:
            launch_one<T, D, L, Tile32x32, Feat>(q, k, v, o, o_part, ml_part, coverage, B, Hq, Hkv, Nq, Nkv,
                                           scale, causal, rc, l2_policy, nm); break;
        case kT128x64:
            launch_one<T, D, L, Tile128x64, Feat>(q, k, v, o, o_part, ml_part, coverage, B, Hq, Hkv, Nq, Nkv,
                                            scale, causal, rc, l2_policy, nm); break;
        case kT128x32:
            launch_one<T, D, L, Tile128x32, Feat>(q, k, v, o, o_part, ml_part, coverage, B, Hq, Hkv, Nq, Nkv,
                                            scale, causal, rc, l2_policy, nm); break;
        case kT64x128:
            launch_one<T, D, L, Tile64x128, Feat>(q, k, v, o, o_part, ml_part, coverage, B, Hq, Hkv, Nq, Nkv,
                                            scale, causal, rc, l2_policy, nm); break;
        // No `default:` on purpose — `check_tile` has already rejected anything out of range.
    }
    static_assert(kNumTiles == kT64x128 + 1,
                  "kTiles and launch_by_tile's switch must enumerate the same set of tiles; adding an entry to "
                  "kTiles requires adding a case here");
}

template <typename T, typename L, typename Feat>
void launch_by_head_dim(int64_t tile, const torch::Tensor& q, const torch::Tensor& k,
                        const torch::Tensor& v, torch::Tensor& o, torch::Tensor& o_part,
                        torch::Tensor& ml_part, torch::Tensor& coverage, int B, int Hq, int Hkv,
                        int Nq, int Nkv, int D, float scale, bool causal, RunCfg rc, int64_t l2_policy) {
#if FA5090_V7_SEARCH
    // Search build: head_dim 64 is not instantiated. Fail closed rather than silently running D=128.
    TORCH_CHECK(D == 128, "flash_v7: this is the SEARCH build (FA5090_V7_SEARCH=1); only head_dim 128 is "
                          "instantiated, got ", D, ". Use the full build for other head dims.");
    launch_by_tile<T, 128, L, Feat>(tile, q, k, v, o, o_part, ml_part, coverage, B, Hq, Hkv, Nq, Nkv,
                              scale, causal, rc, l2_policy);
#else
    if (D == 64)
        launch_by_tile<T, 64, L, Feat>(tile, q, k, v, o, o_part, ml_part, coverage, B, Hq, Hkv, Nq, Nkv,
                                 scale, causal, rc, l2_policy);
    else
        launch_by_tile<T, 128, L, Feat>(tile, q, k, v, o, o_part, ml_part, coverage, B, Hq, Hkv, Nq, Nkv,
                                  scale, causal, rc, l2_policy);
#endif
}

// ---------------------------------------------------------------------------------------------------
// The per-shape selector (design D-i).
//
// Keyed on the SHAPE TUPLE, never on `AttnConfig`: that type's `seed` participates in equality and hashing, so a
// whole-config key would silently multiply by seeds and could return different configurations — and therefore
// different bits — for the same shape. No timing happens at runtime, so the same shape always resolves to the
// same configuration and INV-6 reproducibility is preserved.
//
// The table is TOTAL over the envelope, and that is a requirement rather than an aspiration:
// `fa5090/core/config.py`'s `Support` enum has no `UNSUPPORTED_SEQLEN`, and a `TORCH_CHECK` raised from here is a
// `RuntimeError` that neither `evaluate` nor `benchmark` catches — it crashes a sweep instead of recording a row.
// So every shape must resolve to something that fits, and `tests/core/test_v5_support.py` asserts it over the
// enumerated envelope rather than trusting this function.
//
// POPULATED, 2026-07-29, by the repo owner answering decision-gate Q1: `item_order = HeaviestFirst` at causal
// shapes, and nothing else. `project_contract.md` §4 says a released kernel API's public behaviour does not change
// SILENTLY — this comment and `docs/session_7/decision_gate.md`'s answer table are what make it not silent.
//
// Why one field and not the search's per-shape winner table. The winner did not reproduce: across five independent
// runs of the 2,016-cell search, six of seven configs crowned a different one each time, and every move was inside
// the 1 % paired noise band the script's own `--check` rule permits. A table populated from an unreproducible
// winner is precisely the contract's "autotune overfits one config" failure mode. What DID reproduce, in all five
// runs at both causal configs, is the lever: `HeaviestFirst` measures 1.326-1.351x the baseline at causal N=2048
// and 1.388-1.400x at causal D=64, winning 6 of 6 alternations every time, and all eight candidates in the frozen
// shortlist use it in every run.
//
// What this costs, and it is the reason the minimal form was the recommendation:
//   * NOTHING in numerics. Same tile, same scheduler kind, `splits == 1` — the ordering permutes which CTA takes
//     which work item and changes no arithmetic, so the output stays BITWISE equal to v4. `tests/gpu/test_v5.py`
//     and `tests/gpu/test_v5_causal.py` both assert it, the second across all four causal policies.
//   * NOTHING in resources. Identical registers (195), shared memory (49,152 B) and SASS (1,872) — it is the same
//     instantiation, reached with one integer different in `RunCfg`.
//   * NOTHING at non-causal shapes. Over 45 measured cells and three runs the lever spans 0.920-1.084x centred on
//     1.0 there, which is the inertness the cost-skew mechanism REQUIRES: with no skew there is nothing to reorder.
//     So the branch below is `causal ? 1 : 0` rather than an unconditional 1.
//
// What it does NOT do is satisfy the contract at `:253-263`, which asks for a table keyed on
// `(head_dim, seqlen_q, seqlen_kv, batch_heads, causal, dtype)`. This keys on `causal` alone. That gap is recorded
// as narrowed-not-closed in `tests/core/test_v5_evidence.py::OPEN_AGAINST_CONTRACT`, because a selector that reads
// six keys and branches on one is not the table the clause describes.
struct SelectedConfig {
    int64_t tile;
    int64_t sched_kind;
    int64_t item_order;
    int64_t splits;
    int64_t causal_policy;
    int64_t rescale_skip;
    int64_t l2_policy;
};

// exp1: ship tile 1 (64x32) — screened +0.39% arm-major over t64x64 at the frozen config (3 CTAs/SM
// vs 2, 12 warps/SM vs 8). Being tested paired; revert if it does not clear t_keep.
// exp3: rescale_skip=1 (S5 deferred-rescale) re-measured at the new occupancy: +0.97% arm-major.
constexpr SelectedConfig kBaselineConfig{kT64x32, (int64_t)SchedKind::Grid, (int64_t)ItemOrder::Linear, 1,
                                         kCausalInherited, 1, kL2Off};

SelectedConfig select_config(int head_dim, int seqlen_q, int seqlen_kv, long batch_heads, bool causal,
                             bool is_bf16) {
    // The five keys this selector does NOT branch on are still read, so that a later population cannot silently
    // ignore one and still compile. `(void)` rather than `[[maybe_unused]]` because the parameters are part of the
    // documented key and removing one would be a change to the selector's contract.
    (void)head_dim; (void)seqlen_q; (void)seqlen_kv; (void)batch_heads; (void)is_bf16;

    SelectedConfig cfg = kBaselineConfig;
    // Q1. LPT ordering under causal masking: per-CTA cost is `live_blocks(q_tile) = q_tile + 1`, i.e. 1 to 32 key
    // blocks at N=2048/BR=64, and `blockIdx.x` is the fastest-varying launch dimension — so the default order
    // dispatches each head's CHEAPEST tile first and its most expensive LAST, which is the worst order a greedy
    // scheduler can be handed. Reversing it is a comparator on a sort key (`schedule.cuh::decode`, HeaviestFirst),
    // and NCU isolates the mechanism to one integer: identical tensor instructions, total instructions within
    // 0.019 %, SM idle 21.7 % -> 2.8 % of elapsed, duration -24.7 % (`profile/s6/v5_ncu_causal{,_lpt}.json`).
    if (causal) cfg.item_order = (int64_t)ItemOrder::HeaviestFirst;
    return cfg;
}

}  // namespace

// ---------------------------------------------------------------------------------------------------
// Host entry. Validates the envelope fail-closed, then dispatches. The checks below deliberately duplicate
// guarantees `AttnConfig` already enforces for callers coming through the `AttentionImpl` plug-in, because this
// pybind entry point is directly reachable (`phase3.kernels.v7.build.load_v7().forward(...)`) and must not rely on a
// Python-side invariant. They are v4's block verbatim; four of them exist because an external review
// demonstrated the consequences of their absence:
//   * `Hkv > 0` before `Hq % Hkv` — the modulo is host-side integer division, so `heads_kv=0` raised SIGFPE and
//     killed the interpreter with exit 136. Not an exception; a process crash.
//   * `!causal || Nq == Nkv` — the kernel's per-element mask assumes the square lower-triangular mask. Causal
//     cross-attention was silently accepted and silently wrong.
//   * every extent `> 0` — zero-length sequences were accepted and launched a degenerate grid.
//   * the 16 B base-pointer alignment — a contiguous tensor sliced off an odd offset is not 16 B aligned, and
//     the resulting `cudaErrorMisalignedAddress` is STICKY: every later CUDA call in the process fails too, so
//     it is not a recoverable exception.
// ---------------------------------------------------------------------------------------------------
// The validation, factored out of `forward_with_config` so the OTHER pybind entry point can call it too.
//
// It was inlined in `forward_with_config` and `coverage_counts` had none of it. That asymmetry was invisible
// while reading either function alone, and it is what an external reviewer found (F-04): `coverage_counts`
// checked the tile and the head dim, then derived `B`, `Hq`, `Nq`, `Hkv`, `Nkv` from the tensors and launched.
// A CPU tensor, a non-contiguous tensor, `Hkv == 0` (the kernel divides by `Hq / Hkv`), a mismatched dtype or a
// misaligned base pointer all reached the device — and a `cudaErrorMisalignedAddress` is STICKY, so it is not a
// recoverable exception but the end of the process's CUDA context.
//
// `coverage_counts` is documented as internal to `tests/` and `profile/s6/`, and that is exactly the argument
// that does not survive contact with a pybind module: it is an exported symbol, so it is reachable, so it
// validates. Two entry points, one validation, and the shared function is the only place either of them states
// what the envelope is.
static void check_selector_args(int64_t tile, int64_t sched_kind, int64_t item_order, int64_t splits,
                                int64_t causal_policy, int64_t rescale_skip, int64_t l2_policy) {
    check_tile(tile);
    TORCH_CHECK(sched_kind >= 0 && sched_kind <= 2,
                "flash_v7: sched_kind must be 0 (grid), 1 (persistent) or 2 (split_kv); got ", sched_kind);
    TORCH_CHECK(item_order == 0 || item_order == 1,
                "flash_v7: item_order must be 0 (linear) or 1 (heaviest_first); got ", item_order);
    TORCH_CHECK(causal_policy >= 0 && causal_policy < kNumCausalPolicies,
                "flash_v7: causal_policy must be in [0, ", kNumCausalPolicies - 1, "]; got ", causal_policy);
    TORCH_CHECK(rescale_skip == 0 || rescale_skip == 1,
                "flash_v7: rescale_skip must be 0 or 1; got ", rescale_skip);
    TORCH_CHECK(l2_policy >= 0 && l2_policy < kNumL2Policies,
                "flash_v7: l2_policy must be in [0, ", kNumL2Policies - 1, "]; got ", l2_policy);
    TORCH_CHECK(splits >= 1, "flash_v7: splits must be >= 1; got ", splits);
    // Fail closed rather than reinterpret: a caller who asks for splits on a non-split scheduler has a bug, and
    // silently ignoring the argument would make an A/B panel compare two configurations under one name.
    TORCH_CHECK(sched_kind == 2 || splits == 1,
                "flash_v7: splits > 1 requires sched_kind == 2 (split_kv); got sched_kind ", sched_kind,
                " with splits ", splits);
}

// Returns the derived shape, so no caller re-derives it after validating it.
struct CheckedShape { int B, Hq, Nq, D, Hkv, Nkv; };

static CheckedShape check_tensors(const torch::Tensor& q, const torch::Tensor& k, const torch::Tensor& v,
                                  bool causal) {
    TORCH_CHECK(q.is_cuda() && k.is_cuda() && v.is_cuda(), "flash_v7: inputs must be CUDA tensors");
    TORCH_CHECK(q.device() == k.device() && q.device() == v.device(),
                "flash_v7: q/k/v must be on the same CUDA device (got ", q.device(), ", ", k.device(),
                ", ", v.device(), ")");
    TORCH_CHECK(q.is_contiguous() && k.is_contiguous() && v.is_contiguous(),
                "flash_v7: inputs must be contiguous");
    TORCH_CHECK(((reinterpret_cast<uintptr_t>(q.data_ptr()) |
                  reinterpret_cast<uintptr_t>(k.data_ptr()) |
                  reinterpret_cast<uintptr_t>(v.data_ptr())) & 15u) == 0,
                "flash_v7: q/k/v data pointers must be 16 B aligned (the cp.async window width); got ",
                reinterpret_cast<uintptr_t>(q.data_ptr()) & 15u, ", ",
                reinterpret_cast<uintptr_t>(k.data_ptr()) & 15u, ", ",
                reinterpret_cast<uintptr_t>(v.data_ptr()) & 15u,
                " (mod 16). A contiguous tensor sliced off an odd offset is not 16 B aligned.");
    TORCH_CHECK(q.dim() == 4 && k.dim() == 4 && v.dim() == 4, "flash_v7: inputs must be [B, H, N, D]");
    TORCH_CHECK(q.scalar_type() == k.scalar_type() && q.scalar_type() == v.scalar_type(),
                "flash_v7: q/k/v must share dtype");

    const int B = q.size(0), Hq = q.size(1), Nq = q.size(2), D = q.size(3);
    const int Hkv = k.size(1), Nkv = k.size(2);
    // Positive extents FIRST: everything below divides by or indexes with these.
    TORCH_CHECK(B > 0 && Hq > 0 && Nq > 0 && D > 0,
                "flash_v7: q extents must all be positive, got [", B, ", ", Hq, ", ", Nq, ", ", D, "]");
    TORCH_CHECK(Hkv > 0 && Nkv > 0,
                "flash_v7: k/v extents must all be positive, got heads_kv=", Hkv, " seqlen_kv=", Nkv);
    TORCH_CHECK(k.size(0) == B && v.size(0) == B, "flash_v7: batch mismatch across q/k/v");
    TORCH_CHECK(v.size(1) == Hkv && v.size(2) == Nkv, "flash_v7: k and v must share [Hkv, Nkv]");
    TORCH_CHECK(k.size(3) == D && v.size(3) == D, "flash_v7: head_dim mismatch across q/k/v");
    TORCH_CHECK(Hq % Hkv == 0, "flash_v7: heads_q must be divisible by heads_kv (MHA/GQA/MQA); got ",
                Hq, " % ", Hkv);
    check_head_dim(D);
    TORCH_CHECK(!causal || Nq == Nkv,
                "flash_v7: causal masking requires seqlen_q == seqlen_kv (square self-attention); got ",
                Nq, " != ", Nkv, " (envelope, prd.md §7)");
    return CheckedShape{B, Hq, Nq, D, Hkv, Nkv};
}

torch::Tensor forward_with_config(torch::Tensor q, torch::Tensor k, torch::Tensor v, bool causal,
                                  int64_t tile, int64_t sched_kind, int64_t item_order, int64_t splits,
                                  int64_t causal_policy, int64_t rescale_skip, int64_t l2_policy) {
    check_selector_args(tile, sched_kind, item_order, splits, causal_policy, rescale_skip, l2_policy);
    const CheckedShape sh = check_tensors(q, k, v, causal);
    const int B = sh.B, Hq = sh.Hq, Nq = sh.Nq, D = sh.D, Hkv = sh.Hkv, Nkv = sh.Nkv;

    const c10::cuda::CUDAGuard device_guard(q.device());
    auto o = torch::empty_like(q);
    const float scale_eff = (float)((1.0 / std::sqrt((double)D)) * (double)M_LOG2E);

    // The workspace exists only when the split path needs it, so every non-split shape allocates nothing and
    // its peak memory matches v4's.
    torch::Tensor o_part, ml_part, coverage;
    if (splits > 1) {
        const auto f32 = q.options().dtype(torch::kFloat32);
        o_part = torch::empty({splits, B, Hq, Nq, D}, f32);
        ml_part = torch::empty({splits, B, Hq, Nq, 2}, f32);
    }

    RunCfg rc{(int)sched_kind, (int)item_order, narrow(splits, "splits"), (int)causal_policy,
              (int)rescale_skip, l2_policy == kL2PersistWindowSectorHint ? 1 : 0, 0, 0};

    // The feature set is DERIVED from the configuration, never passed in: a configuration that uses no
    // optional path must reach the lean kernel, and `tests/gpu/test_v5.py` asserts that for the baseline. Passing
    // it would let a caller ask for the full kernel and quietly measure the code-size cost as if it were the
    // tile's.
    const bool full = needs_full_features(causal_policy, splits, l2_policy);
    using XS = fa5090_v7::XorSwizzle;
#if FA5090_V7_SEARCH
    // Search build: fp16 is not instantiated, and the frozen phase-3 shape is causal. Both fail closed.
    TORCH_CHECK(causal, "flash_v7: this is the SEARCH build (FA5090_V7_SEARCH=1); it is pinned to the frozen "
                        "phase-3 configuration, which is causal. Use the full build for causal=false.");
    if (q.scalar_type() == torch::kHalf) {
        TORCH_CHECK(false, "flash_v7: this is the SEARCH build (FA5090_V7_SEARCH=1); only bfloat16 is "
                           "instantiated. Use the full build for fp16.");
#else
    if (q.scalar_type() == torch::kHalf) {
        if (full)
            launch_by_head_dim<__half, XS, FeatFull>(tile, q, k, v, o, o_part, ml_part, coverage,
                                                     B, Hq, Hkv, Nq, Nkv, D, scale_eff, causal, rc, l2_policy);
        else
            launch_by_head_dim<__half, XS, FeatLean>(tile, q, k, v, o, o_part, ml_part, coverage,
                                                     B, Hq, Hkv, Nq, Nkv, D, scale_eff, causal, rc, l2_policy);
#endif
    } else if (q.scalar_type() == torch::kBFloat16) {
        if (full)
            launch_by_head_dim<__nv_bfloat16, XS, FeatFull>(tile, q, k, v, o, o_part, ml_part, coverage,
                                                            B, Hq, Hkv, Nq, Nkv, D, scale_eff, causal, rc,
                                                            l2_policy);
        else
            launch_by_head_dim<__nv_bfloat16, XS, FeatLean>(tile, q, k, v, o, o_part, ml_part, coverage,
                                                            B, Hq, Hkv, Nq, Nkv, D, scale_eff, causal, rc,
                                                            l2_policy);
    } else {
        TORCH_CHECK(false, "flash_v7: only fp16 and bf16 are supported (fp32 is the oracle's job)");
    }

    TORCH_CHECK(cudaGetLastError() == cudaSuccess, "flash_v7: kernel launch failed");
    return o;
}

// The shipped path. Resolves the committed selector table; one line, so that what `forward` does is a property
// of `select_config` and never restated anywhere else.
torch::Tensor forward(torch::Tensor q, torch::Tensor k, torch::Tensor v, bool causal) {
    TORCH_CHECK(q.dim() == 4 && k.dim() == 4, "flash_v7: inputs must be [B, H, N, D]");
    const SelectedConfig c = select_config((int)q.size(3), (int)q.size(2), (int)k.size(2),
                                           (long)q.size(0) * q.size(1), causal,
                                           q.scalar_type() == torch::kBFloat16);
    return forward_with_config(std::move(q), std::move(k), std::move(v), causal, c.tile, c.sched_kind,
                               c.item_order, c.splits, c.causal_policy, c.rescale_skip, c.l2_policy);
}

// ---------------------------------------------------------------------------------------------------
// The EV-20 coverage pass. A separate entry point rather than a flag on `forward`, so the counting path is
// unreachable from the shipped one and cannot perturb a measurement: `rc.coverage_mode` makes the kernel do the
// `atomicAdd` and nothing else.
//
// Returns a flat `[B, Hq, q_tiles, num_blocks]` int32 tensor. The caller asserts every element is exactly 1 where
// the block is live for that tile and 0 elsewhere, AND that the total equals the closed form — EV-51's rule that
// an elementwise check and a denominator check catch different things.
// ---------------------------------------------------------------------------------------------------
torch::Tensor coverage_counts(torch::Tensor q, torch::Tensor k, torch::Tensor v, bool causal,
                              int64_t tile, int64_t sched_kind, int64_t item_order, int64_t splits,
                              int64_t causal_policy, int64_t grid_ctas_override) {
    // The SAME validation `forward_with_config` runs, because this is an exported pybind symbol and "documented
    // as internal" is not a boundary (F-04). `rescale_skip` and `l2_policy` are not parameters here, so the
    // shipped values are passed: this path does not compute an output and touches no tensor data, but the
    // selector grammar it validates must be the same grammar, or the two entry points disagree about the
    // envelope and only one of them says so.
    check_selector_args(tile, sched_kind, item_order, splits, causal_policy, /*rescale_skip=*/0,
                        /*l2_policy=*/kL2Off);
    const CheckedShape sh = check_tensors(q, k, v, causal);
    const int B = sh.B, Hq = sh.Hq, Nq = sh.Nq, D = sh.D, Hkv = sh.Hkv, Nkv = sh.Nkv;
    // The probe's own bound. `grid_ctas_override` exists so the host proof can exercise grid sizes the launcher
    // would never choose, and an unbounded value is a device-side denial of service rather than a probe.
    TORCH_CHECK(grid_ctas_override >= 0 && grid_ctas_override <= (1L << 20),
                "flash_v7: grid_ctas_override must be in [0, 1048576] (0 means 'one CTA per item'); got ",
                grid_ctas_override);
    const TileDesc* td = tile_desc(tile);
    const int QT = fa5090_v7::q_tiles(Nq, td->br), NB = fa5090_v7::num_blocks(Nkv, td->bc);
    const long cells = (long)B * Hq * QT * NB;
    TORCH_CHECK(cells > 0 && cells <= (1L << 24),
                "flash_v7: coverage buffer would be ", cells, " cells; keep the probe shape small");

    const c10::cuda::CUDAGuard device_guard(q.device());
    auto coverage = torch::zeros({cells}, q.options().dtype(torch::kInt32));
    auto o = torch::empty_like(q);
    torch::Tensor o_part, ml_part;

    RunCfg rc{(int)sched_kind, (int)item_order, narrow(splits, "splits"), (int)causal_policy, 0, 0, 1, 0};
    const SchedShape shape{Nq, Nkv, Hq, Hkv, td->br, td->bc};
    rc.total_items = fa5090_v7::total_items(shape, B, (SchedKind)sched_kind, rc.splits);

    // The override exists so the host proof can exercise grid sizes the launcher would never choose — 1 CTA,
    // fewer CTAs than items, exactly the item count, more CTAs than items. A dropped edge tile that only appears
    // at one of those is precisely what a sampled coverage check misses.
    const int ctas = grid_ctas_override > 0
                         ? narrow(grid_ctas_override, "grid_ctas_override")
                         : (int)(rc.total_items < (long)INT_MAX ? rc.total_items : INT_MAX);
    TORCH_CHECK(ctas > 0, "flash_v7: coverage pass needs at least one CTA");

    // The real shared-memory request, even though the counting path never dereferences the buffer: launching
    // with 0 dynamic bytes would leave `Qs`/`KVs` pointing outside any allocation, and "it is only pointer
    // arithmetic" is the kind of argument compute-sanitizer exists to replace.
    const size_t smem = tile_smem_request(tile, D);
    auto run = [&](auto kern, int nthreads) {
        cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
        kern<<<dim3((unsigned)ctas, 1, 1), dim3((unsigned)nthreads), smem,
               at::cuda::getCurrentCUDAStream()>>>(
            reinterpret_cast<const __half*>(q.data_ptr()), reinterpret_cast<const __half*>(k.data_ptr()),
            reinterpret_cast<const __half*>(v.data_ptr()), reinterpret_cast<__half*>(o.data_ptr()),
            nullptr, nullptr, coverage.data_ptr<int>(), Nq, Nkv, Hq, Hkv, B, 1.f, causal, rc);
    };
    // Only the fp16/D-dispatch matters here; the counting path touches no tensor data, so one dtype suffices and
    // saying so is cheaper than instantiating a second set.
    TORCH_CHECK(q.scalar_type() == torch::kHalf, "flash_v7: the coverage pass is fp16-only");
#if FA5090_V7_SEARCH
    // Search build: the coverage pass is fp16-only, and fp16 is not instantiated here. It is a schedule proof,
    // not a measurement, so the search loop does not need it; `(void)run` keeps the lambda from warning unused.
    (void)run;
    TORCH_CHECK(false, "flash_v7: the coverage pass is not built in the SEARCH build (FA5090_V7_SEARCH=1), "
                       "because it is fp16-only. Use the full build for EV-20 coverage proofs.");
#else
    if (D == 64) {
        switch (tile) {
            case kT64x64:  run(flash_v7_kernel<__half, 64, fa5090_v7::XorSwizzle, Tile64x64, FeatFull>, 128); break;
            case kT64x32:  run(flash_v7_kernel<__half, 64, fa5090_v7::XorSwizzle, Tile64x32, FeatFull>, 128); break;
            case kT32x32:  run(flash_v7_kernel<__half, 64, fa5090_v7::XorSwizzle, Tile32x32, FeatFull>, 64); break;
            case kT128x64: run(flash_v7_kernel<__half, 64, fa5090_v7::XorSwizzle, Tile128x64, FeatFull>, 256); break;
            case kT128x32: run(flash_v7_kernel<__half, 64, fa5090_v7::XorSwizzle, Tile128x32, FeatFull>, 256); break;
            case kT64x128: run(flash_v7_kernel<__half, 64, fa5090_v7::XorSwizzle, Tile64x128, FeatFull>, 128); break;
        }
    } else {
        switch (tile) {
            case kT64x64:  run(flash_v7_kernel<__half, 128, fa5090_v7::XorSwizzle, Tile64x64, FeatFull>, 128); break;
            case kT64x32:  run(flash_v7_kernel<__half, 128, fa5090_v7::XorSwizzle, Tile64x32, FeatFull>, 128); break;
            case kT32x32:  run(flash_v7_kernel<__half, 128, fa5090_v7::XorSwizzle, Tile32x32, FeatFull>, 64); break;
            case kT128x64: run(flash_v7_kernel<__half, 128, fa5090_v7::XorSwizzle, Tile128x64, FeatFull>, 256); break;
            case kT128x32: run(flash_v7_kernel<__half, 128, fa5090_v7::XorSwizzle, Tile128x32, FeatFull>, 256); break;
            case kT64x128: run(flash_v7_kernel<__half, 128, fa5090_v7::XorSwizzle, Tile64x128, FeatFull>, 128); break;
        }
    }
#endif  // FA5090_V7_SEARCH
    TORCH_CHECK(cudaGetLastError() == cudaSuccess, "flash_v7: coverage launch failed");
    return coverage.reshape({B, Hq, QT, NB});
}

// ---------------------------------------------------------------------------------------------------
// Read-only introspection. Used only by the tests and the evidence scripts, which assert *properties* rather
// than scanning this file for a substring (EV-37). No kernel is launched except by the occupancy query, which
// needs a device only to read the driver's own accounting.
// ---------------------------------------------------------------------------------------------------

std::map<std::string, int64_t> tile_ids() {
    std::map<std::string, int64_t> out;
    for (int i = 0; i < kNumTiles; i++) out[kTiles[i].name] = i;
    return out;
}

std::map<std::string, int64_t> tile_info(int64_t tile) {
    check_tile(tile);
    const TileDesc* d = tile_desc(tile);
    return {{"br", d->br}, {"bc", d->bc}, {"warps", d->warps}, {"nthreads", d->nthreads},
            {"min_ctas", d->min_ctas}};
}

// The single source of truth for "what does `forward` actually do at this shape", exported so documentation and
// evidence gates can DERIVE the answer instead of restating it. S5's external review F-04: the registered arm was
// stated in a kernel constant, three test constants, three docstrings, a handoff and three artifacts, and when
// the decision gate moved it several went stale in different directions.
std::map<std::string, int64_t> default_config(int64_t head_dim, int64_t seqlen_q, int64_t seqlen_kv,
                                              int64_t batch_heads, bool causal, bool is_bf16) {
    check_head_dim(head_dim);
    const SelectedConfig c = select_config((int)head_dim, (int)seqlen_q, (int)seqlen_kv,
                                           (long)batch_heads, causal, is_bf16);
    return {{"tile", c.tile}, {"sched_kind", c.sched_kind}, {"item_order", c.item_order},
            {"splits", c.splits}, {"causal_policy", c.causal_policy},
            {"rescale_skip", c.rescale_skip}, {"l2_policy", c.l2_policy}};
}

// Per-CTA shared-memory accounting for a tile. Separate quantities, deliberately not one "total", because in S4
// the static allocation and the driver reservation together (1,152 B) were larger than the margin a conclusion
// turned on (256 B):
//   dynamic       what the launch REQUESTS.
//   ceiling/fits  the 99 KB per-BLOCK limit, and whether this tile may launch at all.
//   reserved      the flat driver reservation per block.
//   allocated     dynamic + reserved: the OCCUPANCY-relevant figure. v5 declares no static shared memory, which
//                 is a claim worth reading from the driver rather than assuming — see `tile_occupancy`.
//   per_sm_budget `cudaDevAttrMaxSharedMemoryPerMultiprocessor` (102,400 B on GB202), a per-SM budget, distinct
//                 from `ceiling`, which is per block.
//   ctas_per_sm_smem  what shared memory alone would allow. NOT the answer: at D=128 the register file is just
//                 as binding, which is what `tile_occupancy` measures.
std::map<std::string, int64_t> tile_smem_bytes(int64_t tile, int64_t head_dim) {
    check_tile(tile);
    check_head_dim(head_dim);
    const int D = narrow(head_dim, "head_dim");
    const int64_t dyn = (int64_t)tile_smem_request(tile, D);
    const int64_t reserved = device_attr(cudaDevAttrReservedSharedMemoryPerBlock, "reserved smem/block");
    const int64_t budget = device_attr(cudaDevAttrMaxSharedMemoryPerMultiprocessor, "smem/SM budget");
    const int64_t allocated = dyn + reserved;
    return {{"dynamic", dyn}, {"ceiling", (int64_t)SMEM_CEILING},
            {"fits", (dyn < (int64_t)SMEM_CEILING) ? 1 : 0},
            {"reserved", reserved}, {"allocated", allocated}, {"per_sm_budget", budget},
            {"ctas_per_sm_smem", allocated > 0 ? budget / allocated : 0}};
}

template <typename T, int D, typename L, typename Tile, typename Feat>
std::map<std::string, int64_t> occupancy_of(size_t smem) {
    auto kern = flash_v7_kernel<T, D, L, Tile, Feat>;
    cudaFuncAttributes attr{};
    TORCH_CHECK(cudaFuncGetAttributes(&attr, kern) == cudaSuccess,
                "flash_v7: cudaFuncGetAttributes failed; this query needs a usable CUDA device");
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    int per_sm = 0;
    TORCH_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kern, Tile::NTHREADS, smem)
                    == cudaSuccess,
                "flash_v7: cudaOccupancyMaxActiveBlocksPerMultiprocessor failed");
    const int64_t sms = device_attr(cudaDevAttrMultiProcessorCount, "SM count");
    return {{"registers_per_thread", (int64_t)attr.numRegs},
            {"static_smem", (int64_t)attr.sharedSizeBytes},
            {"local_bytes_per_thread", (int64_t)attr.localSizeBytes},
            {"max_threads_per_block", (int64_t)attr.maxThreadsPerBlock},
            {"ctas_per_sm", (int64_t)per_sm},
            {"warps_per_cta", (int64_t)(Tile::NTHREADS / 32)},
            {"warps_per_sm", (int64_t)per_sm * (Tile::NTHREADS / 32)},
            {"sm_count", sms},
            {"cta_slots", (int64_t)per_sm * sms}};
}

// The measured occupancy of one instantiation, read from the driver rather than derived from shared memory —
// which is the whole point. At D=128 v4 was limited to 2 CTAs/SM by shared memory AND by registers (171, where
// 168 would allow 3), and a shared-memory-only model cannot see the second half.
std::map<std::string, int64_t> tile_occupancy(int64_t tile, int64_t head_dim, bool is_bf16, bool full) {
    check_tile(tile);
    check_head_dim(head_dim);
    const int D = narrow(head_dim, "head_dim");
    const size_t smem = tile_smem_request(tile, D);
    using XS = fa5090_v7::XorSwizzle;
#define FA5090_V7_OCC(TT, DD, FF)                                                                      \
    switch (tile) {                                                                                    \
        case kT64x64:  return occupancy_of<TT, DD, XS, Tile64x64, FF>(smem);                            \
        case kT64x32:  return occupancy_of<TT, DD, XS, Tile64x32, FF>(smem);                            \
        case kT32x32:  return occupancy_of<TT, DD, XS, Tile32x32, FF>(smem);                            \
        case kT128x64: return occupancy_of<TT, DD, XS, Tile128x64, FF>(smem);                           \
        case kT128x32: return occupancy_of<TT, DD, XS, Tile128x32, FF>(smem);                           \
        case kT64x128: return occupancy_of<TT, DD, XS, Tile64x128, FF>(smem);                           \
    }
#if FA5090_V7_SEARCH
    // Search build: only the bf16/D=128 cells exist, so the query answers for those and fails closed elsewhere
    // rather than reporting a different instantiation's registers under the caller's arguments.
    TORCH_CHECK(is_bf16 && D == 128,
                "flash_v7: this is the SEARCH build (FA5090_V7_SEARCH=1); the occupancy query is only "
                "instantiated for bfloat16 at head_dim 128. Use the full build for the other cells.");
    if (full) { FA5090_V7_OCC(__nv_bfloat16, 128, FeatFull) }
    else      { FA5090_V7_OCC(__nv_bfloat16, 128, FeatLean) }
#else
    if (is_bf16) {
        if (D == 64) { if (full) { FA5090_V7_OCC(__nv_bfloat16, 64, FeatFull) }
                       else      { FA5090_V7_OCC(__nv_bfloat16, 64, FeatLean) } }
        else         { if (full) { FA5090_V7_OCC(__nv_bfloat16, 128, FeatFull) }
                       else      { FA5090_V7_OCC(__nv_bfloat16, 128, FeatLean) } }
    } else {
        if (D == 64) { if (full) { FA5090_V7_OCC(__half, 64, FeatFull) }
                       else      { FA5090_V7_OCC(__half, 64, FeatLean) } }
        else         { if (full) { FA5090_V7_OCC(__half, 128, FeatFull) }
                       else      { FA5090_V7_OCC(__half, 128, FeatLean) } }
    }
#endif
#undef FA5090_V7_OCC
    TORCH_CHECK(false, "flash_v7: unhandled tile in the occupancy query");
    return {};
}

// NOTE the schedule Calculation is deliberately NOT re-exported here. It is bound once, in
// `schedule_host.cpp`, which is a host-only module: that is what lets `tests/core/test_v5_schedule.py` prove
// exact-once coverage over the whole envelope with no GPU and no CUDA build, in the fast core suite. The
// device's agreement with that model is proved by `coverage_counts` above rather than by a second binding — a
// second binding would only prove that two wrappers around one header agree, which is not the question.

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("forward", &forward,
          "v5 attention forward. Resolves the committed per-shape selector table (select_config) and runs the "
          "configuration it names; query default_config(...) rather than assuming. Inherited from v4 unchanged: "
          "ex2.approx.ftz.f32 with log2(e) folded into the host score scale, 16 B cp.async staging at depth 1, "
          "XOR-swizzled shared memory, mma.sync.m16n8k16 + ldmatrix, fp32 accumulators.");
    m.def("forward_with_config", &forward_with_config,
          "v5 attention forward with an explicit configuration: (tile, sched_kind, item_order, splits, "
          "causal_policy, rescale_skip, l2_policy). Every configuration is a real kernel; none is registered as "
          "an impl, because they are evidence rather than products.");
    m.def("coverage_counts", &coverage_counts,
          "EV-20: run the kernel in counting mode and return the per-(b, hq, q_tile, key_block) visit counts. "
          "grid_ctas_override lets the caller force 1 CTA, fewer CTAs than items, or more, which is where a "
          "dropped edge tile hides.");
    m.def("tile_ids", &tile_ids, "map of tile name -> selector value (all six built)");
    m.def("tile_info", &tile_info, "BR / BC / warps / nthreads / launch-bounds target for one tile");
    m.def("default_config", &default_config,
          "the configuration forward() resolves for a shape. The single source of truth for the shipped-path "
          "claim: derive, do not assume");
    m.def("tile_smem_bytes", &tile_smem_bytes,
          "per-CTA shared-memory accounting for a tile: dynamic against the 99 KB per-BLOCK ceiling (fits), and "
          "separately dynamic + reserved = allocated against the per-SM budget");
    m.def("tile_occupancy", &tile_occupancy,
          "registers/thread, static smem, spill bytes and the DRIVER's CTAs-per-SM for one instantiation. The "
          "register half is why a shared-memory-only occupancy model is wrong at head_dim 128. `full` selects "
          "the feature set: false is the lean kernel the baseline compiles to, true the one that carries the "
          "tiered mask, the narrow bound, the split epilogue and the L2-hint staging");
    m.def("needs_full_features", &needs_full_features,
          "whether a (causal_policy, splits, l2_policy) triple needs the FULL feature set. Derived, so a test "
          "can assert the baseline reaches the LEAN kernel rather than trusting that it does");
}
