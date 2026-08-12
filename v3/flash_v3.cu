// v3 — v2's swizzled tensor-core forward with ONE lever changed: how bytes reach shared memory.
//
// v2 left the staging loop exactly as v0 wrote it: 17,039,360 scalar two-byte global loads at N=2048,
// D=128 (`profile/s3/v2_ncu.json`, `smsp__sass_inst_executed_op_global_ld.sum`), with
// `long_scoreboard` at **65.0 %** of stall weight while DRAM ran at 2.8 % of peak. That is a
// request-count and latency problem, not a bandwidth problem. v3 replaces those loads with 16 B
// asynchronous copies — dividing the instruction count by exactly the width ratio, 17,039,360 / 8 =
// **2,129,920** — and overlaps them with compute by double-buffering the K/V stages.
//
// Everything else is deliberately v2's, byte for byte: same grid, same BR=BC=64 tiles, same 4 warps x
// 128 threads with FA2 split-Q, same XOR-swizzled shared-memory layout, same whole-block causal skip
// plus per-element diagonal mask, same precise `expf`, same online-softmax algorithm, same
// register-resident fp32 accumulators, same epilogue. `mma_sm120.cuh` is a **byte-identical** copy of
// v2's (asserted by `tests/core/test_v3_scope.py`), and `smem_layout.cuh` carries v2's `RowMajor` and
// `XorSwizzle` unchanged.
//
// ---------------------------------------------------------------------------------------------------
// Seven arms in one binary, one registered
// ---------------------------------------------------------------------------------------------------
// The staging strategy is a template policy for the same reason S3 made the layout one, and the payoff
// is the same: an in-binary control arm compiled from the same source by the same compiler, so a
// measured difference is attributable to the mechanism rather than to the build (EV-53, EV-61).
//
//   * `scalar`             — v2's synchronous scalar copy. The control. Must be **bitwise** equal to v2.
//   * `cp_async_1`         — 16 B async copy, single-buffered. Isolates copy *width* from *overlap*.
//   * `cp_async_2`         — 16 B async copy, double-buffered. **The committed lever.**
//   * `cp_async_3`         — triple-buffered. Fits at D=64; must fail closed at D=128 (see budget below).
//   * `cp_async_2_rowmajor`— shows an async copy does **not** fix bank conflicts, i.e. that S3's lever
//                            and S4's lever are independent.
//   * `tma_2`              — `cp.async.bulk.tensor` + `mbarrier`, double-buffered. The D-2 experiment.
//
// Without `cp_async_1` a v2->v3 delta would be one number attributed to two mechanisms. That is exactly
// the mistake S3 made about its swizzle and got caught on, one session earlier.
//
// ---------------------------------------------------------------------------------------------------
// The 99 KB ceiling is what decides the pipeline depth (E-3, R-18, EV-21)
// ---------------------------------------------------------------------------------------------------
//   stages   D=128 bytes   CTAs/SM      D=64 bytes   CTAs/SM
//        1        49,152         2          24,576         4      (= v2)
//        2        81,920         1          40,960         2      (ships)
//        3       114,688     cannot launch  57,344         1
//
// 99 KB = 101,376 B is a **per-block** limit, not merely an occupancy input, so three stages at D=128
// does not run degraded — it must refuse to launch. On datacenter Blackwell's 227 KB it would fit
// comfortably; the consumer part's shared memory is the thing that takes pipeline depth away, and that
// is measurable at D=64 where three stages does fit.
//
// The occupancy halving at D=128 (2 CTAs/SM -> 1, i.e. 8 of 48 warps -> 4) is accepted deliberately.
// Restoring it would mean shrinking BC to 32, and tile-shape search is S6's lever; taking it here would
// fuse two levers and make both profiler deltas unattributable (INV-3, R-20).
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
#include "tma.cuh"

namespace {

using fa5090::ldmatrix_elem_index;
using fa5090::ldmatrix_x4;
using fa5090::MmaTraits;
using fa5090::staging_elem_index;

constexpr int BR = 64;               // query rows per tile (v1/v2's value, unchanged)
constexpr int BC = 64;               // key columns per streamed block (v1/v2's value, unchanged)
constexpr int WARPS = BR / 16;       // 4 — one m16 query-row tile per warp
constexpr int NTHREADS = WARPS * 32; // 128
constexpr size_t ELEM_BYTES = 2;     // fp16 and bf16 alike; the layout is typed by width, not by dtype
constexpr size_t SMEM_CEILING = 99u * 1024u;   // E-3: portable sm_120 per-block ceiling, 101,376 B
constexpr int WINDOW_HALVES = fa5090::kLaneHalves;   // 8 halves = 16 B = one cp.async window

static_assert(BR % 16 == 0, "BR must be a whole number of m16 row-tiles");
static_assert(BC % 16 == 0, "BC must tile the k16 / n8 fragment grid");
static_assert(BR == BC,
              "the TMA layout policy is parameterised by tile rows, and Q (BR rows) and K/V (BC rows) "
              "share one instantiation. If a later session retiles with BR != BC, TmaSwizzle128 needs "
              "two instantiations and ldmatrix_elem_index needs to know which tile it is addressing");
static_assert(sizeof(__half) == ELEM_BYTES && sizeof(__nv_bfloat16) == ELEM_BYTES,
              "the layout arithmetic assumes a 2-byte element");

// Selectors crossing the Python boundary. `tests/gpu/test_v3_pipeline.py` pins these values, so
// renumbering fails a test rather than silently probing the wrong arm or layout.
enum LayoutId : int64_t { kRowMajor = 0, kXorSwizzle = 1, kTmaSwizzle128 = 2 };
enum ArmId : int64_t {
    kScalar = 0, kCpAsync1 = 1, kCpAsync2 = 2, kCpAsync3 = 3, kCpAsync2RowMajor = 4, kTma2 = 5,
    kTma1 = 6
};
// What ships. `cp.async` depth 1 — NOT the double-buffered arm this session set out to build.
//
// Measured, at N=2048/D=128: depth 1 reaches 129.46 TFLOPS against depth 2's 112.79 and v2's 85.63. The
// 16 B copy width is worth 1.512x on its own; adding a second stage gives back 11 % of it, because at
// D=128 a second stage costs 49,152 -> 81,920 B and therefore 2 CTAs/SM -> 1 (docs/session_5/design.md
// D-d). With a 95 % L2 hit rate the latency a prefetch hides is not worth half the occupancy.
//
// project_contract.md §1's corollary makes an evidence-backed null a valid outcome, and design.md D-k
// (user-approved) says S5 and S6 should inherit the fastest correct kernel rather than the predicted one.
// The double-buffered arm stays committed, profiled and tested — it is what the write-up is about.
constexpr ArmId kDefaultArm = kCpAsync1;

using TmaLayout = fa5090::TmaSwizzle128<BC>;

// ---------------------------------------------------------------------------------------------------
// Staging policies. Each is an Action over memory and barriers, constructed per CTA. `L::offset` (a pure
// Calculation) decides *where*; the policy decides *how*.
// ---------------------------------------------------------------------------------------------------

// What every policy needs to move one tile. Grouped so the three policies share one constructor shape
// and the kernel body does not have to know which one it built.
template <typename T>
struct StageCtx {
    T* qs;                      // Q staging base
    T* kvs;                     // stage 0's K base; stage s is at s * 2 * BC * RH
    const T* q;
    const T* k;
    const T* v;
    long q_base;                // element offset of this (b, hq) query block
    long kv_base;               // element offset of this (b, hkv) key/value block
    int Nq;
    int Nkv;
    int q_row0;                 // q_tile * BR
    int hq;
    int hkv;
    int batch;
    int tid;
    uint64_t* bars;             // TMA only: kStages barriers for K/V + 1 for Q
    const fa5090::TmaMaps* maps;  // TMA only
};

// v2's staging, verbatim: one strided scalar loop per tile, zero-filling the ragged tail. Synchronous,
// so `commit` and `wait` are nothing and the kernel's pipeline structure degenerates to v2's shape.
template <typename T, int D, typename L>
struct ScalarStage {
    using Tr = MmaTraits<T>;
    static constexpr int kStages = 1;
    static constexpr int kBarrierCount = 0;      // no barriers: this policy is synchronous
    static constexpr bool kNeedsInitBarrier = false;
    static constexpr bool kNeedsAtomAlignedBase = false;
    static constexpr int RH = L::row_halves(D);

    StageCtx<T> c;

    __device__ void init() {}

    __device__ void stage_q() {
        for (int idx = c.tid; idx < BR * D; idx += NTHREADS) {
            const int r = idx / D, e = idx % D, row = c.q_row0 + r;
            c.qs[L::offset(r, e, D)] =
                (row < c.Nq) ? c.q[c.q_base + (long)row * D + e] : Tr::from_f(0.f);
        }
    }

    __device__ void stage_kv(int stage, int k0) {
        T* ks = c.kvs + (long)stage * 2 * BC * RH;
        T* vs = ks + BC * RH;
        for (int idx = c.tid; idx < BC * D; idx += NTHREADS) {
            const int r = idx / D, e = idx % D, key = k0 + r;
            const int dst = L::offset(r, e, D);
            if (key < c.Nkv) {
                ks[dst] = c.k[c.kv_base + (long)key * D + e];
                vs[dst] = c.v[c.kv_base + (long)key * D + e];
            } else {
                ks[dst] = Tr::from_f(0.f);
                vs[dst] = Tr::from_f(0.f);
            }
        }
    }

    __device__ void commit() {}
    __device__ void wait_q() {}
    __device__ void wait(int /*stage*/, int /*use*/) {}
};

// 16 B `cp.async` windows, `kStages`-buffered. The ragged tail is zero-filled by the copy instruction's
// `src-size` operand rather than by a separate store, so the staging path has one code shape and one
// counter family (see cp_async.cuh).
template <typename T, int D, typename L, int NS>
struct CpAsyncStage {
    static constexpr int kStages = NS;
    static constexpr int kBarrierCount = 0;      // issue groups are positional; no barrier objects
    static constexpr bool kNeedsInitBarrier = false;
    static constexpr bool kNeedsAtomAlignedBase = false;
    static constexpr int RH = L::row_halves(D);
    static constexpr int WINDOWS_PER_TILE = BC * D / WINDOW_HALVES;
    static_assert(BR == BC, "WINDOWS_PER_TILE is shared between the Q and K/V passes");

    StageCtx<T> c;

    __device__ void init() {}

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

    __device__ void stage_kv(int stage, int k0) {
        T* ks = c.kvs + (long)stage * 2 * BC * RH;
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
    // Positional, not per-stage: `wait_group` counts outstanding groups, and the kernel maintains
    // exactly one group per iteration so that "at most NS-1 outstanding" means "the stage I am about to
    // read has landed". `stage` is accepted for interface parity with the TMA policy.
    __device__ void wait(int /*stage*/, int /*use*/) { fa5090::cp_async_wait_group<NS - 1>(); }
};

// `cp.async.bulk.tensor` + `mbarrier`, `kStages`-buffered. One instruction per tile, issued by one
// elected thread; bounds handling, address generation and the swizzle all happen in hardware.
template <typename T, int D, typename L, int NS>
struct TmaStage {
    static constexpr int kStages = NS;
    static constexpr int kBarrierCount = NS + 1;     // NS for K/V stages, 1 for Q
    static constexpr bool kNeedsInitBarrier = true;   // barriers must be live before any copy issues
    // The hardware swizzle keys off the absolute shared-memory address, so the tile base must sit on a
    // 1024 B swizzle atom (smem_layout.cuh). Costs up to one atom of padding — a real, measured price of
    // using TMA rather than our own arithmetic.
    static constexpr bool kNeedsAtomAlignedBase = true;
    static constexpr int RH = L::row_halves(D);
    static constexpr uint32_t TILE_BYTES = (uint32_t)(BC * D * ELEM_BYTES);

    StageCtx<T> c;
    // No mutable phase state. Barrier `s` serves blocks s, s+NS, s+2NS, ..., so block `kb` is its
    // `kb / NS`-th use and the parity it must wait on is `(kb / NS) & 1` — a pure function of the block
    // index, supplied by the caller.
    //
    // An earlier draft kept `uint32_t phase[NS]` and flipped it in `wait(int stage)`. Because `stage` is
    // a runtime value, `phase[]` was dynamically indexed, which forced the whole policy object into a
    // 128 B/thread local frame: `cuobjdump` showed 22 STL + 1 LDL per TMA kernel, including a
    // dynamically-indexed `LDL/STL [R21+UR39+0x68]`. Every tma_2 instantiation spilled while every
    // cp.async one did not. Deriving the parity instead of storing it removes the array, the spill, and
    // a piece of mutable state that was also the R-7 bug site.

    __device__ void init() {
        if (c.tid == 0) {
            #pragma unroll
            for (int i = 0; i < kBarrierCount; i++) fa5090::mbar_init(&c.bars[i], 1);
            // Without this the copy engine may observe an uninitialised barrier: a hang, not a wrong
            // answer, which is the hardest kind of omission to attribute.
            fa5090::fence_proxy_async_shared();
        }
    }

    __device__ void stage_q() {
        if (c.tid == 0) {
            uint64_t* bar = &c.bars[NS];
            fa5090::mbar_arrive_expect_tx(bar, TILE_BYTES);
            fa5090::tma_load_tile_5d(c.qs, &c.maps->q, bar, 0, c.q_row0, 0, c.hq, c.batch);
        }
    }

    __device__ void stage_kv(int stage, int k0) {
        if (c.tid == 0) {
            T* ks = c.kvs + (long)stage * 2 * BC * RH;
            T* vs = ks + BC * RH;
            uint64_t* bar = &c.bars[stage];
            // Both copies land on one barrier, so the expected byte count is their sum.
            fa5090::mbar_arrive_expect_tx(bar, 2u * TILE_BYTES);
            fa5090::tma_load_tile_5d(ks, &c.maps->k, bar, 0, k0, 0, c.hkv, c.batch);
            fa5090::tma_load_tile_5d(vs, &c.maps->v, bar, 0, k0, 0, c.hkv, c.batch);
        }
    }

    // Completion is per-barrier, so there is nothing positional to close.
    __device__ void commit() {}

    // Q's barrier is used exactly once per CTA, so its parity is always 0.
    __device__ void wait_q() { fa5090::mbar_wait_parity(&c.bars[NS], 0u); }

    __device__ void wait(int stage, int use) {
        fa5090::mbar_wait_parity(&c.bars[stage], (uint32_t)(use & 1));
    }
};

// ---------------------------------------------------------------------------------------------------
// The kernel. Written ONCE for every staging policy: at kStages == 1 the prefetch block below is
// `if constexpr (1 > 1)` and disappears, leaving v2's "copy; sync; compute; sync" shape.
//
// Grid (num_q_tiles, Hq, B); block NTHREADS. Warp w owns query rows [q_tile*BR + 16w, +16).
// Q/K/V layout is [B, H, N, D], D contiguous. K and V share head count Hkv (GQA/MQA).
// ---------------------------------------------------------------------------------------------------
template <typename T, int D, typename L, typename Stage>
__global__ void flash_v3_kernel(const T* __restrict__ q, const T* __restrict__ k,
                                const T* __restrict__ v, T* __restrict__ o,
                                const __grid_constant__ fa5090::TmaMaps maps,
                                int Nq, int Nkv, int Hq, int Hkv, float scale, bool causal) {
    using Tr = MmaTraits<T>;
    static_assert(D % 16 == 0, "head_dim must tile the k16 / n8 fragment grid");
    // The swizzle XORs bits 3..5 of the column index, so a head dim that is not a multiple of 64 would
    // let `c ^ mask` escape its 64-half block, and the mod-128 bank argument needs 2D % 128 == 0.
    static_assert(D % 64 == 0, "head_dim must be a multiple of 64 for the swizzle to stay in-row");
    constexpr int NS = Stage::kStages;
    constexpr int NT_S = BC / 8;    // score n-tiles (8 keys each)
    constexpr int NK_QK = D / 16;   // QK^T k-steps (16 head-dim elements each)
    constexpr int NT_O = D / 8;     // output n-tiles (8 head-dim columns each)
    constexpr int NK_PV = BC / 16;  // PV k-steps (16 keys each)
    constexpr int RH = L::row_halves(D);

    // 128 B alignment, not 16: a swizzled TMA destination must be 128 B aligned, and 16 B is only
    // ldmatrix's requirement. Every tile base below is a multiple of BR*RH or BC*RH halves = 16,384 B,
    // so each tile inherits the alignment and the bank phase.
    extern __shared__ __align__(128) char smem_raw[];
    // A hardware-swizzled destination must start on a swizzle atom, and the dynamic base is placed after
    // whatever static shared memory this kernel declares — so it cannot be assumed aligned. Align up
    // explicitly rather than depending on a layout the driver never promised. Folded away for the
    // cp.async and scalar arms, whose swizzle is their own arithmetic and is base-independent.
    char* tile_base = smem_raw;
    if constexpr (Stage::kNeedsAtomAlignedBase) {
        const size_t shifted = fa5090::align_up_to_swizzle_atom(__cvta_generic_to_shared(smem_raw));
        tile_base = smem_raw + (shifted - __cvta_generic_to_shared(smem_raw));
    }
    T* Qs = reinterpret_cast<T*>(tile_base);     // [BR rows of RH]
    T* KVs = Qs + BR * RH;                       // NS x { [BC rows] K , [BC rows] V }
    // Every tile offset below is a multiple of BR*RH or BC*RH halves, i.e. 8,192 B at D=64 and 16,384 B
    // at D=128 — both multiples of the 1024 B atom — so aligning the base aligns every tile.
    static_assert((BR * L::row_halves(D) * ELEM_BYTES) % fa5090::kSwizzleAtomBytes == 0 &&
                  (BC * L::row_halves(D) * ELEM_BYTES) % fa5090::kSwizzleAtomBytes == 0,
                  "tile strides must be a multiple of the 1024 B TMA swizzle atom, or aligning the "
                  "buffer base would not align the individual K/V/Q tiles");
    // `kBarrierCount` is 0 for the synchronous and cp.async policies; a zero-length array is illegal,
    // so allocate one slot they never touch rather than paying for barriers they do not have.
    __shared__ __align__(8) uint64_t tma_bars[Stage::kBarrierCount > 0 ? Stage::kBarrierCount : 1];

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

    Stage stage{StageCtx<T>{Qs, KVs, q, k, v, q_base, kv_base, Nq, Nkv, q_tile * BR, hq, hkv, b, tid,
                            tma_bars, &maps}};
    stage.init();
    if constexpr (Stage::kNeedsInitBarrier) __syncthreads();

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
    // v2 `break`s out of this loop when `k0 > last_row`. A pipeline cannot: at iteration kb it must
    // already know whether block kb+1 exists, or it prefetches past the end of the causal region.
    // `kb*BC > last_row` iff `kb > last_row/BC` for non-negative integers, so this selects exactly v2's
    // block set (asserted over the whole envelope by tests/gpu/test_v3_pipeline.py). It depends only on
    // blockIdx and the kernel's scalar arguments, so it is CTA-uniform — non-uniformity here would put
    // the __syncthreads() below inside a divergent predicate, which is what synccheck exists to catch.
    const int n_eff = causal ? min(num_kb, last_row / BC + 1) : num_kb;

    // Prologue: fill the first NS-1 stages, one issue group each, so that after the loop body's own
    // commit there are exactly NS groups outstanding and `wait<NS-1>` names the oldest.
    #pragma unroll
    for (int s = 0; s < NS - 1; s++) {
        if (s < n_eff) stage.stage_kv(s, s * BC);
        stage.commit();
    }

    for (int kb = 0; kb < n_eff; kb++) {
        // Stage the block NS-1 ahead into the buffer iteration kb-1 has finished reading. At NS == 1
        // this is `nxt == kb`: the current block, staged then immediately waited on, i.e. v2's
        // synchronous "copy; sync; compute; sync" with no special case anywhere. That degeneracy has to
        // be real rather than asserted — an earlier draft guarded this block with `if constexpr (NS > 1)`
        // and so never staged K/V at all at depth 1. It was caught by bitwise-vs-v2, but note where it
        // was NOT caught: at Nkv < BC the depth-1 arms passed, because with a single K block they read
        // the shared memory v2's own launch had left in that slot — same layout, same data, right
        // answer. A suite that only tested the smallest config would have gone green (EV-76).
        const int nxt = kb + NS - 1;
        if (nxt < n_eff) stage.stage_kv(nxt % NS, nxt * BC);
        // ALWAYS commit, even having issued nothing: `wait` counts groups positionally, so a skipped
        // commit on the final iterations would make the group we are waiting FOR the youngest, and the
        // wait would return with the stage half-filled (design.md D-c).
        stage.commit();
        stage.wait(kb % NS, kb / NS);
        __syncthreads();

        const int k0 = kb * BC;
        const T* Ks = KVs + (long)(kb % NS) * 2 * BC * RH;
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
        // Write-after-read: every warp must finish reading this stage before iteration kb+NS-1 issues
        // a copy into it. `wait`/`mbarrier` order the copy against the data landing, never against the
        // previous consumer, so this barrier is load-bearing and its removal is mutant M1.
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

enum class StageKind { Scalar, CpAsync, Tma };

template <StageKind K, int NS, typename T, int D, typename L> struct SelectStage;
template <int NS, typename T, int D, typename L> struct SelectStage<StageKind::Scalar, NS, T, D, L> {
    using type = ScalarStage<T, D, L>;
};
template <int NS, typename T, int D, typename L> struct SelectStage<StageKind::CpAsync, NS, T, D, L> {
    using type = CpAsyncStage<T, D, L, NS>;
};
template <int NS, typename T, int D, typename L> struct SelectStage<StageKind::Tma, NS, T, D, L> {
    using type = TmaStage<T, D, L, NS>;
};

// Per-CTA dynamic shared memory: Q once, then kStages copies of {K, V}. Derived from the policy's row
// pitch and the stage count, never from a literal stride or a hard-coded depth (R-18, EV-21).
template <typename L>
constexpr size_t smem_request(int D, int stages) {
    return fa5090::tile_smem_bytes<L>(BR + stages * 2 * BC, D, ELEM_BYTES);
}

struct ArmDesc {
    const char* name;
    StageKind kind;
    int stages;
    LayoutId layout;
};

// The table is the arm list. Keeping it as data (rather than smeared across a switch) is what lets the
// budget, the register report and the tests enumerate arms without restating the set.
constexpr ArmDesc kArms[] = {
    {"scalar",              StageKind::Scalar,  1, kXorSwizzle},
    {"cp_async_1",          StageKind::CpAsync, 1, kXorSwizzle},
    {"cp_async_2",          StageKind::CpAsync, 2, kXorSwizzle},
    {"cp_async_3",          StageKind::CpAsync, 3, kXorSwizzle},
    {"cp_async_2_rowmajor", StageKind::CpAsync, 2, kRowMajor},
    {"tma_2",               StageKind::Tma,     2, kTmaSwizzle128},
    // Depth 1 for TMA as well, so D-2 is settled on the copy engine rather than on pipeline depth.
    // Without it the only TMA measurement sits at the depth that costs half the occupancy at D=128, and
    // "TMA vs cp.async" would silently mean "TMA at depth 2 vs cp.async at depth 2" while the fastest
    // cp.async arm ran at depth 1. That is the confound INV-6 exists to prevent.
    {"tma_1",               StageKind::Tma,     1, kTmaSwizzle128},
};
constexpr int kNumArms = (int)(sizeof(kArms) / sizeof(kArms[0]));

const ArmDesc* arm_desc(int64_t arm) {
    return (arm >= 0 && arm < kNumArms) ? &kArms[arm] : nullptr;
}

// Fail closed on the selector: an unknown arm must raise, never fall back to a default.
void check_arm(int64_t arm) {
    TORCH_CHECK(arm_desc(arm) != nullptr, "flash_v3: unknown staging arm ", arm,
                " (accepted 0..", kNumArms - 1, "; see arm_ids())");
}

void check_head_dim(int64_t D) {
    TORCH_CHECK(D == 64 || D == 128,
                "flash_v3: head_dim must be 64 or 128 (envelope, prd.md §7); got ", D);
}

size_t arm_smem_request(int64_t arm, int D) {
    const ArmDesc* a = arm_desc(arm);
    switch (a->layout) {
        case kRowMajor:      return smem_request<fa5090::RowMajor>(D, a->stages);
        case kXorSwizzle:    return smem_request<fa5090::XorSwizzle>(D, a->stages);
        // Exhaustive, for the same reason `launch_by_arm` is: a `default:` here routed any future layout
        // to the TMA budget, so a new enum value would be silently mis-sized rather than rejected.
        case kTmaSwizzle128: return smem_request<TmaLayout>(D, a->stages);
    }
    TORCH_CHECK(false, "flash_v3: unhandled layout for arm ", arm);
    return 0;
}

template <typename T, int D, typename L, StageKind K, int NS>
void launch_one(const torch::Tensor& q, const torch::Tensor& k, const torch::Tensor& v,
                torch::Tensor& o, int B, int Hq, int Hkv, int Nq, int Nkv, float scale, bool causal,
                const char* arm_name) {
    using Stage = typename SelectStage<K, NS, T, D, L>::type;
    auto kern = flash_v3_kernel<T, D, L, Stage>;

    const size_t smem = smem_request<L>(D, NS)
                      + (Stage::kNeedsAtomAlignedBase ? fa5090::kSwizzleAtomBytes : 0);
    const size_t bars = (size_t)Stage::kBarrierCount * sizeof(uint64_t);
    // A hard per-block launch limit, not merely an occupancy input: three stages at D=128 needs
    // 114,688 B and must refuse rather than run degraded (E-3, R-18, EV-21).
    TORCH_CHECK(smem + bars < SMEM_CEILING, "flash_v3: arm ", arm_name, " at head_dim ", D,
                " requests ", smem, " B of dynamic shared memory plus ", bars,
                " B of barriers, which exceeds the ", SMEM_CEILING,
                " B sm_120 per-block ceiling (E-3, R-18). Pipeline depth is what the 99 KB ceiling "
                "takes away: at this head dim ", NS, " stages does not fit.");

    fa5090::TmaMaps maps{};
    if constexpr (K == StageKind::Tma) {
        const int rows = BC;
        struct Src { void* p; int heads; int seqlen; CUtensorMap* dst; };
        const Src srcs[3] = {{q.data_ptr(), Hq,  Nq,  &maps.q},
                             {k.data_ptr(), Hkv, Nkv, &maps.k},
                             {v.data_ptr(), Hkv, Nkv, &maps.v}};
        for (const Src& s : srcs) {
            const CUresult r = fa5090::tma_encode_tile(s.dst, s.p, B, s.heads, s.seqlen, D, rows,
                                                       CU_TENSOR_MAP_SWIZZLE_128B,
                                                       /*group_inside_row=*/false);
            TORCH_CHECK(r == CUDA_SUCCESS,
                        "flash_v3: cuTensorMapEncodeTiled failed with CUresult ", (int)r,
                        " for a ", rows, "x", D, " tile of a [", B, ",", s.heads, ",", s.seqlen, ",",
                        D, "] tensor under CU_TENSOR_MAP_SWIZZLE_128B. The TMA arm is an experiment "
                        "(D-2); cp.async is the committed lever and the documented fallback (R-14).");
        }
    }

    dim3 grid((Nq + BR - 1) / BR, Hq, B), block(NTHREADS);
    // Opt in to the sm_120 dynamic-smem ceiling (default cap is 48 KB); benign for smaller tiles.
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    kern<<<grid, block, smem, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const T*>(q.data_ptr()), reinterpret_cast<const T*>(k.data_ptr()),
        reinterpret_cast<const T*>(v.data_ptr()), reinterpret_cast<T*>(o.data_ptr()),
        maps, Nq, Nkv, Hq, Hkv, scale, causal);
}

template <typename T, typename L, StageKind K, int NS>
void launch_by_head_dim(const torch::Tensor& q, const torch::Tensor& k, const torch::Tensor& v,
                        torch::Tensor& o, int B, int Hq, int Hkv, int Nq, int Nkv, int D, float scale,
                        bool causal, const char* arm_name) {
    if (D == 64) launch_one<T, 64, L, K, NS>(q, k, v, o, B, Hq, Hkv, Nq, Nkv, scale, causal, arm_name);
    else         launch_one<T, 128, L, K, NS>(q, k, v, o, B, Hq, Hkv, Nq, Nkv, scale, causal, arm_name);
}

template <typename T>
void launch_by_arm(int64_t arm, const torch::Tensor& q, const torch::Tensor& k,
                   const torch::Tensor& v, torch::Tensor& o, int B, int Hq, int Hkv, int Nq, int Nkv,
                   int D, float scale, bool causal) {
    const char* nm = kArms[arm].name;
    using RM = fa5090::RowMajor;
    using XS = fa5090::XorSwizzle;
    switch (arm) {
        case kScalar:
            launch_by_head_dim<T, XS, StageKind::Scalar, 1>(q, k, v, o, B, Hq, Hkv, Nq, Nkv, D, scale,
                                                            causal, nm); break;
        case kCpAsync1:
            launch_by_head_dim<T, XS, StageKind::CpAsync, 1>(q, k, v, o, B, Hq, Hkv, Nq, Nkv, D, scale,
                                                             causal, nm); break;
        case kCpAsync2:
            launch_by_head_dim<T, XS, StageKind::CpAsync, 2>(q, k, v, o, B, Hq, Hkv, Nq, Nkv, D, scale,
                                                             causal, nm); break;
        case kCpAsync3:
            launch_by_head_dim<T, XS, StageKind::CpAsync, 3>(q, k, v, o, B, Hq, Hkv, Nq, Nkv, D, scale,
                                                             causal, nm); break;
        case kCpAsync2RowMajor:
            launch_by_head_dim<T, RM, StageKind::CpAsync, 2>(q, k, v, o, B, Hq, Hkv, Nq, Nkv, D, scale,
                                                             causal, nm); break;
        case kTma2:
            launch_by_head_dim<T, TmaLayout, StageKind::Tma, 2>(q, k, v, o, B, Hq, Hkv, Nq, Nkv, D,
                                                                scale, causal, nm); break;
        case kTma1:
            launch_by_head_dim<T, TmaLayout, StageKind::Tma, 1>(q, k, v, o, B, Hq, Hkv, Nq, Nkv, D,
                                                                scale, causal, nm); break;
        // No `default:` on purpose — `check_arm` above has already rejected anything out of range.
        //
        // `kArms` is *the* arm list, but this switch is a second, hand-written enumeration of it, and a
        // `default:` here dispatched any newly added entry to whichever arm the fallback happened to
        // name: accepted by `check_arm`, budgeted by `arm_smem_bytes`, described by `arm_info`, and
        // silently the wrong kernel. Without one, `-Wswitch` flags the omission at compile time.
        // S4 sharded review, findings C1/A1.
    }
    // ...and the two enumerations must have the same size, which `-Wswitch` alone cannot check.
    static_assert(kNumArms == kTma1 + 1,
                  "kArms and launch_by_arm's switch must enumerate the same set of arms; adding an entry "
                  "to kArms requires adding a case here");
}

// The introspection entry points below take int64_t from Python and index with int. Narrowing without a
// range check is how a 2^40 row count silently becomes 0 and returns an under-populated tensor instead of
// an error. These are test-only surfaces, but a public pybind signature is a public surface.
int narrow(int64_t v, const char* what) {
    TORCH_CHECK(v >= 0 && v <= (int64_t)INT_MAX,
                "flash_v3: ", what, " must be in [0, ", INT_MAX, "]; got ", v);
    return (int)v;
}

void check_layout(int64_t layout) {
    TORCH_CHECK(layout == kRowMajor || layout == kXorSwizzle || layout == kTmaSwizzle128,
                "flash_v3: unknown shared-memory layout ", layout,
                " (accepted: 0=row_major, 1=xor_swizzle, 2=tma_swizzle_128b)");
}

// Dispatch a layout-generic Calculation over the three policies. One place, so a new layout cannot be
// added to some probes and forgotten in others.
template <typename F>
auto with_layout(int64_t layout, F&& f) -> decltype(f(fa5090::RowMajor{})) {
    switch (layout) {
        case kRowMajor:   return f(fa5090::RowMajor{});
        case kXorSwizzle: return f(fa5090::XorSwizzle{});
        // Exhaustive: a `default:` here silently evaluated a future layout's probes and offsets with the
        // TMA policy, so every conflict claim about it would have been about a different layout.
        case kTmaSwizzle128: return f(TmaLayout{});
    }
    TORCH_CHECK(false, "flash_v3: unhandled layout ", layout, " — check_layout should have rejected it");
}

}  // namespace

// ---------------------------------------------------------------------------------------------------
// Host entry. Validates the envelope fail-closed, then dispatches on arm and dtype (EV-14, EV-41).
//
// The checks below deliberately duplicate guarantees that `AttnConfig` already enforces for callers that
// come through the `AttentionImpl` plug-in, because this pybind entry point is directly reachable
// (`fa5090.impls.v3._module().forward(...)`) and must not rely on a Python-side invariant. They are
// v2's block verbatim; three of them exist because S2's external review demonstrated the consequences of
// their absence:
//   * `Hkv > 0` before `Hq % Hkv` — the modulo is host-side *integer* division, so `heads_kv=0` raised
//     SIGFPE and killed the interpreter with exit 136. Not an exception; a process crash.
//   * `!causal || Nq == Nkv` — the kernel's per-element mask is `key > qi`, i.e. it assumes the standard
//     square lower-triangular mask. Causal cross-attention was silently *accepted* and silently wrong.
//   * every extent `> 0` — zero-length sequences were accepted and launched an empty/degenerate grid.
// ---------------------------------------------------------------------------------------------------
torch::Tensor forward_with_arm(torch::Tensor q, torch::Tensor k, torch::Tensor v, bool causal,
                               int64_t arm) {
    check_arm(arm);
    TORCH_CHECK(q.is_cuda() && k.is_cuda() && v.is_cuda(), "flash_v3: inputs must be CUDA tensors");
    TORCH_CHECK(q.device() == k.device() && q.device() == v.device(),
                "flash_v3: q/k/v must be on the same CUDA device (got ", q.device(), ", ", k.device(),
                ", ", v.device(), ")");
    TORCH_CHECK(q.is_contiguous() && k.is_contiguous() && v.is_contiguous(),
                "flash_v3: inputs must be contiguous");
    // A 16 B cp.async requires a 16 B-aligned SOURCE address, and cp_async.cuh's alignment argument
    // assumes the base pointer is aligned — `is_contiguous()` does not imply it. A tensor sliced off an
    // odd offset (`base[1:1+n].view(...)`) is contiguous with a 2 B-aligned data_ptr, and the resulting
    // fault is `cudaErrorMisalignedAddress`, which is **sticky**: every later CUDA call in the process
    // fails too, so it is not a recoverable exception. This is a precondition v3 introduces and v2 does
    // not have — the scalar arm accepts the same tensor and returns the right answer, so every
    // bitwise-vs-v2 gate is blind to it. Found by the S4 sharded review (security shard, S1); the same
    // shape as the `heads_kv=0 -> SIGFPE -> exit 136` defect this validation block exists for.
    TORCH_CHECK(((reinterpret_cast<uintptr_t>(q.data_ptr()) |
                  reinterpret_cast<uintptr_t>(k.data_ptr()) |
                  reinterpret_cast<uintptr_t>(v.data_ptr())) & 15u) == 0,
                "flash_v3: q/k/v data pointers must be 16 B aligned (the cp.async window width); got ",
                reinterpret_cast<uintptr_t>(q.data_ptr()) & 15u, ", ",
                reinterpret_cast<uintptr_t>(k.data_ptr()) & 15u, ", ",
                reinterpret_cast<uintptr_t>(v.data_ptr()) & 15u,
                " (mod 16). A contiguous tensor sliced off an odd offset is not 16 B aligned.");
    TORCH_CHECK(q.dim() == 4 && k.dim() == 4 && v.dim() == 4, "flash_v3: inputs must be [B, H, N, D]");
    TORCH_CHECK(q.scalar_type() == k.scalar_type() && q.scalar_type() == v.scalar_type(),
                "flash_v3: q/k/v must share dtype");

    const int B = q.size(0), Hq = q.size(1), Nq = q.size(2), D = q.size(3);
    const int Hkv = k.size(1), Nkv = k.size(2);
    // Positive extents FIRST: everything below divides by or indexes with these.
    TORCH_CHECK(B > 0 && Hq > 0 && Nq > 0 && D > 0,
                "flash_v3: q extents must all be positive, got [", B, ", ", Hq, ", ", Nq, ", ", D, "]");
    TORCH_CHECK(Hkv > 0 && Nkv > 0,
                "flash_v3: k/v extents must all be positive, got heads_kv=", Hkv, " seqlen_kv=", Nkv);
    TORCH_CHECK(k.size(0) == B && v.size(0) == B, "flash_v3: batch mismatch across q/k/v");
    TORCH_CHECK(v.size(1) == Hkv && v.size(2) == Nkv, "flash_v3: k and v must share [Hkv, Nkv]");
    TORCH_CHECK(k.size(3) == D && v.size(3) == D, "flash_v3: head_dim mismatch across q/k/v");
    TORCH_CHECK(Hq % Hkv == 0, "flash_v3: heads_q must be divisible by heads_kv (MHA/GQA/MQA); got ",
                Hq, " % ", Hkv);
    check_head_dim(D);
    TORCH_CHECK(!causal || Nq == Nkv,
                "flash_v3: causal masking requires seqlen_q == seqlen_kv (square self-attention); got ",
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
        TORCH_CHECK(false, "flash_v3: only fp16 and bf16 are supported (fp32 is the oracle's job)");

    TORCH_CHECK(cudaGetLastError() == cudaSuccess, "flash_v3: kernel launch failed");
    return o;
}

// The shipped path. `kDefaultArm` is the committed lever; if a later measurement shows a different
// cp.async arm faster, this constant is the one line that changes (design.md D-k).
torch::Tensor forward(torch::Tensor q, torch::Tensor k, torch::Tensor v, bool causal) {
    return forward_with_arm(std::move(q), std::move(k), std::move(v), causal, kDefaultArm);
}

// ---------------------------------------------------------------------------------------------------
// Read-only introspection. Used only by tests and the evidence scripts, which assert bank-conflict
// *properties* rather than scanning this file for a `^` or a `cp.async` (EV-37). No kernel is launched
// and no CUDA context is needed: these evaluate the same `constexpr __host__ __device__` Calculations
// the kernel uses, on the host.
// ---------------------------------------------------------------------------------------------------

std::map<std::string, int64_t> layout_ids() {
    return {{fa5090::RowMajor::name(), kRowMajor},
            {fa5090::XorSwizzle::name(), kXorSwizzle},
            {TmaLayout::name(), kTmaSwizzle128}};
}

std::map<std::string, int64_t> arm_ids() {
    std::map<std::string, int64_t> out;
    for (int i = 0; i < kNumArms; i++) out[kArms[i].name] = i;
    return out;
}

// (stages, layout id) for an arm, so a test can enumerate the matrix without restating it.
std::map<std::string, int64_t> arm_info(int64_t arm) {
    check_arm(arm);
    return {{"stages", kArms[arm].stages}, {"layout", kArms[arm].layout},
            {"is_async", kArms[arm].kind != StageKind::Scalar ? 1 : 0},
            {"is_tma", kArms[arm].kind == StageKind::Tma ? 1 : 0}};
}

int64_t tile_rows() { return BC; }

int64_t layout_row_halves(int64_t layout, int64_t head_dim) {
    check_layout(layout);
    check_head_dim(head_dim);
    const int D = narrow(head_dim, "head_dim");
    return with_layout(layout, [&](auto lay) -> int64_t {
        return decltype(lay)::row_halves(D);
    });
}

// The STATIC shared memory one arm's kernel actually allocates, read out of the driver rather than
// computed from `sizeof`. The distinction is load-bearing and it is what the barrier figure below gets
// wrong: `tma_bars` is `(stages + 1)` 8-byte mbarriers, i.e. 16 B at depth 1 and 24 B at depth 2, but the
// static shared-memory allocation granularity on sm_120 is 128 B, so the driver charges **128 B for
// both** — and the cp.async/scalar arms are charged 0, because the array is dead code there and ptxas
// removes it. `sizeof` cannot see either fact. Cross-checked against
// `launch__shared_mem_per_block_static` in the committed NCU reports by
// `test_the_smem_accounting_agrees_with_every_committed_ncu_report` (S5 external review, F-10).
template <typename T, int D, typename L, StageKind K, int NS>
int64_t static_smem_of() {
    using Stage = typename SelectStage<K, NS, T, D, L>::type;
    cudaFuncAttributes attr{};
    const cudaError_t e = cudaFuncGetAttributes(&attr, flash_v3_kernel<T, D, L, Stage>);
    TORCH_CHECK(e == cudaSuccess, "flash_v3: cudaFuncGetAttributes failed while measuring static shared "
                "memory: ", cudaGetErrorString(e), ". This query needs a usable CUDA device.");
    return (int64_t)attr.sharedSizeBytes;
}

template <typename L, StageKind K, int NS>
int64_t static_smem_by_head_dim(int D) {
    return D == 64 ? static_smem_of<__half, 64, L, K, NS>()
                   : static_smem_of<__half, 128, L, K, NS>();
}

// Static shared memory is a property of the *instantiation*, so this switch mirrors `launch_by_arm`'s.
// A third hand-written enumeration of `kArms` is a cost; it is paid rather than avoided because the
// alternative — deriving the figure from `kind == Tma ? 128 : 0` — is exactly the `sizeof`-style model
// F-10 found wrong. `-Wswitch` flags an omission here at compile time and the static_assert pins the set
// size, the same two guards `launch_by_arm` relies on. Only `__half` is queried: the staging path is
// typed by element *width*, so the bf16 instantiation allocates the same static bytes (the same reason
// `v3_regs.json`'s fp16/bf16 register costs are asserted equal).
int64_t arm_static_smem_bytes(int64_t arm, int D) {
    using RM = fa5090::RowMajor;
    using XS = fa5090::XorSwizzle;
    switch (arm) {
        case kScalar:           return static_smem_by_head_dim<XS, StageKind::Scalar, 1>(D);
        case kCpAsync1:         return static_smem_by_head_dim<XS, StageKind::CpAsync, 1>(D);
        case kCpAsync2:         return static_smem_by_head_dim<XS, StageKind::CpAsync, 2>(D);
        case kCpAsync3:         return static_smem_by_head_dim<XS, StageKind::CpAsync, 3>(D);
        case kCpAsync2RowMajor: return static_smem_by_head_dim<RM, StageKind::CpAsync, 2>(D);
        case kTma2:             return static_smem_by_head_dim<TmaLayout, StageKind::Tma, 2>(D);
        case kTma1:             return static_smem_by_head_dim<TmaLayout, StageKind::Tma, 1>(D);
    }
    static_assert(kNumArms == kTma1 + 1,
                  "kArms and arm_static_smem_bytes's switch must enumerate the same set of arms");
    TORCH_CHECK(false, "flash_v3: unhandled arm ", arm, " in the static shared-memory query");
    return 0;
}

int64_t device_attr(cudaDeviceAttr which, const char* what) {
    int dev = 0, value = 0;
    TORCH_CHECK(cudaGetDevice(&dev) == cudaSuccess,
                "flash_v3: no current CUDA device, so ", what, " cannot be read from the driver");
    const cudaError_t e = cudaDeviceGetAttribute(&value, which, dev);
    TORCH_CHECK(e == cudaSuccess, "flash_v3: cudaDeviceGetAttribute(", what, ") failed: ",
                cudaGetErrorString(e));
    return (int64_t)value;
}

// Per-CTA shared-memory accounting for an arm. Five separate quantities, deliberately not one "total":
//
//   dynamic        what the launch REQUESTS (`launch__shared_mem_per_block_dynamic`), including the TMA
//                  arm's swizzle atom.
//   barriers       the mbarrier bytes the launcher charges against the per-block ceiling. NOT the static
//                  allocation — see `arm_static_smem_bytes`. Kept because `total`/`fits` are the
//                  launcher's own model and every over-budget refusal in the evidence quotes them.
//   total          dynamic + barriers, i.e. the figure the launch-time ceiling check uses.
//   ceiling/fits   the 99 KB per-BLOCK limit, and whether this arm may launch at all.
//   static         what ptxas declared and the driver charges, from `cudaFuncGetAttributes`.
//   reserved       the flat driver reservation per block (`cudaDevAttrReservedSharedMemoryPerBlock`).
//   allocated      dynamic + static + reserved == `launch__shared_mem_per_block_allocated`. This is the
//                  OCCUPANCY-relevant figure, and the one the D-2 verdict turns on: `tma_1` at D=128
//                  allocates 51,328 B, so 2 x 51,328 = 102,656 misses the 102,400 B per-SM budget by
//                  256 B and the arm drops to one CTA per SM. `total` cannot see that: it is 256 B and
//                  1,024 B smaller and compares against a different limit.
//   per_sm_budget  `cudaDevAttrMaxSharedMemoryPerMultiprocessor` (102,400 B on GB202), a per-SM budget —
//                  distinct from `ceiling`, which is per block.
//   ctas_per_sm    per_sm_budget / allocated, i.e. `launch__occupancy_limit_shared_mem`. 0 means the arm
//                  cannot launch at all.
//
// Reported separately because the S5 external review (F-10) found the two-term model (`dynamic +
// barriers` called `total`) short of the terms the occupancy conclusion actually rests on: it omits the
// 128 B static allocation and the 1,024 B driver reservation, 1,152 B in total, against a margin of 256 B.
std::map<std::string, int64_t> arm_smem_bytes(int64_t arm, int64_t head_dim) {
    check_arm(arm);
    check_head_dim(head_dim);
    const int D = narrow(head_dim, "head_dim");
    const bool tma = kArms[arm].kind == StageKind::Tma;
    // The TMA arm additionally requests one swizzle atom so the tile base can be aligned up; a hardware
    // swizzle keys off the absolute address (smem_layout.cuh). Reported, not hidden: it is a cost of TMA.
    const int64_t dyn = (int64_t)arm_smem_request(arm, D)
                      + (tma ? (int64_t)fa5090::kSwizzleAtomBytes : 0);
    // Barriers live in *static* shared memory, so they do not appear in
    // launch__shared_mem_per_block_dynamic — but they do count against the per-block ceiling.
    const int64_t bars = tma ? (int64_t)((kArms[arm].stages + 1) * sizeof(uint64_t)) : 0;
    const int64_t stat = arm_static_smem_bytes(arm, D);
    const int64_t reserved = device_attr(cudaDevAttrReservedSharedMemoryPerBlock, "reserved smem/block");
    const int64_t budget = device_attr(cudaDevAttrMaxSharedMemoryPerMultiprocessor, "smem/SM budget");
    const int64_t allocated = dyn + stat + reserved;
    return {{"dynamic", dyn}, {"barriers", bars}, {"total", dyn + bars},
            {"ceiling", (int64_t)SMEM_CEILING}, {"fits", (dyn + bars < (int64_t)SMEM_CEILING) ? 1 : 0},
            {"static", stat}, {"reserved", reserved}, {"allocated", allocated},
            {"per_sm_budget", budget}, {"ctas_per_sm", allocated > 0 ? budget / allocated : 0}};
}

// The full logical-to-physical map for a `rows x head_dim` tile, row-major in the *logical* index, so a
// test can check injectivity and containment.
torch::Tensor layout_offsets(int64_t layout, int64_t head_dim, int64_t rows) {
    check_layout(layout);
    check_head_dim(head_dim);
    // Bounded well below INT_MAX: the caller wants a tile, and the largest the kernel ever stages is
    // BR + 3*2*BC rows. A generous ceiling keeps the probe useful for boundary exploration without
    // letting a stray argument request a multi-terabyte allocation.
    constexpr int kMaxRows = 16 * (BR + 3 * 2 * BC);
    TORCH_CHECK(rows > 0 && rows <= kMaxRows,
                "flash_v3: rows must be in [1, ", kMaxRows, "]; got ", rows);
    const int D = narrow(head_dim, "head_dim");
    auto out = torch::empty({rows * head_dim}, torch::TensorOptions().dtype(torch::kLong));
    auto a = out.accessor<int64_t, 1>();
    with_layout(layout, [&](auto lay) -> int {
        for (int r = 0; r < (int)rows; r++)
            for (int c = 0; c < D; c++)
                a[(int64_t)r * D + c] = decltype(lay)::offset(r, c, D);
        return 0;
    });
    return out;
}

// The 32 per-lane byte offsets one `ldmatrix.x4` at (row_base, col_base) would issue — computed by the
// same `ldmatrix_elem_index` the kernel calls, so the bank model in the test measures the kernel's real
// access pattern rather than a reimplementation of it.
torch::Tensor layout_probe(int64_t layout, int64_t head_dim, int64_t row_base, int64_t col_base) {
    check_layout(layout);
    check_head_dim(head_dim);
    const int D = narrow(head_dim, "head_dim");
    TORCH_CHECK(row_base >= 0 && row_base % 16 == 0 && row_base + 16 <= BC,
                "flash_v3: row_base must be a multiple of 16 in [0, ", BC - 16, "], got ", row_base);
    TORCH_CHECK(col_base >= 0 && col_base % 16 == 0 && col_base + 16 <= D,
                "flash_v3: col_base must be a multiple of 16 in [0, ", D - 16, "], got ", col_base);
    auto out = torch::empty({32}, torch::TensorOptions().dtype(torch::kLong));
    auto a = out.accessor<int64_t, 1>();
    const int r0 = narrow(row_base, "row_base"), c0 = narrow(col_base, "col_base");
    with_layout(layout, [&](auto lay) -> int {
        for (int lane = 0; lane < 32; lane++)
            a[lane] = (int64_t)ldmatrix_elem_index<decltype(lay)>(r0, c0, lane, D) * (int64_t)ELEM_BYTES;
        return 0;
    });
    return out;
}

// NEW IN v3, and the reason it exists: S4 changes the shared-memory *write* pattern while leaving the
// read pattern alone, so S3's conflict proof does not transfer (S3 handoff). These are the 32 per-lane
// destination byte offsets one warp of a staging pass writes, starting at window `window_base`, from the
// kernel's own `staging_elem_index`. One window is 16 B — what one cp.async moves.
torch::Tensor staging_probe(int64_t layout, int64_t head_dim, int64_t window_base) {
    check_layout(layout);
    check_head_dim(head_dim);
    const int D = narrow(head_dim, "head_dim");
    const int64_t windows = (int64_t)BC * head_dim / WINDOW_HALVES;
    TORCH_CHECK(window_base >= 0 && window_base % 32 == 0 && window_base + 32 <= windows,
                "flash_v3: window_base must be a multiple of 32 in [0, ", windows - 32, "] (a warp "
                "writes 32 consecutive windows); got ", window_base);
    auto out = torch::empty({32}, torch::TensorOptions().dtype(torch::kLong));
    auto a = out.accessor<int64_t, 1>();
    const int w0 = narrow(window_base, "window_base");
    with_layout(layout, [&](auto lay) -> int {
        for (int lane = 0; lane < 32; lane++)
            a[lane] = (int64_t)staging_elem_index<decltype(lay)>(w0 + lane, D) * (int64_t)ELEM_BYTES;
        return 0;
    });
    return out;
}

// ---------------------------------------------------------------------------------------------------
// TMA staging probe. Runs the TMA arm's REAL descriptor and barrier path over one tile and returns the
// raw shared-memory image, so a test can assert that what the copy engine writes is what
// `TmaSwizzle128` claims (spec v3-tma-arm, "TMA writes exactly the layout the policy predicts").
//
// This is the one property that cannot be checked by comparing kernel output: a layout policy and a
// staging path that are *consistently wrong together* produce correct results, because the ldmatrix
// reads undo whatever the stores did. The probe compares against the policy independently.
//
// `group_inside_row` selects the rejected dimension arrangement, so the claim that it is 2x conflicted
// is falsifiable rather than folkloric.
// ---------------------------------------------------------------------------------------------------
namespace {

template <int D>
__global__ void tma_stage_probe_kernel(const __grid_constant__ fa5090::TmaMaps maps,
                                       uint16_t* __restrict__ out, int row0, int head, int batch,
                                       uint32_t* __restrict__ smem_base_align, int pad_bytes) {
    extern __shared__ __align__(128) char smem_raw[];
    // Align exactly as the kernel does, then apply `pad_bytes` as a deliberate MISalignment so a test can
    // demonstrate that the atom alignment is load-bearing rather than cargo-cult.
    const size_t raw = __cvta_generic_to_shared(smem_raw);
    char* base = smem_raw + (fa5090::align_up_to_swizzle_atom(raw) - raw);
    uint16_t* tile = reinterpret_cast<uint16_t*>(base + pad_bytes);
    __shared__ __align__(8) uint64_t bar;

    constexpr int HALVES = BC * D;
    // Poison first, so a slot the copy never touches is visibly untouched rather than plausibly zero.
    for (int i = threadIdx.x; i < HALVES; i += NTHREADS) tile[i] = 0xDEADu;
    if (threadIdx.x == 0) {
        // Report the alignment the runtime actually gave us. `__align__` on an `extern __shared__` array
        // is a request, and a swizzled TMA destination must be 128 B aligned.
        *smem_base_align = (uint32_t)(__cvta_generic_to_shared(tile) & (fa5090::kSwizzleAtomBytes - 1));
        fa5090::mbar_init(&bar, 1);
        fa5090::fence_proxy_async_shared();
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        fa5090::mbar_arrive_expect_tx(&bar, (uint32_t)(HALVES * ELEM_BYTES));
        fa5090::tma_load_tile_5d(tile, &maps.k, &bar, 0, row0, 0, head, batch);
    }
    fa5090::mbar_wait_parity(&bar, 0);
    __syncthreads();

    for (int i = threadIdx.x; i < HALVES; i += NTHREADS) out[i] = tile[i];
}

}  // namespace

std::map<std::string, torch::Tensor> tma_stage_probe(torch::Tensor src, int64_t row0, int64_t head,
                                                     int64_t batch, bool group_inside_row,
                                                     int64_t pad_bytes) {
    TORCH_CHECK(src.is_cuda() && src.is_contiguous() && src.dim() == 4,
                "flash_v3: tma_stage_probe wants a contiguous CUDA [B, H, N, D] tensor");
    TORCH_CHECK(src.scalar_type() == torch::kHalf, "flash_v3: tma_stage_probe uses 2-byte elements");
    const int B = src.size(0), H = src.size(1), N = src.size(2), D = src.size(3);
    check_head_dim(D);
    // `row0` was previously bounded below only, then narrowed with a bare `(int)`. The file's own policy
    // (see `narrow`) exists because that is how 2^40 silently becomes 0 and returns row 0's tile as
    // though it were row 2^40's — indistinguishable from a correct answer. S4 sharded review, S2.
    TORCH_CHECK(row0 >= 0 && row0 < N && head >= 0 && head < H && batch >= 0 && batch < B,
                "flash_v3: tma_stage_probe coordinates out of range (row0 must be in [0, ", N, "))");
    (void)narrow(row0, "row0");
    const c10::cuda::CUDAGuard guard(src.device());

    fa5090::TmaMaps maps{};
    const CUresult r = fa5090::tma_encode_tile(&maps.k, src.data_ptr(), B, H, N, D, BC,
                                               CU_TENSOR_MAP_SWIZZLE_128B, group_inside_row);
    TORCH_CHECK(r == CUDA_SUCCESS, "flash_v3: cuTensorMapEncodeTiled failed with CUresult ", (int)r);

    const int64_t halves = (int64_t)BC * D;
    auto out = torch::empty({halves}, src.options().dtype(torch::kShort));
    auto align = torch::zeros({1}, src.options().dtype(torch::kInt));
    TORCH_CHECK(pad_bytes >= 0 && pad_bytes % 16 == 0 && pad_bytes <= 4096,
                "flash_v3: pad_bytes must be a multiple of 16 in [0, 4096]; got ", pad_bytes);
    const size_t smem = (size_t)halves * ELEM_BYTES + (size_t)pad_bytes + fa5090::kSwizzleAtomBytes;
    auto go = [&](auto kern) {
        cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
        kern<<<1, NTHREADS, smem, at::cuda::getCurrentCUDAStream()>>>(
            maps, reinterpret_cast<uint16_t*>(out.data_ptr()), (int)row0, (int)head, (int)batch,
            reinterpret_cast<uint32_t*>(align.data_ptr()), (int)pad_bytes);
    };
    if (D == 64) go(tma_stage_probe_kernel<64>);
    else         go(tma_stage_probe_kernel<128>);
    TORCH_CHECK(cudaGetLastError() == cudaSuccess, "flash_v3: tma_stage_probe launch failed");
    return {{"image", out}, {"smem_base_mod_256", align}};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("tma_stage_probe", &tma_stage_probe,
          "stage one tile through the TMA arm's real descriptor+barrier path and return the raw shared "
          "memory image, plus the dynamic-smem base alignment the runtime actually gave");
    m.def("forward", &forward,
          "v3 attention forward, 16 B cp.async staging at pipeline depth 1 (mma.sync.m16n8k16 + "
          "ldmatrix, fp32 accum). Depth 1, not double-buffered: measured 129.46 against depth 2's "
          "112.79 TFLOPS at N=2048/D=128, because a second stage costs 2 CTAs/SM -> 1 under the 99 KB "
          "ceiling. Use forward_with_arm() to reach the double-buffered arm.");
    m.def("forward_with_arm", &forward_with_arm,
          "v3 attention forward with an explicit staging arm; see arm_ids(). Arm 0 is v2's synchronous "
          "scalar staging and exists as the in-binary control");
    m.def("layout_ids", &layout_ids, "map of layout name -> selector value");
    m.def("arm_ids", &arm_ids, "map of staging-arm name -> selector value");
    m.def("arm_info", &arm_info, "stages / layout / kind flags for one arm");
    m.def("tile_rows", &tile_rows, "BC, the tile row count the TMA layout policy is parameterised by");
    m.def("layout_row_halves", &layout_row_halves, "row pitch in 16-bit elements for a layout");
    m.def("arm_smem_bytes", &arm_smem_bytes,
          "per-CTA shared-memory accounting for an arm: dynamic (what the launch requests) + barriers = "
          "total against the 99 KB per-BLOCK ceiling (fits), and separately dynamic + static + reserved = "
          "allocated against the per-SM budget, with the ctas_per_sm that implies");
    m.def("layout_offsets", &layout_offsets, "logical (r,c) -> physical element index map for a tile");
    m.def("layout_probe", &layout_probe,
          "the 32 per-lane byte offsets one ldmatrix.x4 issues, from the kernel's own address formula");
    m.def("staging_probe", &staging_probe,
          "the 32 per-lane byte offsets one warp of a staging pass writes, from the kernel's own "
          "address formula (new in v3: cp.async changes the shared-memory WRITE pattern)");
}
