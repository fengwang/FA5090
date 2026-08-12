// v2 — v1's tensor-core forward with ONE lever changed: the shared-memory tile layout.
//
// v1 pays an 8× shared-memory bank-conflict penalty on every `ldmatrix`: 32.00 wavefronts per
// `ldmatrix.x4` where 4 is physically sufficient, measured identically at head_dim 64 and 128
// (`profile/s2/v1_bottleneck.json`). The cause is that a row-major `[rows][D]` fp16 tile has a row
// stride of `2D` bytes — 256 B or 128 B — both exact multiples of the 128 B shared-memory bank period,
// so all eight rows of an 8×8 `ldmatrix` gather begin on the same four banks. v2 fixes that by folding
// three bits of the row index into the column index (`smem_layout.cuh` carries the full derivation).
//
// Everything else is deliberately v1's, byte for byte: same grid, same BR=BC=64 tiles, same 4 warps ×
// 128 threads with FA2 split-Q, same scalar strided staging loop (still 17M scalar 2-byte global loads
// — that is S4's `cp.async` lever, and touching it here would make both profiler deltas
// unattributable), same whole-block causal skip plus per-element diagonal mask, same precise `expf`,
// same online-softmax algorithm, same register-resident fp32 accumulators, same epilogue.
// `mma_sm120.cuh` is a **byte-identical** copy of v1's (asserted by `tests/core/test_v2_scope.py`):
// the mma path is S2's lever and is not touched (INV-3).
//
// The layout is a template parameter, not a hard-coded XOR, for four reasons:
//   * `RowMajor` IS v1's layout, so v2 carries its own control arm — same compiler, same source, only
//     the address map differing. All three layouts must produce **bitwise identical** output.
//   * `Padded` makes S2's corrected padding claim measurable rather than asserted: it reaches the same
//     4-wavefront floor, but at D=128 it costs a CTA per SM (2 → 1).
//   * The layout map becomes a named pure Calculation with a testable bank-conflict property, instead
//     of index arithmetic smeared across five address sites.
//   * It is the shape that lets `layout_probe` (below) evaluate the *kernel's own* address formula, so
//     conflict-freedom is asserted arithmetically instead of by scanning source for a `^`.
//
// Only `forward` (= `XorSwizzle`) is registered as an `AttentionImpl`; the other two are reachable via
// `forward_with_layout` for tests and evidence.
#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <climits>
#include <cmath>
#include <map>
#include <string>

#include "mma_sm120.cuh"
#include "smem_layout.cuh"

namespace {

using fa5090::ldmatrix_elem_index;
using fa5090::ldmatrix_x4;
using fa5090::MmaTraits;

constexpr int BR = 64;               // query rows per tile (v1's value, unchanged)
constexpr int BC = 64;               // key columns per streamed block (v1's value, unchanged)
constexpr int WARPS = BR / 16;       // 4 — one m16 query-row tile per warp
constexpr int NTHREADS = WARPS * 32; // 128
constexpr int TILE_ROWS = BR + 2 * BC;   // Q tile + K tile + V tile, in rows
constexpr size_t ELEM_BYTES = 2;     // fp16 and bf16 alike; the layout is typed by width, not by dtype
constexpr size_t SMEM_CEILING = 99u * 1024u;   // E-3: portable sm_120 per-block ceiling

static_assert(BR % 16 == 0, "BR must be a whole number of m16 row-tiles");
static_assert(BC % 16 == 0, "BC must tile the k16 / n8 fragment grid");
static_assert(sizeof(__half) == ELEM_BYTES && sizeof(__nv_bfloat16) == ELEM_BYTES,
              "the layout arithmetic assumes a 2-byte element");

// Layout selector crossing the Python boundary. `tests/gpu/test_v2_layout.py` pins these values via
// `layout_ids()`, so renumbering them fails a test rather than silently probing the wrong layout.
enum LayoutId : int64_t { kRowMajor = 0, kXorSwizzle = 1, kPadded = 2 };
constexpr LayoutId kDefaultLayout = kXorSwizzle;

// Grid (num_q_tiles, Hq, B); block NTHREADS. Warp w owns query rows [q_tile*BR + 16w, +16).
// Q/K/V layout is [B, H, N, D], D contiguous. K and V share head count Hkv (GQA/MQA).
// L is the shared-memory layout policy; it affects shared-memory addresses only. Global loads, the
// arithmetic, and the mma sequence are identical for every L — which is why the outputs must match
// bit for bit.
template <typename T, int D, typename L>
__global__ void flash_v2_kernel(const T* __restrict__ q, const T* __restrict__ k,
                                const T* __restrict__ v, T* __restrict__ o,
                                int Nq, int Nkv, int Hq, int Hkv, float scale, bool causal) {
    using Tr = MmaTraits<T>;
    static_assert(D % 16 == 0, "head_dim must tile the k16 / n8 fragment grid");
    // The swizzle XORs bits 3..5 of the column index, so a head dim that is not a multiple of 64 would
    // let `c ^ mask` escape its 64-half block, and the mod-128 bank argument needs 2D % 128 == 0.
    static_assert(D % 64 == 0, "head_dim must be a multiple of 64 for the swizzle to stay in-row");
    constexpr int NT_S = BC / 8;    // score n-tiles (8 keys each)
    constexpr int NK_QK = D / 16;   // QK^T k-steps (16 head-dim elements each)
    constexpr int NT_O = D / 8;     // output n-tiles (8 head-dim columns each)
    constexpr int NK_PV = BC / 16;  // PV k-steps (16 keys each)
    // Row pitch in elements. `RowMajor`/`XorSwizzle` give D; `Padded` gives D + 8. Every tile base and
    // the shared-memory request derive from this, never from a literal stride.
    constexpr int RH = L::row_halves(D);

    extern __shared__ __align__(16) char smem_raw[];  // 16 B alignment: ldmatrix row-address requirement
    T* Qs = reinterpret_cast<T*>(smem_raw);           // [BR rows of RH]
    T* Ks = Qs + BR * RH;                             // [BC rows of RH]
    T* Vs = Ks + BC * RH;                             // [BC rows of RH]
    // Each tile base is BR*RH or (BR+BC)*RH elements in, i.e. 64*RH*2 = 128*RH bytes — always a
    // multiple of the 128 B bank period, so every tile has the same bank phase and the conflict
    // analysis in smem_layout.cuh holds per tile, not just for the buffer as a whole.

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

    // Stage this CTA's Q tile. Rows past Nq are zeroed so `ldmatrix` never reads uninitialised smem.
    // The iteration space is the *logical* tile (BR x D); only the destination address is swizzled, so
    // the global read pattern is byte-for-byte v1's. Under `Padded` the pad columns are never written
    // and never read (an ldmatrix column base is at most D-16, and a lane reads at most column D-1).
    for (int idx = tid; idx < BR * D; idx += NTHREADS) {
        const int r = idx / D, c = idx % D, row = q_tile * BR + r;
        Qs[L::offset(r, c, D)] = (row < Nq) ? q[q_base + (long)row * D + c] : Tr::from_f(0.f);
    }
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

    for (int kb = 0; kb < num_kb; kb++) {
        const int k0 = kb * BC;
        if (causal && k0 > last_row) break;      // whole block strictly above the tile -> skip (E-24)

        // Stage this K/V block. The ragged tail is zeroed: harmless for V (its weight will be 0) and
        // irrelevant for K, whose scores are masked to -inf below. Relying on the zero fill for K would
        // be a bug — a zero score carries weight exp(0) = 1, not 0.
        for (int idx = tid; idx < BC * D; idx += NTHREADS) {
            const int c = idx / D, e = idx % D, key = k0 + c;
            const int dst = L::offset(c, e, D);
            if (key < Nkv) {
                Ks[dst] = k[kv_base + (long)key * D + e];
                Vs[dst] = v[kv_base + (long)key * D + e];
            } else {
                Ks[dst] = Tr::from_f(0.f);
                Vs[dst] = Tr::from_f(0.f);
            }
        }
        __syncthreads();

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
        __syncthreads();   // finish reads before the next block overwrites smem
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

// Shared-memory request for one CTA under layout L at head dim D (R-18, EV-21). Derived from the
// policy's row pitch so `Padded` is correct at both head dims without a special case.
template <typename L>
size_t smem_request(int D) {
    return fa5090::tile_smem_bytes<L>(TILE_ROWS, D, ELEM_BYTES);
}

template <typename T, typename L>
void launch(const torch::Tensor& q, const torch::Tensor& k, const torch::Tensor& v,
            torch::Tensor& o, int B, int Hq, int Hkv, int Nq, int Nkv, int D, float scale, bool causal) {
    const T* qp = reinterpret_cast<const T*>(q.data_ptr());
    const T* kp = reinterpret_cast<const T*>(k.data_ptr());
    const T* vp = reinterpret_cast<const T*>(v.data_ptr());
    T* op = reinterpret_cast<T*>(o.data_ptr());

    dim3 grid((Nq + BR - 1) / BR, Hq, B), block(NTHREADS);
    const size_t smem = smem_request<L>(D);
    TORCH_CHECK(smem < SMEM_CEILING, "flash_v2: layout ", L::name(), " at head_dim ", D,
                " requests ", smem, " B of shared memory, which exceeds the ", SMEM_CEILING,
                " B sm_120 per-block ceiling (E-3, R-18)");
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    auto go = [&](auto kern) {
        // Opt in to the sm_120 dynamic-smem ceiling (default cap is 48 KB); benign for smaller tiles.
        cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
        kern<<<grid, block, smem, stream>>>(qp, kp, vp, op, Nq, Nkv, Hq, Hkv, scale, causal);
    };
    if (D == 64) go(flash_v2_kernel<T, 64, L>);
    else         go(flash_v2_kernel<T, 128, L>);
}

const char* layout_name(int64_t layout) {
    switch (layout) {
        case kRowMajor:   return fa5090::RowMajor::name();
        case kXorSwizzle: return fa5090::XorSwizzle::name();
        case kPadded:     return fa5090::Padded::name();
        default:          return nullptr;
    }
}

// Fail closed on the selector: an unknown layout must raise, never fall back to a default.
void check_layout(int64_t layout) {
    TORCH_CHECK(layout_name(layout) != nullptr, "flash_v2: unknown shared-memory layout ", layout,
                " (accepted: 0=row_major, 1=xor_swizzle, 2=padded)");
}

template <typename T>
void launch_by_layout(int64_t layout, const torch::Tensor& q, const torch::Tensor& k,
                      const torch::Tensor& v, torch::Tensor& o, int B, int Hq, int Hkv, int Nq,
                      int Nkv, int D, float scale, bool causal) {
    switch (layout) {
        case kRowMajor:
            launch<T, fa5090::RowMajor>(q, k, v, o, B, Hq, Hkv, Nq, Nkv, D, scale, causal);   break;
        case kXorSwizzle:
            launch<T, fa5090::XorSwizzle>(q, k, v, o, B, Hq, Hkv, Nq, Nkv, D, scale, causal); break;
        case kPadded:
            launch<T, fa5090::Padded>(q, k, v, o, B, Hq, Hkv, Nq, Nkv, D, scale, causal);     break;
        default:
            check_layout(layout);
    }
}

void check_head_dim(int64_t D) {
    TORCH_CHECK(D == 64 || D == 128,
                "flash_v2: head_dim must be 64 or 128 (envelope, prd.md §7); got ", D);
}

// The introspection entry points below take int64_t from Python and index with int. Narrowing without a
// range check is how a 2^40 row count silently becomes 0 and returns an under-populated tensor instead of
// an error. These are test-only surfaces, but a public pybind signature is a public surface.
// (S3 sharded review, security shard findings 1 and 2.)
int narrow(int64_t v, const char* what) {
    TORCH_CHECK(v >= 0 && v <= (int64_t)INT_MAX,
                "flash_v2: ", what, " must be in [0, ", INT_MAX, "]; got ", v);
    return (int)v;
}

}  // namespace

// ---------------------------------------------------------------------------------------------------
// Host entry. Validates the envelope fail-closed, then dispatches on layout and dtype (EV-14, EV-41).
//
// The checks below deliberately duplicate guarantees that `AttnConfig` already enforces for callers
// that come through the `AttentionImpl` plug-in, because this pybind entry point is directly reachable
// (`fa5090.impls.v2._module().forward(...)`) and must not rely on a Python-side invariant. They are
// v1's block verbatim; three of them exist because S2's external review demonstrated the consequences
// of their absence:
//   * `Hkv > 0` before `Hq % Hkv` — the modulo is host-side *integer* division, so `heads_kv=0` raised
//     SIGFPE and killed the interpreter with exit 136. Not an exception; a process crash.
//   * `!causal || Nq == Nkv` — the kernel's per-element mask is `key > qi`, i.e. it assumes the
//     standard square lower-triangular mask. Causal cross-attention was silently *accepted* and
//     silently wrong.
//   * every extent `> 0` — zero-length sequences were accepted and launched an empty/degenerate grid.
// ---------------------------------------------------------------------------------------------------
torch::Tensor forward_with_layout(torch::Tensor q, torch::Tensor k, torch::Tensor v, bool causal,
                                  int64_t layout) {
    check_layout(layout);
    TORCH_CHECK(q.is_cuda() && k.is_cuda() && v.is_cuda(), "flash_v2: inputs must be CUDA tensors");
    TORCH_CHECK(q.device() == k.device() && q.device() == v.device(),
                "flash_v2: q/k/v must be on the same CUDA device (got ", q.device(), ", ", k.device(),
                ", ", v.device(), ")");
    TORCH_CHECK(q.is_contiguous() && k.is_contiguous() && v.is_contiguous(),
                "flash_v2: inputs must be contiguous");
    TORCH_CHECK(q.dim() == 4 && k.dim() == 4 && v.dim() == 4, "flash_v2: inputs must be [B, H, N, D]");
    TORCH_CHECK(q.scalar_type() == k.scalar_type() && q.scalar_type() == v.scalar_type(),
                "flash_v2: q/k/v must share dtype");

    const int B = q.size(0), Hq = q.size(1), Nq = q.size(2), D = q.size(3);
    const int Hkv = k.size(1), Nkv = k.size(2);
    // Positive extents FIRST: everything below divides by or indexes with these.
    TORCH_CHECK(B > 0 && Hq > 0 && Nq > 0 && D > 0,
                "flash_v2: q extents must all be positive, got [", B, ", ", Hq, ", ", Nq, ", ", D, "]");
    TORCH_CHECK(Hkv > 0 && Nkv > 0,
                "flash_v2: k/v extents must all be positive, got heads_kv=", Hkv, " seqlen_kv=", Nkv);
    TORCH_CHECK(k.size(0) == B && v.size(0) == B, "flash_v2: batch mismatch across q/k/v");
    TORCH_CHECK(v.size(1) == Hkv && v.size(2) == Nkv, "flash_v2: k and v must share [Hkv, Nkv]");
    TORCH_CHECK(k.size(3) == D && v.size(3) == D, "flash_v2: head_dim mismatch across q/k/v");
    TORCH_CHECK(Hq % Hkv == 0, "flash_v2: heads_q must be divisible by heads_kv (MHA/GQA/MQA); got ",
                Hq, " % ", Hkv);
    check_head_dim(D);
    TORCH_CHECK(!causal || Nq == Nkv,
                "flash_v2: causal masking requires seqlen_q == seqlen_kv (square self-attention); got ",
                Nq, " != ", Nkv, " (envelope, prd.md §7)");

    // Launch on the tensors' device, not merely the ambient current device.
    const c10::cuda::CUDAGuard device_guard(q.device());
    auto o = torch::empty_like(q);
    const float scale = 1.0f / std::sqrt((float)D);
    if (q.scalar_type() == torch::kHalf)
        launch_by_layout<__half>(layout, q, k, v, o, B, Hq, Hkv, Nq, Nkv, D, scale, causal);
    else if (q.scalar_type() == torch::kBFloat16)
        launch_by_layout<__nv_bfloat16>(layout, q, k, v, o, B, Hq, Hkv, Nq, Nkv, D, scale, causal);
    else
        TORCH_CHECK(false, "flash_v2: only fp16 and bf16 are supported (fp32 is the oracle's job)");

    TORCH_CHECK(cudaGetLastError() == cudaSuccess, "flash_v2: kernel launch failed");
    return o;
}

// The shipped path: the XOR swizzle. This is what `FLASH_V2` registers.
torch::Tensor forward(torch::Tensor q, torch::Tensor k, torch::Tensor v, bool causal) {
    return forward_with_layout(std::move(q), std::move(k), std::move(v), causal, kDefaultLayout);
}

// ---------------------------------------------------------------------------------------------------
// Read-only layout introspection. Used only by tests/gpu/test_v2_layout.py, which asserts the
// bank-conflict *property* rather than scanning this file for an XOR (EV-37). No kernel is launched
// and no CUDA context is needed: these evaluate the same `constexpr __host__ __device__` Calculations
// the kernel uses, on the host.
// ---------------------------------------------------------------------------------------------------

std::map<std::string, int64_t> layout_ids() {
    return {{fa5090::RowMajor::name(), kRowMajor},
            {fa5090::XorSwizzle::name(), kXorSwizzle},
            {fa5090::Padded::name(), kPadded}};
}

int64_t layout_row_halves(int64_t layout, int64_t head_dim) {
    check_layout(layout);
    check_head_dim(head_dim);
    const int D = narrow(head_dim, "head_dim");
    switch (layout) {
        case kRowMajor:   return fa5090::RowMajor::row_halves(D);
        case kXorSwizzle: return fa5090::XorSwizzle::row_halves(D);
        default:          return fa5090::Padded::row_halves(D);
    }
}

int64_t smem_bytes(int64_t layout, int64_t head_dim) {
    check_layout(layout);
    check_head_dim(head_dim);
    const int D = narrow(head_dim, "head_dim");
    switch (layout) {
        case kRowMajor:   return (int64_t)smem_request<fa5090::RowMajor>(D);
        case kXorSwizzle: return (int64_t)smem_request<fa5090::XorSwizzle>(D);
        default:          return (int64_t)smem_request<fa5090::Padded>(D);
    }
}

// The full logical-to-physical map for a `rows x head_dim` tile, row-major in the *logical* index, so
// a test can check injectivity and containment.
torch::Tensor layout_offsets(int64_t layout, int64_t head_dim, int64_t rows) {
    check_layout(layout);
    check_head_dim(head_dim);
    // Bounded well below INT_MAX: the caller wants a tile, and the largest the kernel ever stages is
    // BR + 2*BC rows. A generous ceiling keeps the probe useful for boundary exploration without letting
    // a stray argument request a multi-terabyte allocation.
    TORCH_CHECK(rows > 0 && rows <= 16 * TILE_ROWS,
                "flash_v2: rows must be in [1, ", 16 * TILE_ROWS, "] (the kernel stages ", TILE_ROWS,
                "); got ", rows);
    const int D = narrow(head_dim, "head_dim");
    auto out = torch::empty({rows * head_dim}, torch::TensorOptions().dtype(torch::kLong));
    auto a = out.accessor<int64_t, 1>();
    for (int r = 0; r < (int)rows; r++) {
        for (int c = 0; c < D; c++) {
            const int64_t i = (int64_t)r * D + c;
            switch (layout) {
                case kRowMajor:   a[i] = fa5090::RowMajor::offset(r, c, D);   break;
                case kXorSwizzle: a[i] = fa5090::XorSwizzle::offset(r, c, D); break;
                default:          a[i] = fa5090::Padded::offset(r, c, D);     break;
            }
        }
    }
    return out;
}

// The 32 per-lane byte offsets one `ldmatrix.x4` at (row_base, col_base) would issue — computed by the
// same `ldmatrix_elem_index` the kernel calls, so the bank model in the test measures the kernel's
// real access pattern rather than a reimplementation of it.
torch::Tensor layout_probe(int64_t layout, int64_t head_dim, int64_t row_base, int64_t col_base) {
    check_layout(layout);
    check_head_dim(head_dim);
    const int D = narrow(head_dim, "head_dim");
    TORCH_CHECK(row_base >= 0 && row_base % 16 == 0 && row_base + 16 <= TILE_ROWS,
                "flash_v2: row_base must be a multiple of 16 in [0, ", TILE_ROWS - 16, "], got ",
                row_base);
    TORCH_CHECK(col_base >= 0 && col_base % 16 == 0 && col_base + 16 <= D,
                "flash_v2: col_base must be a multiple of 16 in [0, ", D - 16, "], got ", col_base);
    auto out = torch::empty({32}, torch::TensorOptions().dtype(torch::kLong));
    auto a = out.accessor<int64_t, 1>();
    const int r0 = narrow(row_base, "row_base"), c0 = narrow(col_base, "col_base");
    for (int lane = 0; lane < 32; lane++) {
        int elem;
        switch (layout) {
            case kRowMajor:
                elem = ldmatrix_elem_index<fa5090::RowMajor>(r0, c0, lane, D);   break;
            case kXorSwizzle:
                elem = ldmatrix_elem_index<fa5090::XorSwizzle>(r0, c0, lane, D); break;
            default:
                elem = ldmatrix_elem_index<fa5090::Padded>(r0, c0, lane, D);     break;
        }
        a[lane] = (int64_t)elem * (int64_t)ELEM_BYTES;
    }
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("forward", &forward,
          "v2 attention forward, XOR-swizzled shared memory (mma.sync.m16n8k16 + ldmatrix, fp32 accum)");
    m.def("forward_with_layout", &forward_with_layout,
          "v2 attention forward with an explicit shared-memory layout (0=row_major, 1=xor_swizzle, "
          "2=padded); row_major is v1's layout and exists as the A/B control");
    m.def("layout_ids", &layout_ids, "map of layout name -> selector value");
    m.def("layout_row_halves", &layout_row_halves, "row pitch in 16-bit elements for a layout");
    m.def("smem_bytes", &smem_bytes, "per-CTA dynamic shared-memory request for a layout");
    m.def("layout_offsets", &layout_offsets, "logical (r,c) -> physical element index map for a tile");
    m.def("layout_probe", &layout_probe,
          "the 32 per-lane byte offsets one ldmatrix.x4 issues, from the kernel's own address formula");
}
