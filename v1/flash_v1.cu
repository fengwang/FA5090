// v1 — tensor-core tiled FlashAttention forward.
//
// Exactly v0's kernel with one lever changed: the two matmuls (QK^T and PV) now run on the 5th-gen
// tensor cores via warp-level `mma.sync.aligned.m16n8k16` fed by `ldmatrix`, with the fp32 accumulators
// register-resident (E-7, E-8). Everything else is deliberately v0's: same grid (one CTA per
// (batch, query-head, query-tile)), same BR=BC=64 tiles, same *byte-identical* shared-memory layout,
// same scalar strided staging, same whole-block causal skip, same precise `expf`, same online-softmax
// algorithm (E-23). No swizzle (S3), no async copy (S4), no fast math (S5), no occupancy tuning (S6).
//
// Two differences fall out of the lever and are called out where they occur:
//   * The block is 128 threads / 4 warps, because a warp is the mma unit and each warp owns one 16-row
//     m16 tile (FA2 split-Q). v0's 64 threads could not hold four such tiles without spilling.
//   * The probabilities P are rounded to the 16-bit input type, because that is what an mma A-operand
//     is; v0 kept P in fp32. This is an INV-7 event — the frozen tolerance is unchanged and the
//     resulting error is measured against it, not accommodated by it.
//
// Fragment-layout **derivation** (why (r0,r2) pairs for K but (r0,r1) for V): mma_sm120.cuh, and
// docs/session_3/writeup.md §2 for the same thing at more length. The normative requirements and their
// test scenarios are docs/session_3/specs/v1-mma-fragment-layout.md. Profile reading: writeup.md §5.
#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cmath>

#include "mma_sm120.cuh"

namespace {

using fa5090::ldmatrix_x4;
using fa5090::MmaTraits;

constexpr int BR = 64;               // query rows per tile (v0's value, unchanged)
constexpr int BC = 64;               // key columns per streamed block (v0's value, unchanged)
constexpr int WARPS = BR / 16;       // 4 — one m16 query-row tile per warp
constexpr int NTHREADS = WARPS * 32; // 128

static_assert(BR % 16 == 0, "BR must be a whole number of m16 row-tiles");
static_assert(BC % 16 == 0, "BC must tile the k16 / n8 fragment grid");

// Grid (num_q_tiles, Hq, B); block NTHREADS. Warp w owns query rows [q_tile*BR + 16w, +16).
// Q/K/V layout is [B, H, N, D], D contiguous. K and V share head count Hkv (GQA/MQA).
template <typename T, int D>
__global__ void flash_v1_kernel(const T* __restrict__ q, const T* __restrict__ k,
                                const T* __restrict__ v, T* __restrict__ o,
                                int Nq, int Nkv, int Hq, int Hkv, float scale, bool causal) {
    using Tr = MmaTraits<T>;
    static_assert(D % 16 == 0, "head_dim must tile the k16 / n8 fragment grid");
    constexpr int NT_S = BC / 8;    // score n-tiles (8 keys each)
    constexpr int NK_QK = D / 16;   // QK^T k-steps (16 head-dim elements each)
    constexpr int NT_O = D / 8;     // output n-tiles (8 head-dim columns each)
    constexpr int NK_PV = BC / 16;  // PV k-steps (16 keys each)

    extern __shared__ __align__(16) char smem_raw[];  // 16 B alignment: ldmatrix row-address requirement
    T* Qs = reinterpret_cast<T*>(smem_raw);           // [BR*D] — same offsets and total bytes as v0
    T* Ks = Qs + BR * D;                              // [BC*D]
    T* Vs = Ks + BC * D;                              // [BC*D]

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
    for (int idx = tid; idx < BR * D; idx += NTHREADS) {
        const int r = idx / D, c = idx % D, row = q_tile * BR + r;
        Qs[idx] = (row < Nq) ? q[q_base + (long)row * D + c] : Tr::from_f(0.f);
    }
    __syncthreads();

    // Q's A-fragments are loop-invariant: load them once and keep them in registers for every key block.
    uint32_t qf[NK_QK][4];
    #pragma unroll
    for (int ks = 0; ks < NK_QK; ks++)
        ldmatrix_x4<false>(qf[ks], &Qs[(warp * 16 + (lane % 16)) * D + ks * 16 + (lane / 16) * 8]);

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
            if (key < Nkv) {
                Ks[idx] = k[kv_base + (long)key * D + e];
                Vs[idx] = v[kv_base + (long)key * D + e];
            } else {
                Ks[idx] = Tr::from_f(0.f);
                Vs[idx] = Tr::from_f(0.f);
            }
        }
        __syncthreads();

        // ---- S = Q K^T on the tensor cores ------------------------------------------------------
        // K needs no transpose. S[i,j] = sum_d Q[i,d]*K[j,d] makes both operands k-major (a "TN" GEMM),
        // and a col-major B operand indexed by key j with contiguous d IS K's row-major smem tile.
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
                ldmatrix_x4<false>(r, &Ks[(j2 * 16 + (lane % 16)) * D + ks * 16 + (lane / 16) * 8]);
                const uint32_t b_lo[2] = {r[0], r[2]};   // keys 16*j2     .. +7
                const uint32_t b_hi[2] = {r[1], r[3]};   // keys 16*j2 + 8 .. +15
                Tr::mma(sacc[2 * j2], qf[ks], b_lo);
                Tr::mma(sacc[2 * j2 + 1], qf[ks], b_hi);
            }
        }

        // ---- online softmax over this warp's 16 x BC score tile ----------------------------------
        // Scale and mask in place while tracking each row's tile max. Unlike v0's scalar loop, an mma
        // tile cannot `break` out of the ragged tail, so keys past Nkv are masked explicitly (and the
        // causal diagonal is masked per element, not per block).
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
        // is row-major [BC][D]. `ldmatrix.trans` does it inside the load, so the smem layout stays
        // exactly v0's — a transposed staging tile would be an smem-layout change, i.e. S3's lever.
        // Read as B fragments the quadrants are two n-tiles of 8 head-dim columns: (r0,r1) then (r2,r3).
        #pragma unroll
        for (int d2 = 0; d2 < NT_O / 2; d2++) {
            #pragma unroll
            for (int s = 0; s < NK_PV; s++) {
                uint32_t r[4];
                ldmatrix_x4<true>(r, &Vs[(s * 16 + (lane % 16)) * D + d2 * 16 + (lane / 16) * 8]);
                const uint32_t b_lo[2] = {r[0], r[1]};   // head-dim cols 16*d2     .. +7
                const uint32_t b_hi[2] = {r[2], r[3]};   // head-dim cols 16*d2 + 8 .. +15
                Tr::mma(oacc[2 * d2], pf[s], b_lo);
                Tr::mma(oacc[2 * d2 + 1], pf[s], b_hi);
            }
        }
        __syncthreads();   // finish reads before the next block overwrites smem
    }

    // Epilogue: normalise and store. Each lane holds two adjacent head-dim values per n-tile, so one
    // packed 32-bit store per (row, n-tile) suffices.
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

template <typename T>
void launch(const torch::Tensor& q, const torch::Tensor& k, const torch::Tensor& v,
            torch::Tensor& o, int B, int Hq, int Hkv, int Nq, int Nkv, int D, float scale, bool causal) {
    const T* qp = reinterpret_cast<const T*>(q.data_ptr());
    const T* kp = reinterpret_cast<const T*>(k.data_ptr());
    const T* vp = reinterpret_cast<const T*>(v.data_ptr());
    T* op = reinterpret_cast<T*>(o.data_ptr());

    dim3 grid((Nq + BR - 1) / BR, Hq, B), block(NTHREADS);
    const size_t smem = (size_t)(BR * D + 2 * BC * D) * sizeof(T);   // identical to v0's footprint
    TORCH_CHECK(smem < 99u * 1024u, "flash_v1: requested smem ", smem, " B exceeds the 99 KB sm_120 ceiling (E-3)");
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    auto go = [&](auto kern) {
        // Opt in to the sm_120 dynamic-smem ceiling (default cap is 48 KB); benign for smaller tiles.
        cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
        kern<<<grid, block, smem, stream>>>(qp, kp, vp, op, Nq, Nkv, Hq, Hkv, scale, causal);
    };
    if (D == 64) go(flash_v1_kernel<T, 64>);
    else         go(flash_v1_kernel<T, 128>);
}

}  // namespace

// Host entry: validate the envelope fail-closed, then dispatch on dtype (EV-14).
//
// The checks below deliberately duplicate guarantees that `AttnConfig` already enforces for callers that
// come through the `AttentionImpl` plug-in, because this pybind entry point is directly reachable
// (`fa5090.impls.v1._module().forward(...)`) and must not rely on a Python-side invariant. Three of them
// were added after the external Codex sharded review (F2) demonstrated the consequences of their absence:
//   * `Hkv > 0` before `Hq % Hkv` — the modulo is host-side *integer* division, so `heads_kv=0` raised
//     SIGFPE and killed the interpreter with exit 136. Not an exception; a process crash.
//   * `!causal || Nq == Nkv` — the kernel's per-element mask is `key > qi`, i.e. it assumes the standard
//     square lower-triangular mask. Causal cross-attention was silently *accepted* and silently wrong.
//   * every extent `> 0` — zero-length sequences were accepted and launched an empty/degenerate grid.
torch::Tensor forward(torch::Tensor q, torch::Tensor k, torch::Tensor v, bool causal) {
    TORCH_CHECK(q.is_cuda() && k.is_cuda() && v.is_cuda(), "flash_v1: inputs must be CUDA tensors");
    TORCH_CHECK(q.device() == k.device() && q.device() == v.device(),
                "flash_v1: q/k/v must be on the same CUDA device (got ", q.device(), ", ", k.device(),
                ", ", v.device(), ")");
    TORCH_CHECK(q.is_contiguous() && k.is_contiguous() && v.is_contiguous(), "flash_v1: inputs must be contiguous");
    TORCH_CHECK(q.dim() == 4 && k.dim() == 4 && v.dim() == 4, "flash_v1: inputs must be [B, H, N, D]");
    TORCH_CHECK(q.scalar_type() == k.scalar_type() && q.scalar_type() == v.scalar_type(),
                "flash_v1: q/k/v must share dtype");

    const int B = q.size(0), Hq = q.size(1), Nq = q.size(2), D = q.size(3);
    const int Hkv = k.size(1), Nkv = k.size(2);
    // Positive extents FIRST: everything below divides by or indexes with these.
    TORCH_CHECK(B > 0 && Hq > 0 && Nq > 0 && D > 0,
                "flash_v1: q extents must all be positive, got [", B, ", ", Hq, ", ", Nq, ", ", D, "]");
    TORCH_CHECK(Hkv > 0 && Nkv > 0,
                "flash_v1: k/v extents must all be positive, got heads_kv=", Hkv, " seqlen_kv=", Nkv);
    TORCH_CHECK(k.size(0) == B && v.size(0) == B, "flash_v1: batch mismatch across q/k/v");
    TORCH_CHECK(v.size(1) == Hkv && v.size(2) == Nkv, "flash_v1: k and v must share [Hkv, Nkv]");
    TORCH_CHECK(k.size(3) == D && v.size(3) == D, "flash_v1: head_dim mismatch across q/k/v");
    TORCH_CHECK(Hq % Hkv == 0, "flash_v1: heads_q must be divisible by heads_kv (MHA/GQA/MQA); got ",
                Hq, " % ", Hkv);
    TORCH_CHECK(D == 64 || D == 128, "flash_v1: head_dim must be 64 or 128 (envelope, prd.md §7)");
    TORCH_CHECK(!causal || Nq == Nkv,
                "flash_v1: causal masking requires seqlen_q == seqlen_kv (square self-attention); got ",
                Nq, " != ", Nkv, " (envelope, prd.md §7)");

    // Launch on the tensors' device, not merely the ambient current device.
    const c10::cuda::CUDAGuard device_guard(q.device());
    auto o = torch::empty_like(q);
    const float scale = 1.0f / std::sqrt((float)D);
    if (q.scalar_type() == torch::kHalf)
        launch<__half>(q, k, v, o, B, Hq, Hkv, Nq, Nkv, D, scale, causal);
    else if (q.scalar_type() == torch::kBFloat16)
        launch<__nv_bfloat16>(q, k, v, o, B, Hq, Hkv, Nq, Nkv, D, scale, causal);
    else
        TORCH_CHECK(false, "flash_v1: only fp16 and bf16 are supported (fp32 is the oracle's job)");

    TORCH_CHECK(cudaGetLastError() == cudaSuccess, "flash_v1: kernel launch failed");
    return o;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("forward", &forward, "v1 tensor-core attention forward (mma.sync.m16n8k16 + ldmatrix, fp32 accum)");
}
