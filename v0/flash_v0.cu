// v0 — naive tiled FlashAttention forward.
//
// Online softmax (running max m, running sum l, rescaled accumulator), FP32 accumulation, all math on
// the CUDA cores with plain scalar FMA — DELIBERATELY no tensor cores (that is S2's lever; INV-3).
// One CTA per (batch, query-head, query-tile); one thread per query row. K/V blocks are streamed
// through shared memory; the N x N score matrix is never materialized (E-23). This is the course's
// pedagogical "before" kernel: correct and readable, expected to be memory/scalar-bound with the
// tensor pipes idle. Derivation and profile reading: docs/session_2/writeup.md.
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cmath>

namespace {

constexpr int BR = 64;  // query rows per tile == threads per block
constexpr int BC = 64;  // key columns per streamed block

// Element <-> float conversion (only fp16 and bf16 are instantiated; the primary is never used).
template <typename T> __device__ __forceinline__ float to_f(T x);
template <> __device__ __forceinline__ float to_f<__half>(__half x) { return __half2float(x); }
template <> __device__ __forceinline__ float to_f<__nv_bfloat16>(__nv_bfloat16 x) { return __bfloat162float(x); }
template <typename T> __device__ __forceinline__ T from_f(float x);
template <> __device__ __forceinline__ __half from_f<__half>(float x) { return __float2half(x); }
template <> __device__ __forceinline__ __nv_bfloat16 from_f<__nv_bfloat16>(float x) { return __float2bfloat16(x); }

// Grid (num_q_tiles, Hq, B); block BR threads. Thread t owns global query row (q_tile*BR + t).
// Q/K/V layout is [B, H, N, D], D contiguous. K and V share head count Hkv (GQA/MQA).
template <typename T, int D>
__global__ void flash_v0_kernel(const T* __restrict__ q, const T* __restrict__ k,
                                const T* __restrict__ v, T* __restrict__ o,
                                int Nq, int Nkv, int Hq, int Hkv, float scale, bool causal) {
    extern __shared__ char smem_raw[];
    T* Qs = reinterpret_cast<T*>(smem_raw);  // [BR*D]
    T* Ks = Qs + BR * D;                     // [BC*D]
    T* Vs = Ks + BC * D;                     // [BC*D]

    const int q_tile = blockIdx.x, hq = blockIdx.y, b = blockIdx.z, tid = threadIdx.x;
    const int qi = q_tile * BR + tid;               // this thread's global query row
    const int group = Hq / Hkv;                     // GQA/MQA group size (1 == MHA)
    const int hkv = hq / group;                     // shared KV head for this query head (R-10)
    const long q_base = ((long)b * Hq + hq) * (long)Nq * D;      // start of this (b,hq) query rows
    const long kv_base = ((long)b * Hkv + hkv) * (long)Nkv * D;  // start of this (b,hkv) K and V rows

    // Stage this CTA's Q tile into shared memory (all BR rows; each thread later reads its own row).
    for (int idx = tid; idx < BR * D; idx += BR) {
        int r = idx / D, c = idx % D, row = q_tile * BR + r;
        Qs[idx] = (row < Nq) ? q[q_base + (long)row * D + c] : from_f<T>(0.f);
    }
    __syncthreads();

    // Per-row running state in registers (FP32 accumulation, E-13).
    float acc[D];
    #pragma unroll
    for (int d = 0; d < D; d++) acc[d] = 0.f;
    float m = -INFINITY, l = 0.f;

    const int last_row = q_tile * BR + BR - 1;      // highest query row in this tile (causal skip)
    const int num_kb = (Nkv + BC - 1) / BC;

    for (int kb = 0; kb < num_kb; kb++) {
        const int k0 = kb * BC;
        if (causal && k0 > last_row) break;          // whole block strictly above the tile -> skip (E-24)

        // Stage this K/V block into shared memory (guard the ragged tail; V shares kv_base with K).
        for (int idx = tid; idx < BC * D; idx += BR) {
            int c = idx / D, e = idx % D, key = k0 + c;
            if (key < Nkv) {
                Ks[idx] = k[kv_base + (long)key * D + e];
                Vs[idx] = v[kv_base + (long)key * D + e];
            } else {
                Ks[idx] = from_f<T>(0.f);
                Vs[idx] = from_f<T>(0.f);
            }
        }
        __syncthreads();

        if (qi < Nq) {
            for (int c = 0; c < BC; c++) {
                const int key = k0 + c;
                if (key >= Nkv) break;               // ragged tail: no such key (EV-8)
                if (causal && key > qi) break;       // diagonal mask; keys ascending so break is safe (R-8)

                // s = scale * dot(q_row, k_c)  — scalar FMA over D (no tensor cores).
                float s = 0.f;
                #pragma unroll
                for (int d = 0; d < D; d++) s += to_f<T>(Qs[tid * D + d]) * to_f<T>(Ks[c * D + d]);
                s *= scale;

                // Online-softmax update. On the first key m=-inf -> corr=exp(-inf)=0 (NaN-safe).
                float m_new = fmaxf(m, s);
                float corr = expf(m - m_new);        // precise exp; fast-math is S5's lever (INV-7)
                float p = expf(s - m_new);
                l = l * corr + p;
                #pragma unroll
                for (int d = 0; d < D; d++) acc[d] = acc[d] * corr + p * to_f<T>(Vs[c * D + d]);
                m = m_new;
            }
        }
        __syncthreads();                             // finish reads before the next block overwrites smem
    }

    if (qi < Nq) {
        float inv_l = 1.f / l;                       // l >= 1 (every query has >= 1 unmasked key) -> safe
        #pragma unroll
        for (int d = 0; d < D; d++) o[q_base + (long)qi * D + d] = from_f<T>(acc[d] * inv_l);
    }
}

template <typename T>
void launch(const torch::Tensor& q, const torch::Tensor& k, const torch::Tensor& v,
            torch::Tensor& o, int B, int Hq, int Hkv, int Nq, int Nkv, int D, float scale, bool causal) {
    const T* qp = reinterpret_cast<const T*>(q.data_ptr());
    const T* kp = reinterpret_cast<const T*>(k.data_ptr());
    const T* vp = reinterpret_cast<const T*>(v.data_ptr());
    T* op = reinterpret_cast<T*>(o.data_ptr());

    dim3 grid((Nq + BR - 1) / BR, Hq, B), block(BR);
    const size_t smem = (size_t)(BR * D + 2 * BC * D) * sizeof(T);
    TORCH_CHECK(smem < 99u * 1024u, "flash_v0: requested smem ", smem, " B exceeds the 99 KB sm_120 ceiling (E-3)");
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    auto go = [&](auto kern) {
        // Opt in to the sm_120 dynamic-smem ceiling (default cap is 48 KB); benign for smaller tiles.
        cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
        kern<<<grid, block, smem, stream>>>(qp, kp, vp, op, Nq, Nkv, Hq, Hkv, scale, causal);
    };
    if (D == 64) go(flash_v0_kernel<T, 64>);
    else         go(flash_v0_kernel<T, 128>);
}

}  // namespace

// Host entry: validate the envelope fail-closed, then dispatch on dtype (EV-14).
torch::Tensor forward(torch::Tensor q, torch::Tensor k, torch::Tensor v, bool causal) {
    TORCH_CHECK(q.is_cuda() && k.is_cuda() && v.is_cuda(), "flash_v0: inputs must be CUDA tensors");
    TORCH_CHECK(q.is_contiguous() && k.is_contiguous() && v.is_contiguous(), "flash_v0: inputs must be contiguous");
    TORCH_CHECK(q.dim() == 4 && k.dim() == 4 && v.dim() == 4, "flash_v0: inputs must be [B, H, N, D]");
    TORCH_CHECK(q.scalar_type() == k.scalar_type() && q.scalar_type() == v.scalar_type(),
                "flash_v0: q/k/v must share dtype");

    const int B = q.size(0), Hq = q.size(1), Nq = q.size(2), D = q.size(3);
    const int Hkv = k.size(1), Nkv = k.size(2);
    TORCH_CHECK(k.size(0) == B && v.size(0) == B, "flash_v0: batch mismatch across q/k/v");
    TORCH_CHECK(v.size(1) == Hkv && v.size(2) == Nkv, "flash_v0: k and v must share [Hkv, Nkv]");
    TORCH_CHECK(k.size(3) == D && v.size(3) == D, "flash_v0: head_dim mismatch across q/k/v");
    TORCH_CHECK(Hq % Hkv == 0, "flash_v0: heads_q must be divisible by heads_kv (MHA/GQA/MQA)");
    TORCH_CHECK(D == 64 || D == 128, "flash_v0: head_dim must be 64 or 128 (envelope, prd.md §7)");

    auto o = torch::empty_like(q);
    const float scale = 1.0f / std::sqrt((float)D);
    if (q.scalar_type() == torch::kHalf)
        launch<__half>(q, k, v, o, B, Hq, Hkv, Nq, Nkv, D, scale, causal);
    else if (q.scalar_type() == torch::kBFloat16)
        launch<__nv_bfloat16>(q, k, v, o, B, Hq, Hkv, Nq, Nkv, D, scale, causal);
    else
        TORCH_CHECK(false, "flash_v0: only fp16 and bf16 are supported (fp32 is the oracle's job)");

    TORCH_CHECK(cudaGetLastError() == cudaSuccess, "flash_v0: kernel launch failed");
    return o;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("forward", &forward, "v0 naive tiled attention forward (online softmax, fp32 accum, no tensor cores)");
}
