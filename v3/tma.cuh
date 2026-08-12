// tma.cuh — the TMA experiment: `cp.async.bulk.tensor` + `mbarrier`, for D-2 / S-3.
//
// The blueprint left one question open since S0: Qwen's research report makes TMA-accelerated FA2 *the*
// thesis for Blackwell, while ChatGPT's and Gemini's are skeptical, and there is no consumer-Blackwell
// evidence either way (evidence_map D-2, S-3). project_contract §6 requires it settled on our GB202
// during this session. `cp.async` is the committed lever and TMA's documented fallback (R-14).
//
// Everything asserted below about hardware behaviour was **measured before any of this file existed**,
// by `profile/s4/tma_spike.py`: fill global memory with values that encode their own coordinates, copy
// one box, dump shared memory verbatim, and read the permutation off the result. Committed as
// `profile/s4/tma_spike.json`.
//
// ---------------------------------------------------------------------------------------------------
// What TMA is, and what it is not, on sm_120
// ---------------------------------------------------------------------------------------------------
// A tensor map is a 128-byte descriptor, built on the host, that teaches the copy engine the *shape* of
// a tensor: its extents, its strides, the tile ("box") to fetch, and the shared-memory swizzle to apply
// on the way in. The kernel then issues one instruction naming a coordinate, and the engine performs
// address generation, bounds handling and swizzling in hardware.
//
// Three consequences, all of which matter here:
//   * **Out-of-bounds is free.** The descriptor knows the tensor's extents, so a box hanging off the end
//     of the sequence is zero-filled by hardware. v3's `cp.async` arm needs a `src-size = 0` window and
//     a clamped source address to do the same thing (cp_async.cuh); the TMA arm needs nothing. For a
//     ragged `Nkv` this is a genuine, teachable advantage.
//   * **One instruction per tile, issued by one thread.** 2,129,920 `cp.async` warp-instructions become
//     one bulk copy per tile per CTA — but issued by a single elected thread, so the *issue* cost moves
//     off the warp scheduler entirely.
//   * **No multicast, no DSMEM.** On datacenter Blackwell one TMA load can broadcast into several CTAs'
//     shared memory. sm_120 has no such thing (E-10), which removes TMA's main datacenter advantage and
//     is the reason D-2 was ever in doubt.
//
// `.shared::cluster` in the instruction below is the only spelling the ISA offers for the destination
// state space; under the default 1x1x1 cluster it addresses this CTA's own shared memory. It is **not**
// a cluster feature: no `cudaLaunchKernelEx`, no cluster dimensions, no multicast, no distributed shared
// memory anywhere in v3 (D-4). `tests/core/test_v3_scope.py` asserts their absence rather than trusting
// this comment.
//
// ---------------------------------------------------------------------------------------------------
// The descriptor, and the one ordering decision that decides correctness of the *layout*
// ---------------------------------------------------------------------------------------------------
// `CU_TENSOR_MAP_SWIZZLE_128B` permutes 16 B chunks within a 128 B span, and the spike measured that
// permutation to be **exactly** v2's hand-derived `c ^ ((r & 7) * 8)` — 4096/4096 cells. It also
// measured that the innermost box extent may not exceed the swizzle span: 256 B is rejected with
// `CUDA_ERROR_INVALID_VALUE`. So a D=128 row (256 B) is covered as `D / 64 = 2` column groups, and the
// tensor is described as `[B, H, N, D/64, 64]` rather than `[B, H, N, D]`.
//
// That leaves a choice of which dimension sits inside which, and it is not cosmetic. The XOR keys off
// the **shared-memory slice index**, not the tensor row index (measured: a box starting at tensor row 8
// matched `(r-8)&7`, 512/512). Therefore:
//
//   * dims `{64, N, D/64, H, B}`, box `{64, rows, D/64, 1, 1}`  — row INSIDE group.
//     slice = `g*rows + r`; `rows` is a multiple of 8, so `slice & 7 == r & 7`. Conflict-free.
//     This is what `TmaSwizzle128<rows>` transcribes, and what this file encodes.
//   * dims `{64, D/64, N, H, B}`, box `{64, D/64, rows, 1, 1}`  — group inside row.
//     slice = `(D/64)*r + g`, which takes only four distinct values mod 8 across an `ldmatrix` gather's
//     eight rows: a **2x bank-conflicted tile**. The driver encodes it without complaint and the kernel
//     produces correct results, just slower. Measured, and kept as a probe case so the claim is
//     falsifiable rather than folkloric.
//
// ---------------------------------------------------------------------------------------------------
// Why mbarrier here and only here
// ---------------------------------------------------------------------------------------------------
// `cp.async.bulk.tensor` has no `commit_group`/`wait_group` form: completion is signalled through an
// `mbarrier` and there is no alternative. So this arm pays the per-stage phase-parity bookkeeping that
// cp_async.cuh deliberately avoids, and that bookkeeping is adversarial_case #2 (R-7). It is tested by
// the same instrument as everything else — bitwise equality with v2 across 100 repeated runs — plus a
// mutant that never flips the phase.
#pragma once
#include <cstdint>

#ifndef __CUDACC_RTC__
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_runtime.h>
#endif

namespace fa5090 {

// ---------------------------------------------------------------------------------------------------
// Device side: mbarrier + one bulk-tensor copy
// ---------------------------------------------------------------------------------------------------

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void mbar_init(uint64_t* bar, uint32_t arrive_count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;"
                 :: "r"(smem_u32(bar)), "r"(arrive_count) : "memory");
}

// Makes the initialised barrier state visible to the *async proxy* — the copy engine, which is not
// coherent with ordinary shared-memory stores until fenced. Omitting this fence does not corrupt data;
// it hangs, because the engine may observe a barrier that was never initialised. A hang with no wrong
// answer is the hardest kind of omission to attribute, which is why it gets its own named function.
__device__ __forceinline__ void fence_proxy_async_shared() {
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}

// Arrive once and declare how many bytes of asynchronous traffic must also land before the barrier's
// current phase completes. Called by the electing thread only; the barrier's arrive-count is 1 to match.
__device__ __forceinline__ void mbar_arrive_expect_tx(uint64_t* bar, uint32_t bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                 :: "r"(smem_u32(bar)), "r"(bytes) : "memory");
}

// Spin until the barrier's phase `phase` has completed. Every thread of the CTA calls this; it is the
// read-after-write signal that the staged tile has landed.
__device__ __forceinline__ void mbar_wait_parity(uint64_t* bar, uint32_t phase) {
    uint32_t done = 0;
    while (done == 0) {
        asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; "
                     "selp.b32 %0, 1, 0, p; }"
                     : "=r"(done) : "r"(smem_u32(bar)), "r"(phase) : "memory");
    }
}

// One rank-5 tile copy. Coordinates are innermost-first and must match the descriptor's dimension
// order: (column half within the 128 B span, sequence row, column group, head, batch).
__device__ __forceinline__ void tma_load_tile_5d(void* dst, const void* tmap, uint64_t* bar,
                                                 int c_span, int row, int group, int head, int batch) {
    asm volatile("cp.async.bulk.tensor.5d.shared::cluster.global.tile"
                 ".mbarrier::complete_tx::bytes"
                 " [%0], [%1, {%3, %4, %5, %6, %7}], [%2];"
                 :: "r"(smem_u32(dst)), "l"(tmap), "r"(smem_u32(bar)),
                    "r"(c_span), "r"(row), "r"(group), "r"(head), "r"(batch)
                 : "memory");
}

#ifndef __CUDACC_RTC__
// ---------------------------------------------------------------------------------------------------
// Host side: build the descriptor
// ---------------------------------------------------------------------------------------------------

// `cuTensorMapEncodeTiled` is a *driver* API. Reaching it through the runtime's entry-point shim keeps
// `-lcuda` out of the build, which matters because the S0 build spine's flag shape is frozen
// (project_contract §4) and v3 must not be the version that changes how kernels link.
//
// Resolved exactly once, thread-safely. An earlier form was
// `static PFN fn = nullptr; if (fn == nullptr) { ...; fn = ...; }`, which looks like the usual
// function-local-static idiom and is not: C++11 guarantees thread-safe *initialisation* of the static
// (the `= nullptr`), not the later assignment inside the `if`. Two host threads reaching a TMA arm for
// the first time simultaneously therefore raced on `fn` — a genuine data race before any kernel launch.
// It was invisible to the host-thread test because that test warms the path on the main thread first,
// which is exactly the shape of test that cannot see a first-use race. Found by an external review.
//
// A function-local static with an *initialiser* gets the guarantee: the lambda runs once, under the
// compiler's guard variable, and every later call reads an immutable value.
inline PFN_cuTensorMapEncodeTiled_v12000 tma_encode_fn() {
    static const PFN_cuTensorMapEncodeTiled_v12000 fn = []() -> PFN_cuTensorMapEncodeTiled_v12000 {
        void* p = nullptr;
        cudaDriverEntryPointQueryResult q{};
        const cudaError_t e = cudaGetDriverEntryPointByVersion(
            "cuTensorMapEncodeTiled", &p, 12000, cudaEnableDefault, &q);
        if (e != cudaSuccess || q != cudaDriverEntryPointSuccess || p == nullptr) return nullptr;
        return reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(p);
    }();
    return fn;
}

// `cuTensorMapEncodeTiled` is a driver API, so it needs a *current context* — and the driver's current
// context is **thread-local**, while everything that would normally create one is not.
//
// Measured: calling the TMA arm from a fresh host thread returns `CUDA_ERROR_INVALID_CONTEXT` (201), even
// though `forward_with_arm` has already constructed a `c10::cuda::CUDAGuard` and allocated the output
// tensor in that thread. Two independent reasons, both worth knowing:
//   * `c10::cuda::CUDAGuard` caches "the current device" in a process-global, so in a new thread it sees
//     the device it wants already selected and skips `cudaSetDevice` entirely.
//   * PyTorch's caching allocator serves `empty_like` out of a cached block, making no CUDA API call.
// So the thread can do apparently-CUDA work without ever binding a context.
//
// Any runtime call fixes it (`cudaFree(nullptr)`, `cudaSetDevice`, a real allocation all work). We do it
// once per thread rather than once per launch: a per-launch runtime call would show up in the very
// benchmark that decides D-2, and biasing a TMA-vs-`cp.async` comparison with our own bookkeeping is
// exactly what INV-6 exists to prevent.
//
// `cp.async` needs none of this — it is pure PTX with no host-side call — which is itself part of TMA's
// cost profile.
inline void ensure_cuda_context_bound() {
    static thread_local bool bound = false;
    if (!bound) {
        cudaFree(nullptr);   // canonical no-op that forces lazy primary-context binding
        bound = true;
    }
}

// Describe a `[batch, heads, seqlen, head_dim]` 2-byte tensor as `[batch, heads, seqlen, D/64, 64]` and
// take a `rows x head_dim` tile out of it.
//
// `swizzle` and `group_inside_row` are parameters rather than constants so that the probe can encode the
// rejected arrangement too: a claim that one ordering is conflict-free and the other is not should be
// checkable, not asserted (EV-36/EV-37).
//
// Returns the `CUresult`; `CUDA_ERROR_NOT_INITIALIZED` if the entry point could not be resolved.
inline CUresult tma_encode_tile(CUtensorMap* out, void* base, int batch, int heads, int seqlen,
                                int head_dim, int rows, CUtensorMapSwizzle swizzle,
                                bool group_inside_row) {
    auto fn = tma_encode_fn();
    if (fn == nullptr) return CUDA_ERROR_NOT_INITIALIZED;
    ensure_cuda_context_bound();

    constexpr uint64_t E = 2;                       // bytes per element (fp16 / bf16 alike)
    const uint64_t span = 64;                       // halves in one 128 B swizzle span
    const uint64_t groups = (uint64_t)head_dim / span;
    const uint64_t row_stride = (uint64_t)head_dim * E;
    const uint64_t grp_stride = span * E;
    const uint64_t head_stride = (uint64_t)seqlen * row_stride;
    const uint64_t batch_stride = (uint64_t)heads * head_stride;

    uint64_t gdim[5];
    uint64_t gstr[4];                               // strides of dims 1..4, in bytes; dim 0 is implicit
    uint32_t bdim[5];
    uint32_t estr[5] = {1, 1, 1, 1, 1};

    gdim[0] = span;  bdim[0] = (uint32_t)span;
    if (group_inside_row) {                         // the REJECTED arrangement: slice = groups*r + g
        gdim[1] = groups;   gstr[0] = grp_stride;   bdim[1] = (uint32_t)groups;
        gdim[2] = (uint64_t)seqlen; gstr[1] = row_stride; bdim[2] = (uint32_t)rows;
    } else {                                        // the SHIPPED arrangement: slice = g*rows + r
        gdim[1] = (uint64_t)seqlen; gstr[0] = row_stride; bdim[1] = (uint32_t)rows;
        gdim[2] = groups;   gstr[1] = grp_stride;  bdim[2] = (uint32_t)groups;
    }
    gdim[3] = (uint64_t)heads;  gstr[2] = head_stride;  bdim[3] = 1;
    gdim[4] = (uint64_t)batch;  gstr[3] = batch_stride; bdim[4] = 1;

    return fn(out, CU_TENSOR_MAP_DATA_TYPE_UINT16, /*rank=*/5, base, gdim, gstr, bdim, estr,
              CU_TENSOR_MAP_INTERLEAVE_NONE, swizzle, CU_TENSOR_MAP_L2_PROMOTION_NONE,
              // OOB_FILL_NONE means "fill out-of-bounds elements with zero" (the NaN variant is for
              // float pipelines). This is what makes the ragged K/V tail free for the TMA arm.
              CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
}

// The three descriptors one launch needs. Passed by value as a `__grid_constant__` kernel parameter, so
// each launch carries its own — a `__constant__` global would be shared mutable state and would race
// between concurrent streams.
struct TmaMaps {
    CUtensorMap q, k, v;
};
#endif  // __CUDACC_RTC__

}  // namespace fa5090
