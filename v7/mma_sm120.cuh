// mma_sm120.cuh — the two sm_120 tensor-core primitives, and nothing else.
//
// The RTX 5090 (GB202, sm_120) drives its 5th-gen tensor cores with *warp-level* `mma.sync.aligned`
// plus `ldmatrix`. It does NOT have Hopper's warpgroup-MMA family (what FlashAttention-3 is built on) or
// datacenter-Blackwell's tensor-core-memory family (FlashAttention-4): `ptxas` rejects the Hopper
// warpgroup fence for sm_120 outright (E-7), and there is no dedicated tensor-core accumulator memory to
// park accumulators in either, so the fp32 accumulators live in registers (E-8). That is the whole reason
// this file exists and looks Ampere-shaped.
//
// The PTX mnemonics of those two absent families are deliberately NOT spelled anywhere in
// `phase3/kernels/v7/`. Phase 3 bans those tokens from this tree, precisely so that a token scan is a
// SUFFICIENT check that the mutable kernel has not reached for a unit this chip does not have — a comment
// that quotes the banned spelling would make the scan report a false positive forever, and a scan with
// exceptions is not a check. `fa5090/kernels/v5/mma_sm120.cuh` keeps the unredacted wording, and the
// measured evidence is E-7 / E-8.
//
// ---------------------------------------------------------------------------------------------------
// mma.sync.aligned.m16n8k16 fragment layouts (PTX ISA), for lane t in 0..31:
//     groupID = t >> 2  (0..7)      tig = t & 3  (thread-in-group)
//
//   A, 16x16, row-major, 4 registers {a0a1, a2a3, a4a5, a6a7}
//     r0 -> row groupID    , col 2*tig + {0,1}          (quadrant rows 0-7,  cols 0-7)
//     r1 -> row groupID + 8, col 2*tig + {0,1}          (quadrant rows 8-15, cols 0-7)
//     r2 -> row groupID    , col 2*tig + {0,1} + 8      (quadrant rows 0-7,  cols 8-15)
//     r3 -> row groupID + 8, col 2*tig + {0,1} + 8      (quadrant rows 8-15, cols 8-15)
//
//   B, 16x8, col-major, 2 registers {b0b1, b2b3}
//     r0 -> k = 2*tig + {0,1}    , n = groupID
//     r1 -> k = 2*tig + {0,1} + 8, n = groupID
//
//   C/D, 16x8, fp32, 4 registers
//     c0,c1 -> row groupID    , col 2*tig + {0,1}
//     c2,c3 -> row groupID + 8, col 2*tig + {0,1}
//
// Two consequences the caller relies on:
//   * A C-fragment *row* is held by exactly one lane quad (lanes 4r..4r+3), so a row-wise reduction is
//     two `__shfl_xor_sync` steps over masks 1 and 2 — no shared memory, no cross-warp traffic.
//   * The C layout of an m16n8 result is bit-for-bit the A layout that the *next* mma wants, which is
//     why FlashAttention's softmax -> PV handoff needs no data movement at all (see flash_v1.cu).
// ---------------------------------------------------------------------------------------------------
#pragma once
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>

namespace fa5090_v7 {

// One `ldmatrix` x4 loads a 16x16 tile of 16-bit elements. The warp is split into 4 groups of 8 lanes;
// group g supplies the 8 row addresses of the g-th 8x8 matrix, and result register r[g] receives it.
// Passing the single address
//
//     &X[row0 + (lane % 16)][col0 + (lane / 16) * 8]
//
// therefore puts the four quadrants of X[row0:row0+16][col0:col0+16] into r0..r3 in the order
//
//     r0 = X[ 0:8 ][ 0:8 ]   r1 = X[ 8:16][ 0:8 ]   r2 = X[ 0:8 ][ 8:16]   r3 = X[ 8:16][ 8:16]
//
// Each lane's address must be 16-byte aligned (8 contiguous 16-bit elements). `.trans` transposes each
// 8x8 matrix as it is loaded, which is how a row-major tile becomes a col-major B operand.
//
// --- How to read those four registers as fragments (the step that is easy to get wrong) -------------
//
// Note what distinguishes the quadrants: r0 vs r1 differ in the ROW half of the tile; r0 vs r2 differ in
// the COLUMN half. An A-fragment wants all four (it is 16x16), so `(r0,r1,r2,r3)` is the whole story.
//
// A B-fragment is different: it is 16(k) x 8(n), i.e. only *eight* wide. So one x4 load covers **two**
// B-fragments, and each of them needs the two registers holding the **low-k and high-k halves of the
// same n**. Which register pair that is depends on one question only:
//
//                       *** which axis of the 16x16 tile carries k? ***
//
// Pair along k; the other axis then enumerates the two n-octets. Applied to attention:
//
//   K, loaded WITHOUT .trans, tile = Ks[key][d]:
//       S = Q.K^T means B = K^T, so n = key and k = d.
//       The tile's rows are keys (n) and its columns are d (k)  ->  k lives in the COLUMN half
//       ->  pair across columns: (r0,r2) and (r1,r3)
//       ->  and the ROW half picks the n-octet: (r0,r2) = keys j0..j0+7, (r1,r3) = keys j0+8..j0+15.
//
//   V, loaded WITH .trans, tile = Vs[key][d]:
//       O = P.V means n = d and k = key. `.trans` flips each 8x8, so in the *fragment* the tile's rows
//       have become its columns: k (= key) now lives in the ROW half.
//       ->  pair across rows: (r0,r1) and (r2,r3)
//       ->  and the COLUMN half picks the n-octet: (r0,r1) = d0..d0+7, (r2,r3) = d0+8..d0+15.
//
// So `(r0,r2)` for K and `(r0,r1)` for V is not an arbitrary convention to memorise — it is the same
// rule ("pair along k") applied to two tiles whose k axis happens to be different, because one of them
// is transposed on the way in. Getting it backwards produces a kernel that runs, does not fault, and is
// silently wrong (risk R-5) — which is why `tests/gpu/test_v1.py` carries closed-form probes that
// distinguish the two pairings rather than relying on the oracle to say "the numbers differ".
template <bool TRANS>
__device__ __forceinline__ void ldmatrix_x4(uint32_t (&r)[4], const void* smem_ptr);

template <>
__device__ __forceinline__ void ldmatrix_x4<false>(uint32_t (&r)[4], const void* smem_ptr) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr));
}

template <>
__device__ __forceinline__ void ldmatrix_x4<true>(uint32_t (&r)[4], const void* smem_ptr) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr));
}

// Per-element-type traits. BF16 is a genuine drop-in: the *only* difference from FP16 is the operand
// type token in the mma mnemonic (`.bf16` for `.f16`) and the packed-conversion intrinsic — same
// m16n8k16 shape, same fragment layouts, same `ldmatrix` (which is typed by bit width, `.b16`, not by
// arithmetic type). That is E-9 made visible in code.
template <typename T>
struct MmaTraits;

template <>
struct MmaTraits<__half> {
    // D = A * B + C with D aliasing C, so the fp32 accumulator never leaves registers (E-8).
    static __device__ __forceinline__ void mma(float (&d)[4], const uint32_t (&a)[4],
                                               const uint32_t (&b)[2]) {
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                     "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                     : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                     : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
    }
    // Pack an ordered fp32 pair into one 16-bit lane pair: `lo` lands in the low half, matching both
    // the mma A-fragment register order (a0 low, a1 high) and little-endian memory order.
    static __device__ __forceinline__ uint32_t pack(float lo, float hi) {
        const __half2 h = __floats2half2_rn(lo, hi);
        return *reinterpret_cast<const uint32_t*>(&h);
    }
    static __device__ __forceinline__ float to_f(__half x) { return __half2float(x); }
    static __device__ __forceinline__ __half from_f(float x) { return __float2half(x); }
};

template <>
struct MmaTraits<__nv_bfloat16> {
    static __device__ __forceinline__ void mma(float (&d)[4], const uint32_t (&a)[4],
                                               const uint32_t (&b)[2]) {
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                     "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                     : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                     : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
    }
    static __device__ __forceinline__ uint32_t pack(float lo, float hi) {
        const __nv_bfloat162 h = __floats2bfloat162_rn(lo, hi);
        return *reinterpret_cast<const uint32_t*>(&h);
    }
    static __device__ __forceinline__ float to_f(__nv_bfloat16 x) { return __bfloat162float(x); }
    static __device__ __forceinline__ __nv_bfloat16 from_f(float x) { return __float2bfloat16(x); }
};

}  // namespace fa5090_v7
