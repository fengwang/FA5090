// smem_layout.cuh — the shared-memory tile layout, as a pure Calculation with three policies.
//
// This file is S3's entire lever. v1 stages Q/K/V as row-major `[rows][D]` fp16 tiles and pays an
// **8× shared-memory bank-conflict penalty** on every `ldmatrix`: 32.00 wavefronts per
// `ldmatrix.x4` where 4 is physically sufficient (measured, `profile/s2/v1_bottleneck.json`). Nothing
// else about v2 differs from v1 (INV-3).
//
// ---------------------------------------------------------------------------------------------------
// Why row-major costs exactly 8×
// ---------------------------------------------------------------------------------------------------
// sm_120 shared memory is 32 banks × 4 B, so the bank pattern repeats every **128 B** (E-3). An
// `ldmatrix.sync.aligned.m8n8.x4.b16` has each of 32 lanes name one row of 8 contiguous 16-bit
// elements = 16 B; the hardware resolves it as **four independent 8×8 gathers** (lanes 0-7, 8-15,
// 16-23, 24-31). One gather moves 8 × 16 B = 128 B, i.e. exactly one wavefront's worth — *if* those
// eight 16 B windows land on eight different parts of the 128 B period.
//
// In a row-major tile the row stride is `2D` bytes: 256 B at D=128, 128 B at D=64. **Both are exact
// multiples of 128**, so every row of a gather starts on the *same four banks*. Eight lanes then
// serialise 8-deep on 4 banks → 8 wavefronts per gather, × 4 gathers = **32**. That is the measured
// number, to the integer, at both head dims.
//
// ---------------------------------------------------------------------------------------------------
// Why XOR-ing bits 3-5 of the column index fixes it
// ---------------------------------------------------------------------------------------------------
// We need the eight rows of a gather to occupy eight *distinct* 16 B windows of the 128 B period.
// 128 B / 16 B = 8 windows, so we need exactly 3 bits of entropy, taken from the row index — and they
// must sit at or above bit 3 of the half-index so that a 16 B window maps to a 16 B window (otherwise
// a lane's 8 elements would stop being contiguous, and `ldmatrix`'s 16 B alignment rule would break).
// Bits 3, 4, 5 it is: `c ^ ((r & 7) << 3)`.
//
// Derivation that it is conflict-free. The byte offset of element (r,c) is `2(rD + (c ^ 8m))` with
// `m = r & 7`. Because `D` is a multiple of 64, `2rD ≡ 0 (mod 128)` — the row term contributes nothing
// to the bank phase. An `ldmatrix` lane reads from an 8-aligned column `c₀ = 8q`, and
// `8q ^ 8m = 8(q ^ m)`, so the byte phase is `16·((q ^ m) mod 8) = 16·((q mod 8) ^ m)`. Across a
// gather's eight rows `r₀ + i` (i = 0..7) with `r₀ ≡ 0 (mod 8)` — which the kernel's address formula
// guarantees, since gather row bases are `tile*16` and `tile*16 + 8` — we have `m = i`, so the phase
// runs over `16·((q mod 8) ^ i)`, a **permutation of the eight windows**. Every bank is touched
// exactly once → 1 wavefront per gather, **4 per x4, zero conflicts**. Independent of `q`, of `D`, and
// of the tile's base address provided it is 16 B aligned (a uniform shift rotates the eight windows
// but keeps them distinct) — and 16 B alignment is `ldmatrix`'s own requirement, already met.
//
// It costs **one XOR and zero shared-memory bytes**, which is the whole reason it beats padding
// (below). "Zero bytes" is a claim about shared memory only, and deliberately not a claim that the
// swizzle is free: measured against the row-major control in the same binary it costs **+16 registers
// at head_dim 64** (dropping register-limited occupancy from 4 CTAs/SM to 3) and nothing at head_dim
// 128. See docs/session_4/writeup.md §9 — the expectation that address arithmetic is free was wrong,
// and pretending otherwise here would be the same error S2 made about padding.
//
// Why `.trans` needs no special case: `ldmatrix.trans` transposes each gathered 8×8 tile *after* the
// gather, and its addressing is byte-identical to the non-trans form (each lane still names one 16 B
// row). A swizzle relocates *where in shared memory* a row's eight halves live, never *which* logical
// elements they are, so the gathered tile — and hence its transpose — is unchanged. V needs nothing.
//
// ---------------------------------------------------------------------------------------------------
// Padding is a real alternative, and the reason to prefer a swizzle is cost, not capability
// ---------------------------------------------------------------------------------------------------
// S2's write-up first claimed padding could not fix the conflict, inferring that from two correct
// measurements (D=64 and D=128 conflict identically). Its adversarial verifier refuted this by
// measuring padded strides directly: 144 B and 272 B both reach **4.00 wavefronts with 0 conflicts**,
// because neither is a multiple of 128, so consecutive rows shift by 16 B = 4 banks and eight rows
// spread over all 32. The `Padded` policy below exists so that correction stays honest and measurable.
//
// The trade-off is shared memory. At D=128 an 8-half pad takes the per-CTA request from 49,152 B to
// 52,224 B, and with 99 KB usable per SM that is the difference between **2 CTAs/SM and 1** —
// occupancy straight back to v0's 8.3 %. At D=64 it is 4 CTAs → 3. A swizzle buys the same
// conflict-free access for nothing, which is why `XorSwizzle` is what v2 ships.
//
// ---------------------------------------------------------------------------------------------------
// Shape of the interface
// ---------------------------------------------------------------------------------------------------
// Each policy is a pure Calculation: `offset(r, c, D)` and `row_halves(D)`, both total, both
// `constexpr __host__ __device__` from a **single definition**. Host-callable so a test can evaluate
// exactly what the device computes; `constexpr` so the kernel's `D` (a template parameter) folds the
// arithmetic away and shared-memory sizing stays a compile-time constant.
//
// `ldmatrix_elem_index` is the one place the lane → address mapping is written. The kernel calls it at
// all three `ldmatrix` sites and the `layout_probe` entry point calls it too, so the bank-conflict
// test in `tests/gpu/test_v2_layout.py` measures the code the kernel actually runs rather than a
// reimplementation of it (EV-37: never assert a property by scanning source).
//
// **Precondition on every policy: `D % 64 == 0`.** The swizzle's mask reaches 56, so a head dim below
// 64 (or not a multiple of it) would let `c ^ mask` escape its 64-half block, and the mod-128 argument
// above needs `2D ≡ 0 (mod 128)`. The envelope is D ∈ {64, 128} (prd.md §7); the kernel
// static_asserts it and the debug entry points check it.
#pragma once
#include <cstdint>

namespace fa5090 {

// 128 B bank period / 16 B per lane row = 8 windows to distinguish = 3 bits of row index.
constexpr int kSwizzleRowBits = 3;
constexpr int kSwizzleRowMask = (1 << kSwizzleRowBits) - 1;   // 7
// The 8 halves a single lane reads; also the granularity the XOR must preserve.
constexpr int kLaneHalves = 8;
// One 8-half (16 B) window of padding: the smallest pad that makes the row stride a non-multiple of
// the 128 B bank period while keeping every row 16 B aligned.
constexpr int kPadHalves = 8;

// v1's layout, kept as v2's in-binary control arm: same compiler, same source, same everything except
// the address map. Its predicted wavefront count (32) is what NCU measured on v1.
struct RowMajor {
    static constexpr const char* name() { return "row_major"; }
    __host__ __device__ static constexpr int row_halves(int D) { return D; }
    __host__ __device__ static constexpr int offset(int r, int c, int D) { return r * D + c; }
};

// The shipped layout. Zero extra bytes, one XOR, conflict-free (derivation at the top of this file).
struct XorSwizzle {
    static constexpr const char* name() { return "xor_swizzle"; }
    __host__ __device__ static constexpr int row_halves(int D) { return D; }
    __host__ __device__ static constexpr int offset(int r, int c, int D) {
        return r * D + (c ^ ((r & kSwizzleRowMask) * kLaneHalves));
    }
};

// The measured alternative: also conflict-free, but one row of padding per row of tile.
struct Padded {
    static constexpr const char* name() { return "padded"; }
    __host__ __device__ static constexpr int row_halves(int D) { return D + kPadHalves; }
    __host__ __device__ static constexpr int offset(int r, int c, int D) {
        return r * (D + kPadHalves) + c;
    }
};

// The single definition of "which shared-memory element does lane `lane` of an `ldmatrix.x4` read".
//
// One x4 covers the 16x16 tile at (row_base, col_base): lanes 0-15 supply rows row_base+0..15 at
// column col_base, lanes 16-31 the same rows at column col_base+8. Grouped 8 at a time that is the
// four quadrants, in the order r0 = [0:8][0:8], r1 = [8:16][0:8], r2 = [0:8][8:16], r3 = [8:16][8:16]
// (see mma_sm120.cuh for how those map onto A/B fragments).
//
// Returns an element index, not a byte offset; callers scale by sizeof(T).
template <typename L>
__host__ __device__ __forceinline__ int ldmatrix_elem_index(int row_base, int col_base, int lane,
                                                            int D) {
    return L::offset(row_base + (lane % 16), col_base + (lane / 16) * kLaneHalves, D);
}

// Per-CTA dynamic shared memory for a (BR + 2*BC)-row staging buffer under layout L. Derived from the
// policy's row pitch, never from a literal stride — that is what keeps `Padded` correct at both head
// dims (session_4_contract adversarial_cases #2).
template <typename L>
__host__ __device__ static constexpr size_t tile_smem_bytes(int rows_total, int D,
                                                            size_t elem_bytes) {
    return (size_t)rows_total * (size_t)L::row_halves(D) * elem_bytes;
}

}  // namespace fa5090
