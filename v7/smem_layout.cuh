// smem_layout.cuh — the shared-memory tile layout, as a pure Calculation with three policies.
//
// Copied from v2 (S3's lever) with two changes, and no change at all to `RowMajor` or `XorSwizzle`:
// `Padded` is dropped, and `TmaSwizzle128` is added. S4's lever is the *staging* policy
// (`cp_async.cuh`, `tma.cuh`); the layout is inherited, not re-derived. v2's derivation is reproduced
// below because the new arm depends on every step of it.
//
// `Padded` is gone deliberately. It was S3's cost-comparison arm — measurably conflict-free, measurably
// 1.61x slower, +26 registers at D=128 — and it answers no S4 question, while carrying it forward would
// multiply this session's template instantiation matrix by 1.5x on an axis nobody is measuring. If a
// later session needs it as a real option its register cost must be re-measured, not inherited
// (S3 handoff, deferred risks).
//
// ---------------------------------------------------------------------------------------------------
// Why row-major costs exactly 8x
// ---------------------------------------------------------------------------------------------------
// sm_120 shared memory is 32 banks x 4 B, so the bank pattern repeats every **128 B** (E-3). An
// `ldmatrix.sync.aligned.m8n8.x4.b16` has each of 32 lanes name one row of 8 contiguous 16-bit
// elements = 16 B; the hardware resolves it as **four independent 8x8 gathers** (lanes 0-7, 8-15,
// 16-23, 24-31). One gather moves 8 x 16 B = 128 B, i.e. exactly one wavefront's worth — *if* those
// eight 16 B windows land on eight different parts of the 128 B period.
//
// In a row-major tile the row stride is `2D` bytes: 256 B at D=128, 128 B at D=64. **Both are exact
// multiples of 128**, so every row of a gather starts on the *same four banks*. Eight lanes then
// serialise 8-deep on 4 banks -> 8 wavefronts per gather, x 4 gathers = **32**. That was v1's measured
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
// `m = r & 7`. Because `D` is a multiple of 64, `2rD == 0 (mod 128)` — the row term contributes nothing
// to the bank phase. An `ldmatrix` lane reads from an 8-aligned column `c0 = 8q`, and
// `8q ^ 8m = 8(q ^ m)`, so the byte phase is `16*((q ^ m) mod 8) = 16*((q mod 8) ^ m)`. Across a
// gather's eight rows `r0 + i` (i = 0..7) with `r0 == 0 (mod 8)` — which the kernel's address formula
// guarantees, since gather row bases are `tile*16` and `tile*16 + 8` — we have `m = i`, so the phase
// runs over `16*((q mod 8) ^ i)`, a **permutation of the eight windows**. Every bank is touched exactly
// once -> 1 wavefront per gather, **4 per x4, zero conflicts**.
//
// **S4 depends on one more property of that derivation than S3 used.** Because the XOR only touches
// bits 3-5 of the half index, an 8-aligned column maps to an 8-aligned column: a 16 B window maps to a
// 16 B window. That is exactly `cp.async`'s alignment requirement, so the swizzle survives being
// written by a 16 B asynchronous copy rather than by 8 scalar stores. This is not a lucky coincidence —
// a swizzle specified at 16 B granularity is what an async copy engine needs, which is why the
// hardware's own swizzle modes are specified that way (see `TmaSwizzle128`).
//
// Why `.trans` needs no special case: `ldmatrix.trans` transposes each gathered 8x8 tile *after* the
// gather, and its addressing is byte-identical to the non-trans form (each lane still names one 16 B
// row). A swizzle relocates *where in shared memory* a row's eight halves live, never *which* logical
// elements they are, so the gathered tile — and hence its transpose — is unchanged. V needs nothing.
//
// ---------------------------------------------------------------------------------------------------
// Shape of the interface
// ---------------------------------------------------------------------------------------------------
// Each policy is a pure Calculation: `offset(r, c, D)` and `row_halves(D)`, both total, both
// `constexpr __host__ __device__` from a **single definition**. Host-callable so a test can evaluate
// exactly what the device computes; `constexpr` so the kernel's `D` (a template parameter) folds the
// arithmetic away and shared-memory sizing stays a compile-time constant.
//
// `ldmatrix_elem_index` is the one place the lane -> address mapping is written. The kernel calls it at
// all three `ldmatrix` sites and the `layout_probe` entry point calls it too, so the bank-conflict test
// measures the code the kernel actually runs rather than a reimplementation of it (EV-37: never assert
// a runtime property by scanning source).
//
// **Precondition on every policy: `D % 64 == 0`.** The swizzle's mask reaches 56, so a head dim below
// 64 (or not a multiple of it) would let `c ^ mask` escape its 64-half block, and the mod-128 argument
// above needs `2D == 0 (mod 128)`. The envelope is D in {64, 128} (prd.md §7); the kernel
// static_asserts it and the debug entry points check it.
#pragma once
#include <cstdint>

namespace fa5090_v7 {

// 128 B bank period / 16 B per lane row = 8 windows to distinguish = 3 bits of row index.
constexpr int kSwizzleRowBits = 3;
constexpr int kSwizzleRowMask = (1 << kSwizzleRowBits) - 1;   // 7
// The 8 halves a single lane reads; also the granularity the XOR must preserve, and the number of
// halves one `cp.async` window carries.
constexpr int kLaneHalves = 8;
// The widest innermost extent CU_TENSOR_MAP_SWIZZLE_128B accepts, in halves: 128 B. Measured, not
// assumed — 256 B is rejected with CUDA_ERROR_INVALID_VALUE (profile/s4/tma_spike.json).
constexpr int kSwizzleSpanHalves = 64;

// The 128B swizzle atom: 8 slices x 128 B. A TMA destination must be aligned to THIS, not to the 128 B
// the documentation asks for, or the hardware's notion of "slice 0" is rotated and the tile does not
// match `TmaSwizzle128` below.
//
// Measured, because it cost half a debugging session to find and no document states it. Shifting the
// destination base in 128 B steps moves the XOR mask observed at row 0 through 8, 16, 24, ... 56 and back
// to 0 — i.e. the effective slice phase is `(base / 128) mod 8` and only a 1024 B-aligned base gives
// phase 0. The trap is that the *dynamic* shared-memory base sits after whatever static shared memory a
// kernel declares, so putting the TMA arm's own mbarriers in static shared memory silently rotated the
// layout of the tiles in dynamic shared memory. Nothing failed loudly: the copies completed, no slot was
// left unwritten, and every value was a real element of the tensor — just the wrong one.
//
// `cp.async` is immune to all of this: its swizzle is our arithmetic, computed relative to the tile base,
// so the absolute address is irrelevant. Only a hardware swizzle cares where the tile starts.
constexpr size_t kSwizzleAtomBytes = 1024;

// Round a shared-memory byte offset up to the swizzle atom. Pure; used by both the kernel and the probe
// so a test cannot accidentally verify an alignment the kernel does not perform.
__host__ __device__ __forceinline__ size_t align_up_to_swizzle_atom(size_t addr) {
    return (addr + kSwizzleAtomBytes - 1) & ~(kSwizzleAtomBytes - 1);
}

// v1's layout, kept as v3's in-binary control arm on the layout axis: it shows that an asynchronous
// copy does *not* fix bank conflicts by itself, i.e. that S3's lever and S4's lever are independent.
struct RowMajor {
    static constexpr const char* name() { return "row_major"; }
    __host__ __device__ static constexpr int row_halves(int D) { return D; }
    __host__ __device__ static constexpr int offset(int r, int c, int D) { return r * D + c; }
};

// v2's shipped layout, and v3's. Zero extra bytes, one XOR, conflict-free (derivation above).
struct XorSwizzle {
    static constexpr const char* name() { return "xor_swizzle"; }
    __host__ __device__ static constexpr int row_halves(int D) { return D; }
    __host__ __device__ static constexpr int offset(int r, int c, int D) {
        return r * D + (c ^ ((r & kSwizzleRowMask) * kLaneHalves));
    }
};

// What `CU_TENSOR_MAP_SWIZZLE_128B` measurably writes, for a tile of ROWS rows.
//
// This policy is not a design choice; it is a transcription of hardware behaviour that was measured
// before any of this session's kernel code existed (profile/s4/tma_spike.py, committed as
// profile/s4/tma_spike.json). Three measured facts determine every term:
//
//   1. The mode's XOR permutes 16 B chunks within a 128 B span and is *identical to `XorSwizzle`* —
//      4096/4096 cells matched `slice*64 + (c ^ ((slice&7)*8))`. S3 derived that permutation from the
//      bank period by hand and landed on the one the hardware implements.
//   2. The innermost box extent may not exceed the swizzle span, so at D=128 (a 256 B row) one box
//      cannot span a row. The row is covered by `D / 64` column groups.
//   3. The XOR keys off the **shared-memory slice index**, not the tensor row index. So the descriptor
//      must order its dimensions with the row *inside* the column group, making the slice index
//      `g * ROWS + r`; since ROWS is a multiple of 8, `slice & 7 == r & 7` and the gather stays
//      conflict-free. Ordering the group inside the row gives `slice = (D/64)*r + g`, which takes only
//      four distinct values mod 8 across a gather's eight rows — a 2x conflicted tile that the driver
//      encodes without complaint. That trap is why this comment is this long.
//
// Consequence: column group `g` occupies a contiguous `ROWS * 64`-half region, i.e. the tile is
// **group-major** rather than row-interleaved. At D=64 there is one group and the formula degenerates
// to `XorSwizzle` exactly, so at that head dim the TMA arm and the `cp.async` arm share a byte-identical
// layout — which makes D=64 the cleanest of the two head-to-head comparisons for D-2.
template <int ROWS>
struct TmaSwizzle128 {
    static_assert(ROWS % 8 == 0,
                  "ROWS must be a multiple of 8 or the TMA slice index stops agreeing with the row "
                  "index mod 8, and the gather becomes bank-conflicted (fact 3 above)");
    static constexpr const char* name() { return "tma_swizzle_128b"; }
    // A permutation of the same tile: no extra bytes, so the smem budget matches XorSwizzle's exactly.
    __host__ __device__ static constexpr int row_halves(int D) { return D; }
    __host__ __device__ static constexpr int offset(int r, int c, int D) {
        return (c / kSwizzleSpanHalves) * (ROWS * kSwizzleSpanHalves)
             + r * kSwizzleSpanHalves
             + ((c % kSwizzleSpanHalves) ^ ((r & kSwizzleRowMask) * kLaneHalves));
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

// The single definition of "which shared-memory element does window `w` of a staging pass write".
//
// New in v3, and the reason it exists is that S4 changes the shared-memory *write* pattern while
// leaving the read pattern alone: S3's conflict proof covers `ldmatrix` reads and does not transfer.
// One window is `kLaneHalves` contiguous logical halves = 16 B, which is both what one `cp.async`
// moves and the granularity the swizzle preserves. The iteration space is the *logical* tile, so the
// global read pattern is independent of L and only the destination is permuted.
template <typename L>
__host__ __device__ __forceinline__ int staging_elem_index(int w, int D) {
    const int windows_per_row = D / kLaneHalves;
    return L::offset(w / windows_per_row, (w % windows_per_row) * kLaneHalves, D);
}

// Per-CTA dynamic shared memory for a staging buffer of `rows_total` rows under layout L. Derived from
// the policy's row pitch, never from a literal stride.
template <typename L>
__host__ __device__ static constexpr size_t tile_smem_bytes(int rows_total, int D,
                                                            size_t elem_bytes) {
    return (size_t)rows_total * (size_t)L::row_halves(D) * elem_bytes;
}

}  // namespace fa5090_v7
