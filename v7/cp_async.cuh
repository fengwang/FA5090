// cp_async.cuh — Ampere-class asynchronous global->shared copy, as inline PTX.
//
// This is S4's lever, in four instructions. It is written as raw PTX rather than through
// `__pipeline_memcpy_async` from <cuda_pipeline_primitives.h>, which is available and would work,
// because two of the choices below are the lesson and an intrinsic hides both: the cache policy, and
// the `src-size` operand that replaces v2's separate ragged-tail store. `mma_sm120.cuh` sets the
// precedent of exposing the ISA the course is about (prd.md §6).
//
// ---------------------------------------------------------------------------------------------------
// What `cp.async` buys, in exact numbers
// ---------------------------------------------------------------------------------------------------
// v2 stages Q/K/V with scalar two-byte loads: 17,039,360 warp-level `LDG` instructions at N=2048,
// D=128, B=2, H=16 (`profile/s3/v2_ncu.json`, `smsp__sass_inst_executed_op_global_ld.sum`). Each warp
// asks for 32 x 2 B = 64 B and each instruction is a scoreboard dependency the consumer must wait on.
// `long_scoreboard` was 65.0 % of v2's stall weight.
//
// One `cp.async` moves 16 B per lane, so a warp moves 512 B and the instruction count falls by exactly
// the width ratio: 17,039,360 / 8 = **2,129,920**. And the copy does not write a register, so there is
// nothing for the consumer to score-board against: completion is tracked per *group* of copies
// (`commit_group` / `wait_group`) instead of per destination register. That is what makes overlap
// possible at all.
//
// ---------------------------------------------------------------------------------------------------
// Why `.cg` and not `.ca`
// ---------------------------------------------------------------------------------------------------
// `.ca` caches the line in L1; `.cg` bypasses L1 and caches in L2 only. A staged K/V tile is read once
// by this CTA and never again — the reuse that matters is *across* CTAs sharing a KV head, and that
// reuse lives in L2 (v2 measures a 95.16 % L2 hit rate against a 3.13 % L1 hit rate). Filling L1 with
// bytes nobody will re-read only evicts the tiles that other CTAs are about to want. `.cg` is also the
// only policy defined for 16 B copies.
//
// Which variant the compiler actually emitted is checkable rather than assumed:
// `sm__sass_inst_executed_op_ldgsts_cache_bypass.sum` counts `.cg` and `..._cache_access.sum` counts
// `.ca`. Recorded in profile/s4/v3_bottleneck.json.
//
// ---------------------------------------------------------------------------------------------------
// Alignment, and why the swizzle survives
// ---------------------------------------------------------------------------------------------------
// A 16 B `cp.async` requires both addresses 16 B aligned. On the shared side that holds because the XOR
// swizzle only touches bits 3-5 of the half index, so an 8-half-aligned column maps to an 8-half-aligned
// column (see smem_layout.cuh). On the global side it holds because a window starts at an 8-half-aligned
// column of a `[..., N, D]` row and `D` is a multiple of 64.
//
// ---------------------------------------------------------------------------------------------------
// The ragged tail, without a second code path
// ---------------------------------------------------------------------------------------------------
// `cp.async.cg.shared.global [dst], [src], cp-size, src-size` fills `cp-size - src-size` trailing bytes
// of the destination with zeros. `src-size = 0` therefore zero-fills the whole window, which is exactly
// what v2's `else { Ks[dst] = 0; }` branch did — with one instruction instead of a divergent branch, and
// with the same instruction family so the counter accounting in v3_bottleneck.json stays one number.
//
// Callers must still hand it an in-bounds source address. We clamp rather than rely on the instruction
// not reading what it was told to ignore: address validity should be a property of the arithmetic, not
// of an ISA guarantee we would be trusting compute-sanitizer to agree with.
#pragma once
#include <cstdint>

namespace fa5090_v7 {

// One 16 B window, global -> shared. `ZeroFill` selects `src-size = 0`, which fills the destination with
// zeros instead of copying. `dst` is a generic pointer into shared memory; `src` a generic/global one.
template <bool ZeroFill>
__device__ __forceinline__ void cp_async_16b(void* dst, const void* src) {
    const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
    // `n` constraints keep cp-size and src-size immediate, which the ISA requires.
    if (ZeroFill) {
        asm volatile("cp.async.cg.shared.global [%0], [%1], %2, %3;"
                     :: "r"(s), "l"(src), "n"(16), "n"(0) : "memory");
    } else {
        asm volatile("cp.async.cg.shared.global [%0], [%1], %2, %3;"
                     :: "r"(s), "l"(src), "n"(16), "n"(16) : "memory");
    }
}

// Close the current issue group. Every `cp.async` issued since the last commit becomes one trackable
// unit.
//
// The pipeline calls this **unconditionally, once per loop iteration, even when it issued nothing.**
// `cp_async_wait_group<N>` waits until at most N groups are outstanding, so the accounting is positional:
// on the last iteration there is no block left to prefetch, and if the commit were skipped the group we
// are waiting *for* would be the only one outstanding, `wait_group<1>` would return immediately, and the
// consumer would read a partially filled stage. An empty group costs nothing and keeps the invariant
// "one group per iteration" true at every iteration. This is the session's first designed-out off-by-one
// (docs/session_5/design.md D-c) and it fails on the last K block of every CTA, i.e. as a subset of
// wrong output rows that varies run to run.
__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;" ::: "memory");
}

// Block until at most `N` issue groups are still outstanding. `N = kStages - 1`.
//
// This orders *this thread's* copies only. The CTA-wide guarantee — every warp's copies for the stage
// about to be consumed have landed — comes from the `__syncthreads()` the caller places immediately
// after. That pairing is why this file needs no `mbarrier`: for a pipeline where all warps both produce
// and consume, `__syncthreads()` already supplies what an mbarrier would, and an mbarrier would add
// per-stage phase-parity state whose mis-tracking is this session's headline risk (R-7). mbarrier is
// used where the hardware leaves no choice: `cp.async.bulk.tensor` in tma.cuh.
template <int N>
__device__ __forceinline__ void cp_async_wait_group() {
    static_assert(N >= 0, "wait depth cannot be negative");
    asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory");
}

}  // namespace fa5090_v7
