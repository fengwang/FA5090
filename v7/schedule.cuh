// v5's work-item enumeration, and the reason it is a file of its own.
//
// EV-20 asks that every query tile be computed exactly once, none dropped, none duplicated, at grid edges.
// Written inline in the kernel — where almost every persistent attention implementation puts it — that claim can
// only be SAMPLED: launch some shapes, count some outputs, and hope the dropped edge tile is in the sample. R-11
// is the risk that it is not.
//
// Everything in this header is therefore a pure Calculation: a total function of its arguments, no state, no
// global memory, no `blockIdx`, no CUDA dependency at all. `blockIdx` is flattened to `item` by the CALLER, so
// the same functions compile into `flash_v7.cu` and into `schedule_host.cpp`, and the host can enumerate every
// shape in the envelope × every scheduler setting and PROVE exact coverage with no GPU
// (`tests/core/test_v5_schedule.py`, which runs in the fast core suite). A device-side counter then proves the
// kernel has not drifted from the host model — the two halves are needed together, because a host proof of the
// wrong model is worth nothing and a device sample of the right one is worth little.
//
// `tests/core/test_v5_scope.py::test_the_schedule_header_is_a_calculation` asserts the purity structurally, so
// the property cannot be lost by a well-meaning edit that adds "just one" atomic.
#pragma once

// The header is compiled by nvcc for the device and by the host compiler for the pybind surface, so the
// execution-space qualifiers have to disappear in the second case. `constexpr` alone would not do it: a
// constexpr function is not implicitly `__device__` without --expt-relaxed-constexpr, and relying on a compiler
// flag for a correctness property is what INV-3 exists to avoid.
#if defined(__CUDACC__)
#define FA5090_HD __host__ __device__
#else
#define FA5090_HD
#endif

namespace fa5090_v7 {

// ---------------------------------------------------------------------------------------------------
// Data. POD, so it crosses the host/device boundary and the pybind boundary without a copy constructor.
// ---------------------------------------------------------------------------------------------------

// The shape the enumeration needs. Deliberately NOT `AttnConfig`: the batch is passed separately because the
// item count is `B * Hq * q_tiles` and keeping `B` out of the struct makes it obvious in every signature that
// the shape alone does not determine the work set. `Hkv` is carried because the GQA head-group mapping is
// re-derived here (R-10), which is the one thing a flat work index can silently get wrong.
struct SchedShape {
    int Nq, Nkv, Hq, Hkv, BR, BC;
};

// One unit of work: this CTA computes query tile `q_tile` of head `hq` in batch `b`, over key blocks
// `[kb_lo, kb_hi)`. Half-open in BLOCKS, not in keys — the key range is `[kb_lo * BC, min(kb_hi * BC, Nkv))`,
// and keeping the unit as blocks is what makes the partition property checkable by integer comparison rather
// than by reconstructing clamped key ranges.
struct WorkItem {
    int b, hq, q_tile, kb_lo, kb_hi;
    // Which split of this tile the item is. Always 0 outside `SplitKv`. Carried in the item rather than
    // recomputed by the caller because the partial-output address depends on it, and two derivations of the same
    // index is one more place for them to disagree.
    int split;
};

enum class SchedKind : int {
    Grid = 0,        // v4's launch exactly: one CTA per (q_tile, hq, b), 3-D grid, one item per CTA.
    Persistent = 1,  // a grid sized to the MACHINE; each CTA loops over items with a `gridDim` stride.
    SplitKv = 2,     // one CTA per (item, split); each owns a slice of the LIVE key-block range.
};

// Kept separate from `SchedKind` on purpose. "Persistence helped" and "ordering helped" are two claims, and
// bundling them would leave the causal imbalance and the wave quantisation inside one number (design D-e).
enum class ItemOrder : int {
    Linear = 0,          // v4's dispatch order: q_tile fastest-varying within each (b, hq).
    HeaviestFirst = 1,   // cost-descending. Under causal, cost is `live_blocks(q_tile) = q_tile + 1`, and
                         // v4's order dispatches each head's CHEAPEST tile first and its most expensive last —
                         // the worst order for a greedy scheduler. LPT is a 4/3-approximation for makespan.
};

// ---------------------------------------------------------------------------------------------------
// Calculations.
// ---------------------------------------------------------------------------------------------------

constexpr int fa_min(int a, int b) { return a < b ? a : b; }
constexpr int fa_max(int a, int b) { return a > b ? a : b; }

constexpr int q_tiles(int Nq, int BR) { return (Nq + BR - 1) / BR; }
constexpr int num_blocks(int Nkv, int BC) { return (Nkv + BC - 1) / BC; }

// v4's `n_eff`, generalised — and the generalisation is the part worth reading.
//
// v4 computes `last_row = q_tile * BR + BR - 1` and does not clamp it, because at BR == BC and Nq a multiple of
// BR it never needs to. Two things change here:
//
//   * `BR != BC` is now legal, so `last_row / BC` is no longer `q_tile`;
//   * `Nq` need not be a multiple of `BR`, so the final tile's nominal last row can lie past the tensor. The
//     rows past `Nq` are never stored (the epilogue skips them), so the key blocks that exist only to serve them
//     are pure waste. Clamping to `Nq - 1` removes exactly those.
//
// The clamp is OUTPUT-neutral rather than instruction-neutral: a fully-masked block contributes `p = 0`,
// `corr = exp(0) = 1.0` and `l = fmaf(l, 1, 0)`, so computing it or not gives the same bits — which is why the
// baseline configuration can still be gated by `torch.equal` against v4 (spec v5-causal-tiering) even though it
// executes fewer blocks on a ragged shape. It matters only when `Nq % BR != 0`; every frozen bench config has
// `Nq % BR == 0`, so no committed benchmark number moves because of it.
constexpr int live_blocks(int q_tile, int BR, int BC, int Nq, int Nkv, bool causal) {
    const int nb = num_blocks(Nkv, BC);
    if (!causal) return nb;
    const int last_row = fa_min(q_tile * BR + BR - 1, Nq - 1);
    // `last_row < 0` is unreachable for a tile the grid contains (Nq >= 1 and q_tile >= 0), but a negative
    // `last_row / BC` would silently produce a NEGATIVE block count rather than an empty range, and a count
    // nobody clamps becomes a loop bound. Guarded rather than argued.
    if (last_row < 0) return 0;
    return fa_min(last_row / BC + 1, nb);
}

// How many work items exist. `Grid` and `Persistent` enumerate the same set — they differ in how many CTAs
// share it — which is what makes them comparable at all.
constexpr long total_items(SchedShape s, int B, SchedKind kind, int splits) {
    const long tiles = (long)q_tiles(s.Nq, s.BR) * s.Hq * B;
    return kind == SchedKind::SplitKv ? tiles * splits : tiles;
}

// The one function both the kernel and the host proof call.
//
// `item` is a flat index the caller derives from `blockIdx` (device) or from a loop (host). Split index is
// MINOR, so one tile's splits are adjacent and therefore likely resident together — which keeps the combine
// pass's inputs produced close in time. Any bijection would satisfy coverage; this one is chosen for locality
// and the choice is recorded rather than implied.
FA5090_HD inline WorkItem decode(long item, SchedShape s, int B, bool causal,
                                 SchedKind kind, ItemOrder order, int splits) {
    const int QT = q_tiles(s.Nq, s.BR);
    const int BH = B * s.Hq;
    const int nsplit = (kind == SchedKind::SplitKv) ? (splits > 1 ? splits : 1) : 1;

    const long tile_idx = item / nsplit;
    const int split = (int)(item % nsplit);

    int q_tile, bh;
    if (order == ItemOrder::HeaviestFirst) {
        // Primary key: descending q_tile. Secondary: (b, hq). So the first BH items are the most expensive tile
        // of EVERY head, then the next-most-expensive, and so on — globally cost-descending rather than
        // cost-descending within each head, which is what LPT needs.
        const int rank = (int)(tile_idx / BH);
        bh = (int)(tile_idx % BH);
        q_tile = QT - 1 - rank;
    } else {
        // v4's flattening: `blockIdx.x + (b * Hq + hq) * gridDim.x`, i.e. q_tile fastest.
        q_tile = (int)(tile_idx % QT);
        bh = (int)(tile_idx / QT);
    }

    WorkItem w;
    w.b = bh / s.Hq;
    w.hq = bh % s.Hq;
    w.q_tile = q_tile;
    w.split = split;

    const int lb = live_blocks(q_tile, s.BR, s.BC, s.Nq, s.Nkv, causal);
    if (nsplit == 1) {
        w.kb_lo = 0;
        w.kb_hi = lb;
    } else {
        // Ceiling division, then clamp both ends to `lb`. This partitions [0, lb) exactly: the ranges are
        // contiguous and non-overlapping by construction, their union is [0, lb), and when `lb < splits * per`
        // the trailing splits get EMPTY ranges (`kb_lo == kb_hi`) rather than an out-of-range one. A causal tile
        // with fewer live blocks than splits is the case that produces them, and the combine pass has to skip
        // such a partial because its `l` is 0 and its `m` is -inf.
        const int per = (lb + nsplit - 1) / nsplit;
        w.kb_lo = fa_min(split * per, lb);
        w.kb_hi = fa_min(w.kb_lo + per, lb);
    }
    return w;
}

// The shared KV head for a query head (E-25, R-10). Split out and used by BOTH the kernel and the host proof,
// because a persistent scheduler re-derives this from a flat index and getting it wrong is a bug that shows up
// only under GQA — MHA has `group == 1` and hides it.
constexpr int kv_head_of(int hq, int Hq, int Hkv) { return hq / (Hq / Hkv); }

// How many CTAs to launch. `Grid` and `SplitKv` launch one CTA per item, so the loop below runs once; only
// `Persistent` caps the grid at the machine's capacity, which is the whole point of it.
constexpr int grid_ctas(long total, SchedKind kind, int ctas_per_sm, int sm_count) {
    if (kind != SchedKind::Persistent) return (int)total;
    const long cap = (long)ctas_per_sm * sm_count;
    return (int)(total < cap ? total : cap);
}

// Whether a given (grid size, item count) pair needs the strided loop at all. Not used by the kernel — it reads
// the stride unconditionally — but the host proof asserts the two agree, so that "the loop runs once for Grid"
// is a checked fact rather than a comment.
constexpr bool one_item_per_cta(long total, int ctas) { return (long)ctas >= total; }

}  // namespace fa5090_v7
