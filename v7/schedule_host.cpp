// The work-schedule Calculation, bound for the HOST — and the reason this is a separate module.
//
// `schedule.cuh` contains no CUDA: no `__global__`, no `blockIdx`, no atomics, no torch. So it compiles with the
// host compiler alone, and that is what makes EV-20 a proof instead of a sample. `tests/core/test_v5_schedule.py`
// enumerates every shape in the envelope × every `(kind, order, splits)` × every interesting grid size, and
// asserts that each `(b, hq, q_tile)` is visited exactly `splits` times and that the key-block ranges partition
// `[0, live_blocks(...))` exactly. No GPU, no CUDA build, ~a second — so it runs in the fast core suite, on every
// change, rather than behind the `gpu` marker.
//
// The device's agreement with this model is a SEPARATE claim, proved by `flash_v7.cu`'s `coverage_counts`, which
// runs the real kernel in counting mode. Two claims, two gates: a host proof of the wrong model is worth nothing,
// and a device sample of the right one is worth little. What this module must not become is a second
// *implementation* — it includes the same header the kernel does, and `tests/core/test_v5_scope.py` asserts the
// header's purity so that inclusion means the same thing on both sides.
//
// Built by `phase3.kernels.v7.build.load_v7_schedule()`, which passes no CUDA flags and needs no device.
#include <torch/extension.h>

#include <map>
#include <string>
#include <vector>

#include "schedule.cuh"

namespace {

using fa5090_v7::ItemOrder;
using fa5090_v7::SchedKind;
using fa5090_v7::SchedShape;
using fa5090_v7::WorkItem;

SchedShape shape_of(int64_t Nq, int64_t Nkv, int64_t Hq, int64_t Hkv, int64_t BR, int64_t BC) {
    TORCH_CHECK(Nq >= 1 && Nkv >= 1 && Hq >= 1 && Hkv >= 1 && BR >= 16 && BC >= 16,
                "schedule: every extent must be positive and the tile at least 16x16; got Nq=", Nq,
                " Nkv=", Nkv, " Hq=", Hq, " Hkv=", Hkv, " BR=", BR, " BC=", BC);
    TORCH_CHECK(Hq % Hkv == 0, "schedule: heads_q must be divisible by heads_kv; got ", Hq, " % ", Hkv);
    TORCH_CHECK(BR % 16 == 0 && BC % 16 == 0, "schedule: BR and BC must be multiples of 16");
    return SchedShape{(int)Nq, (int)Nkv, (int)Hq, (int)Hkv, (int)BR, (int)BC};
}

void check_selectors(int64_t sched_kind, int64_t item_order, int64_t splits) {
    TORCH_CHECK(sched_kind >= 0 && sched_kind <= 2, "schedule: sched_kind must be 0..2; got ", sched_kind);
    TORCH_CHECK(item_order == 0 || item_order == 1, "schedule: item_order must be 0 or 1; got ", item_order);
    TORCH_CHECK(splits >= 1, "schedule: splits must be >= 1; got ", splits);
    TORCH_CHECK(sched_kind == 2 || splits == 1,
                "schedule: splits > 1 requires sched_kind == 2 (split_kv); got ", sched_kind);
}

std::map<std::string, int64_t> decode(int64_t item, int64_t Nq, int64_t Nkv, int64_t Hq, int64_t Hkv,
                                     int64_t BR, int64_t BC, int64_t B, bool causal, int64_t sched_kind,
                                     int64_t item_order, int64_t splits) {
    check_selectors(sched_kind, item_order, splits);
    TORCH_CHECK(B >= 1, "schedule: batch must be positive");
    const SchedShape s = shape_of(Nq, Nkv, Hq, Hkv, BR, BC);
    const long total = fa5090_v7::total_items(s, (int)B, (SchedKind)sched_kind, (int)splits);
    TORCH_CHECK(item >= 0 && item < total,
                "schedule: item ", item, " is outside [0, ", total, "). Decoding an out-of-range item would "
                "return a plausible WorkItem for a tile that does not exist, which is the shape of the defect "
                "the coverage proof exists to catch.");
    const WorkItem w = fa5090_v7::decode((long)item, s, (int)B, causal, (SchedKind)sched_kind,
                                      (ItemOrder)item_order, (int)splits);
    return {{"b", w.b}, {"hq", w.hq}, {"q_tile", w.q_tile}, {"kb_lo", w.kb_lo}, {"kb_hi", w.kb_hi},
            {"split", w.split}};
}

// The whole enumeration for one setting, in one call. Returned flat as
// `[b, hq, q_tile, kb_lo, kb_hi, split] * n` so a Python proof over thousands of settings is not thousands of
// pybind round trips — the envelope × settings product is large enough that the round-trip cost would push this
// out of the fast suite, which is the one property it exists to have.
std::vector<int64_t> enumerate_all(int64_t Nq, int64_t Nkv, int64_t Hq, int64_t Hkv, int64_t BR, int64_t BC,
                                   int64_t B, bool causal, int64_t sched_kind, int64_t item_order,
                                   int64_t splits, int64_t ctas) {
    check_selectors(sched_kind, item_order, splits);
    TORCH_CHECK(B >= 1 && ctas >= 1, "schedule: batch and cta count must be positive");
    const SchedShape s = shape_of(Nq, Nkv, Hq, Hkv, BR, BC);
    const long total = fa5090_v7::total_items(s, (int)B, (SchedKind)sched_kind, (int)splits);
    std::vector<int64_t> out;
    out.reserve((size_t)total * 6);
    // Exactly the loop the kernel runs: CTA `c` takes items c, c+ctas, c+2*ctas, … The grid size is a PARAMETER
    // here, because 1 CTA, fewer CTAs than items, exactly the item count and more CTAs than items are four
    // different opportunities to drop or duplicate a tile, and the launcher would only ever choose one of them.
    for (long c = 0; c < ctas; c++) {
        for (long it = c; it < total; it += ctas) {
            const WorkItem w = fa5090_v7::decode(it, s, (int)B, causal, (SchedKind)sched_kind,
                                              (ItemOrder)item_order, (int)splits);
            out.push_back(w.b);
            out.push_back(w.hq);
            out.push_back(w.q_tile);
            out.push_back(w.kb_lo);
            out.push_back(w.kb_hi);
            out.push_back(w.split);
        }
    }
    return out;
}

int64_t total_items(int64_t Nq, int64_t Nkv, int64_t Hq, int64_t Hkv, int64_t BR, int64_t BC, int64_t B,
                    int64_t sched_kind, int64_t splits) {
    check_selectors(sched_kind, 0, splits);
    const SchedShape s = shape_of(Nq, Nkv, Hq, Hkv, BR, BC);
    return (int64_t)fa5090_v7::total_items(s, (int)B, (SchedKind)sched_kind, (int)splits);
}

int64_t live_blocks(int64_t q_tile, int64_t BR, int64_t BC, int64_t Nq, int64_t Nkv, bool causal) {
    TORCH_CHECK(q_tile >= 0 && BR >= 16 && BC >= 16 && Nq >= 1 && Nkv >= 1, "schedule: bad arguments");
    return fa5090_v7::live_blocks((int)q_tile, (int)BR, (int)BC, (int)Nq, (int)Nkv, causal);
}

int64_t q_tiles(int64_t Nq, int64_t BR) {
    TORCH_CHECK(Nq >= 1 && BR >= 16, "schedule: bad arguments");
    return fa5090_v7::q_tiles((int)Nq, (int)BR);
}

int64_t num_blocks(int64_t Nkv, int64_t BC) {
    TORCH_CHECK(Nkv >= 1 && BC >= 16, "schedule: bad arguments");
    return fa5090_v7::num_blocks((int)Nkv, (int)BC);
}

int64_t kv_head_of(int64_t hq, int64_t Hq, int64_t Hkv) {
    TORCH_CHECK(Hkv > 0 && Hq % Hkv == 0 && hq >= 0 && hq < Hq,
                "schedule: heads_q must be divisible by heads_kv and hq in range");
    return fa5090_v7::kv_head_of((int)hq, (int)Hq, (int)Hkv);
}

int64_t grid_ctas(int64_t total, int64_t sched_kind, int64_t ctas_per_sm, int64_t sm_count) {
    TORCH_CHECK(sched_kind >= 0 && sched_kind <= 2 && ctas_per_sm >= 1 && sm_count >= 1 && total >= 1,
                "schedule: bad arguments");
    return fa5090_v7::grid_ctas((long)total, (SchedKind)sched_kind, (int)ctas_per_sm, (int)sm_count);
}

bool one_item_per_cta(int64_t total, int64_t ctas) {
    return fa5090_v7::one_item_per_cta((long)total, (int)ctas);
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("decode", &decode, "one work item, from the same Calculation the kernel reads");
    m.def("enumerate_all", &enumerate_all,
          "the whole enumeration for one (shape, kind, order, splits, cta count), flat as "
          "[b, hq, q_tile, kb_lo, kb_hi, split] * n — the input to the EV-20 coverage proof");
    m.def("total_items", &total_items, "item count for a (shape, kind, splits)");
    m.def("live_blocks", &live_blocks, "v4's n_eff, generalised to BR != BC and to a ragged Nq");
    m.def("q_tiles", &q_tiles, "ceil(Nq / BR)");
    m.def("num_blocks", &num_blocks, "ceil(Nkv / BC)");
    m.def("kv_head_of", &kv_head_of, "the GQA/MQA shared KV head for a query head (E-25, R-10)");
    m.def("grid_ctas", &grid_ctas, "how many CTAs a (kind, occupancy, SM count) launches");
    m.def("one_item_per_cta", &one_item_per_cta, "whether the strided loop degenerates to one iteration");
}
