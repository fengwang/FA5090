"""JIT build of the mutable phase-3 kernel v7: a FULL build, a SEARCH build, and the host-only schedule module.

Seeded from `fa5090/kernels/v5/build.py` at source sha 68e4a71 (see `PROVENANCE.md`), with two changes:

1. The build spine is `phase3.kernels.build`, a re-statement of the frozen spine, so nothing under
   `phase3/kernels/` imports `fa5090`. Same flags, same sm_120 target, same load-bearing import order.
2. There are now THREE loaders, because compile wall clock became a measured quantity.

**Why a search build exists.** Phase 3 is a compile-measure loop, hundreds of iterations deep, over one shape:
batch 1, 24 query heads, 4 KV heads, N=32768, head_dim 128, bfloat16, causal, forward only. The inherited v5
dispatch instantiates 48 kernels (6 tiles x 2 dtypes x 2 head dims x 2 feature sets) plus an fp16-only coverage
pass; that one shape reaches 12 of them. `load_v7_search()` compiles with `-DFA5090_V7_SEARCH=1`, which drops
fp16, head_dim 64 and the coverage pass and turns each dropped path into a fail-closed `TORCH_CHECK` (see the
block above `namespace {` in `flash_v7.cu`). It is the SAME kernel over a smaller instantiation set — every
runtime axis the search turns is still present — which is the property that makes its measurements transfer.

**The full build stays authoritative.** `load_v7()` compiles `FA5090_V7_SEARCH=0`, which is behaviourally v5.
Anything that must be believed off the frozen shape — the fp16 arms, head_dim 64, the EV-20 coverage proof —
goes through `load_v7()`. The two are separate `load()` names, therefore separate build directories, so they
coexist in one process and neither invalidates the other's cache.

The extension names are `fa5090_flash_v7*`, distinct from `fa5090_flash_v5`, so v5 and v7 can be imported into
the same process and compared without a symbol or cache clash. The C++ namespace of the shared headers is
`fa5090_v7` for the same reason.

Reproduction:
    python -c "from phase3.kernels.v7.build import load_v7; load_v7()"
    python -c "from phase3.kernels.v7.build import load_v7_search; load_v7_search()"
"""

from __future__ import annotations

import functools
from pathlib import Path

# Importing the phase-3 build spine sets TORCH_CUDA_ARCH_LIST=12.0 before cpp_extension inspects env, and
# re-exports `load` from after that point, so the ordering cannot be got wrong here.
from phase3.kernels.build import COMMON_CFLAGS, COMMON_CUDA_CFLAGS, load

_V7_DIR = Path(__file__).parent
_V7_SRC = _V7_DIR / "flash_v7.cu"
_SCHED_SRC = _V7_DIR / "schedule_host.cpp"

# The one flag that separates the two CUDA builds. Appended, never substituted, so the search build inherits
# every frozen flag unchanged and differs from the full build in exactly this token.
SEARCH_DEFINE = "-DFA5090_V7_SEARCH=1"

FULL_EXT_NAME = "fa5090_flash_v7"
SEARCH_EXT_NAME = "fa5090_flash_v7_search"
SCHEDULE_EXT_NAME = "fa5090_v7_schedule"


@functools.lru_cache(maxsize=1)
def load_v7():
    """Build (once) and return the FULL v7 CUDA extension: every inherited instantiation, v5's behaviour.

    Exports `forward(q, k, v, causal)` (resolves the committed per-shape selector table; query
    `default_config(...)` rather than assuming), `forward_with_config(q, k, v, causal, tile, sched_kind,
    item_order, splits, causal_policy, rescale_skip, l2_policy)`, `coverage_counts(...)`, and the read-only
    introspection `tile_ids()`, `tile_info()`, `default_config()`, `tile_smem_bytes()`, `tile_occupancy()`,
    `needs_full_features()`.
    """
    return load(
        name=FULL_EXT_NAME,
        sources=[str(_V7_SRC)],
        extra_cflags=COMMON_CFLAGS,
        extra_cuda_cflags=COMMON_CUDA_CFLAGS,
        verbose=False,
    )


@functools.lru_cache(maxsize=1)
def load_v7_search():
    """Build (once) and return the SEARCH v7 CUDA extension: bfloat16, head_dim 128, causal, nothing else.

    Same exported symbols as `load_v7()`. Off the frozen configuration the dropped paths raise rather than
    fall back: fp16, head_dim 64, `causal=False` and `coverage_counts` all `TORCH_CHECK`.
    """
    return load(
        name=SEARCH_EXT_NAME,
        sources=[str(_V7_SRC)],
        extra_cflags=COMMON_CFLAGS + [SEARCH_DEFINE],
        extra_cuda_cflags=COMMON_CUDA_CFLAGS + [SEARCH_DEFINE],
        verbose=False,
    )


@functools.lru_cache(maxsize=1)
def load_v7_schedule():
    """Build (once) and return the host-only work-schedule module over the same `schedule.cuh`.

    No CUDA source and no CUDA flags, so this builds and runs with no GPU — which is the point: the exact-once
    tile-coverage property is provable on the host. Exports `enumerate_all`, `decode`, `total_items`,
    `live_blocks`, `q_tiles`, `num_blocks`, `kv_head_of`, `grid_ctas` and `one_item_per_cta`.
    """
    return load(
        name=SCHEDULE_EXT_NAME,
        sources=[str(_SCHED_SRC)],
        extra_cflags=COMMON_CFLAGS,
        verbose=False,
    )
