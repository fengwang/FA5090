"""JIT build of the v5 (occupancy / autotune / scheduling) kernel and of its host-only schedule module.

Inherits the frozen S0 build spine: importing ``fa5090.kernels.build`` sets ``TORCH_CUDA_ARCH_LIST`` to sm_120
and provides the glog fix + ``-lineinfo`` (SASS<->source mapping for ncu). We do not edit that frozen module;
we only reuse its flag constants so every kernel version compiles identically (S0 design D-b). Both loaders are
cached, so repeated calls are free.

**Two extensions, and the split is deliberate.**

``load_v5()`` builds the CUDA kernel. ``load_v5_schedule()`` builds ``schedule_host.cpp``, a **host-only**
module over the same ``schedule.cuh`` — no CUDA flags, no device needed, no ``.cu`` source. That is what lets
``tests/core/test_v5_schedule.py`` prove exact-once tile coverage (EV-20, R-11) over the whole envelope in the
fast core suite instead of behind the ``gpu`` marker. It is not a second implementation: it includes the same
header, and ``tests/core/test_v5_scope.py`` asserts that header is a pure Calculation so that inclusion means
the same thing on both sides.

**No extra flags, and for v5 that is a lever rather than a convention.** This session's subject is occupancy,
and the obvious way to raise occupancy is ``-maxrregcount``. It is a *translation-unit* flag: it would cap every
one of the 24 instantiations at once, including the baseline configuration whose entire job is to be bitwise
v4 — so the baseline the other configurations are measured against would move, and every delta would be the sum
of two changes (INV-3). The register target is reached instead through ``__launch_bounds__(NTHREADS, MIN_CTAS)``
on each instantiation, which is per tile, visible in the source diff, and measured per instantiation by
``profile/s6/regcheck_v5.py``. Also no ``--use_fast_math`` (S5 settled the exponential; a flag would change it
for every configuration) and no ``extra_ldflags`` (v5 links nothing v4 did not).

Reproduction: the extension builds implicitly on the first ``FLASH_V5.forward``; to force a build,
``python -c "from fa5090.kernels.v5.build import load_v5; load_v5()"``.

Instantiation count: **24** (6 tiles x 2 dtypes x 2 head dims), exactly v4's. The four runtime axes — scheduler
kind, item order, causal policy and the rescale-skip flag — cost nothing here, because none of them changes a
fragment extent or an unroll count. Templating them as well would be 216 instantiations, and the binding cost is
not compile time but evidence: the register report, the SASS census and the per-configuration shared-memory
accounting all iterate instantiations.
"""

from __future__ import annotations

import functools
from pathlib import Path

# Importing the frozen build spine sets TORCH_CUDA_ARCH_LIST=12.0 before cpp_extension inspects env.
from fa5090.kernels.build import COMMON_CFLAGS, COMMON_CUDA_CFLAGS

from torch.utils.cpp_extension import load  # noqa: E402  (import after the env is set)

_V5_DIR = Path(__file__).parent
_V5_SRC = _V5_DIR / "flash_v5.cu"
_SCHED_SRC = _V5_DIR / "schedule_host.cpp"


@functools.lru_cache(maxsize=1)
def load_v5():
    """Build (once) and return the v5 CUDA extension.

    Exports ``forward(q, k, v, causal)`` (the shipped path — it resolves the committed per-shape selector table;
    query ``default_config(...)`` rather than assuming), ``forward_with_config(q, k, v, causal, tile, sched_kind,
    item_order, splits, causal_policy, rescale_skip, l2_policy)`` (every configuration), ``coverage_counts(...)``
    (the EV-20 counting pass), and the read-only introspection the tests and evidence scripts use:
    ``tile_ids()``, ``tile_info()``, ``default_config()``, ``tile_smem_bytes()``, ``tile_occupancy()``.
    """
    return load(
        name="fa5090_flash_v5",
        sources=[str(_V5_SRC)],
        extra_cflags=COMMON_CFLAGS,
        extra_cuda_cflags=COMMON_CUDA_CFLAGS,
        verbose=False,
    )


@functools.lru_cache(maxsize=1)
def load_v5_schedule():
    """Build (once) and return the host-only work-schedule module.

    No CUDA source and no CUDA flags, so this builds and runs on a machine with no GPU — which is the point.
    Exports ``enumerate_all``, ``decode``, ``total_items``, ``live_blocks``, ``q_tiles``, ``num_blocks``,
    ``kv_head_of``, ``grid_ctas`` and ``one_item_per_cta``.
    """
    return load(
        name="fa5090_v5_schedule",
        sources=[str(_SCHED_SRC)],
        extra_cflags=COMMON_CFLAGS,
        verbose=False,
    )
