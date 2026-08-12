"""JIT build of the v3 (async staging pipeline) kernel via torch.utils.cpp_extension.

Inherits the frozen S0 build spine: importing ``fa5090.kernels.build`` sets ``TORCH_CUDA_ARCH_LIST``
to sm_120 and provides the glog fix + ``-lineinfo`` (SASS<->source mapping for ncu). We do not edit
that frozen module; we only reuse its flag constants so every kernel version compiles identically
(S0 design D-b). No extra flags are added — in particular **no fast-math** (S5's lever), no occupancy
hints (S6's), and **no ``extra_ldflags``**: TMA reaches ``cuTensorMapEncodeTiled`` through the CUDA
runtime's driver-entry-point shim precisely so that v3 is not the version that changes how kernels
link (see ``tma.cuh``). A build-flag change would be a second lever (INV-3). Cached so repeated calls
are free.

Reproduction: the extension builds implicitly on the first ``FLASH_V3.forward``; to force a build,
``python -c "from fa5090.kernels.v3.build import load_v3; load_v3()"``.

Expect a slower first build than v2's: v3 instantiates **24** kernels (6 staging arms x 2 dtypes x 2
head dims) against v2's 12. That count is why ``Padded`` was not carried forward from v2 and why
``profile/s4/regcheck_v3.py`` reports every instantiation rather than a sample.
"""

from __future__ import annotations

import functools
from pathlib import Path

# Importing the frozen build spine sets TORCH_CUDA_ARCH_LIST=12.0 before cpp_extension inspects env.
from fa5090.kernels.build import COMMON_CFLAGS, COMMON_CUDA_CFLAGS

from torch.utils.cpp_extension import load  # noqa: E402  (import after the env is set)

_V3_SRC = Path(__file__).parent / "flash_v3.cu"


@functools.lru_cache(maxsize=1)
def load_v3():
    """Build (once) and return the v3 extension.

    Exports ``forward(q, k, v, causal)`` (the shipped ``cp_async_1`` arm — depth ONE; see flash_v3.cu's kDefaultArm),
    ``forward_with_arm(q, k, v, causal, arm)`` (all seven arms, for the A/B evidence), and the read-only
    introspection used by ``tests/gpu/test_v3_pipeline.py`` and ``tests/gpu/test_v3_tma.py``:
    ``layout_ids()``, ``arm_ids()``, ``arm_info()``, ``tile_rows()``, ``layout_row_halves()``,
    ``arm_smem_bytes()``, ``layout_offsets()``, ``layout_probe()``, ``staging_probe()``.
    """
    return load(
        name="fa5090_flash_v3",
        sources=[str(_V3_SRC)],
        extra_cflags=COMMON_CFLAGS,
        extra_cuda_cflags=COMMON_CUDA_CFLAGS,
        verbose=False,
    )
