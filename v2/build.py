"""JIT build of the v2 (swizzled shared memory) kernel via torch.utils.cpp_extension.

Inherits the frozen S0 build spine: importing ``fa5090.kernels.build`` sets ``TORCH_CUDA_ARCH_LIST``
to sm_120 and provides the glog fix + ``-lineinfo`` (SASS<->source mapping for ncu). We do not edit
that frozen module; we only reuse its flag constants so every kernel version compiles identically
(S0 design D-b). No extra flags are added — in particular **no fast-math** (S5's lever) and no
occupancy hints (S6's), because a build-flag change would be a second lever (INV-3). Cached so
repeated calls are free.

Reproduction: the extension builds implicitly on the first ``FLASH_V2.forward``; to force a build,
``python -c "from fa5090.kernels.v2.build import load_v2; load_v2()"``.
"""

from __future__ import annotations

import functools
from pathlib import Path

# Importing the frozen build spine sets TORCH_CUDA_ARCH_LIST=12.0 before cpp_extension inspects env.
from fa5090.kernels.build import COMMON_CFLAGS, COMMON_CUDA_CFLAGS

from torch.utils.cpp_extension import load  # noqa: E402  (import after the env is set)

_V2_SRC = Path(__file__).parent / "flash_v2.cu"


@functools.lru_cache(maxsize=1)
def load_v2():
    """Build (once) and return the v2 extension.

    Exports ``forward(q, k, v, causal)`` (the shipped ``XorSwizzle`` layout),
    ``forward_with_layout(q, k, v, causal, layout)`` (all three layouts, for the A/B evidence), and the
    read-only layout introspection used by ``tests/gpu/test_v2_layout.py``:
    ``layout_ids()``, ``layout_row_halves()``, ``layout_offsets()``, ``layout_probe()``,
    ``smem_bytes()``.
    """
    return load(
        name="fa5090_flash_v2",
        sources=[str(_V2_SRC)],
        extra_cflags=COMMON_CFLAGS,
        extra_cuda_cflags=COMMON_CUDA_CFLAGS,
        verbose=False,
    )
