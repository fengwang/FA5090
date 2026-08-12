"""JIT build of the v1 (tensor-core) kernel via torch.utils.cpp_extension.

Inherits the frozen S0 build spine: importing ``fa5090.kernels.build`` sets ``TORCH_CUDA_ARCH_LIST``
to sm_120 and provides the glog fix + ``-lineinfo`` (SASS<->source mapping for ncu). We do not edit
that frozen module; we only reuse its flag constants so every kernel compiles identically (S0 design
D-b). No extra flags are added — in particular **no fast-math** (that is S5's lever, INV-3). Cached so
repeated calls are free.

Reproduction: the extension builds implicitly on the first ``FLASH_V1.forward``; to force a build,
``python -c "from fa5090.kernels.v1.build import load_v1; load_v1()"``.
"""

from __future__ import annotations

import functools
from pathlib import Path

# Importing the frozen build spine sets TORCH_CUDA_ARCH_LIST=12.0 before cpp_extension inspects env.
from fa5090.kernels.build import COMMON_CFLAGS, COMMON_CUDA_CFLAGS

from torch.utils.cpp_extension import load  # noqa: E402  (import after the env is set)

_V1_SRC = Path(__file__).parent / "flash_v1.cu"


@functools.lru_cache(maxsize=1)
def load_v1():
    """Build (once) and return the v1 extension exposing ``forward(q, k, v, causal) -> o``."""
    return load(
        name="fa5090_flash_v1",
        sources=[str(_V1_SRC)],
        extra_cflags=COMMON_CFLAGS,
        extra_cuda_cflags=COMMON_CUDA_CFLAGS,
        verbose=False,
    )
