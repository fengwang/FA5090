"""JIT build of the v0 kernel via torch.utils.cpp_extension.

Inherits the frozen S0 build spine: importing ``fa5090.kernels.build`` sets ``TORCH_CUDA_ARCH_LIST``
to sm_120 and provides the glog fix + ``-lineinfo`` (SASS<->source mapping for ncu). We do not edit
that frozen module; we only reuse its flag constants so every kernel compiles identically (S0 design
D-b). Cached so repeated calls are free.
"""

from __future__ import annotations

import functools
from pathlib import Path

# Importing the frozen build spine sets TORCH_CUDA_ARCH_LIST=12.0 before cpp_extension inspects env.
from fa5090.kernels.build import COMMON_CFLAGS, COMMON_CUDA_CFLAGS

from torch.utils.cpp_extension import load  # noqa: E402  (import after the env is set)

_V0_SRC = Path(__file__).parent / "flash_v0.cu"


@functools.lru_cache(maxsize=1)
def load_v0():
    """Build (once) and return the v0 extension exposing ``forward(q, k, v, causal) -> o``."""
    return load(
        name="fa5090_flash_v0",
        sources=[str(_V0_SRC)],
        extra_cflags=COMMON_CFLAGS,
        extra_cuda_cflags=COMMON_CUDA_CFLAGS,
        verbose=False,
    )
