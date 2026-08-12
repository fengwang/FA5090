"""JIT build of the v4 (softmax / SFU) kernel via torch.utils.cpp_extension.

Inherits the frozen S0 build spine: importing ``fa5090.kernels.build`` sets ``TORCH_CUDA_ARCH_LIST``
to sm_120 and provides the glog fix + ``-lineinfo`` (SASS<->source mapping for ncu). We do not edit
that frozen module; we only reuse its flag constants so every kernel version compiles identically
(S0 design D-b). Cached so repeated calls are free.

**No extra flags, and for v4 that is the lever rather than a convention.** S5's subject is the
exponential, and the obvious way to make an exponential cheaper is ``--use_fast_math`` (or
``-ftz=true``, ``--prec-div=false``, ``--prec-sqrt=false``). Every one of those is a *translation-unit*
flag: it would change the ``precise`` control arm too. The control arm's entire job is to be bitwise
equal to v3, so a build flag cannot be the mechanism — it would move the baseline the other five arms
are measured against, and the session's headline number would be the sum of two changes (INV-3, INV-7).
The approximate exponential is therefore reached per-arm, as an instruction inside the softmax policy
(``softmax.cuh``), where one arm can have it and another cannot. Also no ``-maxrregcount`` (occupancy
is S6's lever) and no ``extra_ldflags`` (v4 links nothing v3 did not).

Reproduction: the extension builds implicitly on the first ``FLASH_V4.forward``; to force a build,
``python -c "from fa5090.kernels.v4.build import load_v4; load_v4()"``.

Instantiation count: **24** (6 softmax arms x 2 dtypes x 2 head dims), all implemented. All six arms are
declared in
``kArms`` and rejected by ``check_arm``, so they cost nothing to compile until their ``SelectSoftmax``
specialisation exists. v4 drops v3's staging and layout arms (v3 built 28 instantiations across seven
arms), because they are v3's control panel for v3's lever and carrying them here would put staging and
softmax deltas in one binary — see ``flash_v4.cu``'s header.
"""

from __future__ import annotations

import functools
from pathlib import Path

# Importing the frozen build spine sets TORCH_CUDA_ARCH_LIST=12.0 before cpp_extension inspects env.
from fa5090.kernels.build import COMMON_CFLAGS, COMMON_CUDA_CFLAGS

from torch.utils.cpp_extension import load  # noqa: E402  (import after the env is set)

_V4_SRC = Path(__file__).parent / "flash_v4.cu"


@functools.lru_cache(maxsize=1)
def load_v4():
    """Build (once) and return the v4 extension.

    Exports ``forward(q, k, v, causal)`` (the registered arm — ``fast_exp2``, see flash_v4.cu's
    kDefaultArm; it moved from ``precise`` when the human decision gate passed),
    ``forward_with_arm(q, k, v, causal, arm)`` (all six arms), and the
    read-only introspection used by ``tests/gpu/test_v4_softmax.py``: ``arm_ids()``, ``arm_info()``,
    ``tile_rows()``, ``arm_smem_bytes()``.
    """
    return load(
        name="fa5090_flash_v4",
        sources=[str(_V4_SRC)],
        extra_cflags=COMMON_CFLAGS,
        extra_cuda_cflags=COMMON_CUDA_CFLAGS,
        verbose=False,
    )
