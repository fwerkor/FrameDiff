"""CUDA compatibility shim for the subset of ``torch_npu`` that MindSpeed needs.

MindSpeed is written against Ascend: ``torch_npu`` is Huawei's PyTorch plugin and
exists only on CANN.  This package maps the same public names onto ordinary CUDA
tensors so MindSpeed's feature code can execute on NVIDIA hardware.

Scope: only the symbols MindSpeed actually references are provided.  Anything
that is genuinely Ascend-only (HCCL process groups, NPU-exclusive dtypes) either
degrades to a documented CUDA equivalent or raises a clear error instead of
silently producing wrong numbers.
"""

from __future__ import annotations

import torch
import torch.distributed as dist

from . import npu  # noqa: F401  (registers torch_npu.npu.* names)
from . import profiler  # noqa: F401
from . import contrib  # noqa: F401
from . import utils  # noqa: F401
from . import _device_alias  # noqa: F401  (maps device="npu" -> cuda)
from . import _torch_alias  # noqa: F401  (installs torch.npu -> torch.cuda)

__version__ = "0.0.0+cuda-shim"

# --------------------------------------------------------------------------
# dtype aliases
#
# Ascend adds low-precision formats that torch does not name on CUDA.  Where a
# faithful CUDA analogue exists we alias it; where it does not we keep None so
# that MindSpeed's ``hasattr``/``getattr`` feature probes take their fallback
# path rather than building a kernel on a type that cannot exist.
# --------------------------------------------------------------------------
float8_e4m3fn = torch.float8_e4m3fn
float8_e5m2 = torch.float8_e5m2

# No CUDA equivalent exists for these.  Leaving them as None makes MindSpeed's
# MX-quantisation features report themselves unavailable.
float8_e8m0fnu = None
float4_e2m1fn_x2 = None
hifloat8 = None

# Dtypes torch_npu exposes that have no CUDA kernel.  MindSpeed iterates this
# to decide which precisions to skip, so it must be a real (possibly empty)
# collection rather than missing.
unsupported_dtype = [d for d in (float8_e8m0fnu, float4_e2m1fn_x2, hifloat8) if d is not None]

# --------------------------------------------------------------------------
# Process group
# --------------------------------------------------------------------------
class _HcclOptions:  # pragma: no cover - only reached if HCCL is requested
    """Placeholder so imports succeed; constructing it on CUDA is a hard error."""

    def __init__(self, *args, **kwargs):
        raise RuntimeError(
            "HCCL process groups do not exist on CUDA; use NCCL "
            "(torch.distributed.init_process_group(backend='nccl'))"
        )


class _DistributedC10d:
    class ProcessGroupHCCL:  # noqa: N801
        Options = _HcclOptions


class _C:
    _distributed_c10d = _DistributedC10d()


def is_available() -> bool:
    """True when an accelerator is present.  Mirrors torch_npu.is_available()."""
    return torch.cuda.is_available()


def device_count() -> int:
    return torch.cuda.device_count()


def synchronize(device=None):
    torch.cuda.synchronize(device)


def empty_cache():
    torch.cuda.empty_cache()


# Ascend exposes the current device as an int; match that on CUDA.
def current_device() -> int:
    return torch.cuda.current_device()


def set_device(device) -> None:
    torch.cuda.set_device(device)


__all__ = [
    "npu",
    "profiler",
    "contrib",
    "utils",
    "float8_e4m3fn",
    "float8_e5m2",
    "float8_e8m0fnu",
    "float4_e2m1fn_x2",
    "hifloat8",
    "is_available",
    "device_count",
    "synchronize",
    "empty_cache",
    "current_device",
    "set_device",
    "_C",
]
