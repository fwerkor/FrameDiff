"""``torch_npu.utils`` shim."""

from __future__ import annotations

import torch


def flops_count(*args, **kwargs):
    """Ascend-only FLOPS counter; CUDA uses torch.utils.flop_counter instead."""
    raise NotImplementedError(
        "torch_npu shim: use torch.utils.flop_counter.FlopCounterMode on CUDA"
    )


def collect_env(*args, **kwargs):
    """Minimal environment report matching the shape MindSpeed expects."""
    return {
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "device_count": torch.cuda.device_count(),
        "device_name": (
            torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
        ),
        "backend": "cuda (torch_npu compatibility shim)",
    }


def is_jit_compile_false(*args, **kwargs):
    return False


def print_hccl_config(*args, **kwargs):
    return None


def set_npu_device(*args, **kwargs):
    return torch.cuda.current_device()


__all__ = [
    "flops_count",
    "collect_env",
    "is_jit_compile_false",
    "print_hccl_config",
    "set_npu_device",
]
