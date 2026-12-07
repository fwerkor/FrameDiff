"""``torch_npu.profiler`` shim backed by ``torch.profiler``.

MindSpeed references the profiler from a few feature paths.  The NPU-specific
enums (``ProfilerLevel``, ``_ExperimentalConfig``) have no CUDA meaning, so they
are inert placeholders that keep imports working.
"""

from __future__ import annotations

import torch

ProfilerActivity = torch.profiler.ProfilerActivity
profile = torch.profiler.profile
schedule = torch.profiler.schedule
tensorboard_trace_handler = torch.profiler.tensorboard_trace_handler


class ProfilerLevel:
    """Inert stand-in for the Ascend profiler levels."""

    Level0 = 0
    Level1 = 1
    Level2 = 2


class _ExperimentalConfig:
    def __init__(self, *args, **kwargs):
        self.args = args
        self.kwargs = kwargs


class ExportType:
    Text = "Text"
    Db = "Db"


class ProfilerTarget:
    CPU = "CPU"
    NPU = "NPU"
    GPU = "GPU"


__all__ = [
    "ProfilerActivity",
    "profile",
    "schedule",
    "tensorboard_trace_handler",
    "ProfilerLevel",
    "_ExperimentalConfig",
    "ExportType",
    "ProfilerTarget",
]
