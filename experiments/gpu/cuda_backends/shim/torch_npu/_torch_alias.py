"""Expose ``torch.npu`` as an alias of ``torch.cuda``.

MindSpeed patches Megatron's RNG handling through ``torch.npu.default_generators``
and related namespaces.  On CUDA the equivalent objects live under
``torch.cuda``, so this module installs that alias once at import time.

Import order matters: import this *after* ``torch`` and before importing
MindSpeed's patched Megatron code.
"""

from __future__ import annotations

import torch


def install() -> bool:
    """Attach ``torch.npu`` -> ``torch.cuda``.  Returns True if newly installed."""
    if hasattr(torch, "npu"):
        return False
    torch.npu = torch.cuda  # type: ignore[attr-defined]
    return True


install()
