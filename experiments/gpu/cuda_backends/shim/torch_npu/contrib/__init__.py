"""``torch_npu.contrib`` shim.

The one symbol MindSpeed imports unconditionally is ``transfer_to_npu``.  On
Ascend it monkey-patches torch so ``cuda`` calls land on NPU.  On CUDA there is
nothing to transfer, so the shim is an explicit no-op rather than a silent
rewrite of torch internals.
"""

from __future__ import annotations


def transfer_to_npu(*args, **kwargs):
    """No-op: on CUDA the torch API already targets the accelerator."""
    return None


class _TransferToNpu:  # pragma: no cover - convenience wrapper
    def __call__(self, *args, **kwargs):
        return transfer_to_npu(*args, **kwargs)


__all__ = ["transfer_to_npu"]
