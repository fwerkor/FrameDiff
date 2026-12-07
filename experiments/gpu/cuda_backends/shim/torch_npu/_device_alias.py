"""Teach torch to accept ``"npu"`` as a device on CUDA.

MindSpeed hard-codes ``device="npu"`` (and ``"npu:N"``) in roughly forty places.
The device string is parsed inside torch's C++ argument parser, which runs before
any Python-level hook, so patching ``torch.device`` alone is not enough: the
factory functions themselves must translate the spec first.

This module wraps the tensor factory functions and ``Tensor.to``/``.npu()`` so an
``npu`` spec is rewritten to ``cuda`` before torch sees it.
"""

from __future__ import annotations

import functools

import torch

_FACTORIES = (
    "zeros", "ones", "empty", "full", "rand", "randn", "randint", "randperm",
    "arange", "linspace", "eye", "tensor", "as_tensor", "zeros_like",
    "ones_like", "empty_like", "full_like", "scalar_tensor", "from_numpy",
)

_installed = False


def _normalize(device):
    """Map an npu device spec onto its cuda equivalent; pass others through."""
    if isinstance(device, str):
        lowered = device.strip().lower()
        if lowered == "npu":
            return "cuda"
        if lowered.startswith("npu:"):
            return "cuda:" + device.split(":", 1)[1]
    return device


def _wrap_factory(name: str):
    original = getattr(torch, name, None)
    if original is None or getattr(original, "_npu_shim", False):
        return

    @functools.wraps(original)
    def wrapper(*args, **kwargs):
        if "device" in kwargs:
            kwargs["device"] = _normalize(kwargs["device"])
        return original(*args, **kwargs)

    wrapper._npu_shim = True  # type: ignore[attr-defined]
    wrapper._npu_original = original  # type: ignore[attr-defined]
    setattr(torch, name, wrapper)


def install() -> bool:
    """Apply the device-name patches once."""
    global _installed
    if _installed:
        return False

    for name in _FACTORIES:
        _wrap_factory(name)

    # Tensor.npu() -> Tensor.cuda(), so ``model.npu()`` moves to the accelerator.
    if not hasattr(torch.Tensor, "npu"):
        torch.Tensor.npu = torch.Tensor.cuda  # type: ignore[attr-defined]

    # torch.cuda.amp.custom_fwd/bwd take device_type="cuda"; MindSpeed may pass
    # "npu".  Accept both spellings.
    for amp_fn_name in ("custom_fwd", "custom_bwd"):
        amp_fn = getattr(torch.cuda.amp, amp_fn_name, None)
        if amp_fn is None or getattr(amp_fn, "_npu_shim", False):
            continue

        def _make(orig):
            @functools.wraps(orig)
            def _wrapped(*args, **kwargs):
                if kwargs.get("device_type") == "npu":
                    kwargs["device_type"] = "cuda"
                return orig(*args, **kwargs)

            _wrapped._npu_shim = True  # type: ignore[attr-defined]
            return _wrapped

        setattr(torch.cuda.amp, amp_fn_name, _make(amp_fn))

    if not hasattr(torch, "npu"):
        torch.npu = torch.cuda  # type: ignore[attr-defined]

    _installed = True
    return True
