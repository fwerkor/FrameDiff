"""Stub for ``torchair.ge_concrete_graph.fx2ge_converter``.

``register_fx_node_ge_converter`` is used as::

    @register_fx_node_ge_converter(torch.ops.mindspeed.npu_gmm.Tensor)
    def conveter_npu_gmm(...): ...

It therefore always returns a decorator.  Registering an FX->GE converter is a
no-op on CUDA (there is no GE graph), but the decorated function must be handed
back unchanged so the module finishes importing.
"""

from __future__ import annotations


def register_fx_node_ge_converter(*args, **kwargs):
    """Return a decorator that passes the wrapped converter through untouched."""

    def _decorator(func):
        return func

    return _decorator


def __getattr__(name):
    if name.startswith("__"):
        raise AttributeError(name)

    def _raiser(*args, **kwargs):
        raise NotImplementedError(
            "torchair stub: Ascend FX->GE conversion is unavailable on CUDA "
            f"(attempted: fx2ge_converter.{name})"
        )

    return _raiser
