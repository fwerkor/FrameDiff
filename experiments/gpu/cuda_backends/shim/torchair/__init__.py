"""Inert stub for Huawei's ``torchair`` graph compiler.

``torchair`` lowers PyTorch FX graphs to Ascend GE graphs.  It exists only with
CANN installed, and MindSpeed imports it eagerly from several ``op_builder``
modules even when the corresponding Ascend custom kernel is never built.

This stub lets those imports succeed so the rest of MindSpeed loads.  Every
attribute access that would actually produce an Ascend graph raises, so a CUDA
run fails loudly at the point where it would need a kernel that cannot exist
rather than silently building an empty graph.
"""

from __future__ import annotations

_MSG = (
    "torchair stub: Ascend GE graph construction is unavailable on CUDA. "
    "MindSpeed features that require a custom Ascend kernel must be disabled "
    "(see --use-fused-* flags) when running on NVIDIA hardware."
)


def _unsupported(name):
    def _raiser(*args, **kwargs):
        raise NotImplementedError(f"{_MSG} (attempted: {name})")

    return _raiser


class _StubModule:
    """Absorbs attribute access and returns raising callables."""

    def __init__(self, name: str):
        self.__name__ = name

    def __getattr__(self, item):
        if item.startswith("__"):
            raise AttributeError(item)
        return _unsupported(f"{self.__name__}.{item}")

    def __call__(self, *args, **kwargs):
        raise NotImplementedError(f"{_MSG} (attempted call on {self.__name__})")


class ge:
    """Stub for ``torchair.ge``."""

    class Tensor:
        def __init__(self, *args, **kwargs):
            raise NotImplementedError(_MSG)

    class TensorSpec:
        def __init__(self, *args, **kwargs):
            raise NotImplementedError(_MSG)

    class DataType:
        pass

    @staticmethod
    def custom_op(*args, **kwargs):
        raise NotImplementedError(f"{_MSG} (torchair.ge.custom_op)")


def register_fx_node_ge_converter(*args, **kwargs):
    """Return a decorator; GE conversion is a no-op on CUDA.

    MindSpeed applies this as ``@register_fx_node_ge_converter(op)``, so the
    result must be a decorator that passes the converter through unchanged.
    """

    def _decorator(func):
        return func

    return _decorator


class _GEConcreteGraph(_StubModule):
    def __init__(self):
        super().__init__("torchair.ge_concrete_graph")


ge_concrete_graph = _GEConcreteGraph()


def __getattr__(name):
    if name.startswith("__"):
        raise AttributeError(name)
    return _unsupported(f"torchair.{name}")


__all__ = [
    "ge",
    "ge_concrete_graph",
    "register_fx_node_ge_converter",
]
