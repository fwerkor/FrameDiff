"""Stub for ``torchair.ge_concrete_graph.ge_graph``."""

from __future__ import annotations

_MSG = "torchair stub: Ascend GE graph objects are unavailable on CUDA"


class Tensor:  # noqa: D101
    def __init__(self, *args, **kwargs):
        raise NotImplementedError(_MSG)


class TensorSpec:  # noqa: D101
    def __init__(self, *args, **kwargs):
        raise NotImplementedError(_MSG)


class DataType:  # noqa: D101
    pass


def get_default_ge_graph(*args, **kwargs):
    raise NotImplementedError(f"{_MSG} (get_default_ge_graph)")


def next_unique_name(*args, **kwargs):
    raise NotImplementedError(f"{_MSG} (next_unique_name)")


def compat_as_bytes(*args, **kwargs):
    raise NotImplementedError(f"{_MSG} (compat_as_bytes)")


def get_invalid_desc(*args, **kwargs):
    raise NotImplementedError(f"{_MSG} (get_invalid_desc)")


def __getattr__(name):
    if name.startswith("__"):
        raise AttributeError(name)

    def _raiser(*args, **kwargs):
        raise NotImplementedError(f"{_MSG} (attempted: ge_graph.{name})")

    return _raiser
