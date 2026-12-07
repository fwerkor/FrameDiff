"""Stub for ``torchair.ge_concrete_graph.ge_apis``."""

from __future__ import annotations

_MSG = "torchair stub: Ascend GE APIs are unavailable on CUDA"


def __getattr__(name):
    if name.startswith("__"):
        raise AttributeError(name)

    def _raiser(*args, **kwargs):
        raise NotImplementedError(f"{_MSG} (attempted: ge_apis.{name})")

    return _raiser
