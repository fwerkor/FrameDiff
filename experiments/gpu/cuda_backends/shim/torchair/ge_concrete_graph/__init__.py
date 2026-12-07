"""Stub for ``torchair.ge_concrete_graph`` (Ascend GE concrete graph APIs)."""

from __future__ import annotations

_MSG = (
    "torchair stub: Ascend GE concrete-graph construction is unavailable on CUDA"
)


def __getattr__(name):
    if name.startswith("__"):
        raise AttributeError(name)

    def _raiser(*args, **kwargs):
        raise NotImplementedError(f"{_MSG} (attempted: ge_concrete_graph.{name})")

    return _raiser
