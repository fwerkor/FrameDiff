"""Inert stub for the Ascend Computing Language (``acl``) runtime.

Only imported for device enumeration and stream handling in a few MindSpeed
paths.  Anything that would actually drive an NPU raises.
"""

from __future__ import annotations

_MSG = "acl stub: the Ascend runtime is unavailable on CUDA"


def _unsupported(name):
    def _raiser(*args, **kwargs):
        raise NotImplementedError(f"{_MSG} (attempted: {name})")

    return _raiser


def __getattr__(name):
    if name.startswith("__"):
        raise AttributeError(name)
    return _unsupported(f"acl.{name}")
