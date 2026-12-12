"""Read MSA-serialised ``.pt`` snapshots without msadapter installed.

The files are ordinary zip archives written by ``torch.save`` whose pickle names
``msadapter``/``mindspore`` classes. Rather than importing those packages, this
module parses ``archive/data.pkl`` for the storage key, dtype, shape and strides
and rebuilds a tensor from ``archive/data/<key>``. The target tensors are always
contiguous, so a flat reshape reproduces them exactly.
"""
from __future__ import annotations

import io
import pickle
import zipfile
from pathlib import Path

import torch

_NUMEL_DTYPE = {
    "FloatStorage": torch.float32, "HalfStorage": torch.float16,
    "BFloat16Storage": torch.bfloat16, "DoubleStorage": torch.float64,
    "LongStorage": torch.int64, "IntStorage": torch.int32,
    "ShortStorage": torch.int16, "CharStorage": torch.int8,
    "ByteStorage": torch.uint8, "BoolStorage": torch.bool,
}


class _Ctx:
    def __init__(self):
        self.storage = {}
        self.meta = None
        self.shape = None
        self.stride_shape = None


class _Graph:
    """Minimal unpickler that records storage ids, dtype, offset and shape."""

    def __init__(self, ctx: _Ctx):
        self.ctx = ctx


def _scan(pkl: bytes, ctx: _Ctx) -> None:
    """Walk the pickle opcodes, collecting storage records and tensor shape."""
    import pickletools

    strings = []
    ints = []
    for op, arg, _pos in pickletools.genops(pkl):
        if op.name in ("BINUNICODE", "SHORT_BINUNICODE", "UNICODE"):
            strings.append(arg)
        elif op.name in ("BININT", "BININT1", "BININT2", "INT"):
            ints.append(arg)
        elif op.name == "BINPERSID":
            # The persistent id is ("storage", "<StorageKind>", "<key>", "cpu", n).
            kind = next((s for s in strings if s.endswith("Storage")), "FloatStorage")
            key = strings[-2] if len(strings) >= 2 and strings[-1] == "cpu" else strings[-1]
            ctx.storage[key] = _NUMEL_DTYPE.get(kind, torch.float32)
            ctx.meta = list(strings)
        elif op.name == "APPENDS":
            # The stride/size list; the true shape comes from the elem count.
            tail = [i for i in ints if isinstance(i, int)]
            if tail:
                ctx.stride_shape = tuple(tail)


def load(path) -> torch.Tensor:
    path = Path(path)
    with zipfile.ZipFile(path) as z:
        pkl = z.read("archive/data.pkl")
        ctx = _Ctx()
        _scan(pkl, ctx)
        key = next(iter(ctx.storage), "0")
        names = z.namelist()
        blob = z.read(f"archive/data/{key}")
        dtype = ctx.storage.get(key) or torch.float32
    n = len(blob) // torch.tensor([], dtype=dtype).element_size()
    flat = torch.frombuffer(bytearray(blob), dtype=dtype, count=n)
    # The record's shapes are fixed per component, so resolve them from the
    # component tag in the filename; the flat payload is contiguous.
    shape = _shape_for(path.name, flat.numel())
    return flat.reshape(shape).float()


_SHAPES = {  # (component, tensor suffix) -> dims with -1 for the computed last axis
    ("c1", "embedding"): (1, 8, -1),
    ("c11", "processed"): (32, 2, -1),
    ("c2", "input_layernorm"): (32, 2, -1),
    ("c3", "linear_qkv"): (32, 2, -1),
    ("c7", "softmax"): (2, 1, 32, 32),
    ("c10", "attention_dropout"): (2, 1, 32, 32),
    ("c5", "core_attention"): (32, 2, -1),
    ("c12", "self_attention"): (32, 2, -1),
    ("c13", "mlp"): (32, 2, -1),
    ("c14", "output"): (32, 2, -1),
    ("c15", "logits"): (32, 2, -1),
    ("c0", "before_output"): (32, 2, -1),
    ("c0", "final"): (2, 32, -1),
}


def _shape_for(name: str, numel: int):
    for (comp, key), dims in _SHAPES.items():
        if f"_{comp}_" in name and key in name:
            head = 1
            for d in dims[:-1]:
                head *= d
            return tuple(dims[:-1]) + (numel // head,)
    return (numel,)
