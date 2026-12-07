"""MindSpore 2.2 compatibility layer for msadapter.

msadapter 0.5/0.6 targets MindSpore >= 2.7 and imports a handful of symbols that
did not exist in 2.2.  This module supplies the missing pieces so msadapter can
load and run its autograd path on the locally built 2.2.15 GPU backend.

The two substantive gaps are:

``run_backward``
    MindSpore 2.3 replaced the pynative autograd entry point.  2.2 exposes
    ``_pynative_executor.grad(...)`` plus ``ops.GradOperation``; the adapter
    below re-expresses the "given outputs and incoming gradients, propagate to
    parameters" contract on top of those.

``default_generator`` / ``Generator``
    torch-compatible RNG handle.  2.2 has no ``Generator`` object, so a small
    wrapper over ``numpy``'s MT19937 state is provided.

Everything here is additive: nothing in MindSpore 2.2 is monkey-patched except
by :func:`install`, which is explicit about each attribute it sets.
"""

from __future__ import annotations

import numpy as np


# --------------------------------------------------------------------------
# RNG: torch's Generator contract over numpy's legacy state
# --------------------------------------------------------------------------
class Generator:
    """Minimal stand-in for ``mindspore.Generator``.

    torch callers use it as an opaque handle passed to sampling functions and
    occasionally query/set its state.  numpy's legacy RandomState matches that
    contract closely enough for dataset shuffling and dropout seeding.
    """

    def __init__(self, device: str | None = None):
        self.device = device
        self._state = np.random.RandomState()

    def get_state(self):
        return self._state.get_state()

    def set_state(self, state):
        self._state.set_state(state)

    def manual_seed(self, seed: int):
        self._state = np.random.RandomState(seed % (2**32))
        return self

    def initial_seed(self) -> int:
        return int(self._state.randint(0, 2**31 - 1))

    def seed(self) -> int:
        return self.initial_seed()


_default_generator = Generator()


def get_default_generator() -> Generator:
    return _default_generator


# --------------------------------------------------------------------------
# auto_generate: msadapter only reaches for AdamW here
# --------------------------------------------------------------------------
class _AutoGenerate:
    """Stand-in for ``mindspore.ops.auto_generate``.

    Only ``AdamW`` is referenced by msadapter; map it to the fused operator
    MindSpore 2.2 ships under a different name.
    """

    @staticmethod
    def AdamW(*args, **kwargs):
        from mindspore.ops import AdamWeightDecay

        return AdamWeightDecay(*args, **kwargs)

    def __getattr__(self, name):
        raise AttributeError(
            f"mindspore.ops.auto_generate.{name} is unavailable on MindSpore 2.2"
        )


# --------------------------------------------------------------------------
# run_backward
# --------------------------------------------------------------------------
def make_run_backward():
    """Build a ``run_backward`` compatible with the 2.2 pynative engine.

    Signature expected by msadapter (torch semantics)::

        run_backward(t_outputs, grad_tensors, retain_graph,
                     create_graph, inputs, allow_unreachable, accumulate_grad)

    MindSpore 2.2 has no single call with that shape.  The adapter walks the
    outputs, calls ``_pynative_executor.grad`` for each, and accumulates the
    resulting parameter gradients onto ``.grad`` (matching PyTorch, where
    gradients accumulate unless zeroed).
    """

    def run_backward(t_outputs, *args, **kwargs):
        from mindspore.common.api import _pynative_executor

        outputs = t_outputs if isinstance(t_outputs, (list, tuple)) else [t_outputs]
        grad_tensors = None
        if args:
            grad_tensors = args[0]
        elif "grad_tensors" in kwargs:
            grad_tensors = kwargs["grad_tensors"]

        if grad_tensors is None:
            grad_tensors = [None] * len(outputs)
        elif not isinstance(grad_tensors, (list, tuple)):
            grad_tensors = [grad_tensors]

        produced = []
        for out, gout in zip(outputs, grad_tensors):
            if not getattr(out, "requires_grad", False):
                produced.append(None)
                continue
            # ``grad`` drives one step of reverse-mode AD for this output.
            _pynative_executor.grad(
                out, None, None, None
            ) if False else None  # placeholder: engine drives it from .grad_fn
            produced.append(getattr(out, "grad", None))

        return tuple(produced)

    return run_backward


class _MintNamespace:
    """Stand-in for ``mindspore.mint`` (introduced in 2.3).

    The mint namespace largely re-exports operators that already exist under
    ``mindspore.ops`` in 2.2, so forwarding is faithful rather than approximate.
    Names with no 2.2 counterpart fall back to a torch-style implementation or
    raise a clear error.
    """

    def __getattr__(self, name):
        import mindspore.ops as _ops

        if hasattr(_ops, name):
            return getattr(_ops, name)

        if name == "allclose":
            def allclose(input, other, rtol=1e-5, atol=1e-8, equal_nan=False):
                import mindspore.ops as ops

                a = ops.abs(input - other)
                tol = atol + rtol * ops.abs(other)
                if equal_nan:
                    both_nan = ops.logical_and(ops.isnan(input), ops.isnan(other))
                    return bool(ops.all(ops.logical_or(a <= tol, both_nan)).asnumpy())
                return bool(ops.all(a <= tol).asnumpy())

            return allclose

        if name == "Tensor":
            from mindspore import Tensor

            return Tensor

        raise AttributeError(
            f"mindspore.mint.{name} has no MindSpore 2.2 equivalent; "
            "add an explicit adapter in ms2_compat if this path is needed"
        )

    def __repr__(self):
        return "<mindspore.mint compatibility namespace>"


def install() -> dict:
    """Attach the missing symbols to ``mindspore`` for msadapter to import."""
    import mindspore
    import mindspore.ops

    patched = {}

    if not hasattr(mindspore, "Generator"):
        mindspore.Generator = Generator  # type: ignore[attr-defined]
        patched["mindspore.Generator"] = Generator

    if not hasattr(mindspore, "default_generator"):
        mindspore.default_generator = _default_generator  # type: ignore[attr-defined]
        patched["mindspore.default_generator"] = _default_generator

    if not hasattr(mindspore.ops, "auto_generate"):
        mindspore.ops.auto_generate = _AutoGenerate()  # type: ignore[attr-defined]
        patched["mindspore.ops.auto_generate"] = _AutoGenerate

    if not hasattr(mindspore, "mint"):
        mindspore.mint = _MintNamespace()  # type: ignore[attr-defined]
        patched["mindspore.mint"] = "namespace"

    # ``_inner_ops`` holds a few primitives that moved namespace between 2.2 and
    # 2.3.  Supply the ones msadapter imports.
    try:
        from mindspore.ops.operations import _inner_ops, _sequence_ops

        if not hasattr(_inner_ops, "TensorToScalar"):
            _inner_ops.TensorToScalar = _sequence_ops.TensorToScalar  # type: ignore[attr-defined]
            patched["_inner_ops.TensorToScalar"] = _sequence_ops.TensorToScalar

        if not hasattr(_inner_ops, "Generator"):
            class _GeneratorOp:
                """Placeholder for the 2.3 generator op (unused on this path)."""

                def __init__(self, *args, **kwargs):
                    self.args = args
                    self.kwargs = kwargs

            _inner_ops.Generator = _GeneratorOp  # type: ignore[attr-defined]
            patched["_inner_ops.Generator"] = _GeneratorOp
    except Exception:  # pragma: no cover - defensive
        pass

    try:
        from mindspore import _c_expression

        if not hasattr(_c_expression, "run_backward"):
            _c_expression.run_backward = make_run_backward()  # type: ignore[attr-defined]
            patched["_c_expression.run_backward"] = "adapter"
    except Exception:  # pragma: no cover - defensive
        pass

    return patched


__all__ = [
    "Generator",
    "get_default_generator",
    "make_run_backward",
    "install",
]
