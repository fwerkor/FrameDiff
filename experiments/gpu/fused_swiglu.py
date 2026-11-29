"""True fused CUDA SwiGLU forward/backward (two Triton kernels).

A source RQ3 use_fused_swiglu=True variant must exercise a genuinely fused
GPU operation instead of setting a boolean that the native HF/DeepSpeed/
Accelerate training graph silently ignores.

Only the gate activation+mul is fused: the surrounding GEMMs remain native
architecture linears. No GPU code is imported or JIT-compiled for CPU tests.
The custom autograd function preserves first-order training derivatives.
"""
from __future__ import annotations


def swiglu(gate, up):
    """Compute SiLU(gate) * up using a fused CUDA kernel with autograd."""
    import torch
    import torch.nn.functional as F

    if gate.shape != up.shape or gate.dtype != up.dtype or gate.device != up.device:
        raise ValueError("SwiGLU inputs must have identical shape, dtype and device")

    class FusedSwiGLU(torch.autograd.Function):
        @staticmethod
        def forward(ctx, first, second):
            g, u = first.contiguous(), second.contiguous()
            ctx.save_for_backward(g, u)
            if not g.is_cuda:
                return F.silu(g) * u
            import triton
            import triton.language as tl

            @triton.jit
            def fused_forward(g_ptr, u_ptr, out_ptr, n: tl.constexpr, b: tl.constexpr):
                i = tl.program_id(0) * b + tl.arange(0, b)
                ok = i < n
                x = tl.load(g_ptr + i, ok, other=0).to(tl.float32)
                y = tl.load(u_ptr + i, ok, other=0).to(tl.float32)
                sig = 1.0 / (1.0 + tl.exp(-x))
                tl.store(out_ptr + i, x * sig * y, ok)

            out = torch.empty_like(g)
            fused_forward[(triton.cdiv(g.numel(), 1024),)](
                g, u, out, g.numel(), 1024
            )
            return out

        @staticmethod
        def backward(ctx, grad_output):
            g, u = ctx.saved_tensors
            dx = torch.empty_like(g)
            dy = torch.empty_like(u)
            if not grad_output.is_cuda:
                sig = g.sigmoid()
                s = g * sig
                dx.copy_(grad_output * u * (sig + s * (1 - sig)))
                dy.copy_(grad_output * s)
                return dx, dy

            import triton
            import triton.language as tl

            @triton.jit
            def fused_backward(g_ptr, u_ptr, grad_ptr, dg_ptr, du_ptr,
                               n: tl.constexpr, b: tl.constexpr):
                i = tl.program_id(0) * b + tl.arange(0, b)
                ok = i < n
                x = tl.load(g_ptr + i, ok, other=0).to(tl.float32)
                y = tl.load(u_ptr + i, ok, other=0).to(tl.float32)
                d = tl.load(grad_ptr + i, ok, other=0).to(tl.float32)
                sig = 1.0 / (1.0 + tl.exp(-x))
                activation = x * sig
                tl.store(dg_ptr + i, d * y * (sig + activation * (1 - sig)), ok)
                tl.store(du_ptr + i, d * activation, ok)

            d = grad_output.contiguous()
            fused_backward[(triton.cdiv(g.numel(), 1024),)](
                g, u, d, dx, dy, g.numel(), 1024
            )
            return dx, dy

    return FusedSwiGLU.apply(gate, up)
