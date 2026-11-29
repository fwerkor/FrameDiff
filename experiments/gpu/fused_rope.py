"""Fused Triton RoPE on CUDA with correct first-order autograd gradients.

The native RoPE mutation must replace the actual projection rotary kernel,
not merely toggle a config flag. Standard Llama/Qwen/Mixtral RoPE rotates
two halves of the per-head vector. GLM interleaved/partial RoPE and the
custom ALiBi/MLA pathways require separate implementations and are excluded.
"""
from __future__ import annotations

import threading

_GLOBAL_PATCH_LOCK = threading.RLock()


def _rotate_half(x):
    import torch
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def fused_rope_tensor(x, cos, sin):
    """Apply a single standard split-half RoPE to an already broadcast cos/sin."""
    import torch
    if x.ndim < 1 or x.shape[-1] % 2:
        raise ValueError("RoPE requires even per-head dimension")
    if cos.shape != x.shape or sin.shape != x.shape:
        raise ValueError("cos/sin must already match the query or key tensor")
    if x.device != cos.device or x.device != sin.device:
        raise ValueError("RoPE tensors must be on the same device")
    if cos.requires_grad or sin.requires_grad:
        raise ValueError("RoPE trig tables are positional inputs, not trainable weights")

    class FusedRoPE(torch.autograd.Function):
        @staticmethod
        def forward(ctx, values, cosine, sine):
            src = values.contiguous()
            c = cosine.contiguous()
            s = sine.contiguous()
            ctx.save_for_backward(c, s)
            if not src.is_cuda:
                return src * c + _rotate_half(src) * s

            import triton
            import triton.language as tl

            @triton.jit
            def forward_kernel(p, cp, sp, outp,
                               n: tl.constexpr, d: tl.constexpr, b: tl.constexpr):
                i = tl.program_id(0) * b + tl.arange(0, b)
                valid = i < n
                pos = i % d
                other = tl.where(pos < d // 2, i + d // 2, i - d // 2)
                rotated = tl.load(p + other, valid, other=0).to(tl.float32)
                rotated = tl.where(pos < d // 2, -rotated, rotated)
                value = tl.load(p + i, valid, other=0).to(tl.float32)
                cv = tl.load(cp + i, valid, other=0).to(tl.float32)
                sv = tl.load(sp + i, valid, other=0).to(tl.float32)
                tl.store(outp + i, value * cv + rotated * sv, valid)

            out = torch.empty_like(src)
            forward_kernel[(triton.cdiv(src.numel(), 512),)](
                src, c, s, out, src.numel(), src.shape[-1], 512
            )
            return out

        @staticmethod
        def backward(ctx, grad_output):
            c, s = ctx.saved_tensors
            grad = grad_output.contiguous()
            if not grad.is_cuda:
                # Opposite half rotations contribute off-diagonal VJP terms.
                d = grad * c
                half = grad.shape[-1] // 2
                first = grad[..., half:] * s[..., half:]
                second = -grad[..., :half] * s[..., :half]
                return d + torch.cat((first, second), dim=-1), None, None
            import triton
            import triton.language as tl

            @triton.jit
            def backward_kernel(gradp, cp, sp, outp,
                                n: tl.constexpr, d: tl.constexpr, b: tl.constexpr):
                i = tl.program_id(0) * b + tl.arange(0, b)
                valid = i < n
                pos = i % d
                other = tl.where(pos < d // 2, i + d // 2, i - d // 2)
                g = tl.load(gradp + i, valid, other=0).to(tl.float32)
                cv = tl.load(cp + i, valid, other=0).to(tl.float32)
                paired = tl.load(gradp + other, valid, other=0).to(tl.float32)
                sv = tl.load(sp + other, valid, other=0).to(tl.float32)
                v = g * cv + tl.where(pos < d // 2, paired * sv, -paired * sv)
                tl.store(outp + i, v, valid)

            out = torch.empty_like(grad)
            backward_kernel[(triton.cdiv(grad.numel(), 512),)](
                grad, c, s, out, grad.numel(), grad.shape[-1], 512
            )
            return out, None, None

    return FusedRoPE.apply(x, cos, sin)


def apply_fused_rope(q, k, cos, sin, unsqueeze_dim=1):
    """Drop-in for standard HF apply_rotary_pos_emb(q,k,cos,sin)."""
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    return (
        fused_rope_tensor(q, cos.expand_as(q), sin.expand_as(q)),
        fused_rope_tensor(k, cos.expand_as(k), sin.expand_as(k)),
    )
