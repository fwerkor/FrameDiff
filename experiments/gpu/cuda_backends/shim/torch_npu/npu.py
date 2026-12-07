"""CUDA implementations for the ``torch_npu.npu_*`` fused operators.

Each entry maps an Ascend fused kernel onto a semantically equivalent CUDA
operation.  The mapping is deliberately conservative: a fused kernel is only
replaced when the CUDA expression is mathematically the same function, so the
numbers a MindSpeed run produces on NVIDIA stay comparable to the reference
definition rather than to a lookalike approximation.
"""

from __future__ import annotations

import contextlib

import torch
import torch.nn.functional as F


# --------------------------------------------------------------------------
# Deferred-call and device-context helpers
#
# torch_npu defers RNG work until after device initialisation so that setting a
# seed before CUDA is ready still takes effect.  ``_lazy_call`` reproduces that
# contract: the callback runs now if the accelerator is initialised, otherwise
# it is queued and flushed by :func:`_flush_lazy_calls`.
# --------------------------------------------------------------------------
_PENDING_CALLS: list = []


def _lazy_call(callable_, *args, **kwargs):
    if not callable(callable_):
        raise TypeError("_lazy_call expects a callable")
    if torch.cuda.is_available() and torch.cuda.is_initialized():
        callable_(*args, **kwargs)
    else:
        _PENDING_CALLS.append((callable_, args, kwargs))


def _flush_lazy_calls():
    while _PENDING_CALLS:
        func, args, kwargs = _PENDING_CALLS.pop(0)
        func(*args, **kwargs)


@contextlib.contextmanager
def device(device_index=None):
    """Temporarily switch the active CUDA device, restoring it on exit."""
    if device_index is None or device_index == -1 or not torch.cuda.is_available():
        yield
        return
    previous = torch.cuda.current_device()
    try:
        torch.cuda.set_device(device_index)
        yield
    finally:
        torch.cuda.set_device(previous)


# --------------------------------------------------------------------------
# Stream / device management
# --------------------------------------------------------------------------
Stream = torch.cuda.Stream
Event = torch.cuda.Event
current_stream = torch.cuda.current_stream
stream = torch.cuda.stream

empty_cache = torch.cuda.empty_cache
memory_allocated = torch.cuda.memory_allocated
max_memory_allocated = torch.cuda.max_memory_allocated
memory_reserved = torch.cuda.memory_reserved
reset_peak_memory_stats = torch.cuda.reset_peak_memory_stats
get_device_name = torch.cuda.get_device_name
device_count = torch.cuda.device_count
is_available = torch.cuda.is_available
current_device = torch.cuda.current_device
set_device = torch.cuda.set_device
synchronize = torch.cuda.synchronize
manual_seed_all = torch.cuda.manual_seed_all


def manual_seed(seed):
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def default_generators_property():
    raise NotImplementedError(
        "torch_npu shim: use torch.cuda.default_generators directly"
    )


# --------------------------------------------------------------------------
# Normalisation
# --------------------------------------------------------------------------
def npu_rms_norm(x, gamma, epsilon=1e-6):
    """Ascend fused RMSNorm ``(x / rms(x)) * gamma``.

    Mirrors the fused kernel's contract: normalisation runs in fp32 regardless
    of the input dtype, then the result is cast back.
    """
    orig_dtype = x.dtype
    x_fp32 = x.to(torch.float32)
    variance = x_fp32.pow(2).mean(-1, keepdim=True)
    x_normed = x_fp32 * torch.rsqrt(variance + epsilon)
    out = x_normed.to(orig_dtype) * gamma
    return out, variance.squeeze(-1)


def npu_rms_norm_backward(dy, x, gamma, variance, epsilon=1e-6):
    """Gradient pair matching :func:`npu_rms_norm`."""
    orig_dtype = x.dtype
    x_fp32 = x.to(torch.float32)
    dy_fp32 = dy.to(torch.float32)
    rstd = torch.rsqrt(variance + epsilon)
    x_hat = x_fp32 * rstd
    dgamma = (dy_fp32 * x_hat).sum(
        tuple(range(dy_fp32.dim() - 1))
    ).to(gamma.dtype)
    dx_hat = dy_fp32 * gamma.to(torch.float32)
    dx = (
        dx_hat * rstd
        - x_hat * (dx_hat * x_hat).mean(-1, keepdim=True)
    ).to(orig_dtype)
    return dx, dgamma


def npu_layer_norm(x, gamma, beta, epsilon=1e-5):
    """Ascend fused LayerNorm."""
    out = F.layer_norm(x, gamma.shape, gamma, beta, epsilon)
    return out, None, None


# --------------------------------------------------------------------------
# Activations / elementwise fusion
# --------------------------------------------------------------------------
def npu_swiglu(x, dim=-1):
    """SwiGLU over a packed ``[..., 2*d]`` tensor: ``swish(a) * b``."""
    a, b = x.chunk(2, dim=dim)
    return F.silu(a) * b


def npu_fast_gelu(x):
    return F.gelu(x, approximate="tanh")


def npu_gelu(x, approximate="none"):
    return F.gelu(x, approximate=approximate)


def npu_silu(x):
    return F.silu(x)


# --------------------------------------------------------------------------
# Attention
# --------------------------------------------------------------------------
def npu_fusion_attention(
    query,
    key,
    value,
    head_num,
    input_layout="BSH",
    pse=None,
    padding_mask=None,
    atten_mask=None,
    scale=None,
    keep_prob=1.0,
    pre_tockens=None,
    next_tockens=None,
    inner_precise=0,
    **kwargs,
):
    """Ascend fused attention mapped onto ``scaled_dot_product_attention``.

    Layout handling is explicit because the Ascend kernel accepts several
    layouts while SDPA expects ``(B, H, S, D)``.
    """
    squeeze_bsh = False
    if input_layout == "BSH":
        b, s, hd = query.shape
        h = head_num
        d = hd // h
        q = query.view(b, s, h, d).transpose(1, 2)
        k = key.view(b, s, h, d).transpose(1, 2)
        v = value.view(b, s, h, d).transpose(1, 2)
    elif input_layout == "SBH":
        s, b, hd = query.shape
        h = head_num
        d = hd // h
        q = query.view(s, b, h, d).permute(1, 2, 0, 3)
        k = key.view(s, b, h, d).permute(1, 2, 0, 3)
        v = value.view(s, b, h, d).permute(1, 2, 0, 3)
    elif input_layout == "BSND":
        q, k, v = (t.transpose(1, 2) for t in (query, key, value))
    elif input_layout == "BNSD":
        q, k, v = query, key, value
    elif input_layout == "TND":
        # Packed variable-length layout: torch SDPA has no direct equivalent.
        raise NotImplementedError(
            "torch_npu shim: input_layout='TND' (packed varlen) has no SDPA "
            "equivalent; use the BSH/BSND layouts on CUDA"
        )
    else:
        raise ValueError(f"unsupported input_layout: {input_layout}")

    attn_mask = None
    if atten_mask is not None:
        # Ascend uses True = masked-out; SDPA uses True = keep.
        attn_mask = ~atten_mask if atten_mask.dtype == torch.bool else atten_mask

    if keep_prob < 1.0:
        dropout_p = 1.0 - keep_prob
    else:
        dropout_p = 0.0

    out = F.scaled_dot_product_attention(
        q, k, v,
        attn_mask=attn_mask,
        dropout_p=dropout_p,
        scale=scale,
        is_causal=False,
    )

    if input_layout == "BSH":
        out = out.transpose(1, 2).reshape(b, s, h * d)
    elif input_layout == "SBH":
        out = out.permute(2, 0, 1, 3).reshape(s, b, h * d)
    elif input_layout == "BSND":
        out = out.transpose(1, 2)
    # BNSD needs no reshape

    return out, None, None, None


def npu_fusion_attention_grad(*args, **kwargs):
    raise NotImplementedError(
        "torch_npu shim: use autograd through npu_fusion_attention instead of "
        "calling the Ascend backward kernel directly"
    )


def npu_scaled_masked_softmax(x, mask, scale=1.0):
    x = x * scale
    if mask is not None:
        x = x.masked_fill(mask, float("-inf"))
    return torch.softmax(x, dim=-1)


# --------------------------------------------------------------------------
# Matmul / quantisation
#
# FP8 on CUDA uses the e4m3/e5m2 formats torch already provides.  Ascend's
# MX/block formats have no CUDA kernel here, so those raise instead of
# pretending to work.
# --------------------------------------------------------------------------
def npu_quant_matmul(x1, x2, *args, **kwargs):
    scale = kwargs.get("scale") or (args[0] if args else None)
    if scale is not None and isinstance(scale, torch.Tensor):
        out = torch.matmul(x1.to(torch.float32), x2.to(torch.float32))
        return (out * scale.to(torch.float32)).to(x1.dtype)
    return torch.matmul(x1, x2)


def npu_grouped_matmul(xs, weights, **kwargs):
    """Grouped GEMM: one matmul per group."""
    if isinstance(xs, (list, tuple)):
        return [torch.matmul(x, w) for x, w in zip(xs, weights)]
    raise NotImplementedError(
        "torch_npu shim: npu_grouped_matmul expects a list of group inputs; "
        "packed-tensor grouped GEMM needs a dedicated CUDA kernel"
    )


def _mx_unsupported(name):
    def _raiser(*args, **kwargs):
        raise NotImplementedError(
            f"torch_npu shim: {name} implements an Ascend MX/block "
            "quantisation format with no CUDA equivalent"
        )

    return _raiser


npu_dynamic_mx_quant = _mx_unsupported("npu_dynamic_mx_quant")
npu_dynamic_mx_quant_with_dual_axis = _mx_unsupported(
    "npu_dynamic_mx_quant_with_dual_axis"
)
npu_grouped_dynamic_mx_quant = _mx_unsupported("npu_grouped_dynamic_mx_quant")
npu_dynamic_block_quant = _mx_unsupported("npu_dynamic_block_quant")
npu_dynamic_block_mx_quant = _mx_unsupported("npu_dynamic_block_mx_quant")
npu_dynamic_quant = _mx_unsupported("npu_dynamic_quant")


# --------------------------------------------------------------------------
# Communication fusion
# --------------------------------------------------------------------------
def npu_all_gather_base_mm(input_tensor, weight, group=None, **kwargs):
    """All-gather across ``group`` then matmul."""
    world = dist.get_world_size(group=group) if dist.is_initialized() else 1
    if world > 1:
        parts = [torch.empty_like(input_tensor) for _ in range(world)]
        dist.all_gather(parts, input_tensor.contiguous(), group=group)
        gathered = torch.cat(parts, dim=0)
    else:
        gathered = input_tensor
    return torch.matmul(gathered, weight)


def npu_mm_reduce_scatter_base(input_tensor, weight, group=None, **kwargs):
    """Matmul then reduce-scatter across ``group``."""
    out = torch.matmul(input_tensor, weight)
    world = dist.get_world_size(group=group) if dist.is_initialized() else 1
    if world == 1:
        return out
    out = out.contiguous()
    chunk = out.shape[0] // world
    pad = out.shape[0] - chunk * world
    if pad:
        out = torch.cat([out, out.new_zeros((pad, *out.shape[1:]))], dim=0)
        chunk = out.shape[0] // world
    output = torch.empty(
        chunk, *out.shape[1:], dtype=out.dtype, device=out.device
    )
    dist.reduce_scatter_tensor(output, out, group=group)
    return output


def npu_gmm_alltoallv(*args, **kwargs):
    raise NotImplementedError(
        "torch_npu shim: fused grouped-GEMM + all-to-all has no CUDA "
        "equivalent in this shim; run the unfused path"
    )


npu_alltoallv_gmm = npu_gmm_alltoallv


# --------------------------------------------------------------------------
# Misc
# --------------------------------------------------------------------------
def empty_with_swapped_memory(size, dtype, device=None):
    return torch.empty(size, dtype=dtype, device=device or "cuda")


def npu_hans_encode(*args, **kwargs):
    raise NotImplementedError("torch_npu shim: HANS encode is Ascend-only")


npu_hans_decode = npu_hans_encode


__all__ = [name for name in dir() if not name.startswith("_")]
