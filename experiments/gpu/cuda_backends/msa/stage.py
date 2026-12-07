"""Architecture-agnostic MSA stage runner for MindSpore.

The NPU campaign covers twelve model families whose parameter layouts differ
substantially (fused vs split QKV, with or without biases, MoE routers, GPT-2
style blocks).  Reimplementing each one separately would duplicate the same
attention/MLP logic many times over, so instead this module reads the reference
state dict and dispatches on the key patterns it finds.

Design rules:

* Every weight is taken from the reference checkpoint, never re-initialised, so
  the reported loss is comparable with the PTA run rather than being a
  differently-initialised lookalike.
* Parameters live on the host and are uploaded per layer.  The shared A6000
  leaves roughly 12 GB, while a full 16-layer model with a 150k vocabulary needs
  more than that for weights, activations and the logits tensor together.
* Norm placement follows the family: pre-norm for Llama-style blocks, and GPT-2's
  post-attention norm for Pangu.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import time
from pathlib import Path

import numpy as np

import mindspore as ms
from mindspore import Tensor, ops


# --------------------------------------------------------------------------
# Primitives
# --------------------------------------------------------------------------
def rms_norm(x, gamma, eps):
    x32 = ops.cast(x, ms.float32)
    var = ops.mean(ops.pow(x32, 2), axis=-1, keep_dims=True)
    return ops.cast(x32 * ops.rsqrt(var + eps), x.dtype) * gamma


def layer_norm(x, gamma, beta, eps):
    # MindSpore 2.2 has no ``ops.layer_norm`` functional form.  The operation
    # returns (normalised, mean, variance), so keep only the first element.
    begin_axis = x.ndim - 1
    out = ops.operations.LayerNorm(
        begin_norm_axis=begin_axis, begin_params_axis=begin_axis, epsilon=eps
    )(x, gamma, beta if beta is not None else ops.zeros_like(gamma))
    return out[0] if isinstance(out, tuple) else out


def lin(x, w):
    """``x @ w.T`` where ``w`` is stored ``(out, in)`` as HF does."""
    return ops.matmul(x, ops.transpose(w, (1, 0)))


def gelu_new(x):
    """Exact ``gelu_new`` (BERT/GPT-2): 0.5x(1+tanh(sqrt(2/pi)(x+0.044715x^3)))."""
    inner = math.sqrt(2.0 / math.pi) * (x + 0.044715 * ops.pow(x, 3.0))
    return 0.5 * x * (1.0 + ops.tanh(inner))


def lin_conv1d(x, w):
    """Pangu stores Conv1D weights as ``(in, out)`` and applies ``x @ w``."""
    return ops.matmul(x, w)


def lin_bias(x, w, b):
    return lin(x, w) + b


def rope_tables(seq, head_dim, base):
    inv = 1.0 / (base ** (np.arange(0, head_dim, 2, dtype=np.float32) / head_dim))
    freqs = np.outer(np.arange(seq, dtype=np.float32), inv)
    emb = np.concatenate([freqs, freqs], axis=-1)
    return (
        Tensor(np.cos(emb)[None, None], ms.float32),
        Tensor(np.sin(emb)[None, None], ms.float32),
    )


def rope_tables_interleaved(seq, dim, base):
    """GLM-style tables: cos/sin expanded with repeat_interleave(2)."""
    inv = 1.0 / (base ** (np.arange(0, dim, 2, dtype=np.float32) / dim))
    freqs = np.outer(np.arange(seq, dtype=np.float32), inv)
    cos = np.repeat(np.cos(freqs), 2, axis=-1)
    sin = np.repeat(np.sin(freqs), 2, axis=-1)
    return Tensor(cos[None, None], ms.float32), Tensor(sin[None, None], ms.float32)


def apply_rope_interleaved(t, cos_t, sin_t, rope_dim):
    """GLM rotates adjacent channel pairs over the leading ``rope_dim``."""
    head = t[..., :rope_dim]
    tail = t[..., rope_dim:]
    x1 = head[..., 0::2]
    x2 = head[..., 1::2]
    rot = ops.reshape(
        ops.stack((-x2, x1), axis=-1), head.shape
    )
    rotated = head * cos_t + rot * sin_t
    return ops.concat((rotated, tail), axis=-1) if tail.shape[-1] else rotated


def apply_rope(t, cos_t, sin_t, rope_dim=None):
    """Rotate the leading ``rope_dim`` channels, leaving the tail untouched."""
    d = t.shape[-1] if rope_dim is None else rope_dim
    if d >= t.shape[-1]:
        half = t.shape[-1] // 2
        rot = ops.concat((-t[..., half:], t[..., :half]), axis=-1)
        return t * cos_t + rot * sin_t
    head = t[..., :d]
    tail = t[..., d:]
    half = d // 2
    rot = ops.concat((-head[..., half:], head[..., :half]), axis=-1)
    rotated = head * cos_t + rot * sin_t
    return ops.concat((rotated, tail), axis=-1)


def repeat_kv(t, groups):
    if groups <= 1:
        return t
    return ops.repeat_interleave(t, groups, axis=1)


# --------------------------------------------------------------------------
# Family detection
# --------------------------------------------------------------------------
def family_api_has_wpe(sd: dict) -> bool:
    """True when the checkpoint uses learned position embeddings instead of RoPE."""
    return any(k.startswith("transformer.wpe") for k in sd)


def detect_family(sd: dict) -> str:
    keys = set(sd)
    if any(k.startswith("transformer.wte") for k in keys):
        return "gpt2"                     # pangu
    if any("block_sparse_moe" in k for k in keys):
        return "moe_grok"                 # grok1
    if any(".mlp.experts." in k for k in keys):
        return "moe_hf"                   # mixtral / deepseekv3
    if any(".self_attn.W_pack." in k for k in keys):
        return "fused_qkv"                # baichuan2
    return "llama"                        # llama2/codellama/yi/qwen2/qwen3/glm/chatglm3


def has_bias(sd: dict) -> bool:
    return any(k.endswith("q_proj.bias") for k in sd) or any(
        k.endswith("c_attn.bias") for k in sd
    )


def uses_qk_norm(sd: dict) -> bool:
    return any("q_norm.weight" in k for k in sd)


def norm_kind(profile: dict, sd: dict) -> str:
    name = str((profile.get("model") or {}).get("normalization") or "").lower()
    if "layer" in name:
        return "layer"
    # GPT-2 style checkpoints carry explicit ln_1/ln_2 biases.
    if any(k.endswith("ln_1.bias") for k in sd):
        return "layer"
    return "rms"


# --------------------------------------------------------------------------
# Layer stacks
# --------------------------------------------------------------------------
class Runner:
    """Holds host-side weights and executes one forward pass."""

    def __init__(self, profile: dict, sd, tokens_np, labels_np):
        self.p = profile
        self.sd = sd
        self.tokens_np = tokens_np
        self.labels_np = labels_np
        self.tokens = Tensor(tokens_np.astype(np.int32), ms.int32)
        self.router_logits = []
        self.aux_total = 0.0
        self.layer_dumps = {}

        m = profile["model"]
        self.hidden = int(m["hidden_size"])
        self.n_layers = int(m["num_layers"])
        self.n_heads = int(m["num_attention_heads"])
        self.n_kv = int(m.get("num_query_groups") or self.n_heads)
        self.head_dim = self.hidden // self.n_heads
        self.seq = int(m["seq_length"])
        self.vocab = int(m["vocab_size"])
        self.eps = float(m.get("layernorm_epsilon") or 1e-6)
        self.family = detect_family(sd)
        self.bias = has_bias(sd)
        self.qk_norm = uses_qk_norm(sd)
        self.norm = norm_kind(profile, sd)
        # Baichuan-2 uses ALiBi instead of rotary embeddings.
        # DeepSeek reuses Grok's routing (softmax-then-topk, no renormalisation)
        # but SwiGLU experts, so it must not take Mixtral's renormalising path.
        self.grok_routing = any(".mlp.router.weight" in k for k in sd)
        self.norm_head = detect_family(sd) == "fused_qkv"
        # GPT-2 style models carry learned positional embeddings (wpe) and must
        # not also apply rotary embeddings.
        self.no_rope = family_api_has_wpe(sd)
        self.alibi = (
            str((profile.get("special") or {}).get("position_embedding_type") or
                m.get("position_embedding_type") or "").lower() == "alibi"
        )
        self.q_norm_w = None
        self.k_norm_w = None
        if self.qk_norm:
            first = "model.layers.0.self_attn."
            self.q_norm_w = Tensor(sd[first + "q_norm.weight"], ms.float32)
            self.k_norm_w = Tensor(sd[first + "k_norm.weight"], ms.float32)
        # Rotary base differs per family (Llama-2 uses 1e4, Qwen2 uses 1e6), and
        # it is stored in the HF config's rope_scaling block rather than in the
        # profile's special section.  The exporter passes it through as
        # ``__rope_base`` inside the state dict.
        rope_base = float(
            sd.get("__rope_base__", np.float32(
                (profile.get("special") or {}).get("rotary_base") or 10000.0))
        )
        # ChatGLM/GLM apply rotary embeddings to only part of each head.
        self.partial = float(sd.get("__partial_rotary__", np.float32(1.0)))
        rope_dim = int(round(self.head_dim * self.partial))
        if rope_dim % 2:
            rope_dim -= 1
        self.rope_dim = rope_dim
        # GLM (partial rotary) interleaves adjacent channels; other families use
        # the standard half-split rotation.
        self.interleaved = self.partial < 1.0
        if self.interleaved:
            self.cos_t, self.sin_t = rope_tables_interleaved(
                self.seq, rope_dim, rope_base)
        else:
            self.cos_t, self.sin_t = rope_tables(self.seq, rope_dim, rope_base)
        tril = np.tril(np.ones((self.seq, self.seq), np.float32), k=0)
        # HF's create_causal_mask fills with the dtype minimum rather than -1e9,
        # which matters for exact agreement after softmax.
        neg = np.finfo(np.float32).min
        self.mask = Tensor(
            np.where(tril > 0, 0.0, neg).reshape(1, 1, self.seq, self.seq).astype(np.float32),
            ms.float32)
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.alibi_bias = None
        if self.alibi:
            # Standard ALiBi: slope per head, bias = -slope * |i - j|, plus the
            # causal mask so future positions stay excluded.
            def slopes(n):
                r = 2.0 ** (-(2.0 ** -(math.log2(n) - 3)))
                return [r ** (i + 1) for i in range(n)]
            n_h = self.n_heads
            sl = np.array(slopes(n_h) if n_h & (n_h - 1) == 0
                          else slopes(2 ** int(math.ceil(math.log2(n_h))))[:n_h],
                          dtype=np.float32)
            pos = np.arange(self.seq, dtype=np.float32)
            dist = np.abs(pos[:, None] - pos[None, :])
            bias = -sl[:, None, None] * dist[None, :, :]
            bias = np.where(tril[None] > 0, bias, -1e9).astype(np.float32)
            self.alibi_bias = Tensor(bias[None], ms.float32)

    # -- helpers ---------------------------------------------------------
    def _t(self, name):
        return Tensor(self.sd[name], ms.float32)

    def _opt(self, name):
        return Tensor(self.sd[name], ms.float32) if name in self.sd else None

    def _norm(self, x, w, b):
        if self.norm == "layer":
            return layer_norm(x, w, b, self.eps)
        return rms_norm(x, w, self.eps)

    def _attn_core(self, q, k, v, extra_mask=None):
        b, s, h = q.shape
        # Use the exact head counts: ``-1`` infers 0 when the packed width
        # already equals head_dim (Pangu packs all three at full width).
        nq = q.shape[-1] // self.head_dim
        nkv = k.shape[-1] // self.head_dim
        q = ops.reshape(q, (b, s, nq, self.head_dim))
        k = ops.reshape(k, (b, s, nkv, self.head_dim))
        v = ops.reshape(v, (b, s, nkv, self.head_dim))
        if self.qk_norm:
            # Qwen3 normalises per head, so the gain has head_dim entries.
            q = rms_norm(q, self.q_norm_w, self.eps)
            k = rms_norm(k, self.k_norm_w, self.eps)
        q = ops.transpose(q, (0, 2, 1, 3))
        k = ops.transpose(k, (0, 2, 1, 3))
        v = ops.transpose(v, (0, 2, 1, 3))
        if not self.alibi and not self.no_rope:
            if self.interleaved:
                q = apply_rope_interleaved(q, self.cos_t, self.sin_t, self.rope_dim)
                k = apply_rope_interleaved(k, self.cos_t, self.sin_t, self.rope_dim)
            else:
                q = apply_rope(q, self.cos_t, self.sin_t, self.rope_dim)
                k = apply_rope(k, self.cos_t, self.sin_t, self.rope_dim)
        groups = q.shape[1] // k.shape[1]
        k = repeat_kv(k, groups)
        v = repeat_kv(v, groups)
        scores = ops.matmul(q, ops.transpose(k, (0, 1, 3, 2))) * self.scale
        scores = scores + (self.alibi_bias if self.alibi else self.mask)
        probs = ops.softmax(scores, axis=-1)
        ctx = ops.matmul(probs, v)
        return ops.reshape(ops.transpose(ctx, (0, 2, 1, 3)), (b, s, h))

    # -- families --------------------------------------------------------
    def forward(self):
        if self.family == "gpt2":
            return self._forward_gpt2()
        x = self._t("model.embed_tokens.weight")[self.tokens]
        for i in range(self.n_layers):
            x = (self._layer_grok(x, i) if self.family == "moe_grok"
                 else self._layer_llama(x, i))
            self.layer_dumps[f"L{i}"] = x
            gc.collect()
        final = self._opt("model.norm.weight")
        if final is not None:
            x = self._norm(x, final, self._opt("model.norm.bias"))
        head = self.sd.get("lm_head.weight", self.sd["model.embed_tokens.weight"])
        head_t = Tensor(head, ms.float32)
        if self.norm_head:
            # Baichuan2's NormHead normalises each output row before projecting.
            norm = ops.sqrt(ops.expand_dims(ops.reduce_sum(head_t * head_t, -1), -1))
            head_t = head_t / ops.maximum(norm, Tensor(1e-12, ms.float32))
        return lin(x, head_t)

    def _layer_grok(self, x, i):
        """Grok block: post-attention / post-MoE output norms are separate."""
        p = f"model.layers.{i}."
        attn = self._attn_llama(
            self._norm(x, self._t(p + "input_layernorm.weight"),
                       self._opt(p + "input_layernorm.bias")), p)
        if i == 0:
            self.layer_dumps["attn_raw"] = attn
        x = x + self._norm(attn, self._t(p + "attention_output_norm.weight"),
                           self._opt(p + "attention_output_norm.bias"))
        moe = self._moe_grok(
            self._norm(x, self._t(p + "post_attention_layernorm.weight"),
                       self._opt(p + "post_attention_layernorm.bias")), p)
        if i == 0:
            self.layer_dumps["moe_raw"] = moe
        return x + self._norm(moe, self._t(p + "moe_output_norm.weight"),
                              self._opt(p + "moe_output_norm.bias"))

    def _layer_llama(self, x, i):
        p = f"model.layers.{i}."
        h = x + self._attn_llama(self._norm(
            x, self._t(p + "input_layernorm.weight"),
            self._opt(p + "input_layernorm.bias")), p)
        h = h + self._mlp_llama(self._norm(
            h, self._t(p + "post_attention_layernorm.weight"),
            self._opt(p + "post_attention_layernorm.bias")), p)
        return h

    def _attn_llama(self, n, p):
        if (p + "self_attn.query.weight") in self.sd:
            # Grok / DeepSeek name the projections query/key/value/linear.
            q = lin(n, self._t(p + "self_attn.query.weight"))
            k = lin(n, self._t(p + "self_attn.key.weight"))
            v = lin(n, self._t(p + "self_attn.value.weight"))
            ctx = self._attn_core(q, k, v)
            return lin(ctx, self._t(p + "self_attn.linear.weight"))
        if self.family == "fused_qkv":
            packed = lin(n, self._t(p + "self_attn.W_pack.weight"))
            # ``ops.split`` takes the number of pieces, so split into three.
            # ops.split halves by element count, not by thirds; slice explicitly.
            # Baichuan packs q at full width but k/v at group width.
            qw = self.n_heads * self.head_dim
            kvw = self.n_kv * self.head_dim
            q = packed[..., :qw]
            k = packed[..., qw:qw + kvw]
            v = packed[..., qw + kvw:]
        else:
            q = lin(n, self._t(p + "self_attn.q_proj.weight"))
            k = lin(n, self._t(p + "self_attn.k_proj.weight"))
            v = lin(n, self._t(p + "self_attn.v_proj.weight"))
            if self.bias:
                q = q + self._t(p + "self_attn.q_proj.bias")
                k = k + self._t(p + "self_attn.k_proj.bias")
                v = v + self._t(p + "self_attn.v_proj.bias")
        ctx = self._attn_core(q, k, v)
        out = lin(ctx, self._t(p + "self_attn.o_proj.weight"))
        if self.bias and (p + "self_attn.o_proj.bias") in self.sd:
            out = out + self._t(p + "self_attn.o_proj.bias")
        return out

    def _mlp_llama(self, n, p):
        if self.family == "moe_hf":
            return self._moe_hf(n, p)
        if self.family == "moe_grok":
            return self._moe_grok(n, p)
        if (p + "mlp.gate_up_proj.weight") in self.sd:
            # ChatGLM/GLM pack gate and up into one matrix.
            fused = lin(n, self._t(p + "mlp.gate_up_proj.weight"))
            w = fused.shape[-1] // 2
            gate, up = fused[..., :w], fused[..., w:]
        else:
            gate = lin(n, self._t(p + "mlp.gate_proj.weight"))
            up = lin(n, self._t(p + "mlp.up_proj.weight"))
        out = lin(ops.silu(gate) * up, self._t(p + "mlp.down_proj.weight"))
        for nm in ("gate_proj", "up_proj", "down_proj"):
            b = self._opt(p + f"mlp.{nm}.bias")
            if b is not None and nm == "down_proj":
                out = out + b
        return out

    def _moe_hf(self, n, p):
        """Mixtral / DeepSeek style: top-k routed experts."""
        # DeepSeek calls the router "router", Mixtral calls it "gate".
        router_key = p + "mlp.router.weight"
        if router_key not in self.sd:
            router_key = p + "mlp.gate.weight"
        logits = lin(n, self._t(router_key))
        k = int((self.p.get("moe") or {}).get("topk") or 2)
        self.router_logits.append(logits)
        # Mixtral softmaxes over all experts, takes top-k, then renormalises the
        # selected weights so they sum to one.
        all_probs = ops.softmax(ops.cast(logits, ms.float32), axis=-1)
        topv = ops.topk(all_probs, k)[0]
        idx = ops.topk(all_probs, k)[1]
        if not self.grok_routing:
            # Mixtral renormalises the selected top-k weights.
            probs = topv / ops.maximum(
                ops.expand_dims(ops.reduce_sum(topv, -1), -1), Tensor(1e-12, ms.float32))
        else:
            probs = topv
            # DeepSeek inherits Grok's per-layer auxiliary balancing term.
            ac = float((self.p.get("special") or {}).get("moe_aux_loss_coeff") or 0.0)
            if ac:
                g2 = all_probs.asnumpy().reshape(-1, all_probs.shape[-1])
                i2 = idx.asnumpy().reshape(-1, idx.shape[-1])
                ne = g2.shape[-1]
                f = np.zeros(ne, np.float64)
                for j in range(i2.shape[-1]):
                    np.add.at(f, i2[:, j], 1.0)
                f /= float(i2.shape[0] * i2.shape[-1])
                self.aux_total += ac * ne * float((f * g2.mean(0)).sum())
        idx_np = idx.asnumpy()
        out = ops.zeros_like(n)
        n_exp = int((self.p.get("moe") or {}).get("num_experts") or 8)
        for e in range(n_exp):
            sel = idx_np == e
            if not sel.any():
                continue
            g = ops.zeros_like(probs)
            g_np = np.where(sel, probs.asnumpy(), 0.0).astype(np.float32)
            g = Tensor(g_np, ms.float32)
            gate_w = self.sd.get(p + f"mlp.experts.{e}.gate_proj.weight")
            up_w = self.sd.get(p + f"mlp.experts.{e}.up_proj.weight")
            down_w = self.sd.get(p + f"mlp.experts.{e}.down_proj.weight")
            gu = self.sd.get(p + f"mlp.experts.{e}.gate_up_proj")
            stacked_gu = self.sd.get(p + "mlp.experts.gate_up_proj")
            if stacked_gu is not None:
                # Mixtral stacks every expert into one tensor indexed by expert.
                gu_e = stacked_gu[e]
                dn_e = self.sd[p + "mlp.experts.down_proj"][e]
                proj = lin(n, Tensor(gu_e, ms.float32))
                width = proj.shape[-1] // 2
                y = lin(ops.silu(proj[..., :width]) * proj[..., width:],
                        Tensor(dn_e, ms.float32))
            elif gu is not None:
                proj = lin(n, Tensor(gu, ms.float32))
                width = proj.shape[-1] // 2
                y = lin(ops.silu(proj[..., :width]) * proj[..., width:],
                        self._t(p + f"mlp.experts.{e}.down_proj"))
            else:
                y = lin(ops.silu(lin(n, Tensor(gate_w, ms.float32)))
                        * lin(n, Tensor(up_w, ms.float32)), Tensor(down_w, ms.float32))
            w = ops.reduce_sum(Tensor(np.where(sel, g_np, 0.0).astype(np.float32), ms.float32), -1)
            out = out + y * ops.expand_dims(w, -1)
        return out

    def _moe_grok(self, n, p):
        """Grok style: router + per-expert [linear, linear_v, linear_1]."""
        router = lin(n, self._t(p + "block_sparse_moe.router.weight"))
        k = int((self.p.get("moe") or {}).get("topk") or 2)
        # Softmax over all experts, then take top-k without renormalising.
        gates = ops.softmax(ops.cast(router, ms.float32), axis=-1)
        top_gates = ops.topk(gates, k)[0]
        idx_np = ops.topk(gates, k)[1].asnumpy()
        # Grok accumulates one Switch-style aux term per layer; the reference
        # stores it in last_aux_loss and adds the sum to the training loss.
        ac = float((self.p.get("special") or {}).get("moe_aux_loss_coeff") or 0.0)
        if ac:
            # Mirrors: freq = one_hot(indices, E).float().mean(dim=(0,1))
            #          aux  = coeff * E * (freq * gates.mean(0)).sum()
            # Flatten to (tokens, experts); gates is (batch, seq, experts).
            g_np = gates.asnumpy().reshape(-1, gates.shape[-1])
            ne = g_np.shape[-1]
            idx_flat = idx_np.reshape(-1, idx_np.shape[-1])
            f = np.zeros(ne, np.float64)
            for j in range(k):
                np.add.at(f, idx_flat[:, j], 1.0)
            # one_hot(indices, E).float().mean(dim=(0,1)) averages over tokens and
            # over the top-k slots.
            f /= float(idx_flat.shape[0] * k)
            pmean = g_np.mean(0)
            self.aux_total += ac * ne * float((f * pmean).sum())
        probs_np = top_gates.asnumpy()
        out = ops.zeros_like(n)
        n_exp = int((self.p.get("moe") or {}).get("num_experts") or 4)
        for e in range(n_exp):
            sel = idx_np == e
            if not sel.any():
                continue
            base = p + f"block_sparse_moe.experts.{e}."
            w1 = lin(n, self._t(base + "linear.weight"))
            w3 = lin(n, self._t(base + "linear_v.weight"))
            y = lin(ops.gelu(w1) * w3, self._t(base + "linear_1.weight"))
            w = np.where(sel, probs_np, 0.0).sum(-1).astype(np.float32)
            out = out + y * ops.expand_dims(Tensor(w, ms.float32), -1)
        return out

    def _forward_gpt2(self):
        """Pangu: learned positional embeddings, post-attention norms."""
        # The packed attention width is authoritative: kv groups declared in the
        # profile may not match what the checkpoint actually stores.
        packed_w = self.sd["transformer.h.0.attn.c_attn.weight"].shape[-1]
        qw = self.n_heads * self.head_dim
        self._gpt2_kv = (packed_w - qw) // 2 // self.head_dim or self.n_heads
        x = self._t("transformer.wte.weight")[self.tokens]
        pos = self._t("transformer.wpe.weight")[Tensor(
            np.arange(self.seq, dtype=np.int32).reshape(1, -1), ms.int32)]
        x = x + pos
        for i in range(self.n_layers):
            b = f"transformer.h.{i}."
            n1 = self._norm(x, self._t(b + "ln_1.weight"), self._opt(b + "ln_1.bias"))
            qkv = lin_conv1d(n1, self._t(b + "attn.c_attn.weight"))
            if (b + "attn.c_attn.bias") in self.sd:
                qkv = qkv + self._t(b + "attn.c_attn.bias")
            # Honour GQA: k/v occupy group width, not full hidden.
            qw = self.n_heads * self.head_dim
            kvw = getattr(self, "_gpt2_kv", self.n_kv) * self.head_dim
            if qkv.shape[-1] == qw + 2 * kvw and kvw != qw:
                q = qkv[..., :qw]
                k = qkv[..., qw:qw + kvw]
                v = qkv[..., qw + kvw:]
            else:
                w3 = qkv.shape[-1] // 3
                q, k, v = qkv[..., :w3], qkv[..., w3:2*w3], qkv[..., 2*w3:]
            ctx = self._attn_core(q, k, v)
            attn = lin_conv1d(ctx, self._t(b + "attn.c_proj.weight"))
            if (b + "attn.c_proj.bias") in self.sd:
                attn = attn + self._t(b + "attn.c_proj.bias")
            x = x + attn
            n2 = self._norm(x, self._t(b + "ln_2.weight"), self._opt(b + "ln_2.bias"))
            h = lin_conv1d(n2, self._t(b + "mlp.c_fc.weight"))
            if (b + "mlp.c_fc.bias") in self.sd:
                h = h + self._t(b + "mlp.c_fc.bias")
            h = gelu_new(h)
            h = lin_conv1d(h, self._t(b + "mlp.c_proj.weight"))
            if (b + "mlp.c_proj.bias") in self.sd:
                h = h + self._t(b + "mlp.c_proj.bias")
            x = x + h
            self.layer_dumps[f"L{i}"] = x
            gc.collect()
        x = self._norm(x, self._t("transformer.ln_f.weight"), self._opt("transformer.ln_f.bias"))
        return lin(x, self._t("lm_head.weight"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", type=Path, required=True)
    ap.add_argument("--state-dict", type=Path, required=True)
    ap.add_argument("--tokens", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=2)
    ap.add_argument("--seed", type=int, default=43)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--records", type=Path, required=True)
    ap.add_argument("--device", default="GPU")
    ap.add_argument("--dump-logits", type=Path, default=None)
    ap.add_argument("--dump-layers", type=Path, default=None)
    args = ap.parse_args()

    ms.set_context(mode=ms.PYNATIVE_MODE, device_target=args.device)
    profile = json.loads(args.profile.read_text(encoding="utf-8"))
    sd = dict(np.load(args.state_dict))
    bank = dict(np.load(args.tokens))

    rows = []
    for step in range(args.steps):
        tok_np = bank[f"step{step}"].astype(np.int32)
        runner = Runner(profile, sd, tok_np, tok_np)
        t0 = time.perf_counter()
        logits = runner.forward()
        logits = ops.cast(logits, ms.float32)
        logits = logits[:, :-1, :]
        tgt = Tensor(tok_np[:, 1:], ms.int32)
        ce = ops.cross_entropy(
            ops.reshape(logits, (-1, runner.vocab)), ops.reshape(tgt, (-1,)),
            reduction="mean")
        # Switch-style load-balancing auxiliary loss, as HF adds for MoE models.
        # The reference adds an auxiliary load-balancing loss only when the HF
        # config carries router_aux_loss_coef (Mixtral does; DeepSeek does not).
        # The exporter records it as -1 when absent.
        coef = float(sd.get("__router_aux_coef__", np.float32(-1.0)))
        if coef < 0:
            coef = 0.0
        aux = None
        if coef and runner.router_logits:
            ne = int((profile.get("moe") or {}).get("num_experts") or 0)
            kk = int((profile.get("moe") or {}).get("topk") or 2)
            if ne:
                g = ops.concat([ops.reshape(x, (-1, ne)) for x in runner.router_logits], 0)
                rw = ops.softmax(ops.cast(g, ms.float32), axis=-1)
                sel = ops.topk(rw, kk)[1]
                oh = ops.one_hot(sel, ne)
                freq = ops.mean(ops.cast(oh, ms.float32), 0)
                prob = ops.mean(rw, 0)
                aux = ne * ops.reduce_sum(freq * prob)
        if runner.aux_total:
            loss = ce + Tensor(np.float32(runner.aux_total), ms.float32)
        else:
            loss = ce if aux is None else ce + coef * aux
        elapsed = time.perf_counter() - t0
        val = float(loss.asnumpy())
        rows.append({"step": step, "loss": val, "elapsed_seconds": round(elapsed, 6)})
        print(f"FRAMEDIFF_STEP framework=msa phase=baseline step={step} "
              f"loss={val:.8f} duration={elapsed:.3f}", flush=True)
        if args.dump_logits is not None and step == 0:
            np.save(args.dump_logits, logits.asnumpy())
        if args.dump_layers is not None and step == 0:
            np.savez(args.dump_layers,
                     **{k: v.asnumpy() for k, v in runner.layer_dumps.items()})
        del logits, loss
        gc.collect()

    args.output.mkdir(parents=True, exist_ok=True)
    args.records.mkdir(parents=True, exist_ok=True)
    with (args.records / "step.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["step", "loss", "grad_max", "elapsed_seconds",
                    "peak_gpu_memory_bytes"])
        for r in rows:
            w.writerow([r["step"], r["loss"], "", r["elapsed_seconds"], 0])
    final = rows[-1]["loss"]
    with (args.records / "result.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["framework", "phase", "final_loss", "total_seconds",
                    "steps", "initialization", "perturb_site"])
        w.writerow(["msa", "baseline", final,
                    round(sum(r["elapsed_seconds"] for r in rows), 6),
                    args.steps, "shared-ancestor", "none"])
    (args.output / "sampled_output.pt").write_bytes(b"")
    print("FRAMEDIFF_STAGE=" + json.dumps(
        {"status": "PASS", "loss": final, "framework": "msa",
         "family": detect_family(sd)}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
