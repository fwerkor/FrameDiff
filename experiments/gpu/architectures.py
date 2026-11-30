"""Small, independently implemented native CUDA bindings for the historical
Baichuan2-13B and Grok-1 architecture families.

No pretrained or remote code is loaded. This module implements the
*reduced-configuration* architecture, not full-scale checkpoint equivalence.

Baichuan2-13B: ALiBi, packed QKV attention, SwiGLU, RMSNorm and NormHead.
Grok-1: grouped KV heads, rotary attention, GELU-gated top-k MoE, extra RMS
normalization, and its embedding/output/attention multipliers.
"""
from __future__ import annotations

import math
from types import SimpleNamespace

import torch
import torch.nn as nn
import torch.nn.functional as F


class _ModelOutput(dict):
    """Mapping that also supports attribute access.

    DeepSpeed ZeRO-3 places its activation hooks by walking the module outputs
    with ``apply_to_tensors``, which understands dict-like containers but not a
    plain ``SimpleNamespace``. Callers and tests expect ``out.loss`` / ``out.logits``,
    so this subclass satisfies both.
    """

    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError as error:
            raise AttributeError(name) from error

    def __setattr__(self, name, value):
        self[name] = value


class _RMSNorm(nn.Module):
    def __init__(self, hidden: int, eps: float):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        normalized = x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + self.eps)
        return normalized.to(x.dtype) * self.weight.to(x.dtype)


def _norm(kind: str, hidden: int, eps: float) -> nn.Module:
    if kind == "RMSNorm":
        return _RMSNorm(hidden, eps)
    if kind == "LayerNorm":
        return nn.LayerNorm(hidden, eps=eps)
    raise ValueError("unsupported normalization: " + kind)


def _rotary(q: torch.Tensor, k: torch.Tensor, base: float = 10_000, *,
            fused: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    head = q.shape[-1]
    if head % 2:
        raise ValueError("rotary head dimension must be even")
    seq = q.shape[-2]
    pos = torch.arange(seq, device=q.device, dtype=torch.float32)
    inv = base ** (-torch.arange(0, head, 2, device=q.device, dtype=torch.float32) / head)
    angles = torch.outer(pos, inv)
    cos = angles.cos().to(q.dtype).view(1, 1, seq, head // 2)
    sin = angles.sin().to(q.dtype).view(1, 1, seq, head // 2)
    if fused:
        from .fused_rope import fused_rope_tensor
        full_cos = torch.cat((cos, cos), dim=-1)
        full_sin = torch.cat((sin, sin), dim=-1)
        return (
            fused_rope_tensor(q, full_cos.expand_as(q), full_sin.expand_as(q)),
            fused_rope_tensor(k, full_cos.expand_as(k), full_sin.expand_as(k)),
        )
    def apply(t):
        left, right = t.chunk(2, -1)
        return torch.cat((left * cos - right * sin, right * cos + left * sin), -1)
    return apply(q), apply(k)


class _BaichuanAttention(nn.Module):
    """Original Baichuan packed QKV with the 13B ALiBi score bias."""
    def __init__(self, m: dict, *, pos_type: str = "alibi", qk_norm: bool = False, qkv_bias: bool = False):
        super().__init__()
        self.hidden_size = int(m["hidden_size"])
        self.num_heads = int(m["num_attention_heads"])
        self.head_dim = self.hidden_size // self.num_heads
        self.num_groups = m["num_query_groups"]
        if self.num_heads % self.num_groups:
            raise ValueError("Baichuan head count must be divisible by KV groups")
        self.position_type = pos_type
        self.W_pack = nn.Linear(self.hidden_size, self.hidden_size + 2 * self.num_groups * self.head_dim, bias=qkv_bias)
        self.o_proj = nn.Linear(self.hidden_size, self.hidden_size, bias=m["add_bias_linear"])
        self.q_norm = _RMSNorm(self.head_dim, m["layernorm_epsilon"]) if qk_norm else nn.Identity()
        self.k_norm = _RMSNorm(self.head_dim, m["layernorm_epsilon"]) if qk_norm else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, seq, hidden = x.shape
        packed = self.W_pack(x)
        # Under tensor parallelism W_pack is column-sharded, so each rank owns a
        # contiguous q|k|v slice proportionally. Derive the local head counts
        # from the real projection width instead of the global config.
        local_heads = packed.shape[-1] * self.num_heads // (
            self.hidden_size + 2 * self.num_groups * self.head_dim
        )
        local_groups = packed.shape[-1] * self.num_groups // (
            self.hidden_size + 2 * self.num_groups * self.head_dim
        )
        q, k, v = torch.split(
            packed,
            (local_heads * self.head_dim, local_groups * self.head_dim,
             local_groups * self.head_dim), dim=-1
        )
        def head(t, h):
            return t.reshape(b, seq, h, self.head_dim).transpose(1, 2)
        q, k, v = head(q, local_heads), head(k, local_groups), head(v, local_groups)
        q, k = self.q_norm(q), self.k_norm(k)
        if self.position_type == "rope":
            q, k = _rotary(q, k)
            mask = None
        elif self.position_type == "alibi":
            # ALiBi slopes are indexed by the global head order; when sharded,
            # each rank must use its own offset so the bias stays faithful.
            offset = 0
            if local_heads != self.num_heads:
                import torch.distributed as dist
                if dist.is_initialized():
                    offset = dist.get_rank() * local_heads
            heads = torch.arange(offset, offset + local_heads, dtype=torch.float32, device=x.device)
            position = torch.arange(seq, dtype=torch.float32, device=x.device)
            distance = (position.view(1, -1) - position.view(-1, 1)).abs()
            slopes = torch.pow(2., -8 * (heads + 1) / self.num_heads)
            mask = (-slopes.view(local_heads, 1, 1) * distance).to(x.dtype)
            upper = torch.ones((seq, seq), dtype=torch.bool, device=x.device).triu(1)
            mask = mask.masked_fill(upper, float("-inf")).unsqueeze(0)
        else:
            raise ValueError("unknown Baichuan positional type: " + self.position_type)
        if local_groups != local_heads:
            factor = local_heads // local_groups
            k = k.repeat_interleave(factor, dim=1)
            v = v.repeat_interleave(factor, dim=1)
        context = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=mask is None)
        return self.o_proj(context.transpose(1, 2).contiguous().reshape(b, seq, -1))


class _SwiGLU(nn.Module):
    def __init__(self, m: dict):
        super().__init__()
        hidden, ffn = m["hidden_size"], m["ffn_hidden_size"]
        self.gate_proj = nn.Linear(hidden, ffn, bias=m["add_bias_linear"])
        self.up_proj = nn.Linear(hidden, ffn, bias=m["add_bias_linear"])
        self.down_proj = nn.Linear(ffn, hidden, bias=m["add_bias_linear"])
        self.act_fn = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class _BaichuanLayer(nn.Module):
    def __init__(self, m: dict, *, pos_type: str, qk_norm: bool, qkv_bias: bool):
        super().__init__()
        hidden, eps = m["hidden_size"], m["layernorm_epsilon"]
        self.input_layernorm = _norm(m["normalization"], hidden, eps)
        self.post_attention_layernorm = _norm(m["normalization"], hidden, eps)
        self.self_attn = _BaichuanAttention(m, pos_type=pos_type, qk_norm=qk_norm, qkv_bias=qkv_bias)
        self.mlp = _SwiGLU(m)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.self_attn(self.input_layernorm(x))
        return x + self.mlp(self.post_attention_layernorm(x))


class _NormHead(nn.Module):
    """Baichuan2 NormHead normalizes output rows at every training forward."""
    def __init__(self, hidden: int, vocab: int):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(vocab, hidden))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, F.normalize(self.weight, dim=-1).to(dtype=x.dtype))


class _GrokAttention(nn.Module):
    def __init__(self, m: dict, *, output_multiplier: float, qk_norm: bool = False, qkv_bias: bool = False):
        super().__init__()
        hidden = m["hidden_size"]
        self.heads = m["num_attention_heads"]
        self.groups = m["num_query_groups"]
        self.dim = hidden // self.heads
        self.query = nn.Linear(hidden, self.heads * self.dim, bias=qkv_bias)
        self.key = nn.Linear(hidden, self.groups * self.dim, bias=qkv_bias)
        self.value = nn.Linear(hidden, self.groups * self.dim, bias=qkv_bias)
        self.linear = nn.Linear(hidden, hidden, bias=m["add_bias_linear"])
        self.output_multiplier = output_multiplier
        self.use_fused_rotary = False
        self.q_norm = _RMSNorm(self.dim, m["layernorm_epsilon"]) if qk_norm else nn.Identity()
        self.k_norm = _RMSNorm(self.dim, m["layernorm_epsilon"]) if qk_norm else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, seq, hidden = x.shape
        # Under tensor parallelism each rank owns a slice of the query/key/value
        # heads, so the reshaping must use the local projection width rather
        # than the global head count. Without TP these are identical.
        # ``parallelize_module`` wraps a sharded Linear in a DTensor adapter
        # whose ``out_features`` still reports the *global* width, so read the
        # real local tensor shape instead.
        def local_width(proj, fallback):
            weight = getattr(proj, "weight", None)
            if weight is not None and hasattr(weight, "to_local"):
                return weight.to_local().shape[0]
            return getattr(proj, "out_features", fallback)

        local_heads = local_width(self.query, self.heads) // self.dim
        local_groups = local_width(self.key, self.groups) // self.dim
        def head(t, nh):
            return t.view(b, seq, nh, self.dim).transpose(1, 2).contiguous()
        q = self.q_norm(head(self.query(x), local_heads))
        k = self.k_norm(head(self.key(x), local_groups))
        v = head(self.value(x), local_groups)
        q, k = _rotary(q, k, fused=self.use_fused_rotary)
        # With sharded KV heads the ratio stays integral only when the global
        # group count is divisible by the TP degree (validated in profile.py).
        if local_groups != local_heads:
            factor = local_heads // local_groups
            k = k.repeat_interleave(factor, dim=1)
            v = v.repeat_interleave(factor, dim=1)
        context = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        context = context.transpose(1, 2).contiguous().reshape(b, seq, -1)
        return self.linear(context) * self.output_multiplier


class _GELUGatedFFN(nn.Module):
    def __init__(self, m: dict, ffn_override: int = 0):
        super().__init__()
        hidden, ffn = m["hidden_size"], ffn_override or m["ffn_hidden_size"]
        self.linear = nn.Linear(hidden, ffn, bias=m["add_bias_linear"])
        self.linear_v = nn.Linear(hidden, ffn, bias=m["add_bias_linear"])
        self.linear_1 = nn.Linear(ffn, hidden, bias=m["add_bias_linear"])
        self.act_fn = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear_1(self.act_fn(self.linear(x)) * self.linear_v(x))


class _GrokMoE(nn.Module):
    def __init__(self, m: dict, moe: dict, *, pre_softmax: bool, aux_coeff: float, balancing_type: str):
        super().__init__()
        self.expert_count = moe["num_experts"]
        self.topk = moe["topk"]
        self.pre_softmax = pre_softmax
        self.aux_coeff = aux_coeff
        self.balancing_type = balancing_type
        self.last_aux_loss = None
        self.router = nn.Linear(m["hidden_size"], self.expert_count, bias=False)
        self.experts = nn.ModuleList([_GELUGatedFFN(m, moe["moe_intermediate_size"]) for _ in range(self.expert_count)])
        # Source n_shared_experts mutation adds a dense FFN applied to all
        # tokens beside the routed Grok experts, with its own trainable weights.
        self.shared_experts = (
            _GELUGatedFFN(m, moe["moe_intermediate_size"] * int(moe["n_shared_experts"]))
            if moe["n_shared_experts"] else None
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shape = x.shape
        flat = x.reshape(-1, shape[-1])
        logits = self.router(flat).float()
        gates = F.softmax(logits, dim=-1)
        scores, indices = (gates if self.pre_softmax else logits).topk(self.topk, dim=-1)
        if not self.pre_softmax:
            scores = F.softmax(scores, dim=-1)
        if self.balancing_type == "aux_loss" and self.aux_coeff:
            # Switch-style load balancing. Unlike the original inference-only
            # xAI release this explicitly exercises the training aux-loss knob.
            frequency = F.one_hot(indices, self.expert_count).float().mean(dim=(0, 1))
            self.last_aux_loss = self.aux_coeff * self.expert_count * (frequency * gates.mean(0)).sum()
        else:
            self.last_aux_loss = None
        # Report the balancing term to the owning model while its graph is live.
        collector = getattr(self, "_aux_collector", None)
        if collector is not None and self.last_aux_loss is not None:
            collector.append(self.last_aux_loss)
        # Selected routing probabilities are not post-top-k renormalized in the
        # standard Grok path. The off variant uses post-selection softmax.
        output = torch.zeros_like(flat)
        for expert_id, expert in enumerate(self.experts):
            row, slot = (indices == expert_id).nonzero(as_tuple=True)
            if row.numel() == 0:
                # Every rank must still execute this expert's forward. Under
                # ZeRO-3 (and FSDP) the expert's parameters are all-gathered
                # inside that forward, so skipping it on ranks where this
                # expert got no token would desynchronise the collective and
                # deadlock the whole group. Run it on a zero-length selection,
                # which is a no-op numerically but keeps the gather matched.
                out = expert(flat[:0])
                output.index_add_(0, row, out * 0.0)
                continue
            out = expert(flat.index_select(0, row))
            weight = scores[row, slot].to(out.dtype).unsqueeze(-1)
            output.index_add_(0, row, out * weight)
        combined = output.view(shape)
        if self.shared_experts is not None:
            combined = combined + self.shared_experts(x)
        return combined


class _DeepSeekSourceMoE(_GrokMoE):
    """The prepared 2026 DeepSeek model uses ordinary GQA + routed SwiGLU.

    Its get_gpt_layer_local_spec.multi_latent_attention is explicitly False.
    Reuse the router/auxiliary-loss dispatch contract, but construct actual
    SwiGLU rather than Grok's GELU-gated expert weights.
    """
    def __init__(self, m: dict, moe: dict, *, pre_softmax: bool,
                 aux_coeff: float, balancing_type: str):
        nn.Module.__init__(self)
        self.expert_count = moe["num_experts"]
        self.topk = moe["topk"]
        self.pre_softmax = pre_softmax
        self.aux_coeff = aux_coeff
        self.balancing_type = balancing_type
        self.last_aux_loss = None
        self.router = nn.Linear(m["hidden_size"], self.expert_count, bias=False)
        expert_m = {**m, "ffn_hidden_size": moe["moe_intermediate_size"]}
        self.experts = nn.ModuleList([
            _SwiGLU(expert_m) for _ in range(self.expert_count)
        ])
        self.shared_experts = (
            _SwiGLU({**m, "ffn_hidden_size":
                     moe["moe_intermediate_size"] * moe["n_shared_experts"]})
            if moe["n_shared_experts"] else None
        )


class _DeepSeekSourceLayer(nn.Module):
    """RMSNorm-GQA attention and SwiGLU/MoE block, no inactive MLA path."""
    def __init__(self, m: dict, moe: dict, index: int, *, qk_norm: bool,
                 qkv_bias: bool, pre_softmax: bool, aux_coeff: float,
                 balancing_type: str):
        super().__init__()
        self.input_layernorm = _norm(m["normalization"], m["hidden_size"],
                                     m["layernorm_epsilon"])
        self.post_attention_layernorm = _norm(m["normalization"], m["hidden_size"],
                                              m["layernorm_epsilon"])
        self.self_attn = _GrokAttention(
            m, output_multiplier=1.0, qk_norm=qk_norm, qkv_bias=qkv_bias
        )
        # Native Megatron defines moe_layer_freq=N as MoE every Nth
        # 1-based decoder layer. First-K dense replacement is an additional
        # explicit architectural request, not an alias for disabled MLA.
        use_moe = (
            index >= moe["first_k_dense_replace"]
            and (index + 1) % moe["layer_freq"] == 0
        )
        self.mlp = (
            _DeepSeekSourceMoE(
                m, moe, pre_softmax=pre_softmax, aux_coeff=aux_coeff,
                balancing_type=balancing_type
            ) if use_moe else _SwiGLU(m)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.self_attn(self.input_layernorm(x))
        return x + self.mlp(self.post_attention_layernorm(x))


class _GrokLayer(nn.Module):
    def __init__(self, m: dict, moe: dict, output_multiplier: float, qk_norm: bool, qkv_bias: bool, *, pre_softmax: bool, aux_coeff: float, balancing_type: str):
        super().__init__()
        hidden, eps = m["hidden_size"], m["layernorm_epsilon"]
        self.input_layernorm = _norm(m["normalization"], hidden, eps)
        self.post_attention_layernorm = _norm(m["normalization"], hidden, eps)
        self.attention_output_norm = _norm(m["normalization"], hidden, eps)
        self.moe_output_norm = _norm(m["normalization"], hidden, eps)
        self.self_attn = _GrokAttention(m, output_multiplier=output_multiplier, qk_norm=qk_norm, qkv_bias=qkv_bias)
        self.block_sparse_moe = _GrokMoE(
            m, moe, pre_softmax=pre_softmax, aux_coeff=aux_coeff, balancing_type=balancing_type
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attention_output_norm(self.self_attn(self.input_layernorm(x)))
        return x + self.moe_output_norm(self.block_sparse_moe(self.post_attention_layernorm(x)))


class _Backbone(nn.Module):
    def __init__(self, m: dict, *, kind: str, moe: dict | None,
                 pos_type: str, qk_norm: bool, qkv_bias: bool, output_multiplier: float,
                 pre_softmax: bool, aux_coeff: float, balancing_type: str):
        super().__init__()
        self.embed_tokens = nn.Embedding(m["vocab_size"], m["hidden_size"])
        if kind == "baichuan2":
            self.layers = nn.ModuleList([
                _BaichuanLayer(m, pos_type=pos_type, qk_norm=qk_norm, qkv_bias=qkv_bias) for _ in range(m["num_layers"])
            ])
        elif kind == "deepseek_v3":
            if moe is None or moe["num_experts"] < 2 or not 1 <= moe["topk"] <= moe["num_experts"]:
                raise ValueError("DeepSeek source requires routed experts and valid top-k")
            self.layers = nn.ModuleList([
                _DeepSeekSourceLayer(
                    m, moe, i, qk_norm=qk_norm, qkv_bias=qkv_bias,
                    pre_softmax=pre_softmax, aux_coeff=aux_coeff,
                    balancing_type=balancing_type
                ) for i in range(m["num_layers"])
            ])
        else:
            if moe is None or moe["num_experts"] < 2 or not 1 <= moe["topk"] <= moe["num_experts"]:
                raise ValueError("Grok-1 requires valid top-k expert routing")
            self.layers = nn.ModuleList([
                _GrokLayer(
                    m, moe, output_multiplier=output_multiplier, qk_norm=qk_norm, qkv_bias=qkv_bias,
                    pre_softmax=pre_softmax, aux_coeff=aux_coeff, balancing_type=balancing_type
                )
                for _ in range(m["num_layers"])
            ])
        self.norm = _norm(m["normalization"], m["hidden_size"], m["layernorm_epsilon"])
        self.gradient_checkpointing = False

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            if self.gradient_checkpointing and self.training:
                hidden = torch.utils.checkpoint.checkpoint(layer, hidden, use_reentrant=False)
            else:
                hidden = layer(hidden)
        return self.norm(hidden)


class NativeCausalLM(nn.Module):
    """CausalLM API matching the four-stack experimental runner."""
    def __init__(self, p: dict):
        super().__init__()
        kind = p["family"]
        if kind not in ("baichuan2", "grok1", "deepseek_v3"):
            raise ValueError("not a custom architecture: " + kind)
        if kind == "deepseek_v3" and p["mla"]["enabled"]:
            raise ValueError(
                "prepared DeepSeek source does not request MLA; cannot "
                "substitute a non-MLA custom graph for an enabled MLA graph"
            )
        m = p["model"]
        special = p.get("special", {})
        self.config = SimpleNamespace(
            model_type="deepseek_gpt_moe_nonmla" if kind == "deepseek_v3" else kind,
            # Native scalars so downstream adapters can read the epsilon and
            # normalization actually used by this graph.
            rms_norm_eps=(m["layernorm_epsilon"] if m["normalization"] == "RMSNorm" else None),
            layer_norm_epsilon=m["layernorm_epsilon"],
            use_cache=False,
        )
        self.embedding_multiplier = float(special.get("embedding_multiplier_scale", 1))
        self.output_multiplier = float(special.get("output_multiplier_scale", 1))
        self.model = _Backbone(
            m, kind=kind, moe=p["moe"] if kind in ("grok1", "deepseek_v3") else None,
            pos_type=str(special.get("position_embedding_type", "alibi" if kind == "baichuan2" else "rope")),
            qk_norm=bool(special.get("qk_layernorm", False)),
            qkv_bias=bool(special.get("add_qkv_bias", False)),
            output_multiplier=float(special.get("attn_output_multiplier", 1)),
            pre_softmax=bool(special.get("moe_router_pre_softmax", True)),
            aux_coeff=float(special.get("moe_aux_loss_coeff", 0.0)),
            balancing_type=str(special.get("moe_router_load_balancing_type", "aux_loss")),
        )
        self.lm_head = _NormHead(m["hidden_size"], m["vocab_size"]) if kind == "baichuan2" else nn.Linear(
            m["hidden_size"], m["vocab_size"], bias=False
        )

    def get_input_embeddings(self):
        return self.model.embed_tokens

    def get_output_embeddings(self):
        return self.lm_head

    def gradient_checkpointing_enable(self):
        self.model.gradient_checkpointing = True

    def forward(self, input_ids=None, inputs_embeds=None, labels=None, use_cache=False, **kwargs):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("supply exactly one of input_ids and inputs_embeds")
        hidden = self.model.embed_tokens(input_ids) if input_ids is not None else inputs_embeds
        # Reset the per-forward aux-loss collection. Each MoE block appends here
        # while the graph is still live, so the balancing term is part of the
        # same autograd graph as the language-model loss rather than being read
        # back off module attributes afterwards. Reading it afterwards gave every
        # routed expert two gradient paths, which DDP rejects as "mark a variable
        # ready only once".
        self._aux_losses = []
        # Point every MoE block at this forward's collection list so the
        # balancing term joins the live graph instead of being read off module
        # attributes after the fact.
        for layer in self.model.layers:
            for holder in (getattr(layer, "block_sparse_moe", None),
                           getattr(layer, "mlp", None)):
                if holder is not None and hasattr(holder, "expert_count"):
                    holder._aux_collector = self._aux_losses
        hidden = self.model(hidden * self.embedding_multiplier)
        logits = self.lm_head(hidden) * self.output_multiplier
        if labels is None:
            loss = None
        else:
            loss = F.cross_entropy(
                logits[..., :-1, :].contiguous().float().reshape(-1, logits.shape[-1]),
                labels[..., 1:].contiguous().reshape(-1),
            )
            for aux in self._aux_losses:
                if aux is not None:
                    loss = loss + aux
        self._aux_losses = []
        # Both access styles are needed: callers and tests use ``out.loss``,
        # while DeepSpeed ZeRO-3 only discovers hook tensors inside a container
        # it recognises (a SimpleNamespace is invisible to it, which made a
        # multi-rank run deadlock). This Mapping exposes attribute access and is
        # walked correctly by apply_to_tensors.
        return _ModelOutput(loss=loss, logits=logits)
