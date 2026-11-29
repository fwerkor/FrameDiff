"""Pure PyTorch/NCCL context-parallel SDPA for Megatron local GPT attention.

Megatron CP uses a double-ended token partition. Each rank owns segments
[rank, 2*cp-rank-1] out of 2*cp equal sequence segments. We reconstruct all
KV segments in global token order, preserving differentiable all-gather and
the absolute causal mask. No Transformer Engine binary is required.

Only CP=2 with TP=EP=PP=1 is provisionally implemented. The operator must
pass a 2-rank GPU qualification before a paper-scale CP claim is made.
"""
from __future__ import annotations

import torch
import torch.distributed as dist
import torch.distributed.nn.functional as dist_autograd
import torch.nn as nn
import torch.nn.functional as F


def local_positions(local_length: int, cp_rank: int, cp_size: int, device) -> torch.Tensor:
    """Global positions for Megatron's symmetric context-parallel partition."""
    if cp_size < 1 or local_length % 2:
        raise ValueError("CP local sequence must be even")
    chunk = local_length // 2
    first = cp_rank * chunk
    last = (2 * cp_size - 1 - cp_rank) * chunk
    return torch.cat((
        torch.arange(first, first + chunk, device=device),
        torch.arange(last, last + chunk, device=device),
    ))


def gather_global_sequence(local: torch.Tensor, cp_group) -> torch.Tensor:
    cp_size = dist.get_world_size(cp_group)
    pieces = dist_autograd.all_gather(local.contiguous(), group=cp_group)
    # Rank 0 -> chunks [0,2cp-1], rank 1 -> [1,2cp-2].
    # Reconstruct [0,1,...,2cp-1] without detaching autograd.
    first = [part[: local.size(0) // 2] for part in pieces]
    last = [part[local.size(0) // 2 :] for part in reversed(pieces)]
    return torch.cat(first + last, dim=0)


class ContextParallelSDPAAttention(nn.Module):
    """Drop-in Megatron core_attention replacement with actual CP all-gather."""

    def __init__(self, config, layer_number=1, attn_mask_type=None,
                 attention_type="self", attention_dropout=None,
                 pg_collection=None, **kwargs):
        super().__init__()
        self.config = config
        if pg_collection is not None and hasattr(pg_collection, "cp"):
            self.cp_group = pg_collection.cp
        else:
            from megatron.core import parallel_state
            self.cp_group = parallel_state.get_context_parallel_group()
        self.cp_size = dist.get_world_size(self.cp_group)
        self.cp_rank = dist.get_rank(self.cp_group)
        if self.cp_size != 2 or int(config.tensor_model_parallel_size) != 1:
            raise NotImplementedError("pure Torch CP only implements CP=2, TP=1")
        self.query_heads = int(config.num_attention_heads)
        self.kv_heads = int(config.num_query_groups)
        if self.query_heads % self.kv_heads:
            raise ValueError("heads must be divisible by KV groups")
        self.dropout = float(config.attention_dropout if attention_dropout is None else attention_dropout)

    def forward(self, query, key, value, attention_mask=None,
                attn_mask_type=None, attention_bias=None, packed_seq_params=None):
        if attention_bias is not None or packed_seq_params is not None:
            raise NotImplementedError("packed sequence and external biases not implemented for pure Torch CP")
        local_len, batch, heads, dim = query.shape
        if local_len != key.shape[0] or local_len != value.shape[0]:
            raise ValueError("Q/K/V CP shards must have same length")
        key_full = gather_global_sequence(key, self.cp_group)
        value_full = gather_global_sequence(value, self.cp_group)
        if self.query_heads != heads:
            raise ValueError("unexpected attention head count after TP")
        factor = self.query_heads // self.kv_heads
        if factor > 1:
            key_full = key_full.repeat_interleave(factor, dim=2)
            value_full = value_full.repeat_interleave(factor, dim=2)
        q = query.permute(1, 2, 0, 3)
        k = key_full.permute(1, 2, 0, 3)
        v = value_full.permute(1, 2, 0, 3)
        q_positions = local_positions(local_len, self.cp_rank, self.cp_size, query.device)
        key_positions = torch.arange(key_full.size(0), device=query.device)
        mask = (q_positions[:, None] >= key_positions[None, :]).view(
            1, 1, local_len, key_full.size(0)
        )
        output = F.scaled_dot_product_attention(
            q, k, v, attn_mask=mask,
            dropout_p=self.dropout if self.training else 0.0,
            scale=dim ** -0.5,
        )
        return output.permute(2, 0, 1, 3).contiguous().view(local_len, batch, heads * dim)
