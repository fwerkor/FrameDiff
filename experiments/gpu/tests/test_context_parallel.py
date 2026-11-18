"""CP=2 rank ordering / causal attention / gradient reference against torch SDPA.

Uses two CPU Gloo workers, no CUDA. This is an operator test, not a full
Megatron distributed qualification.
"""
from __future__ import annotations

from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from experiments.gpu.context_parallel import ContextParallelSDPAAttention, local_positions


def _run_context_rank(rank: int, init_path: str, done_path: str):
    import torch
    import torch.distributed as dist
    import torch.nn.functional as F
    from types import SimpleNamespace

    dist.init_process_group("gloo", init_method="file://" + init_path, rank=rank, world_size=2)
    try:
        torch.manual_seed(86)
        full_q = torch.randn(8, 1, 4, 8, dtype=torch.float32)
        full_k = torch.randn(8, 1, 2, 8, dtype=torch.float32)
        full_v = torch.randn(8, 1, 2, 8, dtype=torch.float32)
        positions = local_positions(4, rank, 2, "cpu")
        q = full_q.index_select(0, positions).detach().clone().requires_grad_()
        k = full_k.index_select(0, positions).detach().clone().requires_grad_()
        v = full_v.index_select(0, positions).detach().clone().requires_grad_()
        config = SimpleNamespace(
            num_attention_heads=4, num_query_groups=2,
            tensor_model_parallel_size=1, attention_dropout=0.0
        )
        cp = ContextParallelSDPAAttention(
            config=config, pg_collection=SimpleNamespace(cp=dist.group.WORLD)
        )
        actual = cp(q, k, v)
        assert actual.shape == (4, 1, 4 * 8)

        qref = full_q.detach().clone().requires_grad_()
        kref = full_k.detach().clone().requires_grad_()
        vref = full_v.detach().clone().requires_grad_()
        refq = qref.permute(1, 2, 0, 3)
        refk = kref.repeat_interleave(2, dim=2).permute(1, 2, 0, 3)
        refv = vref.repeat_interleave(2, dim=2).permute(1, 2, 0, 3)
        expected = F.scaled_dot_product_attention(refq, refk, refv, is_causal=True)
        expected = expected.permute(2, 0, 1, 3).reshape(8, 1, 32)
        assert torch.allclose(actual, expected.index_select(0, positions), atol=1e-5, rtol=1e-5), (
            "CP2 attention differs from whole-sequence reference"
        )
        # Each rank's CP loss is local; differentiable collective backprop
        # must recover gradients from all query partitions for global KV.
        actual.sum().backward()
        expected.sum().backward()
        assert torch.allclose(q.grad, qref.grad.index_select(0, positions), atol=1e-5, rtol=1e-5)
        assert torch.allclose(k.grad, kref.grad.index_select(0, positions), atol=1e-5, rtol=1e-5)
        assert torch.allclose(v.grad, vref.grad.index_select(0, positions), atol=1e-5, rtol=1e-5)
        Path(done_path + "." + str(rank)).write_text("PASS")
    finally:
        dist.destroy_process_group()


def test_two_rank_gloo_cp_attention_matches_whole_sequence(tmp_path):
    if not torch.distributed.is_available():
        pytest.skip("distributed unavailable")
    init = str(tmp_path / "init")
    done = str(tmp_path / "cp-result")
    torch.multiprocessing.spawn(
        _run_context_rank, args=(init, done), nprocs=2, join=True
    )
    assert [(tmp_path / f"cp-result.{r}").read_text() for r in range(2)] == ["PASS", "PASS"]
