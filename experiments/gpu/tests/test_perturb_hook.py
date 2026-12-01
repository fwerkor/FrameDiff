"""Perturbation stays inside the distributed model's normal forward."""
from __future__ import annotations

import pytest
torch = pytest.importorskip("torch")

from experiments.gpu.stage import _install_embedding_perturbation


class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = torch.nn.Embedding(16, 4)

    def get_input_embeddings(self):
        return self.embedding

    def forward(self, input_ids):
        return self.embedding(input_ids).square()


@pytest.mark.parametrize("framework", ["pytorch-native", "deepspeed",
                                     "transformers-accelerate", "megatron-core"])
def test_embedding_perturbation_preserves_forward_and_gradients(framework):
    model = Model()
    tokens = torch.tensor([[1, 2, 3]])
    eps = 0.125
    expected = (model.embedding(tokens) + eps).square()
    expected.sum().backward()
    grad = model.embedding.weight.grad.clone()
    model.zero_grad(set_to_none=True)
    hook = _install_embedding_perturbation(model, framework, eps)
    try:
        actual = model(input_ids=tokens)
        torch.testing.assert_close(actual, expected)
        actual.sum().backward()
        torch.testing.assert_close(model.embedding.weight.grad, grad)
    finally:
        hook.remove()
    torch.testing.assert_close(model(input_ids=tokens), model.embedding(tokens).square())


def test_nonembedding_megatron_pipeline_stage_is_not_perturbed():
    assert _install_embedding_perturbation(torch.nn.Linear(2, 2),
                                          "megatron-core", 0.125) is None
