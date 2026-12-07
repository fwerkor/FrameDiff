"""End-to-end probe: MindSpeed/Megatron on CUDA via the torch_npu shim.

Builds a small GPT with Megatron-Core, applies MindSpeed's adaptor patches, and
runs a real forward/backward/optimizer step on NVIDIA hardware.  The point is to
prove the shim supports actual training arithmetic, not merely imports.
"""

from __future__ import annotations

import os
import sys

import torch
import torch.distributed as dist
import torch_npu  # noqa: F401  installs the torch.npu -> torch.cuda alias
import mindspeed.megatron_adaptor  # noqa: F401  applies MindSpeed's patches

from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_local_spec
from megatron.core.models.gpt.gpt_model import GPTModel
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.transformer_config import TransformerConfig


def init_process_group() -> None:
    """Initialise torch + Megatron parallel groups for a single CUDA rank."""
    if dist.is_initialized():
        return
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29561")
    dist.init_process_group(backend="nccl", rank=0, world_size=1)
    torch.cuda.set_device(0)

    from megatron.core import parallel_state

    parallel_state.initialize_model_parallel(
        tensor_model_parallel_size=1,
        pipeline_model_parallel_size=1,
    )


def main() -> int:
    init_process_group()
    torch.manual_seed(0)
    model_parallel_cuda_manual_seed(0)

    config = TransformerConfig(
        num_layers=2,
        hidden_size=128,
        num_attention_heads=4,
        use_cpu_initialization=True,
        tensor_model_parallel_size=1,
        pipeline_model_parallel_size=1,
        bf16=False,
        fp16=False,
        params_dtype=torch.float32,
        gated_linear_unit=True,
        add_bias_linear=False,
        # MindSpeed requires flash attention: its non-flash mask path reads
        # config.transformer_impl, a field this Mcore release parks on args.
        use_flash_attn=True,
        seq_length=2048,
        micro_batch_size=2,
    )

    model = GPTModel(
        config=config,
        transformer_layer_spec=get_gpt_layer_local_spec(),
        vocab_size=384,
        max_sequence_length=2048,
        position_embedding_type="rope",
    ).cuda()

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)

    tokens = torch.randint(0, 384, (2, 2048), device="cuda")
    labels = torch.randint(0, 384, (2, 2048), device="cuda")
    position_ids = torch.arange(2048, device="cuda").unsqueeze(0).expand(2, -1)

    losses = []
    for step in range(3):
        optimizer.zero_grad(set_to_none=True)
        logits = model(tokens, position_ids, attention_mask=None)
        loss = torch.nn.functional.cross_entropy(
            logits.reshape(-1, logits.size(-1)).float(),
            labels.reshape(-1),
        )
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
        print(f"step {step}: loss={loss.item():.8f}")

    finite = all(torch.isfinite(torch.tensor(v)) for v in losses)
    # A working training loop must reduce the loss on this trivial task.
    decreased = losses[-1] < losses[0]

    print("=" * 60)
    print(f"losses         : {['%.8f' % v for v in losses]}")
    print(f"all finite     : {finite}")
    print(f"loss decreased : {decreased}")
    print("=" * 60)

    if not (finite and decreased):
        print("PROBE FAILED", file=sys.stderr)
        return 1
    print("PROBE PASSED: MindSpeed/Megatron trains on CUDA")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
