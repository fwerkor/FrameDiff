"""One CUDA training stage. Launch with python -m experiments.gpu.stage.

Outputs are intentionally compatible with the original FrameDiff directory
levels. A stage has exactly one native framework implementation and records
effective settings, sampled tensors and the complete execution status.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import time
from pathlib import Path


def _identity(module):
    return module.module if hasattr(module, "module") else module


def _dtype(torch, name):
    return {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[name]


def _distributed_env():
    return int(os.environ.get("RANK", "0")), int(os.environ.get("LOCAL_RANK", "0")), int(os.environ.get("WORLD_SIZE", "1"))


def _checkpoint_silu_activation(hidden):
    """Megatron-native selective rematerialization of the SwiGLU activation."""
    import torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint
    return checkpoint(F.silu, hidden, use_reentrant=False)


def _checkpoint_gelu_activation(hidden):
    """Pangu's ungated GELU activation-only rematerialization."""
    import torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint
    return checkpoint(F.gelu, hidden, use_reentrant=False)


def _prepare_megatron(p, device, precision):
    import torch
    import torch.distributed as dist
    import torch.nn.functional as F
    from megatron.core import parallel_state
    from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_local_spec
    from megatron.core.models.gpt.gpt_model import GPTModel
    from megatron.core.transformer.transformer_config import TransformerConfig
    from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed

    rank, local, world = _distributed_env()
    if not dist.is_initialized():
        os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
        os.environ.setdefault("MASTER_PORT", "29617")
        dist.init_process_group(backend="nccl", rank=rank, world_size=world)
    t = p["parallel"]
    if world != t["world_size"]:
        raise RuntimeError("Megatron world_size mismatch: requested %d, launched %d" % (t["world_size"], world))
    parallel_state.initialize_model_parallel(
        tensor_model_parallel_size=t["tp"],
        pipeline_model_parallel_size=t["pp"],
        context_parallel_size=t["cp"],
        expert_model_parallel_size=t["ep"],
        expert_tensor_parallel_size=1,
    )
    model_parallel_cuda_manual_seed(p["seed"])
    m, moe = p["model"], p["moe"]
    if t["pp"] > 2:
        raise NotImplementedError("only two-stage Megatron pipeline scheduling is qualified")
    if t["cp"] > 1 and (t["cp"] != 2 or t["tp"] != 1 or t["pp"] != 1 or t["ep"] != 1):
        raise NotImplementedError("Torch context parallelism requires CP=2, TP=PP=EP=1")
    if t["ep"] > 1 and not m.get("num_layers"):
        raise ValueError("Expert parallelism requires a valid MoE model")
    dtype = _dtype(torch, precision)
    cfg = TransformerConfig(
        num_layers=m["num_layers"], hidden_size=m["hidden_size"],
        ffn_hidden_size=m["ffn_hidden_size"], num_attention_heads=m["num_attention_heads"],
        num_query_groups=m["num_query_groups"], tensor_model_parallel_size=t["tp"],
        pipeline_model_parallel_size=t["pp"], context_parallel_size=t["cp"], bf16=precision == "bf16",
        fp16=precision == "fp16", params_dtype=dtype, pipeline_dtype=dtype,
        normalization=m["normalization"], layernorm_epsilon=m["layernorm_epsilon"],
        add_bias_linear=m["add_bias_linear"],
        add_qkv_bias=p["special"]["add_qkv_bias"],
        gated_linear_unit=m["gated_linear_unit"],
        # Qwen, Llama and Mixtral are SwiGLU; Pangu uses ungated GELU.
        # A generic Megatron config defaults to GELU and would silently
        # implement the wrong FFN for every SwiGLU model.
        activation_func=(
            (_checkpoint_silu_activation if m["gated_linear_unit"]
             else _checkpoint_gelu_activation)
            if p["special"]["recompute_activation_function"]
            else (F.silu if m["gated_linear_unit"] else F.gelu)
        ),
        bias_activation_fusion=False,
        qk_layernorm=p["special"]["qk_layernorm"],
        recompute_granularity=(
            "full" if p["special"]["recompute_granularity_full"] else None
        ),
        recompute_method=(
            "uniform" if p["special"]["recompute_granularity_full"] else None
        ),
        recompute_num_layers=(
            1 if p["special"]["recompute_granularity_full"] else None
        ),
        num_moe_experts=moe["num_experts"] or None, moe_router_topk=moe["topk"],
        moe_ffn_hidden_size=moe["moe_intermediate_size"] if moe["num_experts"] else None,
        moe_shared_expert_intermediate_size=(
            moe["n_shared_experts"] * moe["moe_intermediate_size"]
            if moe["n_shared_experts"] else None
        ),
        moe_layer_freq=moe["layer_freq"],
        moe_router_pre_softmax=p["special"]["moe_router_pre_softmax"],
        moe_router_load_balancing_type=p["special"]["moe_router_load_balancing_type"],
        moe_aux_loss_coeff=p["special"]["moe_aux_loss_coeff"],
        moe_token_dispatcher_type="alltoall" if t["ep"] > 1 else "allgather",
    )
    layer_spec = get_gpt_layer_local_spec(
        cfg.num_moe_experts, False,
        qk_layernorm=bool(p["special"]["qk_layernorm"]),
        normalization=m["normalization"],
    )
    if t["cp"] == 2:
        from .context_parallel import ContextParallelSDPAAttention
        layer_spec.submodules.self_attention.submodules.core_attention = ContextParallelSDPAAttention
    model = GPTModel(
        config=cfg,
        transformer_layer_spec=layer_spec,
        vocab_size=m["vocab_size"], max_sequence_length=m["max_position_embeddings"],
        parallel_output=True,
        pre_process=parallel_state.is_pipeline_first_stage(),
        post_process=parallel_state.is_pipeline_last_stage(),
        share_embeddings_and_output_weights=False,
        position_embedding_type=p["special"]["position_embedding_type"],
        rotary_percent=float(p["special"].get("rotary_percent") or 1.0),
        rotary_base=int(p["special"]["rotary_base"] or 10000),
    ).to(device)
    if precision != "fp32":
        from megatron.core.transformer.module import Float16Module
        model = Float16Module(cfg, model)
    return model


def _write_csv(path, columns, records):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(records)


def _component_modules(model, framework):
    """Map actual first-layer native modules into the original 7-component taxonomy."""
    core = _identity(model)
    if framework == "megatron-core":
        # Float16Module may add a wrapper.
        if not hasattr(core, "decoder") and hasattr(core, "module"):
            core = core.module
        result = {}
        if hasattr(core, "embedding"):
            result["embedding_layer"] = core.embedding
        if hasattr(core, "output_layer"):
            result["output_layer"] = core.output_layer
        decoder = getattr(core, "decoder", None)
        layers = getattr(decoder, "layers", None)
        if layers:
            layer = layers[0]
            result["decoder_block"] = layer
            if hasattr(layer, "self_attention"):
                result["self_attention_block"] = layer.self_attention
            if hasattr(layer, "mlp"):
                result["ffn_block"] = layer.mlp
        return result
    backbone = getattr(core, "model", None)
    if backbone is None:
        backbone = getattr(core, "transformer", None)
    result = {}
    if backbone is None:
        return result
    embedding = getattr(backbone, "embed_tokens", None)
    if embedding is None:
        embedding = getattr(backbone, "wte", None)
    if embedding is not None:
        result["embedding_layer"] = embedding
    output_layer = core.get_output_embeddings() if hasattr(core, "get_output_embeddings") else None
    if output_layer is not None:
        result["output_layer"] = output_layer
    layers = getattr(backbone, "layers", None)
    if layers is None:
        layers = getattr(backbone, "h", None)
    if layers is not None and len(layers):
        layer = layers[0]
        result["decoder_block"] = layer
        for kind, choices in (
            ("self_attention_block", ("self_attn", "attn", "attention")),
            ("ffn_block", ("mlp", "feed_forward")),
            ("moe_ffn_block", ("block_sparse_moe", "mlp")),
        ):
            if kind == "moe_ffn_block" and not hasattr(layer, "block_sparse_moe"):
                continue
            for key in choices:
                module = getattr(layer, key, None)
                if module is not None:
                    result[kind] = module
                    break
        if core.config.model_type in ("deepseek_v3", "deepseek_v2"):
            result["mla_self_attention_block"] = result.pop("self_attention_block", None)
    return {name: module for name, module in result.items() if module is not None}


def _component_tensor(data):
    import torch
    if torch.is_tensor(data):
        return data
    if isinstance(data, (tuple, list)):
        for item in data:
            t = _component_tensor(item)
            if t is not None:
                return t
    if hasattr(data, "last_hidden_state"):
        return _component_tensor(data.last_hidden_state)
    return None


def _component_output_root(stage_output: Path) -> Path:
    # Default paper run uses original experiments/res. A custom smoke output
    # root uses a sibling res/ tree with the same internal directory schema.
    from .profile import EXPERIMENTS_ROOT
    output_root = stage_output.parents[2]
    if output_root.resolve() == (EXPERIMENTS_ROOT / "fullnet" / "output").resolve():
        return EXPERIMENTS_ROOT / "res" / "component_level"
    # A custom one-command campaign has a single Ascend-like public tree:
    # output/ and records/. Keep RQ1/RQ2 companion metrics in records/res/
    # rather than silently creating a third top-level res/ directory.
    return output_root.parent / "records" / "res" / "component_level"


def _primary_tensor_path(stage_output, component, step, profile):
    """Locate the component tensor written to the output tree, if any."""
    from .stage_artifacts import COMPONENT_IDS
    import re as _re
    component_id = COMPONENT_IDS.get(component)
    safe = _re.sub(r"[^A-Za-z0-9_.=-]", "_", component)
    if not stage_output.is_dir():
        return None
    matches = sorted(stage_output.glob("*_c%s_%s_forward_output.pt" %
                                      (component_id if component_id is not None else "none", safe)))
    return matches[0] if matches else None


def _relink_records_tensors(stage_output, *, profile):
    """Replace records-side component tensors with links to the output copies."""
    from .stage_artifacts import COMPONENT_IDS
    import re as _re
    base = _component_output_root(stage_output)
    for component, component_id in COMPONENT_IDS.items():
        safe = _re.sub(r"[^A-Za-z0-9_.=-]", "_", component)
        sources = sorted(stage_output.glob(
            "*_c%s_%s_forward_output.pt" % (component_id, safe)))
        if not sources:
            continue
        source = sources[0]
        target = (base / "rq1_diff" / component / profile["model_name"]
                  / profile["variant_name"]
                  / ("iter_000_%s_output.pt" % profile["framework"]))
        if not target.exists():
            continue
        try:
            if os.path.samefile(source, target):
                continue
            target.unlink()
            os.link(source, target)
        except OSError:
            # A copy already exists (or linking is unsupported); keep it.
            continue


def _save_component_trace(samples, *, stage_output, stage_records, phase, step, profile):
    import torch
    base = _component_output_root(stage_output)
    metrics = []
    for name, data in sorted(samples.items()):
        path = base / "rq1_diff" / name / profile["model_name"] / profile["variant_name"]
        baseline_file = path / ("iter_%03d_%s_output.pt" % (step, profile["framework"]))
        if phase == "baseline":
            path.mkdir(parents=True, exist_ok=True)
            # The same tensor is already written under output/ by
            # stage_artifacts. Link it instead of storing a second physical copy:
            # the records tree keeps the Ascend directory contract without
            # doubling the campaign's disk footprint.
            source = _primary_tensor_path(stage_output, name, step, profile)
            if source is not None and source.exists():
                try:
                    if baseline_file.exists():
                        baseline_file.unlink()
                    os.link(source, baseline_file)
                except OSError:
                    torch.save(data, baseline_file)
            else:
                torch.save(data, baseline_file)
        else:
            rq2 = base / "rq2_meta" / name / ("sigma_%s" % profile["perturb_eps"]) / profile["model_name"] / profile["variant_name"]
            rq2.mkdir(parents=True, exist_ok=True)
            perturbed_file = rq2 / ("iter_%03d_%s_perturbed.pt" % (step, profile["framework"]))
            torch.save(data, perturbed_file)
            if baseline_file.exists():
                bl = torch.load(baseline_file, map_location="cpu", weights_only=True)
                if bl.shape == data.shape:
                    diff = (data.float() - bl.float()).abs()
                    baseline_rq2 = rq2 / ("iter_%03d_%s_baseline.pt" % (step, profile["framework"]))
                    if not baseline_rq2.exists():
                        try:
                            # Module-level ``os`` is already imported; a local
                            # import here shadowed it for the whole function.
                            os.link(baseline_file, baseline_rq2)
                        except OSError:
                            import shutil
                            shutil.copy2(baseline_file, baseline_rq2)
                    metrics.append({
                        "component": name, "step": step,
                        "max_abs_diff": float(diff.max().item()),
                        "mean_abs_diff": float(diff.mean().item()),
                    })
    if metrics:
        cols = ("component", "step", "max_abs_diff", "mean_abs_diff")
        _write_csv(stage_records / ("component_metrics_step_%03d.csv" % step), cols, metrics)
    return {"components": sorted(samples), "component_metrics_count": len(metrics)}


def _pipeline_forward_backward(model, tokens, labels, pos, mask, p, *, device):
    """Two-stage Megatron pipeline schedule with explicit gradient transport.

    Stage zero retains the forward graph; last stage receives detached
    activations requiring gradients. It sends their VJP back to stage zero.
    Each rank updates only its local layers in the surrounding optimizer step.
    """
    import torch
    import torch.distributed as dist
    from megatron.core import parallel_state

    if p["parallel"]["pp"] != 2 or p["parallel"]["tp"] != 1 or p["parallel"]["cp"] != 1 or p["parallel"]["ep"] != 1:
        raise NotImplementedError("the two-stage manual schedule requires TP=CP=EP=1")
    if parallel_state.is_pipeline_first_stage():
        activation = model(input_ids=tokens, position_ids=pos, attention_mask=mask)
        if not torch.is_tensor(activation) or not activation.requires_grad:
            raise RuntimeError("Megatron first pipeline stage did not return differentiable activations")
        dist.send(activation.detach().contiguous(), dst=parallel_state.get_pipeline_model_parallel_next_rank())
        gradient = torch.empty_like(activation)
        dist.recv(gradient, src=parallel_state.get_pipeline_model_parallel_next_rank())
        activation.backward(gradient)
        loss_value = torch.zeros(1, device=device, dtype=torch.float32)
    else:
        shape = (p["model"]["seq_length"], p["training"]["micro_batch_size"], p["model"]["hidden_size"])
        dtype = _dtype(torch, p["training"]["precision"])
        activation = torch.empty(shape, device=device, dtype=dtype)
        dist.recv(activation, src=parallel_state.get_pipeline_model_parallel_prev_rank())
        activation.requires_grad_()
        model.set_input_tensor(activation)
        values = model(input_ids=None, position_ids=pos, attention_mask=mask, labels=labels)
        loss = values.float().mean()
        loss.backward()
        if activation.grad is None:
            raise RuntimeError("Megatron pipeline did not propagate gradient to input tensor")
        dist.send(activation.grad.detach().contiguous(), dst=parallel_state.get_pipeline_model_parallel_prev_rank())
        loss_value = loss.detach().float().view(1)
    dist.broadcast(loss_value, src=parallel_state.get_pipeline_model_parallel_last_rank(),
                   group=parallel_state.get_pipeline_model_parallel_group())
    return loss_value


def _run_stage_once(*_args, **_kwargs):
    """Marker used to detect an illegal second ``train`` call in one process."""


def train(p, phase: str, stage_output: Path, stage_records: Path, shared_path: Path) -> dict:
    import torch
    import torch.distributed as dist

    if not torch.cuda.is_available():
        raise RuntimeError("NVIDIA CUDA device required; GPU fallback to CPU is forbidden")
    if getattr(_run_stage_once, "called", False):
        # ``train`` tears the process group down before returning, so a second
        # call in the same interpreter would hang on a dead group. The scheduler
        # launches exactly one stage per process; fail loudly if that contract
        # is broken instead of deadlocking.
        raise RuntimeError(
            "train() may run only once per process; launch each stage in its "
            "own process (a previous call already tore down the process group)."
        )
    _run_stage_once.called = True
    framework = p["framework"]
    rank, local_rank, world_size = _distributed_env()
    if local_rank >= torch.cuda.device_count():
        raise RuntimeError("CUDA local_rank out of range")
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    if world_size != p["parallel"]["world_size"]:
        raise RuntimeError("requested topology %s but WORLD_SIZE=%d" % (p["parallel"], world_size))

    # Preserve precisely the same untrained initialization for the same
    # framework/shape/seed when comparing baseline against perturbed.
    torch.manual_seed(p["seed"])
    torch.cuda.manual_seed_all(p["seed"])
    torch.backends.cudnn.deterministic = True
    # Shared-weight synchronisation below needs a live process group, and the
    # non-Megatron multi-device paths need it anyway, so establish it before any
    # rank reads or writes the ancestor checkpoint.
    if framework != "megatron-core" and world_size > 1 and not dist.is_initialized():
        dist.init_process_group("nccl")
    if framework == "megatron-core":
        model = _prepare_megatron(p, device, p["training"]["precision"])
    else:
        from .model_factory import build_hf_model
        model = build_hf_model(p)
        # Move to the device before any sharded state is materialised: ZeRO-3's
        # consolidated gather runs collectives over GPU parameters and blocks
        # forever if the module is still on CPU.
        model = model.to(device)
    model.train()
    initial_state_alignment = "seed-identical"

    def _materialize_state() -> dict:
        """Collect a full, non-sharded state dict regardless of the topology.

        Under FSDP/DTensor/Megatron/ZeRO-3 sharding a plain ``state_dict()``
        returns this rank's *local* shard - or, for ZeRO-3, blocks forever
        because the gather is collective. Writing a local shard out would
        silently install one rank's slice as if it were the whole model, so
        each sharded backend needs its own gather API here.
        """
        from torch.distributed.tensor import DTensor
        try:
            from torch.distributed.fsdp import FullyShardedDataParallel as _FSDP
        except Exception:  # pragma: no cover - older/newer torch layouts
            _FSDP = None
        if framework == "deepspeed" and hasattr(model, "zero_optimization_stage"):
            # ZeRO-3 parameters are partitioned; the consolidated state must be
            # requested through DeepSpeed, which runs the required collectives
            # on every rank. ``state_dict()`` blocks forever under ZeRO-3.
            if model.zero_optimization_stage() >= 3:
                return {
                    key: value.detach().cpu().clone() if torch.is_tensor(value) else value
                    for key, value in model._zero3_consolidated_16bit_state_dict().items()
                }
            inner = getattr(model, "module", model)
            return {key: (value.detach().cpu().clone() if torch.is_tensor(value) else value)
                    for key, value in inner.state_dict().items()}
        target = model
        # Megatron wraps the model; its state lives on .module.
        if hasattr(target, "module") and not hasattr(target, "config"):
            target = target.module
        if _FSDP is not None and isinstance(target, _FSDP):
            from torch.distributed.fsdp import StateDictType, FullStateDictConfig
            cfg = FullStateDictConfig(offload_to_cpu=True, rank0_only=True)
            with _FSDP.state_dict_type(target, StateDictType.FULL_STATE_DICT, cfg):
                return target.state_dict()
        raw = target.state_dict()
        out = {}
        for key, value in raw.items():
            if isinstance(value, DTensor):
                out[key] = value.full_tensor().detach().cpu()
            elif torch.is_tensor(value):
                out[key] = value.detach().cpu().clone()
            else:
                out[key] = value
        return out

    def _load_state(state: dict) -> bool:
        """Load a full state dict back into a possibly-sharded model."""
        from torch.distributed.tensor import DTensor
        if framework == "deepspeed" and hasattr(model, "zero_optimization_stage"):
            # Load through the engine so ZeRO-3 re-partitions the full tensors;
            # touching module parameters directly would bypass its partitioning.
            try:
                if model.zero_optimization_stage() >= 3:
                    model.load_state_dict(state, strict=True)
                else:
                    getattr(model, "module", model).load_state_dict(state, strict=True)
                return True
            except (RuntimeError, KeyError):
                return False
        target = model
        if hasattr(target, "module") and not hasattr(target, "config"):
            target = target.module
        # A sharded model cannot accept full tensors directly, and its
        # ``state_dict()`` keys do not line up with the parameter names used by
        # the full checkpoint. Read the DTensor parameters directly instead.
        current = dict(target.named_parameters())
        if any(isinstance(v, DTensor) for v in current.values()):
            from torch.distributed.tensor import Shard, Replicate
            with torch.no_grad():
                copied = 0
                for key, tensor in current.items():
                    full = state.get(key)
                    if full is None:
                        # Buffers and framework-internal tensors are absent from
                        # the shared checkpoint; skip rather than aborting the
                        # whole load.
                        continue
                    copied += 1
                    if not isinstance(tensor, DTensor):
                        tensor.copy_(full.to(tensor.device))
                        continue
                    local = tensor.to_local()
                    placement = tensor.placements[0]
                    if isinstance(placement, Replicate):
                        local.copy_(full.to(local.device, local.dtype))
                    elif isinstance(placement, Shard):
                        # Take this rank's slice of the full tensor. Slicing
                        # locally avoids a collective, which is what made the
                        # previous from_full_tensor call hang. The relevant index
                        # is the rank's position on the *tensor-parallel* axis;
                        # get_local_rank() reports the data-parallel coordinate of
                        # a multi-dimensional mesh and would pick the wrong slice.
                        dim = placement.dim
                        mesh = tensor.device_mesh
                        names = getattr(mesh, "mesh_dim_names", None) or ()
                        if "tp" in names:
                            rank_in_group = int(mesh.get_local_rank(mesh_dim=names.index("tp")))
                        else:
                            rank_in_group = int(mesh.get_local_rank())
                        size = mesh.size()
                        chunk = full.shape[dim] // size
                        index = [slice(None)] * full.dim()
                        index[dim] = slice(rank_in_group * chunk, (rank_in_group + 1) * chunk)
                        local.copy_(full[tuple(index)].to(local.device, local.dtype))
                    else:
                        return False
            return copied > 0
        target.load_state_dict(state, strict=True)
        return True

    # For the ancestor, share the native model initialization only within
    # the same stack; different frameworks have different state_dict keys.
    if p["variant_name"] == "ancestor" and phase == "baseline":
        # Sharded backends need a *collective* gather (ZeRO-3's consolidated
        # state dict, or DTensor full_tensor). Every rank must therefore take
        # part even though only rank 0 writes the file - calling it on rank 0
        # alone deadlocks the collectives.
        if framework == "deepspeed" and hasattr(model, "zero_optimization_stage") \
                and model.zero_optimization_stage() >= 3:
            gathered = _materialize_state()
            if rank == 0:
                shared_path.parent.mkdir(parents=True, exist_ok=True)
                staging = shared_path.with_suffix(shared_path.suffix + ".tmp")
                torch.save(gathered, staging)
                os.replace(staging, shared_path)
        elif rank == 0:
            shared_path.parent.mkdir(parents=True, exist_ok=True)
            # Write to a temporary path and rename, so a rank that reaches the
            # load below can never observe a half-written checkpoint.
            staging = shared_path.with_suffix(shared_path.suffix + ".tmp")
            torch.save(_materialize_state(), staging)
            os.replace(staging, shared_path)
    # Every rank must observe the completed write before any of them loads it.
    if dist.is_initialized():
        dist.barrier()
    # All ranks evaluate the same branch so no rank skips a collective that
    # another rank performs; only rank 0 actually holds the saved file.
    is_ancestor_baseline = (p["variant_name"] == "ancestor" and phase == "baseline")
    if not is_ancestor_baseline and shared_path.exists():
        state = torch.load(shared_path, map_location="cpu", weights_only=True)
        try:
            if _load_state(state):
                initial_state_alignment = "shared-ancestor"
            else:
                initial_state_alignment = "seed-initialized-structure-changed"
        except (RuntimeError, KeyError):
            initial_state_alignment = "seed-initialized-structure-changed"
    else:
        initial_state_alignment = "seed-initialized-no-shared-weight"
    if p["variant_name"] != "ancestor" and not shared_path.exists():
        raise RuntimeError("missing ancestor native weight; first run ancestor for " + framework)

    training = p["training"]
    def make_optimizer(trainable):
        return torch.optim.AdamW(
            trainable.parameters(),
            lr=training["learning_rate"],
            weight_decay=training["weight_decay"],
            betas=(training["adam_beta1"], training["adam_beta2"]),
            eps=training["adam_eps"],
        )

    parallel = p["parallel"]
    use_tp = parallel["tp"] > 1 and framework != "megatron-core"
    use_fsdp = parallel.get("fsdp") and framework != "megatron-core"
    tp_module = None

    if framework == "pytorch-native":
        model = model.to(device)
        if world_size > 1 and not dist.is_initialized():
            dist.init_process_group("nccl")
        if use_tp:
            # Real tensor sharding: different arithmetic, not FSDP.
            from . import tensor_parallel
            model = tensor_parallel.shard(
                model, p["family"], parallel["tp"],
                has_moe=bool(p["moe"]["num_experts"]),
            )
            tp_module = tensor_parallel
            # DP replicas must start from identical weights; only rank 0 of each
            # TP group owns the authoritative initialisation.
            tp_module.broadcast_parameters(model)
            optimizer = make_optimizer(model)
        elif use_fsdp:
            from torch.distributed.fsdp import fully_shard
            model = fully_shard(model)
            optimizer = make_optimizer(model)
        else:
            if world_size > 1:
                from torch.nn.parallel import DistributedDataParallel
                # A MoE router leaves the experts that received no token in this
                # batch without gradients. ``find_unused_parameters`` is the
                # obvious answer but it walks the graph after the fact and then
                # sees a routed expert reached from more than one branch,
                # raising "mark a variable ready only once". Declaring the graph
                # static is the supported configuration for a fixed-shape MoE
                # block and handles unused experts correctly.
                model = DistributedDataParallel(
                    model, device_ids=[local_rank], output_device=local_rank,
                )
                model._set_static_graph()
            optimizer = make_optimizer(model)
        if tp_module is not None:
            def _tp_backward(loss):
                loss.backward()
            def _tp_step():
                tp_module.allreduce_grads(model)
                tp_module.step(model, optimizer)
            backward, optimizer_step = _tp_backward, _tp_step
        elif p["training"]["precision"] == "fp16":
            scaler = torch.amp.GradScaler("cuda")
            backward = lambda loss: scaler.scale(loss).backward()
            def optimizer_step():
                scaler.step(optimizer)
                scaler.update()
        else:
            backward, optimizer_step = lambda loss: loss.backward(), optimizer.step
    elif framework == "deepspeed":
        # DeepSpeed otherwise attempts mpi4py discovery for single-GPU jobs.
        # A complete explicit single-node rank environment is sufficient.
        # MASTER_PORT must be the port this run actually launched with, so an
        # inherited value wins over the fallback.
        os.environ.setdefault("RANK", str(rank))
        os.environ.setdefault("LOCAL_RANK", str(local_rank))
        os.environ.setdefault("WORLD_SIZE", str(world_size))
        os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
        os.environ.setdefault("MASTER_PORT", "29637")
        # ZeRO-3 needs an initialised process group for its parameter gather and
        # reduce-scatter; relying on deepspeed.initialize to create one hangs.
        if world_size > 1 and not dist.is_initialized():
            dist.init_process_group("nccl")
        import deepspeed
        model = model.to(device)
        ds = {
            "train_micro_batch_size_per_gpu": p["training"]["micro_batch_size"],
            "gradient_accumulation_steps": 1,
            # ZeRO-3 shards parameters, gradients and optimizer state exactly
            # like FSDP; ZeRO-1 would leave parameters replicated.
            "zero_optimization": {"stage": 3 if use_fsdp else 1},
            "steps_per_print": 10,
            "bf16": {"enabled": p["training"]["precision"] == "bf16"},
            "fp16": {"enabled": p["training"]["precision"] == "fp16"},
        }
        if use_tp:
            # DeepSpeed AutoTP performs the tensor sharding itself.
            ds["tensor_parallel"] = {"autotp_size": parallel["tp"]}
            # AutoTP requires a torch Adam implementation in this build; the
            # fused CUDA op needs ninja at import time. Every AdamW setting must
            # be forwarded explicitly, or the TP arm would silently train with
            # different optimizer semantics than its FSDP control.
            ds["optimizer"] = {
                "type": "Adam",
                "params": {
                    "lr": training["learning_rate"],
                    "weight_decay": training["weight_decay"],
                    "betas": [training["adam_beta1"], training["adam_beta2"]],
                    "eps": training["adam_eps"],
                    "torch_adam": True,
                },
            }
            model, optimizer, _, _ = deepspeed.initialize(model=model, config=ds)
        else:
            optimizer = make_optimizer(model)
            model, optimizer, _, _ = deepspeed.initialize(
                model=model, model_parameters=model.parameters(),
                optimizer=optimizer, config=ds,
            )
        backward, optimizer_step = model.backward, model.step
    elif framework == "transformers-accelerate":
        from accelerate import Accelerator
        # Accelerate needs a live process group; it does not create one when
        # only torchrun env vars are present.
        if world_size > 1 and not dist.is_initialized():
            dist.init_process_group("nccl")
        model = model.to(device)
        if use_tp:
            # Accelerate has no tensor-parallel primitive: it only forwards a
            # DeepSpeed autotp_size. The sharding therefore comes from torch
            # DTensor, but Accelerate still owns the training loop, autocast
            # and (for the remaining devices) FSDP wrapping.
            from . import tensor_parallel
            model = tensor_parallel.shard(
                model, p["family"], parallel["tp"],
                has_moe=bool(p["moe"]["num_experts"]),
            )
            tp_module = tensor_parallel
            tp_module.broadcast_parameters(model)
        accelerator = Accelerator(
            mixed_precision="no" if p["training"]["precision"] == "fp32"
            else p["training"]["precision"],
        )
        optimizer = make_optimizer(model)
        if use_tp:
            # Wrapping a DTensor model in Accelerate's FSDP would shard it
            # twice; keep the DTensor shards and let Accelerate drive the loop.
            backward = accelerator.backward
            def _tp_step():
                tp_module.allreduce_grads(model)
                tp_module.step(model, optimizer)
            optimizer_step = _tp_step
        else:
            # Ordinary configurations must genuinely use fully sharded data
            # parallelism, not plain DDP. Accelerate only enters its FSDP path
            # when an FSDP plugin is supplied, so build one explicitly.
            from accelerate import Accelerator, FullyShardedDataParallelPlugin
            if use_fsdp:
                fsdp_plugin = FullyShardedDataParallelPlugin(
                    fsdp_version=2,
                    sharding_strategy="FULL_SHARD",
                    auto_wrap_policy="transformer_based_wrap",
                    use_orig_params=True,
                    # FSDP2 rejects the None default.
                    reshard_after_forward=True,
                )
            else:
                fsdp_plugin = None
            if fsdp_plugin is not None:
                accelerator = Accelerator(
                    mixed_precision="no" if p["training"]["precision"] == "fp32"
                    else p["training"]["precision"],
                    fsdp_plugin=fsdp_plugin,
                )
            else:
                accelerator = Accelerator(
                    mixed_precision="no" if p["training"]["precision"] == "fp32"
                    else p["training"]["precision"],
                )
            optimizer = make_optimizer(model)
            model, optimizer = accelerator.prepare(model, optimizer)
            # Accelerate wraps DDP internally and offers no hook for the MoE
            # graph configuration, so declare the fixed graph on the wrapper it
            # produced. Without this a routed expert reached from two branches
            # trips DDP's "mark a variable ready only once" check.
            if world_size > 1 and hasattr(model, "_set_static_graph"):
                model._set_static_graph()
            backward, optimizer_step = accelerator.backward, optimizer.step
            device = accelerator.device
    elif framework == "megatron-core":
        # A plain torch optimizer over Megatron parameters replicates the whole
        # optimizer state on every DP rank, which is *not* the sharded data
        # parallelism this stack advertises. Use Megatron's own DDP wrapper and
        # distributed optimizer so parameter/gradient/optimizer state are
        # really sharded across the data-parallel group.
        from megatron.core.distributed import (DistributedDataParallel as MegatronDDP,
                                               DistributedDataParallelConfig)
        from megatron.core.optimizer import OptimizerConfig, get_megatron_optimizer
        ddp_config = DistributedDataParallelConfig(
            use_distributed_optimizer=parallel["dp"] > 1,
            grad_reduce_in_fp32=bool(p["training"]["precision"] == "fp32"),
        )
        model.ddp_config = ddp_config
        model = MegatronDDP(model.config, ddp_config, model)
        precision_name = p["training"]["precision"]
        optimizer = get_megatron_optimizer(
            OptimizerConfig(
                optimizer="adam",
                lr=training["learning_rate"],
                weight_decay=training["weight_decay"],
                adam_beta1=training["adam_beta1"],
                adam_beta2=training["adam_beta2"],
                adam_eps=training["adam_eps"],
                use_distributed_optimizer=parallel["dp"] > 1,
                bf16=precision_name == "bf16",
                fp16=precision_name == "fp16",
                params_dtype=_dtype(torch, precision_name),
            ),
            [model],
        )
        backward, optimizer_step = lambda loss: loss.backward(), optimizer.step
    else:
        raise ValueError("unsupported framework " + framework)


    if p["variant_name"] == "runtime_recompute_granularity_full" and framework != "megatron-core":
        base = _identity(model)
        if not hasattr(base, "gradient_checkpointing_enable"):
            raise RuntimeError("model does not support gradient checkpointing")
        base.gradient_checkpointing_enable()
    if p["variant_name"] == "runtime_flash_attn_on":
        if framework == "megatron-core":
            raise RuntimeError("Megatron flash-attention variant needs its own native spec")
        # SDPA's flash kernel can be forced only when the selected dtype and
        # hardware support it. A requested flag is not evidence of use.
        if p["training"]["precision"] == "fp32":
            raise RuntimeError("flash-attention execution needs fp16 or bf16 in this binding")
        # Pin the CUDA flash backend for every attention call instead of merely
        # asserting that it would be allowed. The context is entered around the
        # forward pass below so it covers the real kernel dispatch.
        from torch.nn.attention import sdpa_kernel, SDPBackend

        def _flash_context():
            return sdpa_kernel([SDPBackend.FLASH_ATTENTION])
        attention_context = _flash_context
    else:
        attention_context = None
    if p["variant_name"] == "runtime_softmax_fp32_on":
        # Attention-softmax-in-fp32 has no config surface in HF, so it has to be
        # a real numerical change: wrap F.scaled_dot_product_attention so the
        # softmax itself is evaluated in float32 and cast back afterwards.
        import torch.nn.functional as _F
        prior_sdpa = _F.scaled_dot_product_attention

        def _fp32_softmax_sdpa(query, key, value, *args, **kwargs):
            scale = 1.0 / (query.shape[-1] ** 0.5)
            scores = torch.matmul(query.float(), key.float().transpose(-2, -1)) * scale
            mask = kwargs.get("attn_mask")
            if len(args) >= 1 and args[0] is not None:
                mask = args[0]
            if mask is not None:
                scores = scores + mask.float()
            if kwargs.get("is_causal") or (len(args) >= 2 and args[1]):
                length = scores.shape[-1]
                causal = torch.ones(length, length, dtype=torch.bool, device=scores.device).triu(1)
                scores = scores.masked_fill(causal, float("-inf"))
            weights = torch.softmax(scores, dim=-1).to(value.dtype)
            return torch.matmul(weights, value)

        _F.scaled_dot_product_attention = _fp32_softmax_sdpa
        attention_softmax_patch = prior_sdpa
    else:
        attention_softmax_patch = None

    eps = float(p["perturb_eps"]) if phase == "perturb" else 0.0
    component_samples = {}
    component_hooks = []
    if p.get("trace_components") and rank == 0:
        for component_name, component_module in _component_modules(model, framework).items():
            def _capture(_module, _args, outputs, *, name=component_name):
                if name in component_samples:
                    return
                tensor = _component_tensor(outputs)
                if tensor is not None:
                    component_samples[name] = tensor.detach().float().cpu().clone()
            component_hooks.append(component_module.register_forward_hook(_capture))
    records = []
    sampled = None
    perturb_site = "HF input embedding activations"
    hook = None
    if framework == "megatron-core" and eps:
        # Megatron's native GPTModel does not accept inputs_embeds. Inject
        # at its first embedding output and record the distinct insertion site.
        perturb_site = "Megatron word embedding output"
        model_core = model.module if hasattr(model, "module") else model
        if getattr(model_core, "embedding", None) is not None:
            # With pipeline parallelism only the first stage owns embeddings.
            # Its perturbed activation is transmitted to the last stage.
            hook = model_core.embedding.register_forward_hook(lambda _m, _a, out: out + eps)
    torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    m = p["model"]
    component_trace_index = []
    native_component_samples = []
    for step in range(p["steps"]):
        component_samples.clear()
        generator = torch.Generator(device=device)
        # Data-parallel replicas must see different batches, while every rank
        # inside one tensor-parallel group must see the *same* batch: TP ranks
        # cooperate on a single forward pass, so divergent tokens would make the
        # group compute a different example on each shard. Derive the sample id
        # from the DP coordinate, never from the global rank.
        if framework == "megatron-core":
            from megatron.core import parallel_state
            sample_rank = parallel_state.get_data_parallel_rank()
        elif parallel.get("mode") == "tensor" or parallel.get("tp", 1) > 1:
            tp = max(1, int(parallel.get("tp", 1)))
            sample_rank = rank // tp
        else:
            sample_rank = rank
        generator.manual_seed(p["seed"] + step * 997 + sample_rank)
        tokens = torch.randint(2, m["vocab_size"], (p["training"]["micro_batch_size"], m["seq_length"]), generator=generator, device=device)
        if framework == "megatron-core" and p["parallel"]["cp"] > 1:
            from .context_parallel import local_positions
            indices = local_positions(
                m["seq_length"] // p["parallel"]["cp"],
                parallel_state.get_context_parallel_rank(),
                p["parallel"]["cp"], device,
            )
            # All CP ranks generated the same global token array; scatter
            # to symmetric Megatron context shards in the original order.
            tokens = tokens.index_select(1, indices)
        labels = tokens.detach().clone()
        optimizer.zero_grad(set_to_none=True)
        t0 = time.perf_counter()
        if framework == "megatron-core":
            if p["parallel"]["cp"] > 1:
                position_ids = indices.unsqueeze(0).expand(tokens.size(0), -1)
            else:
                position_ids = torch.arange(m["seq_length"], device=device).unsqueeze(0).expand(tokens.size(0), -1)
            attention_mask = torch.triu(torch.ones((1, 1, m["seq_length"], m["seq_length"]), device=device, dtype=torch.bool), diagonal=1)
            if p["parallel"]["pp"] == 2:
                loss = _pipeline_forward_backward(model, tokens, labels, position_ids, attention_mask, p, device=device)
                probe = loss.detach().float().reshape(1)
            else:
                outputs = model(input_ids=tokens, position_ids=position_ids, attention_mask=attention_mask, labels=labels)
                loss = outputs.float().mean()
                probe = loss.detach().float().reshape(1)
        else:
            from contextlib import nullcontext
            inner = _identity(model)
            if framework == "deepspeed":
                inner = model.module
            precision = p["training"]["precision"]
            native_amp = framework == "pytorch-native" and precision in ("fp16", "bf16")
            context = torch.autocast("cuda", dtype=_dtype(torch, precision)) if native_amp else nullcontext()
            attention_ctx = attention_context() if attention_context else nullcontext()
            with context, attention_ctx:
                if eps:
                    from torch.distributed.tensor import DTensor
                    # Under FSDP/DTensor the embedding output is a DTensor; the
                    # perturbation must be applied in the same space, otherwise
                    # adding a plain scalar-bearing Tensor to it raises
                    # "mixed torch.Tensor and DTensor". ``to_local`` would lose
                    # the shard, so add on the DTensor itself.
                    embedding = inner.get_input_embeddings()
                    weight = getattr(embedding, "weight", None)
                    if isinstance(weight, DTensor):
                        # An FSDP-sharded embedding weight is a DTensor and
                        # ``aten.embedding`` refuses a plain index Tensor, but
                        # handing a DTensor to the HF block then breaks its own
                        # scalar resealing. Gather the weight for this lookup and
                        # pass the block a plain local embedding: FSDP re-shards
                        # it for the backward pass.
                        from torch.distributed.tensor import Replicate
                        index = DTensor.from_local(
                            tokens, device_mesh=weight.device_mesh,
                            placements=(Replicate(),),
                        )
                        embeds = embedding(index).to_local() + eps
                    else:
                        embeds = embedding(tokens) + eps
                    outputs = model(inputs_embeds=embeds, labels=labels, use_cache=False)
                else:
                    outputs = model(input_ids=tokens, labels=labels, use_cache=False)
                # Custom native graphs return a mapping so DeepSpeed ZeRO-3 can
                # locate its hook tensors; HF models return an object with
                # attributes. Accept both.
                loss = outputs["loss"] if isinstance(outputs, dict) else outputs.loss
            logits = outputs["logits"] if isinstance(outputs, dict) else outputs.logits
            # Under tensor parallelism logits can be a DTensor. Reshaping one
            # triggers its collective layout conversion, which deadlocks a
            # sharded run, so take the local shard first.
            from torch.distributed.tensor import DTensor as _DT
            logits_local = logits.to_local() if isinstance(logits, _DT) else logits
            # Detach from any DTensor bookkeeping before slicing: the slice is
            # only a diagnostic probe and must not participate in a collective.
            probe = logits_local.detach().float().reshape(-1)[:64].clone()
        if not (framework == "megatron-core" and p["parallel"]["pp"] == 2):
            backward(loss)
        if framework == "megatron-core" and (p["parallel"]["dp"] > 1 or p["parallel"]["cp"] > 1):
            from megatron.core import parallel_state
            for group in (
                [parallel_state.get_data_parallel_group()] if p["parallel"]["dp"] > 1 else []
            ) + (
                [parallel_state.get_context_parallel_group()] if p["parallel"]["cp"] > 1 else []
            ):
                size = dist.get_world_size(group)
                for weight in model.parameters():
                    if weight.grad is not None:
                        dist.all_reduce(weight.grad, op=dist.ReduceOp.SUM, group=group)
                        weight.grad.div_(size)
        # The CP gradients have already been averaged across both ranks.
        # Report the global mean loss too, rather than rank zero's local
        # token-chunk loss, so the numerical metric has the same denominator
        # as the accumulated update.
        loss_metric = loss.detach().float().clone()
        if framework == "megatron-core" and p["parallel"]["cp"] > 1:
            cp_group = parallel_state.get_context_parallel_group()
            dist.all_reduce(loss_metric, op=dist.ReduceOp.SUM, group=cp_group)
            loss_metric.div_(dist.get_world_size(cp_group))
        grad = next((q.grad for q in model.parameters() if q.grad is not None), None)
        if grad is None:
            grad_max = None
        else:
            # A DTensor gradient's reductions are collective; localise it first
            # so this metric cannot desynchronise a tensor-parallel group.
            from torch.distributed.tensor import DTensor as _DTG
            grad_local = grad.to_local() if isinstance(grad, _DTG) else grad
            grad_max = float(grad_local.detach().abs().max().item())
        optimizer_step()
        torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - t0
        if rank == 0:
            if p.get("trace_components"):
                # Step 0 keeps the full component tensors so RQ1/RQ2 diffs can be
                # computed; later steps only record lightweight metrics. Saving
                # every component again on every step multiplied both the output
                # and records trees by the step count for no analytical gain.
                if step == 0:
                    component_trace_index.append(_save_component_trace(
                        component_samples, stage_output=stage_output, stage_records=stage_records,
                        phase=phase, step=step, profile=p
                    ))
                    native_component_samples.append({
                        "step": step,
                        "tensors": {key: value.detach().cpu().clone()
                                    for key, value in component_samples.items()},
                    })
                else:
                    component_trace_index.append({
                        "step": step,
                        "components": sorted(component_samples),
                        "component_metrics_count": 0,
                        "tensors_saved": False,
                    })
            records.append({
                "step": step, "loss": float(loss_metric.item() if not hasattr(loss_metric, "to_local") else loss_metric.to_local().item()),
                "grad_max": grad_max, "elapsed_seconds": round(elapsed, 6),
                "peak_gpu_memory_bytes": int(torch.cuda.max_memory_allocated(device)),
            })
            if sampled is None:
                sampled = probe.cpu()
            print("FRAMEDIFF_STEP framework=%s phase=%s step=%d loss=%.8f duration=%.3f" %
                  (framework, phase, step, records[-1]["loss"], elapsed), flush=True)
    if hook:
        hook.remove()
    for component_hook in component_hooks:
        component_hook.remove()
    if attention_softmax_patch is not None:
        # Restore the stock dispatch so the patch cannot leak into another
        # stage in the same worker process.
        import torch.nn.functional as _F
        _F.scaled_dot_product_attention = attention_softmax_patch
    total = time.perf_counter() - start
    if rank == 0:
        from .stage_artifacts import write_stage_artifacts
        write_stage_artifacts(
            output=stage_output, records=stage_records, sampled=sampled,
            steps=records, framework=framework, phase=phase,
            total_seconds=total, initialization=initial_state_alignment,
            perturb_site=perturb_site if eps else "none",
            components=native_component_samples,
        )
        if p.get("trace_components"):
            # The output-tree tensors only exist now, so replace the records-side
            # copies with hard links. Both directory contracts survive while the
            # campaign stores each component tensor exactly once.
            _relink_records_tensors(stage_output, profile=p)
        # Persist the *actual* runtime versions and hardware used by each
        # training stage, not simply the intended framework's package names.
        import importlib.metadata
        import platform
        import sys

        package_names = {
            "pytorch-native": (),
            "deepspeed": ("deepspeed",),
            "megatron-core": ("megatron-core",),
            "transformers-accelerate": ("transformers", "accelerate"),
        }[framework]
        packages = {}
        for package in package_names:
            try:
                packages[package] = importlib.metadata.version(package)
            except importlib.metadata.PackageNotFoundError:
                packages[package] = "unknown"
        props = torch.cuda.get_device_properties(local_rank)
        environment = {
            "python": sys.version,
            "platform": platform.platform(),
            "pytorch": torch.__version__,
            "cuda_runtime": torch.version.cuda,
            "gpu_name": props.name,
            "gpu_memory_bytes": props.total_memory,
            "gpu_capability": list(torch.cuda.get_device_capability(local_rank)),
            "framework_packages": packages,
            "world_size": world_size,
            "rank_zero_local_device": local_rank,
            "code_sha256": p["implementation_sha256"],
            "source_sha256": p["source_sha256"],
            "training_phase": phase,
            "scale": p["scale"],
            "parallel": p["parallel"],
            "seed": p["seed"],
        }
        (stage_records / "runtime_environment.json").write_text(
            json.dumps(environment, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    if dist.is_initialized():
        dist.barrier()
        if framework == "megatron-core":
            from megatron.core import parallel_state
            parallel_state.destroy_model_parallel()
        dist.destroy_process_group()
    return {"status": "PASS", "total_seconds": total, "loss": records[-1]["loss"] if records else None,
            "initialization": initial_state_alignment, "perturb_site": perturb_site if eps else "none"}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--phase", choices=("baseline", "perturb"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--shared", type=Path, required=True)
    args = parser.parse_args()
    p = json.loads(args.profile.read_text(encoding="utf-8"))
    from .profile import implementation_sha256, _source_hashes, EXPERIMENTS_ROOT
    if p.get("implementation_sha256") != implementation_sha256():
        raise RuntimeError("GPU experiment implementation changed after plan generation; regenerate the manifest and use fresh output roots")
    yaml_path = EXPERIMENTS_ROOT / p["source_yaml"]
    json_path = EXPERIMENTS_ROOT / p["source_json"]
    if p.get("source_sha256") != _source_hashes(p["model_name"], yaml_path, json_path):
        raise RuntimeError("original FrameDiff input YAML/JSON changed after plan generation")
    result = train(p, args.phase, args.output, args.records, args.shared)
    if int(os.environ.get("RANK", "0")) == 0:
        print("FRAMEDIFF_STAGE=" + json.dumps(result, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
