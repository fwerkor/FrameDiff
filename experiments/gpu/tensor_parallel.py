"""Real tensor parallelism for the PyTorch-native, DeepSpeed and Accelerate stacks.

Megatron-Core implements TP internally. The other three bindings run plain
Hugging Face modules, so a TP mutation has to actually shard the projections.
This module builds a DTensor plan per supported architecture, applies it, and
provides the DTensor-aware update that a normal optimizer cannot perform.

Tensor parallelism is *not* interchangeable with FSDP: it changes which GEMMs
are executed and how their results are reduced, so its numbers must not be
compared against single-device or FSDP history.
"""
from __future__ import annotations

import torch


def _layer_count(model) -> int:
    backbone = getattr(model, "model", None) or getattr(model, "transformer", None)
    layers = getattr(backbone, "layers", None)
    if layers is None:
        layers = getattr(backbone, "h", None)
    if layers is None:
        raise RuntimeError("TP plan requires a transformer with decoder layers")
    return len(layers)


def _attention_plan(model, family: str) -> dict:
    """Column-shard the Q/K/V projections and row-shard the output projection.

    Grouped-KV models shard on the head dimension, so the KV group count must be
    divisible by the TP degree; the caller validates that beforehand.
    """
    plan = {}
    n = _layer_count(model)
    from torch.distributed.tensor.parallel import ColwiseParallel, RowwiseParallel

    # Packed / fused / ordinary attention projection names per family.
    regular = (("q_proj", "k_proj", "v_proj"), "o_proj")
    custom = (("query", "key", "value"), "linear")
    for i in range(n):
        base = "model.layers.%d.self_attn" % i
        if family in ("qwen2", "qwen3", "llama", "glm", "mixtral"):
            projections, out = regular
        elif family in ("deepseek_v3", "grok1"):
            projections, out = custom
        elif family == "baichuan2":
            # The packed W_pack holds q|k|v concatenated on the output axis, so
            # a column shard splits it consistently without extra bookkeeping.
            plan[base + ".W_pack"] = ColwiseParallel()
            plan[base + ".o_proj"] = RowwiseParallel()
            continue
        else:
            raise RuntimeError("no tensor-parallel attention plan for " + family)
        for name in projections:
            plan[base + "." + name] = ColwiseParallel()
        plan[base + "." + out] = RowwiseParallel()
    return plan


def _ffn_plan(model, family: str, has_moe: bool) -> dict:
    from torch.distributed.tensor.parallel import ColwiseParallel, RowwiseParallel
    plan = {}
    n = _layer_count(model)
    if family in ("qwen2", "qwen3", "llama", "glm", "baichuan2", "deepseek_v3"):
        for i in range(n):
            base = "model.layers.%d.mlp" % i
            plan[base + ".gate_proj"] = ColwiseParallel()
            plan[base + ".up_proj"] = ColwiseParallel()
            plan[base + ".down_proj"] = RowwiseParallel()
        return plan
    if family == "mixtral":
        # Routed experts are selected per token, so each expert is sharded the
        # same way as a dense FFN; the router stays replicated.
        for i in range(n):
            base = "model.layers.%d.mlp" % i
            for expert in range(_expert_count(model, i)):
                e = base + ".experts.%d" % expert
                plan[e + ".gate_proj"] = ColwiseParallel()
                plan[e + ".up_proj"] = ColwiseParallel()
                plan[e + ".down_proj"] = RowwiseParallel()
        return plan
    if family == "grok1":
        for i in range(n):
            base = "model.layers.%d.block_sparse_moe" % i
            for expert in range(_expert_count(model, i, attr="block_sparse_moe")):
                e = base + ".experts.%d" % expert
                plan[e + ".linear"] = ColwiseParallel()
                plan[e + ".linear_v"] = ColwiseParallel()
                plan[e + ".linear_1"] = RowwiseParallel()
        return plan
    raise RuntimeError("no tensor-parallel FFN plan for " + family)


def _expert_count(model, index: int, attr: str = "mlp") -> int:
    layer = model.model.layers[index]
    block = getattr(layer, attr, None) or getattr(layer, "mlp", None)
    experts = getattr(block, "experts", None)
    if experts is None:
        return 0
    if isinstance(experts, torch.nn.ModuleList):
        return len(experts)
    # Packed expert tensors expose their count explicitly.
    return int(getattr(experts, "num_experts", 0) or 0)


def build_plan(model, family: str, *, has_moe: bool = False) -> dict:
    """Full TP plan for one native model.

    Only modules that really exist on this graph are planned, so families with
    optional projections (packed QKV, absent KV sharding) do not silently
    receive a plan entry that parallelize_module would ignore.
    """
    from torch.distributed.tensor.parallel import ColwiseParallel, RowwiseParallel

    present = {name for name, _ in model.named_modules()}
    plan: dict = {}

    def col(name):
        if name in present:
            plan[name] = ColwiseParallel()

    def row(name):
        if name in present:
            plan[name] = RowwiseParallel()

    n = _layer_count(model)
    for i in range(n):
        attn = "model.layers.%d.self_attn" % i
        mlp = "model.layers.%d.mlp" % i
        # Ordinary HF and custom GQA both expose separate q/k/v projections.
        for q_name in ("q_proj", "k_proj", "v_proj", "query", "key", "value"):
            col(attn + "." + q_name)
        for o_name in ("o_proj", "linear"):
            row(attn + "." + o_name)
        # Baichuan packs q|k|v into one column-shardable projection.
        col(attn + ".W_pack")
        if has_moe and family in ("mixtral",):
            for e in range(_expert_count(model, i)):
                base = mlp + ".experts.%d" % e
                col(base + ".gate_proj")
                col(base + ".up_proj")
                row(base + ".down_proj")
            continue
        if has_moe and family == "grok1":
            block = "model.layers.%d.block_sparse_moe" % i
            for e in range(_expert_count(model, i, attr="block_sparse_moe")):
                base = block + ".experts.%d" % e
                col(base + ".linear")
                col(base + ".linear_v")
                row(base + ".linear_1")
            continue
        # Dense/gated FFN, including DeepSeek's dense layers and shared expert.
        col(mlp + ".gate_proj")
        col(mlp + ".up_proj")
        row(mlp + ".down_proj")
        col(mlp + ".shared_experts.gate_proj")
        col(mlp + ".shared_experts.up_proj")
        row(mlp + ".shared_experts.down_proj")
        if has_moe and family == "deepseek_v3":
            experts = getattr(model.model.layers[i].mlp, "experts", None)
            if isinstance(experts, torch.nn.ModuleList):
                for e in range(len(experts)):
                    base = mlp + ".experts.%d" % e
                    col(base + ".gate_proj")
                    col(base + ".up_proj")
                    row(base + ".down_proj")
    if not plan:
        raise RuntimeError("no shardable projection found for " + family)
    return plan


def shard(model, family: str, tp: int, *, has_moe: bool = False):
    """Apply real tensor parallelism to an already-constructed HF model."""
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.tensor import DTensor
    from torch.distributed.tensor.parallel import parallelize_module

    if not dist.is_initialized():
        raise RuntimeError("tensor parallelism requires an initialised process group")
    if tp < 2:
        raise ValueError("tensor parallel degree must be >= 2")
    world = dist.get_world_size()
    if world % tp:
        raise ValueError("world size %d is not a multiple of TP=%d" % (world, tp))
    # Build a (dp, tp) mesh so every data-parallel replica gets its own TP
    # group. A 1-D ``(tp,)`` mesh only covers the first group, which leaves the
    # remaining ranks with a foreign device index.
    dp = world // tp
    mesh = init_device_mesh("cuda", (dp, tp), mesh_dim_names=("dp", "tp"))
    tp_mesh = mesh["tp"]
    plan = build_plan(model, family, has_moe=has_moe)
    model = parallelize_module(model, tp_mesh, plan)
    sharded = sum(1 for p in model.parameters() if isinstance(p, DTensor))
    if sharded == 0:
        raise RuntimeError("TP plan did not shard a single parameter")
    model._framediff_tp_mesh = tp_mesh
    model._framediff_mesh = mesh
    model._framediff_dp_group = mesh["dp"].get_group()
    model._framediff_tp_group = tp_mesh.get_group()
    model._framediff_tp_sharded = sharded
    return model


def _local(tensor):
    from torch.distributed.tensor import DTensor
    return tensor.to_local() if isinstance(tensor, DTensor) else tensor


def allreduce_grads(model, group=None, average: bool = True) -> None:
    """Synchronise gradients across data-parallel replicas of a TP model.

    In TP x DP training each replica is a full copy of the *sharded* graph, so
    the reduction must run over the DP group only. Reducing over the whole
    world would mix ranks that hold different tensor shards of the same
    parameters, which silently corrupts the update.

    Sharded (``Shard``-placed) gradients have already been reduced by their own
    DTensor operator, so re-reducing them would double-count. Replicated
    gradients (norms, embeddings, router) still need an explicit all-reduce.
    """
    import torch.distributed as dist
    from torch.distributed.tensor import DTensor

    if not dist.is_initialized() or dist.get_world_size() == 1:
        return
    if group is None:
        group = getattr(model, "_framediff_dp_group", None)
    if group is None:
        # No DP replication was configured: nothing to synchronise.
        return
    size = dist.get_world_size(group)
    if size <= 1:
        return
    for parameter in model.parameters():
        grad = parameter.grad
        if grad is None:
            continue
        if isinstance(grad, DTensor):
            if not grad.placements[0].is_replicate():
                # Shard-placed: already reduced by the sharded operator.
                continue
            grad = grad.to_local()
        dist.all_reduce(grad, op=dist.ReduceOp.SUM, group=group)
        if average:
            grad.div_(size)


def broadcast_parameters(model, group=None) -> None:
    """Make every DP replica start from the same weights.

    Tensor parallelism random-initialises each shard with the same RNG stream,
    so replicated parameters agree by construction, but the bootstrap and any
    rank-local initialisation do not. Broadcast from DP rank 0 of each TP group
    so a mixed TP x DP run is well defined.
    """
    import torch.distributed as dist
    from torch.distributed.tensor import DTensor

    if not dist.is_initialized() or dist.get_world_size() == 1:
        return
    if group is None:
        group = getattr(model, "_framediff_dp_group", None)
    if group is None or dist.get_world_size(group) <= 1:
        return
    for parameter in model.parameters():
        target = parameter.to_local() if isinstance(parameter, DTensor) else parameter
        dist.broadcast(target.data, src=dist.get_global_rank(group, 0), group=group)


def step(model, optimizer) -> None:
    """Optimizer step that understands DTensor parameters.

    A plain ``torch.optim`` update mixes ``torch.Tensor`` and ``DTensor`` in one
    foreach kernel and raises. Run the step over the local shards instead, then
    write the updated values back through the DTensor wrapper.
    """
    from torch.distributed.tensor import DTensor

    params = [p for group in optimizer.param_groups for p in group["params"]]
    if not any(isinstance(p, DTensor) for p in params):
        optimizer.step()
        return
    for group in optimizer.param_groups:
        # Only the Adam family has DTensor-incompatible foreach kernels in this
        # pipeline, but the hyper-parameters must be read from the group rather
        # than assumed, or an SGD/AdamW control arm would silently change
        # semantics.
        betas = group.get("betas")
        eps = group.get("eps")
        for parameter in group["params"]:
            if parameter.grad is None:
                continue
            local_param = _local(parameter)
            local_grad = _local(parameter.grad)
            state = optimizer.state.setdefault(parameter, {})
            step_count = state.get("step", 0) + 1
            state["step"] = step_count
            lr = group["lr"]
            weight_decay = group.get("weight_decay", 0.0)
            # ``local_param`` is a view of the leaf parameter, so it carries
            # requires_grad and cannot be updated in place. Compute the
            # update out of graph and write it through a no_grad copy.
            update = torch.zeros_like(local_param)
            if betas is None:
                # SGD (optionally with momentum): decay, then apply the gradient.
                if weight_decay:
                    update.add_(local_param, alpha=weight_decay)
                update.add_(local_grad)
                momentum = group.get("momentum", 0.0)
                if momentum:
                    buffer = state.get("momentum_buffer")
                    if buffer is None:
                        buffer = local_grad.detach().clone()
                        state["momentum_buffer"] = buffer
                    else:
                        buffer.mul_(momentum).add_(local_grad)
                    update.zero_()
                    if weight_decay:
                        update.add_(local_param, alpha=weight_decay)
                    update.add_(buffer)
                with torch.no_grad():
                    local_param.add_(update, alpha=-lr)
                continue
            beta1, beta2 = betas
            if eps is None:
                raise ValueError("Adam-family optimizer must define eps")
            if "exp_avg" not in state:
                state["exp_avg"] = torch.zeros_like(local_param)
                state["exp_avg_sq"] = torch.zeros_like(local_param)
            exp_avg = state["exp_avg"]
            exp_avg_sq = state["exp_avg_sq"]
            if weight_decay:
                update.add_(local_param, alpha=weight_decay)
            exp_avg.mul_(beta1).add_(local_grad, alpha=1 - beta1)
            exp_avg_sq.mul_(beta2).addcmul_(local_grad, local_grad, value=1 - beta2)
            bias1 = 1 - beta1 ** step_count
            bias2 = 1 - beta2 ** step_count
            denom = (exp_avg_sq.sqrt() / (bias2 ** 0.5)).add_(eps)
            update.addcdiv_(exp_avg, denom, value=1.0 / bias1)
            with torch.no_grad():
                local_param.add_(update, alpha=-lr)
    # Intentionally no zero_grad here: the training loop owns the gradient
    # lifecycle. Clearing DTensor gradients inside this helper re-enters their
    # collective bookkeeping and deadlocked the second step of a TP run.
