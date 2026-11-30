"""FrameDiff full-network stage artifact format, shared by Ascend and CUDA.

Public outputs live in output/<model>/<variant>/<training>/.
Stage logs, CSVs and trace indices live in the parallel records/ tree.
Keep the original fullnet filenames; CUDA-specific execution metadata is
a set of CSV columns/JSON fields rather than another directory hierarchy.
"""
from __future__ import annotations

import csv
import json
import re
import time
from pathlib import Path


FINAL_TENSOR = "final_output.pt"
TRAINING_CSV = "training_log.csv"
EXECUTION_CSV = "execution.csv"
TRACE_INDEX = "trace_index.jsonl"


def canonical_training(name: str) -> str:
    """Normalize only existing misspelled phase names from historical runs."""
    return name.replace("-preturb", "-perturb")


def existing_stage_dir(records_root: Path, model: str, variant: str,
                       training: str) -> Path:
    """Read legacy stage directories without moving or rewriting evidence.

    New training always writes -perturb. The old spelling is a read-only
    fallback when reconstructing results that were already completed.
    """
    folder = records_root / model / variant / training
    if folder.exists():
        return folder
    if training.endswith("-perturb"):
        legacy = records_root / model / variant / training.replace("-perturb", "-preturb")
        if legacy.exists():
            return legacy
    return folder

# The exact 0-17 IDs from the original Ascend fullnet_trace.COMPONENT_CATALOG.
COMPONENT_IDS = {
    "full_network": 0,
    "embedding_layer": 11,
    "self_attention_block": 12,
    "ffn_block": 13,
    "decoder_block": 14,
    "output_layer": 15,
    "moe_ffn_block": 16,
    "mla_self_attention_block": 17,
}


def stage_finished(records: Path, output: Path) -> bool:
    """Accept original new-format stages or complete pre-unification CUDA runs.

    Old PASS results must remain resumable without rewriting or conflating
    potentially different frozen manifests.
    """
    modern = all((records / f).is_file() for f in
                 (TRAINING_CSV, EXECUTION_CSV, TRACE_INDEX, "runtime_environment.json"))
    legacy = all((records / f).is_file() for f in
                 ("step.csv", "result.csv", "trace_index.json", "runtime_environment.json"))
    return (
        (modern and (output / FINAL_TENSOR).is_file()) or
        (legacy and (output / "sampled_output.pt").is_file())
    )


def _write_csv(path: Path, columns: tuple[str, ...], rows: list[dict]):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def _tensor_stats(tensor) -> dict:
    import torch
    x = tensor.detach().float().cpu()
    if x.numel() == 0:
        return {}
    return {
        "mean": float(x.mean().item()),
        "std": float(x.std(unbiased=False).item()) if x.numel() > 1 else 0.0,
        "min": float(x.min().item()),
        "max": float(x.max().item()),
        "sum": float(x.sum().item()),
    }


def _trace_tensor(output: Path, tensor, *, name: str, component: str,
                  component_id: int | None, iteration: int, backend: str) -> dict:
    import torch

    safe = re.sub(r"[^A-Za-z0-9_.=-]", "_", component)
    part = re.sub(r"[^A-Za-z0-9_.=-]", "_", name)
    file = output / f"{iteration:06d}_c{component_id if component_id is not None else 'none'}_{safe}_forward_{part}.pt"
    t = tensor.detach().cpu().contiguous()
    torch.save(t, file)
    return {
        "kind": "tensor",
        "component_id": component_id,
        "component_name": component,
        "tensor_name": name,
        "stage": "forward",
        "node_id": None,
        "path": str(file),
        "shape": list(t.shape),
        "dtype": str(t.dtype),
        "numel": t.numel(),
        "stats": _tensor_stats(t),
        "run": backend,
        "backend": backend,
        "step": iteration,
        "timestamp": time.time(),
    }


def write_stage_artifacts(*, output: Path, records: Path, sampled,
                          steps: list[dict], framework: str, phase: str,
                          total_seconds: float, initialization: str,
                          perturb_site: str, components: list[dict] | None = None):
    """Save the original fullnet CSV/trace/FP tensor contracts atomically enough
    that only the caller's final status.json signals a complete stage.
    """
    import torch

    if not steps or sampled is None:
        raise ValueError("cannot mark an empty training stage as successful")
    output.mkdir(parents=True, exist_ok=True)
    records.mkdir(parents=True, exist_ok=True)
    main = sampled.detach().cpu().contiguous()
    torch.save(main, output / FINAL_TENSOR)

    training = [
        {
            "Iteration": row["step"] + 1,
            "Loss": row["loss"],
            "step": row["step"],
            "grad_max": row["grad_max"],
            "elapsed_seconds": row["elapsed_seconds"],
            "peak_gpu_memory_bytes": row["peak_gpu_memory_bytes"],
        }
        for row in steps
    ]
    _write_csv(records / TRAINING_CSV, (
        "Iteration", "Loss", "step", "grad_max",
        "elapsed_seconds", "peak_gpu_memory_bytes",
    ), training)
    final = steps[-1]
    _write_csv(records / EXECUTION_CSV, (
        "Iteration", "Loss", "framework", "phase", "final_loss",
        "total_seconds", "steps", "initialization", "perturb_site",
    ), [{
        "Iteration": final["step"] + 1, "Loss": final["loss"],
        "framework": framework, "phase": phase,
        "final_loss": final["loss"],
        "total_seconds": round(total_seconds, 6),
        "steps": len(steps), "initialization": initialization,
        "perturb_site": perturb_site,
    }])

    # The old Ascend reader recognizes '*final_output*.pt' and looks for a
    # record-stage trace_index.jsonl; preserve both. Do not make an extra
    # "sampled_output.pt" copy of the same tensor.
    index = [{
        "kind": "tensor",
        "component_id": COMPONENT_IDS["full_network"],
        "component_name": "full_network",
        "tensor_name": "final_output",
        "stage": "forward",
        "node_id": None,
        "path": str(output / FINAL_TENSOR),
        "shape": list(main.shape),
        "dtype": str(main.dtype),
        "numel": main.numel(),
        "stats": _tensor_stats(main),
        "run": framework + "-" + phase,
        "backend": framework,
        "step": 1,
        "timestamp": time.time(),
        "extra": {"trace_type": "loss-probe" if framework == "megatron-core"
                  else "logits-probe", "sampled_not_full_model_dump": True},
    }]
    if components:
        for step in components:
            step_no = int(step["step"]) + 1
            for name, tensor in sorted(step["tensors"].items()):
                index.append(_trace_tensor(
                    output, tensor, name="output", component=name,
                    component_id=COMPONENT_IDS.get(name),
                    iteration=step_no, backend=framework,
                ))
    with (records / TRACE_INDEX).open("w", encoding="utf-8") as file:
        for row in index:
            file.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
