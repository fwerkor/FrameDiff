"""Native CUDA RQ1 and RQ2 operator-level reproduction using the 47 FrameDiff ops.

The low-level registry implements PyTorch operators, not four independent
framework kernels. Accordingly these results are labeled pytorch-native only.
The four-framework native training comparisons are provided by run.py.
"""
from __future__ import annotations

import argparse
import csv
import json
import time
import traceback
from pathlib import Path

from .profile import EXPERIMENTS_ROOT


def _perturb_floats(data, eps):
    import torch
    if isinstance(data, (list, tuple)):
        return type(data)(_perturb_floats(x, eps) for x in data)
    if torch.is_tensor(data) and data.is_floating_point():
        return data + float(eps)
    return data


def _to_cuda(data):
    import torch
    if isinstance(data, (list, tuple)):
        return type(data)(_to_cuda(x) for x in data)
    return data.cuda() if torch.is_tensor(data) else data


def execute(*, out_root: Path, operators: list[str] | None = None,
            iterations: int = 10, sigmas: tuple[float, ...] = (1e-7, 1e-6, 1e-5, 1e-4),
            seed: int = 42, strict: bool = False) -> list[dict]:
    import torch
    from experiments.operator.scripts.operator_diff_test import (
        OPERATOR_REGISTRY, generate_input, run_operator, get_operator_factory,
    )
    from experiments.common.tensor_manager import TensorManager
    from experiments.common.tensor_io import save_tensor
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required; do not silently substitute CPU.")
    if iterations <= 0 or not sigmas or any(s <= 0 for s in sigmas):
        raise ValueError("iterations and sigmas must be positive")
    allowed = set(OPERATOR_REGISTRY)
    choices = operators or list(OPERATOR_REGISTRY)
    if set(choices) - allowed:
        raise ValueError("unknown operators: " + str(set(choices) - allowed))
    tm = TensorManager(seed=seed, device="cuda")
    outcomes = []
    numerical = []
    out_root.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    for op_name in choices:
        entry = OPERATOR_REGISTRY[op_name]
        if entry.get("skip"):
            outcomes.append({"operator": op_name, "status": "UNSUPPORTED", "reason": "original FrameDiff skip"})
            continue
        one = {"operator": op_name, "status": "PASS", "rq1_runs": 0, "rq2_pairs": 0}
        t0 = time.perf_counter()
        try:
            for it in range(iterations):
                data = _to_cuda(generate_input(tm, op_name, entry, it))
                factory, _ = get_operator_factory(op_name, "pta")
                module = factory()
                if module is None:
                    raise RuntimeError("native PyTorch factory returned None")
                if hasattr(module, "to"):
                    module = module.to("cuda")
                torch.manual_seed(seed + it)
                with torch.no_grad():
                    output = run_operator(module, data, "pta")
                if output is None:
                    raise RuntimeError("empty native output")
                save_tensor(output, out_root / "rq1_diff" / op_name /
                            ("iter_%03d_pytorch-native_output.pt" % it))
                one["rq1_runs"] += 1
                # Original RQ2 excludes discrete ID operators. In multi-input
                # operators, keep integer indices / boolean masks unchanged.
                if entry.get("input_type") == "int":
                    continue
                for sigma in sigmas:
                    mutated = _perturb_floats(data, sigma)
                    # Isolate the input perturbation from stochastic dropout
                    # masks, random sampling, or other RNG-controlled kernels.
                    cpu_rng = torch.get_rng_state()
                    gpu_rng = torch.cuda.get_rng_state_all()
                    with torch.no_grad():
                        baseline = run_operator(module, data, "pta")
                        torch.set_rng_state(cpu_rng)
                        torch.cuda.set_rng_state_all(gpu_rng)
                        perturbed = run_operator(module, mutated, "pta")
                    if baseline is None or perturbed is None:
                        raise RuntimeError("empty metamorphic output")
                    where = out_root / "rq2_meta" / op_name / ("sigma_%s" % sigma)
                    save_tensor(baseline, where / ("iter_%03d_pytorch-native_baseline.pt" % it))
                    save_tensor(perturbed, where / ("iter_%03d_pytorch-native_perturbed.pt" % it))
                    def tensors(obj):
                        if isinstance(obj, (list, tuple)):
                            for element in obj:
                                yield from tensors(element)
                        elif torch.is_tensor(obj):
                            yield obj.detach().float()
                    comparisons = list(zip(tensors(baseline), tensors(perturbed)))
                    if comparisons:
                        deltas = [((b - a).abs().reshape(-1)) for a, b in comparisons if a.shape == b.shape]
                        if deltas:
                            numerical.append({
                                "operator": op_name, "sigma": sigma, "iteration": it,
                                "max_abs_delta": max(float(x.max().item()) for x in deltas),
                                "mean_abs_delta": sum(float(x.sum().item()) for x in deltas) / sum(x.numel() for x in deltas),
                            })
                    one["rq2_pairs"] += 1
            torch.cuda.synchronize()
        except Exception as exc:
            one["status"] = "FAILED"
            one["reason"] = "%s: %s" % (type(exc).__name__, exc)
            one["traceback"] = traceback.format_exc(limit=8)
            if strict:
                outcomes.append(one)
                break
        one["wall_seconds"] = round(time.perf_counter() - t0, 6)
        outcomes.append(one)
        print("%s %-32s rq1=%s rq2=%s" % (one["status"], op_name, one["rq1_runs"], one["rq2_pairs"]), flush=True)
    summary = {
        "backend": "pytorch-native",
        "experiment": "FrameDiff CUDA operator RQ1/RQ2",
        "gpu": torch.cuda.get_device_name(),
        "iterations": iterations,
        "sigmas": sigmas,
        "seed": seed,
        "elapsed_seconds": round(time.perf_counter() - started, 6),
        "outcomes": outcomes,
    }
    (out_root / "cuda-operator-summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    metric_path = out_root / "rq2_meta" / "cuda-operator-metrics.csv"
    metric_path.parent.mkdir(parents=True, exist_ok=True)
    with metric_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=("operator", "sigma", "iteration", "max_abs_delta", "mean_abs_delta"))
        writer.writeheader()
        writer.writerows(numerical)
    return outcomes


def main() -> int:
    parser = argparse.ArgumentParser(description="FrameDiff native PyTorch CUDA operator reproduction")
    parser.add_argument("--operators", default="")
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--sigmas", default="1e-7,1e-6,1e-5,1e-4")
    parser.add_argument("--output-root", type=Path, default=EXPERIMENTS_ROOT / "res/operator_level")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args()
    outcomes = execute(
        out_root=args.output_root,
        operators=args.operators.split(",") if args.operators else None,
        iterations=args.iterations, sigmas=tuple(map(float, args.sigmas.split(","))),
        seed=args.seed, strict=args.strict,
    )
    return int(any(row["status"] == "FAILED" for row in outcomes))


if __name__ == "__main__":
    raise SystemExit(main())
