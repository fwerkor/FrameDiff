"""Prepare immutable inputs for all four GPU stacks without accessing a GPU.

One original input is a model+variant directory. Four frameworks and two
training phases expand 546 original inputs to 4,368 stage executions.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from .profile import FRAMEWORKS, implementation_sha256, models, profile, variants


def digest(data: dict) -> str:
    payload = json.dumps(data, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


# Measured per-stage footprint of one two-step stage at smoke scale: the final
# probe tensor, one component tensor set (step 0 only), CSV/JSON metadata. A
# paper-scale stage keeps the same tensor count but larger probes, so the same
# order of magnitude applies and the estimate is deliberately generous.
STAGE_OUTPUT_BYTES = 8 * 1024 * 1024


def _estimate_output_bytes(jobs: list[dict]) -> int:
    """Total bytes a frozen plan is expected to write (output + records)."""
    return len(jobs) * 2 * STAGE_OUTPUT_BYTES


def create_manifest(
    selected_models: list[str], frameworks: list[str], *,
    scale: str, gpu_ids: list[int], workers: int,
    seed: int = 43, steps: int = 1, perturb_eps: float = 1e-5,
    all_variants: bool = True, selected_variants: list[str] | None = None,
    selection_by_model: dict[str, list[str]] | None = None,
) -> dict:
    if not selected_models or not frameworks or len(gpu_ids) < 1:
        raise ValueError("nonempty models, frameworks and GPU indices are required")
    if any(m not in models() for m in selected_models):
        raise ValueError("unknown model")
    if any(f not in FRAMEWORKS for f in frameworks):
        raise ValueError("unknown framework")
    if min(gpu_ids) < 0 or len(set(gpu_ids)) != len(gpu_ids):
        raise ValueError("GPU indices must be unique nonnegative integers")
    if workers < 1 or steps < 1 or perturb_eps <= 0:
        raise ValueError("invalid worker count, steps or epsilon")
    if scale == "paper" and steps < 2:
        raise ValueError(
            "paper-scale experiments need >=2 training steps so optimizer "
            "mutations affect at least one measured post-update loss; "
            "single-step runs are smoke-only"
        )
    if selection_by_model is not None:
        if set(selection_by_model) != set(selected_models):
            raise ValueError("explicit model selection must contain exactly the requested model names")
        if all_variants:
            raise ValueError("explicit selection_by_model cannot be combined with all_variants")
        if selected_variants:
            raise ValueError("explicit selection_by_model cannot be combined with global variants")
    jobs = []
    source_counts = {}
    for model in selected_models:
        available = variants(model)
        if selection_by_model is not None:
            chosen = list(selection_by_model[model])
            if not chosen or chosen[0] != "ancestor" or len(chosen) != len(set(chosen)):
                raise ValueError("explicit model selection requires ancestor first and unique entries")
        else:
            chosen = available if all_variants else list(dict.fromkeys(["ancestor", *(selected_variants or [])]))
        if set(chosen) - set(available):
            raise ValueError("unknown variant in " + model)
        source_counts[model] = len(chosen)
        for framework in frameworks:
            for name in chosen:
                p = profile(model, name, framework, scale=scale, steps=steps,
                            seed=seed, perturb_eps=perturb_eps)
                unsupported = p["unsupported"]
                status = "UNSUPPORTED" if unsupported else (
                    "NEEDS_MORE_GPU" if p["parallel"]["world_size"] > len(gpu_ids) else "PLANNED"
                )
                task = {
                    "model": model, "variant": name, "framework": framework,
                    "phases": ["baseline", "perturb"],
                    "world_size": p["parallel"]["world_size"],
                    "topology": p["parallel"],
                    "source_yaml": p["source_yaml"],
                    "source_json": p["source_json"],
                    "source_sha256": p["source_sha256"],
                    "effective_fields": p["mutation"].get("effective_fields", []),
                    "mutation_scope": p["mutation"]["scope"],
                    "status": status,
                    "reasons": unsupported if unsupported else (
                        ["requires more than configured GPU count"] if status == "NEEDS_MORE_GPU" else []
                    ),
                }
                task["digest"] = digest(task)
                jobs.append(task)
    summary = dict(Counter(j["status"] for j in jobs))
    manifest = {
        "schema_version": 1,
        "kind": "FrameDiff-frozen-four-CUDA-stack-evaluation",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "execution_started": False,
        "implementation_sha256": implementation_sha256(),
        "selected_models": selected_models,
        "selected_frameworks": frameworks,
        "source_counts": source_counts,
        "original_prepared_inputs": sum(source_counts.values()),
        "original_mutation_inputs": sum(source_counts.values()) - len(source_counts),
        "logical_jobs": len(jobs),
        "training_stages": 2 * len(jobs),
        # Rough on-disk footprint so a campaign can refuse to start on a volume
        # that cannot hold its results. Component tensors are only written on
        # step 0, so the estimate does not scale with --steps.
        "estimated_output_bytes": _estimate_output_bytes(jobs),
        "source_code_variants_by_model": {m: len(variants(m)) for m in selected_models},
        "scale": scale, "seed": seed, "steps": steps, "epsilon": perturb_eps,
        "all_variants": all_variants,
        "selected_variants": selected_variants or [],
        "selection_by_model": selection_by_model,
        "gpu_ids": gpu_ids, "workers": workers,
        "status_counts": summary,
        "jobs": jobs,
        "paper_518_selection_verified": False,
        "paper_518_note": "The previously cited 518 valid-variant count is not backed by a selection list in this source tree. All 534 generated non-ancestor mutations are retained; no 16 exclusions were invented.",
    }
    manifest["manifest_sha256"] = digest(manifest)
    return manifest


def verify_manifest(manifest: dict) -> None:
    if manifest.get("schema_version") != 1 or manifest.get("kind") != "FrameDiff-frozen-four-CUDA-stack-evaluation":
        raise ValueError("invalid FrameDiff GPU manifest format")
    overall = {key: value for key, value in manifest.items() if key != "manifest_sha256"}
    if manifest.get("manifest_sha256") != digest(overall):
        raise ValueError("frozen manifest header or task list was modified")
    if manifest["implementation_sha256"] != implementation_sha256():
        raise ValueError("source code changed since this manifest was frozen")
    if manifest["logical_jobs"] != len(manifest["jobs"]) or manifest["training_stages"] != 2 * len(manifest["jobs"]):
        raise ValueError("inconsistent frozen manifest counts")
    for task in manifest["jobs"]:
        raw = {k: v for k, v in task.items() if k != "digest"}
        if digest(raw) != task["digest"]:
            raise ValueError("tampered task: " + task["model"] + "/" + task["variant"])
        p = profile(task["model"], task["variant"], task["framework"],
                    scale=manifest["scale"], steps=manifest["steps"],
                    seed=manifest["seed"], perturb_eps=manifest["epsilon"])
        if p["source_sha256"] != task["source_sha256"]:
            raise ValueError("source YAML/JSON changed: " + task["model"] + "/" + task["variant"])
        if p["parallel"] != task["topology"]:
            raise ValueError("topology changed: " + task["model"] + "/" + task["variant"])


def markdown_summary(manifest: dict) -> str:
    c = manifest["status_counts"]
    data = [
        ("模型族", len(manifest["selected_models"])),
        ("预生成配置，包含祖先", manifest["original_prepared_inputs"]),
        ("变体配置，不含祖先", manifest["original_mutation_inputs"]),
        ("GPU 软件栈", len(manifest["selected_frameworks"])),
        ("逻辑实验任务", manifest["logical_jobs"]),
        ("Baseline + Perturbation 训练阶段", manifest["training_stages"]),
        ("静态可规划", c.get("PLANNED", 0)),
        ("静态不支持", c.get("UNSUPPORTED", 0)),
        ("GPU 卡数不足", c.get("NEEDS_MORE_GPU", 0)),
    ]
    lines = [
        "# FrameDiff 四框架八卡正式评测预检",
        "",
        "本文件仅是离线冻结清单，未启动 CUDA 实验。",
        "",
        "| 项目 | 数量 |",
        "|---|---:|",
    ]
    lines += [f"| {k} | {v} |" for k, v in data]
    lines += [
        "",
        "以上支持情况是静态配置判断，不代表任何实测 PASS。",
        "",
        manifest["paper_518_note"],
        "",
        "Code fingerprint SHA-256: " + manifest["implementation_sha256"],
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Freeze all FrameDiff GPU jobs without touching GPUs")
    parser.add_argument("--models", default="all")
    parser.add_argument("--frameworks", default="all")
    parser.add_argument("--variants", default="")
    parser.add_argument("--all-variants", action="store_true")
    parser.add_argument("--selection-file", type=Path,
                        help="JSON: model name -> ordered list of existing variants, ancestor first; never guess a 518 subset")
    parser.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    parser.add_argument("--workers", type=int, default=8, help="maximum concurrent jobs (default: 8; actual concurrency limited by free GPUs)")
    parser.add_argument("--scale", choices=("paper", "smoke"), default="paper")
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--seed", type=int, default=43)
    parser.add_argument("--epsilon", type=float, default=1e-5)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--summary", type=Path)
    args = parser.parse_args()
    selection = json.loads(args.selection_file.read_text(encoding="utf-8")) if args.selection_file else None
    if selection is not None and not isinstance(selection, dict):
        parser.error("--selection-file must contain a JSON object of model -> list of variant names")
    selected_models = (list(selection) if selection is not None and args.models == "all"
                       else models() if args.models == "all" else args.models.split(","))
    selected_frameworks = list(FRAMEWORKS) if args.frameworks == "all" else args.frameworks.split(",")
    manifest = create_manifest(
        selected_models, selected_frameworks, scale=args.scale,
        gpu_ids=[int(v) for v in args.gpus.split(",")], workers=args.workers,
        seed=args.seed, steps=args.steps, perturb_eps=args.epsilon,
        all_variants=args.all_variants,
        selected_variants=[v for v in args.variants.split(",") if v],
        selection_by_model=selection,
    )
    verify_manifest(manifest)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    summary = markdown_summary(manifest)
    if args.summary:
        args.summary.parent.mkdir(parents=True, exist_ok=True)
        args.summary.write_text(summary, encoding="utf-8")
    print(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
