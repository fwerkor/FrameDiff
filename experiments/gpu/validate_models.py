"""CPU-only validation of GPU-native HF model profiles before formal GPU use.

Builds the native architecture for each statically supported original variant
and performs a *very short* CPU forward with randomly generated token IDs.
No GPU, no pretrained weights, no research metrics. Megatron-Core requires
distributed initialization and is excluded from this constructor-only check.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from .profile import FRAMEWORKS, models, profile, variants

CPU_ARCHITECTURE_FRAMEWORKS = ("pytorch-native", "deepspeed", "transformers-accelerate")


def audit(selected_models: list[str], *, scale: str = "smoke", forward: bool = True) -> dict:
    import torch
    from .model_factory import build_hf_model

    result = {
        "schema_version": 1,
        "purpose": "CPU-only architecture constructor preflight (not numerical paper testing)",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "scale": scale,
        "forward": forward,
        "framework_architecture": CPU_ARCHITECTURE_FRAMEWORKS,
        "torch_version": torch.__version__,
        "records": [],
    }
    with torch.device("cpu"):
        for name in selected_models:
            for variant in variants(name):
                p = profile(name, variant, "pytorch-native", scale=scale)
                if p["unsupported"]:
                    continue
                record = {"model": name, "variant": variant, "status": "FAILED"}
                module = None
                try:
                    # The three native HF-based stacks share the very same
                    # underlying architecture, so one constructor run checks
                    # their common model-factory mapping only.
                    torch.manual_seed(43)
                    module = build_hf_model(p).eval()
                    record["parameter_count"] = sum(int(t.numel()) for t in module.parameters())
                    record["trainable_parameter_count"] = sum(int(t.numel()) for t in module.parameters() if t.requires_grad)
                    if forward:
                        # Keep this an infrastructure test: <=4 tokens, no GPU
                        # and no checkpoints or formal perturbation comparisons.
                        with torch.no_grad():
                            ids = torch.randint(2, min(100, p["model"]["vocab_size"]),
                                                (1, min(4, p["model"]["seq_length"])), device="cpu")
                            output = module(input_ids=ids, labels=ids, use_cache=False)
                        if tuple(output.logits.shape) != (1, ids.size(1), p["model"]["vocab_size"]):
                            raise AssertionError("wrong native logits shape")
                        if not math.isfinite(float(output.loss.item())):
                            raise AssertionError("nonfinite native CPU loss")
                        record["loss_is_finite"] = True
                    record["status"] = "BUILT"
                except Exception as e:
                    record["error"] = type(e).__name__ + ": " + str(e)
                finally:
                    del module
                    gc.collect()
                result["records"].append(record)
                print(name, variant, record["status"], record.get("error", ""), flush=True)
    result["totals"] = dict(Counter(x["status"] for x in result["records"]))
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="CPU-only FrameDiff native model constructor preflight")
    parser.add_argument("--models", default="all")
    parser.add_argument("--scale", choices=("smoke", "paper"), default="smoke")
    parser.add_argument("--construct-only", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    selected = models() if args.models == "all" else args.models.split(",")
    if set(selected) - set(models()):
        parser.error("unknown model")
    data = audit(selected, scale=args.scale, forward=not args.construct_only)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("CPU preflight totals:", data["totals"], flush=True)
    return int(data["totals"].get("FAILED", 0) > 0)


if __name__ == "__main__":
    raise SystemExit(main())
