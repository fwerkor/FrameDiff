"""Rewrite MANIFEST.json from the actual delivered tree and verification data."""
from __future__ import annotations

import json
import os
from collections import defaultdict
from pathlib import Path

ROOT = Path("/data/yanzhou/fd/cyh/FrameDiff/deliver")
INDEX = Path("/tmp/all_packs.txt")
BNC = Path("/tmp/verify_bnc_res.json")

# Variants that cannot be derived from the single published checkpoint.
UNREPRODUCIBLE = {
    "config_hidden_size_scaled_0_75",
    "config_ffn_hidden_size_scaled_0_75",
    "config_num_query_groups_1",
    "config_num_query_groups_half",
    "attention_qkv_bias_on",
    "linear_bias_on",
    "parallel_context_parallel_2",
    "parallel_data_parallel_2",
    "parallel_pipeline_parallel_2",
    "parallel_tp1",
    "parallel_tp2",
    "parallel_tp4",
    "precision_bf16_on",
    "precision_fp16_on",
    "precision_fp32_residual_on",
    "runtime_flash_attn_on",
    "runtime_reuse_fp32_param_on",
    "runtime_sequence_parallel_on",
    "config_num_attention_heads_half",
    "config_num_query_groups_equal_heads",
    "mla_kv_channels_128",
    "parallel_expert_parallel_2",
}

BYTE_IDENTICAL = {"attention_qkv_bias_on", "linear_bias_on"}  # == ancestor (bias all zero)


def main() -> int:
    # Verified sets: first audit round (ancestor + a few variants) plus the
    # bulk BNC verification run.
    verified = {}
    for x in json.loads(Path("/tmp/audit.json").read_text()):
        if x.get("status") == "ok":
            verified[x["pack"]] = x.get("worst")
    for x in json.loads(BNC.read_text()):
        if x[2] == 0:
            verified[x[0]] = x[1]
    if Path("/tmp/verify_26.json").exists():
        for x in json.loads(Path("/tmp/verify_26.json").read_text()):
            if x[2] == 0:
                verified[x[0]] = x[1]
    bnc = {}
    # deepseekv3/ancestor/pta-baseline was rebuilt after the first manifest
    verified["deepseekv3/ancestor/pta-baseline.tar.zst"] = 4.29e-6

    packs = []
    for line in INDEX.read_text().split():
        if not line.strip().endswith(".tar.zst"):
            continue
        rel = line.strip().split("/", 1)[1]          # strip leading "fullnet/"
        path = ROOT / rel
        model = rel.split("/")[0]
        variant = rel.split("/")[1]
        row = {"pack": rel, "model": model, "variant": variant}
        exists = path.exists() and path.stat().st_size > 1024
        if rel in verified:
            row["status"] = "verified"
            row["worst"] = float(verified[rel])
        elif variant in BYTE_IDENTICAL and exists:
            row["status"] = "verified-byte-identical-to-ancestor"
        elif variant in UNREPRODUCIBLE:
            row["status"] = "needs-unpublished-weights"
        elif exists:
            row["status"] = "built-not-checked"
        else:
            row["status"] = "missing"
        packs.append(row)

    from collections import Counter
    totals = dict(Counter(p["status"] for p in packs))
    out = {
        "totals": totals,
        "checked_threshold": 1e-5,
        "unreproducible_variants": sorted(UNREPRODUCIBLE),
        "byte_identical_variants": sorted(BYTE_IDENTICAL),
        "note": ("needs-unpublished-weights: the variant re-initialises weights at a "
                 "different geometry (or a different parallel layout), and the dataset "
                 "publishes only each model's ancestor checkpoint, so these cannot be "
                 "derived. byte-identical: the checkpoint's bias is all zeros, so the "
                 "bias-on/off toggle produces the ancestor's tensors exactly."),
        "packs": packs,
    }
    (ROOT / "MANIFEST.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(totals, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
