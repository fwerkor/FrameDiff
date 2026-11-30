"""Audit RQ3 original source counts without inventing paper exclusions.

The generated input directories, not a remembered count, are the source of
truth. A separate reviewed selection JSON can later identify a paper subset.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from .profile import (_parse_mutation, _source_hashes, models, source_variants,
                      variants)


def audit_source_variants() -> dict:
    """Audit the *Ascend* input tree only.

    The CUDA matrix replaces some launcher arms with its own parallel overlay;
    those synthetic variants have no generated directory and must not be counted
    as prepared source inputs.
    """
    items = []
    for model in models():
        for variant in source_variants(model):
            data, metadata, config_path, metadata_path = _parse_mutation(model, variant)
            if metadata.get("variant_name") != variant:
                raise ValueError("mismatched variant name: " + str(metadata_path))
            items.append({
                "model": model,
                "variant": variant,
                "is_ancestor": variant == "ancestor",
                "generation_success": bool(metadata.get("success", False)),
                "scope": metadata.get("scope"),
                "category": metadata.get("category"),
                "shape_preserving": bool(metadata.get("shape_preserving", False)),
                "crash_risk": metadata.get("crash_risk"),
                "source_sha256": _source_hashes(model, config_path, metadata_path),
            })
    mutant_rows = [row for row in items if not row["is_ancestor"]]
    ancestors = [row for row in items if row["is_ancestor"]]
    if len(ancestors) != len(models()) or any(
        len([row for row in ancestors if row["model"] == name]) != 1 for name in models()
    ):
        raise ValueError("exactly one ancestor must be prepared for every model")
    failed_generation = [row for row in mutant_rows if not row["generation_success"]]
    return {
        "source_of_truth": "experiments/mutated_config/<model>/<variant>/mutating.json",
        "source_metadata_success_means": (
            "success indicates the prepared mutation was generated, not that "
            "a GPU or Ascend numerical experiment passed"
        ),
        "model_count": len(models()),
        "total_prepared_inputs": len(items),
        "ancestor_inputs": len(ancestors),
        "prepared_mutation_inputs": len(mutant_rows),
        "generated_without_error": len(mutant_rows) - len(failed_generation),
        "generator_flagged_failed": len(failed_generation),
        "shape_changing": sum(not x["shape_preserving"] for x in mutant_rows),
        "risk_counts": dict(Counter(x["crash_risk"] for x in mutant_rows)),
        "scope_counts": dict(Counter(x["scope"] for x in mutant_rows)),
        "model_counts": dict(Counter(x["model"] for x in items)),
        "previously_cited_valid_variants": 518,
        "previous_count_source_selection_verified": False,
        "unexplained_count_difference": len(mutant_rows) - 518,
        "conclusion": (
            "No source field identifies the 16 alleged exclusions. "
            "Do not select 518 variants by arbitrary sort order or count. "
            "Generate model-specific selection JSON only from a reviewed criterion."
        ),
        "rows": items,
    }


def markdown(report: dict) -> str:
    lines = [
        "# FrameDiff RQ3 original source reconciliation",
        "",
        "The original generated configuration input tree is the authoritative inventory.",
        "",
        "| Category | Count |",
        "|---|---:|",
        f"| Models | {report['model_count']} |",
        f"| Total inputs (including ancestor) | {report['total_prepared_inputs']} |",
        f"| Ancestors | {report['ancestor_inputs']} |",
        f"| Mutation directories | {report['prepared_mutation_inputs']} |",
        f"| Generator-reported successful mutations | {report['generated_without_error']} |",
        f"| Shape-changing mutations | {report['shape_changing']} |",
        f"| Previously cited 518 count (unverified) | {report['previously_cited_valid_variants']} |",
        f"| Unexplained discrepancy | {report['unexplained_count_difference']} |",
        "",
        "**Generated successfully does not mean experimentally validated.**",
        "",
        "No flag in the original mutating.json records distinguishes exactly",
        "16 exclusions. Filtering by input directory ordering would fabricate",
        "a paper selection. A reviewed model-specific JSON list is required.",
        "",
        "| Model | All prepared inputs |",
        "|---|---:|",
    ]
    lines += [f"| {model} | {count} |" for model, count in sorted(report["model_counts"].items())]
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit original FrameDiff RQ3 prepared variants, no GPU required")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    args = parser.parse_args()
    report = audit_source_variants()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    args.summary.write_text(markdown(report), encoding="utf-8")
    print(markdown(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
