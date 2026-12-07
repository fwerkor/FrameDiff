#!/usr/bin/env python3
"""Rewrite Ascend-only device strings in a MindSpeed checkout so it runs on CUDA.

MindSpeed hard-codes ``device="npu"`` and ``device_type="npu"``.  torch parses
device strings inside C++, before any Python hook can rewrite them, so the call
sites have to be changed at the source.

The rewrite is deliberately narrow.  Only string literals that are *device
specifications* are touched:

    device='npu'          -> device='cuda'
    device="npu"          -> device="cuda"
    device_type='npu'     -> device_type='cuda'
    torch.device('npu')   -> torch.device('cuda')
    'npu:N'               -> 'cuda:N'

Comments, docstrings and unrelated identifiers are left alone.  Every change is
recorded so the patch can be reviewed or reverted.

Usage:
    python patch_device_strings.py /path/to/MindSpeed [--apply]
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

# ``device`` / ``device_type`` keyword arguments bound to an npu literal.
KWARG_PATTERNS = [
    # device='npu'   device="npu"   device = 'npu'
    (re.compile(r"""(?P<pre>\bdevice\s*=\s*)(?P<q>['"])npu(?P=q)"""), r"\g<pre>\g<q>cuda\g<q>"),
    # device_type='npu'
    (
        re.compile(r"""(?P<pre>\bdevice_type\s*=\s*)(?P<q>['"])npu(?P=q)"""),
        r"\g<pre>\g<q>cuda\g<q>",
    ),
    # torch.device('npu')  /  torch.device("npu:N")
    (
        re.compile(r"""(?P<pre>torch\.device\(\s*)(?P<q>['"])npu(?::(?P<idx>\d+))?(?P=q)"""),
        lambda m: f"{m.group('pre')}{m.group('q')}cuda"
        + (f":{m.group('idx')}" if m.group("idx") else "")
        + m.group("q"),
    ),
    # Bare assignment used by MindSpeed's mask helpers: device = 'npu'
    (
        re.compile(r"""(?P<pre>^\s*device\s*=\s*)(?P<q>['"])npu(?P=q)""", re.MULTILINE),
        r"\g<pre>\g<q>cuda\g<q>",
    ),
]

# String literals that are compared against a device type.
COMPARE_PATTERNS = [
    (
        re.compile(r"""(?P<q>['"])npu(?P=q)(?=\s*(?:==|!=))"""),
        r"\g<q>cuda\g<q>",
    ),
]


def patch_text(text: str) -> tuple[str, int]:
    """Return the rewritten text and the number of replacements made."""
    total = 0
    for pattern, replacement in KWARG_PATTERNS + COMPARE_PATTERNS:
        text, count = pattern.subn(replacement, text)
        total += count
    return text, total


def iter_python_files(root: Path):
    for path in sorted(root.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        yield path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="MindSpeed repository root")
    parser.add_argument(
        "--apply",
        action="store_true",
        help="write the changes (default: dry run)",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=None,
        help="write a JSON record of every modified file",
    )
    args = parser.parse_args()

    if not (args.root / "mindspeed").is_dir():
        print(f"error: {args.root} does not look like a MindSpeed checkout", file=sys.stderr)
        return 2

    records = []
    total = 0
    for path in iter_python_files(args.root):
        original = path.read_text(encoding="utf-8")
        updated, count = patch_text(original)
        if count == 0:
            continue
        total += count
        records.append(
            {
                "file": str(path.relative_to(args.root)),
                "replacements": count,
            }
        )
        if args.apply:
            path.write_text(updated, encoding="utf-8")

    mode = "applied" if args.apply else "dry-run"
    print(f"{mode}: {total} device literal(s) across {len(records)} file(s)")
    for record in records:
        print(f"  {record['replacements']:3d}  {record['file']}")

    if args.report:
        args.report.write_text(
            json.dumps({"mode": mode, "total": total, "files": records}, indent=2),
            encoding="utf-8",
        )
        print(f"report written to {args.report}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
