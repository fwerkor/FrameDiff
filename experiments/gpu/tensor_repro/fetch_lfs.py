"""Fetch FrameDiff LFS objects straight from the ModelScope batch API.

``git lfs pull`` stalls behind a reference fetch that never returns on this
mirror, so this talks to the LFS endpoint directly: resolve the object id from
the local index, ask for an authorised download URL, then stream it to disk.
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

REPO = Path("/tmp/fdart")
BATCH = ("https://www.modelscope.cn/datasets/fwerkor/"
         "framediff-tensor-artifact.git/info/lfs/objects/batch")


def oid_of(path: str) -> tuple[str, int]:
    long_out = subprocess.run(["git", "lfs", "ls-files", "--long"], cwd=REPO,
                              capture_output=True, text=True, check=True).stdout
    size_out = subprocess.run(["git", "lfs", "ls-files", "--size"], cwd=REPO,
                              capture_output=True, text=True, check=True).stdout
    oid = None
    for line in long_out.splitlines():
        parts = line.split()
        if len(parts) >= 3 and parts[-1] == path:
            oid = parts[0]
            break
    if oid is None:
        raise SystemExit(f"not in the LFS index: {path}")
    scale = {"B": 1, "KB": 1e3, "MB": 1e6, "GB": 1e9, "TB": 1e12}
    size = 0
    for line in size_out.splitlines():
        if line.endswith(path):
            m = line.rsplit("(", 1)[-1].rstrip(")")
            num, unit = m.split()
            size = int(float(num) * scale[unit])
            break
    return oid, size


def link(oid: str, size: int) -> tuple[str, dict]:
    body = json.dumps({"operation": "download", "transfers": ["basic"],
                       "objects": [{"oid": oid, "size": size}]}).encode()
    req = urllib.request.Request(
        BATCH, data=body, method="POST",
        headers={"Content-Type": "application/vnd.git-lfs+json",
                 "Accept": "application/vnd.git-lfs+json"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        payload = json.load(resp)
    obj = payload["objects"][0]
    action = obj["actions"]["download"]
    return action["href"], action.get("header", {})


def fetch(rel: str, dest: Path) -> None:
    oid, size = oid_of(rel)
    if dest.exists() and dest.stat().st_size == size:
        print(f"[skip] {rel} already complete ({size} bytes)")
        return
    href, header = link(oid, size)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(href, headers=header)
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=120) as resp, tmp.open("wb") as fh:
        total = 0
        while True:
            chunk = resp.read(1 << 22)
            if not chunk:
                break
            fh.write(chunk)
            total += len(chunk)
    tmp.replace(dest)
    dt = time.time() - t0
    print(f"[ok] {rel} {total/1e6:.0f} MB in {dt:.0f}s ({total/1e6/dt:.1f} MB/s)")


def main() -> int:
    targets = sys.argv[1:]
    if not targets:
        raise SystemExit("usage: fetch_lfs.py <repo-relative-path>...")
    for rel in targets:
        dest = REPO / rel
        try:
            fetch(rel, dest)
        except Exception as exc:
            print(f"[fail] {rel}: {type(exc).__name__} {exc}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
