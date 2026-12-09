"""Run every MSA stage (baseline + perturb) for one shard of the campaigns.

The runner is re-invoked per stage so a crash cannot poison the next variant.
Each stage gets its own output/record directory in the NPU-compatible layout:

    <base>/rec/<model>/<variant>/msa-<phase>/
    <base>/out/<model>/<variant>/msa-<phase>/
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import time

BASE = "/home/yanzhou/cyh/gpu-repro"
WEIGHTS = "/data/yanzhou/fd/msa-weights-v2"
TOKENS = "/home/yanzhou/cyh/gpu-repro/msa-tokens-v2"
PROFILES = "/home/yanzhou/cyh/gpu-repro/profiles-v2"
DONE_MARKER = "training_log.csv"


def stage_dirs(model: str, variant: str, phase: str):
    tag = "msa-" + phase
    return (os.path.join(BASE, "rec", model, variant, tag),
            os.path.join(BASE, "out", model, variant, tag))


def acquire(gpu: int):
    """Serialise stages per GPU: two concurrent MindSpore graphs OOM the A6000."""
    import fcntl
    handle = open("/tmp/msa_gpu_%d.lock" % gpu, "w")
    fcntl.flock(handle, fcntl.LOCK_EX)
    return handle


def run_stage(name: str, phase: str, gpu: int, steps: int) -> str:
    model, variant = name.split("-", 1)
    rec, out = stage_dirs(model, variant, phase)
    if os.path.isfile(os.path.join(rec, DONE_MARKER)):
        return "already"
    os.makedirs(rec, exist_ok=True)
    os.makedirs(out, exist_ok=True)
    # MindSpore 2.2 segfaults on a second unrolled graph in one process, so each
    # iteration runs in a fresh process that inherits the previous step's weights.
    carry = f"/tmp/carry-{name}-{phase}.npz"
    if os.path.exists(carry):
        os.unlink(carry)
    base_cmd = (
        "cd /root && export LD_LIBRARY_PATH=/usr/local/cuda/lib64:/usr/lib/x86_64-linux-gnu && "
        f"CUDA_VISIBLE_DEVICES={gpu} /opt-conda/conda/bin/python /opt-msa/msa_arch.py "
        f"--profile /gpu-repro/profiles-v2/{name}.json "
        f"--state-dict /bank/msa-weights-v2/{name}.npz "
        f"--tokens /gpu-repro/msa-tokens-v2/{name}.npz "
        f"--meta /bank/bank-meta/{name}.json "
        f"--phase {phase} "
        f"--output /gpu-repro/out/{model}/{variant}/msa-{phase} "
        f"--records /gpu-repro/rec/{model}/{variant}/msa-{phase}"
    )
    env = dict(os.environ, GPU=str(gpu))
    proc = subprocess.run(["/bin/bash",
                           os.path.join(BASE, "one_stage.sh"),
                           model, variant, phase],
                          capture_output=True, text=True, timeout=5400, env=env)
    tail = (proc.stdout or "") + (proc.stderr or "")
    if proc.returncode == 0:
        # Rewrite into the NPU artifact layout immediately, so the completion
        # marker exists before the next variant starts.
        subprocess.run([sys.executable,
                        os.path.join(BASE, "convert_msa.py"),
                        "--model", model, "--variant", variant,
                        "--phases", phase],
                       capture_output=True, text=True, timeout=600)
    if proc.returncode != 0:
        os.makedirs(rec, exist_ok=True)
        with open(os.path.join(rec, "error.log"), "w", encoding="utf-8") as fh:
            fh.write(tail[-20000:])
        return "fail"
    return "ok"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--shards", type=int, default=1)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--steps", type=int, default=2)
    ap.add_argument("--phases", default="baseline,perturb")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    names = sorted(os.path.basename(p)[:-4] for p in glob.glob(WEIGHTS + "/*.npz"))
    only = "/tmp/ready.txt"
    if os.path.isfile(only):
        ready = {l.strip() for l in open(only, encoding="utf-8") if l.strip()}
        names = [n for n in names if n in ready]
    names = [n for n in names
             if os.path.isfile(os.path.join(TOKENS, n + ".npz"))
             and os.path.isfile(os.path.join(PROFILES, n + ".json"))]
    names = [n for i, n in enumerate(names) if i % args.shards == args.shard]
    if args.limit:
        names = names[:args.limit]
    phases = [p for p in args.phases.split(",") if p]
    counts = {}
    started = time.time()
    for idx, name in enumerate(names):
        for phase in phases:
            lock = acquire(args.gpu)
            try:
                outcome = run_stage(name, phase, args.gpu, args.steps)
            finally:
                lock.close()
            counts[outcome] = counts.get(outcome, 0) + 1
            if outcome == "fail":
                print("FAILED %s %s" % (name, phase), flush=True)
        if idx % 5 == 0:
            print("progress %d/%d %s %.0fs" % (idx, len(names), counts,
                                               time.time() - started), flush=True)
    print("MSA_SHARD_DONE %d %s %.0fs" % (args.shard, counts, time.time() - started))
    return 0


if __name__ == "__main__":
    sys.exit(main())
