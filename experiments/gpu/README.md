# FrameDiff: CUDA experimental workflow (four real software stacks)

The historical Ascend PTA/MSA path in `experiments/{operator,component,fullnet}/` is unchanged.
The CUDA campaign uses:

- `pytorch-native`: PyTorch/CUDA native training and DDP;
- `deepspeed`: DeepSpeed engine with ZeRO-1 and native `backward/step`;
- `megatron-core`: native Megatron-Core `GPTModel`, TP, and NCCL;
- `transformers-accelerate`: Hugging Face model plus native Accelerate `prepare/backward`.

Do not mix the GPU results with Ascend PTA/MSA in numerical claims.
Model and variant support is **fail-closed**: unsupported native architectures,
Ascend-only flags, and unavailable distributed paths produce `UNSUPPORTED` in
`status.json`, not a synthetic PASS. The *smoke* workload is a reduced model
to verify integration; use `--scale paper` for the model configuration scale
used in the ICSE artifact.

## Run

Start at repository root:

```bash
python -m experiments.gpu.run models
python -m experiments.gpu.run variants --models qwen2
python -m experiments.gpu.run run --models qwen2 --frameworks all --scale smoke --dry-run
python -m experiments.gpu.run run --models qwen2 --frameworks pytorch-native --scale smoke --steps 2 --trace-components
python -m experiments.gpu.run run --models all --frameworks all --all-variants --scale paper --resume
python -m experiments.gpu.run analyze
```

The `--max-variants` option is only for qualification. Use `--resume` to skip
completed stage outputs; different workload scales **must be assigned separate
output roots**, since a smoke-scale PASS does not qualify a paper-scale run:

```bash
python -m experiments.gpu.run run --models qwen2 --frameworks all --scale smoke \
  --output-root /workspace/framediff-smoke/output \
  --records-root /workspace/framediff-smoke/records
```

The native runtime requires CUDA, Python and the selected framework dependencies:
`torch`, `transformers`, `accelerate`, `deepspeed`, `megatron-core`, `PyYAML`.
Each framework can be qualified independently using `--frameworks` and `--python`.
For TP=2/4, launchable `megatron-core` stages use real NCCL process groups and
reserve as many local GPUs as the requested topology. Running a single process
with a pretend TP setting is prohibited.

## Output contract: identical directory levels to original artifact

```text
experiments/fullnet/
├── output/
│   ├── qwen2/
│   │   ├── shared_weight.pytorch-native.pth
│   │   └── ancestor/
│   │       ├── pytorch-native-baseline/sampled_output.pt
│   │       ├── pytorch-native-preturb/sampled_output.pt
│   │       ├── deepspeed-baseline/sampled_output.pt
│   │       ├── deepspeed-preturb/sampled_output.pt
│   │       ├── megatron-core-baseline/sampled_output.pt
│   │       └── transformers-accelerate-baseline/sampled_output.pt
└── records/
    ├── qwen2/ancestor/<framework>-<baseline|preturb>/
    │   ├── config.json
    │   ├── mutating.json
    │   ├── mutated_config.yaml
    │   ├── runtime.log
    │   ├── status.json
    │   ├── step.csv
    │   ├── result.csv
    │   └── trace_index.json
    └── analysis/
        ├── data/summary.json
        └── summary.md
```

Original `pta-baseline` / `msa-baseline` and their files are not modified.
CUDA operator-level RQ1/RQ2 uses the original 47-operator PyTorch registry and
saves into the same `res/operator_level/{rq1_diff,rq2_meta}/` levels, using
`pytorch-native` file suffixes:

```bash
python -m experiments.gpu.operators --iterations 10 --sigmas 1e-7,1e-6,1e-5,1e-4
```

The original `flash_attention` registry entry is skipped unless a real backend
is supplied. Other operators execute on CUDA and produce an operator
`rq2_meta/cuda-operator-metrics.csv` with numerical deltas. Do not mistake
these PyTorch CUDA low-level results for independent Megatron/DeepSpeed
operator implementations.

`--trace-components` captures real model modules for each selected native
framework, under the historical component `res/` structure:
`res/component_level/rq1_diff/<component>/<model>/<variant>/...` and
`res/component_level/rq2_meta/<component>/sigma_<eps>/<model>/<variant>/...`.
Per-stage `component_metrics_step_NNN.csv` stores the corresponding numerical
differences. It is off unless explicitly requested, because full-length
output-layer tensors can be extremely large.

## Numerical validity

The same framework and architecture use a fixed random seed and an
ancestor initialization checkpoint. A shape-changing mutation may not admit
strict checkpoint loading: its result reports
`seed-initialized-structure-changed` and MUST NOT be counted as a
weight-aligned comparison. Each phase emits actual logits-probe tensors
(or a Megatron loss probe) and training-step metrics; it is NOT equivalent
to the historical full intermediate-tensor dump. The HF path perturbs
input embedding activations by `+epsilon`; the Megatron path injects
the same epsilon at its embedding output hook. These sites are recorded
per stage, and full cross-framework alignment must not be inferred.

## Current native architecture and runtime coverage

The PyTorch, DeepSpeed and Accelerate paths construct all 12 prepared model families.
Baichuan2 and Grok-1 now have separate local reduced-configuration implementations
(ALiBi, NormHead, packed QKV / RoPE, gated MoE respectively). Their official
checkpoints and all architecture-specific optimizations have not been validated.

Megatron-Core retains a native GPTModel mapping for Qwen2, Llama-family and
Mixtral; it does not substitute the GPTModel for Baichuan2/Grok1/DeepSeek-V3.
On two RTX3090s, Megatron TP=2, PP=2, DP=2 and Mixtral EP=2 each passed
baseline plus perturbed training. CP=2 remains unsupported: the installed
native attention backend requires CP=1, and the Transformer Engine backend
is not available as a compatible binary in this environment.

A static audit of 546 original prepared variants flags 194 per framework as
potentially executable on PyTorch, DeepSpeed and Accelerate, and 92 on
Megatron. These are static mappings, NOT counts of passed numerical tests.
Other original variants remain UNSUPPORTED rather than silently ignored.

## Resource-aware GPU campaign scheduler

Use the dedicated Python module experiments.gpu.scheduler, which enforces
ancestor-before-variant ordering, disjoint physical GPU assignments,
per-framework Python environments, resume checkpoints, GPU busy checks,
and historical output/, records/ and res/ directory naming.

The --framework-env argument accepts a JSON mapping from each framework name
to a Python interpreter and optional PYTHONPATH. Example:

    {
      "pytorch-native": {"python": "/env/pytorch/bin/python"},
      "deepspeed": {"python": "/env/deepspeed/bin/python"},
      "megatron-core": {
        "python": "/env/megatron/bin/python",
        "pythonpath": "/path/to/Megatron-LM"
      },
      "transformers-accelerate": {"python": "/env/accelerate/bin/python"}
    }

Example CLI from repository root:

    python -m experiments.gpu.scheduler       --models all --frameworks all --all-variants       --scale smoke --steps 2 --gpus 0,1,2,3 --workers 2       --framework-env /path/to/framework-env.json       --output-root /workspace/framegpu-smoke/output       --records-root /workspace/framegpu-smoke/records --resume

For a paper-scale campaign, select --scale paper with SEPARATE output and
records roots. The tool writes campaign_plan.json, scheduler_status.json,
individual scheduler logs, and the fullnet analysis files under
records/analysis/. Failure or unsupported status is not evidence of success.

## Evidence and limits

- Qwen2 native four-stack training baselines and perturbations passed on RTX3090.
- Baichuan2, Grok-1 and the other ten configurations have passed reduced-scale
  PyTorch/CUDA baseline and perturbation training; Baichuan2/Grok1 additionally
  passed DeepSpeed and Accelerate baseline/perturbation smoke tests.
- The Qwen2 prepared paper-scale baseline passed on a single RTX3090.
- Full 546-variant paper-scale evaluation is NOT completed.
- Distinct framework graphs, initial weights and operator boundaries must be
  matched before drawing cross-framework numerical-equivalence conclusions.
- CP=2, specialized native Megatron Baichuan/Grok variants, and combined
  distributed topologies require separate implementation and qualification.
- The CUDA operator-level reproduction uses PyTorch's operator registry and
  must not be counted as four independent operator-level implementations.
