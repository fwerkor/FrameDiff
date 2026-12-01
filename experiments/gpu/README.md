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

### CUDA parallel variants

The Ascend source tree and its historical results are unchanged. The CUDA matrix
adds its own parallel arms (generated at profile time, never written to
`experiments/mutated_config/`) and drops `parallel_tp1`, which cannot change
anything because the baseline is already TP=1:

| Variant | Topology |
|---|---|
| `gpu_parallel_dp2` / `dp4` / `dp8` | DP only, no tensor sharding |
| `gpu_parallel_tp2_dp4` | TP=2 x DP=4 |
| `gpu_parallel_tp4_dp2` | TP=4 x DP=2 |
| `gpu_parallel_tp8_dp1` | TP=8 x DP=1 |
| `gpu_parallel_tp2_dp4_sp` / `tp4_dp2_sp` | same TP topology with sequence parallel on |
| `gpu_parallel_pp2` / `cp2` / `ep2` | Megatron-Core layer / sequence / expert parallelism |

`micro_batch_size` stays at the ancestor value and DP multiplies it, so a
parallel mutation does not also change the effective global batch; the product
is recorded as `training.global_batch_size`. Sequence parallel is only exposed
inside a TP>1 topology, never as a TP=1 flag.

### Verified on hardware (8xA6000)

Ancestor training, two steps, every model on every stack — **48/48 PASS**:

| Framework | Result |
|---|---|
| pytorch-native (FSDP) | 12/12 |
| deepspeed (ZeRO-3) | 12/12 |
| transformers-accelerate (FSDP2) | 12/12 |
| megatron-core (sharded DDP) | 12/12 |

The three Hugging Face stacks agree exactly for eight of the twelve models
(qwen2 7.66505957, llama2 7.72452688, mixtral 7.60720301, ...); the remaining
four differ by at most 8.4e-05, from fp32 reduction order in DeepSpeed's
buffers. Megatron's numbers differ by design (its own kernel stack).

Measured parallel-training properties:

* one tensor-parallel group sees identical tokens while different DP groups see
  different ones (per-group token sums 37604 / 28210 / 31732 at TP=2 x DP=4);
* DP replicas hold identical parameters after an optimizer step
  (`dp_params_identical=true`);
* FSDP/ZeRO-3/Accelerate agree bit-for-bit with a single device
  (loss 7.66505957 at world=1, 2, 4 and 8);
* Accelerate really enters FSDP (`distributed_type=FSDP`, 21/21 parameters as
  DTensor, 0.5x local bytes on two ranks);
* Megatron's optimizer holds 1,180,288 of 2,360,576 parameter elements on two
  ranks (ratio 0.5), i.e. genuinely sharded;
* TP=2, TP=4 and TP=8 all complete one step with shared-ancestor alignment.

Every parallel arm also completes a **two-step** training run, which is what
exercises the optimizer update:

| Variant | Framework | Result |
|---|---|---|
| `tp2_dp4` | pytorch-native | PASS 7.66509533 |
| `tp4_dp2` | pytorch-native | PASS 7.66509628 |
| `tp8_dp1` | pytorch-native | PASS 7.66509533 |
| `tp2_dp4_sp` / `tp4_dp2_sp` | pytorch-native | PASS 7.66509533 / 7.66509628 |
| `dp2` / `dp4` | pytorch-native | PASS 7.66508150 / 7.66505575 |
| `tp2_dp4` | deepspeed (AutoTP) | PASS 7.66505575 |
| `tp2_dp4` | transformers-accelerate (DTensor) | PASS 7.66509533 |
| `pp2` / `cp2` | megatron-core | PASS 7.66505957 / 7.66505957 |
| `ep2` | megatron-core | PASS 7.63882637 (different router arithmetic) |

### Perturb phase under sharded parallelism

Perturbation is injected through an embedding output hook inside the normal
model forward. Both phases use the same input_ids path; the sharded backend
owns parameter materialization and the perturbation remains differentiable.
Calling the embedding separately and passing inputs_embeds bypassed this
lifecycle and caused the previous MaskBuffer materialization error.

On 8xA6000, Qwen2 smoke-scale ancestor baseline and perturbation passed two
steps on all four frameworks with component tracing enabled. PyTorch FSDP,
DeepSpeed ZeRO-3 and Accelerate FSDP2 produced identical first/second losses
(7.68019295 / 7.66505957 baseline, 7.68016911 / 7.66500950 perturb).
Megatron's baseline losses were 7.65378761 / 7.63882637 and perturb losses
7.65379524 / 7.63875675. The recorded mean absolute embedding delta was
approximately 1e-5 in every framework, confirming the hook really applied
the perturbation. These are smoke-scale qualification results, not the full
paper-scale matrix.

The single-node launcher also uses c10d rendezvous at 127.0.0.1:0 with an
explicit local address of 127.0.0.1. This avoids the free-port probe race
and the nonlocal-hostname rendezvous hang observed on unist2. Accelerate
was requalified with this launcher after an earlier EADDRINUSE failure.

An earlier revision of this document reported a two-step TP stall. That was a
diagnosis error: the harness ran the ancestor and the variant in one process,
and `train()` tears down the process group when it returns, so the second
`train()` call hung. Each stage must be its own process, which is how the
scheduler launches them. Running the arms separately, all of them pass.

**Parallelism policy:** ordinary configurations run fully sharded data
parallel across the eight-device budget (`dp=8`, `mode=fsdp`). FSDP all-gathers
full weights, performs the same GEMMs as a single device, and reduce-scatters
gradients, so it is *arithmetically identical* to single-device training and
stays comparable with historical numbers. Measured on an A6000: world=1,2,4,8
give loss 7.66505957 and grad norm 15.40066433/15.40066338 (reduction order
only).

Only an explicit launcher mutation selects model parallelism, and it keeps the
eight-device budget by spending the remainder on data parallelism:

| Mutation | Implementation | Frameworks |
|---|---|---|
| `parallel_tp2/4` | real tensor sharding | Megatron-Core native; `pytorch-native`/`transformers-accelerate` via torch DTensor; `deepspeed` via AutoTP |
| `parallel_data_parallel_2` | data parallelism | all four |
| `parallel_pipeline_parallel_2` | Megatron layer schedule | Megatron-Core only |
| `parallel_context_parallel_2` | Megatron sequence sharding | Megatron-Core only |
| `parallel_expert_parallel_2` | Megatron all-to-all expert dispatch | Megatron-Core only |

Tensor parallelism is **never** substituted by FSDP: it changes which GEMMs
execute and how results reduce, so TP results form a separate result set and
are not mixed with FSDP or single-device numbers. TP logits match the
single-device reference to 3.6e-07 (TP=2) and 4.2e-07 (TP=4).

By default the eight-card campaign schedules **up to 8 concurrent jobs**
(--workers 8). Workers are a concurrency ceiling, not a forced allocation:
the scheduler reserves the true TP/PP/EP/CP/DP GPU count for every job and
never assigns the same card to two active jobs. A GPU-consuming job can occupy
multiple slots, reducing the number of simultaneous jobs. Set --workers
explicitly only when a smaller capacity or a different hardware setup requires
it.

## Single-command eight-GPU full-network campaign (recommended)

After exclusive ownership of all requested NVIDIA GPUs is confirmed, run
one command at the repository root. No separate manifest or scheduler commands
are needed:

    DS_BUILD_OPS=0 python -m experiments.gpu.campaign --root /large-disk/framediff-four-stack --gpus 0,1,2,3,4,5,6,7 --steps 2 --trace-components

The command freezes all 12 original model families (546 original configs,
including ancestors), audits the source-tree mutation count, verifies all
four native Python environments, refuses occupied GPUs, runs the CPU
constructor preflight, schedules ancestor-before-variant baseline and
perturbation training, then produces status/analysis reports. The --root
directory contains the same output/ and records/ trees as Ascend.
Frozen plans, environment locks and preflight reports live under records/plan/.
Repeating the identical command resumes interrupted training. Code,
input or frozen-parameter changes require a new root, so old results cannot
be silently mixed. Concurrent launches into one root are prevented by a lock.

For dry-run preflight (no GPU imports, allocation or training), append
--dry-run to the command. For a verified research selection, use
--selection-file /path/to/reviewed-selection.json to replace the default
all-original-inputs matrix. Use --require-all-supported to make the command
refuse any task matrix containing unsupported mappings before touching GPUs.

Important limitations: The orchestration covers the GPU full-network
four-stack campaign, including available component-output hooks via
--trace-components. It does not run separate operator-level or historical
Ascend PTA/MSA experiment families. On 2026-11-30 the original four-stack
matrix has **1,594 statically mapped** and **782 unsupported** jobs. Every
remaining unsupported job is attributed to one of three objective reasons and
recorded with that reason; none of them is executed and none is presented as a
PASS:

- **NO_OP** (828): the original mutation leaves every effective field equal to
  the ancestor, so baseline and perturbation would be numerically identical.
- **INAPPLICABLE** (483): the requested primitive does not exist in that stack
  (Megatron-only fused kernels on HF, or PP/EP/CP outside Megatron).
- **MLA inactive** (44): the frozen DeepSeek source sets
  `multi_latent_attention=False`, so latent-projection mutations cannot reach a
  faithful GPU graph.

Two training steps are the scientific
minimum to observe optimizer hyperparameter effects, not a converged
loss trajectory. Set a longer --steps value for rigorous curves, from
the first run onward. Occupancy checks cannot detect other operators who
will launch conflicting jobs later; reserve the eight GPUs exclusively.

The preinstalled unist2 isolated environment, if still present, allows the
following copy-paste command without any manual Python package preparation:

    cd /home/yanzhou/cyh/framediff-formal-20261129/src && DS_BUILD_OPS=0 /home/yanzhou/cyh/framediff-formal-20261129/env/python312/bin/python -m experiments.gpu.campaign --root /home/yanzhou/cyh/framediff-formal-20261129/full-campaign --gpus 0,1,2,3,4,5,6,7 --steps 2 --trace-components

Do not launch it while the other ConfigFuzz eight-GPU campaign is active.
The same one-line command can be reused for safe resume. The source directory
must contain the matching main revision; do not update code in-place midway
through a frozen campaign.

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

## Output contract: the original Ascend full-network layout

The single-command CUDA campaign uses only output/ and records/ at its
result root. Four backend names replace the old pta/msa training names;
the model/variant/training directory levels are otherwise unchanged:

    <run-root>/
    ├── output/
    │   └── qwen2/
    │       ├── shared_weight.pytorch-native.pth
    │       ├── shared_weight.megatron-core.pth
    │       └── ancestor/
    │           ├── pytorch-native-baseline/final_output.pt
    │           ├── pytorch-native-perturb/final_output.pt
    │           ├── deepspeed-baseline/final_output.pt
    │           ├── deepspeed-perturb/final_output.pt
    │           ├── megatron-core-baseline/final_output.pt
    │           ├── megatron-core-perturb/final_output.pt
    │           ├── transformers-accelerate-baseline/final_output.pt
    │           └── transformers-accelerate-perturb/final_output.pt
    └── records/
        ├── qwen2/
        │   └── ancestor/
        │       ├── status.json
        │       └── <framework>-baseline/
        │           ├── config.json
        │           ├── mutating.json
        │           ├── mutated_config.yaml
        │           ├── run.sh
        │           ├── runtime.log
        │           ├── execution.csv
        │           ├── training_log.csv
        │           ├── trace_index.jsonl
        │           ├── runtime_environment.json
        │           └── status.json
        ├── analysis/
        │   ├── data/summary.json
        │   ├── summary.md
        │   └── report.html
        └── plan/
            └── manifest.json

As with Ascend, output/ holds actual tensors; records/ holds logs,
training/execution CSVs, source configurations, trace index, model-variant
status and analysis. final_output.pt is recognized by the original
full-network result validator; execution.csv and training_log.csv contain
the original Iteration and Loss columns, plus CUDA measurements.
Additional traced components, if requested, are stored in their stage's
output/ directory and indexed in trace_index.jsonl. Component-level RQ1/RQ2
companion metrics live in records/res/component_level/ within the same root
rather than creating an extra top-level directory.

Necessary differences: each framework has a distinct native weight layout
and therefore its own shared_weight.<framework>.pth. Megatron samples
loss probes rather than a full logits tensor; this is explicitly marked
in trace_index.jsonl. Tensor data unavailable from a framework are never
fabricated. Old completed CUDA sampled_output.pt/step.csv/result.csv stages
remain resumable, but new runs only write unified filenames.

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
On two RTX3090s, Megatron TP=2, PP=2, DP=2, Mixtral EP=2, and now
**Qwen2 CP=2** have passed reduced-model baseline plus perturbed training.
The CP implementation uses a local differentiable PyTorch SDPA all-gather of
KV with Megatron double-ended context partitioning and absolute causal
attention masks, avoiding an unavailable Transformer Engine binary.
The CP operator has also passed a two-process forward/gradient equality test
against whole-sequence SDPA. CP=2 is qualified at two-card smoke scale only,
with TP=PP=EP=1; 4/8-card mixed topology and paper-scale results require
their own acceptance tests.

### Expanded native CUDA implementation, 2026-11-29

Actual fused RoPE forward/backward uses a dedicated Triton CUDA kernel
with checked exact split-half VJP. It is wired into Qwen2, Qwen3, Llama,
Yi, CodeLlama, Mixtral and the custom Grok native attention graphs.
The code adapts native Hugging Face 4.x and 5.x attention forwards without
changing model state_dict keys, and restores module dispatch on exceptions.
GLM interleaved/partial RoPE, Pangu learned-absolute, Baichuan ALiBi, HF
DeepSeek MLA and Megatron's separate kernel are not misrepresented as the
same RoPE operation. Actual GPU acceptance on unist1 passed a direct
forward/gradient comparison and two-step baseline/perturb on Qwen2, Yi,
Mixtral and Grok. The per-frame output and gradients were checked on CPU
for Llama variants as well.

Triton fused SwiGLU activation-and-product forward/backward is now
available for seven applicable model presets on PyTorch, DeepSpeed and
Accelerate, with real CUDA fusion and analytic autograd (not a backend flag).
The original "fusion off" mutation cannot produce a single-factor change
from the already-unfused ancestor, and remains classified as NO_OP. On free
unist1 RTX3090, an actual CUDA test passed and two-step fused baseline/
perturb trials passed for Qwen2, GLM4 and Baichuan2. Triton is required
only for the fused ON variant on CUDA.

The original prepared Mixtral ancestor has nonzero router auxiliary loss
coefficient 0.02. HF's default silently disabled its routing loss; we now
enable native Mixtral router supervision with exactly that coefficient.
Coefficient 0, coefficient 0.01, and explicit balancing disabled are
independent model training loss variants, checked against the exact auxiliary
loss equation on HF4 and HF5 and through real RTX3090 baseline/perturb
training. Grok and Mixtral also support the original added two shared
experts structural mutation (real trainable dense gated FFNs beside routed
experts), including native Megatron Mixtral shared expert configuration.
Both frameworks and both model families passed actual small-scale GPU
baseline/perturb trials for the shared expert variant. New expert weights
are structural additions and must not be called fully ancestor-aligned.

The full-network GPU code now includes true input-/post-layer and final
RMSNorm-to-LayerNorm transitions, per-Q/K-head normalization, native ungated
MLPs across the Baichuan, Yi, GLM, Pangu, and DeepSeek FFN variants,
selective activation-only recomputation, and a native ATen rms_norm route
distinct from decomposed Hugging Face RMS norm. These are actual forward
and backward graph operations; model construction was tested on CPU, including
loss/gradient comparisons. Fused ATen RMSNorm does not claim identity to
NVIDIA Transformer Engine fused kernels.

Megatron-Core also now uses source-correct RoPE theta and position-embedding
type, source-correct SwiGLU versus GELU, RMSNorm versus LayerNorm, and native
Q/K norm. Qwen3 (rotary) and Pangu (learned absolute) each passed two-step
baseline/perturb training on unist1's RTX3090 in one-GPU and TP=2 modes,
including the native uniform full-layer checkpoint variant. DeepSeek's
original prepared source has multi_latent_attention=false; the native
Megatron path faithfully uses the prepared non-MLA GPT+MoE layer spec and
passed two-step RTX3090 baseline/perturb training with pre-softmax router,
auxiliary coefficient and periodic MoE-layer mutations.

**Research caution**: the existing Hugging Face DeepSeek-V3 binding enables
MLA while the prepared Megatron DeepSeek source does not. Pangu's GPT2 HF
binding also does not reproduce the native GQA head grouping. Successful
execution on those reduced bindings is NOT evidence of a mathematically
matched four-framework graph. These issues still need faithful graph
equivalence and comparison-level validation before publication. Similarly,
many original Ascend/Megatron-only optimizations have no operative effect
with FP32, TP=1 or an HF model and must remain explicit UNSUPPORTED/no-op,
not be transformed into fake PASS outcomes.

The complete offline manifest audits 546 original prepared input directories
(534 mutation directories + 12 ancestors) across four GPU stacks:
**2,184 logical training jobs** and **4,368 baseline/perturb stages**.
As of 2026-12-01, 1,594 have a native implementation mapping (366 PyTorch,
402 DeepSpeed, 448 Megatron, 378 Accelerate) and 782 are reported UNSUPPORTED.
The CUDA matrix now carries **594 variants per framework** (2,376 logical jobs):
471 retained Ascend inputs plus 123 CUDA-only parallel variants, because the
original `parallel_tp1` was a no-op (the baseline is already TP=1) and there was
no TP=8 arm.
These are static mappings and NOT counts of completed numerical tests. The
previous TP=8 policy blocked most of the matrix for a capability FSDP already
provides bit-exactly; ordinary configurations now run FSDP across the device
budget and only explicit mutations request model parallelism.
The previously cited 518 valid variants have
no verifiable selection list in the current repository; all 534 original
prepared mutation directories are retained;
the manifest does not guess which 16 were excluded.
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

### Prepare the eight-card manifest without using GPUs

    python -m experiments.gpu.manifest --all-variants --scale paper       --gpus 0,1,2,3,4,5,6,7       --output /workspace/framegpu-paper/preflight/manifest.json       --summary /workspace/framegpu-paper/preflight/summary.md

Then verify scheduling against that frozen manifest without launching jobs:

    python -m experiments.gpu.scheduler       --frozen-manifest /workspace/framegpu-paper/preflight/manifest.json       --dry-run       --output-root /workspace/framegpu-paper/output       --records-root /workspace/framegpu-paper/records

### Start only after the eight A6000s are released for exclusive use

    python -m experiments.gpu.scheduler       --frozen-manifest /workspace/framegpu-paper/preflight/manifest.json       --framework-env /path/to/framework-env.json       --output-root /workspace/framegpu-paper/output       --records-root /workspace/framegpu-paper/records --resume

The scheduler checks nvidia-smi occupancy before allocating GPUs, reserves
disjoint device subsets for concurrent tasks and refuses unexpected device
memory use unless --allow-busy was explicitly supplied. Never run this on
another person's occupied server. The full code/input SHA fingerprint,
manifest SHA fingerprint and stage runtime environments are preserved.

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
- CP=2 passed Qwen2 2x3090 smoke with pure PyTorch SDPA; paper-scale, CP/TP
  combinations, specialized Megatron Baichuan/Grok variants and eight-GPU
  topology need separate qualification.
- The CUDA operator-level reproduction uses PyTorch's operator registry and
  must not be counted as four independent operator-level implementations.


## Reproducible stage metadata

Every successful stage stores runtime_environment.json in
records/<model>/<variant>/<framework>-<phase>/, including exact Python,
torch, CUDA, device, framework package, input-file SHA and code SHA values.
A stage refuses to execute a profile when the source code or original YAML/JSON
has changed after its manifest was frozen. Resume does not accept a bare
status=PASS without the corresponding output and metrics files.

The full results retain historical output/, records/ and res/ levels. The
CUDA campaign is a distinct experiment and cannot be merged numerically
with uncalibrated Ascend PTA/MSA observations.

## CPU-only coverage preflight

For early detection of architecture/shape problems before allocating the
eight A6000 cards, run:

```bash
CUDA_VISIBLE_DEVICES='' python -m experiments.gpu.validate_models \
  --models all --scale smoke \
  --output /workspace/framegpu-preflight/model-constructor-report.json
```

This explicitly constructs and forwards every statically supported
PyTorch-native model profile on CPU (the same underlying model is used by
DeepSpeed and Accelerate). It does not substitute for native distributed
Megatron validation or full numerical CUDA runs. On 2026-11-18,
**189/189** candidate native model configurations passed the short CPU
forward/finite-loss preflight. Runtime evidence on unist1:
`/workspace/FrameDiff-CPU-full-preflight/results.json`.

All new GPU stages require runtime_environment.json, training_log.csv,
execution.csv, trace_index.jsonl and final_output.pt before
a PASS or resume can be accepted. The frozen manifest has both
per-task and manifest-wide SHA-256 checks.


### Research validity of optimizer variations

A training iteration logs loss before its optimizer update. Consequently,
one-step runs cannot test train_lr_1e_3 or train_weight_decay_0 effects on
the observed loss. The paper campaign enforces at least two steps;
one-step calibration runs must use --scale smoke. For trustworthy trajectory
comparisons, increase --steps and report convergence curves rather than
interpreting one post-update loss as a fully converged outcome.

### Model-specific reviewed source selection

A researcher may provide a reviewed JSON mapping of original model names to
specific prepared variant names. Each model's list must begin with "ancestor".
Example (this is only an example, not a claimed 518-variant research selection):

    {
      "qwen2": ["ancestor", "train_lr_1e_3"],
      "grok1": ["ancestor", "train_weight_decay_0"]
    }

Write it to reviewed-selection.json and freeze a corresponding campaign:

    python -m experiments.gpu.manifest --selection-file reviewed-selection.json       --scale paper --steps 2 --output /path/to/manifest.json

The scheduler accepts that exact model-specific frozen manifest. No arbitrary
16-variant exclusions are introduced to reconcile the previously cited 518
number with 534 actual generated mutations.

Source metadata audit (no GPU):

    python -m experiments.gpu.reconcile_variants       --output /path/to/rq3-source.json       --summary /path/to/rq3-source.md
