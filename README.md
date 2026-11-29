# FrameDiff

Paper workspace for language-model framework differential experiments.

- `experiments/fullnet/`: full-network language-model differential workflow.
- `experiments/operator/`: operator-level framework differential experiments.
- `experiments/component/`: component-level framework differential experiments.
- `experiments/common/`: shared experiment utilities and model configs.

- `experiments/gpu/`: four native CUDA software stacks (PyTorch, DeepSpeed, Megatron-Core, Transformers/Accelerate), compatibility-preserving output, component traces, operator CUDA RQ1/RQ2, and explicit unsupported variant reporting. The new GPU code also includes a multi-GPU campaign scheduler and native reduced Baichuan/Grok implementations; see `experiments/gpu/README.md`.

## GPU four-stack campaign

Start the four-stack full-network experiment plan with one command
from the repository root (on a machine with the four framework packages and
exclusive access to the requested NVIDIA GPUs):

    DS_BUILD_OPS=0 python -m experiments.gpu.campaign --root /large-disk/framegpu-full --gpus 0,1,2,3,4,5,6,7 --workers 2 --steps 2 --trace-components

Append --dry-run to prepare and validate the entire 2,184-job manifest
without using GPUs. Repeating the same command resumes completed stages.
The original 534 mutation inputs are all included; semantic CUDA mappings
remain unsupported for some tasks, which are reported explicitly. Full setup,
limits and exact unist2 example: GPU README in experiments/gpu/README.md.
