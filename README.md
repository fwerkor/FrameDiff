# FrameDiff

Paper workspace for language-model framework differential experiments.

- `experiments/fullnet/`: full-network language-model differential workflow.
- `experiments/operator/`: operator-level framework differential experiments.
- `experiments/component/`: component-level framework differential experiments.
- `experiments/common/`: shared experiment utilities and model configs.

- `experiments/gpu/`: four native CUDA software stacks (PyTorch, DeepSpeed, Megatron-Core, Transformers/Accelerate), compatibility-preserving output, component traces, operator CUDA RQ1/RQ2, and explicit unsupported variant reporting. The new GPU code also includes a multi-GPU campaign scheduler and native reduced Baichuan/Grok implementations; see `experiments/gpu/README.md`.
