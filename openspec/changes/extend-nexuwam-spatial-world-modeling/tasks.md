## 1. Components

- [x] 1.1 Expose backbone, expert, world targets, offsets, weight and LoRA parameters in the paired recipe.
- [x] 1.2 Implement pooled and spatial targets, low-resolution RGB and aligned physical supervision with dynamics-only masking.
- [x] 1.3 Add tests and workstation commands. Record the exact library commit.

Implemented in [NexuLibrary 670166a8](https://github.com/NexuFed/NexuLibrary/commit/670166a8c650577995afa190362a8e1f3a4af2cb). All twelve changed Python sources compiled. A pre-construction check exercised scenario forwarding for three backbones × four experts × six individual targets and rejected six invalid parameter sets. These checks do not execute PyTorch, load weights or demonstrate Isaac behavior. The [recipe guide](https://github.com/NexuFed/NexuLibrary/blob/670166a8c650577995afa190362a8e1f3a4af2cb/configs/robotics/README.md#choose-a-nexuwam-backbone-expert-and-training-signals) includes the data requirements and proposed smoke commands.

## 2. Verify after the VLA experiments

- [ ] 2.1 Validate this change strictly. Establish independent worktrees, read the final grounding handoff, check prior jobs have settled, verify storage and lock dataset, inputs, budget, controls and split manifests.
- [ ] 2.2 Run CPU layer, window, accumulation, transfer and export regressions. Confirm padding, causality, action-only parity, frozen parameters, adapter gradients, checkpoint/resume and old recipe compatibility.
- [ ] 2.3 On installed builds smoke train each expert, each world target and each available backbone. Verify physical sidecars against recorded state. Compare exported actor with held-out offline outputs. Record any unsupported backend or missing labels honestly.

## 3. Experiments on ika-cluster

- [ ] 3.1 Recheck W0 compatibility and run matched W1–W4 learning curves with short pilots first.
- [ ] 3.2 Run W5–W6 with failure and matched clean controls. Run W7 in a compatible isolated environment after measuring memory. Keep independent jobs moving.
- [ ] 3.3 Compare experts, RGB, single physical terms and frozen versus LoRA on selected contrasts. Record per-update exposure, actual resources and negative results.
- [ ] 3.4 Score closed-loop behavior on paired families, replicate promising arms, export policies, verify Viser playback and archive metrics, videos, stage timings, run manifests and handoff. No merge or federation.
