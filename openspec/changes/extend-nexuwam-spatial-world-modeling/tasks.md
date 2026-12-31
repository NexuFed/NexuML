## 1. Components

- [x] 1.1 Expose backbone, expert, world targets, offsets, weight and LoRA parameters in the paired recipe.
- [x] 1.2 Implement pooled and spatial targets, low-resolution RGB and aligned physical supervision with dynamics-only masking.
- [x] 1.3 Add tests and workstation commands. Record the exact library commit.

Implemented in [NexuLibrary 670166a8](https://github.com/NexuFed/NexuLibrary/commit/670166a8c650577995afa190362a8e1f3a4af2cb). All twelve changed Python sources compiled. A pre-construction check exercised scenario forwarding for three backbones × four experts × six individual targets and rejected six invalid parameter sets. These checks do not execute PyTorch, load weights or demonstrate Isaac behavior. The [recipe guide](https://github.com/NexuFed/NexuLibrary/blob/670166a8c650577995afa190362a8e1f3a4af2cb/configs/robotics/README.md#choose-a-nexuwam-backbone-expert-and-training-signals) includes the data requirements and proposed smoke commands.

## 2. Verify alongside the VLA experiments

- [ ] 2.1 Validate this change strictly. Use the existing grounding worktrees with one Git integrator. Read the latest handoff, verify worker storage and lock source, input, budget, controls and split manifests before dispatch.
- [ ] 2.2 Run CPU layer, window, accumulation, transfer and export regressions. Confirm padding, causality, action-only parity, frozen parameters, adapter gradients, checkpoint/resume and old recipe compatibility.
- [ ] 2.3 On installed builds smoke train each expert, each world target and each available backbone. Verify physical sidecars against recorded state. Compare exported actor with held-out offline outputs. Record any unsupported backend or missing labels honestly.
- [ ] 2.4 Verify single-view isolation with unchanged two-view targets, native grid support, relative XYZ sign and prompt alignment, measured contact and failed-transition masks. Test missing and corrupt labels.
- [ ] 2.5 Verify in-pod capacity with concurrent VLA reservations, durable writes, archive integrity and independent package reload.

## 3. Experiments on ika-cluster

- [ ] 3.1 Recheck W0 compatibility and run matched W1–W4 learning curves with short pilots first.
- [ ] 3.2 Run W6 independently against W4 with verified telemetry. Compare W5 failures against equal-budget clean dynamics. Run W7 in a compatible isolated environment after measuring memory. Keep independent jobs moving.
- [ ] 3.3 Compare W4 camera histories and 4 vs 8 grids separately. Run W8 rank 8 vs frozen W4. Screen experts and RGB separately. Record per-update exposure, actual resources and negative results.
- [ ] 3.4 Score closed-loop behavior on paired families, replicate promising arms, export policies, verify Viser playback and archive metrics, videos, stage timings, run manifests and handoff. No merge or federation.


## 4. Grounding follow-up

- [x] 4.1 Add selectable context views, same-frame relative XYZ labels and focused regression cases in [NexuLibrary a4cd189b](https://github.com/NexuFed/NexuLibrary/commit/a4cd189b3f3677a53ab2cad4bae1e0cbc3ecedeb). Eight Python files compiled and 96 scenario forwarding combinations passed with a stub trainer. Runtime checks remain in section 2.
- [ ] 4.2 Review paired VLA step-500 scores and DAgger versus ordinary tails before scaling. Report coverage by independent family, phase of failure and uncertainty across paired layouts.
