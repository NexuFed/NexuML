## 1. Components

- [ ] 1.1 Expose backbone, expert, world targets, offsets, weight and LoRA parameters in the paired recipe.
- [ ] 1.2 Implement pooled and spatial targets, low-resolution RGB and aligned physical supervision with dynamics-only masking.
- [ ] 1.3 Add tests and workstation commands. Record the exact library commit.

## 2. Verify after the VLA experiments

- [ ] 2.1 Validate this change strictly. Establish independent worktrees, read the final grounding handoff, check prior jobs have settled, verify storage and lock dataset, inputs, budget, controls and split manifests.
- [ ] 2.2 Run CPU layer, window, accumulation, transfer and export regressions. Confirm padding, causality, action-only parity, frozen parameters, adapter gradients, checkpoint/resume and old recipe compatibility.
- [ ] 2.3 On installed builds smoke train each expert, each world target and each available backbone. Verify physical sidecars against recorded state. Compare exported actor with held-out offline outputs. Record any unsupported backend or missing labels honestly.

## 3. Experiments on ika-cluster

- [ ] 3.1 Recheck W0 compatibility and run matched W1–W4 learning curves with short pilots first.
- [ ] 3.2 Run W5–W6 with failure and matched clean controls. Run W7 in a compatible isolated environment after measuring memory. Keep independent jobs moving.
- [ ] 3.3 Compare experts, RGB, single physical terms and frozen versus LoRA on selected contrasts. Record per-update exposure, actual resources and negative results.
- [ ] 3.4 Score closed-loop behavior on paired families, replicate promising arms, export policies, verify Viser playback and archive metrics, videos, stage timings, run manifests and handoff. No merge or federation.
