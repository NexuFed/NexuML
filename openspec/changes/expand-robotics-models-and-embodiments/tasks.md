# Tasks

Continue the deferred work from [the original checklist](../archive/2026-12-22-refactor-composable-robotics-scenarios/tasks.md). Source IDs refer to the pre-split change at `80964331`. Reuse existing code and measurements. Check off only independently verified outcomes.

## 1. Native model qualification (original 3.5 and 9)

- [ ] 1.1 Check LeWAM and Cosmo stage ownership, checkpoint continuation and export through the standard lifecycle. Verify supported stages with real inputs. Record inaccessible stages separately. Keep FLUX preflight and native 30 Hz mapping requirements visible.
- [ ] 1.2 Verify installed upstream interfaces, checkpoint access, licenses, processor assets and compute for each model independently. Keep one supported environment and explicit download consent. Preserve existing Cosmo and LeWAM.
- [ ] 1.3 Implement private FLUX 3 Action training and inference with the verified SO-101 checkpoint and encoders. Validate 30 Hz capture or justified conversion, history, target transforms, jaw and native decoding against upstream. Verify supported parameter-efficient updates.
- [ ] 1.4 Run FLUX fit, interrupted resume, export, fresh reload, Viser and independent scoring. Record action and supported forecast evidence. Leave blocked steps open if prerequisites fail.
- [ ] 1.5 Implement private Cosmos 3 Edge training and inference on a verified compatible embodiment. Validate conditioning, timing, masks, native objectives, adaptation, sampler and decoding against upstream.
- [ ] 1.6 Run Edge fit, interrupted resume, export, fresh reload, Viser and independent scoring. Verify intended updates, report supported prediction outputs separately and retain model-specific evidence.
- [ ] 1.7 For LeWAM and Cosmo separately, verify clean installation, original assets, interrupted stage restoration and standalone control. Compare supported forecasts with copy-last and changed-action controls. Preserve failed probes independently.

## 2. Robot qualification and transfer (original 5.2 and 10)

- [ ] 2.1 Validate AlohaMini assets, bimanual action groups, cameras and controllers. Implement pick-and-place, push, both stacking orders and handover with scripted positive and negative controls and held-out suites.
- [ ] 2.2 Preserve Franka reach. Add lift, region and tray placement, push and both stacking orders with verified control mappings, expert collection and independent success and failure tests.
- [ ] 2.3 Collect disjoint splits on both new robots. Run a specialist and multi-task recipe per robot through training, resume, export, play and scoring. Document coverage by task and measured failures.
- [ ] 2.4 Run centralized SO-101, AlohaMini and Franka training on common tasks. Verify representation sharing, per-embodiment routing and gradient isolation. Compare head-only and selective backbone adaptation to specialists on seen and held-out combinations, including retention.
- [ ] 2.5 Verify G1 locomotion, tracking and manipulation independently in simulation. Check motion references, controller timing, resets, asset failures, native metrics and distinct IK-Abs and Apple-to-Plate bindings.

## 3. Operator and acceptance evidence (original 12)

- [ ] 3.1 Extend the workstation and experiment guides with tested commands for each additional supported model and robot. Verify clean installs, playback, evaluation and prior operator checks without model-specific wrappers.
- [ ] 3.2 Extend the evidence matrix with immutable package identities, actual scores, blocked cases, failures and applicable D9 results. Keep forecast and control separate. Verify public wheels, companion tests, CI and strict validation. Preserve earlier evidence and the human merge hold.
