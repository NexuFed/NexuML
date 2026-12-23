# Tasks

## 1. Independent external control

- [ ] 1.1 Resolve SO101-Lab's supervised easy-task revision and available artifacts. Compare USD/URDF, task, jaw mapping, cameras, data, prompt delivery and scoring with the private SO-101 setup.
- [ ] 1.2 Attempt the external supervised fit and native evaluation in isolation. Record reproduction level, blockers, commands and measured scores. Compare a compatible data slice through NexuML when available. Keep this track independent of §§2–5.

## 2. Shared NexuML components

- [ ] 2.1 Extend the existing typed scheduler and Lightning wiring for optimizer steps. Test accumulation, boundary LR values, resume, invalid units and unchanged legacy epochs.
- [ ] 2.2 Resolve LeRobot Hub IDs and URLs via the existing cache and fetch authorization. Test equivalence to a local v3 snapshot, immutable resume, missing files, offline reuse and unchanged local/Lance behavior.
- [ ] 2.3 Verify a real published LeRobot dataset through the standard training path without Isaac. Test incompatible views and action semantics. Prove native SmolVLA loss and accumulated update parity on unequal valid lengths.

## 3. Private NexuLibrary scenario

- [ ] 3.1 Extend existing SO-101 sensors and dataset contracts to preserve rectangular images. Inspect synchronized overhead/wrist recordings, padding and object visibility. Cover old square-camera configurations.
- [ ] 3.2 Validate continuous jaw capture and replay against binary control on matched starts. Test intermediate positions, arm equivalence, physical retention, reset, export and rejection of incompatible packages.
- [ ] 3.3 Compose the shared two-tray scene and prompts. Verify containment, stable release, wrong-object, wrong-tray, held, timeout and collision controls. Confirm legacy predicates remain unchanged.
- [ ] 3.4 Preflight IK for both destinations and side permutations. Collect paired training data, audit diversity, failures and disjoint split ancestry. Verify finalized windows against recordings and independent native replay.

## 4. Supervised training and independent scoring

- [ ] 4.1 Screen execution strides on the compatible retained checkpoint. Record a frozen plan for live development panels, budget, controls, independent sampler streams and stop criteria.
- [ ] 4.2 Run pretrained, specialist and balanced pooled comparisons with the existing scenario and trainer. Verify text at the actor, active parameter groups, actual LR, optimizer updates and per-task exposures.
- [ ] 4.3 Score each candidate on paired layouts with canonical, paraphrased and fixed-prompt controls. Report wrong destinations, side bias, stage failures, both-correct pairs and per-instruction native success.
- [ ] 4.4 Extend to object choice and trained combinations. Score the locked blue-to-purple combination separately without tuning on it.
- [ ] 4.5 Compare specialists and a shared export for placement, both stacking orders and push once earlier controls pass. Preserve native skill-specific scoring and report gaps explicitly.

## 5. Reproduction and qualification

- [ ] 5.1 Verify installed collect, train, resume, export, paced play and independent evaluate from a clean environment. Check one real resumed update and checkpoint/package parity. Provide short scenario commands and companion revisions for a second operator.
- [ ] 5.2 Freeze the candidate and run independent qualification per design. Report per-seed floors, paired uncertainty, controls, artifacts and failures. Keep unmet learning criteria open even when the CLI passes.
- [ ] 5.3 Run focused regressions, public/private package isolation and strict OpenSpec validation. Keep only reviewed reusable components and successful examples in production. Verify retained evidence before cleaning campaign-owned scratch files.
