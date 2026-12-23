# Design

## Context

Continue from the [original evidence](../archive/2026-12-22-refactor-composable-robotics-scenarios/implementation.md) at the split. Preserve prior measurements, failed probes, Franka lift controls and AlohaMini preflight. Recheck current code before adding anything. Reuse the published contracts if the predecessor has been archived.

## Goals / Non-Goals

Qualify concrete models and additional simulated robots independently. Keep the existing CLI, compiler, policy layers, timing, normalization, checkpoint and split contracts. No parallel trainer, registry, mandatory download, real hardware or federated aggregation.

## Decisions

Keep private implementations under NexuLibrary’s existing robotics model and robot modules. Reuse equivalent paths before adding `models/{flux3_action,cosmos3_edge}/` or `robots/{aloha_mini,franka,unitree_g1}/`. Put task-first scenarios under `configs/robotics/` and the centralized comparison under `multi_embodiment/manipulation/` there.

### Existing world-action models

For LeWAM and Cosmo preserve native VAE, calibration, EMA, optimizer, RNG, rate and export semantics. Use existing stage/checkpoint mechanisms for real supported workflows. Keep patched sources and unavailable weights visible. FLUX 3 Action remains blocked until shared encoder access, native API, 30 Hz inputs and control mapping are verified. No fake adapter or implicit resampling. Keep one supported environment and normal lockfile policy.

Compare held-out action-conditioned forecasts against copy-last and action perturbations on matched starts. Independently score the exported actor. Record the original checkpoint identity and any alternative separately.

### Run native foundation models

Verify the installed library, official checkpoints, processors, permitted use, access, memory and supported training path for each model before loading. Record resolved identities in run evidence. Keep one maintainable environment. Require isolated offline fit without Isaac startup, nonzero intended updates, interrupted continuation, standalone packaging and independent simulated control for each model. Test input/output parity against upstream on a fixed batch and seeded inference.

- [FLUX 3 Action](https://huggingface.co/docs/lerobot/en/flux3) starts with the SO-101 checkpoint. Recheck shared encoder access after the earlier 403. Validate 30 Hz scene/wrist capture, measured state versus commanded actions, arm deltas, gripper, causal history and processor round trip. Recapture if necessary. Verify supported trunk adaptation and head updates. Keep new-embodiment training distinct from checkpoint adaptation.
- [Cosmos 3 Edge](https://huggingface.co/docs/lerobot/en/cosmos3) requires its own compatible data view, native adaptation, conditioning, temporal alignment, sampler and decoding. Use a supported embodiment and document the mapping. Preserve existing Cosmo and LeWAM workflows. Neither satisfies Edge acceptance.

Start with supported parameter-efficient tuning. Full-weight tuning is an explicit option only where verified. For each model declare supported action, latent or video outputs and independent forecast metrics. Do not invent a video decoder for an action-only deployment path. An inaccessible model remains an open implementation task with a precise blocker.

### Expand simulation and local transfer

Verify exact AlohaMini asset, arm layout, grippers, camera transforms, controllers and initialization before collection. Implement pick-and-place, push and both stacking orders plus a bimanual handover with support, transfer, release and no-drop checks. For Franka preserve reach and add lift, region/tray placement, push and both stack orders. Keep physical variants separate. For each new robot validate positive and negative controls, collect splits, train a specialist, export, watch and score on independent starts. Include at least one multi-task run per new robot. Define robot-specific reachable suites before fitting and retain original SO-101 D9 conditions.

Compare independent specialists and a centrally trained shared representation across SO-101, AlohaMini and Franka on common tasks. Use robot-specific state projections and compatible action heads or separate heads/controllers. Compare frozen-backbone head adaptation with selective backbone fine-tuning. Route by declared embodiment, verify gradients reach only intended components and report seen/unseen robot-task pairs, interference and retention. Keep test parents and descendants excluded. A new task or embodiment may fail behaviorally even if its binding is correct.

### G1 qualification

Verify velocity locomotion, motion tracking and manipulation independently. Preserve native metrics, reference timing, reset and stale-command behavior, IK-Abs and Apple-to-Plate bindings. Test motion asset access and the actual controller with valid and invalid inputs. Use each task’s own score and suite.

## Risks / Trade-offs

Gated assets, unavailable compute and unverified upstream revisions can block individual cases. Continue independent cases and leave missing evidence open. Preserve the [D9 protocol](../archive/2026-12-22-add-episodic-physical-ai-learning-workflows/design.md#d9-what-counts-as-a-working-scenario) where applicable. Keep physical variants, teacher controls, uncertainty, failures, operator checks and merge decisions separate from execution receipts.
