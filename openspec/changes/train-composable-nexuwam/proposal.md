# Train a composable world-action policy from simulation

## Why

The SO-101 policy can respond to tray instructions but still misses grasps and rarely recovers. We need a reproducible local baseline that learns from more varied experience and lets us test whether predicting action consequences actually helps control.

## What Changes

- Collect and extend one versioned set of episodes. Use verified IK immediately, then add generated variants, expert interventions and qualified policy demonstrations independently. Draw distinct imitation and dynamics targets from the same recordings.
- Compose a private NexuWAM in NexuLibrary from pretrained multimodal features, a shared temporal representation and action transformer, action-conditioned latent prediction and robot-specific projections and experts. Prove a second pretrained backbone works through the same pipeline.
- Train and reload shared and embodiment-specific weights separately. Exercise a second physical interface locally and check two disjoint local fits without exchanging any data or implementing federation.
- Deliver one repeatable, language-conditioned SO-101 two-tray example. Compare native SmolVLA, action-only and joint training on matched data. Separate software readiness, useful forecasts and autonomous task success.
- Fine-tune a complete pretrained LaWAM policy on the same recordings as a late independent comparison. Verify updates to existing world and action weights. Keep the primary example and local handoff independent of this experiment.
- Run a bounded native Cosmos3-Edge comparison on compatible paired recordings after the primary runs launch. Full Edge qualification stays in the expansion change.
- Build collection and model code concurrently against small fixtures. Schedule expensive comparisons after implementation, with independent starts for each experiment as soon as its inputs are ready.
- Audit and simplify the implementation against the original branch bases. Reuse existing pipeline, phase, sampling, training and export mechanisms. Fix introduced CI failures and verify that the public wheel runs without private packages or Isaac.
- Diagnose the existing demonstrations, sampling coverage and closed-loop control before scaling. Compare deterministic sampling and higher layout diversity with the native pretrained SmolVLA reference. Separate a meaningful native LaWAM learning curve from the previous lifecycle smoke.
- Keep the initial lightweight NexuWAM as a control. Compare a composed variant that preserves native pretrained action behavior, then test spatial causal forecasting and whether shared world supervision helps manipulation. Qualify any eligible reference independently of the other models.
- Use dedicated experiment workers and bounded scratch. Retain the useful datasets, checkpoints, controls and reproducible reports in one private campaign directory.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `physical-ai-episodic-data-backends` — Publish immutable additions and pin the resulting training view.
- `physical-ai-experience-creation` — Generate matched experience and label policy-visited states for different learning objectives.
- `robotics-policy-components` — Compose and train a language-conditioned world-action policy with replaceable pretrained features and independently transferable groups.
- `robotics-workstation-workflows` — Reproduce a simulated local baseline and assess forecast quality and manipulation separately.

## Impact

One plan in NexuML governs both repositories. Only demonstrated general-purpose gaps belong in NexuML or its public library. NexuLibrary owns the implementation, training choices, robot bindings, generators and example. Preserve existing readers, commands, checkpoints and task semantics. No NexuFL changes, physical actuation, public model release or new training service.
