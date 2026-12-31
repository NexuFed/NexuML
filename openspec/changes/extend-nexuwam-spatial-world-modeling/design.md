## Context

Start with the paired NexuWAM scenario and the verified artifacts from [visual grounding](../diagnose-and-improve-so101-visual-grounding/tasks.md). Never modify that study's worktrees, data or reserved families. An implementation commit does not qualify a policy.

## Decisions

Use pretrained SmolVLA visual-language features by default, SmolVLM2-256M for a compact control and the Cosmos3-Edge reasoner for the larger representation experiment. Keep the vision target encoder fixed. Compare frozen with rank-8 query/value LoRA on the last two text attention blocks only after frozen pilots. Track the trainable set and gradients. No full model training or adaptive rank schedule. Cosmos reasoner features plus our dynamics model are distinct from the DROID policy or video-generator post-training.

Use existing encoder, state, temporal, flow and world stage names for compatibility. Separate general visual/temporal features from robot state, command heads, calibration and action-conditioned dynamics. Future FL may share compatible representations and group compatible experts by embodiment. No aggregation logic here. Flow-SDE denotes a stochastic solver on a flow-trained head. It confers no PPO probability or training qualification.

Action and world losses retain separate valid counts. World terms average within each valid future before combining. Supervise executed prefixes only up to the requested offset. Keep privileged fields and future images out of the actor. RGB supervision means low-resolution future frames, not a generative diffusion video backbone. Use table-frame labels with documented units, verified contact and instantaneous task success. Missing labels must block the affected arm.

## Matrix

| Arm | Recipe | Purpose |
| --- | --- | --- |
| W0 | Native SmolVLA in smolvla.py | External baseline from the previous study if exactly compatible |
| W1 | action only | NexuWAM control |
| W2 | joint, global, offsets 7 and 8 | Legacy supervision |
| W3 | joint, spatial grid 4, offsets 7 and 8 | Spatial resolution |
| W4 | W3 with offsets 1, 4, 8, 16, 32, 48 | Multiple timescales |
| W5 | W4 plus failed dynamics | Compare with equal-budget additional successful dynamics |
| W6 | W5 plus object, contact and success | Privileged supervision, ablate each label separately |
| W7 | W4 with Cosmos3-Edge | Larger pretrained features, compare same new expert |

Run W1–W6 with the same pretrained source, common physical normalization, 50 commands at 20 Hz, identical inference stride, noise, matching initialization for shared weights, actual optimizer steps, valid imitation exposure and shared evaluation. Match the optimizer and warmup schedule across arms. Report unmatched exposure and compute explicitly. Separately compare MLP, diffusion and Flow-SDE with flow on W1 and the strongest feasible joint recipe. Screen RGB supervision separately. Do not select all combinations by brute force.

## Risks / Trade-offs

Pin the dataset version, training families, camera transforms and actual controllers before scheduling. Carry distinct lineage for all descendants and role masks. Keep D9, seed 73, unseen blue-to-purple and EXIST confirmation cases closed. Use a fresh registered development panel, 8 physical layouts then 40 including the first 8, both prompts on each layout, balanced sides, counterfactual object shifts and stress trials separately. Compare matched outcomes by family, including uncertainty, wrong tray, missed closure, lift, empty transport, placement, recovery, action latency, memory and GPU time. Replicate promising contrasts with independent training seed 42 after seed 17. Never select by latent loss alone.

## Migration Plan

Default parameters retain historical topology and state keys. Rebuild and reload each selected architecture from its own serialized config. Test legacy artifacts and activation of optional dependencies in isolation. Keep all results and scratch under `/mnt/seaweedfs/experiments/simplify-nexufl-ml/nexuwam/` with verified SeaweedFS backing. No local or /tmp scratch, except worktrees and automatic OpenCode/OpenChamber files. Use pre-existing authorized ika resources only. Preserve prior evidence and release only owned jobs.
