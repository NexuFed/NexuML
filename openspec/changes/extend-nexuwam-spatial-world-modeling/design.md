## Context

Start with the paired NexuWAM scenario and the verified artifacts from [visual grounding](../diagnose-and-improve-so101-visual-grounding/tasks.md). Use the existing so101-grounding worktree in each repository for both agents. Preserve VLA edits, immutable data and reserved families. An implementation commit does not qualify a policy.

## Evidence and scope

The December 31 grounding handoff reports six successful randomized replays and a legacy maximum target error of 1.19e-7 rad. A matched update agreed exactly across native and upstream wrappers. Neither result verifies a new NexuWAM actor. A3 placed 3/8 per goal on the same three families. Three families missed grasp and two failed after grasp. Four empty grasps were recovered by same-lane IK. Student improvement from takeover training is pending.

Front ridge median XY error was 32.22 mm versus 46.78 mm shuffled. Both-view ridge scored 53.77 mm versus 52.53 mm shuffled. A two-family privileged imitation fit scored 0/4 versus IK 4/4. These small probes motivate camera and coverage controls. They cannot establish a vision-only cause or a localization bound.

## Decisions

Use pretrained SmolVLA visual-language features by default, SmolVLM2-256M for a compact control and the Cosmos3-Edge reasoner for the larger representation experiment. Keep the vision target encoder fixed. Compare frozen with rank-8 query/value LoRA on the last two text attention blocks only after frozen pilots. Track the trainable set and gradients. No full model training or adaptive rank schedule. Cosmos reasoner features plus our dynamics model are distinct from the DROID policy or video-generator post-training.

Use existing encoder, state, temporal, flow and world stage names for compatibility. Separate general visual/temporal features from robot state, command heads, calibration and action-conditioned dynamics. Future FL may share compatible representations and group compatible experts by embodiment. No aggregation logic here. Flow-SDE denotes a stochastic solver on a flow-trained head. It confers no PPO probability or training qualification.

Action and world losses retain separate valid counts. World terms average within each valid future before combining. Supervise executed prefixes only up to the requested offset. Keep privileged fields and future images out of the actor. RGB supervision means low-resolution future frames, not a generative diffusion video backbone. Use robot-base frame labels with documented units, verified contact and instantaneous task success. Missing labels must block the affected arm.

## Matrix

| Arm | Recipe | Purpose |
| --- | --- | --- |
| W0 | Native SmolVLA in smolvla.py | External baseline from the previous study if exactly compatible |
| W1 | action only | NexuWAM control |
| W2 | joint, global, offsets 7 and 8 | Legacy supervision |
| W3 | joint, spatial grid 4, offsets 7 and 8 | Spatial resolution |
| W4 | W3 with offsets 1, 4, 8, 16, 32, 48 | Multiple timescales |
| W5 | W4 plus failed dynamics | Compare with equal-budget additional successful dynamics |
| W6 | W4 plus verified physical labels | Compare each of object, gripper_to_object, gripper_to_target, contact and success to W4 before combining available terms. Independent of W5. |
| W7 | W4 with Cosmos3-Edge | Larger pretrained features, compare same new expert |
| W8 | W4 with LoRA rank 8 and depth 2 | Compare to frozen W4 on identical examples with matched common initialization |

Prioritize W1, W3 and W4. Run W2 as the pooled control. Compare W4 grid 4 against 8 only on a verified native grid of at least 8 per side. Compare both histories against front-only and wrist-only on W4 at grid 4. Retain both future views. Do not mix these contrasts with W8. Prioritize W6 where telemetry is ready. Defer W7 until the small model has a measured baseline.

Use same-tick destination minus measured grasp-pad midpoint in metres. Verify the target is the instructed physical tray centre under both left/right assignments. Record per-horizon XYZ errors in mm and contact precision/recall where observable. Keep direct simulator outcomes separate from predictions. Never infer measured contact from jaw closure.

## Execution

Begin source and CPU checks immediately where safe. In each shared worktree designate one integrator for Git and overlapping files, especially windows.py, export.py and the README. Check both worktrees for changes first. Bring in only reviewed upstream paths or hunks without disturbing local changes. Keep an ownership list and serialize writes to shared files. Package a consistent source snapshot of both trees between edits and hash it for each job. Avoid training from mutable paths.

The last IKA worker reported 103,936 bytes free and a previous policy archive had a zero-filled tail. Before any GPU job check the real worker mount, quotas, free bytes and a bounded write/sync/reopen/hash. Reserve capacity for concurrent VLA and WAM outputs, intermediate copies, caches and headroom. Check full hashes, ZIP CRC where applicable and independent reload before scoring. Stop submissions on ENOSPC, EIO or corruption. Do not delete VLA evidence or reuse collection-only tmpfs approval.

Once storage is healthy, run two-update smoke checks and small frozen pilots on verified D1. Before scaling, read the paired VLA step-500 physical results and DAgger versus matched ordinary-tail report. Record unresolved blockers separately. Recheck common input changes before reusing a comparison. Scale independent reachable layout families progressively with both prompts per layout. Planning targets of 500 clean, 200 disturbed, 100 corrections and 200 failures are optional ceilings for planning, not launch authorization or success requirements. Keep failed prefixes out of imitation, mask interrupted transitions, and preserve continuous takeover dynamics when the simulator did not reset.

## Comparison

Run W1–W6 with the same pretrained source, common physical normalization, 50 commands at 20 Hz, identical inference stride, noise, matching initialization for shared weights, actual optimizer steps, valid imitation exposure and shared evaluation. Match the optimizer and warmup schedule across arms. Report unmatched exposure and compute explicitly. Separately compare MLP, diffusion and Flow-SDE with flow on W1 and the strongest feasible joint recipe. Screen RGB supervision separately. Do not select all combinations by brute force.

## Risks / Trade-offs

Pin the dataset version, training families, camera transforms and actual controllers before scheduling. Carry distinct lineage for all descendants and role masks. Keep D9, seed 73, unseen blue-to-purple and EXIST confirmation cases closed. Use a fresh registered development panel, 8 physical layouts then 40 including the first 8, both prompts on each layout, balanced sides, counterfactual object shifts and stress trials separately. Compare matched outcomes by family, including uncertainty, wrong tray, missed closure, lift, empty transport, placement, recovery, action latency, memory and GPU time. Replicate promising contrasts with independent training seed 42 after seed 17. Never select by latent loss alone.

## Migration Plan

Default parameters retain historical topology and state keys. Rebuild and reload each selected architecture from its own serialized config. Test legacy artifacts and activation of optional dependencies in isolation. Keep all results and scratch under `/mnt/seaweedfs/experiments/simplify-nexufl-ml/nexuwam/` with verified SeaweedFS backing. No local or /tmp scratch, except worktrees and automatic OpenCode/OpenChamber files. Use pre-existing authorized ika resources only. Preserve prior evidence and release only owned jobs.
