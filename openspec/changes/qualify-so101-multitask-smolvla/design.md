## Context

The maintained multitask scenario already chooses tasks, weights, prompts, sample budgets and export handoff. The previous visual runs established execution but little reliable placement. The four-frame state clone is a diagnostic control. Its simulator inputs and single-task score cannot establish camera-based instruction following.

## Goals / Non-Goals

Deliver a repeatable supervised experiment with an independent external comparison. Keep public components general, private robot behavior in NexuLibrary and the operator interface small. Defer RL, federation and alternative policy architectures. This plan does not require the separate AutoData, human-correction or ROS workflows.

## Decisions

### Run two independent workstreams

A. In an isolated checkout of [SO101-Lab](https://github.com/MSSergeev/so101-lab), record the exact revision, easy-task supervised SmolVLA recipe, available teleoperated data, model, simulator, controller, cameras and native success definition. Verify nonempty text at inference. Attempt their supervised fit and evaluation before substituting components. Label checkpoint-only evaluation, partial reproduction and missing assets explicitly. Preserve their scoring separately. When compatible, run the same prepared data through NexuML and compare decoded examples, normalization, loss and live behavior. Keep the external implementation outside the repositories.

B. Build the paired tabletop reference through NexuLibrary's existing `configs/robotics/so101/multi_task/` collection, training and evaluation scenarios. Do not block this work on access to external data. Compare one variable at a time where feasible. Do not equate reported external scores with our native scores.

### Keep the shared interfaces small

- In NexuML, extend SchedulerSpec, the typed helper, Lightning interval binding and existing WarmupCosineLR. Keep interval metadata separate from factory arguments. Resolve schedule units explicitly and check the LR trace with accumulation, partial batches and resume.
- Add a thin Hub source or resolver in the public library beside LeRobotDataSource. Accept an unambiguous owner/repo or canonical Hugging Face dataset URL. Preserve explicit local paths and the existing data_path parameter. Resolve an approved snapshot once, prefer cached content and support --fetch-missing. Reject arbitrary URLs. Record revision, selection, split and identity without credentials. Keep the v3 reader local and avoid duplicate video copies.
- In NexuLibrary, declare camera aliases, joint order, units, timing and compatible action transforms per source. For example, [LeRobot SO-101](https://huggingface.co/datasets/lerobot/svla_so101_pickplace) uses up/side at 30 Hz. A successful external fit does not authorize direct execution under a 20 Hz simulation contract. Validate the temporal view and physical mapping separately. Do not force external data through private capture-manifest assumptions or invent absent provenance.

### Use a visible shared scene

Keep Isaac Lab SO101_CFG and the Newton manipulation baseline. Record the resolved USD, physics variant and calibration. Compare joint axes, limits, tool frame, finger geometry and command conventions with [the follower URDF](https://huggingface.co/datasets/lerobot/robot-urdfs) and the external control. Document mismatches before considering an asset change.

Reuse tray geometry in a new condition. Keep red, blue and green cubes and both trays present across prompts. Verify simultaneous reach, collision clearance and visibility before scaling. Randomize cube layouts and counterbalance yellow/purple left-right positions independently of instruction. Preserve legacy region and tray predicates. Define containment in each tray's local frame, including cube footprint and stable support. Reject wrong objects, wrong trays, arranged starts, drops outside, held objects and timeouts.

Record overhead and wrist at 640×480, 20 Hz initially, with an optional side view. Preserve aspect ratio through model-owned padded 512×512 preprocessing. Test the binary control and a continuous teacher with intermediate jaw targets on matched layouts. Keep five arm channels and their scaling fixed when isolating jaw behavior. Audit requested versus measured jaw position, grip retention and release. Adopt continuous control for the reference only after replay and teacher checks pass.

### Collect in stages

1. Start with “Place the red cube into the yellow tray” and its purple counterpart. Target 50 training layouts × two distinct executions × two prompts = 200 successful episodes. Restore paired starts, vary approach or speed within teacher limits and measure duplicates. Reserve independent development and test layouts first. Preserve failures outside the supervised reference.
2. Add blue and green to yellow, then green to purple. Reserve blue to purple from the outset, including any external data used for the compositional claim. Report unknown pretraining exposure.
3. After destination and object choice work, compare placement, both stacking orders and push using shared feasible scenes and visible goals. Keep the same distractors and goal cues across instruction swaps. Verify each specialist before pooling. Record incompatible scenes separately.

### Fit the published baseline first

Use [LeRobot's recipe](https://huggingface.co/docs/lerobot/main/smolvla) and the resolved [base configuration](https://huggingface.co/lerobot/smolvla_base/blob/main/config.json). Freeze the vision-language backbone, train the action expert and state projection, keep ten flow inference steps and horizon 50. Begin with compatible absolute targets. Verify valid-element loss against upstream, including padded chunks and uneven microbatches. Accumulate summed loss with the correct total valid count.

Plan 20,000 AdamW updates at effective batch 64, peak LR 1e-4, betas 0.9/0.95, weight decay 1e-10, clip norm 10, 1,000 warmup updates and cosine decay to 2.5e-6 by the planned end. Record actual sample counts and scheduler trace. Ensure epoch limits and window quotas permit the intended updates. Screen 1k, 2.5k, 5k, 10k, 15k and 20k snapshots on development only. First test strides 4, 10, 20, 25, 33 and 50 on a compatible retained policy, then narrow the paired screen. One pooled actor uses a common selected stride. Record compute limits and any early stop.

### Separate engineering verification from learned performance

Use the usual collect, train --run-dir, train --resume, export, play and evaluate commands. Keep model preparation and downloads explicit. Preserve the selected checkpoint before testing resume. Record package digest, per-task exposure, independent training and sampler seeds, inference noise, trial counts and failure stages. Compare base, specialists and pooled learning with matched layouts and clearly stated budgets. Repeat a fixed instruction on both paired trials as a negative control. Report both-correct pairs, side bias, confusion counts, conditional destination accuracy after lift and end-to-end success. A fixed side or prompt-blind controller must fail the pair test.

Freeze the recipe before confirmation. Apply the [D9 protocol](../archive/2026-12-22-add-episodic-physical-ai-learning-workflows/design.md#d9-what-counts-as-a-working-scenario) prospectively per trained instruction and seed (17, 42, 73), with 50 distinct valid starts per independent suite. Require placement and push 70% nominal and 60% perturbed, stacking 60% and 50%, teachers 45/50 and 40/50. Apply nominal floors to both benchmark and confirmation. Report Wilson intervals and paired bootstrap by scene, including uncertainty for the gain over fixed prompts. Require positive paired evidence of instruction use before claiming language grounding. Keep original D9 obligations, prior reserved panels and the unseen-combination diagnostic separate.

## Risks / Trade-offs

- A fixed tray or task-specific scene leaks the answer. Audit reset images and prompt swaps before spending GPU time.
- Long chunks hide errors at grasp. Record physical execution duration and controller clipping at each stride.
- More frames can mean repeated scripted paths. Report unique scene groups and trajectory diversity separately.
- Store run receipts, videos and candidates under the existing private SeaweedFS campaign root. Check free space, retain reproducible winners and controls, then remove only verified disposable outputs from this campaign. No generated experiments in Git.
