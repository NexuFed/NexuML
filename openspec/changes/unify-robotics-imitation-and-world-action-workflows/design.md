## Context

Baseline at proposal time: NexuML `da861290`, NexuLibrary `e5fcf597`. The latter contains mixed collection and the operator guide. Its paired LaWAM recipe fixes both tasks and batch size. NexuWAM requires a fixed number of windows and paired prompts. ACT exposes a single goal. SmolVLA already exercises the mixed contract. Verify current code before editing.

Reuse [grounding](../diagnose-and-improve-so101-visual-grounding/proposal.md), [curriculum](../establish-reliable-so101-manipulation-curriculum/proposal.md), [NexuWAM](../extend-nexuwam-spatial-world-modeling/proposal.md) and [Isaac benchmarks](../benchmark-isaac-manipulation-learning/proposal.md). Those changes own learning outcomes and benchmark qualification. This change owns interoperability. Successful execution alone cannot demonstrate skill transfer.

## Goals / Non-Goals

One dataset path and one scoring protocol across model choices. Expose parameter differences where the model needs them. Preserve general NexuML interfaces and avoid a second CLI, robot-specific trainer or one giant dataset class. No replay of privileged state into the actor, online PPO changes, federation, reserved confirmation runs or requirement to achieve a placement threshold.

## Decisions

### 1. Share selection before constructing model views

In NexuLibrary under `src/nexulibrary/robotics/`, reuse `data/multitask_cohort.py` for identity, authorization, catalog, family splits and sampling. Keep raw recording semantics in `data/export.py`. Let `data/windows.py`, `data/lawam.py` and the ACT and SmolVLA adapters specify history, future offsets, complete versus masked targets, normalization and image processing. Read the same logical collection directly. No per-model conversion, relabeling or mutation. Resolve original part identities across appends and keep imported data trust checks.

The five task IDs are red-to-yellow, red-to-purple, red-on-blue, push and region. Map both tray prompts to pick-and-place for skill balancing. Use distinct stack, push and region groups for the remaining IDs. Store that mapping in the task catalog. Assign equal mass to selected skills then equal mass to selected instructions within each skill. For task-source use equal mass per task then per eligible source within the task. Sample within groups using the resolved seed. Report measured exposure separately from expected probabilities.

Use the full eligible population when windows is null. A positive integer fixes a reproducible subset without replacement before ordinary shuffling. Preserve existing explicit subset weights. Reject ambiguous combinations of fixed quotas and resampling. Keep evaluation unweighted. Full population with replacement does not promise every window was visited. Filter by task, split, source and temporal validity before computing counts. Derive normalization from eligible training data only unless the model uses native or explicitly supplied statistics.

### 2. Keep the public training surface small

Update `configs/robotics/so101/multi_task/{smolvla,lawam,nexuwam,act}.py`. Reuse `training/paired_updates.py`, `training/paired_nexuwam.py` and existing NexuML TrainingSpec, callbacks and named runs. Share argument validation and budget reporting where appropriate. Preserve non-robot callers. Keep LaWAM's native processor and 24-command requirement. Preserve NexuWAM action, world, joint and corrective phases. Add explicit instruction conditioning for mixed ACT while preserving the original fixed-goal path. Do not select a separate oracle policy per prompt.

| Setting | Walkthrough |
| --- | --- |
| Collection | one LeRobot snapshot, five task IDs, 300 attempts per task including 10 test, retain failures |
| All four training sections | data_path, tasks, windows=null, balance=task, stride=8, max_steps=100, max_epochs=500 |
| Microbatch | SmolVLA and NexuWAM 4, LaWAM 2, ACT documented compatible value |
| NexuWAM | smolvla, flow, joint, spatial, offsets 1/4/8/16/32/48 |
| Checkpoint steps | 100, 1000, 2000, 5000, 10000, 15000, 20000 declared on initial fit |
| Single-phase continuation | nexuml train --resume "$RUN" -O training.max_epochs=500 -O training.max_steps=20000 |
| Export | nexuml export --checkpoint "$RUN/.experiments/checkpoints/last.ckpt" --output "$RUN/policy" |
| Evaluation | nexuml evaluate "$RUN/policy" --run-dir "$RUN" --device cuda:0 --param suite=development --param tasks=all |
| Playback | nexuml play "$RUN/policy" --viewer viser --real-time --episodes 30 --param task=red-on-blue |

Resolve the intended optimizer schedule before the short initial run. Treat epoch and update limits as cumulative stopping bounds. Use the existing phase-plan resume rules for multi-phase fits. Never inject scenario parameters on resume. Preserve model-native optimizer defaults, record actual accumulation and compare valid labels, examples and compute separately. Avoid implying equal steps give equal exposure.

### 3. Separate learning from deployment

Use existing policy compilers, `evaluation/multitask.py` and `multi_task/evaluation.py`. Store stable supported task IDs and separately record locally fitted tasks. Resolve all supported tasks for tasks=all and show which were unseen locally. Require explicit compatibility for each task. Keep fixed-goal models honest. Score by native simulator outcomes per task, including failures, timeouts and invalid starts, with matching layout families, controls and prompts across comparable runs.

Reuse synchronized robot-base measurements and data/paired_physics.py. Add optional state_objectives on the NexuWAM shared observation representation for object, target, gripper_to_object, gripper_to_target and contact. Use the current pre-action frame independently of future offsets. A current-state head cannot receive the executed future action chunk. Keep future forecasts action-conditioned with proper prefix masks. Do not require telemetry for ordinary visual fits. Auxiliary labels, forecast decoders and training-only heads stay out of deployment.

## Risks / Trade-offs

- A common dataset can yield different eligible counts. Report exclusions by cause and reject requested empty groups before fitting. Missing dependencies or assets must identify the affected recipe.
- Intermediate publication currently uses hard links. Check required filesystem operations before expensive work. Preserve durability guards, verify selected checkpoint content and reject stale aliases. Never silently move user runs to local scratch.
- Measure loader wait, decode time, windows per second, memory and storage on fixed input before optimizing. Bound caches and retain exact split, mask and sample identities.
- Preserve the original guide's short structure. Use distinct run directories. Keep optional viewers, conversions and any SmolVLA-only follow-up outside the shared path.

## Migration Plan

Keep existing task, replan_stride and batch_size calls working for legacy ACT, and preserve paired-only defaults for existing callers. Validate conflicting aliases explicitly. Maintain old fixed window recipes and readable packages without fabricating training history. Add tests for existing saved artifacts. Roll back by disabling the new recipe options and using the unchanged original collection and prior exports. No destructive migration.
