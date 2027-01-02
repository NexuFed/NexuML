## Context

Revision base: NexuML 4be90298 and NexuLibrary 093d4bb. Sections 1–5 of tasks.md retain the original progress. Reconcile open items with pushed evidence before changing working recipes. The earlier baseline described paired-only recipes. Inspect the current mixed implementations.

Reuse [grounding](../diagnose-and-improve-so101-visual-grounding/proposal.md), [curriculum](../establish-reliable-so101-manipulation-curriculum/proposal.md), [NexuWAM](../extend-nexuwam-spatial-world-modeling/proposal.md) and [Isaac benchmarks](../benchmark-isaac-manipulation-learning/proposal.md). This change owns the shared lifecycle and bounded SO-101 learning comparison. The benchmark successor owns broad task, teacher and embodiment comparisons. Successful execution alone cannot demonstrate skill transfer.

## Goals / Non-Goals

One dataset path and one scoring protocol across model choices. Expose parameter differences where the model needs them. Preserve general NexuML interfaces and avoid a second CLI, robot-specific trainer or one giant dataset class. No replay of privileged state into the actor, imagined world-model RL, federation, reserved confirmation runs or requirement to achieve a placement threshold.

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

### 4. One operator path and clear ownership

Keep configs/robotics/SO101.md short. Collect once, choose ACT, SmolVLA, LaWAM or NexuWAM, resume, optionally post-train, then export, evaluate and play the selected RUN. Replace broken optional references to absent smolvla_ppo.py with verified examples while retaining unrelated user notes. Make WORK externally configurable. Preserve all supported legacy calls.

Use configs/robotics/so101/multi_task/post_training.py for both algorithms. Resolve the parent package, processors, task catalog, action units, camera order, timing, normalization, horizon and trainable groups before simulator startup. Create a distinct child run with parent hash. Resume the child by name. A parent is initialization, never a continuation of its optimizer by accident. Example target interface, to qualify through the installed CLI:

```bash
PARENT="$RUN/.experiments/checkpoints/last.ckpt"
nexuml train --scenario-file "$RECIPE/post_training.py" --run-dir "$WORK/awr" \
  --param "parent=$PARENT" --param "data_path=$DATASET" --param algorithm=awr \
  --param value_head=true --param q_head=true --param replay=prioritized \
  --param age_half_life=5 --param demo_fraction=0.3 --param rounds=2 --param rollout_episodes=16
nexuml train --scenario-file "$RECIPE/post_training.py" --run-dir "$WORK/ppo" \
  --param "parent=$PARENT" --param algorithm=flow_sde_ppo --param value_head=true \
  --param q_head=true --param num_envs=4 --param frames_per_batch=64 --param total_frames=1024
```

These are smoke settings. Expose train_world, train_adapters, group learning rates, LoRA targets, reward source, execution length, auxiliary BC weight, seeds and live watch. Record resolved units. Keep model-specific choices in adapters. Support AWR through sample weighting for ACT, SmolVLA, LaWAM and NexuWAM where eligible. Require native stochastic transition likelihoods for PPO, initially SmolVLA and NexuWAM flow experts. Reject incompatible parents explicitly. No silent model replacement.

NexuML owns generic training, replay, version tracking, objectives, optimization, artifact and CLI behavior. NexuLibrary owns model adapters, robot and backend bindings, expert behavior, tasks, reward configuration and recipes. Reuse TrainingSpec, existing collectors and TorchRL. Keep named backbone/adapters, context, actor, world, V and Q parameter groups independently restorable. Experience, sampler, critics and optimizer state stay local by default. No NexuFL dependency or synchronization protocol.

### 5. Experiences from a real environment

In NexuLibrary extend robotics/data/scripted.py and the existing collection path. Independently seed layout and expert choices. Randomize reachable, visible, non-overlapping object and tray poses, initial joints and bounded approach, grasp, timing, speed, lift and transport parameters. Log sampled values, collisions, rejection reasons and realized diversity. Keep fixed controls. Retry from measured misses or slips with bounded retreat, re-observation and re-approach. Distinguish same-budget and extended-budget recovery. Support takeover in place by an expert or a recorded human correction. Simulator branching is optional and requires a verified no-edit replay including wrist RGB, velocities and time remaining.

Store source, family, split, episode, segment, control owner, policy version, prompt, observation timestamps, actual commands, decision boundaries, elapsed ticks, termination/truncation, interventions, outcome, rewards and validity. Keep proposed chunks separate from commands after clipping, replanning or takeover. Record original demonstration, teacher, autonomous and correction provenance. Use existing episode parts and immutable snapshots per round. Keep test families out of normalization, replay, critic training and selection. No fabricated labels on failed student actions.

Compose terminal success, once-only progress (reach, grasp, lift, retain, release, stable placement where applicable) and intervention signals. Compare native dense labels to portable outcome-only labels. Permit recorded human, external and classifier signals with declared availability and confidence. Preserve independent native scoring. No simulator state, future labels or rewards in deployed inputs. Use portable observation-based critics by default and isolate any privileged diagnostic.

### 6. Off-policy improvement

Follow the [RoboEval approach](https://arxiv.org/abs/2611.11464) selectively. Alternate fixed-version collection, scoring, training and durable export. Reuse library/src/nexuml_library/reinforcement/algorithms/_replay.py and TorchRL samplers over eligible episode/window references. Keep TD3/SAC semantics intact. Do not copy videos into checkpoints. Freeze each round's index and save RNG, priorities, membership, dataset hashes, version and counters.

For k executed ticks use discounted rewards over those ticks and discount the next decision by gamma^k. Bootstrap valid time limits from the final observation, never across reset or terminal. Fit V from observation history and task. Start Q with observed returns conditioned on the same context and executed action prefix. Compare equal-length candidate prefixes under the same controller. Mask interruptions and unexecuted suffixes. Do not label hypothetical candidates with realized returns. Evaluate calibration and rank agreement on independent comparable outcomes before trusting selection.

Start with detached return minus V from a fixed scoring snapshot. Normalize within supported task groups with a finite fallback. Compare optional Q minus V and GAE independently. Choose task/skill and source quotas first. Within a group draw proportional to exp(clip(A / temperature, -2, 2)) times 2^(-version_age / half_life). Use policy-version age only for autonomous experience by default. Disable decay for controls. Refresh at round boundaries. Document TorchRL alpha, beta and reduction so effective exposure matches intent. Either sample by advantage or weight unreduced loss once. Never cancel intentional preferences via automatic importance correction. Keep critic and world training representative with independent masks and draws. Failed executed actions may supply explicit RL, dynamics and critic evidence, never automatic expert BC. Preserve demonstrations and verified recoveries with configured source fractions.

### 7. On-policy improvement

Extend FlowSDEPPO in library/src/nexuml_library/reinforcement/algorithms/flow_sde.py and tests/core/test_flow_sde.py. Reproduce the prior ratio failure before changes. Reuse sample_flow and flow_log_prob. Respect the existing stateless, unblended contract by materializing immutable history and masks per decision or proving an equivalent extension. Capture exact conditioning, policy and adapter versions, noise schedule, sampled denoising transitions, precision, masks and old conditional log probabilities. Define the likelihood of the sampled stochastic path, including any coupled dimensions. Never infer it from clipped motor targets. Credit actual execution duration. Reject contaminated, stale or incomplete records. Collect one candidate without Q selection or blending.

Check conditional densities against an independent reference, unchanged ratios near one under declared tolerances, FP32 master synchronization, finite gradients, clipping, KL, GAE and actor refresh. Preserve the deterministic parent control. Keep any supervised anchor and auxiliary replay separate from PPO ratios. Account for all shared updates in the behavior version. Recollect after updates. No relaxation of parity checks to obtain a run.

### 8. Joint training and deployment

Extend robotics/models/nexuwam/{model,encoder,adapt,temporal,flow,world,policy}.py through composable components. Verify existing language attention adapters. Add capability-checked vision, language and combined LoRA targets with rank, depth, alpha and dropout. Remove no-grad barriers only on the adapted current path. Keep future targets detached and stable through a frozen target path or a declared moving average. Preserve the frozen base. Select group learning rates, loss coefficients and independent gradient routes from action, world, V and Q to shared context and adapters. Test frozen controls, expected gradients, optimizer uniqueness and finite updates. For joint training combine AWR or PPO actor loss with masked world, V, Q and optional BC terms. Avoid duplicate value losses or overlapping optimizer ownership. Use aligned executed commands and measured future observations for dynamics. Compare every forecast horizon to persistence.

Default deployment strips training-only state. An explicit ranked export retains Q and its required inputs. Evaluate candidates=1 with standard selection and candidates=2,4,8 with selection=q_value plus a random-of-four control. Batch candidates with shared observation encoding when possible. Report p50/p95 latency, deadlines missed and memory. Test world-assisted ranking only after forecasts beat persistence on prespecified relevant horizons and direct Q is validated. It may use action-conditioned predicted features, never future ground truth. Defer automated inference search, RECAP conditioning, guidance and asynchronous services.

### 9. Development experiment order

1. Preserve the mixed five-task workflow test including region. For learning start with visible SO-101 lift and visible-tray placement, single skill first. Check camera alignment, replay, reachability, control rate, gripper, object-to-pad error, retention and time limits. Use visible stack and push for retention when ready. Reserve cross-embodiment, Franka and suite scaling for the Isaac benchmark successor. Tray changes alone do not demonstrate skill transfer.
2. D0 fixed scene and expert, D1 variable scene, D2 variable scene and expert, D3 add reactive recovery. Match successful demonstrations and exposure, report attempts and rejected layouts. Compare student-state intervention separately. Start with small pilots, then the documented collection. Screen nested 50/100/300 successful demonstrations where available. Extend to 1000 only with sufficient approved resources. Attempts are not successes.
3. Reuse qualified controls. Compare ACT, frozen and LoRA SmolVLA, native LaWAM and a NexuWAM frozen/LoRA by action-only/joint factorial. Compare vision-only, language-only and combined adapters on a matched subset. Test smoke, resume and independent reload for each. Compare meaningful learning only after warmup and matched exposure. Historical A3 is a reference only on compatible scenes.
4. Fork each eligible parent into unchanged SFT, continued SFT, successful-rollout imitation, AWR with V, add Q, add age weighting, add verified recovery, PPO with V, add Q, add BC. Run full joint LoRA + world + actor + V + Q for both algorithms on NexuWAM. Compare frozen controls and dense versus portable rewards independently. Keep ranking off in training comparisons. Test selection on the same saved models afterward. Count extra interactions, demonstrations and optimization separately.
5. Predeclare seeds, scene families, budgets, checkpoint-selection rule and minimum meaningful gain before comparisons. Report paired family intervals, per-task outcomes, invalid starts, timeouts, grasp, lift, slip, recovery, placement, forgetting, valid labels, steps, GPU time and success per interaction. Repeat promising contrasts with independent training seeds before claiming reproducibility. Separate successful execution, measured learning and evidence of improvement over continued SFT. Retain negative results. No reserved D9, seed 73, blue-to-purple or EXIST confirmation.

## Risks / Trade-offs

- A common dataset can yield different eligible counts. Report exclusions by cause and reject requested empty groups before fitting. Missing dependencies or assets must identify the affected recipe.
- Intermediate publication currently uses hard links. Check required filesystem operations before expensive work. Preserve durability guards, verify selected checkpoint content and reject stale aliases. Never silently move user runs to local scratch.
- Measure loader wait, decode time, windows per second, memory and storage on fixed input before optimizing. Bound caches and retain exact split, mask and sample identities.
- Preserve the original guide's short structure. Use distinct run directories. Keep optional viewers, conversions and optional post-training outside the shared path.

## Migration Plan

Keep existing task, replan_stride and batch_size calls working for legacy ACT, and preserve paired-only defaults for existing callers. Validate conflicting aliases explicitly. Maintain old fixed window recipes and readable packages without fabricating training history. Add tests for existing saved artifacts. Roll back by disabling the new recipe options and using the unchanged original collection and prior exports. No destructive migration.
