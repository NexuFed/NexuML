# Two ways to improve the same visual policy

## Context

The reference is the seed-17 D1 S2 A3 actor after 10,000 updates. It reached 70/80 geometric grasp milestones, 39/80 lifts and 27/80 placements. These are different events. The 36 empty transports and four assisted stable-grasp placements came from the historical seed-42 actor on limited layouts. Reproduce the failure modes on A3 before treating them as general. The earlier stride sweep did not establish a consistent benefit.

Keep the original A3 package for evaluation and initialize new fits from its matching trainer weights and normalizers. Start a fresh optimizer for each new objective. Resume only within the same run. Resolve the private campaign manifest and verify the full dataset, model, processor, checkpoint and export digests. The lookup prefixes for D1, A3 trainer and A3 package are `bc1be478`, `3595ffdf` and `375cc698` respectively. Reconstruct only in private bounded scratch. Baseline sources are NexuML `df092780` and NexuLibrary `20ff4d0d`. Record actual heads and wheel hashes for each job.

## Goals / Non-Goals

Determine whether better demonstrations, recovery supervision or on-policy updates increase autonomous placement and explain where the gain occurs. Deliver a standard actor that accepts front and wrist RGB, measured joints and language. The actor never sees privileged state, a success flag, a teacher decision or a scripted retry. Keep the two original instructions, side counterbalancing, continuous jaw, 20 Hz control, 160-tick evaluation and native success predicate.

Do not change the D9 criteria, run reserved qualification, modify the world-model objectives or add a permanent orchestration layer. Treat a null result as evidence. Keep engineering checks, task competence and promotion separate.

## Decisions

### 1. Run independent jobs on three sites

Use [tasks.md](tasks.md) as the dispatch order. This is parallel experimentation across independent runs. No cross-site gradient synchronization. Work from separate worktrees and pinned wheels. Name one integrator for the shared scenario, event definitions and task checkboxes. Publish a tiny fixture immediately with pre-action observations, command, expert label, physical successor, parent, goal, side, timing, masks and one interrupted chunk. Teacher and flow work can begin from synthetic fixtures independently of collection.

| Preferred site | First useful jobs | Then | Spillover |
| --- | --- | --- | --- |
| Local PC | CPU fixtures, A3 parity, short live probes, first IK corrections | S1/S3 development screens and paired scoring | Train-only feature readouts or failed-state replay |
| ika-cluster | T1 BC and state-only throughput probe | T2 and T3 on separate allocations, teacher qualification, camera recording | Independent student fits or scoring with compatible workers |
| NexuCluster | Flow probability tests, A3 stride-8 control and live memory probe | R1 and R2 on independent GPUs, then R3 | S2/S4 or matched seed repeats |

Treat site names as preferences. Inspect available contexts, quotas, existing jobs, drivers, memory, Isaac/Kit rendering, assets, mounts and write guarantees independently. Start a runnable job on the first compatible free allocation if the preferred site is queued or incompatible. Never preempt other work. On a single GPU serialize heavy jobs, overlap CPU preparation and queue the next ready job. Keep the PC responsive. A missing renderer does not block offline fits or headless state training on a capable host. Sample rates, peak memory and scratch determine concurrency.

Use one private SeaweedFS campaign prefix with immutable inputs, a single dispatcher and separate job/attempt outputs. Verify access from each worker. If a mount is absent, use authorized object storage or verified staging into bounded worker scratch. Avoid persistent workstation copies. Set explicit aggregate storage and GPU-hour limits inside remaining allowances before fan-out. Include temporary writes and caches. A job key binds experiment, seed, input digest, config, code and panel shard. Claim it once, publish checksummed outputs last, and let one writer append each dataset version. Consumers read only complete versions. Keep checkpoint, resume state, metrics, resource use and failure reasons. Resume interruptions or retry with a distinct attempt, never double-count a trial. Keep old data immutable.

Split evaluation by layout family, keeping the goals and controls together. Compare a short common replay on each scoring stack before pooling. Match physical reset, images, RNG and execution settings. If stacks differ, rerun the comparator on the same stack and report separate strata. Start scoring completed candidates while other fits continue.

### 2. Share a physical event definition

In NexuLibrary, keep task physics and native success in `tasks/paired_trays.py`. Reuse `evaluation/paired.py` and `data/corrections.py` with one shared event calculation. Observe commands, measured jaw position, finger geometry, cube motion, contact history and elapsed control ticks. Use the center between the fingers and jaw orientation for alignment. The IK link tip has an intentional offset. Report geometric contact proxies separately from measured contact forces.

Distinguish missed closure, one-sided contact, loss before secure lift, retained lift, loss after lift, empty transport, reopening, realignment, second closure, reacquisition and relift. Freeze numeric thresholds and sustained durations against expert replays and negative controls before scoring. A latched `paired_pick` is historical evidence only. Keep it in the native predicate. Permit a later drop to trigger recovery. Replace the fixed ticks 25–65 and sole 55 mm separation test in the new mode with observed events, including late misses. Recompute the IK grasp offset and orientation from the current pose on retry.

Before scaling, measure A3's physical failure distribution. At fixed robot state, language and flow noise, displace the cube by ±5, ±10 and ±20 mm along each axis in the table plane. Refresh both images, verify the intended scene change and compare predicted and realized grasp-center movement. Use front, wrist and both-view controls. Fit a small frozen-feature localization readout on training families and score on distinct development families. Report errors in mm. Keep alternative relative-joint and feasible Cartesian/IK encodings as a separate bounded diagnostic after expert round trips. Do not mix a decoder change into the primary comparison.

### 3. Upgrade the privileged teacher and recovery collector

Extend `training/paired_teacher.py`, `data/teacher.py` and the existing `teacher_bc.py` and `teacher_ppo.py` scenarios. Preserve the legacy per-side recipe. A shared goal-conditioned teacher should receive measured joints and velocities, current object and tool geometry, relative goal, object velocities, previous command and validated contact features where available. Align BC features to the state before the recorded command. If a feature cannot be reconstructed, collect it or omit it consistently. Verify coordinate frames across parallel environment origins. Disable camera creation and capture during state training. Enable matching sensors for student data and verify control parity.

Reuse Gaussian PPO. Benchmark 128 then 512 environments before larger allocations. Use a short BC-initialized pilot and an independent scratch pilot. Progress from nominal pickup through both destinations to randomized starts, shifted approaches and actual training-family failures. Reward progress toward alignment, sustained grasp, lift and retained transport, with dominant native placement. Test repeated closure, stationary hovering, wrong-object, dropped-object and empty-transport cases for reward exploitation. No repeated milestone payout. Preserve the existing bounded recipe and make extended budgets explicit in both the trainer and qualification checks.

Retain the existing disjoint teacher admission tests for each supported goal/side, including 45/50 nominal, 45/50 confirmation, 40/50 perturbation and a verified useful success where matched IK failed. Use the established teacher panels only for admission, never for training, tuning or student qualification. Bind receipts to the actual teacher, controller, task and panel. Compare recovery separately on independently held development misses. Qualification on reset shifts alone does not demonstrate recovery.

Extend `configs/robotics/so101/multi_task/dataset.py` to accept an explicit teacher for student intervention. Preserve ordinary IK, standalone PPO recordings and the existing IK fallback when selected. The current collector rejects simultaneous teacher and student exports. Adapt the teacher step interface to the same live pre-action observation and intercepted command across IK and PPO. Validate the selected teacher before takeover. Keep ordinary teacher and derived correction provenance distinct.

Save A3 training-family misses once. Branch both teachers from the same verified physical state, including gripper/controller state and object velocities. Replay the prefix if restoring contacts drifts. Exclude mismatched pairs from paired estimates and report them. Support fixed duration, until stable recovery and until native success with a bounded collection-only timeout. Clear stale policy chunks on handback. Never count assistance as autonomous recovery.

### 4. Train SmolVLA on corrections without a second data stack

Reuse `data/windows.py` (`PairedWindows`, `EpisodeWindows._action_valid`) and the existing supplement logic in `training/paired_nexuwam.py`. Adapt the valid expert target to native SmolVLA's `action` and `action_is_pad` interface in the private scenario. Preserve the ordinary loader's rejection of mixed student commands. Use successful expert continuations for the primary corrective fits. A shadow label can supervise only its own tick in an explicitly selected diagnostic. Exclude it from the primary comparison. Preserve failed executed transitions for dynamics. Verify prompt indices, A3 train-only statistics, per-offset masks and valid-element accumulation. Log actual exposure by parent, source, instruction and phase.

### 5. Optimize the action expert directly

Implement Flow-SDE PPO as an opt-in algorithm beside `library/src/nexuml_library/reinforcement/algorithms/ppo.py` using the existing reinforcement lifecycle, synchronized collectors, critic contracts and checkpoint/export hooks. Keep Gaussian PPO intact. Prove the generic learner with a small synthetic flow policy without Isaac or private imports. Keep SmolVLA-specific sampling, parameter selection, reward and the thin `smolvla_ppo.py` scenario in NexuLibrary. Reuse the native processor in `models/smolvla/model.py` and test the exported path in `models/smolvla/policy.py` with identical inputs and noise.

Follow the stochastic denoising construction in [πRL](https://arxiv.org/abs/2510.25889). Specify the time direction, discretization, noise schedule, stochastic transitions and likelihood reduction before training. Freeze the entire VLM in evaluation mode. Train the action expert, state and action projections and separate privileged value network. Audit gradients and actual parameter movement, including FP32 master updates for reduced precision. Never substitute a Gaussian score on the final action for the flow transition likelihood.

Store the exact conditioning or reproducible inputs, policy version, denoising states, time indices, noise scales, old conditional log probabilities, value, executed length, per-tick rewards and terminal flags. Recompute likelihoods on the same sampled transitions. Distinguish stochastic latent dimensions from physical action padding. Account for all coupled latent variables in the chosen transition density. Document and test any surrogate. Never invent independent probability ratios for queued commands or rewards for the unexecuted suffix.

One decision predicts 50 actions and initially executes at most 8. For actual length `k`, use `sum(gamma^i * reward[i], i=0..k-1)` and bootstrap with `gamma^k` from the correct final observation only when allowed. Specify the GAE trace time unit. Stop traces at episode boundaries, flush on prompt change and handle collector cuts without silently losing or duplicating commands. Test lengths 1, 8 and interrupted chunks. Separate true termination from time limits. Keep on-policy samples separate from the optional supervised replay term.

Start with 4 visual environments, two PPO epochs, actor LR 1e-6 to 5e-6, critic LR 1e-4 and clip 0.1–0.2. Lock one setting after engineering probes. Increase toward 16 environments only with measured headroom. R2 differs from R1 only by a fixed, logged supervised flow loss on D1. Compare both exported actors with the same deployment sampler and fixed noise controls. Keep exploration, critic, rewards, teacher and training data out of deployment.

## Experiment plan

Use the dependency table in [tasks.md](tasks.md). Start with small pilots, then promote independently. The following are planning ceilings within approved resources, not unconditional allocations.

| Comparison | Initial budget and decision |
| --- | --- |
| T1 vs T2 vs T3 | T1 is privileged IK cloning. T2 refines T1 with PPO. T3 starts PPO from scratch. Screen at a common small rollout count, then up to 5M transitions per PPO arm. Extend to 10M only for improving runs within budget. |
| S1 vs S3 | Continue identical A3 copies on D1 plus ordinary IK vs IK recoveries. Pilot with matching small supplements, then target 100–200 usable continuations per source if justified. |
| S2 vs S4 | Repeat with qualified ordinary PPO vs PPO recoveries. Compare S1/S2 and S3/S4 to isolate teacher source. Report common eligible parents and selection losses. |
| R1 vs R2 | Direct Flow-SDE PPO from A3 vs the same with D1 supervision. Smoke a complete update, screen after 40 training episodes, then up to 500 per arm. Extend toward 1,000 only on improving evidence. |
| R3 | Start from the best eligible corrective actor and repeat the selected online recipe. Score its own zero-update parent. Include the matched continued-supervision control. |

For a first supervised screen, predeclare 16 ordinary and 16 corrective continuations per teacher across at least eight families balanced across goals, then run 500 matched updates per arm. Draw 75% of training draws from D1 and 25% from the addition as a starting target. Use full-coverage D1 sampling for the D1-only control. Check actual valid scalar exposure before interpreting results. Adjust the starting plan before launch if the available budget requires it. Use one fixed eight-family development screen for rapid feedback. If either goal loses all placements or the actor stops lifting, check the matched parent and repeat on the full development panel before spending a larger training budget. Halt immediately on nonfinite losses, invalid supervision or a frozen-backbone change. For continued fits, stop expansion after two consecutive scheduled checks without lift or placement improvement. Save the last resumable and best development checkpoints separately.

Freeze counts, mixtures, valid scalar budgets, learning rates, seed streams, checkpoint cadence, exposure tolerances and stop rules in the private run manifest before comparisons. Keep a D1-only continuation and unchanged A3. S1 can start before S3 by fixing the supplement budget up front. If a teacher yields fewer corrections, match a smaller control before making a claim. Use equal optimizer updates and comparable valid action scalars for supervised fits. Match environment interactions for online comparisons and report replay cost separately. Stop divergent, nonfinite, leaking or stalled runs independently. Report all screened candidates and do not select a winner from a smoke test.

## Verification and release

Evaluate A3 at strides 33 and 8. Score supervised comparisons at 33 and direct RL at 8 against same-stride parents. Rescore any cross-track finalists at one common stride. Start on a fixed small development subset for debugging, then score both prompts on all 40 paired development families with fixed, swapped and paraphrase controls. Distinguish scheduled, attempted and applied shifts. Report first-closure alignment, secure lift, retention, empty transport, verified misses, autonomous reapproach, second close, relift and native placement with explicit denominators. Separate naturally occurring failures from matched recovery probes. Report per-tray Wilson intervals and paired differences resampling whole families, reselecting the stronger fixed prompt per draw.

Require at least 20/40 per tray and a positive lower paired 95% bound for canonical advantage over the stronger fixed prompt at both training seeds 17 and 42 for development readiness. Reproduce the matching seed-42 D1 S2 parent independently when needed. Changing only rollout RNG or using historical D0 does not replicate training. Do not open D9, seed 73 or unseen blue-to-purple. Report deficits and uncertainty even when the code passes.

## Risks / Trade-offs

- A PPO teacher can be competent yet hard to imitate. Retain the IK control and test the student separately.
- A frozen representation can limit alignment. Use the readout and intervention evidence before proposing backbone changes.
- Simulator stacks and budgets vary. Use within-stack comparisons, bounded concurrent jobs and the first compatible spare slot. A failure at one site leaves unrelated jobs runnable.

## Migration Plan

Keep old commands, manifests, per-side teachers, masks and exports readable. Opt into the new paths through scenario parameters. Verify an installed clean workflow through collect, append, train, interrupted resume, export, Viser playback and separate evaluation. Revert to pinned A3 and D1 by selecting them directly. No in-place conversion or silent fallback to a different teacher, algorithm or dataset.
