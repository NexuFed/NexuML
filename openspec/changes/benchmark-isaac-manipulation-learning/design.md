## Context

The 10,000-update A3 reconstruction reached 27/80 across 40 development families. The 500-update D1 screens ended during warmup. Approach errors and loss of bilateral contact after lift are distinct failure modes. Treat diversity as a hypothesis. A Franka result alone cannot explain SO-101 performance.

## Goals / Non-Goals

Provide one reproducible path from simulation or existing recordings to autonomous evaluation. Preserve native reference tasks, qualify custom conditions separately and expose failure stages. Leave unrelated architecture exploration, federation and hardware out of scope.

## Decisions

### 1. Reuse scenarios and isolate runtime dependencies

Inspect both actual worktrees, installed wheels, commands and registrations. Resolve upstream IDs, supported devices, simulator versions, asset revisions and controller variants at runtime. Record resolved versions for reproduction. Avoid hardcoded version gates. Start from existing Franka reach and SO-101 recipes. Keep small parameterized recipes under NexuLibrary configs/robotics for Franka, Factory, RoboLab and G1 Factory. Reuse the existing scenario, environment, training, playback, evaluation and data interfaces. Keep offline training usable without Isaac. Use separate optional workers for incompatible upstream stacks.

For each task record native or custom status, observation keys, cameras, action units/frame/order, absolute or delta commands, gripper convention, timestep, controller, rewards, reset distribution, episode limit and success predicate. Mark unsupported capabilities explicitly. Preserve upstream defaults for published comparisons. Run changed rewards, goals, randomization and cameras under named custom conditions. Use separate robot bindings even when two arms share a name.

### 2. Start five independent workstreams

Start (A) isolated 3.1 qualification, (B) Franka lift PPO/TD3/SAC with reach as a quick control, (C) native Mimic stacking and heterogeneous collection, (D) Lightwheel-LIBERO import and visual training, and (E) RoboLab reference evaluation. Start ACT/SmolVLA on the first verified compatible Franka data independently. Follow with Lightwheel-RoboCasa, industrial and G1 tasks. Prepare offline readers and evaluation while data arrives. Start each subsequent experiment when its own inputs exist. A failed arm blocks only dependent claims.

Use state MLPs and native rewards. Compare upstream RL and scripted controls on matching tasks. Check GPU tensor placement, action bounds, vector resets, timeout bootstrapping from final observations, GAE, replay integrity, normalization, exploration and resume. Tune rollout size for PPO and replay capacity, warmup and updates per transition for TD3/SAC independently. Compare transitions, wall time, throughput, memory, success and return. Count transitions across environments. Evaluate without exploration.

Development targets for reach, lift, pick-and-place and stack are 95%, 90%, 80% and 70% respectively. These are proposed internal goals. Report misses. Separate learner correctness from teacher qualification. Use at least 100 held-out episodes per qualified configuration per confirmation seed and three independent training seeds for leading recipes. Keep task-specific upstream protocols separate.

### 3. Establish trustworthy trajectories

Reproduce [Isaac Lab Mimic](https://docs.nvidia.com/isaaclab/features/synthetic-data-generation-and-imitation-learning-with-isaac-lab-mimic) Franka stack from seed demonstrations through subtask annotations, generation, upstream BC-RNN and live evaluation. Test scripted seed conversion, object frames and subtask boundaries. Prefer available simulation examples or automated seeds. Record dependencies if human input is necessary.

Use one LeRobot training view for native imports, scripted experts, PPO/TD3/SAC teachers, Mimic and corrective trajectories. Preserve source files. Record pre-action RGB, proprioception, language, executed action, time and terminal flags. Keep optional poses, contacts, phase, reward, intervention, teacher and seed in scoped metadata or labels. Restrict privileged signals to teachers, diagnostics and declared auxiliary targets. Verify decoded images, timing, action round trip, normalization, train-only statistics, masks and replay from the same initial conditions with documented tolerances. Report attempts, rejections and successful episodes. Preserve failed prefixes separately from expert labels.

### 4. Localize learning failures

Start with 500 successful randomized Franka lift demonstrations, external and wrist cameras where supported, then pick-and-place. Start smaller for debugging. Compare state BC MLP, state ACT, RGB ACT, upstream and native SmolVLA, NexuWAM action-only and joint forecasting. Test regression, diffusion and flow heads after a working control. Match data, processor, initialization where compatible, sampling, effective batch, exposure, schedules, policy stride and evaluation resets. Record differences. Evaluate SmolVLA at 1k, 2k, 5k, 10k and 20k updates where budget and schedule permit. Preserve A3 as a reference. Never infer convergence from a warmup screen.

Compare teacher execution to replay, replay to state cloning, state to vision, upstream to native, and action-only to joint training. Inspect first divergence, approach error, bilateral grasp, lift retention, transport, release and stable placement as applicable. Compare future prediction to copy-last separately from task success. Check access to cameras and instructions with controlled perturbations. Use paired layout families, report counts, uncertainty clustered by family and results by training seed. Keep tuning, confirmation and reserved SO-101 tests disjoint. Never count repeats as independent layouts.

### 5. Test data hypotheses economically

Use one verified master pool with nested subsets of 25, 50, 100, 250, 500, 1000, 2500 and 5000 successes. Hold distribution and teacher fixed. At 500 demonstrations compare fixed scene, object position, object plus target position, object position plus orientation, camera pose, lighting/appearance, combined spatial and visual variation, then combined variation with recovery. Keep paired controls and feasible goals visible. Separately compare scripted, PPO, TD3, SAC, Mimic, mixed and mixed plus recovery sources at matched size, task and layout distribution. Record mixture weights, acceptance bias and parent demonstrations. Split by scene family and seed ancestry before sampling windows.

Screen one affordable working visual baseline at equal exposure. Retest informative contrasts through convergence or declared limits with SmolVLA and NexuWAM. Avoid the full product. Transfer the strongest supported intervention to SO-101 with a matched unchanged control and distinguish improvement from a null result.

### 6. Extend to larger benchmarks

For [RoboLab](https://github.com/NVlabs/RoboLab), reproduce a compatible upstream policy on named tasks before scoring compatible NexuML actors. Verify DROID camera mapping, action processor and native success. Investigate reward and demonstration support separately. For [G1 Factory](https://github.com/NVlabs/G1-Factory), inspect the published LeRobot data, reproduce upstream fine-tuning and closed-loop scoring on a named task, retain the whole-body controller, then compare compatible SmolVLA and NexuWAM bindings. Report exact task coverage. A subset cannot establish full-suite performance.

### 7. Separate task selection, scene variation and execution

Reuse the unified workflow's task IDs, eligibility, immutable split manifests, sampler controls, effective budgets and exported supported/trained task lists. Implement reusable selection and reporting in NexuML only where missing. Keep suite catalogs, bindings and optional Arena dependencies in NexuLibrary. One catalog entry identifies instruction variants, robot, controller, observations, valid goals, scoring and upstream provenance. Group entries by compatible scene, sensors, timing and action semantics. Use existing grouped workers for incompatible scenes and report the execution mode.

In an isolated worker verify [Isaac Lab 3.1](https://github.com/isaac-sim/IsaacLab/releases) against the current installation. Test MDP2 assignment across worlds and per-episode sampling on a supported scene. Separately test staged reach/grasp/place within one episode. Exercise IsaacContrib-TableTop-PickPlace-Franka on supported Newton MJWarp or Steel with 2–8 objects and valid target containers. Verify actual mesh and goal changes without rebuilding. Measure startup, compilation, steady-state transitions/s, reset cost, camera throughput and peak memory versus a matched fixed case. Do not equate geometry swaps, stage progression or grouped workers with native task switching. Keep unverified native capabilities open without blocking existing tasks.

Sample only resetting rows. Finalize the old task's reward, success, timeout and terminal observation before assigning the next task and instruction. Clear per-row action chunks, history, recurrent state and counters. Preserve continuing rows. Keep task provenance through recording, PPO advantages, TD3/SAC replay, temporal windows and evaluation. Prevent cross-episode targets. Specify shared or task-specific normalization, fit on training inputs and restore the correct transform. Preserve sampling RNG, curriculum, counts and policy state at supported resume boundaries. If simulator state cannot resume exactly, report the fresh reset explicitly.

### 8. Task distributions and transfer

Use fixed, uniform, weighted, mixed, sequential, curriculum and success-adaptive sampling for eligible online episodes and offline examples. Define sampling units, seed, weights, minimum coverage, stage transitions and adaptation window before fitting. Only training outcomes may drive adaptation. Keep held-out IDs evaluation-only. Report requested and realized exposure by task, transitions and usable windows. Give RL a declared task or goal signal. Use instructions for language policies and test counterfactual instructions on matched scenes. Document conditioning for ACT. No privileged task labels for language-only claims.

Compare single-task reach, lift and pick-and-place to reach+lift, all three, and pick-and-place+stack+push where supported. Add a named push recipe for the last group. Compare independent policies, shared uniform selection and curriculum for PPO, TD3 and SAC at matched aggregate transitions. Measure per-task gains and losses. Separately vary fixed cube, position, geometry, multiple objects, containers and combined visual/spatial variation at fixed task distribution.

For ACT, SmolVLA, LaWAM and NexuWAM start with overlapping compatible tasks. Screen 1, 3, 5, 10, 25, 50 and 100+ tasks where data permit. Compare fixed total examples against fixed examples per task. Log actual exposure and repeat informative contrasts with the larger models. Keep separate held-out scenes, objects and entire tasks. Record pretraining overlap if known. Evaluate zero-shot before adaptation, few-shot on disjoint data at declared budgets, and prior skills after sequential updates. Report per-task counts, macro and worst-task success, paired changes against single-task controls, forgetting from prior best and forecast quality separately. Record unsupported cells.

### 9. Arena, Lightwheel and RoboLab

Inspect [LW-BenchHub](https://github.com/LightwheelAI/LW-BenchHub) and the [published collection](https://huggingface.co/datasets/LightwheelAI/lightwheel_tasks). Inventory actual robot-task pairs, assets, access, controller and camera streams before bulk downloads. Start with one available LIBERO pair, then compatible tasks and RoboCasa. Reuse HDF5 readers and LeRobot export, retain source identity and validate replay and pixel alignment. If images need rendering, verify restored simulator state and label rerendered views. Compare imported versus generated data only on matched robots, tasks and controls. Reproduce upstream scoring then train and score a shared visual policy on multiple tasks.

Run RoboLab through its native interface. Verify a single task, then a named multi-task panel with instruction changes and per-stage predicates where available. Separate standard scoring from pose and lighting perturbations. Test cross-suite transfer only with validated camera, controller and observation mappings. Verify demonstration and reward support before making training claims.

## Risks / Trade-offs

- Resource cost and contention. Inventory authorized idle workstation, IKA and NexuCluster capacity. Prefer workstation debugging, IKA for simulation and NexuCluster for visual training. Define per-run and campaign GPU, time and storage limits before launch using available allocations. Start small, measure, and reserve room for checkpoints and verification. Do not disturb ongoing work.
- Storage failure. Keep downloads, caches, datasets, checkpoints, footage and reports under a distinct private SeaweedFS campaign root. Disable MLflow and external uploads. Verify independent readback, hashes and reload before retiring redundant campaign-owned scratch. Preserve A3, user files and unrelated runs.
- Scientific ambiguity. Register splits, metrics, stop rules and selection criteria before comparisons. Keep negative results. Report blocked arms and concrete missing inputs. Separate implementation, successful execution and performance claims.

## Migration Plan

Add optional recipes incrementally. Verify installed commands, resume, export, live viewing, recorded playback and evaluation. Reproduce one successful run on a second machine from a short walkthrough. Retain manifests, resolved configurations, revisions, metrics, commands and representative footage outside Git. Roll back by removing new registrations and recipes without changing existing data.
