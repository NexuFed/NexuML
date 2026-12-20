# Design

## Context

Start with NexuML `rg/clean_robotics`, NexuLibrary `cleanup/nex-212-library-configs` and the tutorial consumer `rg/robotics`. Check current heads and local edits, especially WORKSTATION.md. The existing public SDK already separates live interaction from temporal datasets. Preserve both. The current four-prompt fit selected 24 windows for 12 updates and scored 0/12 in development. It demonstrates execution only. The private scripts for specialist comparisons must cease to be prerequisites.

## Goals / Non-Goals

**Goals**

- An operator can select a task directory and use the same commands across supported models. An author can understand or change the experiment in its Python scenario.
- A push-only fit and a pooled fit can produce comparable policy packages for the same evaluation catalog. Preserve task semantics across robots and historical runs.

**Non-goals**

No NexuFL code, robot deployment, new foundational model, large training campaign, second trainer, parallel registry, configuration language or forced common action space. This change does not declare existing research probes production-ready.

## Decisions

### 1. Keep the existing execution path

Compose ScenarioSpec, InteractionSpec, TemporalDatasetSpec, PolicyHandoffSpec, the existing compiler, NexuSession, TorchRL and CompiledPolicy. Use named inputs at construction instead of building PPO and replacing it with SAC, or replacing a specialist dataset and pipeline keys after assembly. Keep PPO rollouts fresh and SAC/TD3 replay learner-owned. Offline fits consume recorded windows without importing Isaac at runtime. Store trajectories only on request.

NexuML owns generic CLI behavior, validation and lifecycle. Its public `library/src/nexuml_library/` owns reusable integrations. It must install and run without private NexuLibrary. Private experimental components and executable scenarios stay in NexuLibrary. Coordinate companion changes on their respective branches and respect each repository's OpenSpec scope. Never copy private implementations into the public package.

### 2. Keep the operator's task-first layout

Use `configs/robotics/<robot>/<task>/` for runnable Python recipes. Prefer `dataset.py`, method files and `evaluation.py` where applicable. Keep meaningful knobs visible in the recipe. A researcher should be able to locate the task, cameras, data selection, learner, model, budgets and evaluation without reading internal factories.

| Target in NexuLibrary | Ownership and migration |
| --- | --- |
| `configs/robotics/so101/{joint_reach,end_effector_reach,object_reach,pick_lift,pick_place,push,stack}/` | Keep reach variants distinct. Fold spaced resets, tray/region and stack orders into explicit parameters only where compatible. Preserve named historical distributions and predicates. |
| `configs/robotics/so101/{multi_task,sequences}/` | Split independent instruction sampling from continuous place-then-lift episodes. Preserve horizon, distractor and recovery checks. |
| `configs/robotics/unitree_g1/{locomotion,motion_tracking,pick_place}/` | Keep velocity, tracking and manipulation separate. Preserve G1 IK-Abs versus Apple-to-Plate bindings. Check older locomotion paths before consolidation. |
| Franka reach and MuJoCo humanoid locomotion | Preserve existing public/private ownership, entry points and native metrics. Do not copy examples just for symmetry. |
| `src/nexulibrary/robotics/robots/` | Embodiment, sensors, joint order, units, limits, control mappings and calibration. |
| `tasks/`, `evaluation/` | Physical goals, resets, rewards, predicates, instruction metadata and independent suites. Share only identical semantics. |
| `data/`, expert and simulator modules | Collection, expert actions, sampling and recording views. Keep privileged state out of deployable inputs. Extract separate modules only for actual reusable implementations. |
| `models/`, `training/` | Native model behavior and reusable learning assembly respectively. Move chunk assembly out of ACT. No concrete cohort checks inside SmolVLA. |
| `experiments/robotics/`, `reports/robotics/`, `tests/robotics/` | Separate research variants, evidence and tests. Preserve artifact references and old factory resolution. |

Avoid mass renames. Migrate one working path at a time with old and new resolutions compared. Keep necessary legacy aliases for saved configurations, without maintaining duplicate implementations. Do not create empty folders or unsupported recipe stubs.

### 3. Extract common policy behavior at the existing layer boundary

In public `library/src/nexuml_library/layers/model/`, extract the shared ACT/Diffusion build and runtime logic from `lerobot_act.py` into `lerobot_policy.py`. Use a small typed LeRobotPolicy parent for compatible definitions and a shared PipelineLayer runtime for compatible behavior. Migrate ACT, Diffusion and the private SmolVLA adapter. Keep native constructors, losses, processors, masks, language and action decoding where they differ. Leave chunk scheduling and selective reset under existing policy ownership. No dispatch on robot names, model names or dataset subclasses.

Review private `layers/model/pretrained.py` before extracting a reusable HuggingFaceTransformer loader/definition into the public model package. Preserve timm, audio, pooling, freezing and existing single-tensor consumers. Support named multimodal inputs and local cached assets. Share compatible loading with a real consumer such as Cosmo's encoder. Keep native policy loading when a policy owns its backbone. Hub hosting alone implies no inheritance requirement. Keep optional imports lazy, make downloads explicit and avoid enabling remote code implicitly.

For LeWAM and Cosmo preserve native VAE, calibration, EMA, optimizer, RNG, rate and export semantics. Use existing stage/checkpoint mechanisms for real supported workflows. Keep patched sources and unavailable weights visible. FLUX 3 Action remains blocked until shared encoder access, native API, 30 Hz inputs and control mapping are verified. No fake adapter or implicit resampling. Keep one supported environment and normal lockfile policy.

### 4. Separate the training subset from the evaluation catalog

Replace the fixed four-label equality and TASK_WEIGHTS in `data/multitask_cohort.py` with scenario inputs. Keep the old 2/2/1/1 distribution as a reproducible preset. Support balanced and explicit weights, deterministic budgets and train-only statistics. Preserve native temporal offsets, valid masks and split identities. Report unique parent counts alongside windows. Retain failed demonstrations for audit or explicitly selected world-model targets.

Resolve stable task IDs to prompt text before training. Package the declared compatible catalog, processors, action contract, timing and normalization independently of local task indices. Fit no normalization on unseen tasks. Test push-only, each order, pairs and the full set with permuted indices. A declared unseen instruction may fail behaviorally. It must reach the native processor. Unknown IDs must fail. Preserve held-out wording and independent physical goals when testing instruction following.

Check fixed-goal, mixed-goal and camera push dwell and no-pickup logic explicitly. Preserve legacy behavior under its historical identity where required. Keep continuous gripper and binary jaw distinct. Verify actual control timing alongside simulated time.

### 5. Make the workstation guide executable

Target commands after one shared setup, with TASK, DATASET and RUN supplied by the operator. These are acceptance examples for the implementation.

```bash
nexuml collect --scenario-file "$TASK/dataset.py" --output "$DATASET" --episodes 500
nexuml train --scenario-file "$TASK/smolvla.py" --run-dir "$RUN" --param "data_path=$DATASET"
nexuml play "$RUN/policy" --viewer viser --real-time
nexuml evaluate "$RUN/policy" --param tasks=all
nexuml train --resume "$RUN"
```

Use a small explicit budget in smoke tests. Define episode budget scope, attempts and split allocation in the recipe and print resolved counts. Collection composes existing recorders and export-dataset. Keep standalone conversion available. Online PPO omits collection and data_path. Resume uses an interrupted run or explicit extended budget. Keep --trainer-checkpoint, --scenario-file, independent export and --fetch-missing compatible. Print exact checkpoint, policy, run and MLflow paths, especially after resume. Never infer the scored package from a mutable latest pointer.

Use existing handoff metadata and trusted installed components for play/evaluate defaults. Keep explicit overrides for portability. Detect missing inputs before starting Isaac when possible. Keep Viser, SSH and MLflow instructions short. No workstation-specific mount assumptions in the SDK.

## Risks / Trade-offs

- Changing normalizers or temporal indexing can silently alter actions. Compare seeded batches, outputs, resets and continuation before and after each migration. Keep the old route until parity is established.
- Shared code can erase physical differences. Test negative controls and preserve separate suites. Record deliberate semantic corrections as new benchmark identities.
- A successful smoke can hide poor learning. Track each requested model against region, tray, push and both stack orders with separate columns for recipe, clean lifecycle, learned behavior and D9. Use the [D9 protocol](../add-episodic-physical-ai-learning-workflows/design.md#d9-what-counts-as-a-working-scenario) and existing teacher floors, push screen, uncertainty and failure accounting. Preserve WAM forecast versus control evidence separately. Missing hardware, gated weights and human checks remain open.
