# Design

## Context

Start with NexuML `rg/clean_robotics`, NexuLibrary `cleanup/nex-212-library-configs` and the tutorial consumer `rg/robotics`. Check current heads and local edits, especially WORKSTATION.md. The existing public SDK already separates live interaction from temporal datasets. Preserve both. The current four-prompt fit selected 24 windows for 12 updates and scored 0/12 in development. It demonstrates execution only. The private scripts for specialist comparisons must cease to be prerequisites.

## Goals / Non-Goals

**Goals**

- An operator can select a task directory and use the same commands across supported models. An author can understand or change the experiment in its Python scenario.
- A push-only fit and a pooled fit can produce comparable policy packages for the same evaluation catalog. Preserve task semantics across robots and historical runs.

**Non-goals**

No NexuFL code, robot deployment, training a foundation model from scratch at scale, large training campaign, second trainer, parallel registry, configuration language or forced common action space. This change does not declare existing research probes production-ready.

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

### 6. Public framework, private research

Keep generic contracts, CLI behavior, compiled policy execution and reusable LeRobotPolicy and HuggingFaceTransformer integration in NexuML. Keep existing public ACT and Diffusion consumers working. All new concrete heads, VLA/WAM adapters, robot bindings, experiments, trained artifacts and novel objectives belong in private NexuLibrary. Public tests use generic fixtures. Inspect built wheels, docs and export dependencies for unintended disclosure. An exported actor can contain private code or weights. Keep it private.

Use the following paths relative to `src/nexulibrary/robotics/`. Reuse an existing equivalent rather than creating duplicate files.

| Location | Responsibility |
| --- | --- |
| `models/action_heads/{regression,diffusion,flow_matching}.py` | Trainable conditional heads and native sampling |
| `models/{smolvla,flux3_action,cosmos3_edge}/` | Native model, feature and policy bindings, with processors and checkpoint metadata |
| `models/encoders/` | Reusable state and embodiment projections when needed |
| `robots/{so101,aloha_mini,franka,unitree_g1}/` | Sensor, actuator, controller and calibration bindings |
| `tasks/`, `data/`, `evaluation/` | Reuse task predicates, collection, normalization and held-out suites across compatible embodiments |
| `configs/robotics/` at the private repo root | Task-first recipes, including `multi_embodiment/manipulation/` and a small phased example |

### 7. Compose policies with existing layers

A RobotPolicy recipe builds a PipelineSpec. Use LayerSpec keys for camera and language features, measured state, context, optional embodiment features, targets and masks. Native policies may remain single components. Offer backbone extraction only at a documented feature boundary. Retain native attention, conditioning and token conventions. A replaced head starts as new weights unless a verified mapping exists. Demonstrate both native expert adaptation and a pretrained encoder feeding a custom head. Demonstrate a compatible pretrained VLA or WAM feature path separately from a generic encoder.

Use the same temporal windows, context interface, action encoding, split and evaluation starts for three complete private heads. Predict [batch, horizon, action dimension] with horizon one supported. Compute losses on valid targets only. Prevent padded inputs from affecting valid outputs. Reject empty supervision or skip explicitly without an optimizer update.

- Regression uses a conditional MLP and a declared masked regression loss.
- Diffusion samples timesteps and noise, trains a conditioned denoiser with a declared prediction target and noise schedule, then performs reverse sampling with configurable inference steps. Store schedule and sampler settings.
- Flow matching interpolates from noise to target, conditions on time and context, learns the corresponding velocity and integrates from noise to actions. Record path, solver, step count and direction.

Use tested primitives where available. Each head needs a real loss, gradients, inference, continuation and reload. A wrapper around an entire existing policy cannot stand in for a custom head. Keep action targets, future observations, critics and training-only losses out of actor inputs. Verify seeded decoded predictions across export. Compare task success, latency, throughput, memory, parameter counts and sample budgets, stating pretraining differences.

### 8. Separate action prediction, meaning and execution

Reuse physical tensor and interaction contracts for frame, units, ordered joints, control mode, absolute versus delta reference, gripper convention, arm grouping, timestamp and rate. Specify rotation conventions for Cartesian targets. Keep the learned head independent of the controller. Use ActionChunkSpec and CompiledPolicy for horizon, stride, reset and replanning. Avoid a second queue inside native policies. Verify actual command age and buffer behavior when inference is slow.

Keep G1 velocity, motion tracking and IK-Abs contracts intact. Test a high-level reference consumed at a different controller rate using an existing binding or deterministic fixture. Reject incompatible references, reset both levels and report stale commands. Full humanoid skill learning is separate.

Normalization is part of the executable policy. Persist strategy, ordered channels, statistics or bounds and provenance. Support compatible checkpoint statistics, selected-train-only statistics and fixed physical mappings. Binary grippers use explicit open/close semantics. Exercise zero and near-zero variance in state and action channels. A push-only fit must retain the ability to issue both gripper states for a shared manipulation catalog. Test injected commands through actual decoding rather than assuming a specialist learned grasping. Reject incompatible transforms or require explicit recalibration before transfer. Never derive bounds from held-out tasks.

### 9. Fine-tune and transfer compatible components locally

Resolve semantic groups from existing stage names or a model's explicit native mapping. Examples include backbone, state encoder, world component, action expert, input/output projections, value head and adapters. List group membership, tensor identity, shape, dtype, relevant physical and normalization contracts and trainable/frozen counts. Account for tied tensors once and distinguish parameters from buffers. Keep optimizer membership, selective weight transfer and complete actor packaging independent.

Build on CheckpointLoadSpec include/exclude and freezing. For explicit transfers enforce exact selected-key compatibility by default even if legacy loading is permissive. Report retained, initialized, skipped and rejected state before training. Reject silent partial loads, conflicting aliases and same-shaped tensors with incompatible meanings. Verify frozen tensors and relevant running state remain unchanged. Preserve complete execution dependencies in actor exports. The SDK has no aggregation, cluster assignment, server state or client update logic.

### 10. Run native foundation models

Verify the installed library, official checkpoints, processors, permitted use, access, memory and supported training path for each model before loading. Record resolved identities in run evidence. Keep one maintainable environment. Require isolated offline fit without Isaac startup, nonzero intended updates, interrupted continuation, standalone packaging and independent simulated control for each model. Test input/output parity against upstream on a fixed batch and seeded inference.

- [FLUX 3 Action](https://huggingface.co/docs/lerobot/en/flux3) starts with the SO-101 checkpoint. Recheck shared encoder access after the earlier 403. Validate 30 Hz scene/wrist capture, measured state versus commanded actions, arm deltas, gripper, causal history and processor round trip. Recapture if necessary. Verify supported trunk adaptation and head updates. Keep new-embodiment training distinct from checkpoint adaptation.
- [Cosmos 3 Edge](https://huggingface.co/docs/lerobot/en/cosmos3) requires its own compatible data view, native adaptation, conditioning, temporal alignment, sampler and decoding. Use a supported embodiment and document the mapping. Preserve existing Cosmo and LeWAM workflows. Neither satisfies Edge acceptance.

Start with supported parameter-efficient tuning. Full-weight tuning is an explicit option only where verified. For each model declare supported action, latent or video outputs and independent forecast metrics. Do not invent a video decoder for an action-only deployment path. An inaccessible model remains an open implementation task with a precise blocker.

### 11. Expand simulation and local transfer

Verify exact AlohaMini asset, arm layout, grippers, camera transforms, controllers and initialization before collection. Implement pick-and-place, push and both stacking orders plus a bimanual handover with support, transfer, release and no-drop checks. For Franka preserve reach and add lift, region/tray placement, push and both stack orders. Keep physical variants separate. For each new robot validate positive and negative controls, collect splits, train a specialist, export, watch and score on independent starts. Include at least one multi-task run per new robot. Define robot-specific reachable suites before fitting and retain original SO-101 D9 conditions.

Compare independent specialists and a centrally trained shared representation across SO-101, AlohaMini and Franka on common tasks. Use robot-specific state projections and compatible action heads or separate heads/controllers. Compare frozen-backbone head adaptation with selective backbone fine-tuning. Route by declared embodiment, verify gradients reach only intended components and report seen/unseen robot-task pairs, interference and retention. Keep test parents and descendants excluded. A new task or embodiment may fail behaviorally even if its binding is correct.

### 12. Training phases are ordinary runs

Pipeline stages execute within a forward pass. Training phases each call the existing training path with their own scenario, run directory, optimizer, budget and inputs. First support explicit standalone invocation. Example target interface using a scenario parameter for weight initialization:

```bash
nexuml train --scenario-file "$TASK/visual.py" --run-dir "$RUN/visual"
nexuml train --scenario-file "$TASK/actions.py" --run-dir "$RUN/actions" --param "init_from=$VISUAL_CHECKPOINT"
nexuml train --scenario-file "$TASK/refine.py" --run-dir "$RUN/refine" --param "init_from=$ACTION_CHECKPOINT"
```

Each path comes from the preceding successful run's printed complete trainer checkpoint. A phase transition loads compatible weights and starts fresh optimization by default. Resume restores the same phase including optimizer, scheduler, RNG, counters and native state. Preserve both parent and child artifacts.

Offer optional automatic chaining as a short ordered list in a Python scenario invoked through `nexuml train`. Reuse the same execution entry point per phase, passing the preceding completed checkpoint by identity. No DAG engine, separate trainer, shell glue or new config language. Resolve the plan before execution. Use run-local lineage metadata for phase identity, input/config identity, effective trainable groups, source checkpoint digest and outputs. Stop on failure, never advance from a partial artifact, skip verified completed phases on resume and reject changed predecessors unless explicitly starting a new lineage. Manual invocation must stay fully functional.

Demonstrate video-only representation adaptation followed by labeled action training and a compatible refinement phase. Use TrainingSpec.loss_keys for a real weighted objective and test gradients. Keep video-only inputs free of fabricated actions. Distinguish demonstrations, executed commands, corrections, rewards, failures and simulation provenance. Test masking of missing targets. Use a compatible visual objective for action-free data. Keep RL rollout requirements intact. A teacher can generate trajectories for later distillation. Direct PPO on arbitrary pretrained chunks, universal mixed-objective scheduling and physical deployment are outside scope.

## Risks / Trade-offs

- Changing normalizers or temporal indexing can silently alter actions. Compare seeded batches, outputs, resets and continuation before and after each migration. Keep the old route until parity is established.
- Shared code can erase physical differences. Test negative controls and preserve separate suites. Record deliberate semantic corrections as new benchmark identities.
- A successful smoke can hide poor learning. Track each requested model against region, tray, push and both stack orders with separate columns for recipe, clean lifecycle, learned behavior and D9. Use the [D9 protocol](../add-episodic-physical-ai-learning-workflows/design.md#d9-what-counts-as-a-working-scenario) and existing teacher floors, push screen, uncertainty and failure accounting. Preserve WAM forecast versus control evidence separately. Missing hardware, gated weights and human checks remain open.
