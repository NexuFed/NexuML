# Target NexuLibrary robotics layout and migration contract

This is the authoritative target inventory for this change, replacing the old experiment-directory inventory in design D5. It is the agreed restructuring of NexuLibrary, not a second framework. Implement existing behavior first, then add real functionality in curriculum order. The exact file names below identify ownership and scenario entry points; future files are created only when their functionality is implemented. No empty stubs, speculative interfaces, duplicate native implementations or Cartesian product of scenarios. A proposed path that proves genuinely redundant may be omitted only with an explicit replacement mapping and rationale in the acceptance report; never silently drop a workflow. Standard Python __init__.py files are implicit where needed for the package/import mechanism.

## Repository boundaries

| Owner | Responsibilities |
| --- | --- |
| Isaac Sim/Lab | Assets, native articulations, physics, task config, controllers, sensors, recorder, teleoperation and replay |
| AutoData | Native subtask annotation and transformed/motion-planned demonstration generation |
| LeRobot / upstream policy packages | Native dataset I/O, ACT, Diffusion Policy, SmolVLA and model-specific native networks/processors/loss/sampling |
| TorchRL | RL objective, distributions, exploration, replay and value estimation primitives |
| NexuML core | ScenarioSpec, compiler, training and execution lifecycle, structured typed contracts, policy artifacts, tracking, evaluation, CLI/SDK |
| Public nexuml_library (NexuML/library) | Generic optional Isaac, Arena, viewer, RL algorithms, dataset backends, reusable model adapters |
| Private nexulibrary (NexuLibrary/src) | Embodiments, concrete tasks, policy compositions, robotics training presets, collection recipes, benchmark conditions |
| NexuLibrary/configs | Small executable scenario compositions, inputs and experiment-specific overrides |
| Ray | Existing local/cluster execution, placement and scheduling; not a new robotics framework |
| NexuMLTutorial | Public minimal reproducible examples with no dependency on private NexuLibrary |
| NexuFL | Future local policy learning/aggregation handoff; inspect its TD3 reference, no NexuFL modifications in this change |

Do not import NexuFL as a dependency to implement TD3. Do not copy upstream Isaac task engines, TorchRL objectives or LeRobot policies. Retain the current PipelineLayer/nn_module, LayerDefinition, FactorySpec, InteractionSpec, CompiledPolicy and discovery mechanisms. Generic algorithms and generic adapters belong in public nexuml_library; private robotics model files express actual compositions or genuinely private adaptations, not wrappers around wrappers. Training type and architecture are distinct: PPO/TD3/SAC and imitation/online refinement are learning methods; ACT, VLA, WAM and MLP are policies/models. Keep structured images, proprioception, language, history and privileged fields distinct until the selected model requires a transformation. No unconditional flattening, model-family branches in core, new config language, giant robot registry, abstract task/model base hierarchy or new trainer/orchestrator.

## 1. Exact target private source inventory

~~~text
NexuLibrary/
  src/nexulibrary/
    robotics/
      robots/
        so101/
          robot.py
          actions.py
          sensors.py
          reference.py
          reference-asset.json
        unitree_g1/
          robot.py
          actions.py
          sensors.py
          controllers.py
      tasks/
        joint_reach.py
        end_effector_reach.py
        object_reach.py
        pick_lift.py
        pick_place.py
        cube_stack.py
        multi_object.py
        locomotion.py
        motion_tracking.py
      models/
        mlp.py
        visual_actor.py
        act.py
        diffusion_policy.py
        smolvla.py
        lewam.py
        cosmo.py
        residual_policy.py
      training/
        ppo.py
        td3.py
        sac.py
        imitation.py
        distillation.py
        world_action.py
        dagger.py
        hil_serl.py
        residual_rl.py
      data/
        recording.py
        scripted.py
        teacher.py
        teleoperation.py
        autodata.py
        datasets.py
        export.py
        curation.py
        augmentation.py
      evaluation/
        reaching.py
        manipulation.py
        locomotion.py
        robustness.py
        metrics.py
        world_prediction.py
~~~

Existing non-robotics packages are untouched. Keep existing MuJoCo humanoid capability and tests working; move robot/task-specific definitions to appropriate robot/task ownership only when behavior-preserving (do not delete or silently replace MuJoCo with Isaac). Preserve existing policy-interface.json content/identity (target robots/so101/policy-interface.json if still a needed reference, otherwise derive and validate the identical declared interface from native config and retain original provenance). Include required JSON/assets as package data in wheels; never rely on checkout-relative resources.

### File responsibilities and boundaries

| File(s) | Responsibility |
| --- | --- |
| robots/*/robot.py | Native asset, articulation, actuator, default pose, embodiment configuration; no reward or model imports |
| robots/*/actions.py | Joint position/velocity, gripper, Cartesian pose/IK interface as supported, names/order/limits/units, validated adapter to native controller |
| robots/*/sensors.py | Joint telemetry, workspace/front/wrist cameras and calibration, optional other sensors; choose views and sizes from scenario |
| robots/so101/reference.py, reference-asset.json | Asset provenance, identity and joint/interface validation |
| robots/unitree_g1/controllers.py | Verified 29-body-DoF embodiment-specific low-level controller, hand/WBC/AGILE bindings and rates |
| tasks/joint_reach.py | Native five-action joint tracking; fixed gripper, goal/reset, tolerance/dwell |
| tasks/end_effector_reach.py | Cartesian target position/orientation, reset/reach predicate |
| tasks/object_reach.py | Object-relative reach and localization, measured target distance |
| tasks/pick_lift.py | Grasp, lift, hold and failure predicates |
| tasks/pick_place.py | Place in tray/target region, release and settle; NOT stacking |
| tasks/cube_stack.py | Existing red-on-blue and reverse blue-on-red six-action Newton task, scene/reward/reset and success; keep original task revision |
| tasks/multi_object.py | Distinct objects/goals/instructions, native instruction-specific outcomes and variation |
| tasks/locomotion.py, motion_tracking.py | Native G1 velocity, fall, tracking and reference-motion task definitions |
| models/mlp.py, visual_actor.py | State actor/critic and vision/proprioceptive actor compositions; asymmetric critic configuration via selected fields |
| models/act.py, diffusion_policy.py | Native LeRobot scratch ACT and Diffusion Policy compositions and processors/chunks |
| models/smolvla.py | Pretrained native VLA with runtime language and selected cameras; no dataset split/device/scene constants |
| models/lewam.py | Native VAE and world/action heads, calibrated latent stats/processor, native loss and portable inference composition |
| models/cosmo.py | Native pretrained VAE/WAMDiT/DDIM, optional DINO/text encoder, native processor and relative-action/timebase adapter |
| models/residual_policy.py | Small bounded residual composition over frozen policy; not another implementation of RL |
| training/ppo.py, td3.py, sac.py | Robotics training/collector presets over public algorithms; not algorithm reimplementations |
| training/imitation.py, distillation.py | Native offline supervised loss/optimizer presets and frozen-teacher visited-state training presets |
| training/world_action.py | Stage configuration for VAE train/resume, calibration, world/action train, ablation and export through existing lifecycle |
| training/dagger.py, hil_serl.py, residual_rl.py | Later corrective data and post-training recipes using maintained algorithm/collection seams; no independent trainer |
| data/recording.py | Configure native synchronized recorder, typed sensor/action/outcome mappings and capture/replay options |
| data/scripted.py | Task-specific scripted expert and native IK; share functions and annotate actual milestones |
| data/teacher.py | Rollout and record a validated exported teacher/autonomous policy via existing lifecycle |
| data/teleoperation.py | Native Isaac simulated input/controller selection, capture/reset; no physical actuation |
| data/autodata.py | Native AutoData subtask/embodiment bindings, generation recipe and validation |
| data/datasets.py | Select data root/manifest, features, lineage-aware split and temporal/model views; model-specific view helpers only where necessary |
| data/export.py | Configure existing HDF5/LeRobot/Lance backend export; no second reader/writer |
| data/curation.py, augmentation.py | Outcome/intervention eligibility, parent-group splits, randomization and cheap consistent train transforms |
| evaluation/reaching.py | Independent joint and Cartesian goals/conditions and Arena suite composition |
| evaluation/manipulation.py | Common Arena manipulation suites, milestone aggregation, input-contract-aware bindings |
| evaluation/locomotion.py | Native velocity, fall and motion tracking suites |
| evaluation/robustness.py | Frozen physical, visual, recovery, instruction and OOD conditions |
| evaluation/metrics.py | Shared robotics metrics only where needed; task owns native success predicate |
| evaluation/world_prediction.py | Restored-state actual-vs-predicted counterfactual evaluation, prediction baselines and horizon metrics |

Do not prematurely split small files. If Cosmo or another model genuinely needs multiple modules after extracting reusable upstream adapters, use a real subpackage (e.g. models/cosmo/{model.py,processor.py,policy.py}) in place of its single module, with a recorded migration; never retain competing implementations. Robot-specific native task bindings are explicit: a task may support only the robots whose native composition and contracts were verified. There is no universal fictitious task adapter.

### Generic public implementation locations

~~~text
NexuML/library/src/nexuml_library/
  reinforcement/
    algorithms/
      ppo.py             # existing TorchRL ClipPPOLoss and GAE
      td3.py             # new, native TD3Loss/SoftUpdate
      sac.py             # new after shared off-policy lifecycle
      distillation.py    # existing
    policies.py          # actor/value/critic compositions as appropriate
  environments/
    isaaclab.py
    isaaclab_config.py
    isaaclab_recording.py
    isaaclab_replay.py
    _isaaclab_runtime.py
    _isaaclab_viser.py
  evaluation/
    arena.py
  data/
    lerobot.py
    lerobot_export.py
  layers/model/
    lerobot_act.py
    lerobot_act_inference.py
~~~

These are ownership anchors, not a requirement to duplicate them in NexuLibrary. Place genuinely generic new model adapters alongside maintained model components; select smallest useful files after auditing existing interfaces. Use existing src/nexuml/training/reinforcement.py, src/nexuml/core/policy.py, src/nexuml/evaluation/policy.py, src/nexuml/interaction/playback.py, CLI and execution seams. Off-policy state lives in learner lifecycle, not robot configs.

## 2. Exact target executable scenario catalogue

~~~text
NexuLibrary/configs/robotics/
  README.md
  so101/
    joint_reach/
      ppo.py
      td3.py
      imitation.py
      evaluation.py
    end_effector_reach/
      ppo.py
      evaluation.py
    object_reach/
      ppo.py
      ppo_vision.py
      evaluation.py
    pick_lift/
      ppo.py
      td3.py
      collect.py
      act.py
      smolvla.py
      lewam_vae.py
      lewam_world.py
      evaluation.py
    pick_place/
      ppo.py
      td3.py
      collect.py
      act.py
      diffusion_policy.py
      smolvla.py
      evaluation.py
    cube_stack/
      ppo.py
      ppo_mixed.py
      ppo_warmstart.py
      ppo_vision.py
      td3.py
      sac.py
      distillation.py
      collect.py
      act.py
      diffusion_policy.py
      smolvla.py
      lewam_vae.py
      lewam_world.py
      lewam_action_only.py
      cosmo.py
      dagger.py
      residual_rl.py
      hil_serl.py
      rsl_baseline.py
      evaluation.py
    multi_object/
      collect.py
      smolvla.py
      cosmo.py
      evaluation.py
  unitree_g1/
    locomotion/
      ppo.py
      distillation.py
      evaluation.py
    motion_tracking/
      ppo.py
      evaluation.py
    pick_place/
      collect.py
      smolvla.py
      lewam_vae.py
      lewam_world.py
      evaluation.py
~~~

This is an exact target catalogue, phased rather than a demand to instantiate every future file today. All existing supported workflows must be migrated and qualified; curriculum adds the new task families; later corrective RL, multi-object Cosmo and G1 VLA/WAM files are gated by actual feasibility in the common environment and the quality roadmap. G1 pick_place may use the existing Apple-to-Plate task if that is the qualified compatible benchmark; do not imply generic loco-manipulation coverage. No new GR00T/SONIC work. Keep meaningful reference artifacts (initial-actor.safetensors, provenance, seed162.npy, existing tests and reports) in explicit artifact locations; recommended checkpoint location configs/robotics/so101/cube_stack/artifacts/initial-actor.safetensors with provenance manifest and original hash. User supplies checkpoint explicitly when selecting warmstart. Do not bundle generated datasets/weights/logs as source or hardcode paths.

Each normal train/evaluate scenario exposes scenario() -> ScenarioSpec using existing public types. Typical scenario is ~30–60 lines of explicit composition: select robot and action/camera contract, task, model and policy pipeline, optional dataset, training spec, evaluation environment and options, exports/execution. No model class, native simulator callback, file conversion or optimizer loop in scenario. Collection entry points compose existing capture/export SDK; if generic record CLI is needed, extend existing CLI/SDK narrowly (see roadmap). Native RSL-RL comparison is a small upstream runner recipe, not a parallel production lifecycle.

Illustrative composition (names illustrative, not promised current APIs; implement through actual existing component APIs):

~~~python
def scenario() -> ScenarioSpec:
    robot = SO101()
    task = cube_stack(robot)
    model = state_actor(task)
    arena_env, evaluation_options = manipulation_benchmark(task, model)
    return ScenarioSpec(
        name="so101-cube-stack-ppo",
        interaction=InteractionSpec(
            environment=task.environment,
            evaluation_environment=arena_env,
        ),
        pipeline=model.pipeline,
        policy=model.policy,
        training=manipulation_ppo(total_frames=5_000_000),
        policy_evaluation=evaluation_options,
    )
~~~

For SmolVLA use the SAME task with native VLA model/processor and selected camera/language observation contract, demonstration_dataset(task, model=...), and imitation training spec. Arena environment attaches to InteractionSpec.evaluation_environment; PolicyEvaluationSpec is only evaluation options. Do not fabricate a new SO101/Task/Model facade solely to match pseudocode. Compose actual typed definitions/factories. Derive action dimensions from verified native interfaces. Prefer explicit Python and existing overrides over new builders.

## 3. Exact migration map (behavior-preserving first)

| Current path (relative to NexuLibrary) | Target ownership / entry point |
| --- | --- |
| src/nexulibrary/robotics/so101/__init__.py | new package exports; compatibility only as needed for supported artifact imports |
| src/nexulibrary/robotics/so101/reference.py, reference-asset.json | robotics/robots/so101/reference.py, reference-asset.json |
| src/nexulibrary/robotics/so101/policy-interface.json | robots/so101/policy-interface.json or identical validated native declaration |
| src/nexulibrary/robotics/so101/environment.py | robots/so101/robot.py and tasks/joint_reach.py, keep registered identity/contract |
| src/nexulibrary/robotics/so101/task.py | tasks/joint_reach.py plus embodiment action/sensor definitions |
| src/nexulibrary/robotics/so101/arena.py | evaluation/reaching.py; preserve native reach suite/training |
| src/nexulibrary/robotics/so101/ppo.py | models/mlp.py + training/ppo.py + joint_reach/ppo.py |
| src/nexulibrary/robotics/so101/imitation.py | data/recording.py, data/scripted.py, data/datasets.py, training/imitation.py + joint_reach/imitation.py |
| configs/robotics/so101_joint_reach/scenario.py | so101/joint_reach/ppo.py |
| configs/robotics/so101_imitation/so101_imitation.py, so101_local_fit.py | so101/joint_reach/imitation.py plus shared collection/model/data components (retain original collection workflow) |
| configs/robotics/so101_arena/so101_arena.py, so101_arena_train.py | so101/joint_reach/evaluation.py and ppo.py (Arena training variant selectable; retain separate goal conditions) |
| configs/robotics/so101_pick_place/pick_place_task.py | tasks/cube_stack.py, robots/so101/actions.py and sensors.py |
| src/nexulibrary/robotics/so101/pick_place_task.py, placement_ppo.py | tasks/cube_stack.py (shared scene), tasks/multi_object.py (pick-place/push/stack goals), robots/so101/actions.py and training/ppo.py; expose `isaac-so101-placement-ppo` via so101/cube_stack/ppo_mixed.py. Keep continuous gripper separate from binary-gripper starter weights. |
| configs/robotics/so101_pick_place/scenario.py | so101/cube_stack/ppo_warmstart.py, existing Ray execution profile |
| configs/robotics/so101_pick_place/ppo_local.py | same ppo_warmstart.py with local execution preset/overrides |
| configs/robotics/so101_pick_place/initial-actor.safetensors | explicit warmstart artifact, same bytes and provenance |
| configs/robotics/so101_pick_place/scratch.py | so101/cube_stack/ppo.py |
| configs/robotics/so101_pick_place/rsl_baseline.py | so101/cube_stack/rsl_baseline.py |
| configs/robotics/so101_pick_place/capture.py | data/recording.py, teacher.py, sensors.py + so101/cube_stack/collect.py |
| configs/robotics/so101_pick_place/scripted.py | data/scripted.py |
| configs/robotics/so101_pick_place/episodes.py | data/export.py, datasets.py, curation.py |
| configs/robotics/so101_pick_place/act.py, act_wrist.py, act_workspace.py | models/act.py + so101/cube_stack/act.py; front+wrist, wrist-only, workspace+wrist are named/explicit config variants |
| configs/robotics/so101_pick_place/smolvla.py, smolvla_paired.py, smolvla_policy.py | models/smolvla.py + cube_stack/smolvla.py and multi_object/smolvla.py; shared native package export and runtime instruction |
| configs/robotics/so101_pick_place/lewam_vae.py, lewam_world.py, lewam_policy.py | models/lewam.py + training/world_action.py + cube_stack/lewam_vae.py, lewam_world.py, lewam_action_only.py |
| configs/robotics/so101_pick_place/cosmo.py, cosmo_policy.py, cosmo_runtime.py | models/cosmo.py + cube_stack/cosmo.py |
| configs/robotics/so101_pick_place/cosmo_data.py | data/datasets.py or private model-specific view adjacent to Cosmo; no second canonical dataset |
| configs/robotics/so101_pick_place/vision.py | models/visual_actor.py + training/distillation.py + cube_stack/ppo_vision.py and distillation.py |
| configs/robotics/so101_pick_place/arena_evaluation.py, arena_evaluation_reverse.py, arena_evaluation_state.py, arena_evaluation_workspace.py, arena_evaluation_wrist.py | evaluation/manipulation.py + cube_stack/evaluation.py with explicit input, instruction and camera variants |
| configs/robotics/g1_locomotion/scenario.py, velocity_task.py, distill.py, distillation_task.py | robots/unitree_g1, tasks/locomotion.py, training/distillation.py + unitree_g1/locomotion/{ppo.py,distillation.py,evaluation.py} |
| src/nexulibrary/robotics/mujoco_humanoid.py | preserve supported MuJoCo humanoid implementation and scenario compatibility; extract only with verified matching behavior |
| Old robotics README files | one navigable configs/robotics/README.md and focused existing documentation; retain precise reproduction commands/provenance in reports |

Before moving files, inventory actual HEAD of both repos, all import paths, entry points, discovery names, serialized factories, package modules, staged sibling files, tests, old trainer checkpoints, warm-start actor, data artifacts and external consumers. Preserve explicit revisioned task/action contracts (old reach vs stack, reverse placement, camera choices, physics, reset conditions and rates). Run baseline and regression before changing learning behavior. Make old supported artifacts load via a minimal compatibility mechanism or documented versioned migration with seeded output parity; no permanent duplicate implementations. Move importable factories to installed NexuLibrary so Ray workers can reconstruct them without fragile relative imports, manual PYTHONPATH, ad hoc sibling staging or private test checkout. Stage only selected external inputs/assets via existing mechanism. Verify wheel package data, discovery, serialization and workers. Remove obsolete paths only after migration/reproducibility checks. Retain historical report links/receipts and map old commands to new ones.

## 4. Tests and reports layout

~~~text
NexuLibrary/tests/robotics/
  robots/
  tasks/
  models/
  training/
  data/
  evaluation/
  integration/
NexuLibrary/reports/robotics/
  so101/
  unitree_g1/
~~~

Move existing tests according to ownership rather than deleting them: test_so101_identity.py and test_so101_native.py (robot/native contract), test_isaaclab_so101.py (integration), test_so101_placement.py (task), test_so101_arena.py (evaluation), test_so101_imitation.py (data/model integration), test_mujoco_humanoid.py (integration). Keep benchmarks/so101_learning_comparison.py, so101_learning_followup.py, so101_placement_readiness.py, g1_velocity_comparison.py and fixtures/seed162.npy, so101_local_fit_contract.json reproducible; benchmark harnesses may remain in benchmarks and fixtures directories. Add focused tests for new behavior only, including runtime instructions, manifest splits, action semantics, TD3/SAC replay/targets, stage/export/reset, viewer isolation, curriculum success and independent evaluation. Keep generic unit/regression tests in NexuML. Store revision-bound benchmark results, manifest/lock identities, summary JSON/trace and instructions, not large generated assets, in reports/robotics/<robot>; preserve historical reports/physical-ai evidence. Use the actual test style and CI; simulator tests can be resource-gated but never presented as passed if skipped.

## 5. Runtime choices not scenario duplication

Apply [D10](design.md#d10-scenario-inputs-and-the-merge-decision) to existing paths. `configs/robotics/` owns experiment choices. `src/nexulibrary/robotics/` receives explicit inputs. Neither NexuML nor the public or private reusable libraries may read robot-specific environment selectors. A temporary legacy translation belongs solely in the affected scenario entry point. Document its replacement and remove it from normal commands. Preserve old package and checkpoint loading independently of shell compatibility.

- One scenario can select local or Ray execution through the existing execution profile and ordinary overrides; no separate ppo_local and ppo_ray implementations. Keep device selection, resource placement, worker count, dataset paths, model revision, budget, camera selection, seeds and checkpoints explicit in config/CLI; no hardcoded cuda:0 in components or fixed data episode numbers.
- Viewer is an execution choice: default headless; opt in for online training, capture, evaluation or playback. Do not bake live training into a general scenario or package. Retain one optional camera/viewer preset, safe loopback and existing private transport.
- Reuse the same packaged policy for evaluate/play/collection, with compatible native task environment and contract. Benchmark suite is separate from playable environment. No training data needed for exported inference.
- Model-specific export uses existing NexuML export lifecycle; remove per-experiment exporter CLIs once parity is proven. Dynamic language is runtime context, not a separate frozen instruction package.
- Keep existing unified uv environment, with exact dependency resolutions in uv.lock; record actual source/model/processor/artifact identity for reproducibility, do not hardcode versions gratuitously. Separate processes/jobs may share the same installed runtime. No extra environments.
