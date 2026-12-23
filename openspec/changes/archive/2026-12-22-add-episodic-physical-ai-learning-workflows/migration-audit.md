# Pre-move inventory (0A.1, 2026-12-13)

NexuML `rg/clean_robotics` and local `dev` both point to
`9e0840863238a3659923f8139ef53c49108768ef`. Root `uv.lock` SHA-256:
`97c8c31b0b95e9d7d4ca6e0b79e20313a3a40ba2de76108283d22da3aafacbe7`.
Use the current `physical-ai` dependency group for qualification. The historical Ray
command's `isaac` + `ray` selection is not evidence for this lock.

NexuLibrary `cleanup/nex-212-library-configs`:
`b3fd88e885395f13287a97e37166953bae6a5d60`. The exhaustive old path and
blob inventory is reproducible with `git ls-tree -r b3fd88e -- configs/robotics
src/nexulibrary/robotics tests/robotics reports/physical-ai` in that repo.
Compare against these Git trees before removing any path:

| Root | Files | Tree |
|---|---:|---|
| configs/robotics | 44 | `298c97dfd20bb9f71ec6fcc704bf5acf591737ee` |
| src/nexulibrary/robotics | 13 | `4988b5ff5f3b53011130740c3686d2f63c41226d` |
| tests/robotics | 13 | `9a5a50616fb37e96c05913b7f1c4d796aed8bcf6` |
| reports/physical-ai | 10 | `73326984bd12f6091ce57ef225b78db854922f28` |

[Layout §§3–4](robotics-layout.md) covers the original five config directories,
source and package initializers, seven tests, four benchmark scripts, two
fixtures and READMEs. The following differences from `7e24b45` matter:

* `configs/robotics/so101_pick_place/pick_place_task.py` now only re-exports
  `configure_task` and `environment` from `nexulibrary.robotics.so101.pick_place_task`.
  Move the package implementation, not the shim. `test_so101_placement.py`
  imports the package. The old README's shaping edit now targets the wrong file.
* `ppo_bounded.py` in that config directory re-exports the new package
  `so101/placement_ppo.py` (`isaac-so101-placement-ppo`, `configure_placement`).
  Preserve `test_ppo_bounded.py` there too: unknown goal rejection, shared
  actor manifest/action parity, selective seeded resets and history-based success.
  This separate 20 Hz actor uses six affine absolute joint targets including
  continuous gripper, plus eight goal features (XYZ, pick-place/push/stack
  flags, raised/held history). Never initialize it with the binary-jaw actor.
  The layout has no mixed-goal entry. Its `environment()` unconditionally
  imports `SceneTaskContract`; the test imports `SceneTaskPlan`. Neither
  `nexuml.interaction.task_sampling` nor the Isaac `scene_tasks` binding is
  present at the audited `dev`. They were introduced on
  `feature/nex-255-native-learning` in `3641a83a`. Resolve the dependency
  and map this workflow explicitly before migration; dropping scheduling
  would change behavior.

NexuMLTutorial `rg/robotics` at `37938e8fc93c7820feea75e0e38e5ef7c6969cae`:
`tutorials/08_write_a_library_component.md`, `09_cartpole_local_and_ray.md`,
`10_episodic_cartpole.md` and `examples/cartpole_{episodes,imitation}.py`
have no tracked dependency on the old private paths. Check NexuML README
and `docs/src/content/docs/how-to/{interactive-local-fit,isaac-native-configuration,reinforcement-learning,so101-local-fit,training-backends/ray}.mdx`,
NexuLibrary README and `configs/README.md` for path updates. Preserve local
README/editor changes in both siblings.

## Frozen parity cases

* `NexuML-SO101-Joint-Reach`, `isaacsim_physx`: 15 floats (position,
  velocity, goal in shoulder_pan, shoulder_lift, elbow_flex, wrist_flex,
  wrist_roll order). Five normalized commands × 0.5 rad, no offset,
  gripper fixed at 0.2555162024919699 rad. Home `(0,-.25,.25,0,0)`,
  three training goals in `task.GOALS`, 30 Hz, 120 ticks. Require all
  errors within 0.05 rad for 0.25 s; timeout distinct. Preserve Arena
  training ID `NexuML-Arena-SO101-Joint-Reach` and `so101-joint-reach`
  rev `1`: near_home/left/right seeds 10000/10001/10002 with the separate
  `arena._TARGETS_RAD` vectors, not training goals.
* `IsaacContrib-Stack-Cube-SO101-v0`, `newton_mjwarp`: reset from home,
  randomized cubes, 20 Hz, 120 ticks. State fields joint_pos/joint_vel/
  object/clock widths 6/6/39/9. Five normalized arm commands plus binary
  gripper. Preserve native `cubes_stacked` release/settle, xy_threshold
  0.02 and atol 0.1, `task_outcomes.task_success` independent of transport
  reward. `so101-cube-placement`, one fresh reset per seed 10000–10049:
  red on blue (`1`), blue on red (`reverse-1`, swap predicate as well as
  instruction), workspace prefix `workspace-`. Preserve state, front+wrist,
  wrist-only and workspace+wrist views, 96 px capture, and paired language.
  Keep benchmark recordings test-only. `capture.py` accepts recorded commands,
  `scripted.py` or exported policy. `episodes.py` maps HDF5 to LeRobot/Lance;
  retain synchronized RGB/calibration, measured pose relative to default,
  raw command and `processed_action` absolute radians. Cosmo uses wrist,
  absolute telemetry and causal 20→15 Hz conversion, not raw action minus pose.

## Restore and staging inventory

* Hatch packages `src/nexulibrary`; `nexuml.libraries` entry `nexulibrary`.
  Keep `mujoco-humanoid-ppo`, `isaac-so101-joint-reach-ppo`,
  `SO101JointReachEnvironment`, `SO101Demonstrations` v2 and the bounded
  registration above. Gym config `nexulibrary.robotics.so101.task:make_so101_config`;
  package `so101.arena` factories `make_reach_condition`, `make_reach_builder`.
  Imitation hashes `_ROBOT_SOURCES` relative to its module; moving files
  changes that provenance check even when behavior matches.
* Legacy sibling factory names include `pick_place_task.configure_task`,
  `capture.configure_capture`, `act.configure_act_task`, `rsl_baseline.configure_rsl_task`,
  `arena_evaluation.build_condition`, `lewam_policy.build_lewam_condition`,
  `cosmo_policy.configure_cosmo_task` and `cosmo_policy.build_cosmo_condition`.
  Preserve factory kwargs and capture's task-config equality checks.
  G1 `Isaac-Velocity-Flat-G1` needs `velocity_task.configure_task` and
  `distillation_task.configure_distillation`, USD path and teacher package.
* Preserve script-local `SO101SmolVLA`, `SO101LeWAMAutoencoder`,
  `SO101CosmoWindows`, `SO101CosmoSmall`; check restore of
  `smolvla.SmolVLAChunk`, `lewam_vae.LeWAMActionChunk`, EMA/RNG callbacks,
  `cosmo_runtime.{CosmoActionChunk,CosmoPlacementPolicy}` and Cosmo's
  included `dino`, `wam`, `vae_model` modules. Retain separate VAE,
  calibration, joint and action-only stages and native processor artifacts.
  External inputs: `NEXUML_SO101_{DATA,RUN,TEACHER,SMOLVLA,LEWAM_CALIBRATION,COSMO_MODELS,COSMO_VIEW}`
  and `NEXUML_G1_{USD,TEACHER}`. No trainer checkpoint tracked in NexuLibrary;
  [baseline receipts](baseline.md) identify earlier runs, not restored files.
* `reports/physical-ai/so101-sdk-jobs-admission.md` and sibling evidence
  directory retain job ID, pod, run root, logs, DOM and screenshots.
  Warmstart `scenario.py` used `--stage pick_place_task.py`, NexuML
  `configs/execution/ray.yaml`, `_nexuml_scenario/initial-actor.safetensors`,
  two GPU workers, shared storage/log roots and rank-zero Viser 8081.
  Staging the shim alone no longer supplies the implementation. Require
  installed private package and explicit watch; local `ppo_local.py` resolves
  the starter relative to its own file.

| Asset | SHA-256 |
|---|---|
| `so101/policy-interface.json` | `8ed28cd4f60145daefbe0b91c3aa2e670e06738fdbe8e44460e6f3c4b5b00482` |
| `so101/reference-asset.json` | `dde15c66a8470a0a7c6142d739bd31a9079bb55dae830f8acdfb7ff3bcd93fbd` |
| `fixtures/seed162.npy` | `35c1e973187ffe743c40e5601accd7fbd76f037f4c1a3d6b4190800cfbce40b9` |
| `so101_local_fit_contract.json` | `b9f02f813bb0763660e9265167b13c345e480e988f80effe20d984dcfc769352` |
| `initial-actor.safetensors` | `c8fb58de9b186bae14649e14f133bdc781ec8d3656471738c2d4030c1bc5e47d` |

## Scheduler port and first 0.6 check

Live remote `dev` matched the audited NexuML base. `c186fee1` has the
same tree as the NEX-212 tip `a9959980`. Keep the December 13 updates on
`dev`; port the environment scheduling changes from `96e19fba`, `3641a83a`
and portable export fix `ce390247`, not unrelated sample fits or image work.
NexuLibrary's remote cleanup branch ends at `7e24b45`; its local commits
`d177a1e` and `b3fd88e` are required. The separate remote
`feature/nex-255-learning-references` at `298d576` records the qualification
in `openspec/changes/qualify-so101-multitask-ppo/tasks.md` and points back
to `b3fd88e` for implementation. Its two-episode probes per goal timed out.
Retain the mixed-goal variant as a separate registered scenario when moving
the placement bindings; this is not a successful stack teacher.

`/env/bin/python scripts/sync_physical_ai.py "$PWD/.venv" --dev` installed
411 packages. With `.venv/bin/python -m pytest -q`, 437 passed in
`tests/core/test_{scene_task_sampling,local_fit,isaaclab_config,isaaclab_definition,isaaclab_runtime,isaaclab_bundle,policy_export_provenance}.py`.
Six more passed in the sibling `configs/robotics/so101_pick_place/test_ppo_bounded.py`
with `PYTHONPATH=/workspaces/NexuLibrary/src` for source testing only.
These do not prove installed wheel, simulator or Ray parity.

`uv pip check --python .venv/bin/python` reported 14 metadata mismatches,
including Numba requiring NumPy below 2.5 and cmeel-boost requiring
2.3.x. `.venv/bin/python -c 'import numba'` actually failed:
`Numba needs NumPy 2.4 or less. Got NumPy 2.5.` The global consumer
override allowed 2.5.5, unlike the historical 2.2.6 receipt.

Removing the global NumPy override and running `uv lock --python 3.12`
changed only NumPy to 2.3.1 (lock SHA-256
`461c8f59f5394822dc57d01bdfa15d0e8b16848a152c0ceb57a5fb77084d25db`).
After the same sync, Numba 0.64.0, Torch, TorchRL, OpenCV, LeRobot and
LanceDB imported together. `uv pip check` reported 11 remaining non-NumPy
discrepancies. The above 443 tests plus `tests/packaging/test_robot_dependencies.py`
and `tests/core/test_lerobot_data.py` passed (522 total). The historical
LeWAM and Cosmo `<2.3` source requirements still need compatibility testing
before claiming unified WAM support. Native Isaac/Arena and Ray remain open.

## 0.2 — dependency and resource audit, 2026-12-13

NexuLibrary `5c8a227` has identical robotics source, configs, tests and
reports to `b3fd88e` (`git diff --exit-code` on those four trees).
For the lock above, checked installed metadata, license files and module
locations in `.venv` and the upstream source revisions below. In one offline
process ACT, SmolVLA, `lerobot_lancedb`, Arena, Mimic, Teleop, TorchRL
objectives and TorchCodec imported without loading `omni.kit.app`.

| Component | Available path and constraints |
| --- | --- |
| Isaac Lab 3.0.0 (BSD-3-Clause), Sim 6.2.0.0 (NVIDIA proprietary) | Use the registered five-joint PhysX and six-action Newton contracts above. Kit requires accepted terms and process-local runtime setup. Validate assets separately from package licensing; use the reference JSON and native joint checks before rollout. |
| Arena 0.4.0 (Apache-2.0), locked Git `e03955f8` | Preserve native scenario runner, benchmark seeds and package loading. Import does not prove scene construction, controller compatibility or independent scoring. |
| Lab Mimic and Teleop, IsaacTeleop 1.4.145 (Apache-2.0) | Lab ships `isaaclab_mimic.datagen`, `ManagerBasedRLMimicEnv` and `isaaclab_teleop/isaac_teleop_device.py`. Keep legacy recordings. No standalone AutoData package found in this install; verify native backend, task-space targets and annotations before new generation. No `/dev/input`, hidraw or USB bus mapped; human capture unverified. |
| TorchRL 0.15.0 (MIT), Torch 2.11.0+cu130 | Native objectives import; TorchRL warns of future removal of this Torch combination. Recheck before upgrading. Keep terminal observations and truncation distinct. |
| LeRobot 0.7.1, lerobot-lancedb 0.3.1, LanceDB 0.42.1 (Apache-2.0) | Use native ACT/SmolVLA processors and `LanceDBDataset`, not a standalone `lance` import. Reuse the pinned local SmolVLA and backbone revisions in baseline.md; verify safetensors before use. |
| [LeWAM](https://github.com/lukehollis/lerobot-lewam/tree/5639900ea73b9fd4c684eb7dd84c9af23bf3be5d) (Apache-2.0) | Upstream requires LeRobot 0.6.1 and NumPy below 2.3. The separate NumPy patch accepts the shared NumPy 2.3.1 lock. The patched wheel passed 46 upstream config, inference and training tests on the shared interpreter. Publication and a locked install on the worker remain unverified. |
| [Cosmo Small](https://github.com/Mandred009/Cosmo_Small_WAM/tree/7756096d0d7f794dc062d0f67a6ae3fb8d0e9180) (MIT) | HEAD has loose `train_wam`, `wam`, `dino`, `vae_model` modules without a build manifest. Requirements specify LeRobot 0.7.0 and NumPy below 2.3. Preserve the reviewed objective patch and the MIT stack91 EMA/VAE, DINO and Qwen revisions in baseline.md. EMA is not optimizer state. |

Use local-only encoder loading, restricted tensor loads and the recorded
asset hashes. No automatic remote code, new large downloads, rental or
scaled collection without approval. The local RTX 4080 SUPER (driver
610.43.03) reported 15,926 of 16,376 MiB free before probes. Run native GPU
jobs serially here; measure peak usage before scaling camera counts, WAM
training or concurrent scoring. With 25 GiB free, reuse the workspace;
do not copy another 30 GiB environment. GR00T and SONIC remain historical.

## 0.6 — shared interpreter probes, 2026-12-13

At NexuML `bb532d34` (same runtime tree as `077e0b3c`), use the synced
`.venv/bin/python` above with `NEXUML_RUN_SIMULATOR_TESTS=1`:

- `tests/core/test_isaaclab_integration.py -k 'transition_oracle and
  (newton_mjwarp or isaacsim_physx)'`: four manager/direct cases passed,
  including masked reset, transition/GAE and lock identity checks.
- With `NEXUML_TEST_RAY_NATIVE_SNAPSHOT=1`, the same file's
  `native_snapshot_evaluator_runs_on_a_ray_gpu` (local Ray GPU) and
  `native_recording_exports_frames_actions_and_outcomes` passed alongside
  all 14 `tests/core/test_arena_policy.py` cases. These are bridge checks,
  not a scored SO-101 Arena benchmark or cluster deployment.

Offline **source probes only**, same interpreter, upstream revisions in
0.2. Applied `patches/lewam-lerobot-0.7.patch` to a clean source archive;
`HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES='' MUJOCO_GL=egl PYTHONPATH=$PWD/src
python -m pytest -q tests` passed 85 tests, also after applying
`patches/lewam-python-package.patch`. Applied `cosmo-native-objective.patch`
to Cosmo. A CPU `WAMDiT` (seed 42, width 32, one block, two history and
two predicted steps, six joints) with synthetic masked inputs returned
loss 3.20657 and 58 finite parameter gradients, not all zero. Kit stayed
unloaded. This is not a pretrained or decoded-video test.

Neither patched tree is an installable dependency in this lock. Require
reviewed Git revisions with compatible metadata, Cosmo packaging and
the native API changes before repeating installed local and worker checks.
Do not treat the scratch import path as an installation method.

### Local patch handoff (unpublished)

Apply with `git apply` in order to the respective source revisions in 0.2:

1. LeWAM: `patches/lewam-lerobot-0.7.patch`, `patches/lewam-python-package.patch`,
   then `patches/lewam-numpy.patch`. The last patch admits the tested NumPy
   2.3 series without overriding any other dependency's bounds.
2. Cosmo: `patches/cosmo-native-objective.patch`, then
   `patches/cosmo-package.patch`. The wheel exposes `cosmo_small_wam`
   modules rather than global `utils` or `wam`. Use the `dino` extra for
   image features. The source CLI retains its separate upstream requirements;
   the model imports need neither physical drivers nor TensorBoard.

Both `uv build --wheel` outputs were unpacked via `uv pip install --no-deps
--target` into one disposable directory for packaging tests only. With
`.venv/bin/python -I` and only that directory added, ACT, SmolVLA, LeWAM
policy/calibration and Cosmo dataset, objective, model and sampler imported
together without Kit or top-level Cosmo modules. LeWAM's 85 tests passed
against the unpacked package. Publication stays with the user. Once reviewed
Git revisions are available, use them in the shared group and regenerate
`uv.lock`; these local builds are not runtime dependencies.

The follow-up reapplied the documented order to clean source archives.
Both produced source identical to the tested wheel builds. A candidate
lock with both local wheels added only `lerobot-policy-wam` and
`cosmo-small-wam`; the existing package versions were unchanged.

## Installed migration checks (2026-12-13)

NexuML `2a3ded31`, NexuLibrary `5c8a227` → `d7ec25a`, existing shared
workspace lock `461c8f59f5394822dc57d01bdfa15d0e8b16848a152c0ceb57a5fb77084d25db`.
See NexuLibrary `configs/robotics/README.md` for the command map and
`reports/robotics/{so101,unitree_g1}/layout-regression.md` for measurements.

- `dd45f84`, `43b7ba7`, `c4db8a4`: installed reach, Arena, recording and
  imitation. Six fresh trials passed after the 500-step local fit; the
  two-step smoke failed both replays. Same three goals, not generalization.
- `ddef5ef`, `01a80f9`, `1826b5f`: separate binary stacking and continuous
  placement, camera capture, evaluation and private model implementations.
  Model, policy and conversion code use subpackages for SmolVLA, LeWAM and
  Cosmo. Their scenarios now share registrations in a single process.
- `8583268`: G1 PPO/student configuration parity; original Newton repeats
  also exceeded the attempted `1e-4` numerical threshold. No deterministic
  replay claim. MuJoCo retains its registered implementation.
- `d7ec25a`: headless shared warmstart preset, explicit viewer, exported
  episode splits, command map and tests by ownership. Installed private wheel
  with `uv pip install --python "$PWD/.venv/bin/python" --no-deps ../NexuLibrary`.
  Native-enabled sibling tests passed 157/157 in isolated Python without
  `PYTHONPATH`. Local Ray reconstructed the staged scenario, read wheel
  resources and verified the starter digest. Not a cluster qualification.
- NexuML `tests/data/test_smoke_scenarios.py` plus `tests/core/test_{post_train_layer,policy_playback,independent_policy_evaluation,hdf5_episodes,lerobot_data}.py`:
  137 passed. `tests/core/test_{offline_policy_training,independent_policy_cli,policy_export_provenance,legacy_policy_provenance}.py`:
  84 passed. The private wheel is a consumer install, not a public dependency.

- `9a2785c`: layout v1 conversion resolves all 15 mapped factory pairs.
  Generated an ACT checkpoint with the pre-move `5c8a227` scenario files,
  restored identical seeded actions locally and resumed from step 12 to 24.
  Local Ray restored the same actions within default Torch tolerances and
  exactly with matching CPU thread counts. Tracked starter outputs matched
  exactly on 32 seeded observations and after package reload.
- Successful native commands (162) and IK (166) exported to both LeRobot
  profiles. Lance ACT resumed 12→24 without Isaac. Independent evaluation
  truncated at 0/1 successes; separate playback completed 32 transitions.
  The cold 9104 starter camera capture also timed out and was excluded.

No external historical WAM checkpoint was supplied. A scored Arena benchmark,
supported Ray cluster and installed WAM qualification still require independent
evidence.
