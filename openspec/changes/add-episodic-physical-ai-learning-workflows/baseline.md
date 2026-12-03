# Episodic learning baseline

OpenSpec change: `add-episodic-physical-ai-learning-workflows`.
Checked the local heads and their tracking refs on 2026-12-04:

| Checkout | Branch | Examined revision |
| --- | --- | --- |
| NexuML | `feature/nex-212-add-reinforcement-learning` | `56e0d17e0e5d89c13c8ea3db4648ee5304ee5b45` |
| NexuLibrary | `cleanup/nex-212-library-configs` | `9fe2db0971286ac255d6fc79b894332d3280ccda` |
| NexuMLTutorial | `rg/robotics` | `6879a8565fa18c46b36e0597f8b26219e4664a42` |

Relative to the proposal's NexuML baseline (`84645885`), `56e0d17e` adds only
the proposal artifacts. NexuLibrary has untracked editor settings and
NexuMLTutorial has local README, editor, devcontainer and test work; these
are outside this audit.

## Gaps and owners

| Workstream | Existing seams and evidence | Missing or unverified at this baseline |
| --- | --- | --- |
| Data (NexuML and public library) | `DataSpec`/`DatasetSpec` → `NexuDataCreator` → `NexuDataset` or `SuperDataset`; `ExportBackend`/`export_data_module` → `ExportedDataset`; `LeRobotDataSource` opens finalized local v3 files and preserves episode splits by reader index. | No generic episode/stream feature contract, temporal view, native LeRobot/Lance export, or cross-backend parity/throughput. `h5py` in the lock is transitive, not a generic HDF5 dataset backend. |
| Capture (NexuML/public library; task mappings in NexuLibrary) | Isaac runtime owns simulation and TorchRL preserves transitions; playback and Arena media have distinct lifecycle. NexuLibrary's `robotics/so101/imitation.py` and its capture scripts validate joint-reach examples. | That capture is not a general multimodal writer or six-action manipulation dataset. Native recorder/Mimic handoff, replay, ROS MCAP and Isaac Capture adapters, augmentation and curation remain open. |
| Learning (NexuML/public library; concrete scenarios in NexuLibrary) | `CompiledPolicy` supports processors, action adapters, state and masked reset; `NexuRLLightningModule` owns PPO updates; `create_runtime_artifacts` builds offline policies through the existing learner. `PreTrainedModel` is a private single-tensor backbone wrapper. | Native ACT/SmolVLA/LeWAM/GR00T losses, verified continued SONIC training, visual PPO and distillation, timed chunks and multi-rate composition remain open. Backbone loading is not model/processor parity evidence. |
| SO-101 (NexuLibrary) | `configs/robotics/so101_{joint_reach,pick_place,imitation,arena}`; independent Arena adapter and archived results, including real updates and held-out reaching. | Arena evidence is five-action reaching. The pick/place example uses a six-action, imitation-initialized policy and separate task. No comparable from-scratch state/vision/distillation or ACT/SmolVLA/LeWAM manipulation proof. |
| G1 (NexuLibrary) | Native Isaac task/configuration seam is available; upstream Arena documents G1 whole-body controlled manipulation. | No G1 reference scenarios at the pinned NexuLibrary head. Exact 29-DoF and hand/actuator bindings, native PPO and tracking, simulation teleop data, controller/VLA adaptation and WAM feasibility need independent evidence. |
| Evaluation and tutorial (NexuML/public library, NexuLibrary, NexuMLTutorial) | `evaluate_policy` and `ArenaBenchmarkEnvironment` use fresh evaluation without a learner; ordinary Ray Jobs and independent replay already exist. Public tutorials 08 and 09 cover component authoring and CartPole. | Native manipulation suites on matching contracts, retained held-out episodes and metrics, independent local/Ray proof, and a public episodic walkthrough remain open. |

Applicable canonical boundaries: `arena-task-learning` (native suite owns
scoring), `isaaclab-rollout-collection` (reset/terminal and device semantics),
`so101-simulation-reference` (distinct reach and vial contracts),
`policy-package-evaluation` and `portable-physical-policy-deployment`
(inference versus training), and `physical-ai-workflow-acceptance` (evidence
scope). The active `add-isaac-physical-ai-backend` experience, imitation, VLA,
world-model and policy/evaluation specs overlap these seams. The active
`integrate-robotics-stack-and-teleoperation` teleop, G1 and hierarchical-control
specs also overlap; their hardware scope is separate. The active MuJoCo change
covers another simulator profile and is not required here.

## Regression baseline

Using the worktree `.venv` (Python 3.12, Torch `2.11.0+cu130`, TorchRL `0.14.0`,
LeRobot `0.6.1`) with CUDA masked:

```bash
.venv/bin/python -m pytest -q tests/data/test_smoke_scenarios.py \
  tests/core/test_{local_fit,session,reinforcement,cartpole_learning_scenario,lerobot_data,arena_policy}.py
```

Result: 169 passed, 2 skipped. The SO-101 sibling suite
(`test_so101_{arena,identity,imitation,native,placement}.py`) passed 118 tests
with 2 native GPU tests skipped. It used the documented library discovery
configuration for `/workspaces/NexuLibrary` in a temporary `HOME`; the initial
`PYTHONPATH`-only run could import components but did not register the private
`SO101Demonstrations` source in the clean inference subprocess. These are CPU
regressions, not native learning results for the new change.

The classical/post-fit baseline `tests/core/test_post_train_layer.py` also
passed. The two SO-101 GPU regressions passed separately with
`NEXUML_RUN_SIMULATOR_TESTS=1`: `test_so101_native.py` (PhysX reach) and
`test_so101_placement.py` (Newton cube stack). The placement test initially
failed on a local asset mirror missing the Seattle lab table; the pinned
NVIDIA route and cached SO-101 assets resolved it. Seed 162 verified the
recorded commands; seed 9104 verified the existing imitation actor. These
two placements establish native feasibility, not a held-out success rate
or a new from-scratch policy.

## Benchmark contracts

- Keep the existing five-action joint-reaching suite separate. The new shared
  SO-101 manipulation comparison targets NexuLibrary's
  `IsaacContrib-Stack-Cube-SO101-v0` task at revision `9fe2db09`: Newton MJWarp,
  100 Hz physics and 20 Hz control, six seconds per episode. The first five
  actions are normalized absolute joint targets in shoulder pan, shoulder lift,
  elbow flex, wrist flex and wrist roll order; the sixth is the native binary
  gripper command. Use the same `placement_success`/`cubes_stacked` release and
  rest predicate. Preserve the separate vial task and its relative-radian
  control contract. A new Arena manipulation suite must use the same physical
  scene and action contract before its results become comparable.
- Proposed held-out protocol for the shared cube-stack comparison: train with
  three distinct seeds (`17`, `43`, `97`), evaluate each eligible export on the
  same 50 home-reset cases (`10000`–`10049`), and report episode counts, success
  uncertainty and resets/failures separately from reward. No demonstrations,
  augmentation parents, checkpoints or tuning decisions use those evaluation
  cases. Keep descriptive comparisons when observation privilege or physics
  differs; use matched native baselines for causal comparisons. G1 locomotion,
  tracking and manipulation receive distinct cases when their native task and
  controller mappings are qualified.

## Runtime compatibility to verify

- Existing workspace lock and workstation image: Isaac Lab `3.0.0`, Isaac
  Sim `6.2.0.0`, TorchRL `0.14.0`. Retain the prepared Isaac lane and a separate
  simulator-free data/model consumer lane. Maintain the existing binary-only
  constraint for the Isaac image.
- [Archived Arena proof](../archive/2026-12-03-decouple-simulation-learning-and-evaluation/arena-native-evidence.md):
  Arena source `a2f421e918952ee139a9f1a7ef8f9b23047a99df` with Lab source
  `70ab24fec3eabf51222817db0cdb5a4e7133bd7e` and the Sim versions above
  qualified headless SO-101 reaching. The current Arena release branch at
  `71abf2b99a9501b21ab385982e32721230aeaa32` declares
  `isaacteleop[retargeters,ui,cloudxr]~=1.4.145` and a source-based Lab/Mimic
  group. Its G1 tasks and exact teleop/Mimic compatibility are unverified.
- [LeRobot v3 documentation at v0.6.1](https://github.com/huggingface/lerobot/blob/v0.6.1/docs/source/lerobot-dataset-v3.mdx)
  documents native local windows and links to the maintained companion Lance
  converter. `lerobot-lancedb` `0.3.1` (`40bcb659a52df5511cb1c8035b80775a2ff773a7`)
  declares LeRobot `>=0.6.0` and LanceDB `>=0.37.1b0`. The local CPU round
  trip now passes with PyPI LanceDB `0.42.1` and LeRobot `0.6.1`, pinned in
  the workspace lock. The test converts a three-episode recording, compares
  the exact H.264 payload bytes, checks decoded frames/actions/masks and reads
  a training batch in a spawned worker. Native SO-101 dataset and storage
  throughput evidence remain separate tasks.
- [LeWAM candidate](https://github.com/lukehollis/lerobot-lewam/tree/5639900ea73b9fd4c684eb7dd84c9af23bf3be5d)
  declares LeRobot `0.6.1`, Torch `>=2.7,<2.12` and NumPy `>=2.0,<2.3`.
  NexuML's workspace currently forces NumPy `2.3.1` for the Isaac stack.
  Qualify the offline consumer's generated lock separately from Isaac before
  selecting LeWAM; do not override the incompatibility by assuming it works.
- Arena documents GR00T N1.6 with its G1 Whole Body Controller and a native
  simulated OpenXR Quest 3 workflow. This does not qualify N1.7, SONIC motion
  tokens, XR input availability, licenses/weights, or continued learning.
- Local hardware reports an RTX 4080 SUPER with 16,376 MiB. No large asset/model
  downloads or rental were used. Availability of task assets, a supported
  human input path, and sufficient allocated GPU memory must be checked before
  claiming those runs.

After adding both raw episode writers, the broader dataset regression
selection passed 114 tests; one CIFAR data-dependent test skipped.
`test_export_bundles_a_config_only_environment`
was deselected because its `Arm()` fixture omits the required `task` and
`contract` fields; the same failure was reproduced on `ad88ef9a` before the
Lance implementation.
