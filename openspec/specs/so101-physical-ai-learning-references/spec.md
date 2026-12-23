# so101-physical-ai-learning-references Specification

## Purpose

Provide reusable SO-101 scenarios for simulated data collection, policy training and independent evaluation. The [D9 qualification protocol](../../changes/archive/2026-12-22-add-episodic-physical-ai-learning-workflows/design.md#d9-what-counts-as-a-working-scenario) and [robotics layout](../../changes/archive/2026-12-22-add-episodic-physical-ai-learning-workflows/robotics-layout.md) define the task outcomes and workflow inventory.

## Requirements

### Requirement: Learned SO-101 task completion
NexuLibrary SHALL provide runnable learned scenarios passing design D9 for joint reach, Cartesian pre-grasp, object reach, push, lift, region and tray placement, both stacking orders, instruction swaps, and continuous sequencing with recovery. Each goal SHALL pass separately with deployment observations.

#### Scenario: An expert succeeds but the exported learner fails
- **WHEN** a scripted or privileged teacher completes a goal but the independently reloaded learner misses any required floor
- **THEN** the expert result remains attributable and the learned goal stays open.

#### Scenario: Order, phrasing and sequence are evaluated
- **WHEN** the same stacking package receives opposite instructions on matched starts
- **THEN** both orders must succeed as a pair for each wording set, and separate resets cannot satisfy the continuous red-placement then blue-lift goal or its recovery test.

### Requirement: Shared SO-101 task and state PPO baseline
NexuLibrary SHALL reuse the native SO-101 task, embodiment, action adapters, physical contact/release success and Arena configs. Provide reproducible state PPO from scratch and preserve imitation-initialized six-action cube stacking (formerly pick_place). Identify privileged observations, joint targets and the six-action interface.

#### Scenario: Shared SO-101 task and state PPO baseline is exercised
- **WHEN** The state teacher trains on a native SO-101 manipulation task
- **THEN** real PPO updates, fresh home-pose held-out outcomes and a native comparable baseline are recorded; a scripted or preloaded actor does not establish from-scratch learning.
- **AND** use separate Gaussian MLP actor and critic with starting widths 256/256/128 and ELU or a documented native equivalent.

### Requirement: Camera PPO and visual distillation references
NexuLibrary SHALL provide separately runnable camera/proprioception PPO-from-scratch and frozen-teacher visual distillation examples using reusable visual encoders, native reward/task and declared critic privilege. Compare against state teacher without claiming matched sensors where different.

#### Scenario: Camera PPO and visual distillation references is exercised
- **WHEN** Both visual learners execute the same held-out manipulation task
- **THEN** their deployed actor cannot access object ground truth and the report separately records task success, compute, inference rate and any underperformance.

### Requirement: One simulated SO-101 dataset pipeline
NexuLibrary SHALL provide runnable dataset configurations for simulated teleop, scripted/IK expert, qualified state PPO/TD3 rollout, native AutoData, legacy Mimic import, conversion and augmentation using Workstream 2. At least one successful entirely synthetic native dataset with synchronized front/wrist RGB, joint states, commanded actions, language/task, timestamps and outcomes SHALL be created in both LeRobot and Lance. Include deterministic light augmentation and source-aware splits.

#### Scenario: One simulated SO-101 dataset pipeline is exercised
- **WHEN** The same generated dataset is opened from both storage backends
- **THEN** ACT, SmolVLA, LeWAM and Cosmo can consume their required fields and windows without collecting real data or starting simulation during offline training.

### Requirement: ACT, SmolVLA, LeWAM and Cosmo end-to-end references
NexuLibrary SHALL expose native ACT and LeWAM training from scratch and pretrained SmolVLA and Cosmo Small WAM fine-tuning. Use the shared runtime and existing simulated cube-placement data without new hardware recording.

#### Scenario: ACT, SmolVLA, LeWAM and Cosmo end-to-end references are exercised
- **WHEN** Each model is trained on the synthetic SO-101 data, checkpointed, resumed and exported
- **AND** exact versions and licenses are recorded and camera and action schemas are checked
- **THEN** real optimization, offline held-out losses and independent closed-loop Isaac Lab-Arena evaluation on the matching task are recorded. No toy substitute or successful dataset capture counts as trained-model proof.
- **AND** the WAMs are evaluated separately for future observation/state and action outputs, plus action-conditioned dynamics where supported

### Requirement: Language conditioning and comparable outcomes
NexuLibrary SHALL extend the existing manipulation environment to a small multi-object or multi-goal task with distinct instructions and fixed held-out conditions. Preserve single-task ACT/state references, compare language-conditioned models only on compatible contracts, and score outcomes with native physical task-success predicates.

#### Scenario: Language conditioning and comparable outcomes is exercised
- **WHEN** A SmolVLA policy receives two different valid task instructions in comparable scenes
- **THEN** instruction-conditioned success and failure are measured, and the report distinguishes functional smoke tests from measured learning quality.

### Requirement: Matched WAM control and action-conditioned prediction comparisons
NexuLibrary SHALL compare ACT, SmolVLA, LeWAM action-only and joint objectives, and pretrained Cosmo fine-tuning on frozen held-out Isaac Lab-Arena cube-placement setups with actual policy actions. Qualify a matched wrist-only baseline for Cosmo and evaluate alternate action sequences from equivalent state where forward prediction is supported.

#### Scenario: The benchmark runs on held-out setups
- **WHEN** The policies run on the held-out cube-placement setups
- **THEN** the report preserves data/split identity and records pretraining, camera availability, action representation, effective control rate, horizon, budget, predictive metrics, latency/VRAM and task-success uncertainty. Do not treat the two-camera policy as an identical-input comparison for Cosmo.

#### Scenario: A WAM predicts plausible scenes but action-conditioned futures are insensitive
- **WHEN** The same initial state is restored and different bounded command sequences are predicted and replayed in Isaac
- **THEN** each prediction is compared against actual corresponding outcome, differences and failures are reported, and visual plausibility or finite losses alone do not establish closed-loop control or useful action-conditioned dynamics.
- **AND** measure predicted and actual scene, object and state effects over horizons with copy-last-frame and shuffled or ignored-action controls

### Requirement: Task curriculum and learning quality
NexuLibrary SHALL provide native joint, end-effector and object reach, pick-and-lift, tray pick-and-place, cube stacking and language-conditioned/multi-object tasks per robotics-layout.md. Preserve five-action PhysX reach and six-action Newton stacking protocols and native success. Version task/horizon variants separately. Zero success SHALL NOT pass policy quality, even after successful updates, resume, export, reload and benchmarking.

#### Scenario: A privileged expert is selected for demonstrations
- **WHEN** the curriculum advances toward harder deployable policies
- **THEN** predeclare task-specific quality and robustness targets and qualify the expert against a target of at least 90% independent success before using it as primary teacher.

#### Scenario: A learner fails stacking
- **WHEN** A state or visual policy achieves finite losses but zero placements
- **THEN** the report separates functional and quality status, diagnoses reach/grasp/lift/transport/release, uses the simpler curriculum and compares data/budgets/exploration without moving the frozen benchmark or claiming successful learning.

#### Scenario: A dataset-trained policy is qualified
- **WHEN** ACT, Diffusion Policy, SmolVLA or a WAM is evaluated on compatible held-out tasks
- **THEN** actual closed-loop success and robustness, uncertainty, compute and matched policy-specific inputs are measured; action-conditioned prediction has a separate baseline and quality gate.
