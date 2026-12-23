# physical-ai-experience-creation Specification

## Purpose

Turn simulated rollouts and supported external recordings into reusable training episodes while preserving action, outcome, timing and source lineage.

## Requirements

### Requirement: Simulation creates training-ready datasets
Isaac Lab/Sim native recorders and the existing interaction/evaluation runner SHALL support recording successful and failed scripted/IK, teleoperated, PPO teacher and autonomous policy episodes with configured RGB cameras, state, actions, task text, timestamps, outcomes, rewards/termination when available and optional depth/segmentation/privileged fields. Use upstream recorder/lifecycle and bounded streaming writes; simulation remains independent of training.

#### Scenario: Simulation creates training-ready datasets is exercised
- **WHEN** SO-101 executes simulated demonstrations with front and wrist cameras and no physical robot attached
- **THEN** the user can create a new finalized LeRobot dataset and its Lance equivalent through NexuML export, then inspect/reopen both with matching episode and sample semantics.

### Requirement: Native capture and external format conversion
Source adapters SHALL ingest supported Isaac HDF5/Mimic, Isaac Capture native recordings or exports, existing LeRobot and ROS 2 MCAP with configurable field/topic mappings, timebase and explicit action semantics. When recordings omit images, replay compatible recorded state/trajectory with sensors enabled and verify alignment; missing prerequisites fail clearly. Real-world inputs are supported through approved recordings or fixture-based tests without requiring hardware.

#### Scenario: Native capture and external format conversion is exercised
- **WHEN** A simulated HDF5 trajectory is converted with camera replay, and a representative MCAP fixture contains asynchronous state and camera observations
- **THEN** conversion preserves source identity, temporal alignment and measured action/frame parity, with explicit exclusions or errors rather than invented observations.

### Requirement: Simulation-only teleoperation
Native Isaac teleoperation SHALL capture SO-101 and exact G1 simulated embodiments using maintained Isaac input/retargeting/controller paths and documented available input devices. No physical G1, leader arm, ROS hardware or external actuator connection SHALL be mandatory; supported input-device requirements SHALL be explicit. A scripted rollout is not evidence of human teleoperation.

#### Scenario: Simulation-only teleoperation is exercised
- **WHEN** A user teleoperates a G1 in Isaac with an approved supported simulated input device
- **THEN** episode start/stop/reset, controller targets, actual actions, cameras, instructions and outcomes are recorded and exported to both backends; physical actuation remains disabled. If no compatible device is available, human teleop acceptance stays blocked with evidence.

### Requirement: Synthetic trajectories and cheap augmentation
Native domain randomization, camera/state replay, native AutoData for new synthetic trajectory generation (retain legacy Isaac Lab-Mimic import/replay and evidence), and inexpensive torchvision/Kornia-style augmentation SHALL be reusable through existing processing or environment seams. Differentiate on-the-fly transforms, offline visual variants and new physical trajectories; preserve labels, multiview/temporal consistency, valid depth/segmentation representation and parent provenance.

#### Scenario: Synthetic trajectories and cheap augmentation is exercised
- **WHEN** A seed demonstration is randomized or expanded with AutoData and transformed during training
- **THEN** new trajectories pass native success checks, visual derivatives retain aligned action labels and source-group split membership, and invalid augmentations are rejected.

### Requirement: Optional Cosmos visual augmentation
A resource-gated NVIDIA Cosmos Transfer integration SHALL use maintained video/conditioning interfaces only if compatible with unified runtime; preserve motion geometry, temporal and cross-camera consistency and original command alignment. Audit exact version/license/VRAM before downloads; keep lightweight alternatives functional. Cosmos Reason or similar learned scoring may supply auxiliary annotations but not substitute for native task success.

#### Scenario: Optional Cosmos visual augmentation is exercised
- **WHEN** Cosmos exceeds available resources or changes robot/object geometry
- **THEN** the optional gate is recorded as blocked/deferred without a separate runtime, or the invalid derivative is excluded; standard dataset creation and training still work.

### Requirement: Curation preserves feedback without benchmark leakage
Recorded episodes SHALL retain success/failure, operator corrections and proposed versus executed actions as available. Curation SHALL distinguish eligibility for imitation, dynamics prediction and reward-based learning; a failed action SHALL NOT become an unconditional expert target. Evaluation benchmark episodes SHALL NOT enter training; separate collection runs may generate new training experiences.

#### Scenario: Curation preserves feedback without benchmark leakage is exercised
- **WHEN** A policy fails a grasp and is corrected by a human in simulation
- **THEN** failure and correction intervals are preserved, imitation samples select appropriate supervision, dynamics can use valid failure transitions, and dataset lineage remains reproducible.

### Requirement: Counterfactual simulated experience preserves action-outcome identity
For supported WAM forward prediction evaluation and optional training variants, Isaac recording SHALL support replay from equivalent validated initial states with distinct bounded command sequences, recording actual actions, future observations/states, native task outcomes, seed and parent identity. Existing capture and export paths SHALL remain the source of truth; frozen benchmark episodes and derivatives SHALL not enter training.

#### Scenario: Two command sequences start from equivalent simulation states
- **WHEN** The evaluator records actual outcomes and compares them with action-conditioned predictions
- **THEN** each future target retains its corresponding command and initial-state identity, differences remain observable, and separately generated training variants preserve source-group splits.

### Requirement: Native AutoData and diverse successful demonstrations
New synthetic generation SHALL prefer maintained AutoData with verified task-space/end-effector targets, subtask annotations, physically valid native rollouts and explicit backend/dependency compatibility. Preserve legacy Mimic recordings and qualified paths; do not build a parallel generator. Independently evaluate the primary teacher before scaling collection.

#### Scenario: An existing SO-101 joint-target demonstration is selected
- **WHEN** AutoData requires a task-space control interface
- **THEN** a verified native Cartesian/IK or validated conversion preserves named joint/gripper commands, subtask semantics, actual outcome and synchronized sensors; unsupported physics/controller/dependency configurations fail explicitly rather than silently converting normalized joint commands into Cartesian targets.

#### Scenario: Demonstration scale increases
- **WHEN** A qualified expert produces new valid trajectories across collection seeds
- **THEN** the report records success rate, diversity, grasp timing, provenance and throughput; standard LeRobot and compatible Lance views match, and benchmark conditions and parent derivatives are excluded from training.
- **AND** progressively target 50, 200 and 1,000+ diverse successes where quality and approved resources permit. Retain failures for eligible learning and preserve reset/parent split identity.

#### Scenario: A model selects training episodes
- **WHEN** any model opens a demonstration dataset
- **THEN** it uses the shared canonical manifest and native views instead of hardcoded episode cohorts.
