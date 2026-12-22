# g1-simulated-physical-ai-learning-references Specification

## Purpose

Define simulation-only Unitree G1 learning, recording and evaluation references that preserve the native embodiment and controller contracts. Use the [D9 qualification protocol](../../changes/archive/2026-12-22-add-episodic-physical-ai-learning-workflows/design.md#d9-what-counts-as-a-working-scenario) to judge learned outcomes.

## Requirements

### Requirement: Learned G1 task completion
NexuLibrary SHALL qualify learned command following, teacher-free student locomotion, full reference tracking, stationary manipulation and whole-body Apple-to-Plate separately against design D9. A compatible learned policy is required for each task even when a particular G1 foundation-model trial is conditional.

#### Scenario: A policy survives only the end of a clip
- **WHEN** tracking starts late or a standing policy ignores velocity commands
- **THEN** clip truncation or survival alone cannot satisfy full tracking or command following.

#### Scenario: Manipulation uses distinct controllers
- **WHEN** stationary IK or whole-body manipulation is evaluated
- **THEN** validate the matching command mapping, limits and controller timing and score an autonomous native rollout; offline regression, a recorded hold and arranged predicate fixtures cannot qualify either task.

### Requirement: Exact embodiment and native PPO references
NexuLibrary SHALL use the official or maintained verified 29-body-DoF G1 embodiment with explicitly pinned hands, actuator order, units, controller and action mapping. Provide separate state PPO locomotion and reference-motion tracking scenarios from maintained Isaac Lab tasks, with native comparable baseline, real updates, resume/export and held-out fall/tracking metrics. Do not equate 23-DoF with 29-DoF or change mappings silently.

#### Scenario: Exact embodiment and native PPO references is exercised
- **WHEN** The locomotion and tracking references train in Isaac without any real G1
- **THEN** actual learned performance and native contracts are recorded; incompatible embodiment checkpoints reject.

### Requirement: G1 teacher/student and whole-body control
NexuLibrary SHALL provide a distillation reference with privileged teacher and deployable student observations. Retain existing qualified AGILE controller for Apple-to-Plate; new SONIC or alternative foundation controller integration and continued training are deferred and do not gate this change. Preserve native objective and controller contracts, existing evidence and actuation boundaries.

#### Scenario: G1 teacher/student and whole-body control is exercised
- **WHEN** A supported G1 student is adapted
- **THEN** actual trainable changes, tracking/stability outcomes, reference parity and resource use are measured.

### Requirement: G1 teleoperation and dataset creation is simulation-only
NexuLibrary SHALL provide native Isaac Lab/Arena G1 teleoperation and AutoData where supported (retain legacy Mimic compatibility), using a simulated controller and documented supported input devices. Local recipes SHALL record to HDF5 or directly, validate LeRobot and Lance exports, and explicitly map teleoperation IK and controller commands to trainable policy targets. No physical G1 SHALL be required.

#### Scenario: A simulated G1 demonstration is exported
- **WHEN** A G1 simulated loco-manipulation task is demonstrated and recorded
- **THEN** the exports preserve cameras, state, actions, motion references, instructions and outcomes; native outcome and controller action alignment are verified so the data can train a matching VLA; no hardware commands or networked physical controller are used.

#### Scenario: A supported input device is unavailable
- **WHEN** Human teleoperation requires XR and no supported device is available
- **THEN** the reference documents any supported keyboard, gamepad or XR alternatives and reports the missing input device as the blocker.

### Requirement: Preserve existing G1 VLA reference without new foundation integration
NexuLibrary SHALL retain revision-bound GR00T N1.7 Apple-to-Plate and Pink IK/AGILE reference evidence for later comparison. Additional GR00T model integration, fine-tuning, GR00T 2 Turbo and SONIC controller work are deferred, not acceptance gates or reasons to add incompatible dependency environments. Preserve distinct joint/WBC and SONIC motion-token contracts; incompatible checkpoints SHALL reject without fabricated conversion.

#### Scenario: The current reference is selected for WAM comparison
- **WHEN** Existing GR00T N1.7 results are used as baseline evidence
- **THEN** exact task, action/observation contract and controller identity are retained, any differing protocols are disclosed, and no new GR00T or SONIC execution or training is required.

### Requirement: Lightweight G1 WAM feasibility
NexuLibrary SHALL assess LeWAM and Cosmo (or a justified maintained small WAM) for G1 Apple-to-Plate using the existing Pink IK/AGILE action and controller contract. Bounded native training, complete export and Arena evaluation SHALL run only where feasible and approved.

#### Scenario: An approved candidate can run
- **WHEN** The candidate is selected for evaluation
- **THEN** the report verifies exact recorded and processed state/action dimensions, named joint and motion targets, timebase, licenses, dataset and measured GPU memory in the unified environment. Use the same task and held-out setup where possible. Label stationary upper-body learning with qualified lower-body references separately from full-body task parity. Distinguish scratch or partial transfer from pretrained full-model fine-tuning. Reject incompatible SO-101 action mappings and SONIC tokens; do not assume equal observation or action dimensions.

#### Scenario: Lightweight G1 WAM feasibility is exercised
- **WHEN** A candidate cannot fit approved compute or lacks a compatible action model
- **THEN** the feasibility report identifies missing prerequisite, affected trial stays conditional and other G1 workflows can complete; no isolated environment or tiny unrelated substitute counts as humanoid WAM capability.

### Requirement: Transfer only verified reusable arm workflows
NexuLibrary SHALL reuse the composable robot/task/model/training/data/evaluation organization and compatible manipulation curriculum for G1 while retaining exact embodiment and qualified WBC/action contracts. Separate locomotion and motion tracking from manipulation. Additional G1 VLA and WAM training and corrective learning remain feasibility-/quality-/resource-gated; do not assume SO-101 controls or equal action/state dimensions.

#### Scenario: A qualified arm workflow is selected for G1
- **WHEN** The model and task are composed using the G1 embodiment
- **THEN** verified native hand/controller, action mapping, observation contract and timing are required; stationary upper-body or partial transfer is labeled separately, and unsupported combinations fail clearly without separate runtime or new GR00T/SONIC integration.
