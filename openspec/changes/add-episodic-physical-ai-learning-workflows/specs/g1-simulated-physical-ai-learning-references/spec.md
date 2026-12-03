# Unitree G1 simulated learning references

## ADDED Requirements

### Requirement: Exact embodiment and native PPO references
NexuLibrary SHALL use the official or maintained verified 29-body-DoF G1 embodiment with explicitly pinned hands, actuator order, units, controller and action mapping. Provide separate state PPO locomotion and reference-motion tracking scenarios from maintained Isaac Lab tasks, with native comparable baseline, real updates, resume/export and held-out fall/tracking metrics. Do not equate 23-DoF with 29-DoF or change mappings silently.

#### Scenario: Exact embodiment and native PPO references is exercised
- **WHEN** The locomotion and tracking references train in Isaac without any real G1
- **THEN** actual learned performance and native contracts are recorded; incompatible embodiment checkpoints reject.

### Requirement: G1 teacher/student and whole-body control
NexuLibrary SHALL provide a distillation reference with privileged teacher and deployable student observations, and a resource-gated GEAR-SONIC or maintained compatible whole-body controller reference with pretrained inference, supported continued RL/distillation learning, checkpointing and controller-qualified execution. Audit native objective and checkpoint contracts; do not reimplement the entire controller or count frozen inference as continued training.

#### Scenario: G1 teacher/student and whole-body control is exercised
- **WHEN** A supported G1 student or whole-body controller is adapted
- **THEN** actual trainable changes, tracking/stability outcomes, reference parity and resource use are measured.

### Requirement: G1 teleoperation and dataset creation is simulation-only
NexuLibrary SHALL provide native Isaac Lab/Arena G1 teleoperation and Mimic where supported, using a simulated controller and documented supported input devices. Local recipes SHALL record to HDF5 or directly, validate LeRobot and Lance exports, and explicitly map teleoperation IK and controller commands to trainable policy targets. No physical G1 SHALL be required.

#### Scenario: A simulated G1 demonstration is exported
- **WHEN** A G1 simulated loco-manipulation task is demonstrated and recorded
- **THEN** the exports preserve cameras, state, actions, motion references, instructions and outcomes; native outcome and controller action alignment are verified so the data can train a matching VLA; no hardware commands or networked physical controller are used.

#### Scenario: A supported input device is unavailable
- **WHEN** Human teleoperation requires XR and no supported device is available
- **THEN** the reference documents any supported keyboard, gamepad or XR alternatives and reports the missing input device as the blocker.

### Requirement: Pretrained G1 VLA with qualified controller
NexuLibrary SHALL provide a resource-gated GR00T fine-tuning and closed-loop reference with a compatible G1 whole-body controller and action representation. Prefer GR00T N1.7 where verified; document the reason for any version-matched native Arena fallback. Preserve distinct joint/WBC and SONIC motion-token contracts and reject incompatible checkpoints.

#### Scenario: Pretrained G1 VLA with qualified controller is exercised
- **WHEN** A pretrained compatible VLA is adapted on simulated G1 demonstrations
- **THEN** native processors and action mapping are validated, parameters update, resume/export works and Isaac Lab-Arena scores closed-loop loco-manipulation while the qualified controller maintains balance.

### Requirement: Lightweight G1 WAM feasibility
NexuLibrary SHALL assess LeWAM or another maintained small world-action model for G1 upper-body or motion-reference learning. The report SHALL record the exact source and license, dataset/time/action mapping, controller contract and measured GPU memory where executable. Bounded real training and evaluation SHALL run only where feasible and approved.

#### Scenario: Lightweight G1 WAM feasibility is exercised
- **WHEN** A candidate cannot fit approved compute or lacks a compatible action model
- **THEN** the feasibility report identifies the missing prerequisite and other G1 workflows can complete; a tiny unrelated substitute is not evidence of humanoid WAM capability.
