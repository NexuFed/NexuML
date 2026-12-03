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
Use Isaac Lab/Arena native G1 teleoperation and Mimic where supported, with simulated controller and no physical G1 requirement. Provide local dataset recipes producing HDF5 or direct recording, validated LeRobot and Lance exports with camera/state/action/motion-reference/instruction/outcome semantics, including explicit mapping between teleop IK/controller commands and trainable policy targets. Document supported keyboard/gamepad/XR alternatives accurately; unavailable XR is a device blocker, not a physical robot blocker.

#### Scenario: G1 teleoperation and dataset creation is simulation-only is exercised
- **WHEN** A G1 simulated loco-manipulation task is demonstrated and recorded
- **THEN** native outcome and controller action alignment are verified and the resulting dataset can train a matching VLA; no hardware commands or networked physical controller are issued.

### Requirement: Pretrained G1 VLA with qualified controller
Provide a resource-gated real GR00T fine-tuning and closed-loop reference with compatible G1 whole-body controller and action representation. Prefer currently maintained GR00T N1.7 per roadmap where verified; use an explicitly justified version-matched native Arena reference if needed, recording incompatibilities and preserving distinct contracts for joint/WBC and SONIC motion tokens. Do not force a checkpoint across incompatible controller semantics.

#### Scenario: Pretrained G1 VLA with qualified controller is exercised
- **WHEN** A pretrained compatible VLA is adapted on simulated G1 demonstrations
- **THEN** native processors and action mapping are validated, parameters update, resume/export works and Isaac Lab-Arena scores closed-loop loco-manipulation while the qualified controller maintains balance.

### Requirement: Lightweight G1 WAM feasibility
Assess LeWAM adaptation or another maintained small world-action model for G1 upper-body or motion-reference learning, with exact source/license, dataset/time/action mapping, controller contract and measured GPU memory. Full humanoid WAM fine-tuning is experimental and resource-gated, not a mandatory prerequisite. If feasible, train and evaluate a bounded real model; otherwise report an actionable blocker, not implemented support.

#### Scenario: Lightweight G1 WAM feasibility is exercised
- **WHEN** A candidate cannot fit approved compute or lacks a compatible action model
- **THEN** the feasibility report identifies the missing prerequisite and other G1 workflows can complete; a tiny unrelated substitute is not evidence of humanoid WAM capability.
