## ADDED Requirements

### Requirement: Native action expert supervision from mixed control
The native SmolVLA scenario SHALL train on independently selected clean and corrective episodes through existing paired windows. It SHALL expose only aligned, eligible expert targets to imitation and retain actual transitions separately.

#### Scenario: A shadow query precedes teacher takeover
- **WHEN** a chunk spans a policy action, unexecuted expert label, takeover, handback or physical boundary
- **THEN** a shadow label has at most one eligible step and a takeover target ends at the first ineligible step
- **AND** padding, gaps, resets and branch boundaries cannot create supervision, valid zero actions remain valid and proposed actions never replace executed dynamics targets

#### Scenario: Mix recovery and ordinary demonstrations
- **WHEN** a corrective fit continues a pinned visual policy
- **THEN** the primary recovery pool contains verified successful continuations, failed branches remain auditable and training reports realized valid scalars by source, goal and family
- **AND** split membership, task indices, frozen normalization and loss weighting survive append and resume

### Requirement: Frozen-backbone visual reinforcement fine-tuning
A pretrained action expert SHALL support reinforcement fine-tuning with a frozen vision-language backbone, trainable state and action projections and a separate training-only privileged critic.

#### Scenario: Verify trainable ownership
- **WHEN** an online update consumes fresh simulated experience with or without supervised replay
- **THEN** the intended expert and critic receive finite updates, frozen weights and buffers remain identical and the optimizer excludes frozen parameters
- **AND** privileged observations, teacher metadata and future outcomes never reach the visual actor

#### Scenario: Restore a deployable actor
- **WHEN** a checkpoint and its standalone export receive identical observations, instruction, noise and deployment sampler settings
- **THEN** preprocessing and action chunks agree within declared tolerances for both prompts
- **AND** the export runs without a critic, teacher, dataset, exploration schedule or simulator-only input
