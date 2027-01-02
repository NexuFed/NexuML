## ADDED Requirements

### Requirement: Model-specific views over one mixed demonstration set
The maintained SmolVLA, LaWAM, NexuWAM and ACT recipes SHALL consume the same five-task SO-101 recording contract and resolve task subsets without requiring a new collection.

#### Scenario: Switch temporal requirements
- **WHEN** the operator changes the training recipe
- **THEN** SmolVLA and ACT SHALL construct their action chunks, LaWAM SHALL select complete native 24-command windows and NexuWAM SHALL build its configured history and valid future offsets
- **AND** camera order, timing, instruction meaning and decoded physical commands SHALL agree on common anchors within documented numerical tolerances.

#### Scenario: Mixed ACT and legacy ACT
- **WHEN** ACT trains on multiple tasks
- **THEN** the actor SHALL condition on the requested instruction through a documented input and preserve that mapping in export
- **AND** existing single-goal invocations SHALL remain supported without claiming unseen task support.

### Requirement: Independent current-state and future supervision
NexuWAM SHALL expose optional current-state supervision independently of world objectives and SHALL keep privileged measurements outside the actor input contract.

#### Scenario: Predict the current scene
- **WHEN** current object, target, gripper-relative vectors or contact are requested
- **THEN** labels SHALL use synchronized pre-action measurements at the anchor, destination minus measured pad midpoint in robot-base metres for relative vectors, and measured contact
- **AND** predictions SHALL depend only on deployable observation features and remain unchanged when future commands or labels are perturbed.

#### Scenario: Verify optional telemetry
- **WHEN** selected labels are missing, ambiguous, duplicated, misaligned or nonfinite
- **THEN** the affected fit SHALL fail with source and field diagnostics before optimization
- **AND** objectives requiring only recorded RGB, state, instructions and actions SHALL work without physical sidecars.
