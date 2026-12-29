## ADDED Requirements

### Requirement: Independent experiments across three compute sites
An operator SHALL be able to run independent jobs on the local PC, ika-cluster and NexuCluster from pinned inputs, transfer verified outputs and schedule downstream work without a global synchronization barrier.

#### Scenario: A teacher or cluster is unavailable
- **WHEN** admission fails or one preferred site lacks capacity or rendering
- **THEN** ready controls, IK corrections, offline fits and direct online learning proceed on compatible available resources as their own inputs permit
- **AND** only dependent jobs wait, with their missing prerequisite recorded and no silent change of source or method

#### Scenario: A worker is interrupted
- **WHEN** an attempt stops while publishing data, a checkpoint or a score shard
- **THEN** consumers see only complete verified versions and the dispatcher can resume or reassign work without duplicate publication or duplicate trials
- **AND** aggregate resource limits, prior work and immutable baseline data remain intact

### Requirement: Matched autonomous development evidence
The workflow SHALL compare teachers, supervised continuations, corrective fits and online updates with matched controls and distinguish physical grasp quality, recovery and placement.

#### Scenario: Compare actors trained at different sites
- **WHEN** actors are scored across workers or execution strides
- **THEN** controls match by layout family, goal, initial observations, random state, stride and scoring stack or the comparison is reported separately
- **AND** all required family members appear once with per-goal counts, paired uncertainty, valid exposure and compute recorded

#### Scenario: Attribute a recovery
- **WHEN** a shift is scheduled or a verified grasp failure occurs
- **THEN** the report distinguishes scheduled and applied disturbances, natural and induced misses, assisted continuations and autonomous reacquisition, relift and final placement
- **AND** the native predicate and time limit remain fixed and no development result opens reserved starts, training seed 73 or the unseen instruction combination
