# isaaclab-reference-workflows Specification

## Purpose

Provide reproducible native and NexuML Isaac reference workflows, including development-container execution, with profile-specific training, checkpoint, export, evaluation and completion evidence.

## Requirements

### Requirement: Native baselines precede NexuML integration claims

The integration SHALL demonstrate native Cartpole and Franka reaching in the pinned environment before claiming their NexuML adapters work. Evidence SHALL record exact task/backend/configuration, versions, seed, environment count, controls, timing, resource limits, commands, and results. Native baseline runners SHALL NOT become NexuML's training engine.

#### Scenario: Native Cartpole and Franka are validated
- **WHEN** their approved native baseline commands execute
- **THEN** each produces bounded rollout and training evidence, with resources shut down and matching input/control semantics recorded

#### Scenario: Native execution is unavailable
- **WHEN** a required prerequisite prevents a native baseline
- **THEN** the gate remains explicitly incomplete rather than being satisfied by static compilation or fake tests

### Requirement: Reference scenarios use ordinary NexuML entry points

Discoverable Cartpole and Franka state-policy scenarios SHALL support ordinary Python factories, registry selection, YAML resolution/restoration, repeatable CLI overrides, training, checkpoints, and complete-policy export. They SHALL NOT require user source edits, a second parser, or a simulator-specific trainer/session.

#### Scenario: Users run either reference from resolved YAML
- **WHEN** environment width, finite frame budget, seed, and ordinary algorithm settings are overridden
- **THEN** the resolved configuration is shown and restored through the normal path and a supported GPU run executes

#### Scenario: Invalid execution settings are supplied
- **WHEN** an override violates the supported device, topology, or action contract
- **THEN** the normal diagnostic path exits nonzero without launching simulation

### Requirement: Both reference round trips require actual learning and replay

Each reference SHALL demonstrate collection, finite PPO metrics, changed actor parameters, interrupted checkpoint resume, complete-policy export/reload, and seeded fresh-process evaluation. Recorded metrics SHALL identify actual frames and evaluated episodes. No stochastic reward/convergence threshold SHALL gate routine tests.

#### Scenario: Cartpole completes its acceptance run
- **WHEN** the bounded native and NexuML tests are executed
- **THEN** real updates, remaining-budget resume, portable inference equality, fresh simulator evaluation, and shutdown are verified

#### Scenario: Franka completes its acceptance run
- **WHEN** the bounded reaching tests are executed
- **THEN** actual articulated-joint control and the same training/resume/export/replay round trip are verified without claiming manipulation mastery

### Requirement: Results preserve task and experiment provenance

Native NexuML logging/artifacts SHALL trace task/source revision, backend, robot/asset identity, action mapping, control rate, environment width, seeds, resolved configuration, and dependency profile. Comparisons SHALL distinguish native execution parity from different learners' training performance.

#### Scenario: Native and NexuML runs are compared
- **WHEN** a completion report describes the two paths
- **THEN** control/transition parity is checked under matching settings and any reward/configuration differences are explicit
- **AND** native PPO scores are not presented as NexuML training results

### Requirement: Tests and instructions distinguish capabilities from prerequisites

Fast CPU tests SHALL verify metadata, configuration, failure behavior, and optional-import isolation without downloading or launching Isaac. Real simulator/GPU acceptance SHALL require explicit opt-in. Documentation SHALL provide exact installation, native baseline, train, checkpoint, resume, export, replay, and artifact-inspection commands with supported limitations.

#### Scenario: Default CI executes
- **WHEN** ordinary CPU checks run without Isaac installed
- **THEN** no simulator/system install or asset download occurs and heavy tests skip with explicit prerequisites

#### Scenario: Phase 2 completion is reported
- **WHEN** the change is marked complete
- **THEN** Cartpole, Franka, SO-101 joint reaching and the upstream SO-101 vial-placement reference have actual execution evidence in their declared profiles
- **AND** missing GPU/system proofs, existing baseline failures, and remote CI execution status are stated separately

### Requirement: Development-container workflows are executable without a worker image

Documentation SHALL show the primary locked workspace setup, editable installation and interpreter selection in the existing NVIDIA DevContainer. Native probes, train, checkpoint/resume, export, scalar/recorded replay and artifact inspection SHALL use that interpreter and the selected native backend, without user source edits, worker-specific paths or a second container.

#### Scenario: A developer follows the documented workflow
- **WHEN** the developer prepares the documented prerequisites and runs the example
- **THEN** it produces the stated NexuML artifacts, metrics and media. Repeating setup reuses the lock without overwriting unrelated environments, staged work or reset data.

### Requirement: Tutorial-native validation precedes NexuML manipulation claims

The pinned upstream vial task SHALL pass bounded native task-discovery, asset/reset-data, contact/control, outcome and cleanup checks before its NexuML reference is claimed supported. Native settings and any NexuML observation/learner differences SHALL be recorded. Upstream scripts or policies SHALL remain comparison evidence, not NexuML training or learned-success evidence.

#### Scenario: Upstream vial placement runs but NexuML has not trained it
- **WHEN** an upstream learner or scripted reference completes a placement
- **THEN** the report identifies that evidence separately and keeps NexuML updates, resume, export and replay gates open

### Requirement: Expanded completion preserves historical evidence without borrowing it

Historical results SHALL retain their original revision, environment, commands and scope. New claims for the primary workspace and its PhysX and Newton references SHALL identify the executed tasks, resolved runtime and outcomes, separating native control, learning updates, learned success and replay. Outstanding prerequisites and unrelated roadmap items remain visible.

#### Scenario: The original integration is complete but the extension is not
- **WHEN** only the original worker-image reference has passed
- **THEN** its evidence remains valid for that revision; the new environment, contact-based vial task and other unexecuted combinations remain unverified.
