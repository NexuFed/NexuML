# robotics-training-phases Specification

## Purpose

Allow a local model to learn from changing supervision through ordinary training runs with reproducible checkpoint transitions.

## Requirements

### Requirement: Explicit phase transitions
Each phase SHALL be independently runnable with a normal training scenario. A later phase SHALL accept a preceding complete training checkpoint, select compatible state and initialize new optimization by default. Resume SHALL restore the interrupted phase.

#### Scenario: Change objective
- **WHEN** a visual phase completes and an action phase selects its encoder
- **THEN** the child records the exact parent digest, starts its own budget and optimizer and preserves the parent's artifacts and excluded target initialization

#### Scenario: Interrupt the child
- **WHEN** training resumes in the action phase
- **THEN** counters, model, optimizer, scheduler, random state and applicable native state continue from the child's last complete checkpoint

#### Scenario: Deterministic mid-epoch continuation
- **WHEN** the same seeded recorded-data fit runs uninterrupted and with a fresh-process restart from a completed mid-epoch checkpoint under identical deterministic settings
- **THEN** the consumed sample sequence, stochastic training inputs, losses and resulting training state match exactly through the next epoch boundary

### Requirement: Optional linear automation
Operators SHALL be able to invoke the same sequence automatically through standard training with one scenario per phase and a separate run directory per phase.

#### Scenario: Manual and automatic equivalence
- **WHEN** the same seeded sequence runs manually and automatically
- **THEN** the same effective scenarios, checkpoint selection, group transfer and budgets are used with equivalent outputs within declared tolerances

#### Scenario: Failure and recovery
- **WHEN** a middle phase fails or its parent checkpoint cannot be verified
- **THEN** no downstream training starts and earlier results remain intact
- **AND** retry resumes only the interrupted work after checking lineage and rejects changed predecessors under the same run identity

### Requirement: Objectives follow available supervision
Recipes SHALL support named weighted losses and distinguish missing labels from valid zero targets. They SHALL preserve source and correction provenance and the separation between recorded and online training.

#### Scenario: Video followed by demonstrations
- **WHEN** video-only adaptation precedes action-labeled training and compatible refinement
- **THEN** the visual objective receives no fabricated actions, supervised losses use valid targets only and the resulting actor requires no future observations

#### Scenario: Combined supervision
- **WHEN** a batch contains multiple compatible objectives
- **THEN** the reported total and gradients match the weighted valid losses, absent objectives contribute no gradient and a batch with no supervision cannot silently update parameters
