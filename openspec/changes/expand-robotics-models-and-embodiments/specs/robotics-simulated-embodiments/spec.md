# Additional simulated embodiments

## Purpose

Qualify real simulation bindings and measure shared representation transfer across independently evaluated robot tasks.

## ADDED Requirements

### Requirement: AlohaMini and Franka manipulation
Both simulated embodiments SHALL support collection, learning and evaluation for pick-and-place, push and both stacking orders. AlohaMini SHALL additionally support bimanual handover. Franka SHALL retain reach and add lift and distinct region and tray placement.

#### Scenario: Verify task identity
- **WHEN** each robot runs its task suite
- **THEN** scripted positive and negative controls verify physical outcomes and distinct starts before fitting, with no privileged object state supplied to a deployment actor
- **AND** dropping the object during handover, moving the wrong arm, lifting during push or stacking in the wrong order cannot pass

#### Scenario: Reproduce local learning
- **WHEN** an operator selects either new embodiment
- **THEN** the standard commands collect training and held-out splits and reproduce specialist and multi-task training, continuation, export, playback and independent per-task scoring

### Requirement: Centralized multi-embodiment reference
A local experiment SHALL train a shared representation across SO-101, AlohaMini and Franka with compatible robot-specific inputs, outputs and controllers.

#### Scenario: Held-out robot and task combination
- **WHEN** training excludes a declared robot-task pair while preserving that robot and task elsewhere
- **THEN** evaluation reports that pair separately from seen combinations, compares local specialists and centralized training, and verifies that unselected private heads receive no unintended updates
- **AND** a package cannot silently execute another robot's calibration or controller

### Requirement: G1 controller and task qualification
G1 locomotion, motion tracking and manipulation SHALL retain their native observation, action, controller and scoring contracts.

#### Scenario: Run each G1 task family
- **WHEN** an operator selects a supported G1 recipe
- **THEN** its compatible assets, controller rates, reset behavior and task-specific metrics are verified in simulation and recorded separately for that recipe
- **AND** incompatible references or bindings are rejected and missing assets leave the affected case open
