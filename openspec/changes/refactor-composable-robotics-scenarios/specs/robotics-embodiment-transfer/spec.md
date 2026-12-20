# Robotics embodiment transfer

## Purpose

Compare skills across simulated arms while preserving each robot's physical observation, action and execution semantics.

## ADDED Requirements

### Requirement: Normalization preserves executable commands
A recipe SHALL declare a compatible normalization strategy and persist its provenance and physical interpretation through transfer and export. Supported choices SHALL include physical ranges, compatible pretrained transforms and train-only statistics.

#### Scenario: Constant gripper demonstrations
- **WHEN** a push-only dataset has constant or near-constant gripper commands and the declared catalog includes grasping
- **THEN** injected open and close targets reach distinct correct executable commands before and after reload, or incompatible normalization is rejected before use
- **AND** state and action transforms stay finite without examining held-out demonstrations

### Requirement: Explicit control interfaces
The runtime SHALL validate timing, grouping, frame, units, rotation convention, limits and command meaning before issuing commands. Generation, chunk scheduling and physical control SHALL be independently selectable where compatible.

#### Scenario: Different controller rates
- **WHEN** a slower reference feeds a faster controller
- **THEN** the declared timing policy governs commands, resets clear both levels and stale or incompatible references are detected before execution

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
