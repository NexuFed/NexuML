# robotics-embodiment-transfer Specification

## Purpose

Preserve physical observation, action and execution semantics across compatible projections and controllers.

## Requirements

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
