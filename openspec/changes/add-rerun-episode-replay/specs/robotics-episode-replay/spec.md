# Spec Delta

## Purpose

Inspect a recorded robot episode frame by frame without launching a simulator or executing a policy.

## ADDED Requirements

### Requirement: Local episode selection

The CLI SHALL open one episode by recorded ID from local LeRobot or LeRobot Lance data on a CPU-only machine with optional replay dependencies. It SHALL preserve recorded time, frame identity and source data.

#### Scenario: Nonzero episode

- **WHEN** the operator selects episode 7 from either equivalent export
- **THEN** only episode 7 appears, with synchronized camera samples, measured state, raw actions and available physical targets, task and outcomes.

#### Scenario: Incomplete recording

- **WHEN** an ID is absent, a required shard is missing or frame time goes backwards
- **THEN** the error identifies the offending episode or input without downloads or silent substitution.

### Requirement: Trustworthy articulation

Replay SHALL resolve trusted local geometry and map named measured positions to the correct joints with known units. It SHALL keep raw predictions, executed actions and physical targets distinct.

#### Scenario: Different layouts

- **WHEN** a camera episode contains six positions or a reach episode contains positions, velocities and goals
- **THEN** only measured positions drive movable joints, including the measured jaw when present. Any configured fixed jaw is identified as such.

#### Scenario: Uncertain geometry

- **WHEN** a mapping, unit or asset is missing or ambiguous
- **THEN** camera and signal views remain usable with a specific warning and no guessed moving model.

### Requirement: Direct portable recording

Replay SHALL support desktop inspection and direct export to a single portable RRD, using the same timeline and layout.

#### Scenario: Remote inspection

- **WHEN** the operator opens the exported file with stock Rerun on a different host
- **THEN** the robot and available signals remain synchronized during seeking without access to the dataset, Isaac, ROS or the original mesh directory.
