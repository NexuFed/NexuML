# Spec Delta

## Purpose

Validate an exported SO-101 policy against simulated sensors and controllers over a real ROS 2 communication path.

## ADDED Requirements

### Requirement: Isolated simulation launch

The deployment workflow SHALL require an explicit simulation configuration, isolated ROS graph, verified simulated endpoints and fresh time and state before issuing commands. It SHALL exclude physical drivers and keep training and playback usable without ROS.

#### Scenario: Unverified target

- **WHEN** a launch selects hardware, an unexpected command publisher is present or simulation readiness is absent
- **THEN** the run remains inactive with a diagnostic and no policy commands.

### Requirement: Equivalent policy behavior

The runtime SHALL preserve exported preprocessing, state, task instruction, chunk schedule and physical command semantics across native and ROS execution.

#### Scenario: Deterministic fixture

- **WHEN** the same timestamped observations are delivered with reordered joint names
- **THEN** the ordered policy inputs, decisions, gripper mode and physical targets agree within declared tolerances.

#### Scenario: Unsupported conversion

- **WHEN** a required calibration or action transform is unavailable
- **THEN** startup fails before commanding motion and identifies the incompatible field.

### Requirement: Bounded observation age

The runtime SHALL reject stale, inconsistent and invalid data and invalidate queued commands after reset, clock discontinuity or loss of stream.

#### Scenario: Frozen simulation

- **WHEN** the simulation clock stops while inference is running
- **THEN** a wall-time watchdog independently inhibits further commands, reports the fault and requires fresh observations and explicit reactivation.

### Requirement: Inspectable deployment evidence

The run SHALL expose synchronized telemetry and record an MCAP readable independently of the running simulator.

#### Scenario: Replay a scored attempt

- **WHEN** a user opens the recording with the documented ROS description and assets in Foxglove
- **THEN** camera images, transforms, measured joints, controller targets, policy latency and task outcomes can be inspected on a common timebase without republishing commands.
