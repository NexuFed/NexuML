## ADDED Requirements

### Requirement: Failure-aware world supervision
Aligned windows SHALL keep imitation eligibility distinct from executed dynamics.

#### Scenario: A failed rollout is added
- **WHEN** a dynamics-only supplement is used
- **THEN** the executed transitions SHALL supervise valid futures and supply zero imitation targets.

#### Scenario: Physical telemetry is incomplete
- **WHEN** a selected target lacks aligned finite labels
- **THEN** the loader SHALL reject the affected source before training without fabricating labels.

#### Scenario: Relative geometry supervises a future
- **WHEN** a gripper-relative objective is selected
- **THEN** the destination and measured pad midpoint SHALL share the same future frame, robot-base coordinates and metre units. The label SHALL be destination minus midpoint. Missing coordinates SHALL fail validation.
