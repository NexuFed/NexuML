## ADDED Requirements

### Requirement: Reproducible parallel SO-101 investigation
The four workstreams SHALL run independently on available authorized ika-cluster resources using verified campaign storage and existing CLI operations.

#### Scenario: A worker starts
- **WHEN** a job stages sources or writes results
- **THEN** the worker SHALL verify mounted storage and source integrity before consumption. Missing storage or incomplete bytes SHALL block the job without local fallback.

#### Scenario: A run is reported
- **WHEN** a researcher follows the documented commands
- **THEN** the evidence SHALL identify actual checkpoints, layouts, inputs, controller, outcomes and remaining blockers. An unverified PPO attempt SHALL never count as a trained comparator.
