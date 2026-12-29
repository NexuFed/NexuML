## ADDED Requirements

### Requirement: Goal-conditioned teacher training and qualification
The paired simulation workflow SHALL support a goal-conditioned privileged actor trained with PPO from either a verified behavior-cloning parent or a declared fresh initialization. It SHALL retain the existing qualification criteria and distinguish demonstration quality from student performance.

#### Scenario: Switch between learning and recording
- **WHEN** a teacher moves from parallel state-only training to camera-enabled recording
- **THEN** training creates no camera sensors and both modes agree on the reference pre-action state, goal, coordinate frame, environment-relative object pose, control timing and physical action mapping
- **AND** the recorded observation and instruction correspond to the same decision as the applied action

#### Scenario: Admit a shared teacher
- **WHEN** a candidate is screened for a goal and tray side
- **THEN** admission requires the native nominal, confirmation and perturbation floors and a useful matched outcome over IK for that combination
- **AND** unqualified, stale or incompatible evidence prevents its use for that combination without blocking independent IK collection

### Requirement: Recovery from verified student failures
The collector SHALL allow a student and a selected recovery expert to share one episode while preserving physical state, control ownership, original outcome and correction provenance.

#### Scenario: Miss or drop after a prior pickup
- **WHEN** the learner closes empty, loses contact early or drops a previously lifted cube
- **THEN** the matching event can trigger IK or qualified PPO takeover independently of absolute tick and historical pickup status
- **AND** the expert executes until its declared boundary or timeout, a retry uses current geometry and the student replans from fresh observations on handback

#### Scenario: Compare interventions at a common state
- **WHEN** both experts branch from a student failure on a training layout
- **THEN** the collector verifies the state and controller history or replays the prefix and excludes unmatched branches from paired evidence
- **AND** each branch inherits the original split and records attempted and executed commands, controller identity, timing, outcome and any timeout separately
