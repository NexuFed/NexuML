## Purpose

Establish reproducible, visually conditioned SO-101 manipulation before testing skill transfer. Provide interpretable native evidence about physical success, optimization and recovery.

## ADDED Requirements

### Requirement: Selectable visual imitation stages

NexuLibrary SHALL provide independently selectable collection, learning and evaluation for fixed and randomized pre-grasp reach, fixed grasp, randomized sustained lift, fixed and randomized visible-tray placement, language-conditioned paired-tray placement and measured disturbance recovery.

#### Scenario: An independent stage advances
- **WHEN** an operator selects a stage with its own initialization distribution and scripted expert
- **THEN** the ordinary workflow records physical success using that stage's native measurements and supports starting training from pretrained or previous compatible weights and resuming its own interrupted optimizer run
- **AND** successful replay and learned success are reported separately

#### Scenario: A reduced stage succeeds
- **WHEN** a policy reaches, grasps or lifts without completing official placement
- **THEN** the result is reported for that stage and the original full-task predicate and timeout remain unchanged

### Requirement: Matched visual learnability and training evidence

The campaign SHALL distinguish original-pretrained A3 reproduction from A3-initialized continuation and compare the effect of dataset support, optimization schedule and progressive optimizer budgets before crediting architecture or curriculum changes.

#### Scenario: A verified single demonstration is fitted
- **WHEN** offline predictions use the recorded inputs and a verified rollout starts from the same layout
- **THEN** the report distinguishes teacher-forced prediction, recorded-action live observations and autonomous execution, including per-joint and jaw error at the first divergent phase

#### Scenario: A development comparison is scored
- **WHEN** direct and staged learning or different duration checkpoints are compared
- **THEN** evaluation matches physical starts and reports actual optimizer rates, gradients, parameter changes, frozen integrity, loss, coverage, valid exposure, outcomes, latency, allocation and paired uncertainty

### Requirement: Synchronized physical grasp evidence

Diagnostics SHALL bind measured pad poses, aperture, object pose and twist, relative geometry, contact and supported forces, measured and commanded joints, and native events to genuine pre-action frames. Unavailable readings SHALL be distinguishable from measured zero.

#### Scenario: The jaw closes without lifting
- **WHEN** a matched successful and unsuccessful trajectory is analyzed
- **THEN** alignment, grasp height, wrist orientation, contact, closure, lift, retention and transport can be compared on the same command clock without using commanded closure as a contact label

#### Scenario: A replay branch fails the exact-state check
- **WHEN** physics, sensor clock or required RGB does not reproduce under the original guard
- **THEN** the affected exact comparison records its failure and any bounded approximate diagnostic is reported separately

### Requirement: Recovery is measured from genuine student states

Recovery diagnostics SHALL compare remaining native time, extended collection time, phase-aware recovery and earlier intervention with preserved physical state and official scoring unchanged.

#### Scenario: A recovery yields imitation targets
- **WHEN** the expert completes native success after a verified intervention without a reset or teleport
- **THEN** only the valid expert-controlled suffix is eligible, failed recoveries remain diagnostics, and empty-grasp and already-lifted groups are reported separately

### Requirement: Dynamics is compared against causal controls

NexuWAM dynamics evaluation SHALL compare action-conditioned predictions with persistence, constant velocity and valid alternative actions across motion and physical phases. Absolute and displacement targets SHALL use only verified labels while privileged current labels remain absent from deployable inputs.

#### Scenario: World supervision lowers training error
- **WHEN** W4 or W6 outperforms a forecast control or changes shared gradients
- **THEN** the evidence distinguishes forecast quality from any closed-loop outcome versus a matched action-only or W4 baseline

### Requirement: Genuine skill-separated development matrix

The campaign SHALL maintain distinct pick-and-place, stable released stacking and visual-target pushing datasets and recipes, and assess each single-skill policy and a centralized language-conditioned policy on all three skills.

#### Scenario: One policy is evaluated on another skill
- **WHEN** a policy trained from only one skill's data receives a different requested skill
- **THEN** it runs with the same SO-101 observation/action contract and the requested skill's own physical verifier, with cross-skill and wrong-task results recorded separately
- **AND** overlapping scene and changed-instruction controls are evaluated where feasible

### Requirement: Storage-qualified reproducible execution

Owned IKA experiments SHALL use verified campaign-backed storage, bounded resources, pinned inputs, independently verified outputs and unique attempts. Reports SHALL distinguish infrastructure or artifact failure from measured policy outcomes.

#### Scenario: Storage cannot qualify a GPU fit
- **WHEN** worker capacity, actual write/reopen integrity or concurrent output headroom is insufficient
- **THEN** GPU admission stays closed while independent CPU preparation continues, with only owned disposable scratch eligible for cleanup
