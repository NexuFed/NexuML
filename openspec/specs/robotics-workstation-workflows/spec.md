# robotics-workstation-workflows Specification

## Purpose

Operators should use the same commands across supported local experiments after a single workstation setup, including after interrupted training.

## Requirements

### Requirement: One preparation path
A maintained recording scenario SHALL produce a training-ready dataset via one collection invocation with explicit split and output settings. Existing compatible datasets SHALL be directly reusable. Online learners SHALL work without a recording step.

#### Scenario: Generate or reuse
- **WHEN** the operator collects single-task or pooled demonstrations
- **THEN** the command prints the usable dataset path, per-task eligibility and split counts, preserves failed attempts for audit, and publishes no partial dataset as complete
- **AND** training against that path needs neither a separate conversion script nor simulator startup for offline fitting

#### Scenario: Missing prerequisites
- **WHEN** necessary weights, assets, access, codecs or native dependencies are missing
- **THEN** the command explains the missing input and recovery action before starting costly work and respects explicit download permissions

### Requirement: Uniform training and continuation
Maintained recipes SHALL use standard training, checkpoint, resume and export entry points. The operator SHALL need no model-specific shell wrapper, temporary Python script, manual calibration invocation or hidden robot environment variable.

#### Scenario: Resume with prior artifacts
- **WHEN** an operator resumes from a run directory or explicit complete trainer checkpoint
- **THEN** the resolved checkpoint is identified, training state and current stage are restored, previous exports are retained and the new package path is printed
- **AND** an ambiguous run, incomplete-only run or policy supplied as a checkpoint gives an actionable error

#### Scenario: Staged model
- **WHEN** a supported world-action recipe has multiple training stages
- **THEN** the standard training command manages declared prerequisites and interruption boundaries and reports incomplete stages without presenting a partial actor as usable

### Requirement: Watch and score independently
The CLI SHALL resolve compatible installed playback and evaluation defaults from a maintained policy handoff, support explicit overrides and refuse ambiguous or unavailable bindings without executing arbitrary packaged scripts.

#### Scenario: One immutable export
- **WHEN** the operator plays a policy in paced Viser and separately scores all declared tasks
- **THEN** both runs identify the same unchanged package, playback uses development starts and scoring reports per-task results, failures, suite identities and MLflow locations independently
- **AND** scoring an unavailable task fails clearly rather than omitting it

#### Scenario: Legacy consumers
- **WHEN** an existing supported checkpoint, package or explicit scenario-file command predates the new defaults
- **THEN** its compatible explicit workflow still works and missing defaults produce a concrete explicit invocation

### Requirement: Evidence distinguishes execution from learning
Maintained documentation SHALL distinguish availability, clean reproduction, measured learning and qualification for each claimed workflow.

#### Scenario: A smoke fit fails every episode
- **WHEN** training, resume, export, playback and scoring succeed but the policy scores zero
- **THEN** the result records the actual denominator and failed behavior and leaves learning and qualification open
