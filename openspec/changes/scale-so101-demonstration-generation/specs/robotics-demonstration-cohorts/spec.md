# Spec Delta

## Purpose

Produce reproducible, diverse simulation datasets for language-conditioned manipulation and downstream transfer evaluation.

## ADDED Requirements

### Requirement: Comparable seed capture

The workflow SHALL identify the task, instruction, initial scene, robot, calibration, source type, timing, observed state, executed actions and outcome for each seed.

#### Scenario: Operator and expert seeds

- **WHEN** an operator resets and records two episodes and an IK or policy expert records another
- **THEN** each has a distinct boundary and source, both cameras where declared and replayable physical commands. Automated input cannot count as human evidence.

### Requirement: Measured generation yield

The workflow SHALL distinguish native AutoData trajectories from seed replay, legacy Mimic imports and appearance variants. It SHALL retain attempt counts, failures and native task outcomes.

#### Scenario: Candidate generation

- **WHEN** a candidate misses its native predicate or violates the action contract
- **THEN** it remains accounted for and is excluded from successful demonstration counts.

#### Scenario: Unsupported task

- **WHEN** the task has no valid subtask annotation or controller mapping
- **THEN** generation reports the missing prerequisite and never substitutes copied or augmented seeds as generated successes.

### Requirement: Reproducible partitions

Each accepted cohort SHALL retain parent lineage, seeds, instructions, task distribution and split assignment across standard and Lance exports.

#### Scenario: Leakage check

- **WHEN** a derivative shares a source with a held-out episode or reserved benchmark start
- **THEN** training admission rejects it, including across tasks and storage formats.

#### Scenario: Downstream handoff

- **WHEN** an operator reloads a cohort for single-task or mixed-task training
- **THEN** episode membership, instructions, joint and camera timing, actions and valid training windows agree across backends within documented codec tolerances. The report separates successful counts from unique starts and trajectories.
