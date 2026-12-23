# robotics-scenario-authoring Specification

## Purpose

Let an author combine existing robot, task, experience and learning components in one readable experiment while retaining the meaning of each benchmark.

## Requirements

### Requirement: Compose a compatible experiment in one scenario
An author SHALL be able to select a robot, physical conditions, inputs, model, learner, budget and evaluation in one Python scenario using installed components. Resolution SHALL identify incompatible inputs before expensive execution when detectable from metadata.

#### Scenario: Change learner or policy
- **WHEN** an author switches joint reach from PPO to TD3 or SAC, or fits ACT and Diffusion on the same compatible lift recording
- **THEN** the physical task stays fixed and the selected learner gets its own settings, loss and sampling semantics without edits to shared code

#### Scenario: Incompatible data
- **WHEN** a recipe requests 30 Hz control from 20 Hz data without a validated mapping, or consumes the wrong camera, action units, joint order or gripper encoding
- **THEN** the error identifies the expected and supplied contract and how to obtain compatible inputs without silently adapting the data

### Requirement: Independent training selection and evaluation catalog
The same SmolVLA recipe SHALL accept any nonempty compatible subset of the four current instructions, including either stacking order alone. The author SHALL control weights, budget and seed independently of the evaluation catalog. Training SHALL exclude held-out parents and descendants from sampling and fitting statistics.

#### Scenario: Local specialist evaluated across tasks
- **WHEN** only push demonstrations are supplied and the compatible evaluation catalog also declares region placement and both stack orders
- **THEN** training uses only push data and the exported package can attempt every declared instruction without other recordings, a teacher or private comparison scripts
- **AND** the report distinguishes unseen instructions and records failures without claiming transfer

#### Scenario: Reproducible task distribution
- **WHEN** the same manifest, subset, seed, sampler and budget are reused
- **THEN** selection is reproducible with recorded eligible and selected parents, windows and actual exposure by task
- **AND** missing requested data, invalid weights, impossible sampling budgets and overlapping splits fail explicitly

#### Scenario: Instruction identity survives export
- **WHEN** local task indices change order or a compatible task is added through its definition and scenario
- **THEN** the exported policy preserves the declared prompt mapping without model changes, rejects undeclared prompts and clears stale actions on prompt changes or selective resets

### Requirement: Preserve the physical meaning of evaluation
Scoring SHALL keep the expected physical outcome independent of the model's prompt encoding and training reward. Privileged inputs SHALL be identified and excluded from deployment-qualified actors.

#### Scenario: Native manipulation outcomes
- **WHEN** a learned policy is scored on SO-101
- **THEN** region and tray separately require grasp, lift, transport, release and 0.5 s settling, push requires ten settled ticks at 20 Hz without pickup, and each stack order requires a stable released stack within 120 ticks
- **AND** instantaneous goal entry, lift alone and success on the opposite order fail their respective tests

#### Scenario: Matched prompts
- **WHEN** the same package and physical reset are used for opposing stack orders or push versus placement
- **THEN** each attempt is judged by the requested physical outcome, with canonical and held-out paraphrase results separate and diagnostics excluded from qualification suites
