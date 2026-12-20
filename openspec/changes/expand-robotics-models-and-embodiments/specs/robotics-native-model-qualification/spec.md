# Native robotics model qualification

## Purpose

Verify concrete model integrations with real training inputs, restorable state and independent control evidence.

## ADDED Requirements

### Requirement: Native FLUX 3 Action and Cosmos 3 Edge
Each model SHALL support its own verified pretrained load, native fine-tuning, continuation, export, playback and independent simulated evaluation through the maintained workflow.

#### Scenario: FLUX 3 Action on SO-101
- **WHEN** authorized policy and encoder assets and validated 30 Hz data are available
- **THEN** the native processors and control mapping match the reference, intended weights update and a restored actor executes the task using only available observations
- **AND** unsupported rate conversion, missing encoders or an incompatible action reference fail explicitly

#### Scenario: Cosmos 3 Edge adaptation
- **WHEN** an authorized Edge checkpoint is trained on a compatible simulated task
- **THEN** the recorded checkpoint, processors, temporal view, fine-tuned state and decoded predictions establish Edge-specific behavior and independent control results
- **AND** forecast scores are reported separately for supported outputs, with unavailable outputs identified

#### Scenario: Blocked native model
- **WHEN** either native model cannot be trained or evaluated
- **THEN** record the exact failed prerequisite and leave its unverified work open without substituting a mock, a different model or a preflight result

### Requirement: LeWAM and Cosmo stage qualification
Each model SHALL retain its own stage dependencies, calibration, optimizer, EMA, RNG and export semantics where applicable.

#### Scenario: Resume and evaluate a supported stage
- **WHEN** a real recorded-data stage is interrupted and resumed from its complete checkpoint
- **THEN** the stage restores its native state and produces a reloadable export for independent scoring
- **AND** supported action-conditioned forecasts are compared against copy-last and changed actions separately from control

#### Scenario: Incomplete installation or checkpoint
- **WHEN** only patched sources or a substitute checkpoint work
- **THEN** report that probe separately and leave the intended clean lifecycle unverified
