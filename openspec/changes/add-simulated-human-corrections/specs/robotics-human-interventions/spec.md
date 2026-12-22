# Spec Delta

## Purpose

Capture human assistance on policy-visited states and measure whether later policies need less help in simulation.

## ADDED Requirements

### Requirement: Exclusive control and fresh decisions

Simulated collection SHALL grant authority to at most one controller, suppress stale commands on handover and require an explicit return to autonomous execution.

#### Scenario: Two interventions

- **WHEN** an operator interrupts a chunked policy twice, demonstrates recovery and releases control each time
- **THEN** both intervals are recorded, queued and late results are discarded and the first resumed command uses a new observation and valid policy state.

#### Scenario: Lost input

- **WHEN** the device disconnects or inference expires
- **THEN** collection suspends actuation and records the cause pending explicit reset or recovery.

### Requirement: Auditable transition labels

Recordings SHALL retain executed actions, available proposals and teacher actions with validity, authority, timestamps, policy identity, reward source, success, termination and truncation separately.

#### Scenario: Delayed feedback

- **WHEN** an operator labels an assisted success after the episode ends
- **THEN** the label attaches to the intended outcome with origin and time. Missing rewards stay unknown, and the episode cannot count as autonomous success.

### Requirement: Learning-specific views

Curation SHALL preserve raw episodes and separate imitation, dynamics and reward eligibility. Training and evaluation SHALL isolate held-out data and report unassisted outcomes separately.

#### Scenario: Correction training

- **WHEN** two DAgger rounds aggregate approved corrections with original demonstrations
- **THEN** imitation targets use eligible executed teacher commands only on correction segments, without crossing gaps or including rejected proposals. Earlier demonstrations remain traceable.

#### Scenario: Reward-based learning

- **WHEN** a simulated off-policy update consumes assisted transitions
- **THEN** replay uses the actual selected action, aligned successor and valid reward with correct terminal and timeout semantics. The report separates human evidence from scripted tests.
