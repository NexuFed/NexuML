## ADDED Requirements

### Requirement: Paired simulation data from interchangeable experts
A collection recipe SHALL support a common physical task and recording contract across IK, synthetic generation, a qualified learned teacher and policy-visited corrections. It SHALL preserve observed outcomes, operator or teacher identity, variation, timing, parentage and the distinction between attempted, accepted and rejected trajectories.

#### Scenario: Vary scenes independently of the prompt
- **WHEN** two instructions are recorded from the same layout with counterbalanced destination positions
- **THEN** the scene contains both targets, the requested goal changes independently of side and all repetitions, variants and branches stay in the same split family
- **AND** reports distinguish unique starts, duplicates, actual interventions, teacher failures and replay-verified successes by source

#### Scenario: An optional teacher or generator fails
- **WHEN** a generated trajectory violates the controller contract or a teacher misses the declared performance floors
- **THEN** it cannot enter the qualified imitation pool and retains a traceable reason
- **AND** valid IK collection, existing snapshot training and independent teacher comparisons remain usable

### Requirement: Objective-specific supervision from the same trajectory
Training views SHALL distinguish policy proposals, executed commands, expert labels, intervention boundaries and measured state. Each objective SHALL see only eligible targets with explicit validity, preserving timing and the difference between termination and truncation.

#### Scenario: The student misses and the expert intervenes
- **WHEN** a failed student prefix is followed by a corrective segment
- **THEN** imitation uses eligible expert labels at their aligned observations, including valid zero actions, and masks every ineligible chunk offset
- **AND** dynamics uses only observed next states paired with commands actually applied, including valid failed transitions
- **AND** an unexecuted correction has no invented future and a reset, missing transition or replay branch cannot become a continuous trajectory

#### Scenario: Compare additional sources
- **WHEN** a scenario mixes nominal, generated and correction episodes
- **THEN** it can select each source independently and report realized per-source and per-instruction exposure, valid targets and distinct parent counts
- **AND** held-out derivatives, simulator-only state, teacher identity, intervention flags and future outcomes cannot leak into deployed policy inputs

#### Scenario: Increase layout diversity through append
- **WHEN** additional demonstrations are collected on new counterbalanced layouts under the same controller contract
- **THEN** the collection retains synchronization, physical eligibility and source family identifiers while the prior dataset version remains readable
- **AND** only verified successes enter nominal imitation, and valid failed transitions remain distinguishable for dynamics
