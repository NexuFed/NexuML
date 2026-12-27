## ADDED Requirements

### Requirement: Incremental publication of recorded episodes
An operator SHALL be able to append complete, compatible episodes to a recording collection without rewriting earlier data. Each published snapshot SHALL identify immutable, individually readable parts and their episode, source and split identities.

#### Scenario: Collect additional demonstrations
- **WHEN** an operator repeats collection with explicit append and fresh starts
- **THEN** a reader sees the complete previous snapshot or the complete extension, with each episode exactly once and stable references to prior frames
- **AND** ordinary LeRobot v3 parts open upstream and corresponding finalized Lance parts expose equivalent samples within declared codec tolerances

#### Scenario: Append cannot be published
- **WHEN** conversion fails, another writer wins, an episode repeats, a source family crosses splits or physical semantics conflict
- **THEN** the operation reports the cause without replacing the last good snapshot, overwriting an accepted part or silently losing the other writer's update
- **AND** a retry cannot duplicate previously published data

### Requirement: Training resolves a fixed episode selection
A fit SHALL bind its input version, split membership, sampling and normalization to the run. Compatible local and Hugging Face LeRobot sources SHALL resolve through the same temporal reader with explicit provenance.

#### Scenario: Resume after collection continues
- **WHEN** a later snapshot adds training episodes and a fit resumes mid-epoch
- **THEN** the resumed run reads the original selection, statistics and sampler position or fails if that selection is unavailable or changed
- **AND** only a new run may select the enlarged snapshot and recompute statistics from eligible training records

#### Scenario: Use a published source
- **WHEN** an operator supplies a supported Hub dataset ID or canonical URL
- **THEN** both forms resolve the same approved revision through the existing cache, work offline once prepared and preserve original episode identities
- **AND** unavailable data, ambiguous physical mappings and unauthorized downloads fail explicitly without guessing missing labels or changing local-path behavior

### Requirement: Reproducible coverage of eligible training windows
A scenario SHALL be able to select the full eligible window set, reproducibly reshuffle across epochs, or resample with explicit task and optional source balancing. Balancing SHALL use existing provenance rather than requiring manipulation-stage labels.

#### Scenario: Compare window selection strategies
- **WHEN** fixed-anchor, full-coverage and balanced training views are evaluated on a pinned dataset
- **THEN** the eligible, selected and consumed unique windows, episode and family counts, window presentations and valid target counts can be distinguished
- **AND** a mid-epoch resume reproduces the remaining order, masks and optimizer update from the pinned selection even if a newer snapshot is available
