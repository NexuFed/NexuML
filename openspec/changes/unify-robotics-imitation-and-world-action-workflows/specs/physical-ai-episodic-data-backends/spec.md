## ADDED Requirements

### Requirement: Shared collection membership across temporal views
The episodic reader SHALL bind each model view to an immutable collection version, original part provenance, task identities and family splits while applying the declared temporal and label eligibility rules.

#### Scenario: Reuse an appended collection
- **WHEN** multiple model views open the same collection after a compatible append
- **THEN** the original test membership and part identities SHALL remain unchanged
- **AND** each view SHALL report its eligible training anchors and exclusions by task without rewriting the collection or requiring a second backend.

#### Scenario: A requested window spans an interruption
- **WHEN** a history, action or forecast crosses an episode, split, physical discontinuity or unavailable frame
- **THEN** a complete-window view SHALL exclude the anchor and a masked view SHALL omit invalid targets from the relevant loss and counts
- **AND** no view SHALL read a valid target from across the boundary.

#### Scenario: Failed and corrective episodes coexist
- **WHEN** a retained student failure contains executed commands and a verified successful expert takeover
- **THEN** only eligible expert labels SHALL contribute to imitation
- **AND** physically continuous executed transitions MAY contribute to a requested dynamics loss independently of imitation eligibility.

### Requirement: Explicit population and balancing semantics
A supervised recipe SHALL accept the full eligible population or a reproducible positive integer subset and SHALL report expected and realized sample exposure separately.

#### Scenario: Full population and balancing
- **WHEN** windows is null
- **THEN** all eligible anchors SHALL be available to the sampler, with unbalanced shuffle by default
- **AND** task, task-source and skill modes SHALL assign equal mass respectively to tasks, to tasks then sources within each task, or to skills then instructions within each skill.

#### Scenario: Two tray instructions belong to one skill
- **WHEN** skill balancing selects the two paired destinations, stacking and pushing
- **THEN** the expected probabilities SHALL be one sixth for each destination and one third each for stacking and pushing
- **AND** held-out rows SHALL never enter the sampler or fitted normalization.

#### Scenario: Impossible sampling request
- **WHEN** a task has no eligible training anchors, a fixed quota exceeds availability or resampling conflicts with fixed quotas
- **THEN** setup SHALL identify the affected selection and counts before the first optimizer update without silently dropping tasks or duplicating a fixed subset.
