## ADDED Requirements

### Requirement: Comparable world-action experiments
The comparison SHALL use existing scenario commands and report matched closed-loop outcomes.

#### Scenario: A backbone is missing
- **WHEN** the requested provider or weights are unavailable
- **THEN** the affected run SHALL fail explicitly without replacing the backbone.

#### Scenario: A study is compared
- **WHEN** a candidate is evaluated
- **THEN** the report SHALL distinguish future prediction, deployable task success and compute cost on recorded matched families.
