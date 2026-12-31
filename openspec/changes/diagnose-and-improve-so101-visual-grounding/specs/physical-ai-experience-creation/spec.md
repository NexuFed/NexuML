## ADDED Requirements

### Requirement: SO-101 joint layouts and corrective demonstrations
The paired task SHALL preserve its default scene and support reproducible opt-in variation of objects, trays and robot starts. Corrective training SHALL use verified expert actions from training states only.

#### Scenario: Only selected lanes reset
- **WHEN** a subset of environments requests new layouts
- **THEN** only the selected lanes SHALL reset. Invalid placements SHALL retry within a bound then fail explicitly. Seeded family identity SHALL survive reordering.

#### Scenario: A tray moves
- **WHEN** an approved layout relocates the target
- **THEN** all physical parts, rendered geometry, expert targets and scoring SHALL agree with the recorded realized pose. A cube outside the moved tray at the obsolete center SHALL fail.

#### Scenario: A student misses
- **WHEN** a training rollout triggers expert takeover
- **THEN** the collector SHALL preserve the actual state and distinguish student proposals from expert execution. Training windows SHALL mask invalid targets, terminal boundaries and failed student actions.
