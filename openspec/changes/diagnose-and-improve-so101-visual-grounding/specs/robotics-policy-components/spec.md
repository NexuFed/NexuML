## ADDED Requirements

### Requirement: Matched visual and motor diagnostics
A paired policy study SHALL isolate command parity, visual response and privileged performance without exposing simulator labels to the visual actor.

#### Scenario: An action crosses the deployment boundary
- **WHEN** a recorded command is encoded and decoded through the live path
- **THEN** the test SHALL compare effective targets and timing against the source before rollout, and detect injected mapping errors.

#### Scenario: One visual factor changes
- **WHEN** a reachable cube shift is rendered at fixed robot state, instruction and noise
- **THEN** the comparison SHALL report predicted spatial response and measured closure or absence of closure, with cache and queue state controlled.

#### Scenario: Features are probed
- **WHEN** privileged labels supervise localization diagnostics
- **THEN** the study SHALL use disjoint families and controls including shuffled images. Labels and diagnostic heads SHALL stay out of deployment.
