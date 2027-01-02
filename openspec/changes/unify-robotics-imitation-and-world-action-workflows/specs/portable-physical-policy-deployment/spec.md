## ADDED Requirements

### Requirement: Supported and locally trained tasks remain distinct
A portable supervised policy SHALL preserve its compatible instruction catalog separately from the tasks used in its local fit, along with the camera, normalization, timing, controller and action decoding contracts.

#### Scenario: Evaluate a compatible unseen skill
- **WHEN** an exported actor supports a task without local demonstrations for it
- **THEN** ordinary evaluation SHALL permit that task, label its local exposure and use only the exported actor and evaluation observations
- **AND** tasks=all SHALL enumerate supported tasks and report results separately using the same native predicates and development families for comparable policies.

#### Scenario: Reject unsupported playback
- **WHEN** playback requests an unsupported instruction or incompatible controller
- **THEN** resolution SHALL explain the incompatibility and list supported tasks before simulation without substituting a default goal.

#### Scenario: Reload independently
- **WHEN** a trained actor is exported and opened in a fresh process without training data or physical sidecars
- **THEN** the restored actor SHALL reproduce matched inference within declared tolerances under fixed sampling conditions
- **AND** ordinary play with the Viser viewer SHALL deliver the selected native scene to a client without requiring training-only heads or future observations.
