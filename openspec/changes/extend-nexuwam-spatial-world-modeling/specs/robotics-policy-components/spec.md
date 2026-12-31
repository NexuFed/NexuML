## ADDED Requirements

### Requirement: Selectable NexuWAM components
A scenario SHALL select pretrained features, a robot action expert and independent world objectives without a trainer branch.

#### Scenario: A trained actor deploys
- **WHEN** a checkpoint is exported
- **THEN** only observation-time features, state, temporal and action stages SHALL be needed. Changing future labels SHALL leave actor output unchanged.

#### Scenario: Adapters are enabled
- **WHEN** a low-rank update is requested
- **THEN** only selected adapters within the backbone SHALL receive gradients. The target vision encoder SHALL remain frozen.

#### Scenario: An objective is selected
- **WHEN** future targets span multiple offsets
- **THEN** each forecast SHALL use only the executed action prefix and valid future labels for that offset.

#### Scenario: A camera is ablated
- **WHEN** front-only or wrist-only context is selected
- **THEN** the excluded history SHALL have no influence on actor features and both future camera targets SHALL remain available for training.

#### Scenario: Spatial resolution is unsupported
- **WHEN** the requested spatial grid exceeds the available square patch grid
- **THEN** the encoder SHALL reject the run without inventing spatial detail.
