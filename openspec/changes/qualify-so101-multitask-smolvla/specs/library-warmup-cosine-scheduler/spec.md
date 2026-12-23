## ADDED Requirements

### Requirement: Explicit optimizer-update scheduling

NexuML SHALL support an explicit step interval through the existing typed scheduler and WarmupCosineLR integration. The scheduler SHALL advance once per completed optimizer update, preserve the schedule across resume and retain epoch scheduling as the default. Ambiguous units and invalid horizons SHALL fail before fitting.

#### Scenario: Accumulated updates and restart
- **WHEN** a step-based fit accumulates four microbatches per update and resumes on either side of the warmup boundary
- **THEN** the learning rates by optimizer update match an uninterrupted fit through warmup, decay and the configured floor, including the first resumed update

#### Scenario: Existing epoch recipe
- **WHEN** an existing recipe supplies warmup_epochs and max_epochs without an interval
- **THEN** its learning rates and advancement frequency remain unchanged

#### Scenario: Mixed time units
- **WHEN** a configuration supplies both epoch and step horizons or requests warmup beyond the schedule
- **THEN** validation identifies the conflicting settings before training starts
