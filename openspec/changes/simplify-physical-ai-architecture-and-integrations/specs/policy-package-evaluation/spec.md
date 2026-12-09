## MODIFIED Requirements

### Requirement: Replay uses ordinary evaluation and logging overrides

The evaluation command SHALL accept repeatable `-O`/`--override key.path=value` using the existing coercion, validation, ordering and summary conventions. `policy_evaluation` settings and native logging SHALL be configurable without a second syntax. Overrides SHALL NOT silently replace packaged executable policy state.

#### Scenario: Users request a seeded MP4 replay
- **WHEN** `nexuml evaluate <policy-package> -O policy_evaluation.seed=7 -O policy_evaluation.video.enabled=true -O policy_evaluation.video.format=mp4` runs with the required prerequisites
- **THEN** the shared evaluator publishes the seeded MP4 and JSON through the selected native loggers and reports each override's key, old value and new value.

#### Scenario: An invalid override is supplied
- **WHEN** a path or value is invalid or attempts an unsupported replacement of packaged state
- **THEN** the command identifies the problem and exits nonzero before evaluation.

#### Scenario: Replay is scalar-only
- **WHEN** recording is disabled for a compatible evaluation environment
- **THEN** replay does not require or import GIF/MP4 encoders.
