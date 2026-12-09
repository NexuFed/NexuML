## MODIFIED Requirements

### Requirement: Recording configuration selects explicit export modes

`policy_evaluation.video` SHALL be the typed evaluation recording configuration, with defaults `enabled=False`, `format="gif"`, `max_frames=500`, `max_size=256`, `fps=None`. Format SHALL accept `gif`, `mp4` or `both`; limits and any finite explicit FPS SHALL be positive. Recording with zero evaluation episodes SHALL be rejected.

#### Scenario: Ordinary overrides enable both formats
- **WHEN** `policy_evaluation.video.enabled=true` and `policy_evaluation.video.format=both` are set by ordinary overrides
- **THEN** YAML and checkpoint restoration retain the values and the selected evaluation produces both files from one episode.

#### Scenario: Recording is disabled or invalid
- **WHEN** recording is disabled, or its format, bounds, FPS or episode count is invalid
- **THEN** disabled recording performs no rendering/encoding and invalid configuration fails with a focused diagnostic before a long run.
