## MODIFIED Requirements

### Requirement: Evaluation scheduling uses ordinary typed configuration

`training.evaluation` SHALL contain `every_n_frames=None` and `at_start=False`; an explicit interval SHALL be a positive integer. Episode count, mode, seed, horizon, placement and media SHALL come from `policy_evaluation`. Both configurations SHALL round-trip through YAML and checkpoints and support ordinary nested overrides.

#### Scenario: Existing configuration omits scheduling
- **WHEN** an RL scenario omits initial and periodic evaluation
- **THEN** plain fit does not gain unconditional evaluation, and the ordinary run retains final evaluation and its existing scalar result keys.

#### Scenario: Invalid schedule is supplied
- **WHEN** a frame interval or episode/step limit violates its field constraint
- **THEN** validation identifies the owning field before training starts.

#### Scenario: Evaluation is disabled
- **WHEN** the episode count is zero and recording is disabled
- **THEN** no runtime, episode loop or encoder is created and the scalar result is empty.
