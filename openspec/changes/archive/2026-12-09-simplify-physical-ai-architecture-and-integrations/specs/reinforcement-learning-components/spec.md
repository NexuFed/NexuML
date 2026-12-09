## ADDED Requirements

### Requirement: Model routing preserves observation structure

Dataset, robot and simulator adapters, collection and compilation SHALL preserve declared observation keys, feature shapes and dtypes. Native configuration defines which signals exist. Pipeline `keys_in` and `keys_out` define which signals the model uses; only an explicit model layer or processor SHALL flatten or concatenate features.

#### Scenario: Two policies use the same camera-equipped source
- **WHEN** a state-only graph and a state-plus-image graph receive the same keyed joint vectors and RGB image
- **THEN** the former selects state keys and the latter receives the intact image and vectors through separate inputs; neither requires a new environment or an observation selector.

#### Scenario: A requested native observation term is unavailable
- **WHEN** a task exposes only a concatenated group and the model requires separately named terms
- **THEN** the provider uses an explicitly configured native term-preserving group or rejects the binding; it does not guess field slices. An intentionally declared vector remains a valid field.

### Requirement: Shared actor weights imply shared neural execution

For the same contracted inputs, processing state, weights and model mode, learner, rollout, evaluation and reloaded inference paths SHALL produce matching actor parameters with the declared axes and feature shapes. Sampling and action decoding SHALL use these parameters according to the requested mode. Privileged critic inputs and train-only modules SHALL remain outside the exported actor.

#### Scenario: Stochastic collection is compared with deterministic replay
- **WHEN** the same state and RGB observations are supplied to both paths and the learner
- **THEN** distribution parameters agree within declared numeric tolerances; the collected action's log probability agrees under the same distribution, and deterministic decoded actions match after export/reload. Random and deterministic actions need not be equal.
