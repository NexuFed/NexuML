## ADDED Requirements

### Requirement: On-policy optimization for stochastic flows
The reinforcement library SHALL support an opt-in Flow-SDE PPO learner that evaluates conditional denoising transitions of a sampled flow trajectory through the existing training lifecycle. Ordinary Gaussian and categorical PPO SHALL remain compatible.

#### Scenario: Recompute an unchanged flow policy
- **WHEN** the learner replays stored stochastic transitions before any parameter update
- **THEN** the likelihood ratio is one within a declared tolerance and log probabilities match a reference using the recorded noise scale and integration direction
- **AND** the implementation distinguishes latent dimensions from physical padding and rejects stale versions or missing trajectory information

#### Scenario: Resume with optional imitation
- **WHEN** training resumes at an update boundary with a separate demonstration stream
- **THEN** policy, critic, optimizers, schedulers, sampler state, RNG and counters reproduce the next controlled update
- **AND** demonstration examples contribute only to the configured supervised term and cannot acquire on-policy advantages or old action probabilities

### Requirement: Variable-duration decisions for chunked control
The learner SHALL attribute rewards and advantages to actual action decisions, using the number of executed control ticks and preserving per-environment boundaries.

#### Scenario: A chunk ends early
- **WHEN** only k commands of a prediction execute before replanning, termination or timeout
- **THEN** the transition contains exactly those k discounted rewards and uses the k-step discount for an eligible bootstrap from the final observation
- **AND** true termination has no bootstrap, resets never carry traces forward and queued ticks do not create extra policy samples

#### Scenario: Parallel episodes and rollout cuts
- **WHEN** one environment changes prompt or resets while another has a partially executed chunk at a collector cut
- **THEN** stale commands are discarded only where appropriate and each physical step is accounted for once under its generating policy version
- **AND** the next collection uses synchronized weights without silently reusing stale on-policy data
