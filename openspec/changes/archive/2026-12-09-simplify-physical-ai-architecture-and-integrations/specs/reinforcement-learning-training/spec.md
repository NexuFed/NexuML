## ADDED Requirements

### Requirement: The learning method owns transition sampling

PPO SHALL compute GAE on ordered per-environment trajectories before sampling independent transitions. Grouped algorithms SHALL preserve agent/group alignment, masks and critic context through target computation and minibatching. Stateful, sequence and batch-aware combinations SHALL preserve their required axes or fail explicitly before optimization.

#### Scenario: An episode ends inside a vectorized rollout
- **WHEN** a batch contains `[env,time]` transitions from different episodes
- **THEN** targets agree with the ordered reference: true termination prevents bootstrap, truncation uses the correct final observation, and advantages do not cross episode boundaries. Shuffling happens only after targets exist.

#### Scenario: A method cannot consume ordered history
- **WHEN** its actor or processor requires sequence state the learner cannot reconstruct
- **THEN** the unsupported pairing is rejected rather than treating time or agent positions as IID samples.

## MODIFIED Requirements

### Requirement: Reinforcement evaluation is explicit and episodic

`ScenarioSpec.policy_evaluation` SHALL own episode count, deterministic/stochastic selection, seed, optional step limit, media and evaluation placement. `training.evaluation` SHALL own RL scheduling only. Dataset evaluation remains separate. `interaction.evaluation_environment` SHALL override the training definition for a fresh compatible evaluation runtime.

#### Scenario: PPO run completes
- **WHEN** the run finishes with positive evaluation episodes
- **THEN** a fresh evaluation runtime at the selected site reports mean and standard deviation of return, mean episode length and available termination/truncation counts or rates.

#### Scenario: Domain-randomized training uses fixed evaluation
- **WHEN** an evaluation environment definition is supplied
- **THEN** evaluation uses it without changing the deployed policy; otherwise it creates a fresh instance from the training definition.

#### Scenario: Deterministic evaluation is configured
- **WHEN** deterministic evaluation is requested
- **THEN** the compiled actor uses deterministic decoding without requiring the PPO learner.
