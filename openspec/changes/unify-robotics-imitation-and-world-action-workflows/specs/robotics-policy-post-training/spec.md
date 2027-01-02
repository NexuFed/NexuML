## ADDED Requirements

### Requirement: Reproducible expert and policy interaction
Collection SHALL expose independent seeded scene and expert variation, bounded recovery and source-aware segmentation through the existing episode interface.

#### Scenario: An expert reattempts a missed grasp
- **WHEN** a configured expert detects a miss or slip
- **THEN** it SHALL use the observed state and remaining budget to retry or terminate and record the reason, seed, realized parameters and outcome.

#### Scenario: Control changes mid-chunk
- **WHEN** a policy is interrupted, clipped or replaced by an expert
- **THEN** storage SHALL distinguish proposed actions, actual commands, ownership, elapsed time and valid labels without treating unexecuted suffixes as observed actions.

### Requirement: Portable rewards and chunk critics
The learner SHALL accept declared reward sources independently of the simulator and train observation-based V and action-conditioned Q with duration-aware returns and separate validity masks.

#### Scenario: An episode ends during a decision
- **WHEN** a decision executes fewer commands than planned
- **THEN** returns SHALL use actual ticks, terminal masking and only valid final-observation truncation bootstrap, without crossing resets or assigning realized targets to unobserved candidates.

#### Scenario: An outcome replaces dense labels
- **WHEN** only a recorded success or intervention signal is available
- **THEN** the configured portable path SHALL run without simulator state and preserve the independent evaluation predicate.

### Requirement: Versioned off-policy replay
The sampler SHALL support task and source mixtures, advantage priorities and optional policy-version decay on eligible temporal references with reproducible checkpoint state.

#### Scenario: Older autonomous experience competes with new experience
- **WHEN** two otherwise equal autonomous samples differ by one configured half-life within the same group
- **THEN** the older sample SHALL receive half the relative sampling mass and protected demonstrations SHALL retain their configured allocation.

#### Scenario: A collection grows between training rounds
- **WHEN** a learner resumes an interrupted round
- **THEN** it SHALL restore the pinned population, priorities and sampling progress or fail on missing or corrupt parts before advancing, admitting new parts only at the declared boundary.

### Requirement: Advantage-weighted policy improvement
AWR SHALL alternate versioned collection and fitting using detached, bounded advantages and compatible native policy objectives.

#### Scenario: Prioritized draws supply the policy weights
- **WHEN** the learner uses advantage-proportional sampling
- **THEN** it SHALL apply the intended advantage effect once, report actual exposure and keep BC eligibility, critic targets and world supervision independent.

#### Scenario: A failed student trajectory is retained
- **WHEN** explicit RL training uses observed student decisions
- **THEN** those decisions SHALL remain distinguishable from expert labels and held-out examples SHALL be excluded from every training objective.

### Requirement: Verified on-policy flow optimization
Flow-SDE PPO SHALL use fresh single-candidate stochastic paths from a synchronized behavior version and verify conditional likelihoods before updating.

#### Scenario: Recompute an unchanged actor
- **WHEN** stored paths are rescored with identical conditioning before optimization
- **THEN** conditional densities SHALL match independent references and ratios SHALL be unity within declared numerical tolerances or the update SHALL stop with diagnostics.

#### Scenario: A rollout is incompatible
- **WHEN** likelihood evidence is missing, stale, blended or selected by Q ranking
- **THEN** PPO SHALL reject it before optimization and SHALL keep supervised replay separate from on-policy ratios.

### Requirement: Composable joint adaptation
NexuWAM SHALL support joint action, world, value and Q optimization with configurable backbone LoRA, independent loss scales, learning rates and gradient routes for both learning algorithms.

#### Scenario: Adapt vision and language together
- **WHEN** compatible vision and language targets are selected
- **THEN** the learner SHALL verify active adapters and head gradients, frozen base weights, stable detached future targets and unique optimizer ownership through resume.

#### Scenario: A requested component is unavailable
- **WHEN** an adapter, objective, required label or likelihood interface is unsupported
- **THEN** configuration SHALL identify the missing capability before expensive interaction without silently changing the requested model.

### Requirement: Optional ranked action deployment
Export SHALL preserve standard actor-only inference by default and support an explicit compatible Q-ranked package.

#### Scenario: Compare candidate selection
- **WHEN** a ranked policy selects among several proposed chunks
- **THEN** it SHALL use only available observations and candidate inputs, record the selected candidate, execution prefix and latency, and support comparison with standard and random selection.

#### Scenario: Ranking is unavailable
- **WHEN** ranking is requested from an actor-only artifact
- **THEN** evaluation SHALL reject the request before rollout while ordinary single-candidate playback remains usable.

### Requirement: Common lifecycle and comparative evidence
Post-training SHALL derive distinct child runs from immutable supervised parents and preserve the established resume, export, evaluation and playback workflow.

#### Scenario: Fork the same parent into two algorithms
- **WHEN** AWR and PPO start from a compatible supervised checkpoint
- **THEN** each SHALL preserve its parent identity, preprocessing, task support and controls and independently resume its own optimizer, counters and collection state.

#### Scenario: Report a development comparison
- **WHEN** an operator assesses improvement
- **THEN** evidence SHALL include matched development families, unchanged and continued supervised controls, interaction and update budgets, per-task physical outcomes, uncertainty and excluded runs, distinguishing execution from efficacy.
