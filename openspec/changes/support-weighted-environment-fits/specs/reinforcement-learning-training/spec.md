## ADDED Requirements

### Requirement: Bounded environment fits realize explicitly weighted tasks
An approved interactive fit SHALL bind the exact shared actor version, compatible task set, seed, sampling unit and budget before interaction. For the direct PPO profile, exact transition budgets SHALL be positive whole rollout batches. The collector SHALL synchronize the actor before collection and SHALL NOT reuse on-policy transitions from a different actor version.

#### Scenario: An externally initialized actor changes
- **WHEN** a second bounded fit starts from the supplied successor version
- **THEN** its first and subsequent rollouts use the current authorized actor and only fresh experience; critic, optimizer and RNG follow the declared local policy.

#### Scenario: Reset counts differ from transitions
- **WHEN** requested task weights apply to resets in environments with unequal episode lengths
- **THEN** measure reset and transition proportions separately. For a transition-unit request, enforce its declared allocation/shortfall rule or reject that unit before interacting.

#### Scenario: Budget is not divisible by rollout size
- **WHEN** a caller requests an incompatible exact transition count
- **THEN** reject before creating a collector, without silently rounding or starting a nested scheduler.

### Requirement: Resource-bounded task evaluation is separate from PPO learning
The operation SHALL report fresh physical transitions, completed episodes, rollout batches and optimizer steps by their own units. Independent task evaluation SHALL use fresh environments and evaluation seeds. Simulator, collector and device resources owned by the operation SHALL be closed on success or interruption.

#### Scenario: Evaluate then cancel
- **WHEN** a held-out evaluation runs between fits and the next fit is canceled
- **THEN** evaluation does not change training state, no successful incomplete update is emitted, and owned simulator resources are released.

### Requirement: Resolved task quotas have one owner

The learner SHALL accept a supported preallocated local task plan, verify its permitted tasks and geometry before opening a collector, and realize the declared allocation without a second draw or rounding decision. Standalone weight-based sampling SHALL remain usable. Actor handoff SHALL require only compatible numeric snapshot and local recipe semantics.

#### Scenario: An external caller has already rounded lane counts
- **WHEN** a caller supplies admissible nonnegative whole lane counts including an authorized zero-slot task
- **THEN** the learner checks the total, uses those counts, and reports measured transitions and resets per task. Inconsistent or unauthorized allocations fail before collection.
