# heterogeneous-local-learning-handoff Specification

## Purpose

Define portable actor handoff and bounded local updates across simulation providers and learning objectives.

## Requirements

### Requirement: Local learning consumes one common numerical model contract

Pipeline and complete-actor fits SHALL verify state scope, ordered model semantics, tensor names, roles, shapes and dtypes, approved trainable scope and exact initial-state digest. The same checks SHALL apply to interactive starts. Global versions and parent approval SHALL remain outside the numerical session. Local recipe, data authorization and implementation provenance SHALL remain separate from numerical compatibility.

#### Scenario: Different providers receive one global actor
- **WHEN** compatible clients receive the same approved actor and initial tensors but distinct trusted local recipes
- **THEN** each begins from the exact base, checks actor/processor/buffer and physical semantics, and records its own provenance. A pipeline-only manifest cannot authorize a different scope.

#### Scenario: A local recipe is incompatible
- **WHEN** tensor names, roles, shape, dtype, finite values, base, control semantics or local recipe authorization fail validation
- **THEN** the fit rejects before optimization or interaction; remote numeric input cannot select code, imports, callbacks or a data source.

#### Scenario: Ordered routing changes predictions
- **WHEN** reversing mapping-valued `keys_in` changes a merge from `[2,7]` to `[7,2]`
- **THEN** the two manifests differ and one cannot authorize the other. Reordering an unordered metadata map alone does not change model compatibility.

#### Scenario: An old dataset manifest lacks input-order identity
- **WHEN** a caller supplies only the old hash as evidence that the graphs match
- **THEN** it cannot authorize a fit; a new manifest requires the trusted ordered recipe and verified initial tensors.

#### Scenario: An offline and an interactive recipe use the same complete actor
- **WHEN** the caller approves compatible processor/action semantics, trainable roles and the same exact actor base for both recipes
- **THEN** their shared-model description agrees even though their local objectives and consumption units differ. The offline result preserves all immutable actor state; an unmapped pipeline-only state cannot be submitted as this actor.

### Requirement: Bounded local updates are numeric, attributable and private by default

The SDK SHALL return validated full numeric shared state, shared manifest and trainable-scope identity, base and result identities, objective, approved provenance, finite metrics and mode-specific consumption. Frozen parameters and immutable shared buffers SHALL be unchanged. The SDK SHALL distinguish eligible local data from actual consumption and requested budget from completed work. Private data, local control state and unapproved identifiers SHALL remain local.

#### Scenario: A client returns an update receipt
- **WHEN** an episodic dataset fit or interactive RL fit completes
- **THEN** it identifies optimizer steps and applicable data units: eligible episodes/windows and samples/windows actually used for dataset fits; fresh physical transitions, rollout batches and completed episodes for RL. Offline windows are never relabeled as on-policy frames.
- **AND** no raw data, private recipe, critic, optimizer, replay buffer, simulator state or live handle is returned.

#### Scenario: A client initializes local training state
- **WHEN** a locally approved bounded recipe starts
- **THEN** the optimizer is reset; critics, nonshared buffers and other local state have explicit ownership. Reusing the common contract does not authorize an arbitrary dataset binding.

#### Scenario: A client performs a second externally initialized fit
- **WHEN** the successor numeric state is supplied as the approved base
- **THEN** the new fit starts there, checks frozen state, measures new work and cannot reuse stale on-policy experience. No aggregation or global scheduling runs inside NexuML.

### Requirement: The ordinary session owns bounded learning operations

The ordinary learning session SHALL describe trusted scenarios without fitting or collecting interaction and run bounded work over one typed assignment. It SHALL evaluate and export complete numerical snapshots independently of training. Declared state groups SHALL be independent of trainability and disclosure authorization. Assignment, budget, numerical start, detached objective reference, overrides, and private history SHALL remain independent.

#### Scenario: An existing scenario factory is selected with parameters
- **WHEN** a caller supplies an approved file or installed name and typed parameters
- **THEN** the same scenario parameter binding SHALL apply defaults and reject invalid inputs before describing numerical state or opening a learner.

#### Scenario: An environment fit is planned before interaction
- **WHEN** a caller submits a transition budget and an optional authorized task mix
- **THEN** the session SHALL plan feasible whole rollout work or reject it without collecting. Retries with the same configuration, assignment and seed SHALL yield the same plan; changed geometry SHALL invalidate a previously approved plan.

#### Scenario: A learner is evaluated independently
- **WHEN** a caller evaluates or exports a selected numerical snapshot
- **THEN** strict restoration SHALL verify the complete state and compatible dependencies. Evaluation SHALL compute metrics at their declared scope without changing training history or the next fit; an inference artifact SHALL NOT be treated as resumable learner state.

### Requirement: Cross-provider handoff is demonstrated before production federation

NexuML SHALL demonstrate compatible fits from one actor across native Isaac, native MuJoCo and an offline ROS 2 lane using episodes recorded through the live Isaac Sim ROS 2 Bridge with a validated matching observation/control contract. The proof SHALL run independently of distributed GPU qualification and need no physical robot. Mixed RL/imitation objectives or shared-subset configurations SHALL require separate evidence.

#### Scenario: Compatible local results are combined in a reference fixture
- **WHEN** valid numeric updates from the same base are returned by qualified providers
- **THEN** a deterministic test fixture combines only declared shared parameters, reloads the candidate, evaluates it and starts a subsequent fit without claiming a deployed NexuFL round or guaranteed improvement.

#### Scenario: Compatible episodes are available from all three simulated lanes
- **WHEN** native Isaac, native MuJoCo and bridge-recorded Isaac Sim episodes are used for the common-objective proof
- **THEN** all three fits use the same behavior-cloning objective. Results compare equal-client and equal-lane weights and report per-lane and worst-lane held-out results against local-only and native-simulator-only baselines.
- **AND** The candidate is reloaded and evaluated, and a second bounded round starts from it. The bridge lane is labeled simulated, not a third physics engine.

#### Scenario: Only mocked ROS 2 transport is available
- **WHEN** the live bridge has not produced compatible episodes
- **THEN** existing native Isaac and MuJoCo evidence remains valid, but the ROS 2 lane is unverified. Neither lane authorizes physical actuation or deployment.

### Requirement: NexuFL owns federation rather than the local learning SDK

NexuML SHALL expose a documented, pinned numeric model/update contract and local fit/evaluation interface consumable by NexuFL without importing NexuFL or requiring a server. Federation scheduling, aggregation policy, global versions, cross-client stale/duplicate handling, transport, privacy policy and promotion/rollback SHALL remain NexuFL responsibilities. No production federation implementation SHALL be added to NexuML by this change.

#### Scenario: A trusted NexuFL client program calls the SDK
- **WHEN** it supplies the approved base state, manifest and locally installed recipe
- **THEN** NexuML returns a bounded validated update receipt through its ordinary local-learning interface, independently of the federation transport.

### Requirement: Mixed local objectives are qualified explicitly and lane weighting is observable

After the common-objective proof, NexuML SHALL compare bounded native simulation RL and offline updates from bridge-recorded simulated episodes, starting from the exact same actor base. The reference experiment SHALL validate shared parameter roles and physical semantics and keep training state private. Numeric compatibility SHALL NOT imply general mixed-objective compatibility or automatic promotion. Production aggregation remains NexuFL-owned.

#### Scenario: Native simulators use PPO while the ROS 2 lane learns offline
- **GIVEN** Qualified local RL and offline learning modes with the same approved shared actor manifest and starting state
- **WHEN** Their bounded numeric updates are combined in the reference experiment
- **THEN** held-out results compare equal-client and equal-lane weighting against common-objective, local-only and native-simulator-only baselines using predeclared criteria.
- **AND** the report identifies each objective, budget, count and weighting choice, update conflicts and incompatible shared roles. Negative or inconclusive outcomes remain visible.

#### Scenario: Offline demonstration counts differ from PPO frame counts
- **WHEN** fresh simulator rollouts and bridge-recorded demonstrations contribute updates
- **THEN** the experiment reports distinct count semantics and an equal-lane comparison rather than implicitly equating raw transitions with eligible demonstrations.
