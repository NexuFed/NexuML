## MODIFIED Requirements

### Requirement: Bounded local updates are numeric, attributable and private by default
The SDK SHALL return validated full numeric shared state, shared manifest and trainable-scope identity, base and result identities, objective, approved provenance, finite metrics and mode-specific consumption. Frozen parameters and immutable shared buffers SHALL be unchanged. The SDK SHALL distinguish eligible local data from actual consumption and requested budget from completed work. Private data, local control state and unapproved identifiers SHALL remain local.

#### Scenario: A client returns an update receipt
- **WHEN** an episodic dataset fit or interactive RL fit completes
- **THEN** it identifies optimizer steps and applicable data units: eligible episodes/windows and samples/windows actually used for dataset fits; fresh physical transitions, rollout batches and completed episodes for RL. Offline windows are never relabeled as on-policy frames.
- **AND** no raw data, private recipe, critic, optimizer, replay buffer, simulator state or live handle is returned.

#### Scenario: A client initializes local training state
- **WHEN** a locally approved bounded recipe starts without an explicit compatible private continuation
- **THEN** the optimizer is reset; critics, nonshared buffers and other local state have explicit ownership. Reusing the common contract does not authorize an arbitrary dataset binding.

#### Scenario: A client performs a second externally initialized fit
- **WHEN** the successor numeric state is supplied as the approved base
- **THEN** the new fit starts there, checks frozen state, measures new work and cannot reuse stale on-policy experience. No aggregation or global scheduling runs inside NexuML.

#### Scenario: A local continuation is explicitly selected
- **WHEN** a supported learner receives its authorized private checkpoint at the exact expected version and a new compatible shared model
- **THEN** restore only declared private state, load shared tensors exclusively from the assigned base, and stage the candidate private successor separately from the last committed version.

## ADDED Requirements

### Requirement: Durable continuation is an explicit per-learner capability
The SDK SHALL identify the private fields, compatible recipe/parameter mapping, progress boundary and RNG needed to reproduce a supported continuation. Missing, corrupt or incompatible state SHALL reject before learning. No successful receipt or live session alone SHALL constitute durable recovery.

#### Scenario: A fresh process resumes a settled fit
- **WHEN** both warm and restarted operations receive the same accepted private version, shared successor, view and seed policy
- **THEN** counters and the next deterministic update agree under the declared comparison tolerance; private tensors are absent from the returned shared result.

#### Scenario: A crash interrupts checkpoint creation
- **WHEN** a partially written candidate checkpoint exists
- **THEN** the previous complete version remains readable and the partial candidate cannot be selected as committed.
