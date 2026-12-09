## MODIFIED Requirements

### Requirement: Local learning consumes one common versioned actor

Dataset-only pipeline fits and complete-actor fits SHALL use one numeric shared-model contract: state scope, ordered architecture and model semantics, named tensor roles/shapes/dtypes, approved trainable subset and exact initial-state digest. A supplied global version SHALL be checked separately and remains required for interactive handoff. Local recipe, data authorization and implementation provenance SHALL remain separate from compatibility. Matching shapes alone SHALL NOT authorize a fit.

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
