## MODIFIED Requirements

### Requirement: Local learning consumes one common versioned actor

Dataset-only pipeline and complete-actor fits SHALL share one numeric contract covering state scope, ordered architecture, model semantics, named tensor roles, shapes and dtypes, approved trainable subset and exact initial-state digest. Compatibility SHALL remain separate from local recipe, data authorization and implementation provenance. Matching shapes alone SHALL NOT authorize a fit.

#### Scenario: A learner starts from an approved snapshot
- **WHEN** an interactive, supervised or episode fit receives the exact approved snapshot content
- **THEN** that content SHALL suffice to identify the initial state. A local identifier MAY attribute the snapshot. The learner SHALL NOT require or interpret a federation version or role.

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

### Requirement: NexuFL owns federation rather than the local learning SDK

The local SDK SHALL expose ordinary state import, bounded learning, state export and independent evaluation to any trusted caller. It SHALL NOT import NexuFL, consume client IDs, rounds, global versions or method instructions, or compute federation deltas, upload subsets, aggregation, rebasing or personalization. External integration code owns these decisions. The SDK SHALL validate the supplied local snapshot and return full numeric state for its declared scope.

#### Scenario: A trusted NexuFL client program calls the SDK
- **WHEN** a trusted integration calls the local SDK
- **THEN** it uses the same numerical contract as standalone callers and keeps all federation metadata and decisions outside the learner.

#### Scenario: An independent caller trains and evaluates
- **WHEN** a caller supplies a trusted scenario, tensors, permitted input, budget, seed and optional local state
- **THEN** a bounded fit and independent reload work without server libraries or federation metadata. The caller can construct distinct updates from the same trained state without another fit.

## ADDED Requirements

### Requirement: Bounded supervised fits consume authorized split-relative samples
A trusted local recipe SHALL accept an exact numeric base and ordered sample selection scoped to one versioned training split. By default the fit SHALL reset optimizer and scheduler. It SHALL preserve the declared learning semantics, honor an epoch limit with optional step cap or a supported exact step budget, and report eligible examples, actual visits, optimizer updates, stop reason and result identity.

#### Scenario: An existing classifier trains twice
- **WHEN** a caller supplies two successive explicit bases and different authorized views
- **THEN** each fit starts from the specified tensors and consumes only its assigned examples; reset counters, learning rate and sampling seed are attributable to that operation.

#### Scenario: A view or recipe is invalid
- **WHEN** a view has a stale source, wrong split, invalid index, duplicate membership or inconsistent digest, or the learner requires unsupported callbacks, scheduler semantics or mutable buffers
- **THEN** reject before an optimizer update. A bounded request cannot load an arbitrary checkpoint, select code or broaden data permissions.

### Requirement: Dataset snapshot evaluation and session release are independent
A caller SHALL be able to evaluate a specified snapshot and held-out sample view without fitting, post-training mutation or advancing training RNG. A bounded fit SHALL NOT implicitly run validation, final testing, export or standalone post-training hooks. Completion, failure and cancellation SHALL release operation-owned resources.

#### Scenario: Evaluation is inserted between two fits
- **WHEN** a caller evaluates the accepted snapshot between otherwise identical fits
- **THEN** predictions and metrics identify the snapshot and view, and the next deterministic fit matches the no-evaluation control.

#### Scenario: Unsupported fit semantics or interruption
- **WHEN** required validation-driven learning cannot be preserved, or a supported operation is interrupted
- **THEN** respectively reject before learning or return no successful successor and close owned resources; the ordinary standalone scenario lifecycle remains available.

### Requirement: Additional objectives are generic and local

A trusted local objective extension SHALL be able to contribute a differentiable scalar to the ordinary training loss before backward. Selection of any reference, coefficient and operation SHALL belong to the caller. No method-specific parameter, serialized callback or remotely selected import SHALL be required. Optimization SHALL use the normal trainer and update only authorized parameters.

#### Scenario: The reference is independent of initialization
- **WHEN** a locally supplied quadratic penalty uses a frozen reference distinct from the trainable initialization
- **THEN** two or more deterministic updates agree with an independent analytical gradient and the reference stays unchanged. An absent or zero term matches ordinary training and invalid contributions fail without a successful update.

### Requirement: Effective settings and numerical roles are observable

Bounded operations SHALL expose supported input, objective, budget, override and continuation capabilities. They SHALL resolve supported batch size, LR, optimizer and scheduler overrides, report actual settings, loss reduction, LR progression and stopping reason, and reject unsupported settings before work. Immutable buffers SHALL remain unchanged. Other buffers SHALL require explicit supported local or numeric state semantics.

#### Scenario: A caller uses an installed generator
- **WHEN** an approved local source generates observations on demand
- **THEN** a supported finite operation uses the native source, reports actual work and needs no prepared export or invented sample count.

#### Scenario: The pipeline contains buffers
- **WHEN** a model includes declared immutable and locally retained buffers
- **THEN** enforce their respective policies, reject unsupported mutations and preserve inference isolation and explicit continuation.

#### Scenario: Standalone callers use different work units
- **WHEN** existing sample, episode and interactive callers fit and reload compatible numeric state
- **THEN** they SHALL retain their public entry points and report the actual work in their own units. Each supported evaluator SHALL run independently without an external scheduler, federation package or update-delta contract.
