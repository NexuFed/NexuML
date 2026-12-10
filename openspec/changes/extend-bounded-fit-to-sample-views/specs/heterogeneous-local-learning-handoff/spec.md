## ADDED Requirements

### Requirement: Bounded supervised fits consume authorized split-relative samples
A trusted local recipe SHALL accept an exact numeric base and ordered sample selection scoped to one versioned training split. Fit SHALL keep its learning semantics, reset optimizer and scheduler, honor an epoch limit with optional step cap or a supported exact step budget, and report eligible examples, actual visits, optimizer updates, stop reason and result identity.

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
