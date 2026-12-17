## ADDED Requirements

### Requirement: Weighted temporal views preserve complete episode boundaries
An offline view SHALL select authorized complete episodes before deriving temporal windows and training-only normalization. It SHALL preserve task, temporal index, padding mask and split semantics. Task probabilities SHALL refer to a declared unit (episode or eligible window), independent of optimizer-step limits.

#### Scenario: Unequal trajectory lengths
- **WHEN** an approved seeded sampler requests the same task weights first by episode and then by window
- **THEN** each run uses its declared denominator, samples no zero-weight task, never crosses episode boundaries and reports eligible and consumed counts separately.

#### Scenario: Data or requested mass is invalid
- **WHEN** selection crosses a held-out trajectory, permits no positive mass, or a positive-weight task cannot meet its declared replacement/shortfall policy
- **THEN** reject or report the explicitly permitted shortfall without silently substituting examples from other tasks or splits.

### Requirement: Offline receipts distinguish numerical scope from transport
The fit SHALL identify its base, processor, trainable names, frozen-state checks and realized per-task work. It SHALL preserve the full numeric return contract; a caller selecting trainable names alone SHALL NOT be promised a compressed update.

#### Scenario: A visual adapter is trained
- **WHEN** one exact optimizer-step budget finishes on weighted demonstrations
- **THEN** the returned state reloads, declared frozen tensors are unchanged, and inference on a held-out task runs without another optimizer update.

#### Scenario: Behavior cloning stops before the requested windows are exhausted
- **WHEN** an authorized demonstration view requests windows without replacement and reaches its optimizer-step cap
- **THEN** the learner SHALL distinguish the scheduled windows from actual consumption and completed steps. It SHALL preserve the frozen base and support independent reload without starting a simulator during training.
