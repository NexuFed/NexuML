## MODIFIED Requirements

### Requirement: V1 Private read-only construction is an early feasibility gate

Viser SHALL remain supported for private, read-only native training and separately selected playback. Prefer public native construction and shutdown when qualified; otherwise retain the smallest verified instance-local adapter using native scene rendering. Vendor edits, process-global monkeypatches and a second renderer SHALL NOT be used. Unqualified viewer startup SHALL fail closed without disabling independently supported headless jobs.

#### Scenario: Native construction relies on global server reassignment
- **WHEN** a proposed native path cannot bind privately before listening, honor the selected port, deny simulation mutation or release its owned resources
- **THEN** it cannot replace the verified adapter. If no safe path exists, fail the viewer request with the precise limitation; headless success does not count as Viser qualification.
