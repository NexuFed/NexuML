## ADDED Requirements

### Requirement: Resolve declared LeRobot Hub inputs before local reading

A scenario SHALL accept a supported Hugging Face dataset repository ID or canonical dataset URL, resolve the revision and verified cache root through existing resource preparation, and pass the result to the local LeRobot reader. Local paths and Lance SHALL remain usable offline. The reader and loader workers MUST NOT initiate downloads.

#### Scenario: Equivalent source forms
- **WHEN** the same compatible v3 dataset is selected by ID, canonical URL or its resolved local snapshot
- **THEN** the same episode selection yields equivalent task text, image views, ordered state and action fields, times, windows and padding masks without requiring Lance conversion

#### Scenario: Cache and authorization
- **WHEN** a required snapshot is missing
- **THEN** preparation identifies the missing resource and requires the existing fetch authorization before network access
- **AND** an authorized fetch records the immutable revision and selected content identity, allowing offline reuse and resume without following a changed remote head

#### Scenario: Incompatible external data
- **WHEN** the URL is unsupported, the cache is incomplete or the requested view cannot reconcile camera keys, timebase, splits, units, action ordering or jaw semantics
- **THEN** preparation identifies the mismatch before fitting and does not silently remap the data or substitute a different dataset
