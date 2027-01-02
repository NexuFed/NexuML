# Spec Delta

## ADDED Requirements

### Requirement: Lance conversion reuses finalized LeRobot media
`nexuml export-dataset` SHALL accept a finalized local LeRobot export with NexuML episodic metadata, or an unambiguously selected verified native collection part, as a read-only source for a new `lerobot_lance` output. Conversion SHALL preserve encoded video bytes, episode and split membership, timebase, physical fields, validity, and lineage. It SHALL use the supported LeRobot-compatible Lance layout.

#### Scenario: An operator needs both storage profiles
- **WHEN** an operator selects a finalized native export or verified part and a fresh Lance destination
- **THEN** conversion completes without Isaac, raw HDF5, or video encoding
- **AND** supported readers reopen equivalent samples and temporal windows and the Lance output records the verified source identity.

#### Scenario: Conversion cannot publish a valid output
- **WHEN** the input is incomplete, altered, lacks required metadata, ambiguously names a multi-part collection, or the destination already exists
- **THEN** conversion fails clearly, leaves the source and any previous output intact, and publishes no partial output
- **AND** retrying from the same verified source to a fresh destination requires no capture or re-encoding.

### Requirement: Bounded sequential HDF5 export
Sequential export of aligned HDF5 recordings SHALL use bounded, ordered reads through the existing export workflow. The selected storage backend and read batch size SHALL preserve row order, temporal boundaries, data validation, and all declared fields and metadata.

#### Scenario: One recording is exported to both profiles
- **WHEN** the same selected HDF5 episodes are exported with different supported read batch sizes
- **THEN** the outputs reopen with equivalent frame counts, instructions, splits, actions, timestamps, validity masks, and RGB within the established codec tolerance
- **AND** the qualification report compares wall time, read and encoding time, peak memory, and peak staging bytes on identical inputs.

#### Scenario: Invalid data occurs within a read block
- **WHEN** a selected block contains an invalid field or its source changes during export
- **THEN** the export reports the failure and leaves no finalized partial dataset.

### Requirement: Early rejection of incompatible episode schemas
An SO-101 collection targeting one LeRobot or LeRobot-compatible Lance dataset SHALL check declared task and producer schemas before starting the simulator or writing raw recordings. Offline export SHALL check selected recording schemas before encoding frames. The workflow SHALL identify incompatible tasks and fields and require an explicit compatible selection.

#### Scenario: The request mixes paired trays with tabletop tasks
- **WHEN** a collection targets one dataset with paired-tray and tabletop recordings that use different camera shapes and gripper mappings
- **THEN** it fails before scene startup or recording, identifies the incompatible groups and contract differences, and explains how to select compatible exports
- **AND** it does not omit, relabel, or silently resize a requested task.

#### Scenario: Existing recordings disagree despite a compatible declaration
- **WHEN** actual recording metadata reveals a conflict that was not known at collection preflight
- **THEN** export identifies the recording and conflict before encoding, retains the raw inputs, and publishes neither an incomplete dataset nor an append.
