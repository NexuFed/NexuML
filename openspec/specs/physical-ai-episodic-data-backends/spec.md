# physical-ai-episodic-data-backends Specification

## Purpose

Support episode-aware storage, dataset export and temporal sampling while preserving existing workflows for independent samples and non-robotics time series.

## Requirements

### Requirement: Optional episodic contracts preserve general ML
NexuML SHALL extend DataSpec, NexuDataset/SuperDataset, existing source/loader discovery and export contracts with optional episode, stream and temporal feature capabilities, without requiring robotics semantics for independent samples or existing industrial time series. Feature schemas SHALL support arbitrary named numeric, text, video and auxiliary features through explicit typed mappings; non-tensor fields SHALL be processed or retained as metadata rather than coerced silently.

#### Scenario: An HDF5 recording is exported to a selected format
- **WHEN** a dataset recipe maps HDF5 fields and declares episodes, splits and optional embodiment metadata, and the operator selects `lerobot` or `lerobot_lance` with `nexuml export-dataset`
- **THEN** the ordinary dataset reader and selected writer produce one complete output without importing or starting Isaac. Episode identity, timestamps, features, declared embodiment and split membership survive the conversion.
- **AND** HDF5 remains a usable data source without exporting it first.

#### Scenario: Optional episodic contracts preserve general ML is exercised
- **WHEN** An existing WebDataset image-classification scenario and a non-robot time-series scenario are run alongside a robotics dataset
- **THEN** their original data, split, training and export behavior remain compatible, and no Isaac or LeRobot dependency is imported for unrelated workflows.

### Requirement: Native LeRobot read and write interoperability
The existing LeRobotDataSource SHALL retain local frame-level compatibility and add episode-preserving temporal access via maintained LeRobot APIs. The registered lerobot export backend SHALL create finalized standard LeRobot v3 Parquet/video/metadata datasets readable by unmodified upstream LeRobot, with explicit version, FPS, video encoding, feature units and metadata. No proprietary replacement for standard files SHALL be required.

#### Scenario: Native LeRobot read and write interoperability is exercised
- **WHEN** A new Isaac episode set is exported and reopened using both NexuML and upstream LeRobot
- **THEN** episode/frame counts, task text, sampled camera frames within codec tolerances, joint/action values, timestamps and split identities match declared source semantics.

### Requirement: General Lance storage and LeRobot profile
The registered lance backend SHALL support native general-purpose Lance reading/writing and a documented LeRobot-compatible episodic profile. Where upstream LeRobot Lance support is read-only, robotics export SHALL use its maintained converter from finalized LeRobot rather than falsely claiming native LeRobot Lance recording/editing. Any sidecar/manifest SHALL be versioned and nonintrusive.

#### Scenario: General Lance storage and LeRobot profile is exercised
- **WHEN** A tabular or tensor dataset and the same SO-101 dataset are exported to Lance
- **THEN** NexuML reads both, the robotics profile opens with the supported upstream reader, and frame/action/window parity with standard LeRobot is verified; unsupported operations fail explicitly.

### Requirement: Temporal windows preserve boundaries
Feature-specific timestamp offsets or horizons SHALL permit current/history observations, action chunks, future observation targets and recorded transitions without duplicating frames. Episode/stream boundaries, masks, pad policy, termination/truncation, validity and split identity SHALL remain explicit; no window crosses an episode or leaks held-out statistics.

#### Scenario: Temporal windows preserve boundaries is exercised
- **WHEN** ACT and a world-action model request different windows from the same dataset near an episode boundary
- **THEN** their respective windows and masks are correct and no target originates from another episode.

### Requirement: Metadata, identity and data-quality validation
Dataset validation SHALL detect mismatched schema, units/joint order, timestamps/rates, stale/missing sensor frames, invalid bounds, duplicate or incomplete episodes; configurable alignment/resampling SHALL report exclusions and validity. Immutable content/version identity, source lineage, task/embodiment, calibration, outcomes, interventions and policy revisions SHALL be retained; normalization uses training split only.

#### Scenario: Metadata, identity and data-quality validation is exercised
- **WHEN** An augmented episode shares a source with a held-out episode or an input sensor is late
- **THEN** group-aware splitting prevents leakage and timing validation rejects/quarantines invalid data with an attributable report.

### Requirement: Storage capability and throughput qualification
Existing export CLI/SDK, backend discovery, inspection and dataset loading SHALL expose the new backends without parallel robotics CLI or breaking existing config formats. Local-only operation SHALL be default; optional S3/object store and distributed reading SHALL be separately qualified, not implied. Benchmark decode, temporal sampling, write and read throughput, worker memory and GPU starvation with matched datasets.

#### Scenario: Storage capability and throughput qualification is exercised
- **WHEN** Both backends are selected through the ordinary export/loading workflow
- **THEN** a local round trip works without Hub uploads and a report records actual throughput, storage size and any unsupported remote/streaming capabilities.
