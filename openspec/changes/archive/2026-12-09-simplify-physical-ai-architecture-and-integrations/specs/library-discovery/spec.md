## ADDED Requirements

### Requirement: Optional storage integrations work through public data interfaces

Core SHALL discover installed robotics data and export adapters without importing private library implementation functions. The data source, dataset, loader and TensorDict interfaces SHALL remain storage-independent. Native LeRobot, LeRobot-compatible Lance and general LanceDB SHALL retain distinct format identities. Existing HDF5, MCAP and other input formats SHALL remain usable without Isaac or LeRobot when their own prerequisites are installed.

#### Scenario: An installed library reopens a native export
- **WHEN** a fresh process writes and reopens finalized `lerobot` or `lerobot_lance` data with its optional dependencies installed
- **THEN** the public export/reuse path returns the same keyed frames, shapes/dtypes, time-aligned actions, task metadata and episode partitions; a missing local shard fails locally without a Hub request.

#### Scenario: An episodic model consumes another supported source
- **WHEN** equivalent observations and actions are served through another source supporting those modalities
- **THEN** model routing does not change; windows, padding and action chunks respect episode boundaries, splits are episode-disjoint, and normalization fits training data only.

#### Scenario: Robotics dependencies are absent
- **WHEN** a base installation lists available components or uses an ordinary data backend
- **THEN** unrelated workflows work without a native robotics import and requesting an unavailable adapter identifies the missing optional installation.
