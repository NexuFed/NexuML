# Tasks

## 1. Measure the baseline

- [x] 1.1 Pin one permitted paired-tray seed panel covering both goals, tray sides, and splits, and one verified read-only HDF5 cohort. Record baseline build counts, phase timings, accepted episodes and unique families, RSS, staging bytes, and available GPU allocation timings. Verify campaign worker storage and concurrent headroom before any GPU attempt; continue offline checks if the probe fails.

## 2. Preflight schemas and preserve failures on request

- [x] 2.1 Preflight declared task and producer contracts in the SO-101 collection recipe. Run a regression for the five-task mix (`red-to-yellow`, `red-to-purple`, `region`, `red-on-blue`, `push`) on both output backends; assert zero scene builds, no raw capture directory, and an error naming the camera and gripper differences and compatible selections. Verify each compatible group reaches capture.
- [x] 2.2 Report actual schema conflicts in offline export before frames are encoded. Inject an incompatible capture and verify a source-specific error, preservation of raw recordings and the prior snapshot, and no finalized partial output.
- [x] 2.3 Add `keep_failed` to the collection and raw-export recipes and report attempt, outcome, retention, exclusion reasons and export completion per task/split as applicable. Test the default and opt-in on successful, failed, failure-only and invalid groups. Reopen LeRobot and Lance outputs and verify that a valid failed paired window supplies world targets with no positive imitation targets, test failures stay in test, and a changed retention setting is rejected on append.

## 3. Reuse fixed paired-tray scenes

- [x] 3.1 Update the NexuLibrary fixed paired IK path to group compatible attempts, carry explicit per-attempt seed/metadata and fresh controllers, and preserve logical dataset order. Exercise ordinary `nexuml collect` on matched starts: one scene build per nonempty group, equivalent reset readbacks, native outcomes, pre-action RGB/action alignment and no reset leakage.
- [x] 3.2 Flush complete episodes at bounded recorder boundaries without rebuilding the scene. Verify a native timeout followed by a successful attempt, plus a forced capture or export failure after one durable block. Reopen that block for offline export and check metadata, frame timing, native outcomes, and that failures supply no positive imitation labels.

## 4. Batch the HDF5 export path

- [x] 4.1 Implement bounded, contiguous HDF5 reads through the normal ordered export path. Extend `tests/core/test_hdf5_episodes.py` and the export checks with multiple block sizes, partial selections, clock gaps, and episode boundaries. Compare indexed samples and temporal masks against the single-item path; confirm invalid or changed recordings leave no finalized output.
- [x] 4.2 Measure per-item versus block reads on the same recorded inputs with the same encoder and output profile. Reopen results through the supported readers and verify exact numeric and metadata parity, codec-tolerant RGB, fewer file opens, and bounded peak memory and staging bytes.

## 5. Reuse native LeRobot media for Lance

- [x] 5.1 Add `nexuml export-dataset --from-lerobot PATH --backend lerobot_lance` through the existing adapter and publication path. Test native standalone export and verified collection inputs, plus rejection of ambiguous multi-part roots, incompatible options, altered or incomplete sources, and existing destinations. Inject converter failure and verify the source and published outputs stay intact and a fresh retry succeeds.
- [x] 5.2 Extend `tests/core/test_lerobot_data.py` to convert a finalized native fixture with no raw input, simulator, or video encoder. Compare MP4 blob bytes, split and lineage sidecars, outcome and eligibility masks, temporal windows, and decoded samples with the native output; check that a CPU process can independently reopen the result.
- [x] 5.3 Document compatible task groups, `--param keep_failed=true`, and the ordinary raw export, native-to-Lance conversion, and storage-bounded append commands in NexuLibrary `configs/robotics/SO101.md`. Run the documented paths on a qualified small cohort, compare two raw exports with the encode-once route, and verify append still pins prior snapshots and rejects changed parent content using `tests/core/test_collection.py`.

## 6. Verify integrated throughput and parity

- [x] 6.1 Compare the matched baseline and optimized capture-to-export workflow with repeated measurements. Report simulator time, GPU allocation, accepted unique families per wall hour, per-stage export time, RAM and staging peaks, and independent reload results. Record unsupported paths or inconclusive gains as such. Run strict OpenSpec validation and retain reproducible commands and evidence in the existing campaign report.
