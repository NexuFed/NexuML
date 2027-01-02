# Proposal

## Why

The paired-tray collector rebuilds Isaac for each attempt, and conversion reopens the raw HDF5 file for each frame and repeats encoding when both profiles are requested separately. A mixed-schema run can spend its entire capture budget before failing, and the standard imitation selection omits failed training attempts that could teach a world model what actually happened.

## What Changes

- Reuse a compatible Isaac scene across fixed paired-tray attempts. Preserve seed assignment, native success checks, failed-attempt accounting, synchronized recordings, and bounded capture storage.
- Reject incompatible task and export contracts before capture. Identify the conflicting tasks and fields and show compatible groups; never silently omit a requested task.
- Add opt-in failure retention to SO-101 collection and raw export. Preserve valid failed transitions for dynamics, keep them out of positive imitation targets, and report retention and exclusion reasons per task and split.
- Export ordered HDF5 frames in bounded contiguous reads through the existing dataset path. Keep the existing single-output export modes and let `nexuml export-dataset` derive a LeRobot-compatible Lance output directly from an already finalized native LeRobot export or verified part.
- Use larger, storage-bounded append requests in the SO-101 walkthrough. Preserve full integrity verification, immutable snapshot membership, and existing resume behavior.
- Measure capture and export separately on matched inputs, including accepted episodes, media parity, peak RAM and staging bytes, and GPU allocation time when applicable.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `physical-ai-experience-creation`: Reuse compatible capture sessions and opt into retaining failed attempts while preserving native boundaries, recoverable blocks, and training eligibility.
- `physical-ai-episodic-data-backends`: Preflight incompatible task schemas, preserve outcome and eligibility metadata, reuse finalized LeRobot media for Lance, and qualify bounded HDF5 export throughput.

## Impact

- NexuLibrary owns the fixed paired-tray recipe, reset and controller lifecycle, and SO-101 walkthrough. NexuML owns generic HDF5 reading, export and publication; its public library adapters own format-specific behavior.
- Complements [SO-101 demonstration generation](../scale-so101-demonstration-generation/proposal.md), [the manipulation curriculum](../establish-reliable-so101-manipulation-curriculum/proposal.md), and [incremental publication](../train-composable-nexuwam/design.md). Existing collection versions, camera/control contracts, and evaluation settings remain usable.
- No new dataset format, collector service, video codec, or dependency. Vectorized collection and moving randomized tray geometry are outside the first change.
