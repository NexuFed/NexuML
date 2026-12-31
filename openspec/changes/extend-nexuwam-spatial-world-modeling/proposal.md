## Why

SO-101 sometimes completes the transport motion after missing the cube. Test whether predicting spatially resolved consequences improves closed-loop control relative to action supervision alone. A new backbone and new action head in one run would confound this question.

## What Changes

- Expose pretrained backbone, optional low-rank adaptation, expert, future offsets and world targets independently in the existing paired NexuWAM scenario.
- Learn from executed interactions including misses without imitating failed commands. Retain the action-only deployment path.
- Verify immediately alongside the visual-grounding study in its existing worktrees. Run W0–W8 on ika-cluster in stages as storage and evidence permit.
- Isolate camera contributions, spatial resolution, relative grasp geometry and adapter training with matched controls.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `robotics-policy-components` adds interchangeable expert and auxiliary supervision contracts.
- `physical-ai-experience-creation` adds aligned simulation labels and dynamics-only inputs.
- `robotics-workstation-workflows` adds a reproducible comparative study.

## Impact

NexuML tracks the change. Implement compositions in NexuLibrary on `rg/train-composable-nexuwam`. Reuse ordinary NexuML components, trainer and export. Leave FL, cluster orchestration, hardware and upstream video-generator training outside this change.
