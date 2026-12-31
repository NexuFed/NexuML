## Why

SO-101 sometimes completes the transport motion after missing the cube. Test whether predicting spatially resolved consequences improves closed-loop control relative to action supervision alone. A new backbone and new action head in one run would confound this question.

## What Changes

- Expose pretrained backbone, optional low-rank adaptation, expert, future offsets and world targets independently in the existing paired NexuWAM scenario.
- Learn from executed interactions including misses without imitating failed commands. Retain the action-only deployment path.
- Compare W0–W7 on ika-cluster after the visual-grounding campaign finishes.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `robotics-policy-components` adds interchangeable expert and auxiliary supervision contracts.
- `physical-ai-experience-creation` adds aligned simulation labels and dynamics-only inputs.
- `robotics-workstation-workflows` adds a reproducible comparative study.

## Impact

NexuML tracks the change. Implement compositions in NexuLibrary on `rg/train-composable-nexuwam`. Reuse ordinary NexuML components, trainer and export. Leave FL, cluster orchestration, hardware and upstream video-generator training outside this change.
