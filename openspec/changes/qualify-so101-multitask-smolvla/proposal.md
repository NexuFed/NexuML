## Why

The existing SO-101 workflow can train, export and run SmolVLA, but successful playback alone cannot tell us whether language selects the destination. We need a reproducible supervised baseline in which the same camera images and joint state require two different actions depending on the instruction.

## What Changes

- Reproduce a published SO101-Lab supervised control alongside a NexuLibrary experiment, recording differences in assets, data, training and scoring.
- Collect paired demonstrations in a shared tabletop scene. Start with one red cube and two visible trays, then test object choice, held-out combinations and distinct manipulation skills.
- Support rectangular RGB capture and a calibrated continuous jaw option. Keep the existing SO-101 asset and binary recipes available.
- Accept compatible LeRobot Hub IDs and dataset URLs via the existing fetch workflow. Reuse local readers and extend warmup cosine scheduling to optimizer updates.
- Compare specialist and pooled SmolVLA fits using one exported policy per pooled run, with paired instructions, independent live scores and reproducible operator commands.

## Capabilities

### New Capabilities

- `so101-language-conditioned-manipulation` — Paired collection, supervised learning and independent instruction-conditioned evaluation.

### Modified Capabilities

- `physical-ai-episodic-data-backends` — Resolve compatible Hub datasets into the offline LeRobot reader.
- `library-warmup-cosine-scheduler` — Support an explicit optimizer-update interval while retaining epoch defaults.

## Impact

One change in NexuML coordinates shared training and data support with private NexuLibrary tasks, sensors and recipes. Reuse [demonstration cohort work](../scale-so101-demonstration-generation/proposal.md) where applicable. Existing offline workflows, legacy task identities and [D9](../archive/2026-12-22-add-episodic-physical-ai-learning-workflows/design.md#d9-what-counts-as-a-working-scenario) remain intact.

## Non-goals

RL, federation, hardware deployment, new robots, new foundation models, a dataset viewer and a new robotics trainer are outside this change.
