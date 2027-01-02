# Unify robotics imitation and world-action workflows

## Why

An operator should collect SO-101 demonstrations once, choose one training recipe, and use the same commands to resume, export, score and watch the resulting policy. The [workstation guide](https://github.com/NexuFed/NexuLibrary/blob/e5fcf597c7c244207f10dd2156427210693b7044/configs/robotics/SO101.md) already presents that interface. The recipes accept different task catalogs, sampling parameters and budgets. A fixed subset can silently limit the value of a larger collection, and a paired-only handoff cannot play stacking.

## What Changes

- Make the shared LeRobot collection, immutable train/test membership and task catalog usable by SmolVLA, LaWAM, NexuWAM and ACT. Retain each model's temporal requirements and native preprocessing.
- Standardize task selection, sampler controls, effective training budgets, intermediate checkpoints and continuation. Report the resolved settings before fitting and actual exposure afterward.
- Carry supported and locally trained tasks separately through actor export, native evaluation and Viser playback.
- Add optional synchronized telemetry and current-state supervision alongside existing future objectives. Measure data throughput and verify unchanged sampling semantics.
- Exercise the actual SO101.md commands against installed packages. Keep append, Lance conversion and visualization optional.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `physical-ai-episodic-data-backends` — shared eligibility, temporal views and reproducible sampling.
- `robotics-policy-components` — compatible model inputs and training-only spatial supervision.
- `robotics-workstation-workflows` — one walkthrough, inspectable budgets and consistent continuation.
- `portable-physical-policy-deployment` — distinguish task support from training exposure and use common physical scoring.

## Impact

One NexuML change coordinates both repositories on `rg/train-composable-nexuwam`. NexuLibrary owns recipes and SO-101 semantics. NexuML retains generic execution and artifact contracts. Preserve legacy calls, dataset readers and exports. No federation, PPO changes, new backbones, official predicate changes or long training campaign in this change.
