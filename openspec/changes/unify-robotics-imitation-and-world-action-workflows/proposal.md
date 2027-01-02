# Unify robotics imitation and world-action workflows

## Why

An operator should collect SO-101 demonstrations once, choose one training recipe, and use the same commands to resume, export, score and watch the resulting policy. The [workstation guide](https://github.com/NexuFed/NexuLibrary/blob/093d4bbede81e08a38293f2a465e949c2a4a211c/configs/robotics/SO101.md) already presents that interface. The unified recipes now cover much of that path. The next question is whether a deployed policy improves through interaction beyond what continued imitation achieves. Previous SO-101 trials showed closure without lift, inconclusive recovery, forecasts below persistence and a failed native Flow-SDE ratio check. A successful export alone answers none of these questions.

## What Changes

- Make the shared LeRobot collection, immutable train/test membership and task catalog usable by SmolVLA, LaWAM, NexuWAM and ACT. Retain each model's temporal requirements and native preprocessing.
- Standardize task selection, sampler controls, effective training budgets, intermediate checkpoints and continuation. Report the resolved settings before fitting and actual exposure afterward.
- Carry supported and locally trained tasks separately through actor export, native evaluation and Viser playback.
- Add optional synchronized telemetry and current-state supervision alongside existing future objectives. Measure data throughput and verify unchanged sampling semantics.
- Exercise the actual SO101.md commands against installed packages. Keep append, Lance conversion and visualization optional.

- Extend the same walkthrough with optional post-training from an immutable parent. Compare RoboEval-inspired advantage-weighted regression (AWR) and Flow-SDE PPO on actual Isaac interactions against supervised controls.
- Add seeded reactive expert collection, episode-aware TorchRL sampling, version decay, portable reward sources, V and action-chunk Q heads and optional candidate ranking.
- Test NexuWAM joint optimization of backbone LoRA, temporal context, action expert, world predictor and both critics with independently controlled gradients. Measure what each contributes.

## Capabilities

### New Capabilities

- `robotics-policy-post-training` — reusable interaction, learning, evaluation and restart contracts for compatible actors.

### Modified Capabilities

- `physical-ai-episodic-data-backends` — shared eligibility, temporal views and reproducible sampling.
- `robotics-policy-components` — compatible model inputs and training-only spatial supervision.
- `robotics-workstation-workflows` — one walkthrough, inspectable budgets and consistent continuation.
- `portable-physical-policy-deployment` — distinguish task support from training exposure and use common physical scoring.

## Impact

One NexuML change coordinates both repositories on `rg/train-composable-nexuwam`. NexuLibrary owns recipes and SO-101 semantics. NexuML retains generic execution and artifact contracts. Preserve legacy calls, dataset readers and exports. Finish the open walkthrough work and run bounded, matched development experiments before [broader Isaac benchmarks](../benchmark-isaac-manipulation-learning/proposal.md), then MuJoCo. Reuse [earlier Flow-SDE work](../improve-so101-grasp-and-recovery/tasks.md) and its evidence. Exclude federation, physical actuation, imagined rollouts, new backbones, automatic inference tuning, changes to official predicates and reserved confirmation runs.
