# Improve SO-101 grasping and recovery with PPO and corrective imitation

## Why

The D1 full-coverage SmolVLA actor A3 placed 13/40 yellow and 14/40 purple. Lift was the first missing milestone in 31 of 53 failures. An earlier actor kept moving toward the tray after an empty grasp in 36 failed branches. We need to separate initial grasp precision from recovery and learn which training signal improves each.

## What Changes

- Extend the existing privileged BC → PPO teacher to train on both goals with cameras disabled. Record qualified demonstrations with cameras enabled and let either IK or PPO recover from states visited by the visual student.
- Feed verified expert continuations into native SmolVLA using the existing window masks. Preserve the clean dataset and observed failed transitions.
- Fine-tune the pretrained action expert directly in Isaac Lab using Flow-SDE PPO, a frozen vision-language backbone and a privileged training-only critic. Compare online updates with and without demonstration replay.
- Start controls, correction collection, teacher learning and flow-policy development concurrently on the local PC, ika-cluster and NexuCluster. Launch each fit as soon as its own inputs are verified. Test the combination only after the independent comparisons.
- Measure spatial sensitivity, secure lifts, empty transport, autonomous retries and instruction-dependent placement under the unchanged native task.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `physical-ai-experience-creation` — Qualify goal-conditioned state teachers and collect paired recoveries.
- `robotics-policy-components` — Adapt native action experts from corrections and isolate trainable components.
- `reinforcement-learning-library` — Optimize stochastic flow trajectories at action-chunk decision boundaries.
- `robotics-workstation-workflows` — Run independent jobs on three sites and compare immutable actors.

## Impact

One change in NexuML coordinates NexuML and NexuLibrary on `rg/train-composable-nexuwam`. It follows [train-composable-nexuwam](../train-composable-nexuwam/tasks.md) §§3, 7 and 13.3. Reuse matching evidence without changing that plan's completion status. Keep private implementations, assets, run identifiers and experiment output in their existing private locations.

The deliverables are installed training, collection and evaluation paths plus development evidence. Reserved testing, new foundation models, federation, hardware operation and a new scheduling service are outside this change. See [parallel starts](tasks.md) and [experiment design](design.md).
