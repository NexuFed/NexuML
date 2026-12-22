## Why

Additional checkpoints and robots need independent evidence for access, timing, physical meaning and control. Their hardware and asset requirements should not delay the SO-101 framework work.

## What Changes

- Qualify LeWAM and Cosmo separately. Integrate native FLUX 3 Action and Cosmos 3 Edge with verified inputs, processors and adaptation.
- Complete AlohaMini and Franka manipulation and verify G1 locomotion, motion tracking and manipulation on their own controller contracts.
- Compare specialists with centralized transfer across SO-101, AlohaMini and Franka. Preserve prior failures and distinguish local execution, forecast quality and learned control.

## Capabilities

### New Capabilities

- `robotics-native-model-qualification` — verify native adaptation, continuation, export and independent evaluation per model.
- `robotics-simulated-embodiments` — validate robot-specific tasks, controllers and centralized transfer.

### Modified Capabilities

None. Build on the public interfaces retained in [the SO-101 refactor](../archive/2026-12-22-refactor-composable-robotics-scenarios/design.md). Use its existing scenario and training paths.

## Impact

Keep new research code, bindings, recipes and assets in NexuLibrary. Check NexuML and tutorial compatibility without adding private dependencies to public wheels. No federation, hardware deployment or replacement training stack. Start from the stabilized contracts and reuse existing partial work.
