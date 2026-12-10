# Bounded supervised fits on assigned samples — NEX-255

## Why

The existing numeric fit accepts complete episode bindings or constrained interactive recipes. A coordinator cannot use that API to fit an ordinary classifier on just the authorized rows of a pinned split.

## What Changes

- Extend bounded local learning with an ordered sample view, exact initial state and explicit operation-relative budget.
- Evaluate a supplied snapshot on a held-out view independently of training. Preserve standalone execution and current actor/episode handoff.
- Make reset, work counts, cancellation and release observable; reject unsupported continuation or learning-affecting configuration before fitting.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `heterogeneous-local-learning-handoff`: add bounded supervised sample selection and independent dataset snapshot evaluation.

## Impact

`src/nexuml/training/local_fit.py`, `training/lightning.py`, `data/module.py`, public training API and tests. Producer of the numerical interface for NexuFL `integrate-native-nexuml-fedavg`. No NexuFL import, distribution engine or new trainer.
