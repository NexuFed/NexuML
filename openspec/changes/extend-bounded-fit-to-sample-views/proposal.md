# Bounded supervised fits on assigned samples — NEX-255

## Why

The existing numeric fit accepts complete episode bindings or constrained interactive recipes. The provisional implementation also exposes federation-specific vocabulary and a special loss argument. A reusable local learner needs the same operations for standalone training and external callers.

## What Changes

- **BREAKING for the provisional bounded APIs** — remove `global_version`, `proximal_weight` and federation-specific implementation paths. Use snapshot integrity, ordinary local state and generic differentiable loss composition. Update the external adapter in the same migration.
- Expose supported local operations and settings without version or signature checks. Permit compatible externally supplied scenario libraries in the ordinary environment.
- Extend bounded local learning with an ordered sample view, exact initial state and explicit operation-relative budget.
- Evaluate a supplied snapshot on a held-out view independently of training. Preserve standalone execution and current actor/episode handoff.
- Make reset, work counts, cancellation and release observable; reject unsupported continuation or learning-affecting configuration before fitting.

## Completion scope

Simplify the shared numerical boundary in place. The three workload types use
the same public handoff with distinct work units. Preserve the standalone API
and the qualified private checkpoint contract during the refactor.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `container-image-distribution` — compatible public runtime profiles without mandatory dependency version locks or scenario-specific image layers.
- `heterogeneous-local-learning-handoff`: add bounded supervised sample selection and independent dataset snapshot evaluation.

## Impact

`src/nexuml/training/local_fit.py`, `training/lightning.py`, `data/module.py`, public training API and tests. Producer of the numerical interface for NexuFL `integrate-native-nexuml-fedavg`. No NexuFL import, distribution engine or new trainer.
