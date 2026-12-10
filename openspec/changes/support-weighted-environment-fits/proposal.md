# Bounded task-conditioned PPO — NEX-255

## Why

Direct PPO already accepts a versioned actor and whole rollout budgets. It does not yet demonstrate controlled task sampling on behalf of an external participant, particularly when episode lengths differ.

## What Changes

- Bind approved environments and compatible goals to the existing interactive fit, with declared sampling units and exact admissible transition limits.
- Import the new actor before collection, isolate local critic/optimizer and discard stale on-policy experience.
- Produce per-task realized counts and run trainer-independent evaluation in fresh environments.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `reinforcement-learning-training`: define task-aware bounded collection and accounting without changing algorithm-owned transition sampling.

## Impact

Extends `training/local_fit.py`, `training/reinforcement.py` and the existing evaluation boundary. Reuses the bounded lifecycle and precedes NexuFL `federate-environment-workloads`. No federation controller, batch-level PPO rewrite or nested Ray deployment.
