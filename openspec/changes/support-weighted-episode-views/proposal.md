# Weighted local episode views — NEX-255

## Why

Complete approved episode bindings exist, but a bounded fit needs to realize assigned task proportions without splitting trajectories or recomputing preprocessing from held-out data.

## What Changes

- Resolve a permitted whole-episode selection before deriving windows; sample over a declared task unit, with explicit replacement and shortfall rules.
- Return fit counts by unit and validate shared/frozen tensor roles. Keep raw demonstrations and episode selections within local authority.
- Reuse independent policy evaluation with untouched training state.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `heterogeneous-local-learning-handoff`: add weighted offline views and their attributable numerical receipts.

## Impact

Follows `extend-bounded-fit-to-sample-views`; extends existing LeRobot and bounded fit seams. Pairs with NexuLibrary `qualify-multitask-so101-reference` and NexuFL `federate-episode-workloads`. The numerical result may still be full state; wire-level reduction belongs to NexuFL.
