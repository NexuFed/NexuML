# Recover private bounded-learning state — NEX-255

## Why

Reset-only fits cannot recover a site's learning trajectory after a worker restart. A standalone checkpoint that overwrites the newly assigned actor would also violate the numeric handoff.

## What Changes

- Add an opt-in, local-only continuation profile for learners that can round-trip their complete declared private state at a fit boundary.
- Stage a candidate successor separately; allow an external owner to select its accepted predecessor or successor without teaching NexuML about federation.
- Keep reset mode available. Reject incomplete, incompatible or unsupported resumes before learning.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `heterogeneous-local-learning-handoff`: distinguish the default reset path from explicit private recovery alongside an exact externally supplied shared model.

## Impact

Depends on `extend-bounded-fit-to-sample-views`; required for NexuFL `extend-site-learning-continuation` when promising durable private recovery. Uses existing checkpoint serialization where compatible, not the standalone run/finalization lifecycle. No remote storage API or optimizer upload.
