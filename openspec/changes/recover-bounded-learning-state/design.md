# Boundary checkpoint for a private learner

## Context

`training/local_fit.py` currently accepts reset only. The standalone checkpoint lifecycle can include model weights and global trainer progress; restoring it wholesale can overwrite the next assigned model and resume the wrong schedule.

## Goals / Non-Goals

Provide a process-independent private continuation at a completed fit boundary. No recovery of half an optimizer step, live simulator handle, arbitrary checkpoint code or cross-client federation decisions.

## Decisions

- Add a learner capability identifying serializable private roles and compatible names, shapes, objective, optimizer/scheduler identities and schedule units. Begin with a deterministic supervised optimizer profile. Bundle private counters, scheduler, optimizer slots, RNG/sampler progress and authorized private layers as needed; require per-learner proof for critics/replay. Do not claim physical replayability for uncheckpointable interaction. Do not resume on-policy buffers after actor import.
- The caller presents an authorized previous version plus new shared base and exact semantic contract. Validate both before modifying state. Restore private tensors by declared identity and import shared tensors from the **new** handoff, never the older checkpoint. Full restart of an experiment remains a separate API. Missing/incompatible private state denies continuation instead of silently resetting.
- Write a verified private successor separately under site-controlled storage, using the existing checkpoint serializer where compatible and non-executable data formats at trust boundaries. Complete output atomically, retaining the previous committed state; promotion/discard is explicit and idempotent under the caller's authority. A crash leaves at least the last committed version. No NexuFL messages, network uploads or automatic decisions in NexuML.

## Risks / Trade-offs

- A new base plus stale optimizer moments changes optimization → document that as deliberate per-learner semantics, and compare to an identically rebased warm control, not an uninterrupted central run.
- RNG, parameter indexing or scheduler drift can invalidate a plausible-looking checkpoint → test the **next update** in a fresh process, not just serialization success.

## Migration plan

Default remains reset. Enable continuation only for profiles with a complete restart test; withdrawing a profile leaves private state locally retained and reports incompatibility rather than deleting it.
