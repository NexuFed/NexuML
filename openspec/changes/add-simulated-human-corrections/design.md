# Design

## Context

NexuLibrary's `robotics/data/export.py` currently checks scheduled teacher suffixes using `takeover_tick`. Existing episode curation already separates intervention, imitation, dynamics and reward ranges. A human session can have many changes of authority and incomplete proposals.

## Goals / Non-Goals

**Goals** — Quantify autonomous improvement per minute of intervention after the simulated transfer baseline. Start with one competent native SO-101 policy on a task with reproducible errors.

**Non-goals** — Physical control, live fleet updates, a mandatory ROS process and treating a supervised model as a reward-optimizing policy.

## Decisions

1. **One authority.** Evaluate [LeRobot HIL collection](https://huggingface.co/docs/lerobot/hil_data_collection) with the locked runtime. Reuse supported devices and correction collection where possible. Bridge only missing behavior to existing collection and compiled policy execution. Pause before transfer, align the operator target to the measured pose, confirm takeover, mark recovery and correction, then pause and resume explicitly. Invalidate action chunks, blending history and late inference by control generation. Reset or rebuild policy context from fresh observations. Log gaps, resets and authority events separately from decisions.
2. **Preserve raw truth.** Represent intervention as ordered, disjoint half-open decision intervals. Read a legacy tick as one suffix. Track policy revision, proposal and teacher validity, selected action and processed target, measured successor, timestamps, termination, timeout and assistance. Keep raw episodes immutable. Use existing curation views and never fabricate missing proposals. Exclude windows spanning resets, gaps or incompatible authority from imitation. Preserve valid transitions from failures for separate objectives.
3. **Separate learning paths.** First compare fixed demonstrations against repeated human-gated DAgger. Aggregate approved recovery and correction labels from training starts only. Score frozen checkpoints on identical untouched autonomous starts. Report success, assisted completion, interventions per attempt, duration, recovery rate and improvement per human minute with zero-effort cases marked undefined.
4. **Then evaluate reward-based learning.** Start with native simulation rewards and timestamped human success or failure annotations. Keep source, version, confidence and attribution independent of success and terminal flags. Evaluate an optional camera classifier against held-out native truth, especially false positives. Compare upstream [HIL-SERL](https://huggingface.co/docs/lerobot/hilserl) compatibility with existing SAC and replay. Use demonstrations and online transitions with explicit sampling proportions. Report deviations as HIL-SERL-inspired. Preserve the independent task predicate for scoring.

## Risks / Trade-offs

- Assisted success hides regressions → score without takeover and retain all failures in denominators.
- Unavailable operator → deterministic event tests cover mechanics only. Human evidence remains open.

## Migration Plan

Keep legacy audit behavior and suffix extraction for old records. Enable repeated interventions by explicit collection configuration. Return to the frozen baseline by selecting its package and source views.
