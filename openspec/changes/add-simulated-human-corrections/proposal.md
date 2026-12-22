## Why

A competent policy can still reach states absent from expert data. We need to learn from operator corrections and distinguish gains in autonomous performance from operator assistance.

## What Changes

- Support repeated pause, recovery, correction and return to policy during simulated collection.
- Derive training views for repeated DAgger rounds and a separate HIL-SERL-style reward experiment.
- Measure intervention effort and preserve independent evaluation cohorts.

## Capabilities

### New Capabilities

- `robotics-human-interventions` — Repeated human intervention, feedback and selective learning from simulated episodes.

### Modified Capabilities

None.

## Impact

Detail [episodic workflows](../archive/2026-12-22-add-episodic-physical-ai-learning-workflows/tasks.md) §11.1. Extend collection, curation and local training recipes. Schedule after the initial simulated transfer baseline. Future fleet evaluation can reuse the resulting local views. No physical commands or federation changes.
