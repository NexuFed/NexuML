## Why

A policy can match recorded actions yet fail with live cameras. A developer needs to scrub a single SO-101 episode and see exactly what the robot measured, what it was told to do and what each camera saw.

## What Changes

- Add `nexuml visualize ROOT --episode ID` and optional `--output FILE.rrd` for standard LeRobot and Lance.
- Resolve a trusted robot description and animate measured joints on the camera timeline. Keep useful views for ordinary external datasets.
- Document desktop and cluster workflows using upstream Rerun.

## Capabilities

### New Capabilities

- `robotics-episode-replay` — Offline inspection of an individual episode with optional articulated geometry.

### Modified Capabilities

None.

## Impact

First priority, independent of policy success. Extend the CLI and optional public library, with SO-101 assets and fixtures in NexuLibrary. Leave collection, training, Viser, policy playback and ROS unchanged.
