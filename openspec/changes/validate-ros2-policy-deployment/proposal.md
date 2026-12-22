## Why

Native policy playback bypasses message timing, controller interfaces and deployment preprocessing. We need to test the exported policy against a simulated ROS 2 arm before considering hardware.

## What Changes

- Run an existing exported policy in an optional ROS 2 process against Isaac Sim with ros2_control.
- Compare native and ROS execution, diagnose stale input and record synchronized MCAP for Foxglove.
- Make simulation the only supported command destination for this change.

## Capabilities

### New Capabilities

- `robotics-ros2-simulation` — Software-in-the-loop validation of the ROS 2 policy path.

### Modified Capabilities

None.

## Impact

Add an optional deployment entry point and companion SO-101 simulation launch configuration. Leave training, `play`, native evaluation and offline installations unchanged. Independent of HIL and the first federated study. Hardware commissioning requires a separate change.
