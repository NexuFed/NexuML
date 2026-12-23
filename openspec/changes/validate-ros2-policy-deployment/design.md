# Design

## Context

The reference path is `src/nexuml/interaction/playback.py` and its compiled policy contract. The active episodic work covers reading MCAP. This change tests actual communication, timing and command processing behind those recordings.

## Goals / Non-Goals

**Goals** — Verify the deployment process against one simulated SO-101 using a real ROS 2 graph, beginning with joint control and then camera input.

**Non-goals** — Physical launch, serial devices, ROS training transport, a second inference stack, a custom controller or Foxglove backend.

## Decisions

1. **Keep the policy portable.** Provide a separate opt-in simulation deployment entry point, proposed as `nexuml deploy PACKAGE --scenario-file RECIPE --simulation`. Reuse package validation, observation preprocessing, recurrent state and chunk execution. Audit physical scaling, offsets, clipping and binary or continuous jaw handling currently owned by Isaac. Share one declarative transform where necessary and verify it against native processed targets. Reject missing transforms.
2. **Use stock infrastructure.** NexuLibrary owns the SO-101 scene and launch recipe. Isaac Sim publishes clock, raw simulated joints and camera streams via the [ROS bridge](https://docs.isaacsim.omniverse.nvidia.com/latest/ros2_tutorials/robot_control/tutorial_ros2_manipulation.html). Use [ros2_control topic hardware](https://control.ros.org/jazzy/doc/topic_based_hardware_interfaces/doc/index.html) with the matching JointState interface and position controller. Separate simulator state and command topics from controller outputs. One joint state broadcaster and robot_state_publisher own the public states and robot TF. Avoid duplicate transforms.
3. **Start fail-closed.** Run in an isolated simulation-only network with no hardware routes or device mounts, a dedicated ROS domain and remappable namespace. Validate the graph and controller ownership before activation. Bind named joints, RGB encoding, camera calibration, instruction and goals from the scenario. Match QoS, frame IDs, sensor skew, observation age and control cadence to the recipe. Use simulation time for alignment and independent monotonic deadlines for pause and communication loss. On fault inhibit output, deactivate simulated control, discard pending commands and require explicit reactivation.
4. **Test two kinds of parity.** Feed identical recorded observations to both runtimes for deterministic numerical comparison. Separately compare closed-loop success, failure phase, latency percentiles, missed deadlines and tracking error on matched starts. Declare tolerances before running. Physics divergence alone cannot identify an inference error.
5. **Observe externally.** Record selected clock, joint, TF, camera, command, diagnostic and outcome topics through rosbag2 MCAP with simulation time. Retain static transforms, description and mesh resolution instructions. Use [Foxglove Bridge and offline playback](https://docs.foxglove.dev/docs/getting-started/frameworks/ros2?modality=live) over a private forwarded connection. Open recordings offline, never replay commands onto a live graph.

## Risks / Trade-offs

- ROS and Isaac Python environments conflict → isolate bridge and policy processes and verify compatibility on the actual worker.
- A stale command persists after inference stops → test simulated controller deactivation and recovery independently of publisher shutdown.

## Migration Plan

Ship as optional ROS tooling with a simulation-only example. Stopping the isolated launch restores native workflows without changing policy packages or global cluster settings.
