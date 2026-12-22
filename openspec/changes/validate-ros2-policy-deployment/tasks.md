# Tasks

## 1. Prepare an isolated worker

- [ ] 1.1 Record a compatible Isaac, ROS, middleware and controller configuration. Verify native training and CLI imports still work without ROS installed.
- [ ] 1.2 Launch the simulated SO-101 with clock, cameras and topic hardware. Verify controller ownership, single TF authority and isolated endpoints. Reject physical or ambiguous configurations.
- [ ] 1.3 Check one simulated position command and measured response against native signs, offsets, joint order and jaw mode. Retain a graph and timestamp trace.

## 2. Exercise the exported policy

- [ ] 2.1 Add the opt-in deployment entry and scenario bindings. Test wrong model, missing action transform, invalid calibration and absent clock before any command.
- [ ] 2.2 Compare native and ROS inputs, raw outputs and physical commands using identical joint and camera fixtures. Test permutations, image conversion and chunk reset against predeclared tolerances.
- [ ] 2.3 Inject skew, stale frames, sensor loss, clock pause and rewind, nonfinite output and late inference. Verify command inhibition, simulated controller state, diagnostic cause and explicit restart.

## 3. Verify deployment and observation

- [ ] 3.1 Run matched native and ROS closed-loop trials for joint reach and camera manipulation. Report success counts, first divergence, tracking error, latency percentiles and missed deadlines without hiding policy failures.
- [ ] 3.2 Capture MCAP and inspect the same attempt live and offline in Foxglove. Confirm static frames, robot geometry, cameras, commands and outcome remain aligned.
- [ ] 3.3 Document exact isolated launch, private forwarding, recording and shutdown commands. Verify clean teardown and an unchanged native playback run. List remaining hardware questions outside this change.
