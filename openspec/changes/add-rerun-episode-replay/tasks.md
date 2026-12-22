# Tasks

## 1. Prove the smallest integration

- [ ] 1.1 Record an upstream capability matrix using one nonzero episode in both formats. Check selection, extra signals, URDF extension and portable save before choosing the logging path.
- [ ] 1.2 Create CPU fixtures with known joint values, different raw and physical targets, distinct camera frames and a second episode. Assert ground truth independently of Rerun.

## 2. Ship offline replay

- [ ] 2.1 Add the optional dependency and lazy CLI entry. Test help, missing-extra guidance and a normal training import without Rerun, Isaac or ROS.
- [ ] 2.2 Reuse the local readers with no training transforms. Assert frame count, indices, time, image channel order and values across exports. Exercise incomplete files, invalid IDs and backward time offline.
- [ ] 2.3 Resolve installed robot metadata and explicit local URDF input. Verify named reach positions, six camera joints, reordered channels, units and missing geometry fallback.
- [ ] 2.4 Validate the companion SO-101 asset and meshes against home, asymmetric and jaw reference poses. Record joint and endpoint tolerances and observed errors.
- [ ] 2.5 Build the adaptive blueprint and direct save path. Check command plots against the fixture and verify a single recording with no intermediate RRD or custom serving process.

## 3. Prove the debugging workflow

- [ ] 3.1 Run desktop and headless export on recorded SO-101 data including a failed rollout. Inspect approach, grasp and release or first divergence at matching frames. Record time, file size and memory.
- [ ] 3.2 Open the exported file outside the dataset directory with stock desktop and loopback web serving. Confirm visible meshes and seeking. Document exact install, visualize, port forwarding and viewer commands.
- [ ] 3.3 Run reader, export, CLI and playback regressions. Confirm Viser and non-robot installations remain unchanged.
