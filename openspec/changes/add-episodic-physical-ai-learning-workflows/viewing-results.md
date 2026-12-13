# Local viewing qualification

Shared checkout `.venv`, local RTX 4080 SUPER, no separate simulator
interpreter. NexuML `1882d9ed` added evaluation launch options;
`a847da01` exercised them in a browser and `772aa833` covers conflicting
Arena outputs. NexuLibrary `40fcf17` includes the explicit play camera
and the native results in `reports/robotics/so101/curriculum-controls.md`.

## Live runs

- With both `NEXUML_RUN_SYSTEM_TESTS=1` and
  `NEXUML_RUN_SIMULATOR_TESTS=1`, the prepared Chromium test
  `tests/core/test_isaaclab_integration.py::test_native_spectator_real_browser_train_replay_and_lifecycle`
  passed in 212.46 s. It checked geometry, plots, camera changes, pause
  without stopping execution, disconnect/reconnect, cancellation, failure
  finalization and listener cleanup. Headless and watched training state
  and trajectories matched exactly, as did replay trajectories.
- `train --watch PORT` and `evaluate --watch PORT` are launch options.
  The rank-zero and selection checks are in `test_training_spectator.py`.
  Only `play --viewer viser` with trusted play-purpose settings enables
  that playback viewer. Capture uses the same loopback `--watch PORT`.
- Native Arena headless versus watched: matched PhysX joint reach (0/3),
  Newton pre-grasp (0/1) and Newton front+wrist Diffusion (0/1). Each
  episode lasted 120 steps. These were parity checks, not teacher passes.
  The port was reusable after shutdown. Newton scripted capture at 166
  succeeded in both modes with small numerical and image differences.
  PhysX capture data and episode tables matched byte for byte.
- ACT and Diffusion playback ran for 32 steps headless and in Viser
  on Newton with no training data configured. `play` did not score.
  The camera package rejected combined Kit and Viser, and rejected
  generic evaluation video with an artifact-capable logger. These
  negative tests do not establish Kit display or Newton recording support.

The separate prepared-worker public CLI browser test stopped at its
storage preflight: `/tmp/ray` is overlay here, not the required local
ext4 mount. Its storage assertion was retained. No private Kit display,
WebRTC session, remote cluster or per-model parity is claimed here.
