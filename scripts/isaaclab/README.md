# Isaac Lab

## Run scenario

In the prepared robotics environment, from the NexuML root:

```bash
.venv/bin/nexuml train --scenario-file scripts/isaaclab/cartpole.py
```

See the [Cartpole guide](../../docs/src/content/docs/how-to/isaac-cartpole.mdx) for viewing and evaluation,
or the [workstation image](../../containers/isaac/README.md) for setup.
SO-101 joint-reach and pick-and-place examples are in
[NexuLibrary](https://github.com/NexuFed/NexuLibrary) (internal):
`configs/robotics/so101_joint_reach/README.md` and
`configs/robotics/so101_pick_place/README.md`.

## Native checks

[`run.sh`](run.sh) uses the checkout's `.venv/bin/python`, or the interpreter
selected by `NEXUML_ISAAC_PYTHON`. To probe state stepping with the
[workspace lock](../../docs/src/content/docs/how-to/isaac-native-configuration.mdx#install-from-the-workspace-lock):

```bash
bash scripts/isaaclab/run.sh scripts/isaaclab/native_probe.py Isaac-Cartpole --physics newton_mjwarp
bash scripts/isaaclab/run.sh scripts/isaaclab/native_probe.py Isaac-Cartpole-Direct --physics newton_mjwarp
```

For the GPU transition checks, including final observations and resets:

```bash
PATH="$PWD/.venv/bin:$PATH" NEXUML_RUN_SIMULATOR_TESTS=1 \
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -m pytest \
  tests/core/test_isaaclab_integration.py::test_native_manager_and_direct_transition_oracle -q
```

For an independent RSL-RL baseline, use `ISAACLAB_CHECKOUT` at the matching
Lab revision. From the NexuML root, with the simulator licenses accepted:

```bash
export NEXUML_PYTHON="$PWD/.venv/bin/python"
test "$(git -C "$ISAACLAB_CHECKOUT" rev-parse HEAD)" = 70ab24fec3eabf51222817db0cdb5a4e7133bd7e
out=$(mktemp -d)
(
  cd "$out"
  for task in Isaac-Cartpole Isaac-Reach-Franka; do
    ACCEPT_EULA=Y OMNI_KIT_ACCEPT_EULA=YES OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
      "$NEXUML_PYTHON" "$ISAACLAB_CHECKOUT/scripts/reinforcement_learning/train.py" \
      --rl_library rsl_rl --task "$task" --num_envs 8 --max_iterations 2 \
      --device cuda:0 --seed 0 --visualizer none --logger tensorboard \
      physics=isaacsim_physx agent.num_steps_per_env=16 \
      agent.algorithm.num_learning_epochs=1 agent.algorithm.num_mini_batches=2 \
      agent.clip_actions=1.0 env.observations.policy.enable_corruption=false \
      env.compute_final_obs=true
  done
)
```

## ROS 2 software-in-the-loop

In a prepared Isaac container with an isolated ROS domain and no physical endpoints:

```bash
ROS_DOMAIN_ID=79 bash scripts/isaaclab/run_ros2_sil.sh /tmp/nexuml-sil-new
```

The recorder writes `episodes.json` after four simulated episodes and the timeout-hold check.
For the mixed-objective comparison, copy it into a fresh output directory and use one GPU:

```bash
out=$(mktemp -d /tmp/nexuml-sil-fit-XXXXXX)
cp /tmp/nexuml-sil-new/episodes.json "$out/ros2.json"
runner=scripts/isaaclab/sil_arm_fit.py
.venv/bin/python "$runner" "$out" prepare
for lane in isaac mujoco; do
  .venv/bin/python "$runner" "$out" record --lane "$lane"
  .venv/bin/python "$runner" "$out" fit --lane "$lane"
done
.venv/bin/python "$runner" "$out" fit --lane isaac --client-index 1
.venv/bin/python "$runner" "$out" combine
for actor in "$out"/candidates/*.pt; do
  candidate=${actor##*/}
  for lane in isaac mujoco; do
    .venv/bin/python "$runner" "$out" evaluate --lane "$lane" --candidate "${candidate%.pt}"
  done
done
```
