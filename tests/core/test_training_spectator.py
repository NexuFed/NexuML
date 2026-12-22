"""Verify launch-only viewer settings and native state parity."""

import socket
import sys
from contextlib import closing
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from tensordict import TensorDict

from nexuml.core.components import EnvironmentBuildContext
from nexuml_library.environments import _rgb_spectator
from nexuml_library.environments.gymnasium import GymnasiumEnvironment


def test_isaac_launch_viewer_uses_only_rank_zero_and_never_changes_definition(monkeypatch):
    from nexuml_library.environments import _isaaclab_runtime
    from nexuml_library.scenarios.reinforcement.isaaclab import isaac_cartpole_learning_ppo

    env = isaac_cartpole_learning_ppo().interaction.environment
    selected = []

    def build(definition, context):
        assert definition is env
        viewer = _isaaclab_runtime._runtime_viser(definition.viewer, context)
        selected.append(viewer)
        return _isaaclab_runtime._viser_selected(viewer, context)

    monkeypatch.setattr(_isaaclab_runtime, "_IsaacLabRuntime", build)
    assert not env.build(EnvironmentBuildContext("train"))
    assert env.build(EnvironmentBuildContext("train", spectator_port=8081))
    assert not env.build(EnvironmentBuildContext("train", worker_rank=1, spectator_port=8081))
    assert not env.build(EnvironmentBuildContext("eval"))
    assert env.build(EnvironmentBuildContext("eval", spectator_port=8081))
    assert selected[-1].bind_address == "127.0.0.1"
    assert selected[-1].train_rank is None and not selected[-1].playback_controls
    assert env.viewer is None
    assert selected[1].port == 8081
    assert selected[1].visible_env_indices == (0,)
    assert selected[1].camera_env_index == 0
    assert selected[1].playback_controls is False


def test_rgb_viewer_bounds_work_and_closes(monkeypatch):
    times = iter((0.0, 0.02, 0.09, 0.12, 0.20))
    monkeypatch.setattr(_rgb_spectator, "monotonic", lambda: next(times))
    frames, state = [], SimpleNamespace(connected=False, closed=False)

    def server(*, host, port, verbose):
        assert host == "127.0.0.1" and not verbose
        return SimpleNamespace(
            get_port=lambda: port,
            get_clients=lambda: {0: object()} if state.connected else {},
            scene=SimpleNamespace(set_background_image=lambda image, **_: frames.append(image)),
            stop=lambda: setattr(state, "closed", True),
        )

    monkeypatch.setitem(sys.modules, "viser", SimpleNamespace(ViserServer=server))
    with socket.socket() as test:
        test.bind(("127.0.0.1", 0))
        port = test.getsockname()[1]
        with pytest.raises(OSError):
            _rgb_spectator.RgbSpectator(port)
    with closing(_rgb_spectator.RgbSpectator(port)) as spectator:
        color = iter((0, 10, 20))

        def render():
            return np.full((2, 2, 3), next(color), dtype=np.uint8)

        spectator.publish(render)
        spectator.publish(render)  # Too soon.
        spectator.publish(render)  # No clients.
        state.connected = True
        spectator.publish(render)
        spectator.publish(render)
    assert [int(frame[0, 0, 0]) for frame in frames] == [0, 10, 20]
    assert state.closed


@pytest.mark.requires_simulator
@pytest.mark.parametrize("env_name", ["CartPole-v1", "InvertedPendulum-v5"])
def test_native_rgb_spectator_does_not_change_sampled_transitions(monkeypatch, env_name):
    pytest.importorskip("gymnasium")
    if env_name == "CartPole-v1":
        pytest.importorskip("pygame")
    else:
        pytest.importorskip("mujoco")
    frames = []
    closed = []

    class Spectator:
        def __init__(self, _port):
            pass

        def publish(self, render):
            frames.append(render().copy())

        def close(self):
            closed.append(True)

    monkeypatch.setattr(_rgb_spectator, "RgbSpectator", Spectator)
    env = GymnasiumEnvironment(env_name=env_name)
    with (
        closing(env.build(EnvironmentBuildContext("train", num_envs=2))) as baseline,
        closing(
            env.build(EnvironmentBuildContext("train", num_envs=2, spectator_port=8081))
        ) as observed,
    ):
        assert all(slot.render_mode is None for slot in baseline.envs)
        assert [slot.render_mode for slot in observed.envs] == ["rgb_array", None]
        assert torch.equal(
            baseline.reset(seed=7)["observation"], observed.reset(seed=7)["observation"]
        )
        for step in range(24):
            value = (
                torch.tensor([step % 2, (step + 1) % 2])
                if env_name == "CartPole-v1"
                else torch.tensor([[0.3], [-0.3]])
            )
            action = TensorDict({"action": value}, [2])
            left, right = baseline.step(action), observed.step(action)
            assert torch.equal(left.observation["observation"], right.observation["observation"])
            for name in ("reward", "terminated", "truncated"):
                assert torch.equal(getattr(left, name), getattr(right, name))
            done = left.terminated | left.truncated
            if done.any():
                assert torch.equal(
                    baseline.reset(mask=done)["observation"],
                    observed.reset(mask=done)["observation"],
                )
    assert any(not np.array_equal(frames[0], frame) for frame in frames[1:])
    assert closed == [True]
