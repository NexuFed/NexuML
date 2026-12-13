"""Gymnasium reset/step/close behind the framework-neutral NexuML contract."""

from importlib import import_module
from typing import Any, cast

import numpy as np
import torch
from pydantic import Field
from tensordict import TensorDict

from nexuml.core.components import EnvironmentBuildContext, EnvironmentDefinition, PlaybackViewer
from nexuml.core.discovery import environment
from nexuml.core.policy import CompiledPolicy
from nexuml.core.types import InteractionContract, TensorFieldContract
from nexuml.interaction.runtime import InteractionStep


def _gym():
    try:
        import gymnasium
    except ImportError as error:
        raise ImportError(
            "Gymnasium environments require nexuml-library[mujoco] or nexuml[robotics]"
        ) from error
    return gymnasium


@environment("GymnasiumEnvironment")
class GymnasiumEnvironment(EnvironmentDefinition):
    """Gym configuration; explicit contracts allow simulator-free description."""

    env_name: str = "Pendulum-v1"
    kwargs: dict[str, Any] = Field(default_factory=dict)
    contract: InteractionContract | None = None
    image_shape: tuple[int, int, int] | None = None

    def _make(self, render_mode=None):
        gym = _gym()
        kwargs = dict(self.kwargs)
        if render_mode is not None:
            if kwargs.get("render_mode") not in (None, render_mode):
                raise ValueError("Evaluation recording requires render_mode='rgb_array'")
            kwargs["render_mode"] = render_mode
        if self.image_shape is not None:
            kwargs["render_mode"] = "rgb_array"
        try:
            return gym.make(self.env_name, **kwargs)
        except gym.error.DependencyNotInstalled as error:
            entry_point = gym.spec(self.env_name).entry_point
            if isinstance(entry_point, str) and entry_point.startswith("gymnasium.envs.mujoco."):
                raise ImportError(f"{self.env_name} requires nexuml-library[mujoco]") from error
            raise ImportError(f"Missing dependency for {self.env_name}: {error}") from error

    def describe(self) -> InteractionContract:
        if self.contract is not None:
            return self.contract
        probe = self._make()
        try:
            return self._describe_spaces(probe)
        finally:
            probe.close()

    def _describe_spaces(self, env):
        observations = (
            _observation_fields(env.observation_space)
            if self.image_shape is None
            else {
                "image": TensorFieldContract(
                    shape=self.image_shape, dtype="uint8", modality="image", low=0, high=255
                )
            }
        )
        action, semantics = _action_field(env.action_space)
        return InteractionContract(
            observations=observations, actions={"action": action}, action_space=semantics
        )

    def validate_distributed_training(self, world_size: int) -> None:
        """Each rank constructs and seeds its own Gymnasium environment."""

    def validate_training_spectator(self, *, ray_train: bool, collector_backend: str) -> None:
        """Allow the first collecting slot to publish native RGB frames."""

    def validate_evaluation_spectator(self) -> None:
        """Publish native RGB frames during scalar evaluation."""

    def validate_playback(self, viewer: PlaybackViewer) -> None:
        """Allow simulated Gymnasium environments to use their ordinary runtime.

        Raises:
            ValueError: If an interactive viewer is requested.
        """
        if viewer != "headless":
            raise ValueError("Gymnasium playback only supports headless mode")

    def build(self, context: EnvironmentBuildContext):
        if context.purpose == "play":
            self.validate_playback(context.viewer or "headless")
        return _GymnasiumRuntime(self, context)


def _observation_fields(space):
    gym = _gym()
    spaces = space.spaces if isinstance(space, gym.spaces.Dict) else {"observation": space}
    fields = {}
    for key, leaf in spaces.items():
        if isinstance(leaf, gym.spaces.Box):
            fields[key] = TensorFieldContract(
                shape=leaf.shape, dtype=leaf.dtype.name, modality="vector"
            )
        elif isinstance(leaf, gym.spaces.Discrete) and leaf.start == 0:
            fields[key] = TensorFieldContract(shape=(), dtype="int64", num_values=leaf.n)
        else:
            raise ValueError(f"Unsupported observation field {key!r}: {type(leaf).__name__}")
    return fields


def _action_field(space):
    gym = _gym()
    if isinstance(space, gym.spaces.Box):
        if not np.isfinite(space.low).all() or not np.isfinite(space.high).all():
            raise ValueError("Continuous actions require finite Gymnasium bounds")
        return TensorFieldContract(
            shape=space.shape,
            dtype=space.dtype.name,
            low=space.low.flatten().tolist(),
            high=space.high.flatten().tolist(),
        ), "continuous"
    if isinstance(space, gym.spaces.Discrete) and space.start == 0:
        return TensorFieldContract(shape=(), dtype="int64", num_values=space.n), "discrete"
    raise ValueError(f"Unsupported action field 'action': {type(space).__name__}")


def _validate_gym_spaces(declared, native):
    if declared.action_space != native.action_space:
        raise ValueError("Native Gym action space differs from the declared contract")
    for role in ("observations", "actions"):
        expected, actual = getattr(declared, role), getattr(native, role)
        if tuple(expected) != tuple(actual):
            raise ValueError(f"Native Gym {role} keys or order differ from the declared contract")
        for key, field in expected.items():
            observed = actual[key]
            for name in ("shape", "dtype", "num_values"):
                if getattr(field, name) != getattr(observed, name):
                    raise ValueError(
                        f"Native Gym {role} {key!r} {name} differs from its declaration"
                    )
            for name in ("low", "high") if role == "actions" else ():
                bound = getattr(field, name)
                if (
                    bound is not None
                    and not np.equal(
                        np.asarray(bound, dtype=observed.dtype), getattr(observed, name)
                    ).all()
                ):
                    raise ValueError(f"Native Gym action {key!r} {name} bound differs")


class _GymnasiumRuntime:
    def __init__(self, definition, context):
        self.definition, self.context = definition, context
        self.envs = []
        self._observations = [None] * context.num_envs
        self._has_success = None
        self._spectator = None
        watch = context.spectator_port is not None and context.worker_rank == 0
        try:
            contract = definition.contract
            # ponytail: synchronous vectors; use Gym's async vector API when throughput matters.
            for index in range(context.num_envs):
                render_mode = "rgb_array" if watch and index == 0 else context.render_mode
                env = (
                    definition._make(render_mode) if render_mode is not None else definition._make()
                )
                self.envs.append(env)
                observed = definition._describe_spaces(env)
                if contract is None:
                    contract = observed
                else:
                    _validate_gym_spaces(contract, observed)
            self.contract = contract.model_copy(update={"num_envs": context.num_envs})
            if watch:
                if self.envs[0].render_mode != "rgb_array":
                    raise ValueError("Viser requires native RGB-array rendering")
                # Spectator code is not part of the portable inference package.
                spectator = import_module("nexuml_library.environments._rgb_spectator")
                self._spectator = spectator.RgbSpectator(context.spectator_port)
        except BaseException:
            self.close()
            raise

    def _observation(self, env, observation):
        if self.definition.image_shape is not None:
            try:
                image = env.render()
            except ImportError as error:
                raise ImportError(
                    "Gymnasium visualization requires nexuml-library[mujoco] or nexuml[robotics]"
                ) from error
            _, height, width = self.definition.image_shape
            rows = np.linspace(0, image.shape[0] - 1, height, dtype=int)
            cols = np.linspace(0, image.shape[1] - 1, width, dtype=int)
            observation = {"image": image[rows[:, None], cols].transpose(2, 0, 1).copy()}
        elif not isinstance(observation, dict):
            observation = {"observation": observation}
        tensors = {
            key: torch.as_tensor(value, device=self.context.device)
            for key, value in observation.items()
        }
        return TensorDict(cast(Any, tensors), batch_size=[])

    def _batch(self):
        if self.context.num_envs == 1:
            return self._observations[0].clone()
        return torch.stack(self._observations)

    def reset(self, *, seed=None, mask=None):
        selected = [True] * len(self.envs) if mask is None else mask.reshape(-1).tolist()
        for index, env in enumerate(self.envs):
            if selected[index] or self._observations[index] is None:
                observation, _ = env.reset(seed=None if seed is None else seed + index)
                self._observations[index] = self._observation(env, observation)
        if self._spectator is not None:
            self._spectator.publish(self._render_first)
        return self._batch()

    def step(self, actions):
        CompiledPolicy._validate_fields(actions, self.contract.actions, "Action")
        rewards, terminated, truncated, successes = [], [], [], []
        for index, env in enumerate(self.envs):
            tensor = actions["action"] if len(self.envs) == 1 else actions["action"][index]
            action = tensor.detach().cpu().numpy()
            if self.contract.action_space == "discrete":
                action = int(action)
            observation, reward, term, trunc, info = env.step(action)
            present = "success" in info
            if self._has_success is not None and present != self._has_success:
                raise ValueError(
                    "Native task success must be supplied consistently across rows/steps"
                )
            self._has_success = present
            if present:
                success = np.asarray(info["success"])
                if (
                    success.shape != ()
                    or success.dtype.kind not in "bifu"
                    or not np.isfinite(success)
                    or success.item() not in (0, 1)
                ):
                    raise ValueError(
                        "Native task success must be a scalar boolean or finite zero/one"
                    )
                successes.append(bool(success.item()))
            self._observations[index] = self._observation(env, observation)
            rewards.append(reward)
            terminated.append(term)
            truncated.append(trunc)
        if self._spectator is not None:
            self._spectator.publish(self._render_first)
        shape = (1,) if len(self.envs) == 1 else (len(self.envs), 1)
        device = self.context.device
        return InteractionStep(
            observation=self._batch(),
            reward=torch.tensor(rewards, device=device, dtype=torch.float32).reshape(shape),
            terminated=torch.tensor(terminated, device=device, dtype=torch.bool).reshape(shape),
            truncated=torch.tensor(truncated, device=device, dtype=torch.bool).reshape(shape),
            info=(
                {
                    "task_success": torch.tensor(
                        successes, device=device, dtype=torch.bool
                    ).reshape(shape)
                }
                if self._has_success
                else None
            ),
        )

    def close(self):
        try:
            if self._spectator is not None:
                spectator, self._spectator = self._spectator, None
                spectator.close()
        finally:
            for env in self.envs:
                env.close()
            self.envs.clear()

    @property
    def render_fps(self):
        return self.envs[0].metadata.get("render_fps")

    def render_frame(self):
        if len(self.envs) != 1 or self.envs[0].render_mode != "rgb_array":
            raise ValueError("Recording requires one RGB-array evaluation environment")
        return self._render_first()

    def _render_first(self):
        try:
            return self.envs[0].render()
        except ImportError as error:
            raise ImportError(
                "Gymnasium RGB rendering requires nexuml-library[mujoco] or nexuml[robotics]"
            ) from error
