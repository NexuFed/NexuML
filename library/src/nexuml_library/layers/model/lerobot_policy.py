"""Shared LeRobot recording, action-window and native policy integration."""

from __future__ import annotations

from typing import cast

import numpy as np
import torch
from tensordict import TensorDict

from nexuml.core.base_layer import PipelineLayer
from nexuml.core.components import LayerBuildContext, LayerDefinition
from nexuml_library.data.lerobot import LeRobotDataSource


class LeRobotPolicy(LayerDefinition):
    """Definition for policies fitted on native LeRobot episode windows."""

    @staticmethod
    def recording(context: LayerBuildContext) -> LeRobotDataSource:
        data = context.data
        if data is None or len(data.datasets) != 1:
            raise ValueError("Expected one LeRobot dataset with retained episode splits")
        dataset = data.datasets[0]
        if not isinstance(dataset.source, LeRobotDataSource) or dataset.split_type != "keep":
            raise ValueError("Expected one LeRobot dataset with retained episode splits")
        return dataset.source


def build_chunk_policy(context, config_cls, policy_cls, runtime_cls, options, *, task_token=None):
    """Bind the native policy to its aligned recording and normalization.

    Returns:
        The constructed training and inference runtime.

    Raises:
        ValueError: If the observations, actions or normalization are incompatible.
    """
    from lerobot.configs.types import FeatureType, NormalizationMode, PolicyFeature
    from lerobot.processor import NormalizerProcessorStep, UnnormalizerProcessorStep
    from lerobot.utils.feature_utils import dataset_to_policy_features

    source = LeRobotPolicy.recording(context)
    task_key = task_token[0] if task_token is not None else None
    observation_keys = tuple(key for key in context.keys_in if key != task_key)
    if (
        source.action_key != "action"
        or set(source.delta_timestamps) != {"action"}
        or observation_keys != source.input_keys
        or len(context.keys_out) != 2
    ):
        raise ValueError("Expected current observations, an action window, and chunk/loss outputs")
    offsets = np.asarray(source.delta_timestamps["action"])
    inputs = {}
    camera_shapes = set()
    for key in source.input_keys:
        shape = context.input_sizes.get(key, ())
        if key.startswith("observation.images.") and len(shape) == 3 and shape[0] == 3:
            kind = FeatureType.VISUAL
            camera_shapes.add(shape)
        elif key in {"observation.state", "observation.environment_state"} and len(shape) == 1:
            kind = FeatureType.STATE if key == "observation.state" else FeatureType.ENV
        else:
            raise ValueError(f"Unsupported observation {key!r} with shape {shape}")
        inputs[key] = PolicyFeature(kind, shape)
    if len(camera_shapes) > 1:
        raise ValueError("Camera views must have matching shapes")
    if task_token is not None:
        if (
            task_key not in context.keys_in
            or context.input_sizes.get(task_key) != (1,)
            or task_token[1] < 1
            or "observation.environment_state" in inputs
        ):
            raise ValueError(
                "Task conditioning requires a scalar ID and no other environment token"
            )
        inputs["observation.environment_state"] = PolicyFeature(FeatureType.ENV, (task_token[1],))

    restore = context.policy_restore_contract
    if restore is not None:
        if len(restore.actions) != 1:
            raise ValueError("Expected one declared interaction action field")
        action_shape = next(iter(restore.actions.values())).shape
        stats = {}
    else:
        dataset = source.build()
        if not np.allclose(
            offsets, np.arange(len(offsets)) / dataset.info["fps"], rtol=0, atol=1e-6
        ):
            raise ValueError("Action windows must start at zero and follow the recording rate")
        selected = (*source.input_keys, "action")
        recorded = dataset_to_policy_features(
            {key: dataset.info["features"][key] for key in selected}
        )
        for key, feature in inputs.items():
            if task_token is not None and key == "observation.environment_state":
                continue
            if feature.type != recorded[key].type or feature.shape != tuple(recorded[key].shape):
                raise ValueError(f"Input {key!r} does not match the recorded feature")
        action_shape = tuple(recorded["action"].shape)
        stats = source.normalization(dataset)
    if len(action_shape) != 1:
        raise ValueError("Expected vector actions")
    outputs = {"action": PolicyFeature(FeatureType.ACTION, action_shape)}
    config = config_cls(
        input_features=inputs,
        output_features=outputs,
        **runtime_cls.window(len(offsets)),
        n_action_steps=len(offsets),
        pretrained_backbone_weights=None,
        **options,
        device="cpu",
        push_to_hub=False,
    )
    features = {**inputs, **outputs}
    modes = {FeatureType(key): mode for key, mode in config.normalization_mapping.items()}
    normalization: dict[str, torch.Tensor] = {}
    for key, feature in features.items():
        if feature.type == FeatureType.ENV:
            continue
        shape = tuple(feature.shape)
        if feature.type == FeatureType.VISUAL:
            shape = (shape[0], 1, 1)
        names = (
            ("min", "max") if modes[feature.type] == NormalizationMode.MIN_MAX else ("mean", "std")
        )
        for name in names:
            if restore is not None:
                value = torch.zeros(shape, dtype=torch.float32)
            else:
                statistic = stats.get(key, {}).get(name)
                if (
                    statistic is None
                    or statistic.shape != shape
                    or not np.isfinite(statistic).all()
                    or (name == "std" and (statistic < 0).any())
                ):
                    raise ValueError(f"Training episodes lack valid {name} statistics for {key!r}")
                value = torch.as_tensor(statistic, dtype=torch.float32)
            normalization[f"{key}.{name}"] = value
    return runtime_cls(
        policy=policy_cls(config),
        normalizer=NormalizerProcessorStep(features=features, norm_map=modes),
        unnormalizer=UnnormalizerProcessorStep(features=features, norm_map=modes),
        normalization=normalization,
        chunk_shape=(len(offsets), *action_shape),
        **({"task_token": task_token} if task_token is not None else {}),
        **context.runtime_kwargs(),
    )


class LeRobotPolicyRuntime(PipelineLayer):
    """Own the native policy and validate aligned targets before native loss."""

    def __init__(self, *, policy, **kwargs):
        super().__init__(**kwargs)
        self.policy = policy

    @staticmethod
    def action_targets(y: TensorDict, shape: tuple[int, ...]) -> tuple[torch.Tensor, torch.Tensor]:
        actions, padding = y.get("action"), y.get("action_is_pad")
        if (
            not isinstance(actions, torch.Tensor)
            or actions.shape != shape
            or not isinstance(padding, torch.Tensor)
            or padding.shape != shape[:-1]
            or padding.dtype != torch.bool
        ):
            raise ValueError("Expected aligned action chunks and a boolean action_is_pad mask")
        return actions, padding


class ChunkPolicyRuntime(LeRobotPolicyRuntime):
    """Train and sample policies using native tensor-only processors."""

    time_axis = False

    def __init__(
        self,
        *,
        policy,
        normalizer,
        unnormalizer,
        normalization,
        chunk_shape,
        task_token=None,
        **kwargs,
    ):
        super().__init__(policy=policy, **kwargs)
        self.normalizer = normalizer
        self.unnormalizer = unnormalizer
        self.chunk_shape = chunk_shape
        self.task_token = task_token
        self.stat_buffers: dict[str, str] = {}
        for index, (key, value) in enumerate(normalization.items()):
            buffer_name = f"train_stat_{index}"
            self.register_buffer(buffer_name, value)
            self.stat_buffers[key] = buffer_name
        self._restore_normalization()

    def _restore_normalization(self):
        state = {key: self.get_buffer(name) for key, name in self.stat_buffers.items()}
        self.normalizer.load_state_dict(state)
        self.unnormalizer.load_state_dict(state)

    def _load_from_state_dict(self, *args, **kwargs):
        super()._load_from_state_dict(*args, **kwargs)
        self._restore_normalization()

    def _predict_action_chunk(self, observations):
        from lerobot.processor import TransitionKey

        observations = self._policy_observations(observations)
        processed = self.normalizer({TransitionKey.OBSERVATION: observations})
        chunk = self._sample(processed[TransitionKey.OBSERVATION])
        return self.unnormalizer({TransitionKey.ACTION: chunk})[TransitionKey.ACTION]

    def _sample(self, observations):
        return self.policy.predict_action_chunk(observations)

    def _policy_observations(self, observations):
        task_token = getattr(self, "task_token", None)
        if task_token is None:
            return observations
        key, classes = task_token
        ids = observations[key]
        if ids.dtype != torch.long:
            raise ValueError("Task IDs must be int64")
        if not torch.compiler.is_compiling() and ((ids < 0) | (ids >= classes)).any():
            raise ValueError("Task ID is outside the policy catalog")
        code = (ids == torch.arange(classes, device=ids.device)).float()
        return {
            **{name: value for name, value in observations.items() if name != key},
            "observation.environment_state": code,
        }

    def forward(
        self, x: TensorDict | torch.Tensor, y: TensorDict | None = None
    ) -> tuple[TensorDict, TensorDict | None]:
        from lerobot.processor import TransitionKey

        if not isinstance(x, TensorDict) or x.ndim != 1:
            raise ValueError("Chunk policies require one batch axis and named observation tensors")
        chunk_key, loss_key = self.keys_out
        if getattr(self, "_shape_propagation_mode", False):
            x[chunk_key] = torch.zeros((*x.batch_size, *self.chunk_shape))
            x[loss_key] = torch.zeros(x.batch_size)
            return x, y

        observations = {key: x[key] for key in cast(list[str], self.keys_in)}
        if self.time_axis:
            observations = {key: value.unsqueeze(1) for key, value in observations.items()}
        if y is None:
            x[chunk_key] = self._predict_action_chunk(observations)
            return x, None

        actions, padding = self.action_targets(y, (*x.batch_size, *self.chunk_shape))
        processed = self.normalizer(
            {
                TransitionKey.OBSERVATION: self._policy_observations(observations),
                TransitionKey.ACTION: actions,
            }
        )
        loss, _ = self.policy(
            {
                **processed[TransitionKey.OBSERVATION],
                "action": processed[TransitionKey.ACTION],
                "action_is_pad": padding,
            }
        )
        x[loss_key] = loss.expand(x.batch_size)
        return x, y
