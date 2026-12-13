"""Native ACT and shared LeRobot action-window validation and normalization."""

from __future__ import annotations

from copy import deepcopy
from io import BytesIO
from typing import cast

import numpy as np
import torch
from pydantic import Field
from tensordict import TensorDict

from nexuml.core.base_layer import PipelineLayer
from nexuml.core.components import LayerBuildContext, LayerDefinition
from nexuml.core.discovery import layer
from nexuml_library.data.lerobot import LeRobotDataSource
from nexuml_library.layers.model.lerobot_act_inference import _restore_act_inference


@layer("LeRobotACT")
class LeRobotACT(LayerDefinition):
    """Train ACT from scratch with the same LeRobot source used to build the data module."""

    dim_model: int = Field(default=512, gt=0, multiple_of=8)
    dim_feedforward: int = Field(default=3200, gt=0)
    n_encoder_layers: int = Field(default=4, gt=0)
    n_vae_encoder_layers: int = Field(default=4, gt=0)

    def build(self, context: LayerBuildContext) -> PipelineLayer:
        """Assemble native ACT and its train-only normalization.

        Returns:
            A layer emitting action chunks without targets and native loss with targets.
        """
        from lerobot.policies.act.configuration_act import ACTConfig
        from lerobot.policies.act.modeling_act import ACTPolicy

        return _build_chunk_policy(
            context,
            ACTConfig,
            ACTPolicy,
            _LeRobotACTRuntime,
            self.model_dump(),
        )


def _build_chunk_policy(context, config_cls, policy_cls, runtime_cls, options):
    from lerobot.configs.types import FeatureType, NormalizationMode, PolicyFeature
    from lerobot.processor import NormalizerProcessorStep, UnnormalizerProcessorStep
    from lerobot.utils.feature_utils import dataset_to_policy_features

    data = context.data
    if data is None or len(data.datasets) != 1:
        raise ValueError("Expected one LeRobot dataset with retained episode splits")
    dataset_spec = data.datasets[0]
    source = dataset_spec.source
    if not isinstance(source, LeRobotDataSource) or dataset_spec.split_type != "keep":
        raise ValueError("Expected one LeRobot dataset with retained episode splits")
    if (
        source.action_key != "action"
        or set(source.delta_timestamps) != {"action"}
        or tuple(context.keys_in) != source.input_keys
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
            if feature.type != recorded[key].type or feature.shape != tuple(recorded[key].shape):
                raise ValueError(f"Input {key!r} does not match the recorded feature")
        action_shape = tuple(recorded["action"].shape)
        stats = dataset.train_stats()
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
        **context.runtime_kwargs(),
    )


class _ChunkRuntime(PipelineLayer):
    time_axis = False

    def __init__(self, *, policy, normalizer, unnormalizer, normalization, chunk_shape, **kwargs):
        super().__init__(**kwargs)
        self.policy = policy
        self.normalizer = normalizer
        self.unnormalizer = unnormalizer
        self.chunk_shape = chunk_shape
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

        processed = self.normalizer({TransitionKey.OBSERVATION: observations})
        chunk = self._sample(processed[TransitionKey.OBSERVATION])
        return self.unnormalizer({TransitionKey.ACTION: chunk})[TransitionKey.ACTION]

    def _sample(self, observations):
        return self.policy.predict_action_chunk(observations)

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

        actions, padding = y.get("action"), y.get("action_is_pad")
        expected = (*x.batch_size, *self.chunk_shape)
        if (
            not isinstance(actions, torch.Tensor)
            or actions.shape != expected
            or not isinstance(padding, torch.Tensor)
            or padding.shape != expected[:-1]
            or padding.dtype != torch.bool
        ):
            raise ValueError("Expected aligned action chunks and a boolean action_is_pad mask")
        processed = self.normalizer(
            {TransitionKey.OBSERVATION: observations, TransitionKey.ACTION: actions}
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


class _LeRobotACTRuntime(_ChunkRuntime):
    @staticmethod
    def window(horizon):
        return {"chunk_size": horizon}

    def __reduce_package__(self, exporter):
        # Capture the native action path, without LeRobot's training-time pickle hooks.
        path = _ACTActionPath(deepcopy(self))
        keys = cast(list[str], self.keys_in)
        batch = torch.export.Dim("envs", min=1)
        example = {key: torch.zeros(2, *self.input_sizes[key], device="cpu") for key in keys}
        with torch.no_grad():
            program = torch.export.export(
                path, (example,), dynamic_shapes=({key: {0: batch} for key in keys},)
            )
        buffer = BytesIO()
        torch.export.save(program, buffer)
        resource = f"nexuml_act_export._{exporter.get_unique_id()}"
        exporter.save_binary(resource, "action.pt2", buffer.getvalue())
        return _restore_act_inference, (resource, self.input_sizes, keys, self.keys_out)


class _ACTActionPath(torch.nn.Module):
    def __init__(self, layer: _LeRobotACTRuntime):
        super().__init__()
        self.layer = layer

    def forward(self, observations):
        return self.layer._predict_action_chunk(observations)
