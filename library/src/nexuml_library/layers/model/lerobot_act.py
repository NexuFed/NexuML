"""Use LeRobot ACT's native masked objective in an ordinary NexuML pipeline."""

from __future__ import annotations

from typing import cast

import numpy as np
import torch
from pydantic import Field
from tensordict import TensorDict

from nexuml.core.base_layer import PipelineLayer
from nexuml.core.components import LayerBuildContext, LayerDefinition
from nexuml.core.discovery import layer
from nexuml_library.data.lerobot import LeRobotDataSource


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

        Raises:
            ValueError: If selected features, time offsets or normalization are incompatible.
        """
        from lerobot.configs.types import FeatureType
        from lerobot.policies.act.configuration_act import ACTConfig
        from lerobot.policies.act.modeling_act import ACTPolicy
        from lerobot.processor import NormalizerProcessorStep, UnnormalizerProcessorStep
        from lerobot.utils.feature_utils import dataset_to_policy_features

        data = context.data
        if data is None or len(data.datasets) != 1:
            raise ValueError("ACT requires one LeRobot dataset with retained episode splits")
        dataset_spec = data.datasets[0]
        source = dataset_spec.source
        if not isinstance(source, LeRobotDataSource) or dataset_spec.split_type != "keep":
            raise ValueError("ACT requires one LeRobot dataset with retained episode splits")
        if (
            source.action_key != "action"
            or set(source.delta_timestamps) != {"action"}
            or tuple(context.keys_in) != source.input_keys
            or len(context.keys_out) != 2
        ):
            raise ValueError(
                "ACT requires current observations, an action window, and chunk/loss outputs"
            )
        dataset = source.build()
        offsets = np.asarray(source.delta_timestamps["action"])
        if not np.allclose(
            offsets, np.arange(len(offsets)) / dataset.info["fps"], rtol=0, atol=1e-6
        ):
            raise ValueError("ACT action windows must start at zero and follow the recording rate")

        selected = (*source.input_keys, "action")
        features = dataset_to_policy_features(
            {key: dataset.info["features"][key] for key in selected}
        )
        inputs = {}
        camera_shapes = set()
        for key in source.input_keys:
            feature = features[key]
            shape = tuple(feature.shape)
            if context.input_sizes.get(key) != shape:
                raise ValueError(f"ACT input {key!r} must have recorded shape {shape}")
            if (
                feature.type == FeatureType.VISUAL
                and key.startswith("observation.images.")
                and shape[0] == 3
            ):
                camera_shapes.add(shape)
            elif (
                key not in {"observation.state", "observation.environment_state"} or len(shape) != 1
            ):
                raise ValueError(f"Unsupported ACT observation {key!r} with shape {shape}")
            inputs[key] = feature
        if len(camera_shapes) > 1:
            raise ValueError("ACT camera views must have matching shapes")
        action_shape = tuple(features["action"].shape)
        if len(action_shape) != 1:
            raise ValueError("ACT requires vector actions")
        config = ACTConfig(
            input_features=inputs,
            output_features={"action": features["action"]},
            chunk_size=len(offsets),
            n_action_steps=len(offsets),
            pretrained_backbone_weights=None,
            dim_model=self.dim_model,
            dim_feedforward=self.dim_feedforward,
            n_encoder_layers=self.n_encoder_layers,
            n_vae_encoder_layers=self.n_vae_encoder_layers,
            device="cpu",
            push_to_hub=False,
        )
        stats = dataset.train_stats()
        modes = {FeatureType(key): mode for key, mode in config.normalization_mapping.items()}
        for key, feature in features.items():
            if feature.type == FeatureType.ENV:
                continue
            shape = tuple(feature.shape)
            if feature.type == FeatureType.VISUAL:
                shape = (shape[0], 1, 1)
            for name in ("mean", "std"):
                statistic = stats.get(key, {}).get(name)
                if (
                    statistic is None
                    or statistic.shape != shape
                    or not np.isfinite(statistic).all()
                ):
                    raise ValueError(
                        f"ACT training episodes lack valid {name} statistics for {key!r}"
                    )
        return _LeRobotACTRuntime(
            policy=ACTPolicy(config),
            normalizer=NormalizerProcessorStep(features=features, norm_map=modes, stats=stats),
            unnormalizer=UnnormalizerProcessorStep(features=features, norm_map=modes, stats=stats),
            chunk_shape=(len(offsets), *action_shape),
            **context.runtime_kwargs(),
        )


class _LeRobotACTRuntime(PipelineLayer):
    def __init__(self, *, policy, normalizer, unnormalizer, chunk_shape, **kwargs):
        super().__init__(**kwargs)
        self.policy = policy
        self.normalizer = normalizer
        self.unnormalizer = unnormalizer
        self.chunk_shape = chunk_shape

    def forward(
        self, x: TensorDict | torch.Tensor, y: TensorDict | None = None
    ) -> tuple[TensorDict, TensorDict | None]:
        from lerobot.processor import TransitionKey

        if not isinstance(x, TensorDict) or x.ndim != 1:
            raise ValueError("ACT requires one batch axis and named observation tensors")
        chunk_key, loss_key = self.keys_out
        if getattr(self, "_shape_propagation_mode", False):
            x[chunk_key] = torch.zeros((*x.batch_size, *self.chunk_shape))
            x[loss_key] = torch.zeros(x.batch_size)
            return x, y

        observations = {key: x[key] for key in cast(list[str], self.keys_in)}
        if y is None:
            processed = self.normalizer({TransitionKey.OBSERVATION: observations})
            chunk = self.policy.predict_action_chunk(processed[TransitionKey.OBSERVATION])
            x[chunk_key] = self.unnormalizer({TransitionKey.ACTION: chunk})[TransitionKey.ACTION]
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
            raise ValueError("ACT requires aligned action chunks and a boolean action_is_pad mask")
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
