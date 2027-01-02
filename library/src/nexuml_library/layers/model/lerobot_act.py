"""Use LeRobot's native ACT objective and action chunk."""

from copy import deepcopy
from io import BytesIO
from typing import cast

import torch
from pydantic import Field

from nexuml.core.base_layer import PipelineLayer
from nexuml.core.components import LayerBuildContext
from nexuml.core.discovery import layer
from nexuml_library.layers.model.lerobot_act_inference import _restore_act_inference
from nexuml_library.layers.model.lerobot_policy import (
    ChunkPolicyRuntime,
    LeRobotPolicy,
    build_chunk_policy,
)


@layer("LeRobotACT")
class LeRobotACT(LeRobotPolicy):
    """Train ACT from scratch with the same LeRobot source as the data module."""

    dim_model: int = Field(default=512, gt=0, multiple_of=8)
    dim_feedforward: int = Field(default=3200, gt=0)
    n_encoder_layers: int = Field(default=4, gt=0)
    n_vae_encoder_layers: int = Field(default=4, gt=0)
    task_token: tuple[str, int] | None = Field(default=None, exclude_if=lambda value: value is None)

    def build(self, context: LayerBuildContext) -> PipelineLayer:
        """Return a layer emitting native loss or an action chunk."""
        from lerobot.policies.act.configuration_act import ACTConfig
        from lerobot.policies.act.modeling_act import ACTPolicy

        return build_chunk_policy(
            context,
            ACTConfig,
            ACTPolicy,
            _LeRobotACTRuntime,
            self.model_dump(exclude={"task_token"}),
            task_token=self.task_token,
        )


class _LeRobotACTRuntime(ChunkPolicyRuntime):
    @staticmethod
    def window(horizon):
        return {"chunk_size": horizon}

    def __reduce_package__(self, exporter):
        # Capture the native action path, without LeRobot's training-time pickle hooks.
        path = _ACTActionPath(deepcopy(self))
        keys = cast(list[str], self.keys_in)
        batch = torch.export.Dim("envs", min=1)
        task_token = getattr(self, "task_token", None)
        task_key = task_token[0] if task_token is not None else None
        example = {
            key: torch.zeros(
                2,
                *self.input_sizes[key],
                device="cpu",
                dtype=torch.long if key == task_key else torch.float32,
            )
            for key in keys
        }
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
