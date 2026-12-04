"""Training-only photometric augmentation for synchronized camera observations."""

from __future__ import annotations

from typing import cast

import torch
from pydantic import Field
from tensordict import TensorDict

from nexuml.core.base_layer import PipelineLayer
from nexuml.core.components import LayerBuildContext, LayerDefinition
from nexuml.core.discovery import layer


@layer("ConsistentRGBJitter")
class ConsistentRGBJitter(LayerDefinition):
    """Apply one brightness gain per sample, shared by every camera and time offset."""

    strength: float = Field(default=0.15, ge=0, le=1)

    def build(self, context: LayerBuildContext) -> PipelineLayer:
        """Build a training-only transform for normalized CHW or TCHW inputs.

        Returns:
            The transform with one output per input.

        Raises:
            ValueError: If selected inputs are not camera tensors or outputs are ambiguous.
        """
        if (
            not context.keys_in
            or len(context.keys_in) != len(context.keys_out)
            or len(set(context.keys_out)) != len(context.keys_out)
        ):
            raise ValueError("RGB jitter requires one distinct output per input")
        for key in context.keys_in:
            shape = context.input_sizes.get(key, ())
            if len(shape) not in (3, 4) or shape[-3] != 3:
                raise ValueError(f"RGB jitter input {key!r} must have CHW or TCHW shape")
        return _ConsistentRGBJitterRuntime(self.strength, **context.runtime_kwargs())


class _ConsistentRGBJitterRuntime(PipelineLayer):
    def __init__(self, strength: float, **kwargs):
        super().__init__(**kwargs)
        self.strength = strength

    def forward(
        self, x: TensorDict | torch.Tensor, y: TensorDict | None = None
    ) -> tuple[TensorDict, TensorDict | None]:
        if not isinstance(x, TensorDict):
            raise ValueError("RGB jitter requires named camera tensors")
        keys = cast(list[str], self.keys_in)
        values = [cast(torch.Tensor, x[key]) for key in keys]
        apply = (
            self.training
            and self.check_update()
            and self.strength > 0
            and not getattr(self, "_shape_propagation_mode", False)
        )
        if apply:
            gain = 1 + self.strength * (2 * torch.rand(x.batch_size, device=values[0].device) - 1)
            augmented = []
            for value in values:
                if not value.is_floating_point():
                    raise ValueError("RGB jitter expects floating-point cameras in [0, 1]")
                shape = (*x.batch_size, *(1,) * (value.ndim - x.ndim))
                augmented.append((value * gain.to(value).reshape(shape)).clamp(0, 1))
            values = augmented
        x.update(dict(zip(self.keys_out, values, strict=True)))
        return x, y
