"""Use LeRobot's native masked diffusion objective and DDIM sampling."""

from typing import Annotated

import torch
from pydantic import Field

from nexuml.core.base_layer import PipelineLayer
from nexuml.core.components import LayerBuildContext
from nexuml.core.discovery import layer
from nexuml_library.layers.model.lerobot_policy import (
    ChunkPolicyRuntime,
    LeRobotPolicy,
    build_chunk_policy,
)


@layer("LeRobotDiffusion")
class LeRobotDiffusion(LeRobotPolicy):
    """Single-observation diffusion policy trained from scratch."""

    down_dims: tuple[Annotated[int, Field(gt=0, multiple_of=8)], ...] = Field(
        default=(64, 128, 256), min_length=2
    )
    num_inference_steps: int = Field(default=10, ge=1, le=100)

    def build(self, context: LayerBuildContext) -> PipelineLayer:
        """Build a scratch policy using the recorded action window.

        Returns:
            Native diffusion layer with training-split normalization.

        Raises:
            ValueError: If proprioceptive state is absent.
        """
        from lerobot.policies.diffusion.configuration_diffusion import DiffusionConfig
        from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy

        if "observation.state" not in context.keys_in:
            raise ValueError("Diffusion requires observation.state")
        return build_chunk_policy(
            context, DiffusionConfig, DiffusionPolicy, _DiffusionRuntime, self.model_dump()
        )


class _DiffusionRuntime(ChunkPolicyRuntime):
    time_axis = True
    initial_noise: torch.Tensor

    @staticmethod
    def window(horizon):
        return dict(
            horizon=horizon,
            n_obs_steps=1,
            noise_scheduler_type="DDIM",
            use_group_norm=True,
            do_mask_loss_for_padding=True,
        )

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # A fixed initial sample keeps replanning independent of batch order and resets.
        noise = torch.randn(self.chunk_shape, generator=torch.Generator().manual_seed(0))
        self.register_buffer("initial_noise", noise)

    def _sample(self, observations):
        batch = len(observations["observation.state"])
        return self.policy.predict_action_chunk(
            observations, noise=self.initial_noise.expand(batch, -1, -1)
        )
