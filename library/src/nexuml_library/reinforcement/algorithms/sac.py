"""Soft actor-critic with a learned entropy temperature."""

from importlib import import_module

import torch
from pydantic import Field
from tensordict.nn import InteractionType
from torch import nn

from nexuml.core.components import RLAlgorithmBuildContext
from nexuml.core.discovery import rl_algorithm

from .ppo import _ActorParameters
from .td3 import ReplayLearner, ReplayRuntime


@rl_algorithm("SAC")
class SAC(ReplayLearner):
    """Train the deployed bounded Gaussian with twin target critics."""

    alpha_lr: float = Field(default=3e-4, gt=0)

    def build(self, context: RLAlgorithmBuildContext) -> nn.Module:
        critic, keys = self.critic(context)
        adapter = context.policy.action_adapter
        actor = import_module("torchrl.modules").ProbabilisticActor(
            _ActorParameters(
                context.policy,
                list(context.contract.observations),
                list(adapter.parameter_keys.values()),
            ),
            in_keys=adapter.parameter_keys,
            out_keys=[adapter.action_key],
            distribution_class=adapter.distribution_class,
            distribution_kwargs=adapter.distribution_kwargs,
            default_interaction_type=InteractionType.RANDOM,
        )
        loss = import_module("torchrl.objectives").SACLoss(
            actor, critic, target_entropy=-float(adapter.low.numel())
        )
        # Materialize the lazy entropy buffer before strict checkpoint restoration.
        _ = loss.target_entropy
        return _SAC(self, actor, loss, keys)


class _SAC(ReplayRuntime):
    def configure_optimizers(self):
        return [
            *super().configure_optimizers(),
            torch.optim.Adam([self.loss.log_alpha], lr=self.definition.alpha_lr),
        ]

    def optimize(self, batch, module, optimizers, metrics):
        for optimizer in optimizers:
            optimizer.zero_grad()
        losses = self.loss(batch)
        module.manual_backward(losses["loss_actor"] + losses["loss_qvalue"] + losses["loss_alpha"])
        for optimizer in optimizers:
            optimizer.step()
        self.targets.step()
        metrics.update(losses.detach().to_dict())
