"""Single-learner TD3 with bounded, checkpointed CPU replay."""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, cast

from pydantic import Field
from tensordict.nn import TensorDictModule, TensorDictModuleBase, TensorDictSequential
from torch import nn

from nexuml.core.components import RLAlgorithmBuildContext
from nexuml.core.discovery import rl_algorithm

from ._replay import ReplayLearner, ReplayRuntime

if TYPE_CHECKING:
    from torchrl.objectives import TD3Loss


@rl_algorithm("TD3")
class TD3(ReplayLearner):
    """Train the deployed bounded mode; exploration noise belongs only to collection."""

    policy_delay: int = Field(default=2, gt=0)
    exploration_sigma: float = Field(default=0.1, ge=0)
    policy_noise: float = Field(default=0.2, ge=0)
    noise_clip: float = Field(default=0.5, ge=0)

    def build(self, context: RLAlgorithmBuildContext) -> nn.Module:
        critic, keys, adapter = self.critic(context)
        action = keys[-1]
        actor = _Mode(context.policy, keys[:-1], action)
        objectives = import_module("torchrl.objectives")
        bounds = import_module("torchrl.data").Bounded(low=adapter.low, high=adapter.high)
        loss = objectives.TD3Loss(
            # TorchRL accepts keyed TensorDictModuleBase actors; keep checkpoint paths intact.
            cast(TensorDictModule, actor),
            critic,
            action_spec=bounds,
            policy_noise=self.policy_noise,
            noise_clip=self.noise_clip,
        )
        noise = import_module("torchrl.modules").AdditiveGaussianModule(
            spec=bounds,
            sigma_init=self.exploration_sigma,
            sigma_end=self.exploration_sigma,
            action_key=action,
        )
        return _TD3(self, TensorDictSequential(actor, noise), loss, keys)


class _Mode(TensorDictModuleBase):
    def __init__(self, policy, keys, action):
        super().__init__()
        self.policy = policy
        # TD3Loss selects actor inputs before passing the same batch to Q.
        self.in_keys, self.out_keys = keys, [action]

    def forward(self, tensors):
        return tensors.update(self.policy(tensors.select(*self.policy.contract.observations)))


class _TD3(ReplayRuntime):
    definition: TD3
    loss: TD3Loss

    def optimize(self, batch, module, optimizers, metrics):
        actor, critic = optimizers
        critic.zero_grad()
        value, _ = self.loss.value_loss(batch)
        module.manual_backward(value)
        critic.step()
        metrics["loss_qvalue"] = value.detach()
        if (int(self.updates) + 1) % self.definition.policy_delay == 0:
            actor.zero_grad()
            objective, _ = self.loss.actor_loss(batch)
            module.manual_backward(objective)
            actor.step()
            self.targets.step()
            metrics["loss_actor"] = objective.detach()
