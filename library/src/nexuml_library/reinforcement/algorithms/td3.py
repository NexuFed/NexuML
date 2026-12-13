"""Single-learner TD3 with bounded, checkpointed CPU replay."""

from importlib import import_module
from math import prod

import torch
from pydantic import Field
from tensordict.nn import TensorDictModule, TensorDictModuleBase, TensorDictSequential
from torch import nn

from nexuml.core.components import RLAlgorithmBuildContext, RLAlgorithmDefinition
from nexuml.core.discovery import rl_algorithm
from nexuml_library.action_adapters.adapters import GaussianActionAdapter


class ReplayLearner(RLAlgorithmDefinition):
    """Direct collection and bounded replay shared by twin-Q learners."""

    requires_single_learner = True
    capacity: int = Field(default=100_000, gt=0)
    warmup_frames: int = Field(default=1024, ge=0)
    batch_size: int = Field(default=256, gt=0)
    updates_per_batch: int = Field(default=1, gt=0)
    actor_lr: float = Field(default=3e-4, gt=0)
    critic_lr: float = Field(default=3e-4, gt=0)
    gamma: float = Field(default=0.99, gt=0, le=1)
    tau: float = Field(default=0.005, gt=0, le=1)

    def critic(self, context: RLAlgorithmBuildContext):
        policy, contract = context
        config = policy.pipeline.resolved_config
        spec = config.policy
        if (
            contract.groups
            or len(contract.actions) != 1
            or not isinstance(spec.action_adapter, GaussianActionAdapter)
            or spec.batch_mode == "preserve"
            or policy.stateful
        ):
            raise ValueError("Replay requires one independent bounded Gaussian policy")
        training = config.training
        if training.collector.backend != "direct":
            raise ValueError("Replay requires direct collection with one learner")
        if (
            self.capacity < max(self.batch_size, training.frames_per_batch)
            or self.warmup_frames % training.frames_per_batch
        ):
            raise ValueError(
                "Replay must fit a minibatch and warmup_frames must span whole batches"
            )
        adapter = policy.action_adapter
        action = adapter.action_key
        fields = {**contract.observations, **contract.critic_observations}
        keys = [*fields, action]
        width = sum(prod(field.shape) for field in (*fields.values(), contract.actions[action]))
        critic = TensorDictModule(_QValue(width), in_keys=keys, out_keys=["state_action_value"])
        return critic, keys


@rl_algorithm("TD3")
class TD3(ReplayLearner):
    """Train the deployed bounded mode; exploration noise belongs only to collection."""

    policy_delay: int = Field(default=2, gt=0)
    exploration_sigma: float = Field(default=0.1, ge=0)
    policy_noise: float = Field(default=0.2, ge=0)
    noise_clip: float = Field(default=0.5, ge=0)

    def build(self, context: RLAlgorithmBuildContext) -> nn.Module:
        critic, keys = self.critic(context)
        adapter = context.policy.action_adapter
        action = keys[-1]
        actor = _Mode(context.policy, keys[:-1], action)
        objectives = import_module("torchrl.objectives")
        loss = objectives.TD3Loss(
            actor,
            critic,
            bounds=(adapter.low, adapter.high),
            policy_noise=self.policy_noise,
            noise_clip=self.noise_clip,
        )
        bounds = import_module("torchrl.data").Bounded(low=adapter.low, high=adapter.high)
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


class _QValue(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(width, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 1)
        )

    def forward(self, *inputs):
        return self.net(torch.cat([value.float().reshape(len(value), -1) for value in inputs], -1))


class ReplayRuntime(nn.Module):
    """Keep replay and target state on the learner, outside the exported actor."""

    def __init__(self, definition, actor, loss, keys):
        super().__init__()
        self.definition, self.rollout_policy, self.loss = definition, actor, loss
        loss.set_keys(action=keys[-1])
        loss.make_value_estimator(gamma=definition.gamma)
        self.targets = import_module("torchrl.objectives").SoftUpdate(loss, tau=definition.tau)
        data = import_module("torchrl.data")
        self.replay = data.ReplayBuffer(storage=data.LazyTensorStorage(definition.capacity))
        self.keys = [
            *keys,
            *(("next", key) for key in (*keys[:-1], "reward", "done", "terminated", "truncated")),
        ]
        self.register_buffer("updates", torch.zeros((), dtype=torch.long))
        self.register_buffer("collected", torch.zeros((), dtype=torch.long))

    def get_extra_state(self):
        # Only populated slots, oldest first; never serialize uninitialized capacity.
        size = len(self.replay)
        if not size:
            return None
        indices = (torch.arange(size) + self.replay.write_count - size) % self.definition.capacity
        return self.replay[indices].clone()

    def set_extra_state(self, rows):
        self.replay.empty()
        if rows is not None:
            self.replay.extend(rows.cpu())

    def configure_optimizers(self):
        return [
            torch.optim.Adam(
                self.loss.actor_network_params.parameters(), lr=self.definition.actor_lr
            ),
            torch.optim.Adam(
                self.loss.qvalue_network_params.parameters(), lr=self.definition.critic_lr
            ),
        ]

    def update(self, rollout, *, lightning_module, optimizers):
        rows = rollout.select(*self.keys).reshape(-1).detach().cpu()
        self.replay.extend(rows)
        self.collected.add_(rows.numel())
        cfg = self.definition
        metrics = {"replay_size": float(len(self.replay))}
        if int(self.collected) <= cfg.warmup_frames or len(self.replay) < cfg.batch_size:
            return metrics
        for _ in range(cfg.updates_per_batch):
            batch = self.replay.sample(cfg.batch_size).to(lightning_module.device)
            self.optimize(batch, lightning_module, optimizers, metrics)
            self.updates.add_(1)
        return metrics

    def optimize(self, batch, module, optimizers, metrics):
        raise NotImplementedError


class _TD3(ReplayRuntime):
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
