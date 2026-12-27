"""Reference PPO wired from TorchRL objectives into Lightning manual optimization."""

import torch
from importlib import import_module
from typing import Any, cast
from pydantic import Field
from torch import nn
from tensordict.nn import TensorDictModuleBase

from nexuml.core.components import RLAlgorithmBuildContext, RLAlgorithmDefinition
from nexuml.core.compiler import compile_context_from_interaction, compile_pipeline
from nexuml.core.discovery import rl_algorithm
from nexuml.core.types import FactorySpec, LayerSpec, PipelineSpec
from nexuml_library.reinforcement.policies import PolicyHead


@rl_algorithm("PPO")
class PPO(RLAlgorithmDefinition):
    """PPO-specific value network and update settings, without a live environment."""

    supports_bounded_local_fit = True

    critic: PipelineSpec | None = None
    clip_epsilon: float = Field(default=0.2, gt=0, lt=1)
    gamma: float = Field(default=0.99, gt=0, le=1)
    gae_lambda: float = Field(default=0.95, ge=0, le=1)
    entropy_coef: float = Field(default=0.01, ge=0)
    actor_lr: float = Field(default=3e-4, gt=0)
    critic_lr: float = Field(default=1e-3, gt=0)
    update_epochs: int = Field(default=10, gt=0)
    minibatch_size: int = Field(default=256, gt=0)
    max_grad_norm: float = Field(default=0.5, gt=0)
    actor_scheduler: FactorySpec | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    critic_scheduler: FactorySpec | None = Field(
        default=None, exclude_if=lambda value: value is None
    )

    def validate_distributed_training(self, frames_per_batch: int, world_size: int) -> None:
        if self.minibatch_size % world_size or frames_per_batch % self.minibatch_size:
            raise ValueError(
                "Global PPO minibatch_size must divide frames_per_batch and be divisible by ranks"
            )
        if self.critic is not None and any(
            layer.component.requires_post_train_fit
            for layers in self.critic.stages.values()
            for layer in layers
        ):
            raise ValueError("DDP PPO cannot use a critic that requires a post-train fit")

    def build(self, context: RLAlgorithmBuildContext) -> nn.Module:
        policy_spec = context.policy.pipeline.resolved_config.policy
        if policy_spec is not None and (
            policy_spec.batch_mode == "preserve" or policy_spec.action_chunk is not None
        ):
            raise ValueError(
                "PPO requires independent transitions; sequence-dependent policies and action "
                "chunks need a learner that preserves rollout context"
            )
        try:
            # Keep learner-only dependencies out of portable actor manifests.
            ProbabilisticActor = import_module("torchrl.modules").ProbabilisticActor
            ClipPPOLoss = import_module("torchrl.objectives").ClipPPOLoss
            GAE = import_module("torchrl.objectives.value").GAE
            from tensordict.nn import InteractionType
        except ImportError as error:
            raise ImportError("PPO requires nexuml-library[mujoco] or nexuml[robotics]") from error

        adapter: Any = context.policy.action_adapter
        if not hasattr(adapter, "distribution_class"):
            raise ValueError("PPO requires a Gaussian or categorical action adapter")

        actor = ProbabilisticActor(
            cast(
                Any,
                _ActorParameters(
                    context.policy,
                    list(context.contract.observations),
                    list(adapter.parameter_keys.values()),
                ),
            ),
            in_keys=adapter.parameter_keys,
            out_keys=[adapter.action_key],
            distribution_class=adapter.distribution_class,
            distribution_kwargs=adapter.distribution_kwargs,
            default_interaction_type=InteractionType.RANDOM,
            return_log_prob=True,
            log_prob_key=f"{adapter.action_key}_log_prob",
        )
        actor_fields = context.contract.observations
        critic_fields = context.contract.critic_observations
        value_fields = (
            {**actor_fields, **critic_fields} if self.critic else (critic_fields or actor_fields)
        )
        value_contract = context.contract.model_copy(
            update={"observations": value_fields, "critic_observations": {}}
        )
        critic_spec = self.critic or PipelineSpec(
            stages={
                "value": [
                    LayerSpec(
                        component=PolicyHead(),
                        keys_in=list(value_fields),
                        keys_out=["state_value"],
                    )
                ]
            }
        )
        critic_pipeline = compile_pipeline(
            critic_spec,
            context=compile_context_from_interaction(value_contract),
            resolved_config=context.policy.pipeline.resolved_config,
        )
        critic = cast(
            Any,
            _PipelineModule(critic_pipeline, list(value_fields), ["state_value"]),
        )
        loss = ClipPPOLoss(
            actor,
            critic,
            clip_epsilon=self.clip_epsilon,
            entropy_coeff=self.entropy_coef,
            normalize_advantage=True,
            functional=False,
        )
        loss.set_keys(action=adapter.action_key, sample_log_prob=f"{adapter.action_key}_log_prob")
        gae = GAE(
            gamma=self.gamma, lmbda=self.gae_lambda, value_network=critic, deactivate_vmap=True
        )
        return _PPORuntime(self, actor, critic, loss, gae)


class _ActorParameters(TensorDictModuleBase):
    def __init__(self, policy, in_keys, out_keys):
        super().__init__()
        # Keep the existing checkpoint path and optimizer scope for the shared pipeline.
        self.pipeline = policy.pipeline
        self._forward_parameters = policy.forward_parameters
        self.in_keys, self.out_keys = in_keys, out_keys

    def forward(self, tensors):
        parameters = self._forward_parameters(tensors.select(*self.in_keys))
        tensors.update(parameters.select(*self.out_keys))
        return tensors


class _PipelineModule(TensorDictModuleBase):
    def __init__(self, pipeline, in_keys, out_keys):
        super().__init__()
        self.pipeline, self.in_keys, self.out_keys = pipeline, in_keys, out_keys

    def forward(self, tensors):
        inputs = tensors.select(*self.in_keys).reshape(-1).clone()
        output, _ = self.pipeline(inputs, None)
        output = output.reshape(tensors.batch_size)
        tensors.update(output.select(*self.out_keys))
        return tensors


class _PPORuntime(nn.Module):
    updates: torch.Tensor

    def __init__(self, definition, actor, critic, loss, gae):
        super().__init__()
        self.definition = definition
        self.rollout_policy = actor
        self.critic = critic
        self.loss = loss
        self.gae = gae
        self.register_buffer("updates", torch.tensor(0, dtype=torch.int64))

    def configure_optimizers(self):
        optimizers = [
            torch.optim.Adam(self.rollout_policy.parameters(), lr=self.definition.actor_lr),
            torch.optim.Adam(self.critic.parameters(), lr=self.definition.critic_lr),
        ]
        schedulers = []
        for spec, optimizer in zip(
            (self.definition.actor_scheduler, self.definition.critic_scheduler),
            optimizers,
            strict=True,
        ):
            if spec is not None:
                scheduler = spec.build(optimizer)
                if not isinstance(scheduler, torch.optim.lr_scheduler.LRScheduler) or isinstance(
                    scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau
                ):
                    raise ValueError(
                        "PPO requires a scheduler that steps without an external metric"
                    )
                schedulers.append(scheduler)
        return (optimizers, schedulers) if schedulers else optimizers

    def continuation_roles(self):
        return self.critic, ("actor", "critic")

    @staticmethod
    def validate_continuation_optimizer(optimizer, saved):
        layout = [group["params"] for group in optimizer.state_dict()["param_groups"]]
        saved_layout = [group["params"] for group in saved["param_groups"]]
        if saved_layout != layout or any(
            type(index) is not int for group in saved_layout for index in group
        ):
            raise ValueError("Private Adam parameter IDs differ from the fresh optimizer")
        parameters = {
            index: parameter
            for group, indices in zip(optimizer.param_groups, layout, strict=True)
            for index, parameter in zip(indices, group["params"], strict=True)
        }
        states = saved["state"]
        expected = {key for key, parameter in parameters.items() if parameter.requires_grad}
        if not expected or states.keys() != expected:
            raise ValueError("Missing or unknown private Adam slots")
        for key, slot in states.items():
            parameter = parameters[key]
            if (
                slot.keys() != {"step", "exp_avg", "exp_avg_sq"}
                or slot["step"].shape != torch.Size([])
                or slot["step"].item() < 1
                or any(
                    slot[name].shape != parameter.shape or slot[name].dtype != parameter.dtype
                    for name in ("exp_avg", "exp_avg_sq")
                )
            ):
                raise ValueError("Incompatible private Adam slot")

    def update(self, rollout, *, lightning_module, optimizers):
        # GAE adds fields; the actor and critic still copy inputs before running layers.
        rollout = rollout.detach().clone(False)
        with torch.no_grad():
            self.gae(rollout)
        flat = rollout.reshape(-1)
        # GAE consumed the ordered trajectory; each PPO minibatch entry is now independent.
        flat.names = ["sample"]
        world_size = lightning_module.trainer.world_size
        self.loss.normalize_advantage = world_size == 1
        metrics = {}
        count = 0
        for _ in range(self.definition.update_epochs):
            permutation = torch.randperm(flat.numel(), device=flat.device)
            for indices in permutation.split(self.definition.minibatch_size // world_size):
                minibatch = flat[indices]
                if world_size > 1:
                    advantage = minibatch["advantage"]
                    values = advantage.to(torch.float64)
                    moments = torch.stack((values.sum(), values.square().sum()))
                    torch.distributed.all_reduce(moments)
                    size = values.numel() * world_size
                    mean = moments[0] / size
                    std = ((moments[1] - moments[0] * mean) / (size - 1)).clamp_min(0).sqrt()
                    minibatch["advantage"] = (
                        (values - mean) / std.clamp_min(torch.finfo(torch.float32).resolution)
                    ).to(advantage.dtype)
                losses = self.loss(minibatch)
                loss = sum(losses[key] for key in ("loss_objective", "loss_critic", "loss_entropy"))
                for optimizer in optimizers:
                    optimizer.zero_grad()
                lightning_module.manual_backward(loss)
                for optimizer in optimizers:
                    lightning_module.clip_gradients(
                        optimizer,
                        gradient_clip_val=self.definition.max_grad_norm,
                        gradient_clip_algorithm="norm",
                    )
                    optimizer.step()
                for config in lightning_module.trainer.lr_scheduler_configs:
                    config.scheduler.step()
                self.updates.add_(1)
                count += 1
                for key in ("loss_objective", "loss_critic", "loss_entropy", "clip_fraction"):
                    metrics[key] = metrics.get(key, 0.0) + losses[key].detach()
        return {key: value / count for key, value in metrics.items()}
