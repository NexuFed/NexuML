"""PPO over the sampled conditional transition of a hybrid ODE/SDE flow."""

import math
from time import perf_counter

import torch
from pydantic import Field, model_validator
from torch import nn

from nexuml.core.components import RLAlgorithmBuildContext, RLAlgorithmDefinition
from nexuml.core.compiler import compile_context_from_interaction, compile_pipeline
from nexuml.core.discovery import rl_algorithm
from nexuml.core.types import FactorySpec, LayerSpec, PipelineSpec
from nexuml_library.reinforcement.algorithms.ppo import _PipelineModule
from nexuml_library.reinforcement.policies import PolicyHead


def sde_transition(state, velocity, time, step_size, noise_strength):
    """πRL reverse Euler–Maruyama, with time 1=noise and 0=data.

    The schedule floors 1-t at one step to avoid the pole at t=1.
    ``step_size`` is positive; integration runs toward smaller time.

    Returns:
        The mean and standard deviation of each reverse transition.
    """
    sigma = noise_strength * (time / (1 - time).clamp_min(step_size)).sqrt()
    # t never reaches zero at a transition's start.
    drift = velocity + sigma.square() / (2 * time) * (state + (1 - time) * velocity)
    return state - step_size * drift, sigma * math.sqrt(step_size)


def transition_log_prob(successor, mean, scale):
    """Sum the conditional normal density over all latent coordinates.

    Returns:
        One float64 log likelihood per trajectory sample.
    """
    whitened = (successor.double() - mean.double()) / scale.double()
    terms = -0.5 * (whitened.square() + math.log(2 * math.pi)) - scale.double().log()
    return terms.flatten(start_dim=1).sum(dim=-1)


def clipped_flow_loss(log_prob, old_log_prob, advantage, epsilon):
    """Apply PPO clipping to the selected conditional transition.

    Returns:
        The mean loss to minimize and the unclipped ratios for diagnostics.
    """
    ratio = (log_prob - old_log_prob).exp()
    clipped = ratio.clamp(1 - epsilon, 1 + epsilon)
    return -torch.minimum(ratio * advantage, clipped * advantage).mean(), ratio


@rl_algorithm("FlowSDEPPO")
class FlowSDEPPO(RLAlgorithmDefinition):
    """A single compiled actor layer with sample_flow and flow_log_prob methods.

    Collection and the learner share the actor. Each rollout cut ends every
    pending decision before an update, so queued actions cannot cross versions.
    """

    requires_single_learner = True
    supports_action_chunks = True
    actor_stage: str = "model"
    reset_seed: int | None = Field(default=None, ge=0)
    reset_seed_stop: int | None = Field(default=None, gt=0)
    sampling_seed: int | None = Field(default=None, ge=0)
    critic: PipelineSpec | None = None
    clip_epsilon: float = Field(default=0.15, gt=0, lt=1)
    gamma: float = Field(default=0.99, gt=0, le=1)
    gae_lambda: float = Field(default=0.95, ge=0, le=1)
    actor_lr: float = Field(default=3e-6, gt=0)
    critic_lr: float = Field(default=1e-4, gt=0)
    update_epochs: int = Field(default=2, gt=0)
    minibatch_size: int = Field(default=1, gt=0)
    max_grad_norm: float = Field(default=0.5, gt=0)
    ratio_atol: float = Field(default=0.005, gt=0, lt=0.1)
    replay: FactorySpec | None = None
    replay_weight: float = Field(default=0, ge=0)

    @model_validator(mode="after")
    def validate_sources(self):
        if self.reset_seed_stop is not None and (
            self.reset_seed is None or self.reset_seed_stop <= self.reset_seed
        ):
            raise ValueError("Flow PPO reset seed range must be nonempty")
        if (self.replay is not None) != (self.replay_weight > 0):
            raise ValueError("Flow PPO replay requires both a source and a positive weight")
        return self

    def build(self, context: RLAlgorithmBuildContext):
        policy, contract = context
        chunk = policy.action_chunk
        if chunk is None or chunk.blend_prefix is not None or policy.processor is not None:
            raise ValueError("Flow PPO requires an unblended action chunk and stateless inputs")
        stage = policy.pipeline.stages[self.actor_stage]
        (actor,) = stage.values()
        if not all(
            callable(getattr(actor, name, None)) for name in ("sample_flow", "flow_log_prob")
        ):
            raise TypeError("Flow PPO actor must supply sample_flow and flow_log_prob")
        fields = contract.critic_observations
        if not fields:
            raise ValueError("Flow PPO requires separate critic observation fields")
        value_contract = contract.model_copy(
            update={"observations": fields, "critic_observations": {}}
        )
        critic_spec = self.critic or PipelineSpec(
            stages={
                "value": [
                    LayerSpec(
                        component=PolicyHead(), keys_in=list(fields), keys_out=["state_value"]
                    )
                ]
            }
        )
        pipeline = compile_pipeline(
            critic_spec,
            context=compile_context_from_interaction(value_contract),
            resolved_config=policy.pipeline.resolved_config,
        )
        critic = _PipelineModule(pipeline, list(fields), ["state_value"])
        return _FlowRuntime(self, policy, actor, critic)


class _FlowRuntime(nn.Module):
    def __init__(self, definition, policy, actor, critic):
        super().__init__()
        self.definition = definition
        # The Lightning policy owns the actor and its checkpoint keys.
        self._policy = (policy, actor)
        reduced = [
            (name, p)
            for name, p in actor.named_parameters()
            if p.requires_grad and p.dtype == torch.bfloat16
        ]
        self._master_names = tuple(name for name, _ in reduced)
        # Only the learner owns the FP32 masters; rollout and inference keep the live actor.
        self.actor_masters = nn.ParameterList(
            nn.Parameter(p.detach().float(), requires_grad=False) for _, p in reduced
        )
        self._mixed_actor_optimizer = None
        self.critic = critic
        self.replay = None
        self.register_buffer("policy_version", torch.zeros((), dtype=torch.int64))
        self.register_buffer("updates", torch.zeros((), dtype=torch.int64))

    @property
    def rollout_policy(self):
        return self._policy[0]

    def _actor_optimizer_parameters(self):
        actor = {name: p for name, p in self._policy[1].named_parameters() if p.requires_grad}
        allowed = (torch.float32, torch.bfloat16)
        if not actor or any(p.dtype not in allowed for p in actor.values()):
            raise ValueError(
                "Flow PPO requires trainable FP32 or BF16 actor parameters with FP32 masters"
            )
        bf16_names = tuple(name for name, p in actor.items() if p.dtype == torch.bfloat16)
        if bf16_names != self._master_names:
            raise ValueError(
                "Flow PPO trainable BF16 parameters changed after learner construction"
            )
        masters = dict(zip(self._master_names, self.actor_masters, strict=True))
        shadows = [(actor[name], master) for name, master in masters.items()]
        for live, master in shadows:
            if (
                master.dtype != torch.float32
                or master.shape != live.shape
                or master.device != live.device
                or not torch.equal(live.detach(), master.detach().to(live.dtype))
            ):
                raise ValueError("Flow PPO FP32 masters are out of sync with the live actor")
        return [masters.get(name, p) for name, p in actor.items()], shadows

    def configure_optimizers(self):
        actor_params, shadows = self._actor_optimizer_parameters()
        actor = torch.optim.Adam(actor_params, lr=self.definition.actor_lr)
        if shadows:
            self._mixed_actor_optimizer = actor
        return [actor, torch.optim.Adam(self.critic.parameters(), lr=self.definition.critic_lr)]

    def value(self, observation):
        fields = self.rollout_policy.contract.critic_observations
        return self.critic(observation.select(*fields).clone(False))["state_value"].reshape(-1)

    def build_collector(self, environment, training, policy, device, rank, **kwargs):
        from ._flow_collection import FlowCollector

        if policy is not self.rollout_policy:
            raise ValueError("Flow PPO collection requires the live learner policy")
        return FlowCollector(environment, training, self, device, rank, **kwargs)

    def update(self, rollout, *, lightning_module, optimizers):
        started = perf_counter()
        spec = self.definition
        _, actor = self._policy
        batch = rollout.decisions
        if not (batch["version"] == self.policy_version).all():
            raise ValueError("Stale Flow PPO rollout policy version")
        shadows = []
        if self.actor_masters:
            expected, shadows = self._actor_optimizer_parameters()
            optimizer = getattr(optimizers[0], "optimizer", optimizers[0])
            params = optimizer.param_groups[0]["params"]
            if (
                optimizer is not self._mixed_actor_optimizer
                or len(params) != len(expected)
                or any(
                    current is not master for current, master in zip(params, expected, strict=True)
                )
            ):
                raise ValueError("Stale Flow PPO actor optimizer parameters")
            if getattr(lightning_module.training_spec, "precision", "32-true") not in (
                "32-true",
                32,
                "bf16-mixed",
            ):
                raise ValueError("Flow PPO BF16 actor masters require unscaled gradients")
        seed = lightning_module.training_spec.seed or 0
        generator = torch.Generator(device=batch.device).manual_seed(
            seed + int(self.policy_version)
        )
        indices = torch.arange(batch.numel(), device=batch.device)
        # Compare likelihoods before any minibatch changes the policy.
        initial_error = batch["old_log_prob"].new_zeros(())
        for rows in indices.split(spec.minibatch_size):
            sample = batch[rows]
            with torch.no_grad():
                score = actor.flow_log_prob(sample["actor"], sample["trajectory"])
                ratio = (score - sample["old_log_prob"]).exp()
                initial_error = torch.maximum(initial_error, (ratio - 1).abs().max())
                if not torch.allclose(ratio, torch.ones_like(ratio), atol=spec.ratio_atol, rtol=0):
                    raise ValueError(f"Flow PPO initial ratio mismatch: {(ratio - 1).abs().max()}")

        advantage = batch["advantage"]
        if len(advantage) > 1:
            advantage = (advantage - advantage.mean()) / advantage.std(unbiased=False).clamp_min(
                1e-8
            )
        metrics = {}
        count = 0
        for _ in range(spec.update_epochs):
            permutation = torch.randperm(len(indices), device=batch.device, generator=generator)
            for rows in permutation.split(spec.minibatch_size):
                sample = batch[rows]
                score = actor.flow_log_prob(sample["actor"], sample["trajectory"])
                objective, ratio = clipped_flow_loss(
                    score,
                    sample["old_log_prob"],
                    advantage[rows],
                    spec.clip_epsilon,
                )
                value_loss = (self.value(sample["critic"]) - sample["return"]).square().mean()
                loss = objective + 0.5 * value_loss
                logged = {
                    "loss_objective": objective,
                    "loss_critic": value_loss,
                    "clip_fraction": ((ratio - 1).abs() > spec.clip_epsilon).float().mean(),
                    "ratio": ratio.mean(),
                }
                if spec.replay is not None:
                    replay_started = perf_counter()
                    if self.replay is None:
                        self.replay = spec.replay.build()
                    replay_loss, valid = self.replay.loss(actor, step=int(self.updates), seed=seed)
                    loss = loss + spec.replay_weight * replay_loss
                    logged["replay_loss"] = replay_loss
                    logged["replay_seconds"] = value_loss.new_tensor(
                        perf_counter() - replay_started
                    )
                    logged["replay_valid_scalars"] = value_loss.new_tensor(valid)
                    logged["replay_weight"] = value_loss.new_tensor(spec.replay_weight)
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite Flow PPO loss")
                for optimizer in optimizers:
                    optimizer.zero_grad()
                for live, _ in shadows:
                    live.grad = None
                lightning_module.manual_backward(loss)
                for live, master in shadows:
                    if live.grad is not None:
                        master.grad = live.grad.detach().float()
                for optimizer in optimizers:
                    norm = nn.utils.clip_grad_norm_(
                        optimizer.param_groups[0]["params"],
                        spec.max_grad_norm,
                        error_if_nonfinite=True,
                    )
                    logged[
                        "actor_grad_norm" if optimizer is optimizers[0] else "critic_grad_norm"
                    ] = norm
                for optimizer in optimizers:
                    optimizer.step()
                # Synchronize before the next likelihood; sub-BF16 updates stay in the master.
                with torch.no_grad():
                    for live, master in shadows:
                        if master.grad is not None:
                            live.copy_(master.to(dtype=live.dtype))
                self.updates.add_(1)
                count += 1
                for key, value in logged.items():
                    metrics[key] = metrics.get(key, 0) + value.detach()
        self.policy_version.add_(1)
        result = {key: value / count for key, value in metrics.items()}
        if spec.replay is not None:
            result["replay_valid_scalars"] = metrics["replay_valid_scalars"]
            result["replay_seconds"] = metrics["replay_seconds"]
        result.update(
            reward=batch["tick_rewards"].sum() / rollout.numel(),
            initial_ratio_max_error=initial_error,
            chunk_length=batch["length"].float().mean(),
            terminated=batch["terminated"].float().sum(),
            truncated=batch["truncated"].float().sum(),
            collection_frames_per_second=rollout.numel() / max(rollout.seconds, 1e-8),
            update_seconds=perf_counter() - started,
        )
        prompt = self.rollout_policy.action_chunk.replan_on_change
        if prompt and (
            count := getattr(self.rollout_policy.contract.observations[prompt], "num_values", None)
        ):
            instructions = batch["actor", prompt].reshape(-1)
            for index in range(count):
                rows = instructions == index
                result[f"prompt_{index}_frames"] = batch["length"][rows].float().sum()
                result[f"prompt_{index}_terminated"] = batch["terminated"][rows].float().sum()
                result[f"prompt_{index}_truncated"] = batch["truncated"][rows].float().sum()
        if batch.device.type == "cuda":
            result["peak_cuda_memory_bytes"] = torch.cuda.max_memory_allocated(batch.device)
        return result
