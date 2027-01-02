"""Synchronous physical ticks with one on-policy sample per executed decision."""

from dataclasses import dataclass
from time import perf_counter

import torch
from tensordict import TensorDict

from nexuml.core.components import EnvironmentBuildContext
from nexuml.reinforcement.collector import EnvironmentFactory


@dataclass(frozen=True)
class FlowRollout:
    decisions: TensorDict
    frames: int
    seconds: float

    def numel(self):
        return self.frames

    def to(self, device):
        return FlowRollout(self.decisions.to(device), self.frames, self.seconds)


def _advantages(trajectory, *, gamma, gae_lambda):
    """GAE lambda is per physical tick; trace links are always per environment."""
    trace = trajectory[-1]["value"].new_zeros(())
    for decision in reversed(trajectory):
        length = int(decision["length"])
        rewards = decision["tick_rewards"]
        discounted = (rewards[:length] * gamma ** torch.arange(length, device=rewards.device)).sum()
        discount = gamma**length
        delta = discounted + discount * decision["next_value"] - decision["value"]
        ended = decision["terminated"] | decision["truncated"]
        trace = delta + (gamma * gae_lambda) ** length * torch.where(ended, 0.0, trace)
        decision["advantage"] = trace
        decision["return"] = trace + decision["value"]


@dataclass
class _PendingDecision:
    record: TensorDict
    actions: torch.Tensor
    rewards: list


class FlowCollector:
    def __init__(
        self,
        environment,
        training,
        learner,
        device,
        rank,
        *,
        contract,
        spectator_port=None,
    ):
        spec = training.collector
        if str(training.precision) != "32-true":
            raise ValueError("Flow PPO requires identical FP32 collection and learner precision")
        width = spec.num_envs_per_collector
        if (
            spec.backend != "direct"
            or spec.num_collectors != 1
            or not spec.sync
            or spec.policy_sync_interval_batches != 1
            or rank != 0
        ):
            raise ValueError("Flow PPO requires one synchronous direct collector")
        if training.frames_per_batch % width or training.total_frames % width:
            raise ValueError("Flow PPO frame budgets must divide evenly over environments")
        policy_device = spec.policy_device if spec.policy_device != "auto" else device
        self.device = torch.device(device)
        if torch.device(policy_device) != self.device:
            raise ValueError("Flow PPO shares the learner's policy device")
        self.storing_device = spec.storing_device
        self.policy = learner.rollout_policy
        self.learner = learner
        self.width = width
        self.seed = training.seed or 0
        self.total_frames = training.total_frames
        self.frames_per_batch = training.frames_per_batch
        # A resumed native collector starts a new reset stream. Policy and
        # optimizer randomness are separately keyed by checkpointed counters.
        reset_seed = learner.definition.reset_seed
        if reset_seed is None:
            reset_seed = self.seed
        offset = int(learner.policy_version)
        if (stop := learner.definition.reset_seed_stop) is not None:
            offset %= stop - reset_seed
        context = EnvironmentBuildContext(
            purpose="train",
            seed=reset_seed + offset,
            device=spec.env_device,
            num_envs=width,
            worker_rank=rank,
            spectator_port=spectator_port,
        )
        self.env = EnvironmentFactory(environment, context, contract=contract)()

    def __iter__(self):
        observation = self.env.reset().reshape(self.width)
        for offset in range(0, self.total_frames, self.frames_per_batch):
            frames = min(self.frames_per_batch, self.total_frames - offset)
            observation, rollout = self._collect(observation, frames)
            yield rollout

    @torch.no_grad()
    def _collect(self, observation, frames):
        started = perf_counter()
        actor = self.learner._policy[1]
        spec = self.learner.definition
        chunk = self.policy.action_chunk
        actor_fields = self.policy.contract.observations
        critic_fields = self.policy.contract.critic_observations
        prompt = chunk.replan_on_change
        (action_field,) = self.policy.contract.actions.values()
        device = self.device
        version = int(self.learner.policy_version)
        sampling_seed = spec.sampling_seed
        if sampling_seed is None:
            sampling_seed = self.seed + 2**32
        generator = torch.Generator(device=device).manual_seed(sampling_seed + version)
        trajectories = [[] for _ in range(self.width)]
        pending = [None] * self.width
        n_ticks = frames // self.width

        for tick in range(n_ticks):
            commands = []
            for worker, current in enumerate(pending):
                if current is None:
                    inputs = observation[worker : worker + 1].select(*actor_fields).to(device)
                    # Sampling must use the same camera layout as the stacked rollout.
                    inputs = inputs.contiguous()
                    critic = observation[worker : worker + 1].select(*critic_fields).to(device)
                    actions, path, old_score = actor.sample_flow(inputs, generator)
                    if tuple(actions.shape) != (1, chunk.horizon, *action_field.shape):
                        raise ValueError("Flow PPO actor returned a malformed physical chunk")
                    if tuple(old_score.shape) != (1,) or not torch.isfinite(old_score).all():
                        raise ValueError("Flow PPO actor must return one finite old likelihood")
                    value = self.learner.value(critic)
                    record = (
                        TensorDict(
                            dict(
                                actor=inputs,
                                critic=critic,
                                trajectory=path,
                                old_log_prob=old_score,
                                value=value,
                                version=torch.full((1,), version, dtype=torch.int64, device=device),
                            ),
                            batch_size=(1,),
                            device=device,
                        )[0]
                        .to(self.storing_device)
                        .clone()
                    )
                    current = pending[worker] = _PendingDecision(record, actions[0], [])
                commands.append(current.actions[len(current.rewards)])

            output = TensorDict(
                {chunk.output_key: torch.stack(commands)},
                batch_size=(self.width,),
                device=device,
            )
            applied = self.policy._decode(output, observation, deterministic=False)
            applied = applied.to(self.env.device).reshape(self.env.batch_size)
            successor = self.env.step(applied)["next"].reshape(self.width)
            terminated = successor["terminated"].reshape(-1)
            truncated = successor["truncated"].reshape(-1)
            done = terminated | truncated
            changed = (
                (observation[prompt] != successor[prompt]).reshape(self.width, -1).any(-1)
                if prompt
                else torch.zeros_like(done)
            )
            for worker, current in enumerate(pending):
                current.rewards.append(successor["reward"][worker].reshape(()).clone())
                length = len(current.rewards)
                if (
                    length == chunk.replan_stride
                    or done[worker]
                    or changed[worker]
                    or tick + 1 == n_ticks
                ):
                    final_value = (
                        torch.zeros((), device=device)
                        if terminated[worker]
                        else self.learner.value(successor[worker : worker + 1].to(device))[0]
                    )
                    record = current.record
                    rewards = torch.zeros(chunk.replan_stride, device=device)
                    rewards[:length] = torch.stack(current.rewards)
                    record.update(
                        TensorDict(
                            dict(
                                length=torch.tensor(length, device=device),
                                tick_rewards=rewards,
                                next_value=final_value,
                                terminated=terminated[worker].clone(),
                                truncated=truncated[worker].clone(),
                            ),
                            batch_size=(),
                        ).to(self.storing_device)
                    )
                    trajectories[worker].append(record)
                    pending[worker] = None
            # Use ending observations above; only then reset the environments that ended.
            if done.any():
                reset = TensorDict(
                    {"_reset": done.reshape(*self.env.batch_size, 1)},
                    batch_size=self.env.batch_size,
                )
                observation = self.env.reset(reset).reshape(self.width)
            else:
                observation = successor

        for trajectory in trajectories:
            _advantages(trajectory, gamma=spec.gamma, gae_lambda=spec.gae_lambda)
        decisions = torch.stack([item for trajectory in trajectories for item in trajectory])
        return observation, FlowRollout(decisions, frames, perf_counter() - started)

    def shutdown(self):
        self.env.close()
