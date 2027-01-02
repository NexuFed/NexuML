from copy import deepcopy
from types import SimpleNamespace

import lightning as L
import pytest
import torch
from tensordict import TensorDict
from torch import nn

from nexuml.core.components import EnvironmentDefinition
from nexuml.core.config import ResolvedConfig
from nexuml.core.discovery import environment
from nexuml.core.pipeline import CompiledPipeline
from nexuml.core.policy import CompiledPolicy
from nexuml.core.types import (
    ActionChunkSpec,
    CollectorSpec,
    FactorySpec,
    InteractionContract,
    InteractionSpec,
    PolicyEvaluationSpec,
    PolicySpec,
    ReinforcementLearningSpec,
    ScenarioSpec,
    TensorFieldContract,
)
from nexuml.interaction.runtime import InteractionStep
from nexuml.training.reinforcement import NexuRLLightningModule
from nexuml_library.action_adapters.adapters import DirectActionAdapter
from nexuml_library.reinforcement.algorithms.ppo import PPO
from nexuml_library.reinforcement.algorithms._flow_collection import FlowCollector
from nexuml_library.reinforcement.algorithms.flow_sde import (
    FlowSDEPPO,
    _FlowRuntime,
    clipped_flow_loss,
    sde_transition,
    transition_log_prob,
)


class FixtureFlow(nn.Module):
    def __init__(self, *, mixed=False):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(0.6))
        if mixed:
            self.reduced = nn.Parameter(torch.tensor(0.6, dtype=torch.bfloat16))
            self.unused = nn.Parameter(torch.tensor(0.4, dtype=torch.bfloat16))
            self.frozen = nn.Parameter(torch.tensor(0.2, dtype=torch.bfloat16), requires_grad=False)
            self.register_buffer("normalizer", torch.tensor(1.0))

    def gain(self):
        if hasattr(self, "reduced"):
            return (self.weight + self.reduced + self.frozen) / self.normalizer
        return self.weight

    def transition(self, observation, state):
        velocity = (observation["pixel"] * self.gain()).expand_as(state)
        return sde_transition(state, velocity, torch.full_like(state, 0.75), 0.25, 0.3)

    def sample_flow(self, observation, generator):
        assert set(observation.keys()) == {"pixel", "prompt"}
        state = torch.randn((len(observation), 3), generator=generator)
        mean, scale = self.transition(observation, state)
        sampled = mean + scale * torch.randn(mean.shape, generator=generator)
        trajectory = TensorDict(
            {"state": state, "sampled": sampled},
            batch_size=observation.batch_size,
        )
        command = sampled[:, :1] + torch.arange(8).unsqueeze(0)
        return command.unsqueeze(-1), trajectory, transition_log_prob(sampled, mean, scale)

    def flow_log_prob(self, observation, trajectory):
        mean, scale = self.transition(observation, trajectory["state"])
        return transition_log_prob(trajectory["sampled"], mean, scale)


class FixtureCritic(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(1.0))

    def forward(self, observation):
        assert set(observation.keys()) == {"privileged"}
        return observation.set("state_value", self.weight * observation["privileged"])


class FixtureEnvironment:
    device = torch.device("cpu")
    batch_size = torch.Size([2])

    def __init__(self):
        self.ticks = torch.zeros(2, dtype=torch.long)
        self.resets = torch.zeros_like(self.ticks)
        self.commands = []

    def observe(self):
        return TensorDict(
            {
                "pixel": self.ticks.unsqueeze(1).float() / 4,
                "prompt": ((self.ticks >= 2) & (self.resets == 0)).long().unsqueeze(1),
                "privileged": self.ticks.unsqueeze(1).float(),
            },
            batch_size=(2,),
            device=self.device,
        )

    def reset(self, state=None):
        if state is not None:
            mask = state["_reset"].flatten()
            self.ticks[mask] = 0
            self.resets[mask] += 1
        return self.observe()

    def step(self, commands):
        self.commands.append(commands["action"].clone())
        self.ticks += 1
        terminating = self.ticks[0] == 1 and self.resets[0] == 0
        timeout = self.ticks[1] == 3 and self.resets[1] == 0
        obs = self.observe()
        obs.update(
            reward=torch.ones(2, 1),
            terminated=torch.tensor([[terminating], [False]]),
            truncated=torch.tensor([[False], [timeout]]),
        )
        return TensorDict({"next": obs}, batch_size=(2,))


class FixtureReplay:
    def loss(self, actor, *, step, seed):
        generator = torch.Generator().manual_seed(seed + step)
        target = torch.rand((), generator=generator)
        return (actor.gain() - target).square(), 2


def fixture(*, with_replay=False, mixed=False, actor_lr=3e-6):
    actor = FixtureFlow(mixed=mixed)
    policy = SimpleNamespace(
        contract=SimpleNamespace(
            actions={"action": SimpleNamespace(shape=(1,))},
            observations={"pixel": None, "prompt": None},
            critic_observations={"privileged": None},
        ),
        action_chunk=SimpleNamespace(
            horizon=8, replan_stride=8, output_key="chunk", replan_on_change="prompt"
        ),
        _decode=lambda output, _, deterministic: TensorDict(
            {"action": output["chunk"]}, batch_size=output.batch_size
        ),
    )
    replay = FactorySpec(factory=f"{__name__}:FixtureReplay") if with_replay else None
    definition = FlowSDEPPO(
        gamma=0.9,
        gae_lambda=0.5,
        actor_lr=actor_lr,
        replay=replay,
        replay_weight=0.1 if with_replay else 0,
    )
    learner = _FlowRuntime(definition, policy, actor, FixtureCritic())
    learner.register_module("test_actor", actor)
    collector = FlowCollector.__new__(FlowCollector)
    collector.policy, collector.learner = policy, learner
    collector.device = collector.storing_device = torch.device("cpu")
    collector.width, collector.seed = 2, 17
    collector.total_frames, collector.frames_per_batch = 36, 18
    collector.env = FixtureEnvironment()
    return learner, collector


def test_reverse_density_and_ppo_clipping():
    x = torch.tensor([[2.0, -1.0, 0.3]])
    v = torch.tensor([[1.0, 0.5, 0.1]], requires_grad=True)
    mu, sigma = sde_transition(x, v, torch.tensor([[0.75]]), 0.25, 0.3)
    torch.testing.assert_close(mu, x - 0.25 * (v + 0.18 * (x + 0.25 * v)))
    torch.testing.assert_close(sigma, torch.tensor([[0.15 * 3**0.5]]))
    expected = torch.distributions.Normal(mu.double(), sigma.double()).log_prob(x).sum(-1)
    score = transition_log_prob(x, mu, sigma)
    torch.testing.assert_close(score, expected)
    old = score.detach()
    loss, ratios = clipped_flow_loss(score, old, torch.ones_like(score), 0.15)
    torch.testing.assert_close(ratios, torch.ones_like(score))
    loss.backward()
    assert torch.count_nonzero(v.grad) == 3 and v.grad.isfinite().all()
    loss, weights = clipped_flow_loss(
        torch.tensor([2.0, 0.25]).log(), torch.zeros(2), torch.tensor([1.0, -1.0]), 0.2
    )
    torch.testing.assert_close(weights, torch.tensor([2.0, 0.25]))
    torch.testing.assert_close(loss, torch.tensor(-0.2))


def test_unequal_decisions_terminal_timeout_prompt_change_and_cut():
    learner, collector = fixture()
    batches = iter(collector)
    rollout = next(batches)
    records = rollout.decisions
    assert rollout.numel() == records["length"].sum() == 18
    assert records["length"].tolist() == [1, 8, 2, 1, 6]
    assert records["terminated"].tolist() == [True, False, False, False, False]
    assert records["truncated"].tolist() == [False, False, False, True, False]
    assert records["next_value"].tolist() == [0, 8, 2, 3, 6]
    assert records["tick_rewards"].sum().item() == 18
    assert records["return"][0].item() == 1
    assert records["return"][3].item() == pytest.approx(1 + 0.9 * 3)
    # Prompt boundary ends a decision without ending its episode or its GAE trace.
    assert records["return"][2].item() == pytest.approx(
        1 + 0.9 + 0.9**2 * 2 + (0.9 * 0.5) ** 2 * (1 + 0.9 * 3 - 2)
    )
    assert torch.equal(collector.env.resets, torch.tensor([1, 1]))
    assert not (collector.env.commands[2][1] == collector.env.commands[1][1] + 1).all()
    learner.policy_version.add_(1)
    following = next(batches)
    assert (following.decisions["version"] == 1).all()
    assert following.numel() == following.decisions["length"].sum() == 18
    assert len(collector.env.commands) == 18


def test_actor_camera_layout_matches_sampling_and_rollout(monkeypatch):
    learner, collector = fixture()
    camera = torch.arange(24, dtype=torch.float32).reshape(2, 2, 2, 3).movedim(-1, 1)
    assert not camera[:1].is_contiguous()
    collector.policy.contract.observations["camera"] = None
    observe = collector.env.observe
    monkeypatch.setattr(collector.env, "observe", lambda: observe().set("camera", camera))
    sample = learner.test_actor.sample_flow

    def sample_flow(inputs, generator):
        assert inputs["camera"].is_contiguous()
        return sample(inputs.exclude("camera"), generator)

    monkeypatch.setattr(learner.test_actor, "sample_flow", sample_flow)
    stored = next(iter(collector)).decisions["actor", "camera"]
    assert stored.is_contiguous()
    torch.testing.assert_close(stored, camera[torch.tensor([0, 0, 1, 1, 1])])


@pytest.mark.parametrize("with_replay", [False, True])
@pytest.mark.parametrize("mixed", [False, True])
def test_resume_controlled_update_and_reject_stale_rollout(with_replay, mixed):
    options = dict(with_replay=with_replay, mixed=mixed, actor_lr=0.02 if mixed else 3e-6)
    learner, collector = fixture(**options)
    module = SimpleNamespace(
        training_spec=SimpleNamespace(seed=17), manual_backward=lambda x: x.backward()
    )
    optimizers = learner.configure_optimizers()
    batches = iter(collector)
    first = next(batches)
    learner.update(first, lightning_module=module, optimizers=optimizers)
    state = deepcopy(learner.state_dict())
    optimizer_states = [deepcopy(optimizer.state_dict()) for optimizer in optimizers]
    with pytest.raises(ValueError, match="Stale"):
        learner.update(first, lightning_module=module, optimizers=optimizers)
    second = next(batches)
    uninterrupted = learner.update(second, lightning_module=module, optimizers=optimizers)
    resumed, _ = fixture(**options)
    resumed.load_state_dict(state)
    restored = resumed.configure_optimizers()
    for optimizer, saved in zip(restored, optimizer_states, strict=True):
        optimizer.load_state_dict(saved)
    replayed = resumed.update(second, lightning_module=module, optimizers=restored)
    del replayed["update_seconds"], uninterrupted["update_seconds"]
    if with_replay:
        del replayed["replay_seconds"], uninterrupted["replay_seconds"]
        assert replayed["replay_valid_scalars"] == 2 * len(second.decisions) * 2
    torch.testing.assert_close(replayed, uninterrupted, rtol=0, atol=0)
    torch.testing.assert_close(resumed.state_dict(), learner.state_dict(), rtol=0, atol=0)
    assert resumed.test_actor.weight != state["test_actor.weight"]
    assert resumed.critic.weight != state["critic.weight"]
    if mixed:
        assert resumed.test_actor.reduced != state["test_actor.reduced"]
        for name in ("unused", "frozen", "normalizer"):
            torch.testing.assert_close(
                getattr(resumed.test_actor, name), state[f"test_actor.{name}"], rtol=0, atol=0
            )
        masters = restored[0].param_groups[0]["params"]
        assert masters[0] is resumed.test_actor.weight
        assert (
            masters[1] is resumed.actor_masters[0] and masters[1] is not resumed.test_actor.reduced
        )
        assert all(parameter.dtype == torch.float32 for parameter in masters)
        for buffer in restored[0].state[masters[1]].values():
            assert buffer.dtype == torch.float32


def test_bf16_master_accumulates_below_actor_precision_and_rejects_stale_optimizer():
    learner, collector = fixture(mixed=True, actor_lr=2e-6)
    actor = learner.test_actor
    live_before = {name: value.clone() for name, value in actor.state_dict().items()}
    master_before = [parameter.clone() for parameter in learner.actor_masters]
    module = SimpleNamespace(
        training_spec=SimpleNamespace(seed=17), manual_backward=lambda x: x.backward()
    )
    stale = learner.configure_optimizers()
    optimizers = learner.configure_optimizers()
    torch.testing.assert_close(actor.state_dict(), live_before, rtol=0, atol=0)
    first = next(iter(collector))
    with pytest.raises(ValueError, match="Stale Flow PPO actor optimizer"):
        learner.update(first, lightning_module=module, optimizers=stale)
    assert learner.policy_version == 0 and learner.updates == 0
    report = learner.update(first, lightning_module=module, optimizers=optimizers)
    assert torch.isfinite(report["actor_grad_norm"]) and report["actor_grad_norm"] > 0
    assert learner.actor_masters[0] != master_before[0]
    assert actor.reduced == live_before["reduced"] and actor.reduced.dtype == torch.bfloat16
    assert actor.weight != live_before["weight"] and actor.weight.dtype == torch.float32
    assert learner.actor_masters[1] == master_before[1]
    assert optimizers[0].state.get(learner.actor_masters[1]) is None
    assert learner.policy_version == 1


def test_bf16_nonfinite_gradient_changes_neither_actor_nor_master():
    learner, collector = fixture(mixed=True)
    module = SimpleNamespace(
        training_spec=SimpleNamespace(seed=17), manual_backward=lambda x: x.backward()
    )
    optimizers = learner.configure_optimizers()
    learner.test_actor.reduced.register_hook(lambda grad: torch.full_like(grad, float("nan")))
    state = deepcopy(learner.state_dict())
    with pytest.raises(RuntimeError, match="non-finite"):
        learner.update(next(iter(collector)), lightning_module=module, optimizers=optimizers)
    torch.testing.assert_close(learner.state_dict(), state, rtol=0, atol=0)
    assert not optimizers[0].state and not optimizers[1].state


def test_flow_admission_rejects_unsupported_actor_precision():
    learner, _ = fixture()
    learner.test_actor.half()
    with pytest.raises(ValueError, match="FP32 or BF16 actor parameters with FP32 masters"):
        learner.configure_optimizers()


@environment("FlowChunkTestEnvironment")
class FixtureDefinition(EnvironmentDefinition):
    def describe(self):
        field = TensorFieldContract(shape=(1,), dtype="float32")
        return InteractionContract(
            observations={
                "pixel": field,
                "prompt": TensorFieldContract(shape=(1,), dtype="int64", num_values=2),
            },
            critic_observations={"privileged": field},
            actions={"action": field},
            action_space="continuous",
        )

    def build(self, context):
        simulator = FixtureEnvironment()
        contract = self.describe().model_copy(update={"num_envs": context.num_envs})

        class Runtime:
            def reset(self, *, seed=None, mask=None):
                return simulator.reset(None if mask is None else {"_reset": mask})

            def step(self, action):
                result = simulator.step(action)["next"]
                return InteractionStep(
                    result.select(*contract.observations, *contract.critic_observations),
                    result["reward"],
                    result["terminated"],
                    result["truncated"],
                )

            def close(self):
                pass

        runtime = Runtime()
        runtime.contract = contract
        return runtime


@pytest.mark.parametrize("mixed", [False, True])
def test_direct_flow_training_through_lightning(tmp_path, mixed):
    pytest.importorskip("torchrl")
    env = FixtureDefinition()
    adapter = DirectActionAdapter(source_key="chunk")
    policy_spec = PolicySpec(
        action_adapter=adapter,
        action_chunk=ActionChunkSpec(
            output_key="chunk", horizon=8, replan_stride=8, replan_on_change="prompt"
        ),
    )
    training = ReinforcementLearningSpec(
        algorithm=FlowSDEPPO(actor_lr=0.02 if mixed else 3e-6),
        frames_per_batch=18,
        total_frames=36,
        seed=17,
        accelerator="cpu",
        devices=1,
        collector=CollectorSpec(num_envs_per_collector=2),
    )
    kwargs = dict(
        name="flow-chunk-test",
        interaction=InteractionSpec(environment=env),
        policy=policy_spec,
        policy_evaluation=PolicyEvaluationSpec(episodes=0),
        save_model_artifacts=False,
    )
    with pytest.raises(ValueError, match="does not support action chunks"):
        ScenarioSpec(training=training.model_copy(update={"algorithm": PPO()}), **kwargs)
    scenario = ScenarioSpec(training=training, **kwargs)
    actor = FixtureFlow(mixed=mixed)
    pipeline = CompiledPipeline(
        nn.ModuleDict({"model": nn.ModuleDict({"fixture": actor})}),
        loss_keys={},
        metric_keys=[],
        resolved_config=ResolvedConfig.from_scenario(scenario),
        input_sizes={"chunk": (8, 1)},
        supervised_training=False,
    )
    contract = env.describe()
    module = NexuRLLightningModule(
        scenario, policy=CompiledPolicy(pipeline, adapter.build(contract), contract)
    )
    trainer = L.Trainer(
        accelerator="cpu",
        devices=1,
        max_epochs=1,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        default_root_dir=str(tmp_path),
    )
    before = {name: value.clone() for name, value in actor.state_dict().items()}
    trainer.fit(module)
    assert int(module.frames) == 36
    assert int(module.algorithm.policy_version) == 2
    assert actor.weight != before["weight"] and module._collector is None
    if mixed:
        assert actor.reduced != before["reduced"] and actor.reduced.dtype == torch.bfloat16
        assert actor.unused == before["unused"] and actor.frozen == before["frozen"]
        assert (
            trainer.optimizers[0].param_groups[0]["params"][1] is module.algorithm.actor_masters[0]
        )
