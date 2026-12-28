"""Private PPO successor and actor rebase at a bounded fit boundary."""

import random
from dataclasses import replace
from functools import partial

import numpy as np
import pytest
import torch
from tensordict import TensorDict

from nexuml.core.compiler import compile
from nexuml.core.policy import CompiledPolicy
from nexuml.core.types import FactorySpec
from nexuml.interaction.runtime import InteractionStep
from nexuml.reinforcement.collector import build_collector
from nexuml.training import (
    EnvironmentAssignment,
    FitBudget,
    FitHistory,
    InteractiveContinuation,
    NexuSession,
    NumericalCheckpointStore,
    NumericalStart,
    local_fit,
    local_fit_manifest,
)
from nexuml.training.interactive_continuation import _InteractiveCheckpoint, preserve_learner_rng
from nexuml.training.local_fit import _apply_trainable_scope, _fit_rng, _state_hash
from nexuml.training.reinforcement import NexuRLLightningModule
from nexuml.training.sample_continuation import _pack, _unpack
from nexuml_library.environments.isaaclab import IsaacLabEnvironment
from nexuml_library.reinforcement.algorithms.ppo import _PPORuntime
from physical_fixture import physical_ppo


def _unpacked(checkpoint):
    tensors = dict(checkpoint.tensors)
    state = {key: _unpack(value, tensors) for key, value in checkpoint.state.items()}
    assert not tensors
    return state


def test_private_optimizer_rejects_duplicate_ids_with_pruned_slots():
    parameters = [torch.nn.Parameter(torch.ones(2)) for _ in range(2)]
    optimizer = torch.optim.Adam(parameters)
    for parameter in parameters:
        parameter.grad = torch.ones_like(parameter)
    optimizer.step()
    saved = optimizer.state_dict()
    _PPORuntime.validate_continuation_optimizer(optimizer, saved)
    first, second = saved["param_groups"][0]["params"]
    saved["param_groups"][0]["params"] = [first, first]
    del saved["state"][second]
    with pytest.raises(ValueError, match="parameter IDs"):
        _PPORuntime.validate_continuation_optimizer(optimizer, saved)


@pytest.mark.parametrize("use_worker_device", [False, True])
def test_ppo_fit_once_restores_learner_at_a_fresh_episode_boundary(
    monkeypatch, tmp_path, use_worker_device
):
    observations, actions, builds, seeded_resets, closes = [], [], [], [], []

    class Environment:
        def __init__(self, definition, context):
            self.contract = definition.contract.model_copy(update={"num_envs": context.num_envs})
            self.steps = torch.zeros(context.num_envs, 1)
            self.seed = context.seed
            builds.append(self.seed)
            random.seed(self.seed)
            np.random.seed(self.seed)
            torch.manual_seed(self.seed)

        def observation(self):
            return TensorDict({"observation": (self.steps / 4).expand(-1, 15).clone()}, [2])

        def reset(self, *, seed=None, mask=None):
            if seed is not None:
                seeded_resets.append(seed)
            if mask is None:
                self.steps.zero_()
            else:
                self.steps.masked_fill_(mask.reshape_as(self.steps), 0)
            return self.observation()

        def step(self, action):
            observations.append(self.observation()["observation"])
            actions.append(action["action"].clone())
            self.steps.add_(1)
            return InteractionStep(
                observation=self.observation(),
                reward=1 - action["action"].square().mean(dim=-1, keepdim=True),
                terminated=self.steps == 4,
                truncated=torch.zeros_like(self.steps, dtype=torch.bool),
            )

        def close(self):
            closes.append(self.seed)

    monkeypatch.setattr(IsaacLabEnvironment, "validate_training", lambda *_, **kw: None)
    monkeypatch.setattr(
        IsaacLabEnvironment, "build", lambda definition, ctx: Environment(definition, ctx)
    )
    recipe = physical_ppo(total_frames=32, frames_per_batch=16, num_envs=2)
    recipe.training.accelerator = "gpu" if use_worker_device else "cpu"
    recipe.training.collector = recipe.training.collector.model_copy(
        update={"env_device": "cpu", "storing_device": "cpu", "policy_device": "cpu"}
    )
    scheduler = FactorySpec(
        factory="torch.optim.lr_scheduler:StepLR", kwargs={"step_size": 2, "gamma": 0.5}
    )
    recipe.training.algorithm = recipe.training.algorithm.model_copy(
        update={
            "minibatch_size": 8,
            "update_epochs": 2,
            "actor_scheduler": scheduler,
            "critic_scheduler": scheduler,
        }
    )
    assignment = EnvironmentAssignment()
    selection = InteractiveContinuation(actor_optimizer=True)
    session = NexuSession(recipe)
    names = tuple(session.describe().start.tensors)[:2]
    start = session.describe(trainable_names=names).start
    caller_rng = random.getstate(), np.random.get_state(), torch.random.get_rng_state()

    def fit(owner, base, frames, seed, previous=None):
        return owner.fit_once(
            assignment,
            start=base,
            budget=FitBudget(transitions=frames),
            seed=seed,
            device="cpu",
            history=FitHistory(previous=previous, interactive=selection),
            use_worker_device=use_worker_device,
        )

    uninterrupted = fit(session, start, 32, seed=3)
    prefix = fit(session, start, 16, seed=3)
    store = NumericalCheckpointStore(tmp_path / "history")
    version = store.stage(prefix.history, expected_previous=None)
    store.promote(version, expected_previous=None)
    restored = NumericalCheckpointStore(store.root).load(version)
    saved = _unpacked(restored)
    assert saved["progress"] == {"frames": 16, "batches": 1, "updates": 4}
    assert saved["optimizers"].keys() == saved["schedulers"].keys() == {"actor", "critic"}
    assert all(optimizer["state"] for optimizer in saved["optimizers"].values())
    assert all(state["last_epoch"] == 4 for state, _ in saved["schedulers"].values())

    original = NexuRLLightningModule.train_dataloader
    carried = []

    def before_collection(module):
        assert not module.policy.stateful
        torch.testing.assert_close(module.policy.state_dict(), prefix.tensors, rtol=0, atol=0)
        critic, roles = module.algorithm.continuation_roles()
        torch.testing.assert_close(critic.state_dict(), saved["critic"], rtol=0, atol=0)
        optimizers = dict(zip(roles, module.trainer.optimizers, strict=True))
        schedulers = {
            id(config.scheduler.optimizer): config.scheduler
            for config in module.trainer.lr_scheduler_configs
        }
        for role, optimizer in optimizers.items():
            torch.testing.assert_close(
                optimizer.state_dict(), saved["optimizers"][role], rtol=0, atol=0
            )
            state, rates = saved["schedulers"][role]
            assert schedulers[id(optimizer)].state_dict() == state
            assert [group["lr"] for group in optimizer.param_groups] == rates
        carried.append(True)
        return original(module)

    monkeypatch.setattr(NexuRLLightningModule, "train_dataloader", before_collection)
    resumed = fit(
        NexuSession(recipe), start.with_tensors(prefix.tensors), 16, seed=7, previous=restored
    )
    assert carried == [True]
    assert builds == seeded_resets == closes == [3, 3, 7]
    # Each lane terminates after four steps. The split is at a completed reset in both paths.
    expected_clock = torch.tensor([0.0, 0.25, 0.5, 0.75] * 8)
    torch.testing.assert_close(
        torch.stack(observations)[:, :, 0], expected_clock[:, None].expand(-1, 2), rtol=0, atol=0
    )
    frozen = {name: value for name, value in start.tensors.items() if name not in names}
    assert frozen
    for result, frames in ((uninterrupted, 32), (prefix, 16), (resumed, 16)):
        assert result.provenance["frames"] == frames
        assert result.provenance["rollout_batches"] == frames // 16
        assert result.provenance["completed_episodes"] == frames // 4
        assert result.provenance["optimizer_steps"] == frames // 2
        assert all(torch.equal(value, result.tensors[name]) for name, value in frozen.items())
    assert random.getstate() == caller_rng[0]
    np.testing.assert_equal(np.random.get_state(), caller_rng[1])
    assert torch.equal(torch.random.get_rng_state(), caller_rng[2])
    action_bytes = torch.stack(actions).view(torch.uint8)
    assert torch.equal(action_bytes[:8], action_bytes[16:24])
    assert torch.equal(action_bytes[8:16], action_bytes[24:])
    assert _state_hash(resumed.tensors) == _state_hash(uninterrupted.tensors)
    assert resumed.history.steps == uninterrupted.history.steps == 16
    assert resumed.history.state == uninterrupted.history.state
    # The packed payload includes critic, both optimizers and schedulers, and each learner RNG.
    assert _state_hash(resumed.history.tensors) == _state_hash(uninterrupted.history.tensors)
    resumed_start = start.with_tensors(prefix.tensors)
    for changed in (
        replace(restored, profile="unapproved"),
        replace(restored, implementation_sha256="0" * 64),
    ):
        with pytest.raises(ValueError, match="Incompatible private interactive checkpoint"):
            fit(session, resumed_start, 16, seed=7, previous=changed)
    assert carried == [True]


def test_private_successor_rebases_and_retries_deterministically(monkeypatch, tmp_path):
    class Environment:
        def __init__(self, definition, context):
            self.contract = definition.contract.model_copy(update={"num_envs": context.num_envs})
            self.steps = torch.zeros(context.num_envs, 1)
            random.seed(context.seed)
            torch.manual_seed(context.seed)

        def observation(self):
            return TensorDict({"observation": (self.steps / 4).expand(-1, 15).clone()}, [2])

        def reset(self, *, seed=None, mask=None):
            if seed is not None:
                random.seed(seed)
            if mask is None:
                self.steps.zero_()
            else:
                self.steps.masked_fill_(mask.reshape_as(self.steps), 0)
            return self.observation()

        def step(self, action):
            self.steps.add_(1)
            return InteractionStep(
                observation=self.observation(),
                reward=1 - action["action"].square().mean(dim=-1, keepdim=True),
                terminated=self.steps == 4,
                truncated=torch.zeros_like(self.steps, dtype=torch.bool),
            )

        def close(self):
            pass

    monkeypatch.setattr(IsaacLabEnvironment, "validate_training", lambda *_, **kw: None)
    monkeypatch.setattr(
        IsaacLabEnvironment, "build", lambda definition, ctx: Environment(definition, ctx)
    )
    recipe = physical_ppo(total_frames=32, frames_per_batch=16, num_envs=2)
    recipe.training.collector = recipe.training.collector.model_copy(
        update={"env_device": "cpu", "storing_device": "cpu", "policy_device": "cpu"}
    )
    scheduler = FactorySpec(factory="torch.optim.lr_scheduler:StepLR", kwargs={"step_size": 2})
    recipe.training.algorithm = recipe.training.algorithm.model_copy(
        update={
            "minibatch_size": 8,
            "update_epochs": 2,
            "actor_scheduler": scheduler,
            "critic_scheduler": scheduler,
        }
    )
    actor = CompiledPolicy.from_pipeline(compile(recipe))
    state = actor.state_dict()
    names = tuple(name for name, value in actor.named_parameters() if value.requires_grad)
    assert len(names) >= 3
    trainable = names[:2]
    manifest = local_fit_manifest(recipe, state, trainable_names=trainable)
    assert "global_version" not in manifest["base"]
    reset = local_fit(
        trusted_recipe=recipe,
        initial_tensors=state,
        model_manifest=manifest,
        trainable_names=trainable,
        budget={"frames": 16},
        seed=3,
    )
    assert reset.provenance["critic_mode"] == "fresh"
    assert reset.provenance["optimizer_mode"] == "reset"
    session = NexuSession(recipe)
    assignment = EnvironmentAssignment()
    budget = FitBudget(transitions=16)
    start = NumericalStart(state, manifest, trainable_names=trainable, state_scope="actor")
    selection = InteractiveContinuation(actor_optimizer=True)
    # Keep the recipe's accelerator declaration while the synthetic worker runs on CPU.
    first = session.fit_once(
        assignment,
        start=start,
        budget=budget,
        seed=3,
        history=FitHistory(interactive=selection),
        use_worker_device=True,
    )
    checkpoint = first.history
    assert checkpoint is not None
    saved = _unpacked(checkpoint)
    store = NumericalCheckpointStore(tmp_path / "private")
    candidate = store.stage(checkpoint, expected_previous=None)
    store.check_staged(candidate, expected_previous=None)
    with pytest.raises(ValueError, match="not the selected version"):
        store.load(candidate)
    store.promote(candidate, expected_previous=None)
    store.check_selected(candidate)
    checkpoint = NumericalCheckpointStore(tmp_path / "private").load(candidate)
    assert _unpacked(checkpoint)["progress"] == saved["progress"]
    assert all(
        torch.equal(first.updated_tensors[name], value)
        for name, value in state.items()
        if name not in trainable
    )
    assert saved["optimizers"]["actor"]["state"]
    assert saved["optimizers"]["critic"]["state"]
    assert not torch.equal(first.updated_tensors[trainable[1]], state[trainable[1]])
    next_actor = {name: value.clone() for name, value in first.updated_tensors.items()}
    next_actor[trainable[0]] += 0.01
    next_start = start.with_tensors(next_actor)
    original = NexuRLLightningModule.train_dataloader

    def before_collection(module):
        assert _state_hash(module.policy.state_dict()) == _state_hash(next_actor)
        assert torch.equal(torch.random.get_rng_state(), saved["torch_rng"])
        torch.testing.assert_close(dict(module.algorithm.critic.state_dict()), saved["critic"])
        for role, optimizer in zip(("actor", "critic"), module.trainer.optimizers, strict=True):
            torch.testing.assert_close(
                optimizer.state_dict()["state"], saved["optimizers"][role]["state"]
            )
            assert optimizer.param_groups[0]["lr"] == saved["schedulers"][role][1][0]
        loader = original(module)
        assert random.getstate() == saved["python_rng"]
        return loader

    monkeypatch.setattr(NexuRLLightningModule, "train_dataloader", before_collection)
    history = FitHistory(previous=checkpoint, interactive=selection)
    fit_next = partial(
        session.fit_once,
        assignment,
        start=next_start,
        budget=budget,
        seed=7,
        history=history,
        use_worker_device=True,
    )
    outer = torch.get_rng_state().clone()
    second = fit_next()
    retry = fit_next()
    successor, retried = second.history, retry.history
    assert successor is not None and retried is not None
    assert torch.equal(torch.get_rng_state(), outer)
    torch.testing.assert_close(second.updated_tensors, retry.updated_tensors, rtol=0, atol=0)
    assert successor.state == retried.state
    torch.testing.assert_close(successor.tensors, retried.tensors, rtol=0, atol=0)
    training = recipe.training.model_copy(update={"total_frames": 16, "seed": 7})
    standalone = recipe.model_copy(deep=True, update={"training": training})
    with _fit_rng("cpu", 7):
        session = NexuSession(
            standalone,
            accelerator="cpu",
            devices=1,
            log_dir=tmp_path,
            enable_loggers=False,
            enable_progress_bar=False,
        )
        module = session.lightning_module
        assert isinstance(module, NexuRLLightningModule)
        module.policy.load_state_dict(next_actor, strict=True)
        _apply_trainable_scope(module.policy, trainable)
        setattr(
            module,
            "_bounded_collector_factory",
            partial(
                build_collector,
                scene_sampling=None,
                rng_scope=partial(preserve_learner_rng, torch.device("cpu")),
            ),
        )
        callback = _InteractiveCheckpoint(selection, checkpoint)
        callback.bind(module, checkpoint.contract_sha256, checkpoint.implementation_sha256)
        getattr(session.trainer, "callbacks").append(callback)
        session.fit()
        standalone_state = {
            name: tensor.cpu().clone() for name, tensor in module.policy.state_dict().items()
        }
    torch.testing.assert_close(second.updated_tensors, standalone_state, rtol=0, atol=0)
    assert callback.successor is not None
    assert successor.state == callback.successor.state
    torch.testing.assert_close(successor.tensors, callback.successor.tensors, rtol=0, atol=0)
    assert successor.steps == checkpoint.steps * 2
    with pytest.raises(ValueError, match="predecessor changed"):
        store.stage(successor, expected_previous=None)
    candidate2 = store.stage(successor, expected_previous=candidate)
    store.check_staged(candidate2, expected_previous=candidate)
    after = _unpacked(successor)
    assert after["progress"] == {"frames": 32, "batches": 2, "updates": 8}
    assert all(float(slot["step"]) == 8 for slot in after["optimizers"]["critic"]["state"].values())
    with pytest.raises(ValueError, match="Incompatible private interactive checkpoint"):
        fit_next(history=replace(history, interactive=InteractiveContinuation()))
    damaged = _unpacked(checkpoint)
    actor_slots = damaged["optimizers"]["actor"]["state"]
    del actor_slots[next(iter(actor_slots))]
    damaged["optimizer_slot_ids"]["actor"] = tuple(sorted(actor_slots))
    tensors = {}
    invalid = replace(
        checkpoint,
        state={key: _pack(value, tensors) for key, value in damaged.items()},
        tensors=tensors,
    )
    with pytest.raises(ValueError, match="Invalid private interactive numerical state"):
        fit_next(history=replace(history, previous=invalid))
