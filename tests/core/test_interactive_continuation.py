"""Rebase bounded PPO onto a different actor while retaining selected private state."""

import os
from dataclasses import replace
from pathlib import Path
import random
import subprocess
import sys

import pytest
import torch
from safetensors.torch import load_file, save_file
from tensordict import TensorDict

from nexuml.core.compiler import compile
from nexuml.core.policy import CompiledPolicy
from nexuml.core.types import FactorySpec
from nexuml.interaction.runtime import InteractionStep
from nexuml.training import (
    InteractiveContinuation,
    NumericalCheckpointStore,
    fit_interactive_checkpoint,
    local_fit,
    local_fit_manifest,
)
from nexuml.training.local_fit import _state_hash
from nexuml.training.reinforcement import NexuRLLightningModule
from nexuml.training.sample_continuation import _capture_rng, _pack, _unpack
from nexuml_library.environments.isaaclab import IsaacLabEnvironment
from physical_fixture import physical_ppo


def _request(monkeypatch, calls, *, base=None, seed=3):
    class Environment:
        def __init__(self, definition, context):
            self.contract = definition.contract.model_copy(update={"num_envs": context.num_envs})
            self.steps = torch.zeros(context.num_envs, 1)
            self.transitions = 0
            calls.append(self)
            self.seed = context.seed
            random.seed(context.seed)
            torch.manual_seed(context.seed)

        def observation(self):
            observations = self.steps.expand(-1, 15) / 4
            return TensorDict({"observation": observations.clone()}, self.steps.shape[:1])

        def reset(self, *, seed=None, mask=None):
            if seed is not None:
                random.seed(seed)
            if mask is None:
                self.steps.zero_()
            else:
                self.steps.masked_fill_(mask.reshape_as(self.steps), 0)
            return self.observation()

        def step(self, action):
            self.transitions += self.steps.numel()
            self.steps.add_(1)
            return InteractionStep(
                observation=self.observation(),
                reward=1 - action["action"].square().mean(dim=-1, keepdim=True),
                terminated=self.steps == 4,
                truncated=torch.zeros_like(self.steps, dtype=torch.bool),
            )

        def close(self):
            self.closed = True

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
    if base is None:
        base = CompiledPolicy.from_pipeline(compile(recipe)).state_dict()
    return {
        "trusted_recipe": recipe,
        "initial_tensors": base,
        "model_manifest": local_fit_manifest(recipe, base),
        "budget": {"frames": 16},
        "seed": seed,
    }


def _state(checkpoint):
    tensors = dict(checkpoint.tensors)
    return {name: _unpack(value, tensors) for name, value in checkpoint.state.items()}


@pytest.mark.parametrize("actor_optimizer", [False, True])
def test_ppo_private_continuation_rebase_and_restart(tmp_path, monkeypatch, actor_optimizer):
    calls = []
    args = _request(monkeypatch, calls)
    selected = InteractiveContinuation(actor_optimizer=actor_optimizer, schedulers=actor_optimizer)
    first, checkpoint = fit_interactive_checkpoint(**args, selection=selected, previous=None)
    saved = _state(checkpoint)
    names = {
        name
        for name, field in args["model_manifest"]["manifest"]["tensors"].items()
        if field["role"] == "trainable_parameter"
    }
    next_actor = {
        name: tensor.add(0.01) if name in names else tensor
        for name, tensor in first.updated_tensors.items()
    }
    next_args = _request(monkeypatch, calls, base=next_actor, seed=7)
    fresh = local_fit(**next_args)
    original = NexuRLLightningModule.train_dataloader

    def before_collection(module):
        assert _state_hash(module.policy.state_dict()) == _state_hash(next_actor)
        assert (
            not int(module.frames) and not int(module.batches) and not int(module.algorithm.updates)
        )
        assert torch.equal(torch.random.get_rng_state(), saved["torch_rng"])
        torch.testing.assert_close(dict(module.algorithm.critic.state_dict()), saved["critic"])
        for role, optimizer in zip(("actor", "critic"), module.trainer.optimizers, strict=True):
            if role in saved["optimizers"]:
                torch.testing.assert_close(
                    optimizer.state_dict()["state"], saved["optimizers"][role]["state"]
                )
            else:
                assert not optimizer.state
            if selected.schedulers:
                assert optimizer.param_groups[0]["lr"] == saved["schedulers"][role][1][0]
            else:
                assert optimizer.param_groups[0]["lr"] == getattr(
                    module.algorithm.definition, f"{role}_lr"
                )
        loader = original(module)
        assert random.getstate() == saved["python_rng"]
        return loader

    with monkeypatch.context() as patch:
        patch.setattr(NexuRLLightningModule, "train_dataloader", before_collection)
        continued, successor = fit_interactive_checkpoint(
            **next_args, selection=selected, previous=checkpoint
        )
    assert [env.seed for env in calls] == [3, 7, 7]
    assert all(env.closed and env.transitions == 16 for env in calls)
    assert continued.metrics == fresh.metrics == {"optimizer_steps": 8}
    assert continued.provenance["frames"] == fresh.provenance["frames"] == 16
    assert set(continued.updated_tensors) == set(next_actor)
    assert _state_hash(continued.updated_tensors) != _state_hash(fresh.updated_tensors)
    assert successor.steps == 16
    state = _state(successor)
    assert state["progress"] == {"frames": 32, "batches": 2, "updates": 8}
    if selected.schedulers:
        assert state["schedulers"]["actor"][0]["last_epoch"] == 8
        assert state["schedulers"]["critic"][1][0] < saved["schedulers"]["critic"][1][0]
    else:
        assert state["schedulers"] == {}
    assert all(float(slot["step"]) == 8 for slot in state["optimizers"]["critic"]["state"].values())

    outer_tensors, after_tensors = {}, {}
    outer_rng = _pack(_capture_rng(torch.device("cpu")), outer_tensors)
    args["seed"] = 19
    _, other = fit_interactive_checkpoint(**args, selection=selected, previous=None)
    assert not torch.equal(_state(other)["torch_rng"], saved["torch_rng"])
    assert _pack(_capture_rng(torch.device("cpu")), after_tensors) == outer_rng
    torch.testing.assert_close(outer_tensors, after_tensors, rtol=0, atol=0)
    assert all(
        torch.equal(value, _state(checkpoint)["critic"][name])
        for name, value in saved["critic"].items()
    )

    store = NumericalCheckpointStore(tmp_path / "private")
    current = store.stage(checkpoint, expected_previous=None)
    store.check_staged(current, expected_previous=None)
    store.check_selected(None)
    store.promote(current, expected_previous=None)
    store.check_selected(current)
    expected = store.stage(successor, expected_previous=current)
    store.check_staged(expected, expected_previous=current)
    with pytest.raises(ValueError, match="predecessor changed"):
        store.check_staged(expected, expected_previous=None)
    store.discard(expected)
    save_file(next_actor, str(tmp_path / "actor.safetensors"))
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
from pathlib import Path
from pytest import MonkeyPatch
from safetensors.torch import load_file, save_file
from test_interactive_continuation import _request
from nexuml.training import (
    InteractiveContinuation, NumericalCheckpointStore, fit_interactive_checkpoint,
)

root, current, expected, both = Path(sys.argv[1]), *sys.argv[2:]
store = NumericalCheckpointStore(root / "private")
with MonkeyPatch.context() as patch:
    args = _request(patch, [], base=load_file(str(root / "actor.safetensors")), seed=7)
    selection = InteractiveContinuation(actor_optimizer=both == "True", schedulers=both == "True")
    result, successor = fit_interactive_checkpoint(
        **args, selection=selection, previous=store.load(current)
    )
assert store.stage(successor, expected_previous=current) == expected
save_file(result.updated_tensors, str(root / "restored.safetensors"))
""",
            str(tmp_path),
            current,
            expected,
            str(actor_optimizer),
        ],
        cwd=Path(__file__).resolve().parent,
        env=os.environ.copy(),
        check=True,
        timeout=45,
    )
    torch.testing.assert_close(
        continued.updated_tensors, load_file(str(tmp_path / "restored.safetensors")), rtol=0, atol=0
    )
    with pytest.raises(ValueError, match="Incompatible private interactive checkpoint"):
        fit_interactive_checkpoint(
            **next_args,
            previous=checkpoint,
            selection=InteractiveContinuation(actor_optimizer=not actor_optimizer),
        )
    slots = saved["optimizers"]["critic"]["state"]
    assert len(slots) > 1
    del slots[next(iter(slots))]
    damaged = {}
    state = {key: _pack(value, damaged) for key, value in saved.items()}
    with pytest.raises(ValueError, match="Invalid private interactive numerical state"):
        fit_interactive_checkpoint(
            **next_args,
            previous=replace(checkpoint, state=state, tensors=damaged),
            selection=selected,
        )
    assert len(calls) == 4
