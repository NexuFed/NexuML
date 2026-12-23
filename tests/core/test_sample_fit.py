"""CPU regression tests for bounded sample continuation."""

import importlib
from collections.abc import Mapping
from dataclasses import replace
from typing import Any, TypedDict

import pandas as pd
import pytest
import torch
from tensordict import TensorDict

from nexuml.core.compiler import compile
from nexuml.core.components import DataSourceDefinition
from nexuml.core.discovery import data_source
from nexuml.core.types import DatasetSpec, OptimizerSpec, ScenarioSpec, SchedulerSpec
from nexuml.data.dataset import NexuDataset
from nexuml.training import (
    NumericalCheckpointStore,
    SampleOptimizerHistory,
    SampleScope,
    SampleView,
    fit_sample_checkpoint,
    local_fit,
    local_fit_manifest,
)
from nexuml.training.lightning import NexuLightningModule
from test_local_fit import recipe


@data_source("sample-continuation-test-rows")
class Rows(DataSourceDefinition):
    def build(self):
        return RowDataset(
            meta=pd.DataFrame({"row": range(13), "split": ["train"] * 9 + ["val"] * 3 + ["test"]}),
            label_names=[],
        )


class RowDataset(NexuDataset):
    def __getitem__(self, index):
        assert self.meta is not None
        row = int(self.meta.iloc[index]["row"])
        observation = torch.tensor([row / 10, 1.0])
        return TensorDict({"observation": observation}, []), TensorDict(
            {"action": observation * 0.3}, []
        )


class SampleFitArgs(TypedDict):
    trusted_recipe: ScenarioSpec
    initial_tensors: Mapping[str, torch.Tensor]
    model_manifest: Mapping[str, Any]
    sample_scope: SampleScope
    sample_view: SampleView
    budget: Mapping[str, int]
    seed: int


@pytest.fixture
def request_args(tmp_path):
    scenario = recipe(tmp_path)
    scenario.data.datasets = [DatasetSpec(source=Rows(), split_type="keep")]
    scenario.data.loader.shuffle_train = False
    scenario.training.optimizer = OptimizerSpec(factory="torch.optim:AdamW", kwargs={"lr": 0.01})
    scenario.training.scheduler = SchedulerSpec(
        factory="torch.optim.lr_scheduler:StepLR", kwargs={"step_size": 1, "gamma": 0.5}
    )
    tensors = compile(scenario).state_dict()
    scope = SampleScope("rows-v1", "train", frozenset(range(8)))
    return {
        "trusted_recipe": scenario,
        "initial_tensors": tensors,
        "model_manifest": local_fit_manifest(scenario, tensors, sample_scope=scope),
        "sample_scope": scope,
        "sample_view": SampleView("rows-v1", "train", (7, 2, 4, 1, 3)),
        "budget": {"epochs": 2},
        "seed": 19,
    }


def _next_args(args, tensors) -> SampleFitArgs:
    return {
        **args,
        "initial_tensors": tensors,
        "model_manifest": local_fit_manifest(
            args["trusted_recipe"], tensors, sample_scope=args["sample_scope"]
        ),
    }


def test_optimizer_history_scheduler_matches_uninterrupted(request_args):
    one: SampleFitArgs = {**request_args, "budget": {"epochs": 1}}
    history = SampleOptimizerHistory(keep_scheduler=True)
    first = local_fit(**one, sample_optimizer=history)
    second = local_fit(
        **{**_next_args(one, first.updated_tensors), "seed": 20, "sampler_seed": 20},
        sample_optimizer=history,
    )
    control_history = SampleOptimizerHistory(keep_scheduler=True)
    control = local_fit(**request_args, sample_optimizer=control_history)
    assert history.scheduler_epoch == control_history.scheduler_epoch == 2
    assert second.provenance["optimizer_mode"] == "optimizer_continuation"
    torch.testing.assert_close(second.updated_tensors, control.updated_tensors, rtol=0, atol=0)
    torch.testing.assert_close(history.state_dict, control_history.state_dict, rtol=0, atol=0)


def test_private_resume_uses_the_new_assigned_weights(request_args, monkeypatch):
    one: SampleFitArgs = {**request_args, "budget": {"epochs": 1}}
    first, checkpoint = fit_sample_checkpoint(**one, previous=None)
    assigned = {name: tensor + 0.1 for name, tensor in first.updated_tensors.items()}
    starts = []
    train_step = NexuLightningModule.training_step

    def observe(module, batch, batch_idx):
        if not starts:
            starts.append(
                {name: value.clone() for name, value in module.pipeline.state_dict().items()}
            )
        return train_step(module, batch, batch_idx)

    monkeypatch.setattr(NexuLightningModule, "training_step", observe)
    resumed, successor = fit_sample_checkpoint(
        **_next_args(one, assigned), previous=checkpoint, sampler_seed=987
    )
    torch.testing.assert_close(starts[0], assigned, rtol=0, atol=0)
    assert successor.steps > checkpoint.steps
    assert first.provenance["sampler_seed"] == one["seed"]
    assert resumed.provenance["sampler_seed"] is None
    with pytest.raises(ValueError, match="Invalid private sample numerical state"):
        fit_sample_checkpoint(
            **_next_args(one, assigned),
            previous=replace(checkpoint, state={**checkpoint.state, "scheduler": ["dict", []]}),
        )


@pytest.mark.parametrize(
    ("name", "settings"),
    [
        ("StepLR", {"step_size": 1, "gamma": 0.5}),
        ("MultiStepLR", {"milestones": [1, 2], "gamma": 0.5}),
        ("ConstantLR", {"factor": 0.5, "total_iters": 2}),
    ],
)
def test_sample_checkpoint_matches_uninterrupted_and_store(request_args, tmp_path, name, settings):
    scenario = request_args["trusted_recipe"]
    scenario.training.scheduler = SchedulerSpec(
        factory=f"torch.optim.lr_scheduler:{name}", kwargs=settings
    )
    request_args = _next_args(request_args, request_args["initial_tensors"])
    one: SampleFitArgs = {**request_args, "budget": {"epochs": 1}}
    first, checkpoint = fit_sample_checkpoint(**one, previous=None)
    store = NumericalCheckpointStore(tmp_path / "private")
    version = store.stage(checkpoint, expected_previous=None)
    store.promote(version, expected_previous=None)
    second, successor = fit_sample_checkpoint(
        **_next_args(one, first.updated_tensors), previous=store.load(version)
    )
    control, control_checkpoint = fit_sample_checkpoint(**request_args, previous=None)
    assert (successor.epochs, successor.steps) == (
        control_checkpoint.epochs,
        control_checkpoint.steps,
    )
    torch.testing.assert_close(second.updated_tensors, control.updated_tensors, rtol=0, atol=0)
    assert successor.state == control_checkpoint.state
    torch.testing.assert_close(successor.tensors, control_checkpoint.tensors, rtol=0, atol=0)


@pytest.mark.parametrize(("field", "value"), [("gamma", 0.9), ("step_size", 2), ("last_epoch", -1)])
def test_private_resume_rejects_scheduler_drift(request_args, field, value):
    one: SampleFitArgs = {**request_args, "budget": {"epochs": 1}}
    first, checkpoint = fit_sample_checkpoint(**one, previous=None)
    tag, entries = checkpoint.state["scheduler"]
    changed = [[key, value if key == field else current] for key, current in entries]
    with pytest.raises(ValueError, match="Invalid private sample numerical state"):
        fit_sample_checkpoint(
            **_next_args(one, first.updated_tensors),
            previous=replace(checkpoint, state={**checkpoint.state, "scheduler": [tag, changed]}),
        )


def test_private_checkpoint_rejects_unsupported_scheduler_before_training(request_args):
    scenario = request_args["trusted_recipe"]
    scenario.training.scheduler = SchedulerSpec(
        factory="torch.optim.lr_scheduler:CosineAnnealingWarmRestarts", kwargs={"T_0": 4}
    )
    request_args = _next_args(request_args, request_args["initial_tensors"])
    with pytest.raises(ValueError, match="Private sample checkpoints require"):
        fit_sample_checkpoint(**request_args, previous=None)
    assert local_fit(**request_args).metrics["optimizer_steps"] > 0


def test_private_and_returned_buffers_keep_separate_ownership(request_args, monkeypatch):
    def with_buffers(scenario):
        pipeline = compile(scenario)
        _, _, layer = next(iter(pipeline.iter_layers()))
        monkeypatch.setattr(
            type(layer), "sample_mutable_buffers", {"visits": "local", "scale": "returned"}
        )
        layer.register_buffer("visits", torch.tensor(0))
        layer.register_buffer("scale", torch.tensor(2.0))
        return pipeline

    for path in ("nexuml.training.local_fit", "nexuml.training.lightning"):
        monkeypatch.setattr(importlib.import_module(path), "compile", with_buffers)
    scenario = request_args["trusted_recipe"]
    base = with_buffers(scenario).state_dict()
    scope = request_args["sample_scope"]
    manifest = local_fit_manifest(scenario, base, sample_scope=scope)
    names = {field["role"]: name for name, field in manifest["manifest"]["tensors"].items()}
    visits, scale = names["local_buffer"], names["returned_buffer"]
    train_step = NexuLightningModule.training_step
    before = []

    def update_buffers(module, batch, batch_idx):
        _, _, layer = next(iter(module.pipeline.iter_layers()))
        before.append((int(layer.visits), float(layer.scale)))
        layer.visits.add_(1)
        layer.scale.add_(1)
        return train_step(module, batch, batch_idx)

    monkeypatch.setattr(NexuLightningModule, "training_step", update_buffers)
    args: SampleFitArgs = {
        **request_args,
        "initial_tensors": base,
        "model_manifest": manifest,
        "budget": {"epochs": 1},
    }
    first, checkpoint = fit_sample_checkpoint(**args, previous=None)
    assert before == [(0, 2), (1, 3)]
    assert first.updated_tensors[visits] == 0
    assert first.updated_tensors[scale] == 4
    assigned = {**first.updated_tensors, scale: torch.tensor(11.0)}
    before.clear()
    second, successor = fit_sample_checkpoint(**_next_args(args, assigned), previous=checkpoint)
    assert before == [(2, 11), (3, 12)]
    assert second.updated_tensors[visits] == 0
    assert second.updated_tensors[scale] == 13
    assert second.provenance["optimizer_mode"] == "private_continuation"
    incompatible = {**successor.state, "local_buffers": ["dict", []]}
    with pytest.raises(ValueError, match="Invalid private sample numerical state"):
        fit_sample_checkpoint(
            **_next_args(args, assigned), previous=replace(successor, state=incompatible)
        )
