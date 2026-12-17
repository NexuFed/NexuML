"""Bounded sample-view contracts through the production NexuSession path."""

import gc
import os
import random
import subprocess
import sys
import weakref
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch
from safetensors.torch import load_file, save_file
from tensordict import TensorDict
from test_local_fit import recipe
from torch.utils.data import Dataset, Subset

from nexuml.core.compiler import compile
from nexuml.core.components import DataSourceDefinition
from nexuml.core.discovery import data_source
from nexuml.core.types import DatasetSpec, OptimizerSpec, SchedulerSpec
from nexuml.data.dataset import NexuDataset
from nexuml.training import (
    NexuSession,
    NumericalCheckpointStore,
    SampleOptimizerHistory,
    SampleScope,
    SampleView,
    evaluate_view,
    fit_sample_checkpoint,
    local_fit,
)
from nexuml.training import local_fit_manifest
from nexuml.training.lightning import NexuLightningModule
from nexuml.training.sample_continuation import _pack, _unpack


@data_source("bounded-test-rows")
class Rows(DataSourceDefinition):
    def build(self):
        return RowDataset(
            meta=pd.DataFrame({"row": range(13), "split": ["train"] * 9 + ["val"] * 3 + ["test"]}),
            label_names=[],
        )


class RowDataset(NexuDataset):
    reads = []

    def __getitem__(self, index):
        assert self.meta is not None
        row = int(self.meta.iloc[index]["row"])
        self.reads.append(row)
        observation = torch.tensor([row / 10, 1.0])
        return TensorDict({"observation": observation}, []), TensorDict(
            {"action": observation * 0.3}, []
        )


def _sample_request(tmp_path) -> dict[str, Any]:
    scenario = recipe(tmp_path).model_copy(update={"interaction": None, "policy": None})
    scenario.data.datasets = [DatasetSpec(source=Rows(), split_type="keep")]
    scenario.data.loader.shuffle_train = False
    state = compile(scenario).state_dict()
    RowDataset.reads.clear()
    return {
        "trusted_recipe": scenario,
        "initial_tensors": state,
        "model_manifest": local_fit_manifest(scenario, state),
        "sample_scope": SampleScope("rows-v1", "train", frozenset(range(8))),
        "sample_view": SampleView("rows-v1", "train", (7, 2, 4, 1, 3)),
        "budget": {"epochs": 2},
        "seed": 19,
    }


@pytest.fixture
def request_args(tmp_path):
    return _sample_request(tmp_path)


@pytest.mark.parametrize(
    ("view", "message"),
    [
        (SampleView("old", "train", (3,)), "revision"),
        (SampleView("rows-v1", "test", (0,)), "train view"),
        (SampleView("rows-v1", "train", (8,)), "unauthorized index"),
    ],
)
def test_assignment_authority_is_checked_before_source_reads(request_args, view, message):
    request_args["sample_view"] = view
    with pytest.raises(ValueError, match=message):
        local_fit(**request_args)
    assert RowDataset.reads == []


def test_sample_view_transform_preserves_assignment_and_changes_targets(request_args):
    baseline = local_fit(**request_args)
    baseline_reads = tuple(RowDataset.reads)
    RowDataset.reads.clear()

    class ZeroTargets(Dataset):
        def __init__(self, view):
            self.view = view

        def __len__(self):
            return len(self.view)

        def __getitem__(self, index):
            features, labels = self.view[index]
            return features, {"action": torch.zeros_like(labels["action"])}

    changed = local_fit(**request_args, sample_view_transform=ZeroTargets)
    assert tuple(RowDataset.reads) == baseline_reads
    assert set(baseline_reads) == set(request_args["sample_view"].indices)
    assert changed.metrics["consumed_samples"] == baseline.metrics["consumed_samples"]
    assert (
        changed.provenance["updated_tensor_sha256"] != baseline.provenance["updated_tensor_sha256"]
    )
    with pytest.raises(ValueError, match="cannot change the approved row count"):
        local_fit(**request_args, sample_view_transform=lambda view: Subset(view, [0]))


def test_invalid_assignment_digest_duplicates_and_out_of_range(request_args):
    with pytest.raises(ValueError, match="distinct nonnegative integers"):
        SampleView("rows-v1", "train", (1, 1))
    with pytest.raises(ValueError, match="digest"):
        SampleView("rows-v1", "train", (1,), digest="bad")
    request_args["sample_scope"] = SampleScope("rows-v1", "train")
    request_args["sample_view"] = SampleView("rows-v1", "train", (9,))
    with pytest.raises(ValueError, match="out of range"):
        local_fit(**request_args)
    assert RowDataset.reads == []


@pytest.mark.parametrize("split", ["train", "val"])
def test_approved_split_identity_is_checked_before_reading_samples(request_args, split):
    recipe = request_args["trusted_recipe"]
    state = request_args["initial_tensors"]
    columns = ("row",)
    reordered = ((1,), (0,), *((i,) for i in range(2, 9)))
    scope = SampleScope(
        "rows-v1",
        split,
        identity_columns=columns,
        identity_sha256=SampleScope.metadata_sha256(
            columns, reordered if split == "train" else ((11,), (9,), (10,))
        ),
    )
    with pytest.raises(ValueError, match="installed sample identities or split order"):
        if split == "train":
            request_args["sample_scope"] = scope
            local_fit(**request_args)
        else:
            evaluate_view(
                recipe,
                state,
                SampleView("rows-v1", "val", (0,)),
                sample_scope=scope,
                model_manifest=request_args["model_manifest"],
                seed=19,
            )
    assert RowDataset.reads == []


@pytest.mark.parametrize(
    ("budget", "steps", "samples", "stop_reason"),
    [
        ({"epochs": 2}, 4, 10, "epoch_limit"),
        ({"epochs": 3, "steps": 3}, 3, 9, "step_limit"),
        ({"steps": 3}, 3, 9, "step_limit"),
    ],
)
def test_each_budget_uses_only_view_and_counts_partial_batch(
    request_args, budget, steps, samples, stop_reason
):
    result = local_fit(**{**request_args, "budget": budget})
    rows = request_args["sample_view"].indices
    expected = (*rows, *rows)[:samples]
    assert RowDataset.reads == [rows[0], *expected]  # Authorized shape probe, then actual visits.
    assert result.metrics["eligible_samples"] == len(rows)
    assert result.metrics["consumed_samples"] == samples
    assert result.metrics["optimizer_steps"] == steps
    assert result.provenance["stop_reason"] == stop_reason
    assert result.provenance["lr_changes"][0]["step"] == 0
    assert result.provenance["data_hash"] == request_args["sample_view"].sha256
    assert result.train_windows == result.episodes == 0
    assert "val/loss" not in result.metrics
    assert any(
        not torch.equal(value, request_args["initial_tensors"][name])
        for name, value in result.updated_tensors.items()
    )


def test_sample_settings_match_two_epochs_of_a_seeded_loader(request_args, monkeypatch):
    scenario = request_args["trusted_recipe"]
    scenario.data.loader.shuffle_train = True
    scenario.training.loss_keys = {"bc_loss": 0.5}
    rows = request_args["sample_view"].indices
    sampler_seed = 2**63 + 321
    loader = torch.utils.data.DataLoader(
        rows, batch_size=3, shuffle=True, generator=torch.Generator().manual_seed(sampler_seed)
    )
    expected_order = [value for _ in range(2) for batch in loader for value in batch.tolist()]
    batch_losses = []
    train_step = NexuLightningModule.training_step

    def observe_loss(module, batch, batch_idx):
        output = train_step(module, batch, batch_idx)
        batch_losses.append(output["batch_losses"]["loss"])
        return output

    monkeypatch.setattr(NexuLightningModule, "training_step", observe_loss)

    fit = local_fit(**request_args, batch_size=3, learning_rate=0.005, sampler_seed=sampler_seed)
    assert RowDataset.reads == [rows[0], *expected_order]
    assert fit.metrics["optimizer_steps"] == 4
    assert fit.metrics["train/loss"] == pytest.approx(sum(batch_losses) / 4)
    assert fit.metrics["train/loss/total"] == fit.metrics["train/loss"]
    assert fit.metrics["train/loss/bc_loss"] == 2 * fit.metrics["train/loss"]
    assert fit.provenance["batch_size"] == 3
    assert fit.provenance["sampler_seed"] == sampler_seed
    assert fit.provenance["lr_changes"][0]["rates"] == [0.005]
    assert fit.provenance["overrides"] == {"batch_size": 3, "learning_rate": 0.005}
    assert scenario.training.batch_size != 3 and scenario.training.lr != 0.005


def test_weighted_sample_fit_uses_the_operation_sampler_seed(request_args, monkeypatch):
    build = Rows.build

    def labeled_rows(source):
        data = build(source)
        data.meta["class_id"] = data.meta["row"] % 2
        data.label_names = ["class_id"]
        return data

    monkeypatch.setattr(Rows, "build", labeled_rows)
    request_args["trusted_recipe"].data.loader.weighted_sampling = True
    visits = []
    for seed in (29, 71):
        RowDataset.reads.clear()
        local_fit(**request_args, sampler_seed=seed)
        visits.append(RowDataset.reads[1:].copy())
    assert visits[0] != visits[1]


def test_resumed_sample_fit_restores_generator_before_worker_prefetch(request_args, monkeypatch):
    scenario = request_args["trusted_recipe"]
    scenario.data.loader.shuffle_train = True
    scenario.data.loader.num_workers = 1
    request_args["model_manifest"] = local_fit_manifest(
        scenario, request_args["initial_tensors"], sample_scope=request_args["sample_scope"]
    )
    request_args["budget"] = {"steps": 1}
    request_args["batch_size"] = 3
    _, checkpoint = fit_sample_checkpoint(**request_args, sampler_seed=29, previous=None)
    sampler_state = _unpack(checkpoint.state["sampler_rng"], dict(checkpoint.tensors))
    generator = torch.Generator()
    generator.set_state(sampler_state)
    rows = request_args["sample_view"].indices
    loader = torch.utils.data.DataLoader(rows, batch_size=3, shuffle=True, generator=generator)
    expected = next(iter(loader)).tolist()

    actual = []
    train_step = NexuLightningModule.training_step

    def record(module, batch, batch_idx):
        inputs, _ = batch
        actual.extend((inputs["observation"][:, 0] * 10).round().int().tolist())
        return train_step(module, batch, batch_idx)

    monkeypatch.setattr(NexuLightningModule, "training_step", record)
    fit_sample_checkpoint(**request_args, sampler_seed=71, previous=checkpoint)
    assert actual == expected


@pytest.mark.parametrize("section", ["optimizer", "scheduler"])
def test_resumed_sample_fit_rejects_repacked_incomplete_state(request_args, section):
    request_args["budget"] = {"steps": 1}
    _, checkpoint = fit_sample_checkpoint(**request_args, previous=None)
    tensors = dict(checkpoint.tensors)
    state = {name: _unpack(value, tensors) for name, value in checkpoint.state.items()}
    if section == "optimizer":
        state["optimizer"]["state"] = {}
    else:
        state["scheduler"] = {}
    state = {name: _pack(value, tensors) for name, value in state.items()}

    with pytest.raises(ValueError, match="Invalid private sample numerical state"):
        fit_sample_checkpoint(
            **request_args, previous=replace(checkpoint, state=state, tensors=tensors)
        )


def test_snapshot_metrics_match_direct_test_and_do_not_advance_rng(
    request_args, tmp_path, monkeypatch
):
    scenario = request_args["trusted_recipe"]
    fitted = local_fit(**request_args)
    snapshot = fitted.updated_tensors
    next_args: dict[str, Any] = {
        **request_args,
        "initial_tensors": snapshot,
        "model_manifest": local_fit_manifest(scenario, snapshot),
    }
    without_evaluation = local_fit(**next_args)
    manifest = local_fit_manifest(scenario, snapshot)
    view = SampleView("rows-v1", "val", (2, 0, 1))
    python_rng = random.getstate()
    numpy_rng = np.random.get_state()
    torch_rng = torch.random.get_rng_state()
    precision = torch.get_float32_matmul_precision()
    predictions = []
    batch_losses = []
    evaluation_precisions = []
    evaluation_visualization = []
    original_eval = NexuLightningModule._run_eval_batch

    def observe_prediction(module, x, y):
        evaluation_visualization.append(module.visualize_evaluation)
        evaluation_precisions.append(torch.get_float32_matmul_precision())
        predictions.append(x["prediction"].detach().clone())
        batch_losses.append(x["bc_loss"].mean().item())
        original_eval(module, x, y)

    monkeypatch.setattr(NexuLightningModule, "_run_eval_batch", observe_prediction)
    RowDataset.reads.clear()
    result = evaluate_view(
        scenario,
        snapshot,
        view,
        sample_scope=SampleScope("rows-v1", "val"),
        model_manifest=manifest,
        seed=6,
    )
    assert RowDataset.reads == [11, 11, 9, 10]
    assert result.samples == 3
    assert result.provenance["base"] == manifest["base"]
    assert fitted.provenance["matmul_precision"] == "highest"
    assert set(evaluation_precisions) == {"highest"}
    assert evaluation_visualization and not any(evaluation_visualization)
    assert torch.get_float32_matmul_precision() == precision
    assert random.getstate() == python_rng
    np.testing.assert_equal(np.random.get_state(), numpy_rng)
    assert torch.equal(torch.random.get_rng_state(), torch_rng)
    with_evaluation = local_fit(**next_args)
    assert (
        with_evaluation.provenance["updated_tensor_sha256"]
        == (without_evaluation.provenance["updated_tensor_sha256"])
    )

    direct = NexuSession(
        scenario, accelerator="cpu", devices=1, log_dir=tmp_path, enable_loggers=False
    )
    direct.pipeline.load_state_dict(snapshot, strict=True)
    direct.data_module.setup()
    (expected,) = direct.test(dataloaders=direct.data_module.val_dataloader())
    assert evaluation_precisions[-1] == precision
    assert result.metrics["test/loss"] == pytest.approx(expected["test/loss"])
    torch.testing.assert_close(predictions[0], predictions[1][list(view.indices)])
    original_batch = scenario.data.loader.batch_size
    predictions.clear()
    batch_losses.clear()
    custom_batches = evaluate_view(
        scenario,
        snapshot,
        view,
        sample_scope=SampleScope("rows-v1", "val"),
        model_manifest=manifest,
        seed=6,
        batch_size=1,
    )
    assert [len(prediction) for prediction in predictions] == [1, 1, 1]
    assert custom_batches.samples == result.samples
    assert custom_batches.metrics["test/loss"] == sum(batch_losses) / 3
    assert scenario.data.loader.batch_size == original_batch


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda:0",
            marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable"),
        ),
    ],
)
def test_bounded_additional_objective_matches_independent_gradient(request_args, device):
    scenario = request_args["trusted_recipe"]
    scenario.training.optimizer = OptimizerSpec(factory="torch.optim:SGD", kwargs={})
    request_args["device"] = device
    request_args["budget"] = {"steps": 2}
    base = {name: tensor.clone() for name, tensor in request_args["initial_tensors"].items()}
    target = {name: tensor + 0.1 for name, tensor in base.items()}
    weight = 250.0

    def objective(parameters):
        assert all(parameter.device == torch.device(device) for parameter in parameters.values())
        return (
            weight
            / 2
            * sum(
                (parameter - target[name].to(parameter.device)).square().sum()
                for name, parameter in parameters.items()
            )
        )

    ordinary = local_fit(**request_args)
    zero = local_fit(
        **request_args, additional_objective=lambda p: next(iter(p.values())).sum() * 0
    )
    fitted = local_fit(**request_args, additional_objective=objective)

    reference = compile(scenario)
    reference.load_state_dict(base)
    optimizer = reference.create_optimizer()
    data = Rows().build()
    indices = request_args["sample_view"].indices
    for batch in (indices[:4], indices[4:]):
        features, labels = zip(*(data[index] for index in batch), strict=True)
        outputs, _ = reference(torch.stack(features), torch.stack(labels))
        outputs["bc_loss"].mean().backward()
        with torch.no_grad():
            for name, parameter in reference.named_parameters():
                assert parameter.grad is not None
                parameter.grad.add_(parameter - target[name], alpha=weight)
        optimizer.step()
        optimizer.zero_grad()

    assert fitted.metrics["train/loss/auxiliary"] > 0
    assert ordinary.provenance == zero.provenance
    assert any(
        not torch.equal(fitted.updated_tensors[name], zero.updated_tensors[name]) for name in base
    )
    for name, expected in reference.state_dict().items():
        torch.testing.assert_close(fitted.updated_tensors[name], expected)
        torch.testing.assert_close(
            request_args["initial_tensors"][name], base[name], rtol=0, atol=0
        )


def test_invalid_additional_objective_fails_before_source_reads(request_args):
    request_args["additional_objective"] = 1
    with pytest.raises(ValueError, match="Additional objective"):
        local_fit(**request_args)
    assert not RowDataset.reads


def test_additional_objective_sees_only_authorized_trainables(request_args, monkeypatch):
    import importlib

    state = request_args["initial_tensors"]
    names = tuple(dict(compile(request_args["trusted_recipe"]).named_parameters()))
    assert len(names) > 1
    selected = (names[0],)
    request_args["trainable_names"] = selected
    request_args["model_manifest"] = local_fit_manifest(
        request_args["trusted_recipe"], state, trainable_names=selected
    )
    seen = []

    def objective(parameters):
        seen.append(tuple(parameters))
        return sum(parameter.square().sum() for parameter in parameters.values())

    local_fit_module = importlib.import_module("nexuml.training.local_fit")
    apply_scope = local_fit_module._apply_trainable_scope
    scoped = []

    def record_scope(model, names):
        scoped.append(model)
        return apply_scope(model, names)

    monkeypatch.setattr(local_fit_module, "_apply_trainable_scope", record_scope)
    result = local_fit(**request_args, additional_objective=objective)
    assert len(scoped) == 2 and scoped[0] is not scoped[1]
    assert seen and all(names == selected for names in seen)
    for name in set(state) - set(selected):
        torch.testing.assert_close(result.updated_tensors[name], state[name], rtol=0, atol=0)


@pytest.mark.parametrize(
    "objective",
    [
        lambda p: torch.tensor(float("nan"), requires_grad=True),
        lambda p: torch.tensor(1.0, requires_grad=True),
        lambda p: torch.tensor(1),
        lambda p: sum((v - v.detach()).square().sum().sqrt() for v in p.values()),
    ],
)
def test_invalid_additional_objective_results_fail(request_args, objective):
    with pytest.raises(ValueError, match="Additional objective"):
        local_fit(**request_args, additional_objective=objective)


def test_each_bounded_fit_rechecks_base(request_args):
    first = local_fit(**request_args)
    second_args: dict[str, Any] = {
        **request_args,
        "initial_tensors": first.updated_tensors,
        "sample_view": SampleView("rows-v1", "train", (6, 5)),
    }
    with pytest.raises(ValueError, match="approved base"):
        local_fit(**second_args)
    second_args["model_manifest"] = local_fit_manifest(
        request_args["trusted_recipe"], first.updated_tensors
    )
    second = local_fit(**second_args)
    assert second.metrics["eligible_samples"] == 2
    assert second.provenance["model_manifest"]["base"] != first.provenance["model_manifest"]["base"]


def test_unsupported_scheduler_is_rejected_before_learning(request_args):
    scenario = request_args["trusted_recipe"]
    scenario.training.scheduler = SchedulerSpec(
        factory="torch.optim.lr_scheduler:ReduceLROnPlateau", kwargs={}
    )
    with pytest.raises(ValueError, match="epoch-stepped"):
        local_fit(**request_args)
    assert RowDataset.reads == []


def test_scheduler_progress_is_operation_relative(request_args):
    scenario = request_args["trusted_recipe"]
    scenario.training.scheduler = SchedulerSpec(
        factory="torch.optim.lr_scheduler:StepLR", kwargs={"step_size": 1, "gamma": 0.5}
    )
    first = local_fit(**request_args)
    state = first.updated_tensors
    next_args: dict[str, Any] = {
        **request_args,
        "initial_tensors": state,
        "model_manifest": local_fit_manifest(scenario, state),
    }
    second = local_fit(**next_args)
    schedule = first.provenance["lr_changes"]
    assert schedule == second.provenance["lr_changes"]
    assert [point["step"] for point in schedule] == [0, 2]
    assert schedule[0]["rates"][0] * 0.5 == schedule[1]["rates"][0]


def test_learning_rate_override_keeps_installed_recipe_defaults(request_args):
    optimizer = request_args["trusted_recipe"].training.optimizer
    settings = dict(optimizer.kwargs)
    control = local_fit(**request_args)
    override_rate = control.provenance["lr_changes"][0]["rates"][0] / 2
    overridden = local_fit(**request_args, learning_rate=override_rate)
    default_fit = local_fit(**request_args)
    assert optimizer.kwargs == settings
    assert overridden.provenance["lr_changes"][0]["rates"] == [override_rate]
    assert default_fit.provenance["lr_changes"] == control.provenance["lr_changes"]


def _configure_continuation(args, optimizer_name):
    scenario = args["trusted_recipe"]
    momentum = optimizer_name == "SGD"
    scenario.training.optimizer = OptimizerSpec(
        factory=f"torch.optim:{optimizer_name}",
        kwargs={"momentum": 0.8} if momentum else {},
    )
    scenario.training.scheduler = SchedulerSpec(
        factory="torch.optim.lr_scheduler:" + ("MultiStepLR" if momentum else "StepLR"),
        kwargs={"milestones": [1, 2], "gamma": 0.5} if momentum else {"step_size": 1, "gamma": 0.5},
    )
    scenario.data.loader.shuffle_train = optimizer_name != "Adam"


@pytest.mark.parametrize(
    "factory,settings,initial_factor",
    [
        ("StepLR", {"step_size": 2, "gamma": 0.5}, 1.0),
        ("ConstantLR", {"factor": 0.5, "total_iters": 5}, 0.5),
    ],
)
def test_optimizer_only_fit_keeps_moments_and_resets_scheduler(
    request_args, factory, settings, initial_factor
):
    scenario = request_args["trusted_recipe"]
    _configure_continuation(request_args, "AdamW")
    scenario.training.scheduler = SchedulerSpec(
        factory=f"torch.optim.lr_scheduler:{factory}", kwargs=settings
    )
    one_epoch: dict[str, Any] = {**request_args, "budget": {"epochs": 1}}
    history = SampleOptimizerHistory()
    first = local_fit(**one_epoch, sample_optimizer=history)
    previous = history.state_dict
    assert previous is not None
    assert {float(slot["step"]) for slot in previous["state"].values()} == {2.0}
    resumed_args: dict[str, Any] = {
        **one_epoch,
        "initial_tensors": first.updated_tensors,
        "model_manifest": local_fit_manifest(scenario, first.updated_tensors),
    }
    resumed = local_fit(**resumed_args, sample_optimizer=history)
    assert history.state_dict is not None
    assert {float(slot["step"]) for slot in history.state_dict["state"].values()} == {4.0}
    assert {float(slot["step"]) for slot in previous["state"].values()} == {2.0}
    expected_rate = previous["param_groups"][0]["lr"] * initial_factor
    assert history.state_dict["param_groups"][0]["lr"] == expected_rate
    assert resumed.provenance["optimizer_mode"] == "optimizer_continuation"
    assert resumed.provenance["lr_changes"] == [{"step": 0, "rates": [expected_rate]}]
    assert resumed.provenance["sampler_seed"] == first.provenance["sampler_seed"]
    wrong_order = SampleOptimizerHistory(previous, (("wrong",),), history.optimizer_type)
    with pytest.raises(ValueError, match="parameter order changed"):
        local_fit(**resumed_args, sample_optimizer=wrong_order)
    assert wrong_order.state_dict is previous


@pytest.mark.parametrize("keep_scheduler", [False, True])
def test_optimizer_history_rejects_changed_explicit_learning_rate(request_args, keep_scheduler):
    scenario = request_args["trusted_recipe"]
    _configure_continuation(request_args, "AdamW")
    history = SampleOptimizerHistory(keep_scheduler=keep_scheduler)
    one_epoch: dict[str, Any] = {**request_args, "budget": {"epochs": 1}}
    first = local_fit(**one_epoch, learning_rate=0.01, sample_optimizer=history)
    assert first.provenance["optimizer"] == "AdamW"
    assert first.provenance["scheduler"] == "StepLR"
    assert first.provenance["precision"] == "32-true"
    assert first.provenance["matmul_precision"] == "highest"
    previous = history.state_dict
    assert previous is not None
    assert previous["param_groups"][0]["lr"] == 0.005
    resumed_args: dict[str, Any] = {
        **one_epoch,
        "initial_tensors": first.updated_tensors,
        "model_manifest": local_fit_manifest(scenario, first.updated_tensors),
    }

    with pytest.raises(ValueError, match="learning rate differs from optimizer history"):
        local_fit(**resumed_args, learning_rate=0.02, sample_optimizer=history)
    assert history.state_dict is previous

    resumed = local_fit(**resumed_args, learning_rate=0.01, sample_optimizer=history)
    assert resumed.provenance["lr_changes"][0]["rates"] == [0.005]
    assert history.state_dict is not None
    assert {float(slot["step"]) for slot in history.state_dict["state"].values()} == {4.0}


def test_optimizer_history_stops_at_step_cap_before_epoch_tick(request_args):
    _configure_continuation(request_args, "AdamW")
    history = SampleOptimizerHistory()
    request_args["budget"] = {"epochs": 2, "steps": 2}
    fit = local_fit(**request_args, sample_optimizer=history)
    assert history.state_dict is not None
    assert fit.provenance["stop_reason"] == "step_limit"
    assert (
        history.state_dict["param_groups"][0]["lr"] == fit.provenance["lr_changes"][0]["rates"][0]
    )


@pytest.mark.parametrize(
    "factory,settings",
    [
        ("StepLR", {"step_size": 2, "gamma": 0.5}),
        ("MultiStepLR", {"milestones": [1, 2], "gamma": 0.5}),
        ("ConstantLR", {"factor": 0.5, "total_iters": 2}),
    ],
)
def test_optimizer_history_can_continue_epoch_scheduler(request_args, factory, settings):
    scenario = request_args["trusted_recipe"]
    _configure_continuation(request_args, "AdamW")
    scenario.data.loader.shuffle_train = False
    scenario.training.scheduler = SchedulerSpec(
        factory=f"torch.optim.lr_scheduler:{factory}", kwargs=settings
    )
    one_epoch: dict[str, Any] = {**request_args, "budget": {"epochs": 1}}
    history = SampleOptimizerHistory(keep_scheduler=True)
    first = local_fit(**one_epoch, sample_optimizer=history)
    assert history.scheduler_epoch == 1
    one_epoch.update(
        initial_tensors=first.updated_tensors,
        model_manifest=local_fit_manifest(scenario, first.updated_tensors),
    )
    second = local_fit(**one_epoch, sample_optimizer=history)
    control_history = SampleOptimizerHistory(keep_scheduler=True)
    control = local_fit(**request_args, sample_optimizer=control_history)

    assert history.scheduler_epoch == control_history.scheduler_epoch == 2
    torch.testing.assert_close(second.updated_tensors, control.updated_tensors, rtol=0, atol=0)
    torch.testing.assert_close(history.state_dict, control_history.state_dict, rtol=0, atol=0)


def test_segmented_sample_fit_matches_uninterrupted_epochs(request_args):
    _configure_continuation(request_args, "AdamW")
    recipe = request_args["trusted_recipe"]
    one_epoch: dict[str, Any] = {**request_args, "budget": {"epochs": 1}}
    first, checkpoint = fit_sample_checkpoint(**one_epoch, previous=None)
    resumed_args: dict[str, Any] = {
        **one_epoch,
        "initial_tensors": first.updated_tensors,
        "model_manifest": local_fit_manifest(recipe, first.updated_tensors),
        "seed": request_args["seed"] + 1,
    }
    resumed, successor = fit_sample_checkpoint(**resumed_args, previous=checkpoint)
    uninterrupted, control = fit_sample_checkpoint(**request_args, previous=None)

    torch.testing.assert_close(
        resumed.updated_tensors, uninterrupted.updated_tensors, rtol=0, atol=0
    )
    assert (successor.epochs, successor.steps) == (control.epochs, control.steps) == (2, 4)
    assert successor.state == control.state
    torch.testing.assert_close(successor.tensors, control.tensors, rtol=0, atol=0, equal_nan=False)


@pytest.mark.parametrize(
    ("optimizer_name", "device"),
    [
        ("Adam", "cpu"),
        ("AdamW", "cpu"),
        ("SGD", "cpu"),
        pytest.param(
            "AdamW",
            "cuda:0",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="requires one CUDA device"
            ),
        ),
    ],
)
def test_private_continuation_uses_new_base_and_keeps_cumulative_state(
    request_args, tmp_path, monkeypatch, optimizer_name, device
):
    from nexuml.training import sample_checkpoint_store

    _configure_continuation(request_args, optimizer_name)
    scenario = request_args["trusted_recipe"]
    args: dict[str, Any] = {
        **request_args,
        "budget": {"epochs": 1},
        "device": device,
        "model_manifest": local_fit_manifest(scenario, request_args["initial_tensors"]),
    }
    initial, checkpoint = fit_sample_checkpoint(**args, previous=None)
    original_moments = {name: tensor.clone() for name, tensor in checkpoint.tensors.items()}
    sibling_args: dict[str, Any] = {
        **args,
        "sample_view": SampleView("rows-v1", "train", (0, 2, 4)),
    }
    _, sibling = fit_sample_checkpoint(**sibling_args, previous=None)
    assert any(
        not torch.equal(tensor, sibling.tensors[name])
        for name, tensor in original_moments.items()
        if tensor.is_floating_point()
    )
    next_base = {name: tensor + 0.1 for name, tensor in initial.updated_tensors.items()}
    next_args: dict[str, Any] = {
        **args,
        "initial_tensors": next_base,
        "model_manifest": local_fit_manifest(scenario, next_base),
    }
    if optimizer_name == "AdamW":
        next_args["sample_view"] = SampleView("rows-v1", "train", (3, 5, 6, 0, 7))
    if optimizer_name == "SGD":
        next_args["budget"] = {"epochs": 2, "steps": 3}
    with monkeypatch.context() as patch:
        original_step = NexuLightningModule.training_step
        entered = []

        def capture_base(module, batch, batch_idx):
            if not entered:
                entered.append(
                    {
                        name: tensor.cpu().clone()
                        for name, tensor in module.pipeline.state_dict().items()
                    }
                )
            return original_step(module, batch, batch_idx)

        patch.setattr(NexuLightningModule, "training_step", capture_base)
        continued, successor = fit_sample_checkpoint(**next_args, previous=checkpoint)
    assert all(
        torch.equal(tensor, checkpoint.tensors[name]) for name, tensor in original_moments.items()
    )
    assert all(torch.equal(value, entered[0][name]) for name, value in next_base.items())
    store = NumericalCheckpointStore(tmp_path / "private")
    with pytest.raises(ValueError, match="not the selected version"):
        store.load("a" * 64)
    current = store.stage(checkpoint, expected_previous=None)
    store.promote(current, expected_previous=None)
    with monkeypatch.context() as patch:

        def partial_write(tensors, filename):
            Path(filename).write_bytes(b"partial")
            raise OSError("interrupted checkpoint write")

        patch.setattr(sample_checkpoint_store, "save_file", partial_write)
        with pytest.raises(OSError, match="interrupted checkpoint write"):
            store.stage(successor, expected_previous=current)
    assert store.load(current).steps == checkpoint.steps
    assert not list((store.root / "staged").iterdir())
    dropped = store.stage(successor, expected_previous=current)
    store.discard(dropped)
    store.discard(dropped)
    assert not list((store.root / "staged").iterdir())
    with monkeypatch.context() as patch:

        def cancel_fit(*args):
            raise KeyboardInterrupt

        patch.setattr(NexuLightningModule, "training_step", cancel_fit)
        with pytest.raises(KeyboardInterrupt):
            fit_sample_checkpoint(**next_args, previous=store.load(current))
    assert store.load(current).steps == checkpoint.steps
    assert not list((store.root / "staged").iterdir())
    save_file(next_base, str(tmp_path / "new-base.safetensors"))
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
from pathlib import Path
from safetensors.torch import load_file, save_file
from nexuml.training import (
    NumericalCheckpointStore, SampleView, fit_sample_checkpoint, local_fit_manifest,
)
from test_sample_fit import _configure_continuation, _sample_request

root, previous, optimizer_name, device = Path(sys.argv[1]), *sys.argv[2:]
args = _sample_request(root)
_configure_continuation(args, optimizer_name)
recipe = args["trusted_recipe"]
base = load_file(str(root / "new-base.safetensors"))
args.update(
    initial_tensors=base,
    model_manifest=local_fit_manifest(recipe, base),
    budget={"epochs": 2, "steps": 3} if optimizer_name == "SGD" else {"epochs": 1},
    device=device,
)
if optimizer_name == "AdamW":
    args["sample_view"] = SampleView("rows-v1", "train", (3, 5, 6, 0, 7))
store = NumericalCheckpointStore(root / "private")
result, successor = fit_sample_checkpoint(**args, previous=store.load(previous))
save_file(result.updated_tensors, str(root / "restored.safetensors"))
store.stage(successor, expected_previous=previous)
""",
            str(tmp_path),
            current,
            optimizer_name,
            device,
        ],
        cwd=Path(__file__).resolve().parent,
        env={**os.environ, "OMP_NUM_THREADS": "2"},
        check=True,
        timeout=45,
    )
    restored = load_file(str(tmp_path / "restored.safetensors"))
    candidate = store.stage(successor, expected_previous=current)
    assert {directory.name for directory in (store.root / "staged").iterdir()} == {candidate}
    with monkeypatch.context() as patch:

        def interrupted_selection(source, destination):
            assert destination.name == "current"
            raise OSError("interrupted checkpoint promotion")

        patch.setattr(sample_checkpoint_store.os, "replace", interrupted_selection)
        with pytest.raises(OSError, match="interrupted checkpoint promotion"):
            store.promote(candidate, expected_previous=current)
    assert store.load(current).steps == checkpoint.steps
    store.promote(candidate, expected_previous=current)
    reset = local_fit(**next_args)
    assert continued.metrics["optimizer_steps"] == (3 if optimizer_name == "SGD" else 2)
    assert (checkpoint.epochs, checkpoint.steps) == (1, 2)
    assert successor.steps == checkpoint.steps + continued.metrics["optimizer_steps"]
    assert continued.provenance["optimizer_mode"] == "private_continuation"
    assert continued.provenance["model_manifest"]["base"] == next_args["model_manifest"]["base"]
    assert continued.provenance["lr_changes"][0]["rates"] == [
        initial.provenance["lr_changes"][0]["rates"][0] * 0.5
    ]
    assert continued.updated_tensors.keys() == next_base.keys()
    assert all(
        torch.equal(tensor, restored[name]) for name, tensor in continued.updated_tensors.items()
    )
    assert any(
        not torch.equal(tensor, reset.updated_tensors[name])
        for name, tensor in continued.updated_tensors.items()
    )
    with pytest.raises(ValueError, match="checkpoint profile"):
        fit_sample_checkpoint(**next_args, previous=replace(checkpoint, contract_sha256="changed"))
    with pytest.raises(ValueError, match="checkpoint profile"):
        fit_sample_checkpoint(**next_args, previous=replace(checkpoint, profile="older"))
    with pytest.raises(ValueError, match="implementation changed"):
        fit_sample_checkpoint(
            **next_args, previous=replace(checkpoint, implementation_sha256="changed")
        )
    with pytest.raises(ValueError, match="Invalid private sample numerical state"):
        fit_sample_checkpoint(
            **next_args,
            previous=replace(checkpoint, tensors={**checkpoint.tensors, "unused": torch.empty(0)}),
        )
    tensors = dict(checkpoint.tensors)
    state = {key: _unpack(value, tensors) for key, value in checkpoint.state.items()}
    slots = state["optimizer"]["state"]
    assert len(slots) > 1
    del slots[next(iter(slots))]
    damaged = {}
    state = {key: _pack(value, damaged) for key, value in state.items()}
    with pytest.raises(ValueError, match="Invalid private sample numerical state"):
        fit_sample_checkpoint(
            **next_args, previous=replace(checkpoint, state=state, tensors=damaged)
        )

    committed = store.load(candidate)
    assert (committed.epochs, committed.steps) == (successor.epochs, successor.steps)
    assert committed.state == successor.state
    store.promote(candidate, expected_previous=current)
    store.discard(candidate)
    assert store.load(candidate).steps == successor.steps
    with pytest.raises(ValueError, match="not the selected version"):
        store.load(current)
    corrupt = store.root / "committed" / candidate / "state.safetensors"
    corrupt.write_bytes(b"partial")
    with pytest.raises(ValueError, match="checkpoint tensors changed"):
        store.load(candidate)


def test_private_continuation_rejects_an_invalid_budget_before_data_reads(request_args):
    request_args["budget"] = {"steps": 0}
    with pytest.raises(ValueError, match="budget must be a positive integer"):
        fit_sample_checkpoint(**request_args, previous=None)
    assert RowDataset.reads == []


def test_private_continuation_binds_additional_objective_before_data_reads(request_args):
    def objective(parameters):
        return next(iter(parameters.values())).square().mean()

    with pytest.raises(ValueError, match="compatibility identity"):
        fit_sample_checkpoint(**request_args, previous=None, additional_objective=objective)
    _, checkpoint = fit_sample_checkpoint(
        **request_args, previous=None, additional_objective=objective, additional_objective_id="l2"
    )
    RowDataset.reads.clear()
    with pytest.raises(ValueError, match="checkpoint profile"):
        fit_sample_checkpoint(
            **request_args,
            previous=checkpoint,
            additional_objective=objective,
            additional_objective_id="different-objective",
        )
    assert RowDataset.reads == []


def test_unqualified_model_buffers_are_rejected_before_optimization(request_args, monkeypatch):
    import importlib

    def with_buffer(scenario):
        pipeline = compile(scenario)
        pipeline.register_buffer("running_state", torch.zeros(1))
        return pipeline

    for path in ("nexuml.training.local_fit", "nexuml.training.lightning"):
        monkeypatch.setattr(importlib.import_module(path), "compile", with_buffer)
    scenario = request_args["trusted_recipe"]
    state = with_buffer(scenario).state_dict()
    request_args["initial_tensors"] = state
    request_args["model_manifest"] = local_fit_manifest(scenario, state)
    monkeypatch.setattr(NexuSession, "fit", lambda _: pytest.fail("unqualified fit started"))
    with pytest.raises(ValueError, match="unqualified model buffers"):
        local_fit(**request_args)


@pytest.mark.parametrize("changes", [False, True])
def test_sample_fit_enforces_declared_immutable_layer_buffers(request_args, monkeypatch, changes):
    import importlib

    def with_buffer(scenario):
        pipeline = compile(scenario)
        _, _, layer = next(iter(pipeline.iter_layers()))
        monkeypatch.setattr(type(layer), "sample_immutable_buffers", ("calibration",))
        layer.register_buffer("calibration", torch.tensor(2.0))
        return pipeline

    for path in ("nexuml.training.local_fit", "nexuml.training.lightning"):
        monkeypatch.setattr(importlib.import_module(path), "compile", with_buffer)
    scenario = request_args["trusted_recipe"]
    state = with_buffer(scenario).state_dict()
    name = next(name for name in state if name.endswith(".calibration"))
    request_args["initial_tensors"] = state
    request_args["model_manifest"] = local_fit_manifest(scenario, state)
    train_step = NexuLightningModule.training_step

    def apply_buffer(module, batch, batch_idx):
        _, _, layer = next(iter(module.pipeline.iter_layers()))
        calibration = dict(layer.named_buffers())["calibration"]
        if changes:
            calibration.add_(1)
        x, y = batch
        x = x.apply(lambda tensor: tensor * calibration)
        return train_step(module, (x, y), batch_idx)

    monkeypatch.setattr(NexuLightningModule, "training_step", apply_buffer)
    if changes:
        with pytest.raises(ValueError, match="changed a tensor outside the shared trainable scope"):
            local_fit(**request_args)
    else:
        result = local_fit(**request_args)
        assert torch.equal(result.updated_tensors[name], state[name])
        request_args["initial_tensors"] = {**state, name: torch.tensor(3.0)}
        with pytest.raises(ValueError, match="must match the installed immutable model buffers"):
            local_fit(**request_args)
    assert state[name] == 2


@pytest.mark.parametrize("mutation", [None, "shape", "dtype"])
def test_sample_fit_separates_local_and_returned_buffers(request_args, monkeypatch, mutation):
    import importlib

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
        buffers = dict(layer.named_buffers())
        before.append((int(buffers["visits"]), float(buffers["scale"])))
        buffers["visits"].add_(1)
        buffers["scale"].add_(1)
        if mutation == "shape":
            layer.visits = buffers["visits"].reshape(1)
        elif mutation == "dtype":
            layer.visits = buffers["visits"].float()
        x, y = batch
        x = x.apply(lambda tensor: tensor * buffers["scale"])
        return train_step(module, (x, y), batch_idx)

    monkeypatch.setattr(NexuLightningModule, "training_step", update_buffers)
    args: dict[str, Any] = {
        **request_args,
        "initial_tensors": base,
        "model_manifest": manifest,
        "budget": {"epochs": 1},
    }
    if mutation is not None:
        with pytest.raises(ValueError, match="Model tensor shape, dtype, layout or finiteness"):
            fit_sample_checkpoint(**args, previous=None)
        return
    initial, checkpoint = fit_sample_checkpoint(**args, previous=None)
    assert before == [(0, 2), (1, 3)]
    assert initial.updated_tensors[visits] == 0
    assert initial.updated_tensors[scale] == 4
    state = {**initial.updated_tensors, scale: torch.tensor(11.0)}
    manifest = local_fit_manifest(scenario, state, sample_scope=scope)
    before.clear()
    resumed_args: dict[str, Any] = {**args, "initial_tensors": state, "model_manifest": manifest}
    resumed, successor = fit_sample_checkpoint(**resumed_args, previous=checkpoint)
    assert before == [(2, 11), (3, 12)]
    assert resumed.updated_tensors[visits] == 0
    assert resumed.updated_tensors[scale] == 13
    assert _unpack(successor.state["local_buffers"], dict(successor.tensors))[visits] == 4
    with pytest.raises(ValueError, match="installed immutable model buffers"):
        local_fit_manifest(scenario, {**state, visits: torch.tensor(9)}, sample_scope=scope)

    snapshot = resumed.updated_tensors
    val = SampleScope(scope.source_revision, "val")
    inference_buffers = []
    test_step = NexuLightningModule.test_step

    def observe_snapshot(module, batch, batch_idx):
        buffers = dict(module.pipeline.named_buffers())
        inference_buffers.append((int(buffers[visits]), float(buffers[scale])))
        return test_step(module, batch, batch_idx)

    monkeypatch.setattr(NexuLightningModule, "test_step", observe_snapshot)
    evaluation = evaluate_view(
        scenario,
        snapshot,
        SampleView(scope.source_revision, "val", (1, 0)),
        sample_scope=val,
        model_manifest=local_fit_manifest(scenario, snapshot, sample_scope=val),
        seed=3,
    )
    assert evaluation.samples == 2
    assert before == [(2, 11), (3, 12)]
    assert inference_buffers == [(0, 13)]

    incompatible = {**checkpoint.state, "local_buffers": ["dict", []]}
    with pytest.raises(ValueError, match="Invalid private sample numerical state"):
        fit_sample_checkpoint(**args, previous=replace(checkpoint, state=incompatible))


@pytest.mark.parametrize(
    ("policy", "immutable", "tensor"),
    [
        ("local", ("value",), torch.tensor(0)),
        ("unknown", (), torch.tensor(0)),
        ("returned", (), torch.tensor(0)),
        ("returned", (), torch.tensor(0.0, requires_grad=True)),
    ],
)
def test_sample_manifest_rejects_unqualified_buffer_roles(
    request_args, monkeypatch, policy, immutable, tensor
):
    import importlib

    def with_buffer(scenario):
        pipeline = compile(scenario)
        _, _, layer = next(iter(pipeline.iter_layers()))
        monkeypatch.setattr(type(layer), "sample_immutable_buffers", immutable)
        monkeypatch.setattr(type(layer), "sample_mutable_buffers", {"value": policy})
        layer.register_buffer("value", tensor)
        return pipeline

    monkeypatch.setattr(
        importlib.import_module("nexuml.training.local_fit"), "compile", with_buffer
    )
    scenario = request_args["trusted_recipe"]
    with pytest.raises(ValueError, match="Sample (buffer declarations|mutable buffers)"):
        local_fit_manifest(
            scenario, with_buffer(scenario).state_dict(), sample_scope=request_args["sample_scope"]
        )


@pytest.mark.parametrize("error", [RuntimeError, KeyboardInterrupt])
def test_interrupted_fit_releases_session_and_does_not_change_base(
    request_args, monkeypatch, error
):
    owned = []
    original = NexuLightningModule.training_step
    base = {name: tensor.clone() for name, tensor in request_args["initial_tensors"].items()}

    def interrupt(module, batch, batch_idx):
        assert torch.get_float32_matmul_precision() == "highest"
        if batch_idx == 1:
            owned.extend((weakref.ref(module), weakref.ref(module.trainer.datamodule)))
            raise error("interrupted operation")
        return original(module, batch, batch_idx)

    monkeypatch.setattr(NexuLightningModule, "training_step", interrupt)
    original_precision = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision("medium")
        with pytest.raises(error):
            local_fit(**request_args)
        assert torch.get_float32_matmul_precision() == "medium"
    finally:
        torch.set_float32_matmul_precision(original_precision)
    gc.collect()
    assert len(owned) == 2 and all(value() is None for value in owned)
    assert all(
        torch.equal(tensor, request_args["initial_tensors"][name]) for name, tensor in base.items()
    )
