"""CPU regression tests for bounded sample continuation."""

import importlib
import pickle
from collections.abc import Mapping
from dataclasses import replace
from typing import Any, TypedDict

import pandas as pd
import pytest
import torch
from tensordict import TensorDict
from torch.utils.data import Dataset

from nexuml.core.compiler import compile
from nexuml.core.components import DataSourceDefinition
from nexuml.core.discovery import data_source
from nexuml.core.types import DatasetSpec, OptimizerSpec, ScenarioSpec, SchedulerSpec
from nexuml.data.dataset import NexuDataset
from nexuml.training import (
    FitBudget,
    FitHistory,
    NexuSession,
    NumericalCheckpointStore,
    NumericalStart,
    SampleAssignment,
    SampleCheckpoint,
    SampleEvaluation,
    SampleOptimizerHistory,
    SampleScope,
    SampleView,
    evaluate_view,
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
def request_args(tmp_path) -> SampleFitArgs:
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


def _fit_sample(
    args: SampleFitArgs, history: FitHistory, assignment: SampleAssignment | None = None
):
    if assignment is None:
        assignment = SampleAssignment(args["sample_scope"], args["sample_view"])
    result = NexuSession(args["trusted_recipe"]).fit_once(
        assignment,
        start=NumericalStart(args["initial_tensors"], args["model_manifest"]),
        budget=FitBudget(**args["budget"]),
        seed=args["seed"],
        device="cpu",
        history=history,
    )
    checkpoint = result.history
    assert isinstance(checkpoint, SampleCheckpoint)
    return result, checkpoint


def test_sample_public_types_keep_their_serialized_import_paths(request_args):
    module = importlib.import_module("nexuml.training.local_fit")
    assert module.SampleScope is SampleScope
    assert module.SampleView is SampleView
    assert module.SampleEvaluation is SampleEvaluation
    for key in ("sample_view", "sample_scope"):
        value = request_args[key]
        assert pickle.loads(pickle.dumps(value)) == value
    one: SampleFitArgs = {**request_args, "budget": {"epochs": 1}}
    _, checkpoint = _fit_sample(one, FitHistory())
    assert checkpoint.profile == "sample-state-v3"


@pytest.mark.parametrize("ids", [[1, 0], [False, 1]])
def test_optimizer_state_rejects_invalid_parameter_ids(ids):
    from nexuml.training.sample_continuation import _validate_optimizer_state

    parameters = [torch.nn.Parameter(torch.ones(2)) for _ in range(2)]
    optimizer = torch.optim.Adam(parameters)
    saved = optimizer.state_dict()
    saved["param_groups"][0]["params"] = ids
    with pytest.raises(ValueError, match="parameter IDs"):
        _validate_optimizer_state(optimizer, saved, allow_empty=True)


class ShiftTargets(Dataset):
    def __init__(self, source):
        self.source = source

    def __len__(self):
        return len(self.source)

    def __getitem__(self, index):
        inputs, targets = self.source[index]
        targets["action"].add_(1 + torch.rand(()))
        return inputs, targets


@pytest.mark.parametrize("shuffle", [False, True])
def test_training_only_transform_preserves_order_budget_and_retry(
    request_args: SampleFitArgs, monkeypatch, shuffle
):
    from nexuml.training import SampleViewTransform

    rows = {}
    get_row = RowDataset.__getitem__

    def shared_row(dataset, index):
        row = int(dataset.meta.iloc[index]["row"])
        if row not in rows:
            rows[row] = get_row(dataset, index)
        return rows[row]

    monkeypatch.setattr(RowDataset, "__getitem__", shared_row)
    batches = []
    train_step = NexuLightningModule.training_step

    def observe(module, batch, batch_idx):
        inputs, targets = batch
        batches.append((inputs["observation"].clone(), targets["action"].clone()))
        return train_step(module, batch, batch_idx)

    def fit(options, **kwargs):
        batches.clear()
        return local_fit(**options, **kwargs), list(batches)

    monkeypatch.setattr(NexuLightningModule, "training_step", observe)
    scenario = request_args["trusted_recipe"]
    scenario.data.loader.shuffle_train = shuffle
    args = {
        **_next_args(request_args, request_args["initial_tensors"]),
        "budget": {"epochs": 2, "steps": 4},
        "batch_size": 2,
        "sampler_seed": 77,
    }
    val = SampleView("rows-v1", "val", (2, 0))
    val_scope = SampleScope("rows-v1", "val")

    def evaluate_base():
        return evaluate_view(
            scenario,
            request_args["initial_tensors"],
            val,
            sample_scope=val_scope,
            model_manifest=local_fit_manifest(
                scenario, request_args["initial_tensors"], sample_scope=val_scope
            ),
            seed=19,
        )

    evaluation = evaluate_base()
    plain, plain_batches = fit(args)
    transform: SampleViewTransform = ShiftTargets
    changed, changed_batches = fit(args, sample_view_transform=transform)
    retry, retry_batches = fit(args, sample_view_transform=transform)
    assert set(rows) == {1, 2, 3, 4, 7, 9, 11}
    for inputs, targets in rows.values():
        torch.testing.assert_close(targets["action"], inputs["observation"] * 0.3)
    assert evaluate_base() == evaluation
    assert evaluation.samples == 2
    if not shuffle:
        assert [round(float(row[0]) * 10) for inputs, _ in changed_batches for row in inputs] == [
            7,
            2,
            4,
            1,
            3,
            7,
            2,
        ]
    torch.testing.assert_close(
        [inputs for inputs, _ in plain_batches],
        [inputs for inputs, _ in changed_batches],
        rtol=0,
        atol=0,
    )
    rng = torch.Generator().manual_seed(request_args["seed"])
    for (_, original), (_, updated) in zip(plain_batches, changed_batches, strict=True):
        offsets = torch.stack([1 + torch.rand((), generator=rng) for _ in original])
        torch.testing.assert_close(updated, original + offsets[:, None], rtol=0, atol=0)
    assert any(
        not torch.equal(plain.updated_tensors[k], changed.updated_tensors[k])
        for k in plain.updated_tensors
    )
    assert changed.metrics == retry.metrics
    assert changed.provenance == retry.provenance
    torch.testing.assert_close(retry_batches, changed_batches, rtol=0, atol=0)
    torch.testing.assert_close(retry.updated_tensors, changed.updated_tensors, rtol=0, atol=0)
    for result in (plain, changed):
        assert result.metrics["eligible_samples"] == 5
        assert result.metrics["consumed_samples"] == 7
        assert result.metrics["optimizer_steps"] == 4
        assert result.provenance["sampler_seed"] == 77
        assert result.provenance["data_hash"] == request_args["sample_view"].sha256
        assert result.provenance["stop_reason"] == "step_limit"
    epoch_limited, _ = fit(
        {**args, "budget": {"epochs": 1, "steps": 100}}, sample_view_transform=transform
    )
    assert epoch_limited.provenance["stop_reason"] == "epoch_limit"
    assert epoch_limited.metrics["consumed_samples"] == 5
    assert epoch_limited.metrics["optimizer_steps"] == 3


def test_sample_transform_rejects_unsupported_view_changes(request_args, monkeypatch):
    from torch.utils.data import Subset

    def forbidden(*args, **kwargs):
        pytest.fail("incompatible transform reached numerical training")

    monkeypatch.setattr(NexuLightningModule, "training_step", forbidden)
    with pytest.raises(ValueError, match="callable"):
        local_fit(**request_args, sample_view_transform=object())
    with pytest.raises(ValueError, match="approved row count"):
        local_fit(**request_args, sample_view_transform=lambda view: Subset(view, [0]))
    with pytest.raises(ValueError, match="indexed dataset"):
        local_fit(**request_args, sample_view_transform=lambda _: iter([0]))
    with pytest.raises(ValueError, match="authorized train view"):
        local_fit(
            **{**request_args, "sample_scope": None, "sample_view": None},
            sample_view_transform=forbidden,
        )
    with pytest.raises(ValueError, match="unauthorized index"):
        local_fit(
            **{**request_args, "sample_scope": SampleScope("rows-v1", "train", frozenset({1}))},
            sample_view_transform=forbidden,
        )


def test_private_transformed_sample_resume_binds_transform_identity(
    request_args, tmp_path, monkeypatch
):
    one: SampleFitArgs = {**request_args, "budget": {"epochs": 1}}
    assignment = SampleAssignment(
        one["sample_scope"], one["sample_view"], transform=ShiftTargets, transform_id="shift-v1"
    )

    first, checkpoint = _fit_sample(one, FitHistory(), assignment)
    store = NumericalCheckpointStore(tmp_path / "transformed")
    saved = store.stage(checkpoint, expected_previous=None)
    store.promote(saved, expected_previous=None)
    rebound: SampleFitArgs = {**_next_args(one, first.tensors), "seed": 123}
    resumed, successor = _fit_sample(rebound, FitHistory(previous=store.load(saved)), assignment)
    retry, retry_checkpoint = _fit_sample(
        rebound, FitHistory(previous=store.load(saved)), assignment
    )
    uninterrupted, control_checkpoint = _fit_sample(request_args, FitHistory(), assignment)
    assert retry.provenance == resumed.provenance
    assert successor.steps == retry_checkpoint.steps == control_checkpoint.steps == 4
    assert successor.epochs == retry_checkpoint.epochs == control_checkpoint.epochs == 2
    assert successor.profile == "sample-state-v3"
    assert successor.state == retry_checkpoint.state == control_checkpoint.state
    torch.testing.assert_close(successor.tensors, retry_checkpoint.tensors, rtol=0, atol=0)
    torch.testing.assert_close(successor.tensors, control_checkpoint.tensors, rtol=0, atol=0)
    torch.testing.assert_close(resumed.tensors, uninterrupted.tensors, rtol=0, atol=0)
    plain, plain_checkpoint = _fit_sample(one, FitHistory())
    assert not all(torch.equal(first.tensors[k], plain.tensors[k]) for k in first.tensors)

    def forbidden(*args, **kwargs):
        pytest.fail("incompatible transform reached the sample source")

    monkeypatch.setattr(Rows, "build", forbidden)
    for prior, transform, identity in [
        (checkpoint, None, None),
        (checkpoint, ShiftTargets, "shift-v2"),
        (plain_checkpoint, ShiftTargets, "shift-v1"),
    ]:
        with pytest.raises(ValueError, match="Incompatible private sample checkpoint"):
            _fit_sample(
                rebound,
                FitHistory(previous=prior),
                replace(assignment, transform=transform, transform_id=identity),
            )
    for transform, identity in [
        (ShiftTargets, None),
        (None, "shift-v1"),
        (ShiftTargets, " "),
    ]:
        with pytest.raises(ValueError, match="transform requires a compatibility identity"):
            _fit_sample(
                one, FitHistory(), replace(assignment, transform=transform, transform_id=identity)
            )


def test_legacy_sample_history_reuses_checkpoint_without_changing_worker_scope(request_args):
    scenario = request_args["trusted_recipe"]
    scenario.training.accelerator = "gpu"
    scenario.training.devices = 2
    session = NexuSession(scenario)
    assignment = SampleAssignment(
        request_args["sample_scope"],
        request_args["sample_view"],
        transform=ShiftTargets,
        transform_id="shift-v1",
    )
    start = NumericalStart(request_args["initial_tensors"], request_args["model_manifest"])
    first = session.fit_once(
        assignment,
        start=start,
        budget=FitBudget(steps=1),
        seed=request_args["seed"],
        device="cpu",
        history=FitHistory.for_legacy_dataset(),
        use_worker_device=True,
    )
    predecessor = first.history
    assert isinstance(predecessor, SampleCheckpoint)
    assert (predecessor.steps, predecessor.epochs) == (1, 0)
    assert predecessor.state["batch_cursor"][1][-1] == 1
    assert first.metrics["consumed_samples"] == 4
    settings = {
        "start": start.with_tensors(first.tensors),
        "budget": FitBudget(steps=1),
        "seed": request_args["seed"],
        "device": "cpu",
    }
    history = FitHistory.for_legacy_dataset(previous=predecessor)
    with pytest.raises(ValueError, match="explicit placement"):
        session.fit_once(assignment, history=history, **settings)
    with pytest.raises(ValueError, match="no private trainables"):
        session.fit_once(
            assignment,
            history=FitHistory.for_legacy_dataset(private_trainable_names=("private",)),
            use_worker_device=True,
            **settings,
        )
    with pytest.raises(ValueError, match="Incompatible private sample checkpoint"):
        session.fit_once(
            replace(assignment, transform_id="shift-v2"),
            history=history,
            use_worker_device=True,
            **settings,
        )
    result = session.fit_once(assignment, history=history, use_worker_device=True, **settings)

    # This is an uninterrupted typed control, not a reference from the retired wrapper.
    control = session.fit_once(
        assignment,
        start=start,
        budget=FitBudget(steps=2),
        seed=request_args["seed"],
        device="cpu",
        history=FitHistory.for_legacy_dataset(),
        use_worker_device=True,
    )
    successor = control.history
    assert isinstance(successor, SampleCheckpoint)
    assert isinstance(result.history, SampleCheckpoint)
    assert (
        (result.history.steps, result.history.epochs)
        == (successor.steps, successor.epochs)
        == (
            2,
            1,
        )
    )
    assert result.history.state["batch_cursor"][1][-1] == 0
    assert result.metrics["consumed_samples"] == 1
    assert control.metrics["consumed_samples"] == 5
    assert result.provenance["sampler_seed"] is None
    assert result.history.contract_sha256 == successor.contract_sha256
    assert result.history.state == successor.state
    assert (scenario.training.accelerator, scenario.training.devices) == ("gpu", 2)
    torch.testing.assert_close(result.history.tensors, successor.tensors, rtol=0, atol=0)
    torch.testing.assert_close(result.tensors, control.tensors, rtol=0, atol=0)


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
    first, checkpoint = _fit_sample(one, FitHistory())
    assigned = {name: tensor + 0.1 for name, tensor in first.tensors.items()}
    starts = []
    train_step = NexuLightningModule.training_step

    def observe(module, batch, batch_idx):
        if not starts:
            starts.append(
                {name: value.clone() for name, value in module.pipeline.state_dict().items()}
            )
        return train_step(module, batch, batch_idx)

    monkeypatch.setattr(NexuLightningModule, "training_step", observe)
    resumed, successor = _fit_sample(
        _next_args(one, assigned),
        FitHistory(previous=checkpoint),
        SampleAssignment(one["sample_scope"], one["sample_view"], sampler_seed=987),
    )
    torch.testing.assert_close(starts[0], assigned, rtol=0, atol=0)
    assert successor.steps > checkpoint.steps
    assert first.provenance["sampler_seed"] == one["seed"]
    assert resumed.provenance["sampler_seed"] is None
    with pytest.raises(ValueError, match="Invalid private sample numerical state"):
        _fit_sample(
            _next_args(one, assigned),
            FitHistory(
                previous=replace(checkpoint, state={**checkpoint.state, "scheduler": ["dict", []]})
            ),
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
    first, checkpoint = _fit_sample(one, FitHistory())
    store = NumericalCheckpointStore(tmp_path / "private")
    version = store.stage(checkpoint, expected_previous=None)
    store.promote(version, expected_previous=None)
    second, successor = _fit_sample(
        _next_args(one, first.tensors), FitHistory(previous=store.load(version))
    )
    control, control_checkpoint = _fit_sample(request_args, FitHistory())
    assert (successor.epochs, successor.steps) == (
        control_checkpoint.epochs,
        control_checkpoint.steps,
    )
    torch.testing.assert_close(second.tensors, control.tensors, rtol=0, atol=0)
    assert successor.state == control_checkpoint.state
    torch.testing.assert_close(successor.tensors, control_checkpoint.tensors, rtol=0, atol=0)


@pytest.mark.parametrize(("field", "value"), [("gamma", 0.9), ("step_size", 2), ("last_epoch", -1)])
def test_private_resume_rejects_scheduler_drift(request_args, field, value):
    one: SampleFitArgs = {**request_args, "budget": {"epochs": 1}}
    first, checkpoint = _fit_sample(one, FitHistory())
    tag, entries = checkpoint.state["scheduler"]
    changed = [[key, value if key == field else current] for key, current in entries]
    with pytest.raises(ValueError, match="Invalid private sample numerical state"):
        _fit_sample(
            _next_args(one, first.tensors),
            FitHistory(
                previous=replace(
                    checkpoint, state={**checkpoint.state, "scheduler": [tag, changed]}
                )
            ),
        )


def test_private_store_bounds_large_parameter_inventory(request_args, tmp_path):
    _, checkpoint = _fit_sample(request_args, FitHistory())
    store = NumericalCheckpointStore(tmp_path / "private")
    names = [f"encoder.layers.{index}.attention.projection.weight" for index in range(1600)]
    state = {**checkpoint.state, "parameter_order": ["tuple", [["tuple", names]]]}
    version = store.stage(replace(checkpoint, state=state), expected_previous=None)
    store.promote(version, expected_previous=None)
    assert store.load(version).state == state

    oversized = {**state, "parameter_order": ["tuple", [["tuple", names * 16]]]}
    with pytest.raises(ValueError, match="metadata exceeds"):
        store.stage(replace(checkpoint, state=oversized), expected_previous=version)
    assert store.load(version).state == state


def test_private_checkpoint_rejects_unsupported_scheduler_before_training(
    request_args, monkeypatch
):
    scenario = request_args["trusted_recipe"]
    scenario.training.scheduler = SchedulerSpec(
        factory="torch.optim.lr_scheduler:CosineAnnealingWarmRestarts", kwargs={"T_0": 4}
    )
    request_args = _next_args(request_args, request_args["initial_tensors"])

    def forbidden(*args, **kwargs):
        pytest.fail("unsupported scheduler reached numerical training")

    with monkeypatch.context() as guard:
        guard.setattr(NexuLightningModule, "training_step", forbidden)
        with pytest.raises(ValueError, match="Private sample checkpoints require"):
            _fit_sample(request_args, FitHistory())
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
    first, checkpoint = _fit_sample(args, FitHistory())
    assert before == [(0, 2), (1, 3)]
    assert first.tensors[visits] == 0
    assert first.tensors[scale] == 4
    assigned = {**first.tensors, scale: torch.tensor(11.0)}
    before.clear()
    second, successor = _fit_sample(_next_args(args, assigned), FitHistory(previous=checkpoint))
    assert before == [(2, 11), (3, 12)]
    assert second.tensors[visits] == 0
    assert second.tensors[scale] == 13
    assert second.provenance["optimizer_mode"] == "private_continuation"
    incompatible = {**successor.state, "local_buffers": ["dict", []]}
    with pytest.raises(ValueError, match="Invalid private sample numerical state"):
        _fit_sample(
            _next_args(args, assigned), FitHistory(previous=replace(successor, state=incompatible))
        )
