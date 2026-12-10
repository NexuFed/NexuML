"""Bounded sample-view contracts through the production NexuSession path."""

import gc
import random
import weakref

import numpy as np
import pandas as pd
import pytest
import torch
from tensordict import TensorDict
from test_local_fit import recipe

from nexuml.core.compiler import compile
from nexuml.core.components import DataSourceDefinition
from nexuml.core.discovery import data_source
from nexuml.core.types import DatasetSpec, SchedulerSpec
from nexuml.data.dataset import NexuDataset
from nexuml.training import NexuSession, SampleScope, SampleView, evaluate_view, local_fit
from nexuml.training import local_fit_manifest
from nexuml.training.lightning import NexuLightningModule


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
        row = int(self.meta.iloc[index]["row"])
        self.reads.append(row)
        observation = torch.tensor([row / 10, 1.0])
        return TensorDict({"observation": observation}, []), TensorDict(
            {"action": observation * 0.3}, []
        )


@pytest.fixture
def request_args(tmp_path):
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
            local_fit(**{**request_args, "sample_scope": scope})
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


def test_snapshot_metrics_match_direct_test_and_do_not_advance_rng(
    request_args, tmp_path, monkeypatch
):
    scenario = request_args["trusted_recipe"]
    fitted = local_fit(**request_args)
    snapshot = fitted.updated_tensors
    next_args = {
        **request_args,
        "initial_tensors": snapshot,
        "model_manifest": local_fit_manifest(scenario, snapshot),
    }
    without_evaluation = local_fit(**next_args)
    manifest = local_fit_manifest(scenario, snapshot, global_version="accepted-1")
    view = SampleView("rows-v1", "val", (2, 0, 1))
    python_rng = random.getstate()
    numpy_rng = np.random.get_state()
    torch_rng = torch.random.get_rng_state()
    predictions = []
    original_eval = NexuLightningModule._run_eval_batch

    def observe_prediction(module, x, y):
        predictions.append(x["prediction"].detach().clone())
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
        global_version="accepted-1",
    )
    assert RowDataset.reads == [11, 11, 9, 10]
    assert result.samples == 3
    assert result.provenance["base"] == manifest["base"]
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
    assert result.metrics["test/loss"] == pytest.approx(expected["test/loss"])
    torch.testing.assert_close(predictions[0], predictions[1][list(view.indices)])


def test_bounded_session_rechecks_base_and_closes(request_args):
    scenario = request_args.pop("trusted_recipe")
    request_args["view"] = request_args.pop("sample_view")
    with NexuSession.bounded(scenario) as session:
        first = session.fit_view(**request_args)
        second_args = {
            **request_args,
            "initial_tensors": first.updated_tensors,
            "view": SampleView("rows-v1", "train", (6, 5)),
        }
        with pytest.raises(ValueError, match="approved base"):
            session.fit_view(**second_args)
        second_args["model_manifest"] = local_fit_manifest(scenario, first.updated_tensors)
        second = session.fit_view(**second_args)
        assert second.metrics["eligible_samples"] == 2
        assert (
            second.provenance["model_manifest"]["base"]
            != first.provenance["model_manifest"]["base"]
        )
    session.close()
    with pytest.raises(RuntimeError, match="closed"):
        session.fit_view(**request_args)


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
    second = local_fit(
        **{
            **request_args,
            "initial_tensors": state,
            "model_manifest": local_fit_manifest(scenario, state),
        }
    )
    schedule = first.provenance["lr_changes"]
    assert schedule == second.provenance["lr_changes"]
    assert [point["step"] for point in schedule] == [0, 2]
    assert schedule[0]["rates"][0] * 0.5 == schedule[1]["rates"][0]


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


@pytest.mark.parametrize("error", [RuntimeError, KeyboardInterrupt])
def test_interrupted_fit_releases_session_and_does_not_change_base(
    request_args, monkeypatch, error
):
    owned = []
    original = NexuLightningModule.training_step
    base = {name: tensor.clone() for name, tensor in request_args["initial_tensors"].items()}

    def interrupt(module, batch, batch_idx):
        if batch_idx == 1:
            owned.extend((weakref.ref(module), weakref.ref(module.trainer.datamodule)))
            raise error("interrupted operation")
        return original(module, batch, batch_idx)

    monkeypatch.setattr(NexuLightningModule, "training_step", interrupt)
    with pytest.raises(error):
        local_fit(**request_args)
    gc.collect()
    assert len(owned) == 2 and all(value() is None for value in owned)
    assert all(
        torch.equal(tensor, request_args["initial_tensors"][name]) for name, tensor in base.items()
    )
