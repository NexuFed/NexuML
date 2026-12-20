"""Bounded sample fitting uses the ordinary standalone learner."""

import os
import random

import numpy as np
import pandas as pd
import pytest
import torch
from tensordict import TensorDict

from nexuml.core.compiler import compile
from nexuml.core.components import DataSourceDefinition
from nexuml.core.discovery import data_source
from nexuml.core.serialization import lower_model
from nexuml.core.types import DatasetSpec
from nexuml.data.dataset import NexuDataset
from nexuml.training import (
    NexuSession,
    SampleScope,
    SampleView,
    evaluate_view,
    local_fit,
    local_fit_manifest,
)
from test_local_fit import recipe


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


def test_bounded_samples_match_independent_standalone_fit(tmp_path):
    scenario = recipe(tmp_path)
    scenario.data.datasets = [DatasetSpec(source=Rows(), split_type="keep")]
    scenario.data.loader.shuffle_train = False
    state = compile(scenario).state_dict()
    view = SampleView("rows-v1", "train", (7, 2, 4, 1, 3))
    scope = SampleScope("rows-v1", "train", frozenset(range(8)))
    args = dict(
        trusted_recipe=scenario,
        initial_tensors=state,
        model_manifest=local_fit_manifest(scenario, state),
        sample_scope=scope,
        sample_view=view,
        budget={"steps": 2},
        seed=19,
    )
    RowDataset.reads.clear()
    result = local_fit(**args)
    assert set(RowDataset.reads) <= set(view.indices)
    assert result.metrics["eligible_samples"] == 5
    assert result.metrics["consumed_samples"] == 5
    assert result.metrics["optimizer_steps"] == 2
    assert result.train_windows == 0 and result.episodes == 0

    training = scenario.training.model_copy(
        update={
            "max_epochs": -1,
            "max_steps": 2,
            "seed": 19,
            "deterministic": True,
            "accelerator": "cpu",
            "devices": 1,
            "strategy": "auto",
            "precision": "32-true",
        }
    )
    standalone = NexuSession(
        scenario.model_copy(deep=True, update={"training": training}),
        accelerator="cpu",
        devices=1,
        log_dir=tmp_path / "standalone",
        enable_loggers=False,
        enable_progress_bar=False,
    )
    standalone.pipeline.load_state_dict(state)
    standalone.data_module.restrict_to_samples("train", view.indices)
    standalone.fit()
    for name, value in standalone.pipeline.state_dict().items():
        torch.testing.assert_close(result.updated_tensors[name], value, rtol=0, atol=0)


def test_sample_grant_rejected_before_source_read(tmp_path):
    scenario = recipe(tmp_path)
    scenario.data.datasets = [DatasetSpec(source=Rows(), split_type="keep")]
    state = compile(scenario).state_dict()
    RowDataset.reads.clear()
    with pytest.raises(ValueError, match="unauthorized index"):
        local_fit(
            trusted_recipe=scenario,
            initial_tensors=state,
            model_manifest=local_fit_manifest(scenario, state),
            sample_scope=SampleScope("rows-v1", "train", frozenset({1})),
            sample_view=SampleView("rows-v1", "train", (2,)),
            budget={"steps": 1},
            seed=19,
        )
    assert RowDataset.reads == []


@pytest.mark.parametrize("reason", ["identity", "range", "episodic"])
def test_invalid_sample_binding_never_reads_rows(tmp_path, reason):
    scenario = recipe(tmp_path)
    if reason != "episodic":
        scenario.data.datasets = [DatasetSpec(source=Rows(), split_type="keep")]
    state = compile(scenario).state_dict()
    scope = SampleScope("rows-v1", "train")
    view = SampleView("rows-v1", "train", (1,))
    if reason == "identity":
        scope = SampleScope("rows-v1", "train", identity_columns=("row",), identity_sha256="bad")
    elif reason == "range":
        view = SampleView("rows-v1", "train", (9,))
    RowDataset.reads.clear()
    with pytest.raises(ValueError):
        local_fit(
            trusted_recipe=scenario,
            initial_tensors=state,
            model_manifest=local_fit_manifest(scenario, state),
            sample_scope=scope,
            sample_view=view,
            budget={"steps": 1},
            seed=19,
        )
    assert RowDataset.reads == []


def test_seeded_overrides_and_independent_evaluation(tmp_path, monkeypatch):
    scenario = recipe(tmp_path)
    scenario.data.datasets = [DatasetSpec(source=Rows(), split_type="keep")]
    scenario.data.loader.shuffle_train = True
    state = compile(scenario).state_dict()
    original_recipe = lower_model(scenario)
    scope = SampleScope("rows-v1", "train", frozenset({1, 2, 3, 4, 7}))
    view = SampleView("rows-v1", "train", (7, 2, 4, 1, 3))
    args = dict(
        trusted_recipe=scenario,
        initial_tensors=state,
        model_manifest=local_fit_manifest(
            scenario, state, sample_scope=scope, global_version="round-1"
        ),
        sample_scope=scope,
        sample_view=view,
        budget={"epochs": 2, "steps": 4},
        seed=19,
        sampler_seed=77,
        batch_size=2,
        learning_rate=0.005,
        global_version="round-1",
        additional_objective=lambda params: sum(p.square().sum() for p in params.values()) * 0.01,
    )
    random.seed(9)
    np.random.seed(9)
    torch.manual_seed(9)
    python_before, numpy_before, torch_before = (
        random.getstate(),
        np.random.get_state(),
        torch.get_rng_state().clone(),
    )
    assert isinstance(numpy_before, tuple)
    env_before = {
        key: os.environ.get(key)
        for key in ("PL_GLOBAL_SEED", "PL_SEED_WORKERS", "CUBLAS_WORKSPACE_CONFIG")
    }
    monkeypatch.setattr("lightning.seed_everything", lambda *a, **k: pytest.fail("global seeding"))
    result = local_fit(**args)
    assert lower_model(scenario) == original_recipe
    assert result.metrics["optimizer_steps"] == 4
    assert result.metrics["consumed_samples"] == 7
    assert result.provenance["stop_reason"] == "step_limit"
    assert result.provenance["batch_size"] == 2
    assert result.provenance["sampler_seed"] == 77
    assert result.provenance["lr_changes"][0]["rates"] == [0.005]
    assert "train/loss/auxiliary" in result.metrics
    assert random.getstate() == python_before
    numpy_after = np.random.get_state()
    assert isinstance(numpy_after, tuple)
    assert np.array_equal(numpy_after[1], numpy_before[1])
    assert torch.equal(torch.get_rng_state(), torch_before)
    assert {key: os.environ.get(key) for key in env_before} == env_before
    again = local_fit(**args)
    for name in result.updated_tensors:
        torch.testing.assert_close(
            result.updated_tensors[name], again.updated_tensors[name], rtol=0, atol=0
        )
    epoch_limited = local_fit(**{**args, "budget": {"epochs": 1, "steps": 100}})
    assert epoch_limited.metrics["optimizer_steps"] == 3
    assert epoch_limited.metrics["consumed_samples"] == 5
    assert epoch_limited.provenance["stop_reason"] == "epoch_limit"
    unregularized = local_fit(**{**args, "additional_objective": None})
    assert any(
        not torch.equal(result.updated_tensors[name], unregularized.updated_tensors[name])
        for name in result.updated_tensors
    )
    with pytest.raises(ValueError, match="Additional objective"):
        local_fit(**{**args, "additional_objective": lambda _: torch.tensor(float("nan"))})
    assert lower_model(scenario) == original_recipe
    assert torch.equal(torch.get_rng_state(), torch_before)

    val = SampleView("rows-v1", "val", (2, 0))
    val_scope = SampleScope("rows-v1", "val", frozenset({0, 2}))
    manifest = local_fit_manifest(
        scenario, result.updated_tensors, sample_scope=val_scope, global_version="round-2"
    )
    RowDataset.reads.clear()
    report = evaluate_view(
        scenario,
        result.updated_tensors,
        val,
        sample_scope=val_scope,
        model_manifest=manifest,
        seed=3,
        batch_size=1,
        global_version="round-2",
    )
    assert report.samples == 2
    assert "test/loss" in report.metrics
    assert set(RowDataset.reads) == {9, 11}
    assert torch.equal(torch.get_rng_state(), torch_before)
    with pytest.raises(ValueError, match="Model manifest or approved base"):
        evaluate_view(
            scenario,
            result.updated_tensors,
            val,
            sample_scope=val_scope,
            model_manifest=manifest,
            seed=3,
            global_version="wrong-round",
        )
    with pytest.raises(ValueError, match="unauthorized index"):
        evaluate_view(
            scenario,
            result.updated_tensors,
            val,
            sample_scope=SampleScope("rows-v1", "val", frozenset({0})),
            model_manifest=manifest,
            seed=3,
        )
