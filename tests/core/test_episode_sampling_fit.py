"""Bounded episode draws and counts through the ordinary learner."""

import pandas as pd
import pytest
import torch
from tensordict import TensorDict
from types import SimpleNamespace

from nexuml.core.compiler import compile
from nexuml.core.components import DataSourceDefinition
from nexuml.core.discovery import data_source
from nexuml.core.serialization import lower_model
from nexuml.core.types import DatasetSpec, EpisodeSamplingSpec, LoaderSpec, TensorFieldContract
from nexuml.data.dataset import NexuDataset
from nexuml.data.episode_sampling import build_episode_schedule
from nexuml.data.module import NexuDataModule
from nexuml.training import local_fit, local_fit_manifest
from nexuml.training.local_fit import _episode_receipt
from physical_fixture import physical_contract
from test_local_fit import recipe


@data_source("weighted-unit-episodes")
class Episodes(DataSourceDefinition):
    root: str
    heldout_first: bool = False

    def build(self):
        dataset = Frames(
            meta=pd.DataFrame(
                [
                    {
                        "episode_index": episode,
                        "frame_index": frame,
                        "timestamp": frame / 20,
                        "source_dataset": "local",
                        "task": "push" if episode < 5 else "heldout",
                        "split": "train" if episode < 4 else "val" if episode == 4 else "test",
                    }
                    for episode in range(6)
                    for frame in range(4)
                ]
            ),
            label_names=[],
        )
        if self.heldout_first:
            assert dataset.meta is not None
            dataset.meta = pd.concat(
                [
                    dataset.meta[dataset.meta["split"] != "train"],
                    dataset.meta[dataset.meta["split"] == "train"],
                ],
                ignore_index=True,
            )
            dataset.reject_heldout = True
        return dataset


class Frames(NexuDataset):
    reads = []
    reject_heldout = False

    def __getitem__(self, index):
        assert self.meta is not None
        row = self.meta.iloc[index]
        if getattr(self, "reject_heldout", False) and row["split"] != "train":
            raise AssertionError("Bounded fit read a held-out episode")
        self.reads.append((row["episode_index"], row["frame_index"], row["split"]))
        value = torch.tensor(
            [row["episode_index"] / 10, row["frame_index"] / 10], dtype=torch.float32
        )
        return TensorDict({"observation": value}, []), TensorDict({"action": value * 0.3}, [])


def _request(tmp_path, *, unit="window", draws=16, budget=None):
    scenario = recipe(tmp_path)
    scenario.data.datasets = [DatasetSpec(source=Episodes(root=str(tmp_path)), split_type="keep")]
    scenario.data.loader.batch_size = 8 if unit == "window" else 3
    scenario.data.loader.episode_sampling = EpisodeSamplingSpec(
        unit=unit, weights={"push": 1, "unused": 0}, draws=draws, seed=17, replacement="without"
    )
    state = compile(scenario).state_dict()
    return {
        "trusted_recipe": scenario,
        "initial_tensors": state,
        "model_manifest": local_fit_manifest(scenario, state),
        "local_data": scenario.data,
        "budget": budget or {"steps": 2},
        "seed": 7,
    }


def test_sixteen_window_fit_counts_and_retry(tmp_path):
    args = _request(tmp_path)
    Frames.reads.clear()
    first = local_fit(**args)
    assert {split for _, _, split in Frames.reads} == {"train"}
    assert first.train_windows == 16 and first.episodes == 4
    assert first.metrics["consumed_windows"] == 16
    assert first.metrics["optimizer_steps"] == 2
    receipt = first.provenance["episode_sampling"]
    assert receipt["tasks"]["push"] == {
        "eligible_episodes": 4,
        "eligible_windows": 16,
        "requested_draws_per_epoch": 16,
        "scheduled_draws_per_epoch": 16,
        "completed_draws": 16,
        "partial_draws": 0,
        "consumed_windows": 16,
    }
    assert receipt["tasks"]["unused"]["scheduled_draws_per_epoch"] == 0
    again = local_fit(**args)
    assert again.provenance["episode_sampling"] == receipt
    torch.testing.assert_close(first.updated_tensors, again.updated_tensors, rtol=0, atol=0)


def test_scheduled_fit_hydrates_from_training_when_heldout_is_first(tmp_path):
    args = _request(tmp_path)
    scenario = args["trusted_recipe"]
    scenario.data.datasets[0].source = Episodes(root=str(tmp_path), heldout_first=True)
    scenario.data.input_contracts = {
        "observation": TensorFieldContract(shape=(2,), dtype="float32")
    }
    args["local_data"] = scenario.data
    args["model_manifest"] = local_fit_manifest(scenario, args["initial_tensors"])
    Frames.reads.clear()
    result = local_fit(**args)
    assert Frames.reads and Frames.reads[0][2] == "train"
    assert all(split == "train" for _, _, split in Frames.reads)
    assert result.metrics["consumed_windows"] == 16


def test_standalone_hydration_retains_original_first_row(tmp_path):
    from nexuml.training.lightning import (
        _hydrate_scenario_from_dataset,
        create_data_module_from_spec,
    )

    scenario = _request(tmp_path)["trusted_recipe"]
    scenario.data.datasets[0].source = Episodes(root=str(tmp_path), heldout_first=True)
    module = create_data_module_from_spec(scenario)
    assert isinstance(module.dataset, Frames)
    module.dataset.reject_heldout = False
    Frames.reads.clear()
    _hydrate_scenario_from_dataset(scenario, module)
    assert Frames.reads[0][2] == "val"


def test_episode_draw_counts_partial_window_consumption(tmp_path):
    result = local_fit(**_request(tmp_path, unit="episode", draws=2, budget={"steps": 1}))
    task = result.provenance["episode_sampling"]["tasks"]["push"]
    assert result.metrics["consumed_windows"] == 3
    assert task["eligible_episodes"] == 4 and task["eligible_windows"] == 16
    assert task["requested_draws_per_epoch"] == task["scheduled_draws_per_epoch"] == 2
    assert task["completed_draws"] == 0 and task["partial_draws"] == 1
    assert task["consumed_windows"] == 3


def test_epoch_and_step_cap_account_each_consumed_draw(tmp_path):
    args = _request(tmp_path, budget={"steps": 3, "epochs": 2})
    result = local_fit(**args)
    task = result.provenance["episode_sampling"]["tasks"]["push"]
    assert result.provenance["stop_reason"] == "step_limit"
    assert result.metrics["optimizer_steps"] == 3
    assert result.metrics["consumed_windows"] == 24
    assert task["scheduled_draws_per_epoch"] == 16
    assert task["completed_draws"] == task["consumed_windows"] == 24


def test_schedule_rejects_split_task_and_shortfall():
    meta = Episodes(root=".").build().meta
    spec = EpisodeSamplingSpec(
        unit="window", weights={"push": 1}, draws=17, seed=1, replacement="without"
    )
    with pytest.raises(ValueError, match="training metadata"):
        build_episode_schedule(meta, spec)
    train = meta[meta["split"] == "train"].copy()
    with pytest.raises(ValueError, match="quota"):
        build_episode_schedule(train, spec)
    train.loc[train.index[0], "task"] = "other"
    with pytest.raises(ValueError, match="multiple tasks"):
        build_episode_schedule(train, spec)


def test_shortfall_and_preselected_cohorts_are_explicit():
    dataset = Episodes(root=".").build()
    spec = EpisodeSamplingSpec(
        unit="window",
        weights={"push": 1},
        draws=20,
        seed=1,
        replacement="without",
        shortfall="allow",
    )
    train = dataset.get_split("train")
    schedule = build_episode_schedule(train.meta, spec)
    assert schedule.requested == {"push": 20}
    assert len(schedule.draws) == 16
    dataset.provenance = {"task_windows": {"push": {"selected": 16}}}
    module = NexuDataModule(
        dataset, loader_spec=LoaderSpec(episode_sampling=spec), split_by_column=True
    )
    module.setup("fit")
    with pytest.raises(ValueError, match="already selected"):
        module.train_dataloader()


def test_multitask_largest_remainders_and_replacement_counts():
    meta = pd.DataFrame(
        {
            "source_dataset": ["local"] * 3,
            "episode_index": [0, 1, 1],
            "task": ["push", "stack", "stack"],
            "split": ["train"] * 3,
        }
    )
    spec = EpisodeSamplingSpec(
        unit="window",
        weights={"push": 1, "stack": 1},
        draws=9,
        seed=17,
        replacement="with",
    )
    schedule = build_episode_schedule(meta, spec)
    assert schedule == build_episode_schedule(meta, spec)
    assert schedule.requested == {"push": 5, "stack": 4}
    draws = [(task, indices[0]) for task, indices in schedule.draws]
    assert len(draws) == 9
    assert draws.count(("push", 0)) == 5
    assert sum(task == "stack" for task, _ in draws) == 4
    assert len(set(draws)) < len(draws)


@pytest.mark.parametrize("failure", [None, "provenance", "prompt", "mask", "bounds", "timing"])
def test_training_only_metadata_and_masked_physical_targets(failure):
    base = physical_contract()
    extra = TensorFieldContract(shape=(1,), dtype="int64")
    contract = base.model_copy(
        update={"observations": {**base.observations, "deployment_instruction": extra}}
    )
    recorded = lower_model(contract)
    recorded["observations"].pop("deployment_instruction")
    source = SimpleNamespace(
        interaction_contract=contract,
        input_keys=("observation", "task_index"),
        delta_timestamps={"action": (0.0, 0.1 if failure == "timing" else 1 / 30)},
    )
    scenario = SimpleNamespace(
        interaction=SimpleNamespace(environment=SimpleNamespace(describe=lambda: contract)),
        data=SimpleNamespace(datasets=[SimpleNamespace(source=source)]),
        policy=SimpleNamespace(action_chunk=SimpleNamespace(horizon=2)),
    )

    class Physical(NexuDataset):
        def __init__(self):
            super().__init__(
                meta=pd.DataFrame(
                    {
                        "episode_index": [0],
                        "frame_index": [0],
                        "timestamp": [0.0],
                        "split": ["train"],
                        "task_index": [4],
                    }
                ),
                label_names=[],
            )
            self.info = {
                "provenance": {"interaction_contract": recorded},
                "features": {"task_index": {"shape": [1], "dtype": "int64"}},
            }

        def __getitem__(self, index):
            observation = torch.zeros(15)
            task = torch.tensor([5 if failure == "prompt" else 4], dtype=torch.int64)
            actions = torch.zeros(2, 5)
            if failure == "bounds":
                actions[0, -1] = 2
            mask = torch.zeros(2, dtype=torch.int64 if failure == "mask" else torch.bool)
            return TensorDict({"observation": observation, "task_index": task}, []), TensorDict(
                {"action": actions, "action_is_pad": mask}, []
            )

    data = Physical()
    if failure == "provenance":
        data.info["provenance"]["interaction_contract"] = {}
    if failure is None:
        assert _episode_receipt(data, scenario)[:2] == (1, 1)
    else:
        with pytest.raises(ValueError):
            _episode_receipt(data, scenario)
