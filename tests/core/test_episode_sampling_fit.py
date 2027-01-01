"""Bounded episode draws and counts through the ordinary learner."""

import random

import numpy as np
import pandas as pd
import pytest
import torch
from tensordict import TensorDict
from dataclasses import replace
from types import SimpleNamespace
from typing import TypedDict

from nexuml.core.compiler import compile
from nexuml.core.components import DataSourceDefinition
from nexuml.core.discovery import data_source
from nexuml.core.serialization import lower_model
from nexuml.core.types import (
    DatasetSpec,
    EpisodeSamplingSpec,
    LayerSpec,
    LoaderSpec,
    ScenarioSpec,
    SchedulerSpec,
    TensorFieldContract,
    TrainingSpec,
)
from nexuml.data.dataset import NexuDataset
from nexuml.data.episode_sampling import build_episode_schedule
from nexuml.data.module import NexuDataModule
from nexuml.training import (
    EpisodeAssignment,
    FitBudget,
    FitHistory,
    NexuSession,
    NumericalCheckpointStore,
    NumericalStart,
)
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


class EpisodeFitArgs(TypedDict):
    trusted_recipe: ScenarioSpec
    initial_tensors: dict[str, torch.Tensor]
    budget: FitBudget
    seed: int


class EpisodeFitSettings(TypedDict):
    start: NumericalStart
    budget: FitBudget
    seed: int


def _request(tmp_path, *, unit="window", draws=16, budget=None) -> EpisodeFitArgs:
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
        "budget": budget or FitBudget(steps=2),
        "seed": 7,
    }


def _fit_episode(args: EpisodeFitArgs):
    session = NexuSession(args["trusted_recipe"])
    start = session.describe(tensors=args["initial_tensors"], include_source=False).start
    return session.fit_once(
        EpisodeAssignment(), start=start, budget=args["budget"], seed=args["seed"]
    )


def test_sixteen_window_fit_counts_and_retry(tmp_path):
    args = _request(tmp_path)
    Frames.reads.clear()
    first = _fit_episode(args)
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
    again = _fit_episode(args)
    assert again.provenance["episode_sampling"] == receipt
    torch.testing.assert_close(first.updated_tensors, again.updated_tensors, rtol=0, atol=0)


def test_episode_checkpoint_keeps_private_trainables_and_matches_uninterrupted_fit(
    tmp_path, monkeypatch
):
    from nexuml import nn_module
    from nexuml.training.lightning import NexuLightningModule

    args = _request(tmp_path, budget=FitBudget(epochs=1))
    recipe = args["trusted_recipe"]
    recipe.training.seed = 123
    monkeypatch.setattr(
        "lightning.seed_everything", lambda *args, **kwargs: pytest.fail("global seeding")
    )
    recipe.pipeline.stages = {
        "projection": [
            LayerSpec(
                component=nn_module(torch.nn.Linear, 2, 2),
                keys_in=["observation"],
                keys_out=["observation"],
            ),
            LayerSpec(
                component=nn_module(torch.nn.Dropout, p=0.25),
                keys_in=["observation"],
                keys_out=["observation"],
            ),
        ],
        **recipe.pipeline.stages,
    }
    assert isinstance(recipe.training, TrainingSpec)
    recipe.training.scheduler = SchedulerSpec(
        factory="torch.optim.lr_scheduler:StepLR", kwargs={"step_size": 1, "gamma": 0.5}
    )
    initial = compile(recipe).state_dict()
    trainable = tuple(name for name in initial if name.startswith("stages.actor."))
    private = (next(name for name in trainable if name.endswith(".bias")),)
    session = NexuSession(recipe)
    start = session.describe(tensors=initial, trainable_names=trainable, include_source=False).start
    settings: EpisodeFitSettings = {"start": start, "budget": args["budget"], "seed": args["seed"]}
    assignment = EpisodeAssignment()
    history = FitHistory(private_trainable_names=private)
    python_rng = random.getstate()
    numpy_rng = np.random.get_state()
    torch_rng = torch.random.get_rng_state()
    first = session.fit_once(assignment, history=history, **settings)
    checkpoint = first.history
    assert checkpoint is not None
    assert random.getstate() == python_rng
    np.testing.assert_equal(np.random.get_state(), numpy_rng)
    assert torch.equal(torch.random.get_rng_state(), torch_rng)
    assert torch.equal(first.updated_tensors[private[0]], initial[private[0]])
    assert "local_parameters" in checkpoint.state

    store = NumericalCheckpointStore(tmp_path / "private")
    saved = store.stage(checkpoint, expected_previous=None)
    store.promote(saved, expected_previous=None)
    store.check_selected(saved)
    rebound: EpisodeFitSettings = {
        **settings,
        "start": start.with_tensors(first.tensors),
        "seed": 987,
    }
    joined = session.fit_once(
        assignment, history=replace(history, previous=store.load(saved)), **rebound
    )
    control_settings: EpisodeFitSettings = {**settings, "budget": FitBudget(epochs=2)}
    control = session.fit_once(assignment, history=history, **control_settings)
    successor, control_checkpoint = joined.history, control.history
    assert successor is not None and control_checkpoint is not None
    assert successor.steps == control_checkpoint.steps == 4
    assert successor.epochs == control_checkpoint.epochs == 2
    assert successor.state == control_checkpoint.state
    torch.testing.assert_close(successor.tensors, control_checkpoint.tensors, rtol=0, atol=0)
    torch.testing.assert_close(joined.updated_tensors, control.updated_tensors, rtol=0, atol=0)
    for name in initial.keys() - set(trainable):
        assert torch.equal(initial[name], first.updated_tensors[name])
        assert torch.equal(initial[name], joined.updated_tensors[name])

    def forbidden(*args, **kwargs):
        pytest.fail("incompatible checkpoint reached training")

    monkeypatch.setattr(NexuLightningModule, "training_step", forbidden)
    for previous in (
        replace(checkpoint, profile="sample-state-v3"),
        replace(checkpoint, contract_sha256="0" * 64),
    ):
        with pytest.raises(ValueError, match="Incompatible private episode checkpoint"):
            session.fit_once(assignment, history=replace(history, previous=previous), **rebound)
    with pytest.raises(ValueError, match="approved trainable scope"):
        session.fit_once(
            assignment,
            history=FitHistory(
                private_trainable_names=(next(name for name in initial if name not in trainable),)
            ),
            **rebound,
        )
    for field, corrupt in (("local_parameters", ["dict", []]), ("parameter_order", ["tuple", []])):
        python_rng = random.getstate()
        numpy_rng = np.random.get_state()
        torch_rng = torch.random.get_rng_state()
        with pytest.raises(ValueError, match="Invalid private episode numerical state"):
            session.fit_once(
                assignment,
                history=replace(
                    history,
                    previous=replace(checkpoint, state={**checkpoint.state, field: corrupt}),
                ),
                **rebound,
            )
        assert random.getstate() == python_rng
        np.testing.assert_equal(np.random.get_state(), numpy_rng)
        assert torch.equal(torch.random.get_rng_state(), torch_rng)


def test_episode_checkpoint_rebases_shared_weights_and_draws_fresh_schedule(tmp_path, monkeypatch):
    from nexuml.training.lightning import NexuLightningModule

    args = _request(tmp_path)
    session = NexuSession(args["trusted_recipe"])
    original = args["initial_tensors"]
    start = session.describe(tensors=original, include_source=False).start
    private = (next(name for name in original if name.endswith(".bias")),)
    history = FitHistory(private_trainable_names=private)
    assignment = EpisodeAssignment()
    first = session.fit_once(
        assignment, start=start, history=history, budget=args["budget"], seed=args["seed"]
    )
    assert first.history is not None
    store = NumericalCheckpointStore(tmp_path / "private")
    saved = store.stage(first.history, expected_previous=None)
    store.promote(saved, expected_previous=None)
    store.check_selected(saved)
    assigned = {
        name: tensor if name in private else tensor + 0.25
        for name, tensor in first.updated_tensors.items()
    }
    recipe = args["trusted_recipe"].model_copy(deep=True)
    sampling = recipe.data.loader.episode_sampling
    assert isinstance(sampling, EpisodeSamplingSpec)
    sampling.seed = 23
    starts = []
    train_step = NexuLightningModule.training_step

    def observe(module, batch, batch_idx):
        if not starts:
            starts.append(
                {name: tensor.clone() for name, tensor in module.pipeline.state_dict().items()}
            )
        return train_step(module, batch, batch_idx)

    monkeypatch.setattr(NexuLightningModule, "training_step", observe)
    second = NexuSession(recipe).fit_once(
        assignment,
        start=start.with_tensors(assigned),
        history=replace(history, previous=store.load(saved)),
        budget=args["budget"],
        seed=args["seed"],
    )
    assert second.provenance["optimizer_mode"] == "private_continuation"
    assert second.provenance["episode_sampling"] != first.provenance["episode_sampling"]
    for name, tensor in starts[0].items():
        assert torch.equal(tensor, assigned[name]) == (name not in private)


def test_scheduled_fit_hydrates_from_training_when_heldout_is_first(tmp_path):
    args = _request(tmp_path)
    scenario = args["trusted_recipe"]
    scenario.data.datasets[0].source = Episodes(root=str(tmp_path), heldout_first=True)
    scenario.data.input_contracts = {
        "observation": TensorFieldContract(shape=(2,), dtype="float32")
    }
    Frames.reads.clear()
    result = _fit_episode(args)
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
    result = _fit_episode(_request(tmp_path, unit="episode", draws=2, budget=FitBudget(steps=1)))
    task = result.provenance["episode_sampling"]["tasks"]["push"]
    assert result.metrics["consumed_windows"] == 3
    assert task["eligible_episodes"] == 4 and task["eligible_windows"] == 16
    assert task["requested_draws_per_epoch"] == task["scheduled_draws_per_epoch"] == 2
    assert task["completed_draws"] == 0 and task["partial_draws"] == 1
    assert task["consumed_windows"] == 3


def test_epoch_and_step_cap_account_each_consumed_draw(tmp_path):
    args = _request(tmp_path, budget=FitBudget(steps=3, epochs=2))
    result = _fit_episode(args)
    task = result.provenance["episode_sampling"]["tasks"]["push"]
    assert result.provenance["stop_reason"] == "step_limit"
    assert result.metrics["optimizer_steps"] == 3
    assert result.metrics["consumed_windows"] == 24
    assert task["scheduled_draws_per_epoch"] == 16
    assert task["completed_draws"] == task["consumed_windows"] == 24


@pytest.mark.parametrize("resume", (False, True))
def test_episode_epoch_must_finish_after_optional_restored_tail(tmp_path, monkeypatch, resume):
    from nexuml.training import FitHistory
    from nexuml.training.local_fit import _Consumption

    args = _request(tmp_path, unit="episode", draws=2)
    session = NexuSession(args["trusted_recipe"])
    start = session.describe(tensors=args["initial_tensors"], include_source=False).start
    assignment = EpisodeAssignment()
    history = None
    if resume:
        partial = session.fit_once(
            assignment,
            start=start,
            budget=FitBudget(steps=1),
            seed=7,
            history=FitHistory(),
        )
        start = start.with_tensors(partial.tensors)
        history = FitHistory(previous=partial.history)

    fit = session.fit_once(
        assignment, start=start, budget=FitBudget(epochs=2), seed=7, history=history
    )
    draw = fit.provenance["episode_sampling"]["tasks"]["push"]
    assert (draw["completed_draws"], draw["partial_draws"], draw["consumed_windows"]) == (
        (3, 1, 13) if resume else (4, 0, 16)
    )
    if resume:
        tail = fit.provenance["episode_tail"]["push"]
        assert (tail["completed_draws"], tail["partial_draws"], tail["consumed_windows"]) == (
            1,
            1,
            5,
        )

    original = _Consumption.on_train_batch_end

    def short_receipt(self, trainer, module, outputs, batch, batch_idx):
        original(self, trainer, module, outputs, batch, batch_idx)
        if trainer.current_epoch == 1 and batch_idx == 0:
            self.epoch_windows[1] -= 1

    monkeypatch.setattr(_Consumption, "on_train_batch_end", short_receipt)
    with pytest.raises(ValueError, match="required epoch in full"):
        session.fit_once(
            assignment, start=start, budget=FitBudget(epochs=2), seed=7, history=history
        )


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
