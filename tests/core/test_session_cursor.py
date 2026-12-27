"""Numerical equivalence and training order across bounded fits.

Training-step traces count actual batches. Dataset read traces also include
the sample shape probe or the authorized episode provenance scan.
"""

from dataclasses import replace
import random

import numpy as np
import pytest
import torch

from nexuml import nn_module
from nexuml.core.types import DatasetSpec, EpisodeSamplingSpec, LayerSpec, SchedulerSpec
from nexuml.training import (
    EpisodeAssignment,
    FitBudget,
    FitHistory,
    NexuSession,
    NumericalCheckpointStore,
    SampleAssignment,
    SampleView,
)
from nexuml.training.lightning import NexuLightningModule
from nexuml.training.sample_continuation import _pack, _unpack
from test_episode_sampling_fit import Episodes, Frames
from test_local_fit import recipe
from test_sample_local_fit import RowDataset, Rows


@pytest.fixture
def train_rows(monkeypatch):
    seen = []
    train_step = NexuLightningModule.training_step

    def observe(module, batch, batch_idx):
        seen.append((batch[0]["observation"] * 10).round().int().tolist())
        return train_step(module, batch, batch_idx)

    monkeypatch.setattr(NexuLightningModule, "training_step", observe)
    return seen


def _session(tmp_path, *, episode=False):
    scenario = recipe(tmp_path)
    scenario.data.datasets = [
        DatasetSpec(source=Episodes(root=str(tmp_path)) if episode else Rows(), split_type="keep")
    ]
    scenario.data.loader.batch_size = 4
    scenario.data.loader.shuffle_train = True
    scenario.training.scheduler = SchedulerSpec(
        factory="torch.optim.lr_scheduler:StepLR", kwargs={"step_size": 1, "gamma": 0.5}
    )
    scenario.pipeline.stages = {
        "dropout": [
            LayerSpec(
                component=nn_module(torch.nn.Dropout, p=0.25),
                keys_in=["observation"],
                keys_out=["observation"],
            )
        ],
        **scenario.pipeline.stages,
    }
    return NexuSession(scenario)


def _sample_assignment(session, indices, *, seed=39):
    scope = session.sample_metadata("train").scope
    return SampleAssignment(scope, SampleView(scope.source_revision, "train", indices), seed)


def _fit(session, assignment, start, *, steps, previous=None, epochs=None, exact=True, seed=7):
    return session.fit_once(
        assignment,
        start=start,
        budget=FitBudget(steps=steps, epochs=epochs, exact_steps=exact),
        seed=seed,
        history=FitHistory(previous=previous),
    )


def _assert_same_update(partitioned, uninterrupted):
    torch.testing.assert_close(partitioned.tensors, uninterrupted.tensors, rtol=0, atol=0)
    actual, expected = partitioned.history, uninterrupted.history
    assert actual is not None and expected is not None
    assert (actual.epochs, actual.steps) == (expected.epochs, expected.steps)
    assert actual.state == expected.state
    torch.testing.assert_close(actual.tensors, expected.tensors, rtol=0, atol=0)


@pytest.mark.parametrize(("size", "steps", "prefix"), [(5, 2, 1), (9, 2, 1), (9, 5, 1), (5, 3, 2)])
def test_shuffled_fit_matches_uninterrupted_across_cursor_and_epoch(
    tmp_path, monkeypatch, train_rows, size, steps, prefix
):
    get_row = RowDataset.__getitem__

    def stochastic_row(dataset, index):
        x, y = get_row(dataset, index)
        x["observation"][1] += (random.random() + np.random.random() + torch.rand(())) / 10
        return x, y

    monkeypatch.setattr(RowDataset, "__getitem__", stochastic_row)
    session = _session(tmp_path)
    indices = (7, 2, 4, 1, 3, 5, 8, 0, 6)[:size]
    assignment = _sample_assignment(session, indices)
    start = session.describe().start
    uninterrupted = _fit(session, assignment, start, steps=steps)
    expected = train_rows.copy()
    generator = torch.Generator().manual_seed(39)
    torch.empty((), dtype=torch.int64).random_(generator=generator)
    order = [indices[index] for index in torch.randperm(size, generator=generator).tolist()]
    assert [row[0] for batch in expected[:2] for row in batch] == order[:8]

    train_rows.clear()
    first = _fit(session, assignment, start, steps=prefix)
    assert first.history.epochs == (1 if prefix == 2 else 0)
    RowDataset.reads.clear()
    rest = _fit(
        session,
        replace(assignment, sampler_seed=901),
        start.with_tensors(first.tensors),
        steps=steps - prefix,
        seed=579,
        previous=first.history,
    )
    assert train_rows == expected
    assert rest.provenance["sampler_seed"] is None
    # The source's shape probe reads one row; replaying the cursor reads no skipped rows.
    assert RowDataset.reads == [
        indices[0],
        *(row[0] for batch in expected[prefix:] for row in batch),
    ]
    _assert_same_update(rest, uninterrupted)


def test_resumed_epoch_limit_distinguishes_exact_and_capped_steps(tmp_path, train_rows):
    session = _session(tmp_path)
    assignment = _sample_assignment(session, tuple(range(9)))
    start = session.describe().start
    first = _fit(session, assignment, start, steps=1)
    rebound = start.with_tensors(first.tensors)
    train_rows.clear()
    with pytest.raises(ValueError, match="Epoch limit cannot cover"):
        _fit(session, assignment, rebound, steps=3, epochs=1, previous=first.history)
    assert train_rows == []
    capped = _fit(
        session, assignment, rebound, steps=3, epochs=1, exact=False, previous=first.history
    )
    assert [len(batch) for batch in train_rows] == [4, 1]
    assert capped.metrics["optimizer_steps"] == 2
    assert capped.provenance["stop_reason"] == "epoch_limit"
    _assert_same_update(capped, _fit(session, assignment, start, steps=3))


def test_epoch_hook_requires_whole_epochs_before_work(tmp_path, monkeypatch, train_rows):
    session = _session(tmp_path)
    assignment = _sample_assignment(session, tuple(range(5)))
    start = session.describe().start
    _, _, layer = next(session.pipeline.iter_layers())
    epochs = []
    monkeypatch.setattr(type(layer), "on_train_epoch_end", lambda self: epochs.append(True))
    with pytest.raises(ValueError, match="epoch-end hooks requires whole epochs"):
        _fit(session, assignment, start, steps=1)
    assert train_rows == epochs == []
    _fit(session, assignment, start, steps=2)
    assert len(epochs) == 1


def test_new_sample_assignment_uses_current_sampler_seed_with_private_optimizer(
    tmp_path, train_rows
):
    session = _session(tmp_path)
    assignment = _sample_assignment(session, tuple(range(7)))
    start = session.describe().start
    first = _fit(session, assignment, start, steps=1)
    indices = (6, 8, 7, 1, 0, 2, 3)
    other = _sample_assignment(session, indices, seed=579)
    rebound = start.with_tensors(first.tensors)
    _fit(session, other, rebound, steps=1)
    expected = train_rows[-1]
    next_fit = _fit(session, other, rebound, steps=1, previous=first.history)
    assert [row[0] for row in train_rows[-1]] == [row[0] for row in expected]
    assert next_fit.provenance["sampler_seed"] == 579
    assert next_fit.provenance["optimizer_mode"] == "private_continuation"
    assert next_fit.history.steps == 2
    history = next_fit.history
    optimizer = _unpack(history.state["optimizer"], dict(history.tensors))
    assert {slot["step"].item() for slot in optimizer["state"].values()} == {2}


@pytest.mark.parametrize("stale", [False, True])
def test_invalid_cursor_is_rejected_before_training(tmp_path, train_rows, stale):
    session = _session(tmp_path)
    assignment = _sample_assignment(session, tuple(range(9)))
    start = session.describe().start
    first = _fit(session, assignment, start, steps=1)
    history = first.history
    identity, binding, geometry, origin, offset = _unpack(history.state["batch_cursor"], {})
    if stale:
        rows, batch_size, sampler = geometry
        geometry = (rows + 1, batch_size, sampler)
    else:
        offset += 1
    damaged = replace(
        history,
        state={
            **history.state,
            "batch_cursor": _pack((identity, binding, geometry, origin, offset), {}),
        },
    )
    train_rows.clear()
    with pytest.raises(ValueError, match="cursor|Invalid private sample numerical state"):
        _fit(session, assignment, start.with_tensors(first.tensors), steps=1, previous=damaged)
    assert train_rows == []


@pytest.mark.parametrize("kind", ["sample", "episode"])
def test_legacy_checkpoint_keeps_selected_predecessor_and_executes_no_training(
    tmp_path, train_rows, kind
):
    session = _session(tmp_path, episode=kind == "episode")
    if kind == "episode":
        session.scenario.data.loader.episode_sampling = EpisodeSamplingSpec(
            unit="episode", weights={"push": 1}, draws=2, seed=17, replacement="with"
        )
        assignment = EpisodeAssignment()
    else:
        assignment = _sample_assignment(session, tuple(range(5)))
    start = session.describe().start
    first = _fit(session, assignment, start, steps=2)
    history = first.history
    assert history is not None and history.epochs == 1
    state = history.state.copy()
    del state["batch_cursor"]
    legacy = replace(history, state=state)

    store = NumericalCheckpointStore(tmp_path / "legacy")
    version = store.stage(legacy, expected_previous=None)
    store.promote(version, expected_previous=None)
    selected = store.load(version)
    train_rows.clear()
    with pytest.raises(ValueError) as error:
        _fit(session, assignment, start.with_tensors(first.tensors), steps=1, previous=selected)
    assert str(error.value) == f"Invalid private {kind} numerical state"
    assert train_rows == []
    assert selected.state == legacy.state
    torch.testing.assert_close(selected.tensors, legacy.tensors, rtol=0, atol=0)
    store.check_selected(version)
    assert not list((store.root / "staged").iterdir())


def test_episode_replacement_resumes_actual_windows_and_reports_the_tail(
    tmp_path, monkeypatch, train_rows
):
    build = Episodes.build
    swap_tasks = False

    def build_two_tasks(source):
        dataset = build(source)
        ids = [2, 3] if swap_tasks else [0, 1]
        dataset.meta.loc[dataset.meta["episode_index"].isin(ids), "task"] = "place"
        return dataset

    monkeypatch.setattr(Episodes, "build", build_two_tasks)
    session = _session(tmp_path, episode=True)
    sampling = EpisodeSamplingSpec(
        unit="episode", weights={"place": 1, "push": 1}, draws=6, seed=17, replacement="with"
    )
    session.scenario.data.loader.episode_sampling = sampling
    session.scenario.data.loader.batch_size = 3
    assignment = EpisodeAssignment(sampling=sampling)
    start = session.describe().start
    rng = random.Random(sampling.seed)
    draws = rng.choices([0, 1], k=3) + rng.choices([2, 3], k=3)
    rng.shuffle(draws)
    assert len(set(draws)) < len(draws)
    first, second = draws[:2]
    assert (first < 2) != (second < 2)

    Frames.reads.clear()
    uninterrupted = _fit(session, assignment, start, steps=2)
    expected = [
        [[first, frame] for frame in range(3)],
        [[first, 3], [second, 0], [second, 1]],
    ]
    assert train_rows == expected
    # One hydration read and all 16 authorized windows for the provenance digest.
    binding_reads = [(first, 0, "train")] + [
        (episode, frame, "train") for episode in range(4) for frame in range(4)
    ]
    assert Frames.reads == binding_reads + [(e, f, "train") for batch in expected for e, f in batch]
    train_rows.clear()
    Frames.reads.clear()
    prefix = _fit(session, assignment, start, steps=1)
    assert Frames.reads == binding_reads + [(first, frame, "train") for frame in range(3)]
    Frames.reads.clear()
    rebound = start.with_tensors(prefix.tensors)
    suffix = _fit(session, assignment, rebound, steps=1, previous=prefix.history)
    assert train_rows == expected
    assert Frames.reads == binding_reads + [(e, f, "train") for e, f in expected[1]]
    _assert_same_update(suffix, uninterrupted)
    tasks = suffix.provenance["episode_sampling"]["tasks"]
    assert tasks["place"]["consumed_windows"] == (2 if second < 2 else 1)
    assert tasks["push"]["consumed_windows"] == (2 if second >= 2 else 1)
    assert tasks["place"]["partial_draws"] == tasks["push"]["partial_draws"] == 1

    changed = replace(assignment, sampling=sampling.model_copy(update={"seed": 91}))
    _fit(session, changed, rebound, steps=1)
    fresh_batch = train_rows[-1]
    _fit(session, changed, rebound, steps=1, previous=prefix.history)
    assert train_rows[-1] == fresh_batch

    swap_tasks = True
    train_rows.clear()
    with pytest.raises(ValueError, match="Invalid private episode numerical state"):
        _fit(session, assignment, rebound, steps=1, previous=prefix.history)
    assert train_rows == []
