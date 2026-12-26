"""Offline continuation checks from sampler replay through real collection fits."""

import json
import random

import numpy as np
import pandas as pd
import pytest
import torch
import yaml
from lightning.pytorch.callbacks import Callback
from torch import nn
from torch.utils.data import Dataset, WeightedRandomSampler

from nexuml import nn_module
from nexuml.core.types import (
    DataSpec,
    DatasetSpec,
    LayerSpec,
    PipelineSpec,
    ScenarioSpec,
    TrainingSpec,
)
from nexuml.data.collection import (
    append_plan,
    initialize_collection,
    publish_append,
    resolve_collection,
    writer_guard,
)
from nexuml.data.loaders.torch_backend import _ResumableDataLoader
from nexuml.training.lightning import NexuSession, _offline_continuation
from nexuml_library.data.lerobot import LeRobotDataSource
from nexuml_library.layers.loss.regression_loss import RegressionLoss


@pytest.mark.parametrize("field", ["pipeline", "data", "training", "policy"])
def test_same_budget_does_not_bypass_resume_selection_validation(field):
    saved = ScenarioSpec(name="continuation")
    requested = saved.model_copy(deep=True)
    if field == "data":
        requested.data.loader.batch_size = 99
    elif field == "training":
        requested.training.lr *= 2
    else:
        requested = requested.model_copy(update={field: object()})
    with pytest.raises(ValueError, match="Offline resume"):
        _offline_continuation(saved, requested)


class _RandomRows(Dataset):
    def __len__(self):
        return 9

    def __getitem__(self, index):
        return index, random.random(), np.random.random(), torch.rand(()).item()


@pytest.mark.parametrize("workers", [0, 2])
@pytest.mark.parametrize("stop", [2, 3])
def test_weighted_sampler_replays_epoch_without_changing_global_rng(workers, stop):
    def make_loader():
        return _ResumableDataLoader(
            _RandomRows(),
            batch_size=3,
            sampler=WeightedRandomSampler([1, 2, 3] * 3, 9),
            num_workers=workers,
            epoch=0,
        )

    random.seed(17)
    np.random.seed(17)
    torch.manual_seed(17)
    full = make_loader()
    expected = [list(full), list(full)]

    random.seed(17)
    np.random.seed(17)
    torch.manual_seed(17)
    interrupted = make_loader()
    iterator = iter(interrupted)
    actual = [next(iterator) for _ in range(stop)]
    state = interrupted.state_dict()
    rng = (random.getstate(), np.random.get_state(), torch.get_rng_state())

    resumed = make_loader()
    resumed.load_state_dict(state)
    random.setstate(rng[0])
    np.random.set_state(rng[1])
    torch.set_rng_state(rng[2])
    actual.extend(list(resumed))
    if stop < 3:
        actual.extend(list(resumed))
    for left, right in zip(actual, expected[0] + expected[1], strict=True):
        torch.testing.assert_close(left, right, rtol=0, atol=0)


def _write_recording(root, episodes):
    dataset_class = pytest.importorskip("lerobot.datasets.lerobot_dataset").LeRobotDataset
    fields = ("observation.state", "action")
    recording = dataset_class.create(
        repo_id="local/tiny",
        root=root,
        fps=10,
        robot_type="test-arm",
        features={key: {"dtype": "float32", "shape": (2,), "names": None} for key in fields},
        use_videos=False,
        video_backend="pyav",
        encoder_threads=1,
    )
    splits = {}
    rows = []
    try:
        for episode, (split, marker, length) in enumerate(episodes):
            splits.setdefault(split, []).append(episode)
            for frame in range(length):
                recording.add_frame(
                    {
                        "observation.state": np.array([marker, frame], dtype=np.float32),
                        "action": np.array([marker + 2, frame - 1], dtype=np.float32),
                        "task": "place",
                    }
                )
                rows.append((len(rows), f"parent-{marker}", split, "place"))
            recording.save_episode()
    finally:
        recording.finalize()
    pd.DataFrame(rows, columns=["export_index", "parent", "split", "task"]).to_parquet(
        root / "metadata.parquet"
    )
    info_path = root / "meta/info.json"
    info = json.loads(info_path.read_text())
    info["splits"] = {key: f"{ids[0]}:{ids[-1] + 1}" for key, ids in splits.items()}
    info_path.write_text(json.dumps(info))
    (root / "config.yaml").write_text(
        yaml.safe_dump(
            {
                "backend": "lerobot",
                "extra": {
                    "split_episodes": splits,
                    "temporal": {"split_group_key": "parent", "embodiment_id": "test-arm"},
                },
            }
        )
    )


def _recorded_scenario(snapshot):
    return ScenarioSpec(
        name="recorded-continuation",
        data=DataSpec(
            datasets=[
                DatasetSpec(
                    source=LeRobotDataSource(
                        root=str(part.root),
                        repo_id="local/tiny",
                        split_episodes=part.split_episodes,
                        content_sha256=part.digest,
                    ),
                    split_type="keep",
                )
                for part in snapshot.parts
            ],
        ),
        pipeline=PipelineSpec(
            stages={
                "actor": [
                    LayerSpec(
                        component=nn_module(nn.Linear, 2, 2),
                        keys_in=["observation.state"],
                        keys_out=["command"],
                    ),
                    LayerSpec(
                        component=nn_module(nn.Dropout, p=0.25),
                        keys_in=["command"],
                        keys_out=["sampled_command"],
                    ),
                    LayerSpec(
                        component=RegressionLoss(),
                        keys_in=["sampled_command"],
                        keys_out=["imitation_loss"],
                        label_key="action",
                    ),
                ],
            },
        ),
        training=TrainingSpec(
            max_epochs=2,
            batch_size=2,
            accumulate_grad_batches=2,
            loss_keys={"imitation_loss": 1.0},
            seed=17,
            deterministic=True,
            accelerator="cpu",
            devices=1,
        ),
    )


@pytest.fixture
def restore_determinism():
    deterministic = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    yield
    torch.use_deterministic_algorithms(deterministic, warn_only=warn_only)


@pytest.mark.usefixtures("restore_determinism")
def test_recorded_collection_resume_pins_batches_and_losses_across_epoch(tmp_path):
    root = tmp_path / "collection"
    _write_recording(root, [("train", 0, 7), ("test", 20, 3)])
    contract = {
        "recipe_sha256": "recipe",
        "inputs": {"tasks": ["place"], "train_seed": 10, "test_seed": 30, "test_episodes": 1},
    }
    initial = initialize_collection(root, contract, 2)
    pinned = resolve_collection(root, initial)
    checkpoint = tmp_path / "partial.ckpt"
    options = {"enable_loggers": False, "enable_progress_bar": False}

    def samples(batches):
        return sorted(
            (state, action)
            for _, _, states, actions, _ in batches
            for state, action in zip(states, actions, strict=True)
        )

    class Trace(Callback):
        def __init__(self, *, interrupt=False):
            self.batches = []
            self.interrupt = interrupt

        def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
            x, y = batch
            self.batches.append(
                (
                    trainer.current_epoch,
                    batch_idx,
                    x["observation.state"].tolist(),
                    y["action"].tolist(),
                    outputs["loss"].item(),
                )
            )
            if self.interrupt and trainer.global_step == 1:
                trainer.save_checkpoint(checkpoint)
                raise RuntimeError("interrupted after an accumulated update")

    control = NexuSession(_recorded_scenario(pinned), log_dir=tmp_path / "control", **options)
    expected = Trace()
    control.trainer.callbacks.append(expected)
    control.fit()
    assert control.trainer.global_step == 4
    assert [batch[:2] for batch in expected.batches] == [
        (epoch, batch) for epoch in range(2) for batch in range(4)
    ]
    initial_samples = [([0, frame], [2, frame - 1]) for frame in range(7)]
    assert samples(expected.batches[:4]) == samples(expected.batches[4:]) == initial_samples
    assert all(np.isfinite(batch[-1]) for batch in expected.batches)
    assert any(batch[-1] > 0 for batch in expected.batches)

    interrupted = NexuSession(_recorded_scenario(pinned), log_dir=tmp_path / "first", **options)
    prefix = Trace(interrupt=True)
    interrupted.trainer.callbacks.append(prefix)
    with pytest.raises(RuntimeError, match="interrupted after an accumulated update"):
        interrupted.fit()
    assert len(prefix.batches) == 2

    with writer_guard(root):
        parent, manifest, part = append_plan(root, contract, 1)
        _write_recording(part, [("train", 10, 3)])
        published = publish_append(root, parent, manifest, part, 1)
    assert published != initial

    resumed = NexuSession.from_trainer_checkpoint(
        checkpoint, log_dir=tmp_path / "resume", **options
    )
    suffix = Trace()
    resumed.trainer.callbacks.append(suffix)
    resumed.fit()
    assert prefix.batches + suffix.batches == expected.batches
    assert resumed.trainer.global_step == control.trainer.global_step
    torch.testing.assert_close(
        resumed.lightning_module.state_dict(), control.lightning_module.state_dict(), rtol=0, atol=0
    )
    torch.testing.assert_close(
        resumed.trainer.optimizers[0].state_dict(),
        control.trainer.optimizers[0].state_dict(),
        rtol=0,
        atol=0,
    )

    latest = resolve_collection(root)
    assert latest.version == published
    fresh_scenario = _recorded_scenario(latest)
    fresh_scenario.training.max_epochs = 1
    fresh = NexuSession(fresh_scenario, log_dir=tmp_path / "fresh", **options)
    enlarged = Trace()
    fresh.trainer.callbacks.append(enlarged)
    fresh.fit()
    assert samples(enlarged.batches) == initial_samples + [
        ([10, frame], [12, frame - 1]) for frame in range(3)
    ]

    next((root / "data").glob("*/*.parquet")).write_bytes(b"damaged")
    with pytest.raises(ValueError, match="Collection part integrity failure"):
        NexuSession.from_trainer_checkpoint(
            checkpoint, log_dir=tmp_path / "damaged", **options
        ).fit()
