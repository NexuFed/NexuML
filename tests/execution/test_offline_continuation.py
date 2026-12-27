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
from nexuml.core.serialization import lower_model
from nexuml.core.types import (
    DataSpec,
    DatasetSpec,
    LayerSpec,
    LoaderSpec,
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
from nexuml.data.dataset import NexuDataset
from nexuml.data.loaders.definitions import DaliLoader
from nexuml.data.loaders.torch_backend import _ResumableDataLoader
from nexuml.data.module import NexuDataModule
from nexuml.training.lightning import NexuSession, _offline_continuation
from nexuml.training.local_fit import local_fit_manifest
from nexuml_library.data.lerobot import LeRobotDataSource
from nexuml_library.layers.loss.regression_loss import RegressionLoss


@pytest.mark.parametrize("field", ["pipeline", "data", "training", "policy"])
def test_same_budget_does_not_bypass_resume_selection_validation(field):
    saved = ScenarioSpec(name="continuation")
    requested = saved.model_copy(deep=True)
    if field == "data":
        requested.data.loader.batch_size = 99
    elif field == "training":
        assert isinstance(requested.training, TrainingSpec)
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


def test_metadata_weights_follow_subset_indices():
    dataset = NexuDataset(
        meta=pd.DataFrame({"identity": range(8), "weight": range(1, 9)}),
        label_names=["identity"],
    )
    module = NexuDataModule(dataset, LoaderSpec(batch_size=2, sample_weight_column="weight"))
    module.setup()
    loader = module.train_dataloader()
    identities = [int(y["identity"].item()) for _, y in loader.dataset]
    assert identities != list(range(len(identities)))
    assert loader.sampler.num_samples == len(identities)
    assert loader.sampler.replacement
    assert loader.sampler.weights.tolist() == [identity + 1 for identity in identities]


@pytest.mark.parametrize(
    "values, error",
    [
        (None, "Missing sample_weight_column"),
        ([1, "bad"], "positive finite numeric weights"),
        ([[1], [2]], "positive finite numeric weights"),
        ([True, False], "positive finite numeric weights"),
        ([1, 0], "positive finite numeric weights"),
        ([1, -1], "positive finite numeric weights"),
        ([1, float("nan")], "positive finite numeric weights"),
        ([1, float("inf")], "positive finite numeric weights"),
    ],
)
def test_metadata_weight_validation(values, error):
    meta = pd.DataFrame({"split": ["train", "train"]})
    if values is not None:
        meta["weight"] = values
    module = NexuDataModule(
        NexuDataset(meta=meta, label_names=[]),
        LoaderSpec(sample_weight_column="weight"),
        split_by_column=True,
    )
    module.setup()
    with pytest.raises(ValueError, match=error):
        module.train_dataloader()


def test_metadata_weight_validation_rejects_misaligned_subset():
    class MisalignedDataset(NexuDataset):
        def __len__(self):
            return super().__len__() + 1

    dataset = MisalignedDataset(meta=pd.DataFrame({"weight": [1, 2, 3]}), label_names=[])
    module = NexuDataModule(dataset, LoaderSpec(sample_weight_column="weight"))
    module.setup()
    with pytest.raises(ValueError, match="requires aligned train metadata"):
        module.train_dataloader()


@pytest.mark.parametrize(
    "options, error",
    [
        ({"weighted_sampling": True}, "cannot be combined with weighted_sampling"),
        ({"backend": DaliLoader()}, "requires the torch loader backend"),
    ],
)
def test_metadata_weights_require_unambiguous_torch_sampler(options, error):
    loader = LoaderSpec(sample_weight_column="weight", **options)
    module = NexuDataModule(NexuDataset(), loader)
    with pytest.raises(ValueError, match=error):
        module.train_dataloader()


def test_metadata_weight_column_serialization_and_local_fit_guard():
    assert "sample_weight_column" not in LoaderSpec().to_dict()
    assert "sample_weight_column" not in lower_model(LoaderSpec())
    loader = LoaderSpec(sample_weight_column="weight")
    assert lower_model(loader)["sample_weight_column"] == "weight"
    recipe = ScenarioSpec(name="weighted", data=DataSpec(loader=loader))
    with pytest.raises(
        ValueError, match=r"Local fit does not support data\.loader\.sample_weight_column"
    ):
        local_fit_manifest(recipe, {})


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
                weight = 1 + frame + 3 * marker if split == "train" else 0
                rows.append((len(rows), f"parent-{marker}", split, "place", weight))
            recording.save_episode()
    finally:
        recording.finalize()
    pd.DataFrame(
        rows, columns=pd.Index(["export_index", "parent", "split", "task", "weight"])
    ).to_parquet(root / "metadata.parquet")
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


def _recorded_scenario(snapshot, *, epochs=2, weight_column=None):
    chunked = weight_column is not None
    chunk_view = (
        [
            LayerSpec(
                component=nn_module(nn.Unflatten, dim=-1, unflattened_size=(2, 2)),
                keys_in=["sampled_command"],
                keys_out=["sampled_chunk"],
            )
        ]
        if chunked
        else []
    )
    return ScenarioSpec(
        name="recorded-continuation",
        data=DataSpec(
            loader=LoaderSpec(sample_weight_column=weight_column),
            datasets=[
                DatasetSpec(
                    source=LeRobotDataSource(
                        root=str(part.root),
                        repo_id="local/tiny",
                        split_episodes=part.split_episodes,
                        content_sha256=part.digest,
                        delta_timestamps={"action": (0.0, 0.1)} if chunked else {},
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
                        component=nn_module(nn.Linear, 2, 4 if chunked else 2),
                        keys_in=["observation.state"],
                        keys_out=["command"],
                    ),
                    LayerSpec(
                        component=nn_module(nn.Dropout, p=0.25),
                        keys_in=["command"],
                        keys_out=["sampled_command"],
                    ),
                    *chunk_view,
                    LayerSpec(
                        component=RegressionLoss(),
                        keys_in=["sampled_chunk" if chunked else "sampled_command"],
                        keys_out=["imitation_loss"],
                        label_key="action",
                    ),
                ],
            },
        ),
        training=TrainingSpec(
            max_epochs=epochs,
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
@pytest.mark.parametrize("weight_column", [None, "weight"], ids=["coverage", "weighted"])
def test_recorded_collection_resume_pins_batches_and_losses_across_epoch(tmp_path, weight_column):
    root = tmp_path / "collection"
    _write_recording(root, [("train", 0, 7), ("test", 20, 3)])
    contract = {
        "recipe_sha256": "recipe",
        "inputs": {"tasks": ["place"], "train_seed": 10, "test_seed": 30, "test_episodes": 1},
    }
    initial = initialize_collection(root, contract, 2)
    pinned = resolve_collection(root, initial)
    checkpoint = tmp_path / "partial.ckpt"

    def session(name, snapshot, *, epochs=2):
        return NexuSession(
            _recorded_scenario(snapshot, epochs=epochs, weight_column=weight_column),
            log_dir=tmp_path / name,
            enable_loggers=False,
            enable_progress_bar=False,
        )

    def restore(name):
        return NexuSession.from_trainer_checkpoint(
            checkpoint, log_dir=tmp_path / name, enable_loggers=False, enable_progress_bar=False
        )

    def samples(batches):
        return sorted(
            (state, action[0] if weight_column is not None else action)
            for _, _, states, actions, _, _ in batches
            for state, action in zip(states, actions, strict=True)
        )

    class Trace(Callback):
        def __init__(self, session, *, interrupt=False):
            self.batches = []
            self.interrupt = interrupt
            session.trainer.callbacks.append(self)

        def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
            x, y = batch
            pads = y.get("action_is_pad")
            self.batches.append(
                (
                    trainer.current_epoch,
                    batch_idx,
                    x["observation.state"].tolist(),
                    y["action"].tolist(),
                    pads.tolist() if pads is not None else None,
                    outputs["loss"].item(),
                )
            )
            if self.interrupt and trainer.global_step == 1:
                trainer.save_checkpoint(checkpoint)
                raise RuntimeError("interrupted after an accumulated update")

    control = session("control", snapshot=pinned)
    expected = Trace(control)
    control.fit()
    assert control.trainer.global_step == 4
    assert [batch[:2] for batch in expected.batches] == [
        (epoch, batch) for epoch in range(2) for batch in range(4)
    ]
    assert [batch[2] for batch in expected.batches[:4]] != [
        batch[2] for batch in expected.batches[4:]
    ]
    initial_samples = [([0, frame], [2, frame - 1]) for frame in range(7)]
    if weight_column is None:
        assert samples(expected.batches[:4]) == samples(expected.batches[4:]) == initial_samples
    else:
        assert control.data_module.train_dataloader().sampler.weights.tolist() == list(range(1, 8))
        for batches in (expected.batches[:4], expected.batches[4:]):
            selected = samples(batches)
            assert len(selected) == 7
            assert all(sample in initial_samples for sample in selected)
    assert all(np.isfinite(batch[-1]) for batch in expected.batches)
    assert any(batch[-1] > 0 for batch in expected.batches)

    interrupted = session("first", snapshot=pinned)
    prefix = Trace(interrupted, interrupt=True)
    with pytest.raises(RuntimeError, match="interrupted after an accumulated update"):
        interrupted.fit()
    assert len(prefix.batches) == 2

    with writer_guard(root):
        parent, manifest, part = append_plan(root, contract, 1)
        _write_recording(part, [("train", 10, 3)])
        published = publish_append(root, parent, manifest, part, 1)
    assert published != initial

    resumed = restore("resume")
    suffix = Trace(resumed)
    resumed.fit()
    assert prefix.batches + suffix.batches == expected.batches
    if weight_column is not None:
        masks = [
            (state, mask)
            for _, _, states, _, pads, _ in suffix.batches
            for state, mask in zip(states, pads, strict=True)
        ]
        assert ([0, 6], [False, True]) in masks
        assert all(mask == [False, state[1] == 6] for state, mask in masks)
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
    fresh = session("fresh", latest, epochs=1)
    enlarged = Trace(fresh)
    fresh.fit()
    appended_samples = [([10, frame], [12, frame - 1]) for frame in range(3)]
    selected = samples(enlarged.batches)
    if weight_column is None:
        assert selected == initial_samples + appended_samples
    else:
        assert fresh.data_module.train_dataloader().sampler.weights.tolist() == [
            *range(1, 8),
            31,
            32,
            33,
        ]
        assert len(selected) == 10
        assert all(sample in initial_samples + appended_samples for sample in selected)
        assert any(sample in appended_samples for sample in selected)

    next((root / "data").glob("*/*.parquet")).write_bytes(b"damaged")
    with pytest.raises(ValueError, match="Collection part integrity failure"):
        restore("damaged").fit()
