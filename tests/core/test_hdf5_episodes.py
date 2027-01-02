"""Local HDF5 recording input through the ordinary export and dataset paths."""

import io
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from nexuml.core.types import DataSpec, DatasetSpec, TemporalDatasetSpec, TensorFieldContract
from nexuml.data.creator import NexuDataCreator
from nexuml.data.export import export_data_module
from nexuml.data.exported import ExportedDataset
from nexuml_library.data.hdf5 import EpisodeCuration, HDF5EpisodeSource, write_hdf5_rgb_variants
from nexuml_library.data.lerobot import LeRobotDataSource


@pytest.fixture
def memory_recording(tmp_path, monkeypatch, request):
    """Keep the HDF5 image in memory so FUSE writes cannot corrupt the fixture."""
    h5 = pytest.importorskip("h5py")
    import nexuml_library.data.hdf5 as reader

    image = io.BytesIO()
    with h5.File(image, "w") as file:
        file.attrs["format_version"] = 1
        data = file.create_group("data")
        for episode_id in range(2):
            episode = data.create_group(f"demo_{episode_id}")
            episode.attrs.update(num_samples=3, seed=10 + episode_id, success=episode_id == 0)
            episode["obs/state"] = np.arange(6, dtype=np.float32).reshape(3, 2) + episode_id
            episode["actions"] = np.full((3, 2), episode_id + 0.125, dtype=np.float32)
            if getattr(request.node, "callspec", None) and (
                request.node.callspec.params.get("failure") == "invalid" and episode_id == 0
            ):
                episode["actions"][2] = np.nan
            episode["clock"] = np.array([3.0, 3.05, 3.2], dtype=np.float64)
            episode["labels/expert"] = np.array([True, False, False])
    contents = image.getvalue()
    root = tmp_path / "identity"
    root.write_bytes(b"identity")
    proxy = SimpleNamespace(
        File=lambda *_args, **_kwargs: h5.File(io.BytesIO(contents), "r"),
        Group=h5.Group,
        Dataset=h5.Dataset,
        HardLink=h5.HardLink,
    )
    monkeypatch.setattr(reader, "_h5py", lambda: proxy)
    return root


def test_ordered_loader_preserves_subset_aggregate(memory_recording):
    from torch.utils.data import DataLoader, Subset

    from nexuml.data.dataset import OrderedBatchView, ordered_batch
    from nexuml.data.loaders.torch_backend import _collate_tensordict
    from nexuml.data.super_dataset import SuperDataset

    source = _source(memory_recording, split_episodes={"train": ("demo_1", "demo_0")}).build()
    merged = SuperDataset({"a": source, "b": source}, label_names=[])
    selected = merged.take([8, 6, 7, 2, 0, 1, 5, 3, 4])
    indices = [2, 1, 0, 3, 4, 6, 8, 7]
    expected = [selected[i] for i in indices]
    actual = ordered_batch(selected, indices)
    for (x, y), (reference_x, reference_y) in zip(actual, expected):
        torch.testing.assert_close(x, reference_x)
        torch.testing.assert_close(y, reference_y)
    loader = DataLoader(OrderedBatchView(selected), batch_size=4, collate_fn=_collate_tensordict)
    batches = list(loader)
    assert torch.cat([x["sample_index"] for x, _ in batches]).tolist() == list(range(9))
    for index, (x, y) in enumerate(expected):
        # A Subset remains a view, including its non-monotonic index mapping.
        sx, sy = ordered_batch(Subset(selected, indices), [index])[0]
        torch.testing.assert_close(sx, x)
        torch.testing.assert_close(sy, y)


def test_ordered_loader_preserves_window_masks():
    from tensordict import TensorDict

    from nexuml.data.dataset import ordered_batch

    class Windows(torch.utils.data.Dataset):
        has_temporal_windows = True

        def __getitem__(self, index):
            return TensorDict({"action_is_pad": torch.tensor([index == 0, index == 2])}, []), None

        def __len__(self):
            return 3

    dataset = Windows()
    indices = [2, 0, 1]
    batches = ordered_batch(dataset, indices)
    for (x, y), index in zip(batches, indices):
        expected, _ = dataset[index]
        torch.testing.assert_close(x, expected)
        assert y is None


def test_paired_frame_batches_preserve_subset_labels(memory_recording):
    from nexuml.data.dataset import ordered_batch

    paired_frames = pytest.importorskip("nexulibrary.robotics.data.export")._PairedFrames

    source = _source(memory_recording, split_episodes={"train": ("demo_1", "demo_0")}).build()
    source.meta["terminated"] = False
    source.meta["truncated"] = False
    # The paired wrapper requires a dense 20 Hz clock.
    source.meta["timestamp"] = [3.0, 3.05, 3.1] * 2
    selected = paired_frames(source, "expert").take([5, 0, 3, 1])
    indices = [2, 0, 3, 1]
    expected = [selected[i] for i in indices]
    actual = ordered_batch(selected, indices)
    for (x, y), (reference_x, reference_y) in zip(actual, expected):
        torch.testing.assert_close(x, reference_x)
        torch.testing.assert_close(y, reference_y)


def test_native_export_batches_and_window_masks_match(memory_recording, tmp_path, monkeypatch):
    pytest.importorskip("lerobot")
    from nexuml.core.types import LoaderSpec
    from nexuml_library.data.hdf5 import _HDF5EpisodeDataset

    source = _source(memory_recording, split_episodes={"train": ("demo_1", "demo_0")})
    source = source.model_copy(
        update={"temporal": source.temporal.model_copy(update={"transition_valid_key": "expert"})}
    )
    calls = []
    original = _HDF5EpisodeDataset.__getitems__

    def track(dataset, indices):
        calls.append(len(indices))
        return original(dataset, indices)

    monkeypatch.setattr(_HDF5EpisodeDataset, "__getitems__", track)
    results = []
    for batch in (1, 3):
        module = NexuDataCreator().build(
            DataSpec(
                datasets=[DatasetSpec(source=source, split_type="keep")],
                loader=LoaderSpec(batch_size=batch),
            )
        )
        root = tmp_path / f"native-{batch}"
        export_data_module(module, root, backend="lerobot")
        restored = LeRobotDataSource(
            root=str(root),
            repo_id="local/recording",
            split_episodes={"train": (0, 1)},
            delta_timestamps={"action": (0, 0.05, 0.1)},
        ).build()
        results.append((ExportedDataset(root), restored))
    assert max(calls) == 3
    assert results[0][0].meta["timestamp"].tolist() == results[1][0].meta["timestamp"].tolist()
    for index in range(6):
        x1, y1 = results[0][1][index]
        x2, y2 = results[1][1][index]
        torch.testing.assert_close(x1, x2)
        torch.testing.assert_close(y1, y2)
    assert results[1][1][1][1]["action_is_pad"].tolist() == [False, True, True]
    assert results[1][1][2][1]["action_is_pad"].tolist() == [False, True, True]


@pytest.mark.parametrize("block", [1, 2, 3, 8])
def test_memory_hdf5_batched_values_and_clock_gaps(memory_recording, block):
    source = _source(memory_recording, split_episodes={"train": ("demo_1", "demo_0")}).build()
    selected = source.take([0, 1, 2, 3, 5, 4])
    samples = []
    for start in range(0, len(selected), block):
        samples.extend(selected.__getitems__(list(range(start, min(start + block, len(selected))))))
    assert selected.meta["timestamp"].tolist() == pytest.approx([3, 3.05, 3.2, 3, 3.2, 3.05])
    for index, frame in enumerate([0, 1, 2, 0, 2, 1]):
        episode = 1 if index < 3 else 0
        torch.testing.assert_close(
            samples[index][0]["observation.state"],
            torch.tensor([2 * frame + episode, 2 * frame + 1 + episode], dtype=torch.float32),
        )
        torch.testing.assert_close(samples[index][1]["action"], torch.full((2,), episode + 0.125))


@pytest.mark.parametrize("failure", ["invalid", "changed", "late"])
def test_ordered_export_does_not_publish_failed_block(
    memory_recording, tmp_path, monkeypatch, failure
):
    from nexuml.core.types import LoaderSpec
    from nexuml.data.export.backend import ExportBackend
    import nexuml.data.export.runner as runner
    from nexuml_library.data.hdf5 import _HDF5EpisodeDataset

    calls = []

    class Writer(ExportBackend):
        requires_raw_episodes = True
        stage_local_output = True

        def initialize(self, export_dir, *args, **kwargs):
            export_dir.mkdir()
            (export_dir / "partial").write_text("partial")

        def save_sample(self, index, features):
            calls.append(index)

        def finalize(self):
            if failure == "late":
                memory_recording.write_bytes(b"changed after reading")
                return {}
            pytest.fail("invalid output must not be finalized")

        @staticmethod
        def load_sample(export_dir, index):
            raise NotImplementedError

    original = _HDF5EpisodeDataset.__getitems__

    def fail_second(dataset, indices):
        if calls:
            if failure == "changed":
                memory_recording.write_bytes(b"changed identity")
        return original(dataset, indices)

    monkeypatch.setattr(runner, "get_export_backend", lambda name: Writer)
    monkeypatch.setattr(_HDF5EpisodeDataset, "__getitems__", fail_second)
    source = _source(memory_recording, split_episodes={"train": ("demo_1", "demo_0")})
    module = NexuDataCreator().build(
        DataSpec(
            datasets=[DatasetSpec(source=source, split_type="keep")],
            loader=LoaderSpec(batch_size=2),
        )
    )
    destination = tmp_path / "output"
    with pytest.raises(ValueError, match="nonfinite|changed"):
        export_data_module(module, destination, backend="test")
    assert calls == (list(range(6)) if failure == "late" else [0, 1])
    assert not destination.exists()


@pytest.fixture
def recording(tmp_path):
    h5 = pytest.importorskip("h5py")
    root = tmp_path / "recording.hdf5"
    with h5.File(root, "w") as file:
        file.attrs["format_version"] = 1
        data = file.create_group("data")
        data.attrs["env_args"] = json.dumps(
            {"env_name": "Example-Sim", "type": 2, "env_kwargs": {}}
        )
        for episode_id in range(2):
            episode = data.create_group(f"demo_{episode_id}")
            episode.attrs.update(num_samples=3, seed=10 + episode_id, success=episode_id == 0)
            episode["obs/state"] = np.arange(6, dtype=np.float32).reshape(3, 2) + episode_id
            episode["actions"] = np.full((3, 2), episode_id + 0.125, dtype=np.float32)
            episode["actions"][1] = -99.0
            episode["clock"] = np.array([3.0, 3.05, 3.1], dtype=np.float64)
            episode["labels/expert"] = np.array([True, False, False])
    return h5, root


def _source(root, **overrides):
    temporal = TemporalDatasetSpec(
        episode_key="episode",
        rate_hz=20,
        features={
            "observation.state": TensorFieldContract(shape=(2,), dtype="float32"),
            "action": TensorFieldContract(shape=(2,), dtype="float32"),
            "task": "text",
        },
    )
    return HDF5EpisodeSource.model_validate(
        {
            "root": str(root),
            "split_episodes": {"train": ("demo_1",), "val": ("demo_0",)},
            "tensor_paths": {"observation.state": "obs/state", "action": "actions"},
            "metadata_paths": {"expert": "labels/expert"},
            "timestamp_path": "clock",
            "format_version": 1,
            "task": "Move the object",
            "temporal": temporal,
            **overrides,
        }
    )


@pytest.mark.parametrize("block", [1, 2, 4, 20])
def test_hdf5_batch_matches_single_items_for_selected_frames(recording, block):
    _, root = recording
    dataset = _source(root).build().take([0, 1, 2, 3, 5, 4, 1])
    expected = [dataset[i] for i in range(len(dataset))]
    actual = []
    for start in range(0, len(dataset), block):
        actual.extend(dataset.__getitems__(list(range(start, min(start + block, len(dataset))))))
    for (x, y), (expected_x, expected_y) in zip(actual, expected):
        torch.testing.assert_close(x, expected_x)
        torch.testing.assert_close(y, expected_y)


def test_hdf5_batch_detects_invalid_and_changed_recordings(recording):
    h5, root = recording
    with h5.File(root, "r+") as file:
        file["data/demo_1/actions"][1] = np.nan
    dataset = _source(root).build()
    with pytest.raises(ValueError, match="nonfinite at frame 1"):
        dataset.__getitems__([0, 1, 2])
    with h5.File(root, "r+") as file:
        file["data/demo_1/actions"][1] = 0
    with pytest.raises(ValueError, match="changed"):
        dataset.__getitems__([0, 1])


def test_hdf5_source_reads_channels_last_video_under_a_chw_contract(recording):
    h5, root = recording
    rgb = np.arange(90, dtype=np.uint8).reshape(3, 2, 5, 3)
    with h5.File(root, "r+") as file:
        for episode in file["data"].values():
            episode["rgb"] = rgb
    base = _source(root)
    key = "observation.images.head"
    fields = {
        **base.temporal.features,
        key: TensorFieldContract(shape=(3, 2, 5), dtype="uint8", modality="video"),
    }
    spec = _source(
        root,
        tensor_paths={**base.tensor_paths, key: "rgb"},
        channels_last=(key,),
        temporal=base.temporal.model_copy(update={"features": fields}),
    )
    x, _ = spec.build()[0]
    torch.testing.assert_close(x[key], torch.from_numpy(rgb[0].transpose(2, 0, 1)))
    with pytest.raises(ValueError, match="disagrees with shape"):
        spec.model_copy(update={"channels_last": ()}).build()
    with pytest.raises(ValueError, match="must declare CHW video"):
        _source(root, channels_last=("observation.state",))


@pytest.mark.parametrize("backend", ["lerobot", "lerobot_lance"])
def test_hdf5_episode_export_preserves_original_times_and_outcomes(
    recording, tmp_path, backend, monkeypatch
):
    pytest.importorskip("lerobot")
    if backend == "lerobot_lance":
        pytest.importorskip("lerobot_lancedb")
    h5, root = recording
    with h5.File(root, "r+") as file:
        file["data/demo_0"].attrs["benchmark"] = True
        for episode in file["data"].values():
            episode["proposed"] = episode["actions"][:] + 1
            episode["executed"] = episode["actions"][:] + 2
    base = _source(root)
    action = base.temporal.features["action"]
    source = _source(
        root,
        split_episodes={"train": ("demo_1",), "test": ("demo_0",)},
        tensor_paths={**base.tensor_paths, "proposed": "proposed", "executed": "executed"},
        temporal=base.temporal.model_copy(
            update={"features": {**base.temporal.features, "proposed": action, "executed": action}}
        ),
        curation={
            "demo_0": EpisodeCuration(),
            "demo_1": EpisodeCuration(
                intervention=((0, 1),),
                imitation_eligible=((0, 1),),
                dynamics_eligible=((0, 2),),
                reward_eligible=((0, 3),),
            ),
        },
    )
    data = DataSpec(datasets=[DatasetSpec(source=source, split_type="keep")])
    module = NexuDataCreator().build(data)
    from nexuml_library.data.hdf5 import _HDF5EpisodeDataset

    batches = []
    original = _HDF5EpisodeDataset.__getitems__

    def tracked(dataset, indices):
        batches.append(len(indices))
        return original(dataset, indices)

    monkeypatch.setattr(_HDF5EpisodeDataset, "__getitems__", tracked)
    export = export_data_module(module, tmp_path / "dataset", backend=backend)
    assert max(batches) > 1
    restored = ExportedDataset(export)
    train = restored.get_split("train").take([2, 0])
    assert train.meta is not None
    assert train.meta["episode"].tolist() == ["demo_1", "demo_1"]
    assert train.meta["timestamp"].tolist() == pytest.approx([3.1, 3.0])
    assert train.meta["success"].tolist() == [False, False]
    assert train.meta["seed"].tolist() == [11, 11]
    test = restored.get_split("test")
    assert test.meta is not None
    assert test.meta["benchmark"].tolist() == [True] * 3
    provenance = train.meta.iloc[0]["provenance"]
    assert json.loads(provenance["environment_json"]) == {
        "env_name": "Example-Sim",
        "type": 2,
        "env_kwargs": {},
    }
    x, y = train[0]
    assert y is not None
    torch.testing.assert_close(x["observation.state"], torch.tensor([5.0, 6.0]))
    torch.testing.assert_close(y["action"], torch.tensor([1.125, 1.125]))
    native = LeRobotDataSource(
        root=str(export),
        repo_id="local/hdf5",
        split_episodes={"train": (0,)},
        input_keys=("observation.state", "proposed", "executed"),
    ).build()
    assert native.meta is not None and native.temporal is not None
    assert native.meta[native.temporal.timestamp_key].tolist() == pytest.approx([3.0, 3.05, 3.1])
    assert native.meta["success"].tolist() == [False] * 3
    assert native.meta["intervention"].tolist() == [True, False, False]
    assert native.meta["dynamics_eligible"].tolist() == [True, True, False]
    assert native.meta["reward_eligible"].tolist() == [True] * 3
    x, y = native[1]
    assert y is not None
    action = y["action"]
    assert isinstance(action, torch.Tensor)
    torch.testing.assert_close(x["proposed"], action + 1)
    torch.testing.assert_close(x["executed"], action + 2)
    curated = LeRobotDataSource(
        root=str(export),
        repo_id="local/hdf5",
        split_episodes={"train": (0,)},
        delta_timestamps={"action": (0.0, 0.05)},
        imitation_eligible_key="imitation_eligible",
    ).build()
    assert len(curated) == 1
    _, curated_actions = curated[0]
    assert curated_actions is not None
    assert curated_actions["action_is_pad"].tolist() == [False, True]
    assert len(native) == 3
    stats = curated.train_stats()["action"]
    assert stats["count"].tolist() == [1]
    np.testing.assert_array_equal(stats["mean"], [1.125, 1.125])
    with pytest.raises(ValueError, match="recorded NexuML splits"):
        LeRobotDataSource(
            root=str(export), repo_id="local/hdf5", split_episodes={"train": (1,)}
        ).build()


def test_hdf5_curation_rejects_benchmark_training_and_overlapping_intervals(recording):
    h5, root = recording
    with h5.File(root, "r+") as file:
        file["data/demo_0"].attrs["benchmark"] = True
    with pytest.raises(ValueError, match="benchmark episode .* must stay in the test split"):
        _source(root, split_episodes={"train": ("demo_0",)}).build()
    with pytest.raises(ValueError, match="invalid imitation_eligible intervals"):
        _source(
            root,
            split_episodes={"train": ("demo_1",)},
            curation={"demo_1": EpisodeCuration(imitation_eligible=((0, 2), (1, 3)))},
        ).build()


def test_persistent_rgb_variants_keep_train_lineage_and_supervision(recording, tmp_path):
    h5, root = recording
    cameras = ("front", "wrist")
    pixels = np.arange(36, dtype=np.uint8).reshape(3, 3, 2, 2) + 32
    with h5.File(root, "r+") as file:
        for episode in file["data"].values():
            for key in cameras:
                episode[f"obs/{key}"] = pixels
    source = _source(root)
    for key in cameras:
        source.temporal.features[key] = TensorFieldContract(
            shape=(3, 2, 2), dtype="uint8", modality="video"
        )
        source.tensor_paths[key] = f"obs/{key}"

    variant = tmp_path / "variant.hdf5"
    write_hdf5_rgb_variants(source, variant, brightness=0.25, seed=7)
    derivative = source.model_copy(
        update={"root": str(variant), "split_episodes": {"train": ("demo_1",)}}
    )
    merged = (
        NexuDataCreator()
        .build_dataset(
            DataSpec(
                datasets=[
                    DatasetSpec(source=item, split_type="keep") for item in (source, derivative)
                ]
            )
        )
        .get_split("train")
    )
    assert merged.meta is not None
    assert len(merged) == 6 and merged.meta["recording_group"].nunique() == 1
    with h5.File(variant, "r") as file, h5.File(root, "r") as original:
        assert list(file["data"]) == ["demo_1"]
        episode = file["data/demo_1"]
        gain = episode.attrs["rgb_brightness_gain"]
        assert gain == np.random.default_rng(7).uniform(0.75, 1.25)
        for key in cameras:
            np.testing.assert_array_equal(episode[f"obs/{key}"][:], np.rint(pixels * gain))
            np.testing.assert_array_equal(original[f"data/demo_1/obs/{key}"][:], pixels)
        np.testing.assert_array_equal(episode["actions"][:], original["data/demo_1/actions"][:])
        np.testing.assert_array_equal(episode["clock"][:], original["data/demo_1/clock"][:])
    with pytest.raises(ValueError, match="variants are training episodes"):
        derivative.model_copy(update={"split_episodes": {"test": ("demo_1",)}}).build()


@pytest.mark.parametrize(
    ("failure", "message"),
    [
        ("bad_count", "missing declared frames"),
        ("out_of_order", "invalid frame timestamps"),
        ("external_link", "nonlocal HDF5 field"),
    ],
)
def test_hdf5_rejects_malformed_inputs_before_loading_frames(recording, failure, message):
    h5, root = recording
    with h5.File(root, "a") as file:
        episode = file["data/demo_1"]
        if failure == "bad_count":
            episode.attrs["num_samples"] = 4
        elif failure == "out_of_order":
            episode["clock"][:] = [3.0, 3.1, 3.05]
        else:
            del episode["actions"]
            episode["actions"] = h5.ExternalLink("other.hdf5", "/actions")
    with pytest.raises(ValueError, match=message):
        _source(root).build()
