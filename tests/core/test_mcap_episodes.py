"""Verify ROS 2 CDR decoding and causal alignment without a ROS installation."""

import hashlib
import shutil

import pytest
import torch

from nexuml.core.types import DataSpec, DatasetSpec, TemporalDatasetSpec, TensorFieldContract
from nexuml.data.creator import NexuDataCreator
from nexuml.data.export import export_data_module
from nexuml.data.exported import ExportedDataset
from nexuml_library.data.lerobot import LeRobotDataSource
from nexuml_library.data.mcap import MCAPField, ROS2MCAPEpisodeSource


_HEADER = """\
================================================================================
MSG: std_msgs/Header
builtin_interfaces/Time stamp
string frame_id
================================================================================
MSG: builtin_interfaces/Time
int32 sec
uint32 nanosec
"""


def _write_mcap(path, *, stale=False):
    Writer = pytest.importorskip("mcap_ros2.writer").Writer
    with path.open("wb") as file:
        writer = Writer(file)
        vector = writer.register_msgdef(
            "fixture_msgs/msg/Vector", "std_msgs/Header header\nfloat32[] data\n" + _HEADER
        )
        image = writer.register_msgdef(
            "sensor_msgs/msg/Image",
            "std_msgs/Header header\nuint32 height\nuint32 width\nstring encoding\n"
            "uint8 is_bigendian\nuint32 step\nuint8[] data\n" + _HEADER,
        )

        def write(topic, schema, ms, values):
            stamp = {"sec": 1, "nanosec": ms * 1_000_000}
            values["header"] = {"stamp": stamp, "frame_id": "test"}
            log_time = 1_000_000_000 + stamp["nanosec"]
            writer.write_message(topic, schema, values, log_time=log_time, publish_time=log_time)

        for ms in (10, 60, 110):
            write("/action", vector, ms, {"data": [ms / 100, -ms / 100]})
        for ms in range(0, 120, 20):
            write("/state", vector, ms, {"data": [ms, -ms]})
        for ms in (5,) if stale else (5, 65, 105):
            write(
                "/camera",
                image,
                ms,
                {
                    "height": 2,
                    "width": 2,
                    "encoding": "bgr8",
                    "is_bigendian": 0,
                    "step": 8,
                    "data": [0, 0, ms, 0, 0, ms, 191, 191] * 2,
                },
            )
        writer.finish()
    return path


def _source(path, **updates):
    camera = "observation.images.front"
    return ROS2MCAPEpisodeSource(
        split_files=updates.get("split_files", {"train": (str(path),)}),
        timebase=updates.get("timebase", "log"),
        task="Move the object",
        fields={
            "action": MCAPField(topic="/action", field="data"),
            "observation.state": MCAPField(topic="/state", field="data"),
            camera: MCAPField(topic="/camera"),
        },
        temporal=TemporalDatasetSpec(
            episode_key="episode",
            rate_hz=20,
            max_frame_skew_s=0.06,
            features={
                "action": TensorFieldContract(shape=(2,), dtype="float32"),
                "observation.state": TensorFieldContract(shape=(2,), dtype="float32"),
                camera: TensorFieldContract(shape=(3, 2, 2), dtype="uint8", modality="video"),
                "task": "text",
            },
            feature_timestamp_keys={
                "action": "action_time",
                "observation.state": "state_time",
                camera: "camera_time",
            },
        ),
    )


@pytest.mark.parametrize("timebase", ["log", "header"])
@pytest.mark.parametrize("backend", ["lerobot", "lerobot_lance"])
def test_align_mcap_episode_on_action_clock_and_export(tmp_path, timebase, backend):
    pytest.importorskip("lerobot")
    if backend == "lerobot_lance":
        pytest.importorskip("lerobot_lancedb")
    path = _write_mcap(tmp_path / "recording.mcap")
    data = DataSpec(
        datasets=[DatasetSpec(source=_source(path, timebase=timebase), split_type="keep")]
    )
    module = NexuDataCreator().build(data)
    dataset = module.dataset
    assert dataset.meta is not None
    assert dataset.meta["timestamp"].tolist() == pytest.approx([0.0, 0.05, 0.1])
    assert dataset.meta["camera_time"].tolist() == pytest.approx([-0.005, -0.005, 0.095])
    assert dataset.meta["state_time"].tolist() == pytest.approx([-0.01, 0.05, 0.09])
    x, y = dataset[1]
    assert y is not None
    torch.testing.assert_close(x["observation.state"], torch.tensor([60.0, -60.0]))
    torch.testing.assert_close(y["action"], torch.tensor([0.6, -0.6]))
    assert x["observation.images.front"][:, 0, 0].tolist() == [5, 0, 0]
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    assert dataset.meta["episode"].tolist() == [digest] * 3

    output = export_data_module(module, tmp_path / "export", backend=backend)
    restored = ExportedDataset(output)
    assert restored.meta is not None
    assert restored.meta["episode"].tolist() == [digest] * 3
    assert restored.meta.iloc[0]["provenance"]["timebase"] == timebase
    restored_y = restored[1][1]
    assert restored_y is not None
    torch.testing.assert_close(restored_y["action"], y["action"])
    native = LeRobotDataSource(
        root=str(output),
        repo_id="local/recording",
        split_episodes={"train": (0,)},
        delta_timestamps={"action": (0.0, 0.05)},
    ).build()
    assert native.meta is not None
    assert native.meta["task"].tolist() == ["Move the object"] * 3
    assert native.meta["timestamp"].tolist() == pytest.approx([0.0, 0.05, 0.1])
    (_, final), (_, previous) = native[2], native[1]
    assert final is not None and previous is not None
    torch.testing.assert_close(previous["action"], torch.tensor([[0.6, -0.6], [1.1, -1.1]]))
    torch.testing.assert_close(final["action"], torch.tensor([[1.1, -1.1], [1.1, -1.1]]))
    assert final["action_is_pad"].tolist() == [False, True]


def test_mcap_rejects_stale_frames_and_copies_in_different_splits(tmp_path):
    stale = _write_mcap(tmp_path / "stale.mcap", stale=True)
    with pytest.raises(ValueError, match="observation.images.front.*1 missing or stale"):
        _source(stale).build()
    source = _write_mcap(tmp_path / "source.mcap")
    duplicate = shutil.copyfile(source, tmp_path / "duplicate.mcap")
    with pytest.raises(ValueError, match="duplicates a selected recording"):
        _source(source, split_files={"train": (str(source),), "test": (str(duplicate),)}).build()
    data = DataSpec(
        datasets=[
            DatasetSpec(source=_source(source), split_type="keep"),
            DatasetSpec(
                source=_source(duplicate, split_files={"test": (str(duplicate),)}),
                split_type="keep",
            ),
        ]
    )
    with pytest.raises(ValueError, match="temporal split group"):
        NexuDataCreator().build(data)


def test_mcap_rejects_native_tracker_payloads_with_conversion_guidance(tmp_path):
    Writer = pytest.importorskip("mcap.writer").Writer
    pytest.importorskip("mcap_ros2.decoder")
    path = tmp_path / "tracker.mcap"
    with path.open("wb") as file:
        writer = Writer(file)
        writer.start()
        channel = writer.register_channel("/action", "flatbuffer", schema_id=0)
        writer.add_message(channel, log_time=0, publish_time=0, data=b"tracker")
        writer.finish()
    with pytest.raises(ValueError, match="ROS 2 CDR.*Isaac Capture.*HDF5"):
        _source(path).build()
