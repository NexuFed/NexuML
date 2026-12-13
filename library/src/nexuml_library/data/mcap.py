"""Read frame-aligned episodes from local ROS 2 MCAP files."""

from __future__ import annotations

import hashlib
from importlib import import_module
from pathlib import Path
from typing import Literal, Self

import numpy as np
import pandas as pd
import torch
from pydantic import Field, model_validator
from tensordict import TensorDict

from nexuml.core.components import DataSourceDefinition
from nexuml.core.discovery import data_source
from nexuml.core.types import SpecModel, TemporalDatasetSpec, TensorFieldContract
from nexuml.data.dataset import NexuDataset


class MCAPField(SpecModel):
    """A topic and optional attribute path; RGB mappings consume the image message."""

    topic: str = Field(pattern=r"^/\S+$")
    field: str | None = Field(default=None, pattern=r"^\w+(\.\w+)*$")


@data_source("ROS2MCAPEpisodes")
class ROS2MCAPEpisodeSource(DataSourceDefinition):
    """One local file per episode, sampled on the commanded-action clock by default."""

    split_files: dict[Literal["train", "val", "test"], tuple[str, ...]]
    fields: dict[str, MCAPField]
    temporal: TemporalDatasetSpec
    clock_key: str = "action"
    target_keys: tuple[str, ...] = ("action",)
    timebase: Literal["log", "header"] = "log"
    task: str | None = Field(default=None, pattern=r"\S")

    @model_validator(mode="after")
    def _validate_mapping(self) -> Self:
        contract = self.temporal
        if contract.episode_key is None or contract.stream_key is not None:
            raise ValueError("MCAP requires one episode identity per file")
        if contract.split_group_key not in (None, contract.episode_key):
            raise ValueError("MCAP split groups are the individual recording files")
        if not self.fields or self.clock_key not in self.fields:
            raise ValueError("MCAP requires a mapped reference clock field")
        if not set(self.target_keys) < self.fields.keys() or len(set(self.target_keys)) != len(
            self.target_keys
        ):
            raise ValueError("MCAP targets must be unique mapped fields and leave an input")
        text = {key for key, feature in contract.features.items() if feature == "text"}
        if text and (text != {"task"} or self.task is None):
            raise ValueError("MCAP supports only the explicitly supplied task text")
        if contract.features.keys() - text != self.fields.keys():
            raise ValueError("Map every declared MCAP tensor feature")
        if contract.feature_timestamp_keys.keys() != self.fields.keys():
            raise ValueError("Declare the aligned source timestamp column for every MCAP feature")
        columns = (
            contract.episode_key,
            contract.timestamp_key,
            *contract.feature_timestamp_keys.values(),
            "frame_index",
            "source_dataset",
            "split",
            "task",
            "provenance",
        )
        if len(set(columns)) != len(columns):
            raise ValueError("MCAP metadata columns cannot collide")
        return self

    def build(self) -> NexuDataset:
        """Decode and align selected local recordings.

        Returns:
            A dataset with original sensor times, splits and recording identity.
        """
        return _MCAPDataset(self)


def _read_ros2_messages(file, topics):
    try:
        make_reader = import_module("mcap.reader").make_reader
        no_decoder = import_module("mcap.exceptions").DecoderNotFoundError
        decoder = import_module("mcap_ros2.decoder").DecoderFactory()
    except ImportError as exc:
        raise ImportError("ROS 2 MCAP data requires nexuml-library[robot-data]") from exc
    reader = make_reader(file, validate_crcs=True, decoder_factories=[decoder])
    try:
        yield from reader.iter_decoded_messages(topics=list(topics))
    except no_decoder as exc:
        raise ValueError(
            "Mapped MCAP topics must carry ROS 2 CDR messages. For Isaac Capture tracker "
            "files, use native Isaac replay and a task recorder to create an episodic HDF5 export."
        ) from exc


def _stamp(message, value, topic: str, timebase: str) -> int:
    if timebase == "log":
        return message.log_time
    stamp = getattr(getattr(value, "header", None), "stamp", None)
    if stamp is None or stamp.sec < 0 or not 0 <= stamp.nanosec < 1_000_000_000:
        raise ValueError(f"MCAP topic {topic!r} lacks a valid header timestamp")
    return stamp.sec * 1_000_000_000 + stamp.nanosec


def _tensor(schema, value, mapping: MCAPField, contract: TensorFieldContract) -> torch.Tensor:
    if contract.modality == "video" and mapping.field is None:
        if schema is None or schema.name not in {"sensor_msgs/msg/Image", "sensor_msgs/Image"}:
            raise ValueError(f"MCAP RGB topic {mapping.topic!r} requires sensor_msgs/Image")
        if (
            value.encoding not in {"rgb8", "bgr8"}
            or contract.shape != (3, value.height, value.width)
            or contract.dtype != "uint8"
            or value.step < 3 * value.width
            or len(value.data) != value.height * value.step
        ):
            raise ValueError(f"MCAP RGB topic {mapping.topic!r} has incompatible image layout")
        data = np.frombuffer(bytes(value.data), dtype=np.uint8).reshape(value.height, value.step)
        array = data[:, : 3 * value.width].reshape(value.height, value.width, 3).transpose(2, 0, 1)
        if value.encoding == "bgr8":
            array = array[::-1]
        return torch.from_numpy(array.copy())

    if mapping.field is not None:
        for attribute in mapping.field.split("."):
            value = getattr(value, attribute, None)
    array = np.asarray(value)
    dtype = np.dtype(contract.dtype)
    if (
        array.shape != contract.shape
        or not np.can_cast(array.dtype, dtype, casting="same_kind")
        or not np.isfinite(array).all()
    ):
        raise ValueError(f"MCAP topic {mapping.topic!r} field {mapping.field!r} has invalid data")
    if dtype.kind in "iu":
        limits = np.iinfo(dtype.name)
        if (array < limits.min).any() or (array > limits.max).any():
            raise ValueError(f"MCAP topic {mapping.topic!r} exceeds its integer dtype")
    converted = array.astype(dtype)
    if not np.isfinite(converted).all():
        raise ValueError(f"MCAP topic {mapping.topic!r} exceeds its floating-point dtype")
    return torch.from_numpy(converted)


class _MCAPDataset(NexuDataset):
    def __init__(self, spec: ROS2MCAPEpisodeSource):
        self.temporal = spec.temporal.model_copy(
            update={"split_group_key": spec.temporal.episode_key}
        )
        self.target_keys = spec.target_keys
        self.episodes: dict[str, dict[str, list[torch.Tensor]]] = {}
        self.row_ids: dict[str, dict[str, np.ndarray]] = {}
        files = [
            (split, Path(file).expanduser().resolve())
            for split, paths in spec.split_files.items()
            for file in paths
        ]
        if not files or len(files) != len({path for _, path in files}):
            raise ValueError("MCAP files must be unique across retained splits")
        meta = [self._read_episode(spec, path, split) for split, path in files]
        super().__init__(meta=pd.concat(meta, ignore_index=True), label_names=[])

    def _read_episode(self, spec: ROS2MCAPEpisodeSource, path: Path, split: str) -> pd.DataFrame:
        timestamps: dict[str, list[int]] = {key: [] for key in spec.fields}
        values: dict[str, list[torch.Tensor]] = {key: [] for key in spec.fields}
        topics: dict[str, list[str]] = {}
        for key, mapping in spec.fields.items():
            topics.setdefault(mapping.topic, []).append(key)
        with path.open("rb") as file:
            for schema, channel, message, value in _read_ros2_messages(file, topics):
                stamp = _stamp(message, value, channel.topic, spec.timebase)
                for key in topics[channel.topic]:
                    if timestamps[key] and stamp <= timestamps[key][-1]:
                        raise ValueError(f"MCAP {path.name} field {key!r} timestamps must increase")
                    feature = spec.temporal.features[key]
                    assert isinstance(feature, TensorFieldContract)
                    timestamps[key].append(stamp)
                    values[key].append(_tensor(schema, value, spec.fields[key], feature))
            file.seek(0)
            digest = hashlib.file_digest(file, "sha256").hexdigest()

        if missing := [key for key, stamps in timestamps.items() if not stamps]:
            raise ValueError(f"MCAP {path.name} is missing required fields {missing}")
        if digest in self.episodes:
            raise ValueError(f"MCAP {path.name} duplicates a selected recording")
        anchor = np.asarray(timestamps[spec.clock_key], dtype=np.int64)
        contract = spec.temporal
        if contract.rate_hz is not None and not np.allclose(
            np.diff(anchor) / 1e9, 1 / contract.rate_hz, atol=1e-4, rtol=0
        ):
            raise ValueError(f"MCAP {path.name} reference clock does not match the recorded rate")
        episode_key = contract.episode_key
        assert episode_key is not None
        meta = pd.DataFrame(
            {
                episode_key: digest,
                contract.timestamp_key: (anchor - anchor[0]) / 1e9,
                "frame_index": np.arange(len(anchor)),
                "source_dataset": str(path),
                "split": split,
                "task": spec.task,
                "provenance": [
                    {
                        "content_sha256": digest,
                        "timebase": spec.timebase,
                        "start_ns": int(anchor[0]),
                    }
                ]
                * len(anchor),
            }
        )
        rows = {}
        for key, stamps in timestamps.items():
            times = np.asarray(stamps, dtype=np.int64)
            aligned = np.searchsorted(times, anchor, side="right") - 1
            matched = times[aligned.clip(min=0)]
            invalid = (aligned < 0) | (anchor - matched > contract.max_frame_skew_s * 1e9)
            if invalid.any():
                raise ValueError(
                    f"MCAP {path.name} field {key!r} has {invalid.sum()} missing or stale frames"
                )
            meta[contract.feature_timestamp_keys[key]] = (matched - anchor[0]) / 1e9
            rows[key] = aligned
        self.episodes[digest] = values
        self.row_ids[digest] = rows
        return meta

    def validate_split_type(self, split_type: str) -> None:
        if split_type != "keep":
            raise ValueError("Use split_type='keep' to preserve MCAP episode splits")

    def __getitem__(self, index: int) -> tuple[TensorDict, TensorDict | None]:
        assert self.meta is not None and self.temporal is not None
        assert self.temporal.episode_key is not None
        row = self.meta.iloc[index]
        episode, frame = row[self.temporal.episode_key], row["frame_index"]
        inputs, targets = {}, {}
        for key, values in self.episodes[episode].items():
            target = targets if key in self.target_keys else inputs
            target[key] = values[self.row_ids[episode][key][frame]].clone()
        return TensorDict(inputs, []), TensorDict(targets, []) if targets else None
