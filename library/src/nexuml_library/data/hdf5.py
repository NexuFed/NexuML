"""Read local episodic HDF5 recordings through explicit field mappings."""

from __future__ import annotations

import json
import math
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Annotated, Literal, Self

import numpy as np
import pandas as pd
import torch
from pydantic import BaseModel, Field, model_validator
from tensordict import TensorDict

from nexuml.core.components import DataSourceDefinition
from nexuml.core.discovery import data_source
from nexuml.core.types import TemporalDatasetSpec, TensorFieldContract
from nexuml.data.dataset import NexuDataset


_RelativePath = Annotated[str, Field(min_length=1)]
_RECORDING_GROUP = "recording_group"


class EpisodeCuration(BaseModel, extra="forbid"):
    """Explicit approved half-open frame intervals; unlisted frames are ineligible."""

    intervention: tuple[tuple[int, int], ...] = ()
    imitation_eligible: tuple[tuple[int, int], ...] = ()
    dynamics_eligible: tuple[tuple[int, int], ...] = ()
    reward_eligible: tuple[tuple[int, int], ...] = ()


@data_source("HDF5Episodes")
class HDF5EpisodeSource(DataSourceDefinition):
    """Map named episode groups and fields to NexuML tensors.

    Video contracts use CHW shapes; declare ``channels_last`` for HWC recordings.
    """

    root: str = Field(min_length=1)
    episode_group: _RelativePath = "data"
    split_episodes: dict[Literal["train", "val", "test"], tuple[_RelativePath, ...]]
    tensor_paths: dict[str, _RelativePath]
    channels_last: tuple[str, ...] = ()
    metadata_paths: dict[str, _RelativePath] = Field(default_factory=dict)
    target_keys: tuple[str, ...] = ("action",)
    temporal: TemporalDatasetSpec
    timestamp_path: _RelativePath | None = None
    task: str | None = None
    format_version: int | None = Field(default=None, ge=0)
    curation: dict[_RelativePath, EpisodeCuration] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_mapping(self) -> Self:
        episodes = [name for names in self.split_episodes.values() for name in names]
        if not episodes or len(set(episodes)) != len(episodes) or any("/" in s for s in episodes):
            raise ValueError("Select unique HDF5 episode group names across splits")
        if self.curation and self.curation.keys() != set(episodes):
            raise ValueError("Declare HDF5 curation for every selected episode")
        for path in (
            self.episode_group,
            *episodes,
            *self.tensor_paths.values(),
            *self.metadata_paths.values(),
            self.timestamp_path,
        ):
            if path is not None and any(
                not part or part in {".", ".."} for part in path.split("/")
            ):
                raise ValueError(f"HDF5 paths must use local group-relative names: {path!r}")
        declared_tensors = {
            key
            for key, field in self.temporal.features.items()
            if isinstance(field, TensorFieldContract)
        }
        if not declared_tensors or declared_tensors != self.tensor_paths.keys():
            raise ValueError("Map every declared HDF5 tensor field exactly once")
        for key in self.channels_last:
            field = self.temporal.features.get(key)
            if not isinstance(field, TensorFieldContract) or (
                field.modality != "video" or len(field.shape) != 3
            ):
                raise ValueError(f"HDF5 channels_last field {key!r} must declare CHW video")
        if (
            set(self.target_keys) - declared_tensors
            or len(set(self.target_keys)) != len(self.target_keys)
            or declared_tensors == set(self.target_keys)
        ):
            raise ValueError(
                "HDF5 targets must be unique declared fields and leave at least one input"
            )
        if self.temporal.episode_key is None:
            raise ValueError("HDF5 episode input requires an episode metadata key")
        mapped_keys = (
            self.temporal.episode_key,
            self.temporal.timestamp_key,
            self.temporal.stream_key,
            self.temporal.split_group_key,
        )
        reserved = {
            "frame_index",
            "split",
            "source_dataset",
            "provenance",
            "seed",
            "success",
            "benchmark",
            "rgb_brightness_gain",
        }
        if self.curation:
            reserved.update(EpisodeCuration.model_fields)
        if self.temporal.split_group_key is None:
            reserved.add(_RECORDING_GROUP)
        text_keys = {key for key, field in self.temporal.features.items() if field == "text"}
        if reserved.intersection(mapped_keys) or text_keys.intersection((*reserved, *mapped_keys)):
            raise ValueError("HDF5 temporal mappings cannot replace reserved row metadata")
        if self.metadata_paths.keys() & (
            reserved | set(mapped_keys) | self.temporal.features.keys()
        ):
            raise ValueError("HDF5 sample metadata must use distinct names")
        if self.timestamp_path is None and self.temporal.rate_hz is None:
            raise ValueError("Declare the recorded sample rate when HDF5 timestamps are absent")
        if self.temporal.feature_timestamp_keys:
            raise ValueError(
                "HDF5 episode input requires frame-aligned sensors on one recorded clock"
            )
        return self

    def build(self) -> NexuDataset:
        """Build a local read-only episode dataset.

        Returns:
            Recorded tensors with explicit episode boundaries and provenance.
        """
        return _HDF5EpisodeDataset(self)


def _h5py():
    try:
        return import_module("h5py")
    except ImportError as exc:
        raise ImportError("HDF5 episode data requires nexuml-library[robot-data]") from exc


def _local_link(group, path, h5):
    for part in path.split("/"):
        if not isinstance(group, h5.Group) or not isinstance(
            group.get(part, getlink=True), h5.HardLink
        ):
            raise ValueError(
                f"Missing or nonlocal HDF5 field {path!r}; linked files are unsupported"
            )
        group = group[part]
    return group


def _local_dataset(group, path, h5):
    dataset = _local_link(group, path, h5)
    if not isinstance(dataset, h5.Dataset) or dataset.is_virtual or dataset.external:
        raise ValueError(f"HDF5 field {path!r} must be a dataset stored inside the recording")
    return dataset


def write_hdf5_rgb_variants(
    source: HDF5EpisodeSource, output: Path, *, brightness: float, seed: int
) -> None:
    """Write train-only RGB variants using one seeded gain per episode across all cameras.

    The source is read-only. Actions, camera geometry and sample clocks are copied unchanged.

    Raises:
        FileExistsError: If the output already exists.
        ValueError: If the source has no selected training episodes or suitable RGB fields.
    """
    episodes = source.split_episodes.get("train", ())
    cameras = [
        key
        for key, field in source.temporal.features.items()
        if isinstance(field, TensorFieldContract)
        and field.modality == "video"
        and field.dtype == "uint8"
        and len(field.shape) == 3
        and field.shape[0] == 3
    ]
    if not episodes or not cameras or not math.isfinite(brightness) or not 0 < brightness <= 1:
        raise ValueError(
            "RGB variants require training episodes, CHW uint8 RGB and 0 < brightness <= 1"
        )
    output = output.expanduser().absolute()
    if output.exists():
        raise FileExistsError(output)
    original = _HDF5EpisodeDataset(source)
    rng = np.random.default_rng(seed)
    h5 = _h5py()
    with TemporaryDirectory(dir=output.parent) as directory:
        staged = Path(directory) / output.name
        with h5.File(original.path, "r") as recording, h5.File(staged, "x") as variant:
            variant.attrs.update(recording.attrs)
            variant.attrs.setdefault("parent_recording", str(original.path))
            variant.attrs["rgb_augmentation_seed"] = seed
            dataset = _local_link(recording, source.episode_group, h5)
            selected = variant.create_group(source.episode_group)
            selected.attrs.update(dataset.attrs)
            total = 0
            for name in episodes:
                dataset.copy(name, selected)
                episode = selected[name]
                gain = rng.uniform(1 - brightness, 1 + brightness)
                episode.attrs["rgb_brightness_gain"] = gain
                total += len(_local_dataset(episode, source.tensor_paths[cameras[0]], h5))
                for key in cameras:
                    frames = _local_dataset(episode, source.tensor_paths[key], h5)
                    for index in range(len(frames)):
                        frames[index] = np.rint(frames[index] * gain).clip(0, 255).astype(np.uint8)
            selected.attrs["total"] = total
        stat = original.path.stat()
        if (stat.st_size, stat.st_mtime_ns) != original.identity:
            raise ValueError("The HDF5 recording changed during RGB augmentation")
        output.hardlink_to(staged)


class _HDF5EpisodeDataset(NexuDataset):
    def __init__(self, spec: HDF5EpisodeSource) -> None:
        self.path = Path(spec.root).expanduser().resolve()
        self.spec = spec
        self.temporal = spec.temporal
        if self.temporal.split_group_key is None:
            self.temporal = self.temporal.model_copy(update={"split_group_key": _RECORDING_GROUP})
        stat = self.path.stat()
        self.identity = stat.st_size, stat.st_mtime_ns
        frames = []
        h5 = _h5py()
        with h5.File(self.path, "r") as file:
            version = file.attrs.get("format_version")
            if spec.format_version is not None and version != spec.format_version:
                raise ValueError(
                    f"Expected HDF5 format version {spec.format_version}, found {version}"
                )
            group = _local_link(file, spec.episode_group, h5)
            self.provenance = {"root": str(self.path), "format_version": version}
            parent = file.attrs.get("parent_recording")
            if isinstance(parent, str) and parent:
                self.provenance["parent_recording"] = parent
            if "rgb_augmentation_seed" in file.attrs:
                if set(spec.split_episodes) != {"train"}:
                    raise ValueError("Persistent RGB variants are training episodes")
                self.provenance["rgb_augmentation_seed"] = int(file.attrs["rgb_augmentation_seed"])
            if "env_args" in group.attrs:
                self.provenance["environment_json"] = json.dumps(
                    json.loads(group.attrs["env_args"]), sort_keys=True
                )
            for split, names in spec.split_episodes.items():
                for episode in names:
                    frames.append(self._read_episode(file, episode, split, h5))
        super().__init__(meta=pd.concat(frames, ignore_index=True), label_names=[])

    def _read_episode(self, file, name: str, split: str, h5) -> pd.DataFrame:
        episode = _local_link(file, f"{self.spec.episode_group}/{name}", h5)
        if not isinstance(episode, h5.Group):
            raise ValueError(f"HDF5 episode {name!r} must be a group")
        lengths = set()
        for key, path in self.spec.tensor_paths.items():
            field = self.spec.temporal.features[key]
            assert isinstance(field, TensorFieldContract)
            values = _local_dataset(episode, path, h5)
            shape = field.shape
            if key in self.spec.channels_last:
                shape = (*shape[1:], shape[0])
            if values.ndim == 0 or values.shape[1:] != shape or values.dtype.name != field.dtype:
                raise ValueError(
                    f"HDF5 episode {name!r} field {key!r} disagrees with shape or dtype"
                )
            lengths.add(len(values))
        if len(lengths) != 1 or 0 in lengths:
            raise ValueError(f"HDF5 episode {name!r} has empty or misaligned fields")
        count = lengths.pop()
        if int(episode.attrs.get("num_samples", count)) != count:
            raise ValueError(f"HDF5 episode {name!r} is missing declared frames")
        benchmark = episode.attrs.get("benchmark", False)
        if not isinstance(benchmark, (bool, np.bool_)):
            raise ValueError(f"HDF5 episode {name!r} has a non-boolean benchmark marker")
        if benchmark and split != "test":
            raise ValueError(f"HDF5 benchmark episode {name!r} must stay in the test split")
        index = np.arange(count)
        if self.spec.timestamp_path is not None:
            timestamps = _local_dataset(episode, self.spec.timestamp_path, h5)[:]
            if (
                timestamps.shape != (count,)
                or timestamps.dtype.kind not in "iuf"
                or not np.isfinite(timestamps).all()
                or not (timestamps[1:] > timestamps[:-1]).all()
            ):
                raise ValueError(f"HDF5 episode {name!r} has invalid frame timestamps")
        else:
            assert self.spec.temporal.rate_hz is not None
            timestamps = index / self.spec.temporal.rate_hz
        episode_key = self.spec.temporal.episode_key
        assert episode_key is not None
        meta = pd.DataFrame(
            {
                episode_key: name,
                self.spec.temporal.timestamp_key: timestamps,
                "frame_index": index,
                "split": split,
                "source_dataset": str(self.path),
                "provenance": [self.provenance] * count,
            }
        )
        for key in ("seed", "success"):
            if key in episode.attrs:
                meta[key] = episode.attrs[key]
        if self.spec.curation or "benchmark" in episode.attrs:
            meta["benchmark"] = bool(benchmark)
        if "rgb_brightness_gain" in episode.attrs:
            meta["rgb_brightness_gain"] = float(episode.attrs["rgb_brightness_gain"])
        for key in (self.spec.temporal.stream_key, self.spec.temporal.split_group_key):
            if key is not None:
                if key not in episode.attrs:
                    raise ValueError(f"HDF5 episode {name!r} is missing stream or group {key!r}")
                meta[key] = episode.attrs[key]
        if self.spec.temporal.split_group_key is None:
            parent = self.provenance.get("parent_recording", str(self.path))
            meta[_RECORDING_GROUP] = json.dumps([parent, name])
        for key, feature in self.spec.temporal.features.items():
            if feature == "text":
                value = (
                    self.spec.task
                    if key == "task" and self.spec.task is not None
                    else episode.attrs.get(key)
                )
                if not isinstance(value, str) or not value.strip():
                    raise ValueError(f"HDF5 episode {name!r} is missing text metadata {key!r}")
                meta[key] = value
        for key, path in self.spec.metadata_paths.items():
            values = _local_dataset(episode, path, h5)
            if values.shape != (count,) or values.dtype.kind not in "biuf":
                raise ValueError(
                    f"HDF5 episode {name!r} metadata {key!r} must be a scalar per frame"
                )
            meta[key] = values[:]
        if curation := self.spec.curation.get(name):
            for label, intervals in curation.model_dump().items():
                mask = np.zeros(count, dtype=bool)
                previous_stop = 0
                for start, stop in sorted(intervals):
                    if not previous_stop <= start < stop <= count:
                        raise ValueError(f"HDF5 episode {name!r} has invalid {label} intervals")
                    mask[start:stop] = True
                    previous_stop = stop
                meta[label] = mask
        return meta

    def validate_split_type(self, split_type: str) -> None:
        if split_type != "keep":
            raise ValueError("Use split_type='keep' to preserve HDF5 episode splits")

    def validate_export_source(self) -> None:
        stat = self.path.stat()
        if (stat.st_size, stat.st_mtime_ns) != self.identity:
            raise ValueError("The HDF5 recording changed after its episode index was built")

    def __getitem__(self, index: int) -> tuple[TensorDict, TensorDict | None]:
        return self.__getitems__([index])[0]

    def __getitems__(self, indices):
        assert self.meta is not None
        if not indices:
            return []
        self.validate_export_source()
        episode_key = self.spec.temporal.episode_key
        assert episode_key is not None
        h5 = _h5py()
        rows = self.meta.iloc[list(indices)]
        result = []
        # Bound each physical read even for callers outside the export loader.
        bytes_per_row = sum(
            math.prod(field.shape) * np.dtype(field.dtype).itemsize
            for field in self.spec.temporal.features.values()
            if isinstance(field, TensorFieldContract)
        )
        max_rows = max(1, (16 * 1024 * 1024) // bytes_per_row)
        with h5.File(self.path, "r") as file:
            offset = 0
            while offset < len(rows):
                row = rows.iloc[offset]
                start = int(row["frame_index"])
                end = offset + 1
                while end < len(rows) and end - offset < max_rows:
                    following = rows.iloc[end]
                    if (
                        following[episode_key] != row[episode_key]
                        or int(following["frame_index"]) != start + end - offset
                    ):
                        break
                    end += 1
                episode = _local_link(file, f"{self.spec.episode_group}/{row[episode_key]}", h5)
                items = [({}, {}) for _ in range(end - offset)]
                for key, path in self.spec.tensor_paths.items():
                    data = _local_dataset(episode, path, h5)[start : start + len(items)]
                    for position, array in enumerate(data):
                        array = np.asarray(array)
                        if not np.isfinite(array).all():
                            raise ValueError(
                                f"HDF5 feature {key!r} is nonfinite at frame {start + position}"
                            )
                        tensor = torch.from_numpy(array)
                        if key in self.spec.channels_last:
                            tensor = tensor.movedim(-1, 0).contiguous()
                        inputs, targets = items[position]
                        (targets if key in self.spec.target_keys else inputs)[key] = tensor
                result.extend(
                    (TensorDict(inputs, []), TensorDict(targets, []) if targets else None)
                    for inputs, targets in items
                )
                offset = end
        self.validate_export_source()
        return result
