"""Export raw episodes with the maintained local LeRobot v3 writer."""

from __future__ import annotations

import json
import math
from importlib import import_module
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from nexuml.core.types import TemporalDatasetSpec, TensorFieldContract
from nexuml.data.export.backend import ExportBackend, register_export_backend

from .lerobot import _local_info, _open_frame_reader, _require_lance_tables


@register_export_backend("lerobot")
class LeRobotBackend(ExportBackend):
    """Write standard LeRobot files alongside NexuML provenance and split metadata."""

    requires_raw_episodes = True
    stage_local_output = True

    @classmethod
    def check_requirements(cls) -> None:
        _module("lerobot.datasets.lerobot_dataset")
        av = _module("av")
        try:
            av.codec.Codec("libx264", "w")
        except ValueError as error:
            raise RuntimeError(
                "LeRobot export needs the H.264 encoder (libx264). "
                "Use the locked robotics environment with nexuml-library[robot-data]."
            ) from error

    def __init__(
        self,
        *,
        temporal: TemporalDatasetSpec,
        rows: pd.DataFrame,
        repo_id: str = "local/recording",
        robot_type: str | None = None,
        label_prefix: str = "label__",
        **_kwargs,
    ) -> None:
        self.temporal = temporal
        self.rows = rows
        self.repo_id = repo_id
        self.robot_type = temporal.embodiment_id if robot_type is None else robot_type
        self.label_prefix = label_prefix
        self.writer = None
        self.written = 0
        self.episode = None
        self.episode_index = -1

    def initialize(
        self,
        export_dir: Path,
        num_samples: int,
        feature_shapes: dict[str, tuple[int, ...]],
        dtype: Any | None = None,
    ) -> None:
        if dtype is not None:
            raise ValueError("LeRobot export uses the declared raw feature dtypes")
        rate = self.temporal.rate_hz
        if rate is None or rate != int(rate):
            raise ValueError("LeRobot export requires a positive integer frame rate")
        self.frame_rate = int(rate)
        mask = self.temporal.transition_valid_key
        if mask is not None and (
            mask not in self.rows
            or not pd.api.types.is_bool_dtype(self.rows[mask])
            or self.rows[mask].isna().any()
        ):
            raise ValueError(f"Expected complete boolean transition flags in {mask!r}")
        self.feature_map = {key: key.removeprefix(self.label_prefix) for key in feature_shapes}
        if len(set(self.feature_map.values())) != len(self.feature_map):
            raise ValueError("LeRobot export has overlapping input and label feature names")
        self.tensor_fields = {
            key: value
            for key, value in self.temporal.features.items()
            if isinstance(value, TensorFieldContract)
        }
        if set(self.feature_map.values()) != self.tensor_fields.keys():
            raise ValueError("LeRobot export requires exactly the declared raw tensor features")
        text = [key for key, value in self.temporal.features.items() if value == "text"]
        if "task" not in text:
            raise ValueError("LeRobot export requires task text declared on the 'task' column")
        self.text_keys = text
        features: dict[str, dict[str, Any]] = {
            key: {"shape": (1,), "dtype": "string", "names": None} for key in text if key != "task"
        }
        for stored_key, key in self.feature_map.items():
            field = self.tensor_fields[key]
            if field.shape != feature_shapes[stored_key]:
                raise ValueError(f"LeRobot raw feature {key!r} has the wrong shape")
            if field.modality == "video":
                if (
                    len(field.shape) != 3
                    or field.shape[0] != 3
                    or field.dtype not in {"uint8", "float32"}
                ):
                    raise ValueError(f"LeRobot RGB video {key!r} requires CHW uint8 or float32")
                features[key] = {
                    "shape": (*field.shape[1:], 3),
                    "dtype": "video",
                    "names": ["height", "width", "channels"],
                }
            else:
                physical = field.physical
                features[key] = {
                    "shape": field.shape or (1,),
                    "dtype": field.dtype,
                    "names": list(physical.joints)
                    if physical is not None and physical.joints
                    else None,
                }

        self.group_keys = list(
            dict.fromkeys(
                key
                for key in ("source_dataset", self.temporal.stream_key, self.temporal.episode_key)
                if key is not None and key in self.rows
            )
        )
        self.expected = num_samples
        self.root = export_dir
        self.splits: dict[str, list[int]] = {}
        self.writer = _module("lerobot.datasets.lerobot_dataset").LeRobotDataset.create(
            repo_id=self.repo_id,
            root=export_dir,
            robot_type=self.robot_type,
            fps=self.frame_rate,
            features=features,
            use_videos=True,
            video_backend="pyav",
            rgb_encoder=_module("lerobot.configs").RGBEncoderConfig(vcodec="h264"),
            streaming_encoding=any(feature["dtype"] == "video" for feature in features.values()),
            # Offline export must wait for every frame or later commands lose RGB alignment.
            encoder_drop_on_full=False,
            encoder_threads=1,
        )

    def save_sample(self, index: int, features: dict[str, torch.Tensor]) -> None:
        if index != self.written or self.written >= self.expected:
            raise ValueError("LeRobot export requires contiguous raw rows")
        row = self.rows.iloc[index]
        identity = tuple(row[key] for key in self.group_keys)
        timestamp = float(row[self.temporal.timestamp_key])
        if not math.isfinite(timestamp):
            raise ValueError(f"Invalid LeRobot timestamp at row {index}")
        assert self.writer is not None
        if identity != self.episode:
            if self.episode is not None:
                self.writer.save_episode()
            self.episode = identity
            self.episode_index += 1
            self.episode_time = timestamp
            self.frame_index = 0
            self.splits.setdefault(row["split"], []).append(self.episode_index)
        if not math.isclose(
            timestamp - self.episode_time, self.frame_index / self.frame_rate, abs_tol=1e-4
        ):
            mask = self.temporal.transition_valid_key
            previous = self.rows.iloc[index - 1]
            if (
                mask is None
                or previous[mask]
                or timestamp - previous[self.temporal.timestamp_key] <= 1 / self.frame_rate
            ):
                raise ValueError(
                    f"LeRobot episode {identity} is not sampled at {self.frame_rate} Hz"
                )
            # Native video ticks stay dense. Preserve the physical clock in the sidecar.
            self.episode_time = timestamp - self.frame_index / self.frame_rate
        frame = {}
        for key in self.text_keys:
            value = row[key]
            if not isinstance(value, str) or (key == "task" and not value.strip()):
                raise ValueError(f"LeRobot text field {key!r} is invalid at row {index}")
            frame[key] = value
        for stored_key, key in self.feature_map.items():
            field = self.tensor_fields[key]
            tensor = features[stored_key]
            if tuple(tensor.shape) != field.shape or str(tensor.dtype) != f"torch.{field.dtype}":
                raise ValueError(
                    f"LeRobot raw feature {key!r} changed shape or dtype at row {index}"
                )
            value = tensor.detach().cpu().contiguous().numpy()
            if not np.isfinite(value).all():
                raise ValueError(f"LeRobot raw feature {key!r} is nonfinite at row {index}")
            if (
                field.low is not None
                and (value.ravel() < field.low).any()
                or field.high is not None
                and (value.ravel() > field.high).any()
            ):
                raise ValueError(f"LeRobot raw feature {key!r} is out of bounds at row {index}")
            if field.num_values is not None and ((value < 0) | (value >= field.num_values)).any():
                raise ValueError(f"LeRobot raw feature {key!r} has an invalid class at row {index}")
            if field.modality == "video":
                if field.dtype == "float32":
                    if value.min() < 0 or value.max() > 1:
                        raise ValueError(
                            f"LeRobot RGB float video {key!r} must be finite in [0, 1]"
                        )
                    value = (value * 255).round().astype("uint8")
                value = value.transpose(1, 2, 0)
            frame[key] = value if field.shape else value.reshape(1)
        self.writer.add_frame(frame)
        self.frame_index += 1
        self.written += 1

    def finalize(self) -> dict[str, Any]:
        """Finalize the native dataset and return the metadata for its export sidecar.

        Returns:
            The recording identity, split membership and original feature schema.

        Raises:
            ValueError: If rows are incomplete or a split cannot be represented.
        """
        if self.written != self.expected:
            raise ValueError(f"LeRobot export wrote {self.written} of {self.expected} raw rows")
        if any(ids[-1] - ids[0] + 1 != len(ids) for ids in self.splits.values()):
            raise ValueError("LeRobot export requires contiguous episode ranges for each split")
        assert self.writer is not None
        self.writer.save_episode()
        self.close()
        info_path = self.root / "meta" / "info.json"
        info = json.loads(info_path.read_text())
        info["splits"] = {split: f"{ids[0]}:{ids[-1] + 1}" for split, ids in self.splits.items()}
        info_path.write_text(json.dumps(info, indent=4) + "\n")
        return {
            "repo_id": self.repo_id,
            "split_episodes": self.splits,
            "temporal": self.temporal.model_dump(mode="json"),
        }

    def close(self) -> None:
        if self.writer is not None:
            writer, self.writer = self.writer, None
            writer.finalize()

    @classmethod
    def load_sample(cls, export_dir: Path, index: int) -> dict[str, torch.Tensor]:
        return cls.open_reader(export_dir)(index)

    @staticmethod
    def open_reader(export_dir: Path):
        return _open_export(export_dir)


@register_export_backend("lerobot_lance")
class LeRobotLanceBackend(LeRobotBackend):
    """Convert a finalized native recording to the read-only LeRobot Lance layout."""

    @classmethod
    def check_requirements(cls) -> None:
        super().check_requirements()
        _module("lerobot_lancedb.convert")

    def initialize(
        self,
        export_dir: Path,
        num_samples: int,
        feature_shapes: dict[str, tuple[int, ...]],
        dtype: Any | None = None,
    ) -> None:
        self.output_root = export_dir
        # Both datasets live under the export runner's disposable staging directory.
        super().initialize(export_dir.with_name("native"), num_samples, feature_shapes, dtype)

    def finalize(self) -> dict[str, Any]:
        """Finalize the staging recording and invoke the upstream converter.

        Returns:
            The same split and feature metadata as a standard LeRobot export.

        Raises:
            ImportError: If the optional companion converter is unavailable.
        """
        metadata = super().finalize()
        try:
            converter = import_module("lerobot_lancedb.convert")
        except ImportError as exc:
            raise ImportError("LeRobot Lance export requires nexuml-library[robot-data]") from exc
        converter.convert(root=self.root, out_dir=self.output_root)
        return metadata


def _module(name: str):
    try:
        return import_module(name)
    except ImportError as exc:
        raise ImportError("LeRobot export requires nexuml-library[robot-data]") from exc


def _open_export(root: Path):
    """Open the native local reader for a NexuML-written LeRobot v3 dataset.

    Returns:
        A callable mapping export row indices to feature tensors.

    Raises:
        ImportError: If the optional profile reader is unavailable.
    """
    import yaml

    config = yaml.safe_load((root / "config.yaml").read_text())
    keys = config["key_specs"]
    repo_id = config["extra"]["repo_id"]
    info = _local_info(root, tuple(spec["key"] for spec in keys.values()))
    if info.get("storage_format") == "lance":
        _require_lance_tables(root, any(f["dtype"] == "video" for f in info["features"].values()))
        try:
            lance = import_module("lerobot_lancedb")
        except ImportError as exc:
            raise ImportError("LeRobot Lance data requires nexuml-library[robot-data]") from exc
        dataset = lance.LanceDBDataset(root=root)
        read_frame = dataset.__getitem__
        video_keys = set(dataset.meta.video_keys)
    else:
        metadata = _module("lerobot.datasets.dataset_metadata").LeRobotDatasetMetadata(
            repo_id=repo_id, root=root, token=False
        )
        episodes = list(range(metadata.total_episodes))
        reader = _open_frame_reader(metadata, root, episodes, None)
        read_frame = reader.get_item
        video_keys = set(metadata.video_keys)

    def load(index: int) -> dict[str, torch.Tensor]:
        item = read_frame(index)
        result = {}
        for key, spec in keys.items():
            value = item[spec["key"]]
            if spec["key"] in video_keys and spec["dtype"] == "uint8":
                value = (value * 255).round().to(torch.uint8)
            result[key] = value.reshape(spec["shape"])
        return result

    return load
