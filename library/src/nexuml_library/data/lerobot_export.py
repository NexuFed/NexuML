"""Export raw episodes with the maintained local LeRobot v3 writer."""

from __future__ import annotations

import hashlib
import json
import math
import shutil
import tempfile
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
    def validate_collection_part(
        cls, root: Path, info: dict, episodes: pd.DataFrame, temporal: dict
    ) -> dict[str, tuple[tuple[int, ...], int]]:
        """Check native references and physical frame membership before publication.

        Returns:
            Per-feature normalization shapes and sample counts per frame.

        Raises:
            ValueError: If the part is inconsistent or unreadable.
        """
        try:
            return _check_payload(root, info, episodes, temporal, lance=cls is LeRobotLanceBackend)
        except (OSError, RuntimeError, KeyError, TypeError, ValueError) as error:
            raise ValueError(f"Invalid native LeRobot payload at {root}: {error}") from error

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


def _validate_export_bindings(config, temporal: TemporalDatasetSpec) -> None:
    """Reject remapped or incomplete NexuML tensor bindings on a native export.

    Raises:
        ValueError: If stored keys disagree with their declared roles or tensor fields.
    """
    prefix = config["label_prefix"]
    inputs, targets = config["x_keys"], config["y_keys"]
    if (
        not isinstance(prefix, str)
        or not prefix
        or any(not isinstance(key, str) or not key for key in (*inputs, *targets))
        or len(set((*inputs, *targets))) != len(inputs) + len(targets)
        or any(key.startswith(prefix) for key in inputs)
    ):
        raise ValueError("Invalid NexuML export keys")
    bindings = {key: (key, "x") for key in inputs} | {
        f"{prefix}{key}": (key, "y") for key in targets
    }
    specs = config["key_specs"]
    shapes = config["feature_shapes"]
    fields = {
        key for key, field in temporal.features.items() if isinstance(field, TensorFieldContract)
    }
    if (
        set(specs) != bindings.keys()
        or set(shapes) != bindings.keys()
        or set(config["extra"]["stored_keys"]) != bindings.keys()
        or set((*inputs, *targets)) != fields
    ):
        raise ValueError("Incomplete NexuML export tensor bindings")
    for stored, (key, role) in bindings.items():
        field = temporal.features[key]
        assert isinstance(field, TensorFieldContract)
        spec = specs[stored]
        if (
            spec["key"] != key
            or spec["role"] != role
            or spec["dtype"] != field.dtype
            or spec["shape"] != list(field.shape)
            or shapes[stored] != spec["shape"]
        ):
            raise ValueError(
                f"NexuML export tensor binding differs from the declared field: {stored}"
            )


def convert_finalized_lerobot(source: Path, destination: Path, part: str | None = None) -> Path:
    """Verify and convert one finalized local native export without encoding video.

    Returns:
        The independently reopened Lance dataset path.

    Raises:
        ValueError: If the source, collection selection, or destination is invalid.
    """
    import yaml

    from nexuml.data.collection import (
        _digest,
        _manifest,
        _open_file,
        _part,
        _part_paths,
        _rename_noreplace,
        _verify_split_membership,
        resolve_collection,
    )
    from nexuml.data.export.runner import _dataset_digest

    source = source.expanduser()
    destination = destination.expanduser()
    if source.is_symlink() or destination.exists() or destination.is_symlink():
        raise ValueError("Source must not be a symlink and destination must be fresh")
    source = source.resolve(strict=True)
    destination = destination.resolve()
    if destination.is_relative_to(source):
        raise ValueError("Destination must be outside the source")
    root = source
    collection = None
    if (source / ".collection").is_dir():
        collection = source
    else:
        for parent in source.parents:
            if source.parent == parent / ".collection" / "parts":
                collection = parent
                break
    identity = {}
    if collection is not None:
        if destination.is_relative_to(collection):
            raise ValueError("Destination must be outside the source collection")
        snapshot = resolve_collection(collection)
        if source == collection:
            if part is None and len(snapshot.parts) != 1:
                raise ValueError("Multi-part collection requires --collection-part")
            if part is None or part == ".":
                root = snapshot.parts[0].root
            else:
                root = collection / ".collection" / "parts" / part
        elif part is not None:
            raise ValueError("--collection-part requires a collection root")
        matches = [item for item in snapshot.parts if item.root == root]
        if len(matches) != 1:
            raise ValueError("Selected path is not a member of the verified collection")
        _, manifest = _manifest(collection, snapshot.version)
        _part(root, manifest["contract"])
        identity = {"collection_version": snapshot.version, "part_sha256": matches[0].digest}
    elif part is not None:
        raise ValueError("--collection-part requires a collection root")

    before = _digest(root, initial=root == collection)
    config = yaml.safe_load((root / "config.yaml").read_text())
    if not isinstance(config, dict) or config.get("backend") != "lerobot":
        raise ValueError("Source must be a finalized native NexuML LeRobot export")
    extra = config["extra"]
    stored_hash = extra["content_sha256"]
    digest = hashlib.sha256()
    paths = (path for path, is_dir in _part_paths(root, initial=root == collection) if not is_dir)
    for path in sorted(paths):
        if path != root / "config.yaml":
            digest.update(path.relative_to(root).as_posix().encode() + b"\0")
            with _open_file(path) as stream:
                digest.update(hashlib.file_digest(stream, "sha256").digest())
    if digest.hexdigest() != stored_hash:
        raise ValueError("Source content_sha256 mismatch")
    temporal = extra["temporal"]
    _validate_export_bindings(config, TemporalDatasetSpec.model_validate(temporal))
    info, declared = _verify_split_membership(root, extra["split_episodes"])
    rows = pd.read_parquet(root / "metadata.parquet")
    if (
        config["num_samples"] != len(rows)
        or info["total_frames"] != len(rows)
        or rows["export_index"].tolist() != list(range(len(rows)))
        or not {"split", "task"} <= set(rows)
    ):
        raise ValueError("Invalid NexuML frame metadata")
    files = sorted((root / "meta/episodes").glob("*/*.parquet"))
    if not files:
        raise ValueError("Missing native episode metadata")
    episodes = pd.concat([pd.read_parquet(file) for file in files]).sort_values("episode_index")
    if episodes["episode_index"].tolist() != list(range(len(declared))):
        raise ValueError("Invalid native episode membership")
    cursor = 0
    for episode, start, stop, tasks in episodes[
        ["episode_index", "dataset_from_index", "dataset_to_index", "tasks"]
    ].itertuples(index=False, name=None):
        if (
            start != cursor
            or stop <= start
            or stop > len(rows)
            or rows.iloc[start:stop]["split"].tolist() != [declared[episode]] * (stop - start)
            or rows.iloc[start:stop]["task"].tolist() != [tasks[0]] * (stop - start)
        ):
            raise ValueError("Invalid source episode sidecar")
        cursor = stop
    if cursor != len(rows):
        raise ValueError("Invalid source frame membership")
    LeRobotBackend.validate_collection_part(root, info, episodes, temporal)
    identity.update({"content_sha256": stored_hash, "source_sha256": before})

    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix=".nexuml-convert-") as stage:
        output = Path(stage) / "dataset"
        _module("lerobot_lancedb.convert").convert(root=root, out_dir=output)
        shutil.copyfile(root / "metadata.parquet", output / "metadata.parquet")
        config["backend"] = config["writer"] = "lerobot_lance"
        extra["source_identity"] = identity
        extra["content_sha256"] = _dataset_digest(output)
        (output / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
        converted_info = json.loads((output / "meta/info.json").read_text())
        LeRobotLanceBackend.validate_collection_part(output, converted_info, episodes, temporal)
        _verify_converted_media(root, output)
        reader = _open_export(output)
        reader(0)
        reader(len(rows) - 1)
        if _digest(root, initial=root == collection) != before:
            raise ValueError("Source changed during conversion")
        if collection is not None and resolve_collection(collection) != snapshot:
            raise ValueError("Collection changed during conversion")
        _rename_noreplace(output, destination)
    return destination


def _verify_converted_media(source: Path, output: Path) -> None:
    """Compare native Parquet rows and encoded video bytes with Lance tables.

    Raises:
        ValueError: If frame values, media membership, or encoded bytes differ.
    """
    parquet = _module("pyarrow.parquet")
    db = _module("lancedb").connect(output)
    reader = _module("lerobot_lancedb.reader")
    frames = db.open_table("frames")
    offset = 0
    for file in sorted((source / "data").rglob("*.parquet")):
        for batch in parquet.ParquetFile(file).iter_batches(batch_size=1024):
            native = batch.to_pydict()
            offsets = list(range(offset, offset + batch.num_rows))
            converted = frames.take_offsets(offsets, preserve_order=True).to_arrow()
            for key, values in native.items():
                if converted[reader.to_lance_column(key)].to_pylist() != values:
                    raise ValueError(f"Converted frame values differ: {key}")
            offset += batch.num_rows
    if offset != frames.count_rows():
        raise ValueError("Converted frame count differs")
    files = sorted((source / "videos").rglob("*.mp4"))
    if not files:
        return
    videos = db.open_table("videos")
    entries = (
        videos.search()
        .select(["video_key", "chunk_index", "file_index"])
        .with_row_id(True)
        .to_arrow()
        .to_pylist()
    )
    if len(entries) != len(files):
        raise ValueError("Converted video count differs")
    for entry in entries:
        path = (
            source
            / "videos"
            / entry["video_key"]
            / (f"chunk-{entry['chunk_index']:03d}")
            / f"file-{entry['file_index']:03d}.mp4"
        )
        handle = videos.fetch_blob_files(reader.VIDEO_BLOB_COLUMN, [entry["_rowid"]])[0]
        with path.open("rb") as original, handle:
            if (
                hashlib.file_digest(original, "sha256").digest()
                != hashlib.file_digest(handle, "sha256").digest()
            ):
                raise ValueError(f"Converted video differs: {path}")


def _check_frames(table, episodes, info, column=str):
    arrow = _module("pyarrow")
    compute = _module("pyarrow.compute")
    for key, feature in info["features"].items():
        if feature["dtype"] == "video":
            continue
        values = table[column(key)]
        if isinstance(values.type, arrow.ExtensionType):
            values = arrow.chunked_array([chunk.storage for chunk in values.chunks])
        shape = feature["shape"]
        if shape != [1] or arrow.types.is_nested(values.type):
            for width in shape:
                if values.null_count or not np.all(
                    compute.list_value_length(values).to_numpy() == width
                ):
                    raise ValueError(f"Unexpected frame feature shape: {key}")
                values = compute.list_flatten(values)
        if values.null_count or values.type != arrow.type_for_alias(feature["dtype"]):
            raise ValueError(f"Unexpected frame feature dtype or missing value: {key}")
        if arrow.types.is_floating(values.type) and any(
            not np.isfinite(chunk.to_numpy()).all() for chunk in values.chunks
        ):
            raise ValueError(f"Nonfinite frame feature: {key}")

    frames = table.select(
        ["index", "episode_index", "task_index", "timestamp", "frame_index"]
    ).to_pandas()
    lengths = episodes["dataset_to_index"] - episodes["dataset_from_index"]
    ticks = np.concatenate([np.arange(length) for length in lengths])
    timestamps = frames["timestamp"].to_numpy()
    if (
        not np.array_equal(frames["frame_index"], ticks)
        or not np.allclose(timestamps, ticks / info["fps"], atol=1e-4, rtol=0)
        or frames["episode_index"].tolist() != episodes["episode_index"].repeat(lengths).tolist()
        or frames["task_index"].tolist() != episodes["task_index"].repeat(lengths).tolist()
        or frames["index"].tolist()
        != [
            i
            for start, stop in zip(episodes["dataset_from_index"], episodes["dataset_to_index"])
            for i in range(start, stop)
        ]
    ):
        raise ValueError("Frame payload differs from declared episode membership")
    if not np.allclose(np.diff(timestamps)[ticks[1:] != 0], 1 / info["fps"], atol=1e-4, rtol=0):
        raise ValueError("Native frame intervals differ from the declared frame rate")


def _check_video(source, shape, count, fps):
    # Check the final frame without decoding an entire recording on every append.
    try:
        with _module("av").open(source, format="mp4") as container:
            stream = container.streams.video[0]
            if (
                stream.frames != count
                or stream.average_rate != fps
                or [stream.height, stream.width, 3] != shape
            ):
                raise ValueError("Unexpected video length, rate or dimensions")
            last = int((count - 1) / stream.average_rate / stream.time_base)
            container.seek(last, stream=stream)
            if not any(frame.pts == last for frame in container.decode(stream)):
                raise ValueError("Missing final video frame")
    except (OSError, ValueError, IndexError) as error:
        raise ValueError(f"Unreadable video payload: {error}") from error


def _finite_stat(value: np.ndarray) -> bool:
    return value.dtype.kind in "biuf" and bool(np.isfinite(value).all())


def _check_episode_stats(root, features, episodes, stats):
    parquet = _module("pyarrow.parquet")
    lengths = episodes["dataset_to_index"] - episodes["dataset_from_index"]
    single_frame = (lengths == 1).all()
    shapes = {}
    samples_per_frame = {}
    for key, feature in features.items():
        if feature["dtype"] in {"string", "language"}:
            continue
        shape = tuple(feature["shape"])
        if feature["dtype"] == "video":
            # Native v3 records the aggregate count, but no encoding mode flag.
            downsample = _module("lerobot.datasets.compute_stats").auto_downsample_height_width
            pixels = downsample(np.empty((1, *shape[:2]), dtype=np.uint8)).size
            frames = int(lengths.sum())
            count = stats[key]["count"]
            if count not in ([frames], [frames * pixels]) or type(count[0]) is not int:
                raise ValueError(f"Invalid video statistics count for {key}")
            samples_per_frame[key] = count[0] // frames
            shapes[key] = (shape[-1], 1, 1)
        else:
            # The writer reduces multi-frame tensors over every axis but the last.
            shapes[key] = shape if single_frame else shape[-1:]
    required = {
        f"stats/{key}/{stat}" for key in shapes for stat in ("min", "max", "mean", "std", "count")
    }
    for path in sorted((root / "meta/episodes").glob("*/*.parquet")):
        with parquet.ParquetFile(path) as file:
            columns = [name for name in file.schema_arrow.names if name.startswith("stats/")]
            if missing := required.difference(columns):
                raise ValueError(f"Missing episode statistics in {path.name}: {sorted(missing)}")
            for record in file.read(columns=["episode_index", *columns]).to_pylist():
                episode = record.pop("episode_index")
                length = lengths.at[episode]
                for name, value in record.items():
                    if value is None and name not in required:
                        continue
                    key, stat = name.removeprefix("stats/").rsplit("/", 1)
                    array = np.asarray(value)
                    if (
                        key not in shapes
                        or array.shape != ((1,) if stat == "count" else shapes[key])
                        or not _finite_stat(array)
                        or (
                            stat == "count"
                            and (
                                array.dtype.kind not in "iu"
                                or array[0] != length * samples_per_frame.get(key, 1)
                            )
                        )
                        or (stat == "std" and (array < 0).any())
                    ):
                        raise ValueError(
                            f"Invalid episode statistics for episode {episode}: {name}"
                        )
    return {key: (shape, samples_per_frame.get(key, 1)) for key, shape in shapes.items()}


def _check_payload(root, info, episodes, temporal, *, lance):
    if lance != (info.get("storage_format") == "lance"):
        raise ValueError("Collection backend differs from native payload format")
    features = info["features"]
    if (
        type(info["fps"]) is not int
        or info["fps"] <= 0
        or temporal.get("rate_hz", info["fps"]) != info["fps"]
    ):
        raise ValueError("Invalid native frame rate")
    for key, field in temporal.get("features", {}).items():
        if key == "task":
            continue
        if field == "text":
            dtype, shape = "string", [1]
        elif field.get("modality") == "video":
            dtype, shape = "video", [*field["shape"][1:], 3]
        else:
            dtype, shape = field["dtype"], field["shape"] or [1]
        if features[key]["dtype"] != dtype or features[key]["shape"] != shape:
            raise ValueError(f"Native feature differs from temporal contract: {key}")
        if dtype not in {"string", "video"}:
            joints = (field.get("physical") or {}).get("joints")
            if joints and features[key].get("names") != joints:
                raise ValueError(
                    f"Native feature joint order differs from temporal contract: {key}"
                )
    stats = json.loads((root / "meta/stats.json").read_text())
    if (
        not features
        or not isinstance(stats, dict)
        or not stats
        or any(
            key not in features
            or not isinstance(values, dict)
            or not values
            or not all(_finite_stat(np.asarray(value)) for value in values.values())
            for key, values in stats.items()
        )
    ):
        raise ValueError("Invalid feature statistics")
    tasks = pd.read_parquet(root / "meta/tasks.parquet")["task_index"]
    if (
        not tasks.index.is_unique
        or not pd.api.types.is_integer_dtype(tasks)
        or tasks.tolist() != list(range(len(tasks)))
    ):
        raise ValueError("Invalid task table")
    episodes = episodes.assign(task_index=[tasks.at[row[0]] for row in episodes["tasks"]])
    cameras = [key for key, feature in features.items() if feature["dtype"] == "video"]
    if lance:
        _require_lance_tables(root, bool(cameras))
        reader = _module("lerobot_lancedb.reader")
        db = _module("lancedb").connect(root)
        frames = db.open_table("frames")
        _check_frames(frames.search().to_arrow(), episodes, info, reader.to_lance_column)
        if cameras:
            videos = db.open_table("videos")
            columns = ["video_key", "chunk_index", "file_index", "file_size"]
            rows = videos.search().select(columns).with_row_id(True).to_arrow().to_pylist()
            blobs = {(r["video_key"], r["chunk_index"], r["file_index"]): r for r in rows}
            if len(blobs) != len(rows) or any(r["file_size"] <= 0 for r in rows):
                raise ValueError("Invalid Lance video payload")
    for key in ["data", *(f"videos/{k}" for k in cameras)]:
        columns = [f"{key}/chunk_index", f"{key}/file_index"]
        if episodes[columns].isna().any().any() or not all(
            pd.api.types.is_integer_dtype(episodes[column]) and (episodes[column] >= 0).all()
            for column in columns
        ):
            raise ValueError(f"Invalid payload pointers: {key}")
        if lance and key == "data":
            continue
        for _, group in episodes.groupby(columns):
            chunk, index = group[columns].iloc[0]
            camera = key.removeprefix("videos/")
            lengths = group["dataset_to_index"] - group["dataset_from_index"]
            count = int(lengths.sum())
            if key != "data":
                ends = lengths.cumsum()
                for end, ticks in (("from", ends - lengths), ("to", ends)):
                    if not np.allclose(
                        group[f"{key}/{end}_timestamp"], ticks / info["fps"], atol=1e-4, rtol=0
                    ):
                        raise ValueError(f"Invalid video timestamp range: {key}")
            if lance:
                row = blobs.get((camera, chunk, index))
                if row is None:
                    raise ValueError(f"Missing Lance video payload: {key}")
                handle = videos.fetch_blob_files(reader.VIDEO_BLOB_COLUMN, [row["_rowid"]])[0]
                if handle is None:
                    raise ValueError(f"Missing Lance video payload: {key}")
                with handle:
                    handle.seek(row["file_size"] - 1)
                    if not handle.read(1):
                        raise ValueError(f"Truncated Lance video payload: {key}")
                    handle.seek(0)
                    _check_video(handle, features[camera]["shape"], count, info["fps"])
                continue
            template = info["data_path" if key == "data" else "video_path"]
            relative = Path(template.format(chunk_index=chunk, file_index=index, video_key=camera))
            if ".." in relative.parts or relative.is_absolute() or not relative.is_relative_to(key):
                raise ValueError(f"Invalid native payload path: {relative}")
            file = root / relative
            if key == "data":
                _check_frames(_module("pyarrow.parquet").read_table(file), group, info)
            else:
                _check_video(file, features[camera]["shape"], count, info["fps"])
    return _check_episode_stats(root, features, episodes, stats)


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
