"""Offline LeRobot v3 frame and temporal ingestion through the maintained reader."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from importlib import import_module
from pathlib import Path
from typing import Annotated, Any, Literal, Self

import numpy as np
import pandas as pd
import torch
from pydantic import Field, FiniteFloat, field_validator, model_validator
from tensordict import TensorDict

from nexuml.core.components import DataSourceDefinition
from nexuml.core.discovery import data_source
from nexuml.core.types import EpisodeView, TemporalDatasetSpec
from nexuml.data.dataset import NexuDataset


_SPLIT_ERROR = (
    "LeRobot episode splits must be preserved. Use "
    "DataSpec(datasets=[DatasetSpec(source=..., split_type='keep')]), "
    "not DataSpec.source or frame-level fit/all splits."
)
_FRAME_COLUMNS = {"episode_index", "frame_index", "timestamp", "index", "task_index"}
EpisodeIndex = Annotated[int, Field(strict=True, ge=0)]
EpisodeSplit = Literal["train", "val", "test"]


LeRobotEpisodeView = EpisodeView


@data_source("LeRobotDataset")
class LeRobotDataSource(DataSourceDefinition):
    """Read explicit local episodes without downloads or NexuML preprocessing.

    Use ``DatasetSpec(source=..., split_type="keep")`` to retain episode splits.
    LeRobot and its dataset dependencies are imported only by ``build()``.
    Set ``action_key=None`` for observation-only recordings.
    ``delta_timestamps`` requests windows in seconds for selected features.
    Each window has a native ``<feature>_is_pad`` mask: True marks edge padding.
    """

    root: str = Field(min_length=1)
    repo_id: str = Field(min_length=1)
    split_episodes: dict[EpisodeSplit, tuple[EpisodeIndex, ...]]
    episode_view: LeRobotEpisodeView | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    input_keys: tuple[str, ...] = ("observation.state",)
    action_key: str | None = "action"
    imitation_eligible_key: str | None = Field(default=None, pattern=r"\S")
    delta_timestamps: dict[str, Annotated[tuple[FiniteFloat, ...], Field(min_length=1)]] = Field(
        default_factory=dict
    )

    @field_validator("root", "repo_id", "action_key")
    @classmethod
    def _nonempty_string(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            raise ValueError("root, repo_id and action_key must be nonempty")
        return value

    @model_validator(mode="after")
    def _validate_selection(self) -> Self:
        episodes = [episode for split in self.split_episodes.values() for episode in split]
        if not episodes:
            raise ValueError("split_episodes must select at least one episode")
        if len(episodes) != len(set(episodes)):
            raise ValueError("episode IDs must be unique within and across splits")
        self._selected_episodes()
        if not self.input_keys or any(not key.strip() for key in self.input_keys):
            raise ValueError("input_keys must contain nonempty keys")
        if len(set(self.input_keys)) != len(self.input_keys):
            raise ValueError("input_keys must be unique")
        if self.action_key in self.input_keys:
            raise ValueError("input_keys must not include action_key")
        selected_keys = set(self.input_keys)
        if self.action_key is not None:
            selected_keys.add(self.action_key)
        if unknown := self.delta_timestamps.keys() - selected_keys:
            raise ValueError(f"delta_timestamps uses unselected features: {sorted(unknown)}")
        if collisions := {f"{key}_is_pad" for key in self.delta_timestamps} & selected_keys:
            raise ValueError(
                f"LeRobot padding masks collide with selected keys: {sorted(collisions)}"
            )
        if self.imitation_eligible_key is not None and (
            self.action_key is None or 0.0 not in self.delta_timestamps.get(self.action_key, ())
        ):
            raise ValueError(
                "LeRobot imitation eligibility requires an action window containing zero"
            )
        return self

    def metadata_revision(self) -> str:
        """Return the identity of the local episode metadata and split assignment.

        Raises:
            FileNotFoundError: If required local metadata is missing.
        """
        root = Path(self.root).expanduser().resolve()
        episode_files = sorted(
            path for path in (root / "meta/episodes").glob("*/*.parquet") if path.is_file()
        )
        if not episode_files:
            raise FileNotFoundError("Cannot identify a LeRobot source without episode metadata")
        identities = [self.repo_id, json.dumps(self.split_episodes, sort_keys=True)]
        for path in [root / "meta/info.json", root / "meta/tasks.parquet", *episode_files]:
            _require_file(path)
            with path.open("rb") as stream:
                identities.extend(
                    (
                        path.relative_to(root).as_posix(),
                        hashlib.file_digest(stream, "sha256").hexdigest(),
                    )
                )
        return hashlib.sha256(json.dumps(identities, separators=(",", ":")).encode()).hexdigest()

    def _selected_episodes(self) -> dict[EpisodeSplit, tuple[int, ...]]:
        view = self.episode_view
        if view is None:
            return self.split_episodes
        if not set(view.episodes).issubset(self.split_episodes.get(view.split, ())):
            raise ValueError("Episode view must stay within the authorized source split")
        return {view.split: view.episodes}

    def bind_episode_view(self, view: EpisodeView) -> LeRobotDataSource:
        # A scenario may already narrow the owner's selection. Never broaden it.
        if not set(view.episodes).issubset(self._selected_episodes().get(view.split, ())):
            raise ValueError("Episode view must stay within the authorized source split")
        if self.metadata_revision() != view.source_revision:
            raise ValueError("LeRobot episode metadata differs from the authorized view revision")
        return self.model_copy(update={"episode_view": view})

    def _episode_inventory(self, split: EpisodeSplit):
        episodes = list(self._selected_episodes().get(split, ()))
        if not episodes:
            return {}, ()
        root = Path(self.root).expanduser().resolve()
        keys = self.input_keys if self.action_key is None else (*self.input_keys, self.action_key)
        _local_info(root, keys)
        if self.episode_view is not None and (
            self.metadata_revision() != self.episode_view.source_revision
        ):
            raise ValueError("LeRobot episode metadata differs from the authorized view revision")
        from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata

        metadata = LeRobotDatasetMetadata(repo_id=self.repo_id, root=root, token=False)
        if metadata.episodes is None or metadata.tasks is None:
            raise ValueError("LeRobot metadata must contain recorded episodes and tasks")
        available = metadata.filter_episodes(lambda episode: True, candidates=episodes)
        if missing := sorted(set(episodes) - set(available)):
            raise ValueError(f"Selected LeRobot episodes are absent from local metadata: {missing}")
        records = {}
        for episode in episodes:
            if episode >= len(metadata.episodes):
                raise ValueError(f"LeRobot episode metadata is incomplete for episode {episode}")
            record = metadata.episodes[episode]
            if record["episode_index"] != episode:
                raise ValueError(f"LeRobot episode metadata is misindexed for episode {episode}")
            records[episode] = record
        return records, metadata.tasks.index

    def episode_tasks(self, split: EpisodeSplit) -> dict[int, str]:
        """Return recorded tasks for authorized episodes without reading frames.

        Raises:
            ValueError: If selected metadata lacks an unambiguous recorded task.
        """
        records, identifiers = self._episode_inventory(split)
        tasks = {}
        for episode, record in records.items():
            labels = record.get("tasks")
            if not isinstance(labels, list) or len(labels) != 1 or labels[0] not in identifiers:
                raise ValueError("Episode inventory requires one recorded task per episode")
            tasks[episode] = labels[0]
        return tasks

    def episode_lengths(self, split: EpisodeSplit) -> dict[int, int]:
        """Return authorized raw episode lengths as bounds before reading windows.

        Raises:
            ValueError: If a selected length is missing or invalid.
        """
        records, _ = self._episode_inventory(split)
        result = {episode: record.get("length") for episode, record in records.items()}
        if any(type(length) is not int or length < 1 for length in result.values()):
            raise ValueError("LeRobot metadata requires positive whole episode lengths")
        return result

    def build(self) -> _LeRobotDatasetRuntime:
        """Build a local reader, rejecting missing files before upstream Hub fallback.

        Returns:
            A dataset with explicit episode splits and source metadata.
        """
        return _LeRobotDatasetRuntime(self)

    def normalization(self, dataset: _LeRobotDatasetRuntime) -> dict[str, dict[str, np.ndarray]]:
        """Return statistics for fitting this source's training view."""
        return dataset.train_stats()


def _require_file(path: Path) -> None:
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing local LeRobot file: {path}. Restore a complete finalized v3.0 "
            "dataset at root; this data source never downloads files."
        )


def _local_info(root: Path, keys: tuple[str, ...]) -> dict[str, Any]:
    _require_file(root / "meta/info.json")
    with (root / "meta/info.json").open() as file:
        info = json.load(file)
    if info.get("codebase_version") != "v3.0":
        raise ValueError(
            f"Unsupported LeRobot schema {info.get('codebase_version')!r}; "
            "only v3.0 is supported. Convert explicitly with upstream tools."
        )
    image_keys = [
        key for key, feature in info.get("features", {}).items() if feature.get("dtype") == "image"
    ]
    if image_keys:
        raise ValueError(
            f"Image-backed LeRobot features are unsupported for offline ingestion: {image_keys}. "
            "Use local state/video data; convert image-backed datasets explicitly with "
            "upstream tools before ingestion. Image cells may contain remote references, "
            "even when those features are not selected."
        )
    for key in keys:
        feature = info.get("features", {}).get(key)
        if feature is None:
            raise ValueError(f"Requested LeRobot key {key!r} is absent from meta/info.json")
        shape = feature.get("shape")
        if (
            not isinstance(shape, list)
            or not shape
            or any(type(size) is not int or size <= 0 for size in shape)
        ):
            raise ValueError(f"Requested LeRobot key {key!r} requires positive shape information")
        if feature.get("dtype") in (None, "string", "language"):
            raise ValueError(f"Requested LeRobot key {key!r} must be a tensor feature")

    # Metadata's constructor downloads on missing tasks/episodes; check before calling it.
    _require_file(root / "meta/stats.json")
    _require_file(root / "meta/tasks.parquet")
    if not any(path.is_file() for path in (root / "meta/episodes").glob("*/*.parquet")):
        raise FileNotFoundError(
            f"Missing local LeRobot episode metadata under {root / 'meta/episodes'}. "
            "Finalize or restore the dataset locally; downloads are disabled."
        )
    return info


class _LeRobotDatasetRuntime(NexuDataset):
    def __init__(self, definition: LeRobotDataSource):
        root = Path(definition.root).expanduser().resolve()
        self._root = root
        selected = definition._selected_episodes()
        if definition.episode_view is not None and (
            definition.metadata_revision() != definition.episode_view.source_revision
        ):
            raise ValueError("LeRobot episode metadata differs from the authorized view revision")
        keys = definition.input_keys
        if definition.action_key is not None:
            keys = (*keys, definition.action_key)
        self.info = _local_info(root, keys)
        delta_timestamps = {
            key: list(offsets) for key, offsets in definition.delta_timestamps.items()
        } or None

        from datasets import Value
        from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata

        metadata = LeRobotDatasetMetadata(repo_id=definition.repo_id, root=root, token=False)
        episode_records = metadata.episodes
        tasks = metadata.tasks
        if episode_records is None or tasks is None:
            raise ValueError("LeRobot metadata must contain recorded episodes and tasks")
        self._episode_splits = {
            episode: split for split, episodes in selected.items() for episode in episodes
        }
        episodes = sorted(self._episode_splits)
        available = metadata.filter_episodes(lambda episode: True, candidates=episodes)
        if missing := sorted(set(episodes) - set(available)):
            raise ValueError(f"Selected LeRobot episodes are absent from local metadata: {missing}")
        self.episode_metadata = {}
        for episode in episodes:
            if episode >= len(episode_records):
                raise ValueError(f"LeRobot episode metadata is incomplete for episode {episode}")
            episode_meta = episode_records[episode]
            if episode_meta["episode_index"] != episode:
                raise ValueError(f"LeRobot episode metadata is misindexed for episode {episode}")
            self.episode_metadata[episode] = episode_meta
        required_columns = _FRAME_COLUMNS | (set(keys) - set(metadata.video_keys))
        use_lance = self.info.get("storage_format") == "lance"
        self._lance_reader = None
        if use_lance:
            self._lance_reader, meta = _open_lance(
                root,
                episodes,
                required_columns,
                metadata.features.keys(),
                bool(metadata.video_keys),
                delta_timestamps,
            )
            self.worker_start_method = "spawn"
        else:
            self.reader = _open_frame_reader(metadata, root, episodes, delta_timestamps)
            frames = self.reader.hf_dataset
            assert frames is not None  # try_load() succeeded.
            if missing := sorted(required_columns - set(frames.column_names)):
                raise ValueError(f"Required LeRobot frame columns are missing: {missing}")
            scalar_columns = [
                key for key, feature in frames.features.items() if isinstance(feature, Value)
            ]
            # Read only scalar columns, without transforms or decoding visual features.
            meta = frames.select_columns(scalar_columns).with_format(None).to_pandas()

        if set(meta["episode_index"]) != set(episodes):
            raise ValueError(f"Local LeRobot frames do not cover the selected episodes {episodes}")
        for episode, rows in meta.groupby("episode_index", sort=False):
            record = self.episode_metadata[episode]
            start = record["dataset_from_index"]
            stop = record["dataset_to_index"]
            if not np.array_equal(rows["index"].to_numpy(), np.arange(start, stop)):
                raise ValueError(f"LeRobot episode {episode} has invalid frame indices")
            timestamps = rows["timestamp"].to_numpy()
            period = 1 / self.info["fps"]
            if not np.isfinite(timestamps).all() or not np.allclose(
                np.diff(timestamps), period, atol=1e-4, rtol=0
            ):
                raise ValueError(f"LeRobot episode {episode} has missing or out-of-rate timestamps")
        meta["source_index"] = range(len(meta))
        meta["source_dataset"] = definition.repo_id
        meta["split"] = meta["episode_index"].map(self._episode_splits)
        meta["task"] = meta["task_index"].map(
            {int(row.task_index): task for task, row in tasks.iterrows()}
        )
        meta["episode_metadata"] = meta["episode_index"].map(self.episode_metadata)
        if definition.episode_view is not None:
            episode_order = {
                episode: index for index, episode in enumerate(definition.episode_view.episodes)
            }
            meta = meta.sort_values(
                "episode_index", key=lambda column: column.map(episode_order), kind="stable"
            ).reset_index(drop=True)
        if "provenance" in self.info:
            meta["provenance"] = [self.info["provenance"] for _ in range(len(meta))]
        self.provenance = {
            "repo_id": definition.repo_id,
            "root": str(root),
            "codebase_version": self.info["codebase_version"],
            "split_episodes": selected,
            "input_keys": definition.input_keys,
            "action_key": definition.action_key,
        }
        if definition.episode_view is not None:
            self.provenance["episode_view"] = definition.episode_view.model_dump()
        self.input_keys = definition.input_keys
        self.action_key = definition.action_key
        self.window_keys = tuple(definition.delta_timestamps)
        self.has_temporal_windows = bool(self.window_keys)
        self.video_keys = frozenset(metadata.video_keys)
        if definition.delta_timestamps:
            self.provenance["delta_timestamps"] = definition.delta_timestamps
        self.temporal = _attach_export_metadata(root, meta)
        self.singleton_vector_keys = {
            key
            for key in keys
            if self.info["features"][key]["shape"] == [1]
            and (
                self.temporal is None
                or getattr(self.temporal.features.get(key), "shape", (1,)) == (1,)
            )
        }
        self.imitation_eligible_key = definition.imitation_eligible_key
        self.imitation_masks: dict[int, torch.Tensor] = {}
        self.eligible_frame_indices: np.ndarray | None = None
        self.action_zero_offset: int | None = None
        if self.imitation_eligible_key is not None:
            assert definition.action_key is not None
            offsets = definition.delta_timestamps[definition.action_key]
            self.action_zero_offset = offsets.index(0.0)
            meta = self._curate_imitation(meta, offsets)
        # Keep the reader separate from self.data: base take() must subset only metadata.
        super().__init__(meta=meta, label_names=[], modality="robot")

    def validate_split_type(self, split_type: str) -> None:
        if split_type != "keep":
            raise ValueError(_SPLIT_ERROR)

    def _curate_imitation(self, meta: pd.DataFrame, offsets: tuple[float, ...]) -> pd.DataFrame:
        key = self.imitation_eligible_key
        assert key is not None
        if key not in meta or not pd.api.types.is_bool_dtype(meta[key]) or meta[key].isna().any():
            raise ValueError(
                f"LeRobot imitation eligibility {key!r} must be a complete boolean column"
            )
        offsets_frames = np.rint(np.asarray(offsets) * self.info["fps"]).astype(np.int64)
        retained = []
        for _, rows in meta.groupby("episode_index", sort=False):
            eligible = rows[key].to_numpy(dtype=bool)
            targets = np.arange(len(rows))[:, None] + offsets_frames
            valid = (targets >= 0) & (targets < len(rows))
            valid &= eligible[targets.clip(0, len(rows) - 1)]
            anchors = valid.any(axis=1)
            retained.extend(rows.index[anchors].tolist())
            for index, mask in zip(rows["source_index"][anchors], ~valid[anchors], strict=True):
                self.imitation_masks[int(index)] = torch.from_numpy(mask)
        self.eligible_frame_indices = meta.loc[
            (meta["split"] == "train") & meta[key], "source_index"
        ].to_numpy()
        return meta.loc[retained]

    def split_meta(self, split_ratio: list[float]) -> None:
        if self.meta is None or not self.meta["split"].equals(
            self.meta["episode_index"].map(self._episode_splits)
        ):
            raise ValueError(_SPLIT_ERROR)
        super().split_meta(split_ratio)

    def train_stats(
        self, *, episodes: Iterable[int] | None = None
    ) -> dict[str, dict[str, np.ndarray]]:
        """Aggregate the selected training episodes' native normalization statistics.

        Returns:
            Per-feature statistics from training episodes only, or an empty mapping
            if no training episode is selected.

        Raises:
            ValueError: If a selected training episode does not contain statistics.
        """
        from lerobot.datasets.compute_stats import aggregate_stats, get_feature_stats
        from lerobot.datasets.io_utils import load_nested_dataset

        selected = [episode for episode, split in self._episode_splits.items() if split == "train"]
        if episodes is not None:
            if self.imitation_eligible_key is not None:
                raise ValueError("An imitation eligibility view owns its normalization episodes")
            requested = set(episodes)
            if not requested.issubset(selected):
                raise ValueError("Normalization episodes must belong to the training split")
            selected = sorted(requested)
        if not selected:
            return {}
        records = load_nested_dataset(self._root / "meta/episodes", episodes=selected)
        if sorted(records["episode_index"]) != sorted(selected):
            raise ValueError(
                "LeRobot normalization metadata does not match the selected training episodes"
            )
        episodes = []
        for record in records:
            stats: dict[str, dict[str, np.ndarray]] = {}
            for name, value in record.items():
                if name.startswith("stats/") and value is not None:
                    feature, statistic = name.removeprefix("stats/").rsplit("/", 1)
                    stats.setdefault(feature, {})[statistic] = np.asarray(value)
            if not stats:
                raise ValueError(
                    f"LeRobot training episode {record['episode_index']} has no normalization stats"
                )
            episodes.append(stats)
        result = aggregate_stats(episodes)
        if self.eligible_frame_indices is not None:
            if not self.eligible_frame_indices.size:
                raise ValueError("No imitation-eligible action labels in the training split")
            actions = []
            offset = self.action_zero_offset
            assert offset is not None and self.action_key is not None
            for index in self.eligible_frame_indices:
                item = self._read_item(int(index))
                value = item[self.action_key][offset]
                if self.action_key in self.singleton_vector_keys:
                    value = value.reshape(1)
                actions.append(value.numpy())
            result[self.action_key] = get_feature_stats(np.stack(actions), axis=0, keepdims=False)
        return result

    def _read_item(self, source_index: int):
        try:
            if self._lance_reader is not None:
                item = self._lance_reader[source_index]
            else:
                item = self.reader.get_item(source_index)
        except FileNotFoundError as error:
            raise FileNotFoundError(
                f"Missing local LeRobot frame/video at reader index {source_index}. "
                "Restore the dataset locally; downloads are disabled."
            ) from error
        return item

    def __getitem__(self, index: int) -> tuple[TensorDict, TensorDict | None]:
        if self.meta is None:
            raise ValueError("LeRobot frame metadata is unavailable")
        source_index = int(self.meta.iloc[index]["source_index"])
        item = self._read_item(source_index)
        for key in self.singleton_vector_keys:
            value = item[key]
            if value.ndim == int(key in self.window_keys):
                item[key] = value.unsqueeze(-1)
        x = TensorDict({key: item[key].clone() for key in self.input_keys}, batch_size=[])
        y = (
            TensorDict({self.action_key: item[self.action_key].clone()}, batch_size=[])
            if self.action_key is not None
            else None
        )
        for key in self.window_keys:
            target = y if key == self.action_key else x
            assert target is not None
            mask_key = f"{key}_is_pad"
            mask = item[mask_key]
            if key == self.action_key and self.imitation_eligible_key is not None:
                mask = mask | self.imitation_masks[source_index]
            target[mask_key] = mask.clone()
            if key in self.video_keys and target[key].ndim == 3 and mask.numel() == 1:
                # The native reader squeezes a single video frame.
                target[key] = target[key].unsqueeze(0)
        return x, y


def _attach_export_metadata(root: Path, meta: pd.DataFrame) -> TemporalDatasetSpec | None:
    config = root / "config.yaml"
    if not config.is_file():
        return None

    import yaml

    from nexuml.data.exported import ExportedDataset

    recorded = yaml.safe_load(config.read_text()) or {}
    if recorded.get("backend") not in {"lerobot", "lerobot_lance"}:
        return None
    dataset = ExportedDataset(root)
    if dataset.meta is None or dataset.temporal is None:
        raise ValueError("NexuML LeRobot export is missing its original frame metadata")
    rows = dataset.meta.set_index("export_index", verify_integrity=True).reindex(meta["index"])
    if not np.array_equal(rows["split"].to_numpy(), meta["split"].to_numpy()):
        raise ValueError("Selected LeRobot episodes do not match the recorded NexuML splits")
    if not np.array_equal(rows["task"].to_numpy(), meta["task"].to_numpy()):
        raise ValueError("LeRobot task text does not match the recorded NexuML metadata")
    mapping = {
        column: f"recorded_{column}" if column in meta else column
        for column in rows
        if column not in {"split", "task"}
    }
    if len(set(mapping.values())) != len(mapping) or set(mapping.values()).intersection(
        meta.columns
    ):
        raise ValueError("LeRobot recorded metadata names collide with native frame columns")
    for column, target in mapping.items():
        meta[target] = rows[column].to_numpy()
    temporal = dataset.temporal
    identity = {
        key: mapping.get(column, column)
        for key in ("stream_key", "split_group_key", "timestamp_key")
        if (column := getattr(temporal, key)) is not None
    }
    return temporal.model_copy(
        update={
            **identity,
            "episode_key": "episode_index",
            "feature_timestamp_keys": {
                feature: mapping.get(column, column)
                for feature, column in temporal.feature_timestamp_keys.items()
            },
            "features": {
                mapping.get(key, key) if field == "text" else key: field
                for key, field in temporal.features.items()
            },
        }
    )


def _open_frame_reader(
    metadata,
    root: Path,
    episodes: list[int],
    delta_timestamps: dict[str, list[float]] | None,
):
    from lerobot.datasets.dataset_reader import DatasetReader

    for episode in episodes:
        _require_file(root / metadata.get_data_file_path(episode))
        for key in metadata.video_keys:
            _require_file(root / metadata.get_video_file_path(episode, key))
    reader = DatasetReader(
        meta=metadata,
        root=root,
        episodes=episodes,
        tolerance_s=1e-4,
        video_backend="pyav",
        delta_timestamps=delta_timestamps,
        image_transforms=None,
    )
    if not reader.try_load():
        raise FileNotFoundError(
            f"Local LeRobot data/video under {root} is incomplete for episodes {episodes}. "
            "Restore the selected episode files locally; downloads are disabled."
        )
    return reader


def _require_lance_tables(root: Path, has_video: bool) -> None:
    for table in ("frames", "videos") if has_video else ("frames",):
        if not (root / f"{table}.lance").is_dir():
            raise FileNotFoundError(f"Missing local LeRobot Lance table: {root / f'{table}.lance'}")


def _open_lance(
    root: Path,
    episodes: list[int],
    required_columns: set[str],
    feature_names: Iterable[str],
    has_video: bool,
    delta_timestamps: dict[str, list[float]] | None,
):
    _require_lance_tables(root, has_video)
    try:
        import pyarrow as pa

        lancedb = import_module("lancedb")
        dataset_type = import_module("lerobot_lancedb").LanceDBDataset
        to_lance_column = import_module("lerobot_lancedb.reader").to_lance_column
    except ImportError as exc:
        raise ImportError("LeRobot Lance data requires nexuml-library[robot-data]") from exc

    frames = lancedb.connect(root).open_table("frames")
    columns = set(frames.schema.names)
    if missing := sorted(key for key in required_columns if to_lance_column(key) not in columns):
        raise ValueError(f"Required LeRobot Lance frame columns are missing: {missing}")
    scalar_columns = [
        field.name
        for field in frames.schema
        if not pa.types.is_nested(field.type) and not isinstance(field.type, pa.BaseExtensionType)
    ]
    selection = ", ".join(str(episode) for episode in episodes)
    meta = (
        frames.search()
        .select(scalar_columns)
        .where(f"episode_index IN ({selection})")
        .to_arrow()
        .to_pandas()
        .sort_values("index", ignore_index=True)
    )
    meta = meta.rename(columns={to_lance_column(key): key for key in feature_names})
    return dataset_type(root=root, episodes=episodes, delta_timestamps=delta_timestamps), meta


__all__ = ["LeRobotDataSource"]
