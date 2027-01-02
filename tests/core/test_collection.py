"""CPU tests for immutable collection publication."""

import hashlib
import json
import multiprocessing
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import yaml
from typer.testing import CliRunner

import nexuml.data.collection as collection
from nexuml.core.scenario_loader import _read_scenario_file
from nexuml.data.collection import (
    append_plan,
    initialize_collection,
    publish_append,
    recipe_contract,
    resolve_collection,
    writer_guard,
)


def _write_part(root, rows, *, robot="arm", frames_per_episode=2):
    root.mkdir(parents=True, exist_ok=True)
    splits = {}
    frames = []
    episodes = []
    for episode, (parent, split, task) in enumerate(rows):
        splits.setdefault(split, []).append(episode)
        start = len(frames)
        frames.extend(
            (i, "demo_0", parent, split, task) for i in range(start, start + frames_per_episode)
        )
        episodes.append((episode, start, len(frames), [task], 0, 0))
    (root / "config.yaml").write_text(
        yaml.safe_dump(
            {
                "backend": "lerobot",
                "extra": {
                    "split_episodes": splits,
                    "temporal": {
                        "split_group_key": "parent",
                        "embodiment_id": robot,
                        "features": {
                            "action": {
                                "dtype": "float32",
                                "shape": [2],
                                "physical": {"joints": ["joint", "gripper"]},
                            },
                        },
                    },
                },
            }
        )
    )
    (root / "meta/episodes/chunk-000").mkdir(parents=True)
    (root / "meta/stats.json").write_text('{"action": {"mean": [0.0]}}')
    tasks = list(dict.fromkeys(row[2] for row in rows))
    pd.DataFrame({"task_index": range(len(tasks))}, index=pd.Index(tasks, name="task")).to_parquet(
        root / "meta/tasks.parquet"
    )
    (root / "meta/info.json").write_text(
        json.dumps(
            {
                "codebase_version": "v3.0",
                "fps": 20,
                "features": {
                    "action": {
                        "dtype": "float32",
                        "shape": [2],
                        "names": ["joint", "gripper"],
                    },
                },
                "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
                "total_episodes": len(episodes),
                "total_frames": len(frames),
                "splits": {split: f"{ids[0]}:{ids[-1] + 1}" for split, ids in splits.items()},
            }
        )
    )
    pd.DataFrame(
        episodes,
        columns=pd.Index(
            [
                "episode_index",
                "dataset_from_index",
                "dataset_to_index",
                "tasks",
                "data/chunk_index",
                "data/file_index",
            ]
        ),
    ).assign(
        **{
            f"stats/action/{name}": [[0.0, 0.0]] * len(episodes)
            for name in ("min", "max", "mean", "std")
        },
        **{"stats/action/count": [[frames_per_episode]] * len(episodes)},
    ).to_parquet(root / "meta/episodes/chunk-000/file-000.parquet", index=False)
    pd.DataFrame(
        frames, columns=pd.Index(["export_index", "episode", "parent", "split", "task"])
    ).to_parquet(root / "metadata.parquet", index=False)
    (root / "data/chunk-000").mkdir(parents=True)
    pd.DataFrame(
        {
            "index": range(len(frames)),
            "episode_index": [i // frames_per_episode for i in range(len(frames))],
            "task_index": [tasks.index(frame[-1]) for frame in frames],
            "frame_index": [i % frames_per_episode for i in range(len(frames))],
            "timestamp": [i % frames_per_episode / 20 for i in range(len(frames))],
            "action": [np.zeros(2, dtype=np.float32)] * len(frames),
        }
    ).to_parquet(root / "data/chunk-000/file-000.parquet")


@pytest.fixture
def contract():
    return {
        "recipe_sha256": "recipe",
        "inputs": {
            "tasks": ["yellow", "purple"],
            "train_seed": 10,
            "test_seed": 30,
            "test_episodes": 2,
        },
    }


def _append(root, contract, group):
    with writer_guard(root):
        parent, manifest, part = append_plan(root, contract, 2)
        _write_part(part, [(group, "train", "yellow"), (group, "train", "purple")])
        return publish_append(root, parent, manifest, part, 2)


def test_snapshot_append_pins_membership_and_integrity(tmp_path, contract):
    root = tmp_path / "data"
    _write_part(root, [("p0", "train", "yellow"), ("held", "test", "yellow")])
    first = initialize_collection(root, contract, 5)
    second = _append(root, contract, "p1")
    old = resolve_collection(root, first)
    current = resolve_collection(root)
    assert current.version == second and len(current.parts) == 2
    assert old.version == first and len(old.parts) == 1
    assert current.parts[0].root == root
    assert current.parts[0].split_episodes == {"test": (1,), "train": (0,)}
    assert current.parts[1].split_episodes == {"train": (0, 1)}
    (current.parts[1].root / "data/chunk-000/file-000.parquet").write_bytes(b"changed")
    with pytest.raises(ValueError, match="integrity"):
        resolve_collection(root)
    assert resolve_collection(root, first) == old


def _read_only_snapshot_fixture(root, contract, rows, monkeypatch):
    _write_part(root, rows)
    splits, _, _ = collection._part(root, contract)
    part = {"path": ".", "digest": collection._digest(root), "split_episodes": splits}
    (root / ".collection").mkdir()

    def write_fixture(path, payload):
        with path.open("xb") as file:
            file.write(payload)

    # Construct already-finalized input; the test does not qualify the fixture filesystem.
    with monkeypatch.context() as setup:
        setup.setattr(collection, "_atomic", write_fixture)
        return collection._publish(root, contract, 3, [part])


def test_offline_schema_conflict_does_not_initialize_writer_or_modify_snapshot(
    tmp_path, contract, monkeypatch
):
    import h5py

    from nexuml.core.types import DatasetSpec, DataSpec, TemporalDatasetSpec, TensorFieldContract
    from nexuml.data.creator import NexuDataCreator
    from nexuml.data.export import export_data_module, get_export_backend
    from nexuml_library.data.hdf5 import HDF5EpisodeSource

    parent = tmp_path / "existing"
    version = _read_only_snapshot_fixture(
        parent, contract, [("p0", "train", "yellow"), ("held", "test", "yellow")], monkeypatch
    )
    raws = tmp_path / "recordings"
    raws.mkdir()
    sources = []
    for name, size in (("tray", 16), ("tabletop", 8)):
        path = raws / f"{name}.hdf5"
        with h5py.File(path, "x") as capture:
            row = capture.create_group("data/demo_0")
            row["clock"] = np.array([0.0, 0.05])
            row["action"] = np.zeros((2, 1), dtype=np.float32)
            row["front"] = np.zeros((2, 3, size, size), dtype=np.uint8)
        sources.append(
            DatasetSpec(
                split_type="keep",
                source=HDF5EpisodeSource(
                    root=str(path),
                    split_episodes={"train": ("demo_0",)},
                    timestamp_path="clock",
                    tensor_paths={"action": "action", "observation.images.front": "front"},
                    task=name,
                    temporal=TemporalDatasetSpec(
                        episode_key="episode",
                        rate_hz=20,
                        features={
                            "action": TensorFieldContract(
                                shape=(1,), dtype="float32", mapping_id=name
                            ),
                            "observation.images.front": TensorFieldContract(
                                shape=(3, size, size), dtype="uint8", modality="video"
                            ),
                            "task": "text",
                        },
                    ),
                ),
            )
        )
    before = {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in raws.iterdir()}

    def must_not_encode(*args, **kwargs):
        pytest.fail("An incompatible recording reached the encoder")

    for backend in ("lerobot", "lerobot_lance"):
        monkeypatch.setattr(get_export_backend(backend), "initialize", must_not_encode)
        output = tmp_path / backend
        module = NexuDataCreator().build(DataSpec(datasets=sources))
        with pytest.raises(ValueError, match=r"tabletop\.hdf5.*tray\.hdf5.*action.*images\.front"):
            export_data_module(module, output, backend=backend)
        assert not output.exists()
    assert before == {
        path: hashlib.sha256(path.read_bytes()).hexdigest() for path in raws.iterdir()
    }
    assert resolve_collection(parent).version == version


def test_snapshot_rejects_copied_part_under_another_path(tmp_path, contract):
    root = tmp_path / "data"
    _write_part(root, [("p0", "train", "yellow"), ("held", "test", "yellow")])
    initialize_collection(root, contract, 5)
    original = _append(root, contract, "p1")
    snapshot = resolve_collection(root)
    part = snapshot.parts[1].root
    copied = shutil.copytree(part, part.with_name("copy"))
    versions = root / ".collection/versions"
    manifest = json.loads((versions / f"{original}.json").read_bytes())
    manifest["parts"].append(manifest["parts"][1] | {"path": copied.relative_to(root).as_posix()})
    payload = json.dumps(manifest).encode()
    tampered = hashlib.sha256(payload).hexdigest()
    (versions / f"{tampered}.json").write_bytes(payload)
    with pytest.raises(ValueError, match="integrity"):
        resolve_collection(root, tampered)
    assert resolve_collection(root, original) == snapshot


@pytest.mark.parametrize(
    "split_episodes",
    [{"train": [0], "test": [1]}, {"train": [0, 1], "test": [2]}],
    ids=["omitted", "reassigned"],
)
def test_snapshot_rejects_index_with_wrong_native_membership(tmp_path, contract, split_episodes):
    root = tmp_path / "data"
    _write_part(
        root, [("p0", "train", "yellow"), ("held0", "test", "yellow"), ("held1", "test", "yellow")]
    )
    original = initialize_collection(root, contract, 5)
    snapshot = resolve_collection(root)
    assert snapshot.parts[0].split_episodes == {"train": (0,), "test": (1, 2)}

    directory = root / ".collection"
    versions = directory / "versions"
    manifest = json.loads((versions / f"{original}.json").read_bytes())
    manifest["parts"][0]["split_episodes"] = split_episodes
    payload = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()
    tampered = hashlib.sha256(payload).hexdigest()
    (versions / f"{tampered}.json").write_bytes(payload)
    (directory / "current").write_text(f"{tampered}\n")

    for version in (None, tampered):
        with pytest.raises(ValueError, match="membership differs from native LeRobot metadata"):
            resolve_collection(root, version)
    assert resolve_collection(root, original) == snapshot


@pytest.mark.parametrize("key,seed", [("seed", 30), ("parent_seed", 31)])
def test_unrecorded_test_attempt_remains_reserved(tmp_path, contract, key, seed):
    root = tmp_path / "data"
    _write_part(root, [("ordinary", "train", "yellow")])
    first = initialize_collection(root, contract, 5)
    with writer_guard(root):
        parent, manifest, part = append_plan(root, contract, 1)
        _write_part(part, [("generated", "train", "purple")])
        path = part / "metadata.parquet"
        rows = pd.read_parquet(path).assign(seed=1000)
        rows[key] = seed
        rows.to_parquet(path, index=False)
        with pytest.raises(ValueError, match="held-out"):
            publish_append(root, parent, manifest, part, 1)
    assert resolve_collection(root).version == first


@pytest.mark.parametrize(
    "missing",
    [
        "parquet",
        "frame",
        "feature",
        "timestamp",
        "width",
        "dtype",
        "offset",
        "video",
        "lance",
        "tasks.parquet",
        "stats.json",
        "stats",
        "task",
    ],
)
def test_incomplete_payload_cannot_advance_current(tmp_path, contract, missing):
    if missing == "video":
        pytest.importorskip("av")
    root = tmp_path / "data"
    _write_part(root, [("ordinary", "train", "yellow")])
    first = initialize_collection(root, contract, 5)
    with writer_guard(root):
        parent, manifest, part = append_plan(root, contract, 1)
        _write_part(part, [("new", "train", "purple")])
        path = part / "meta/info.json"
        info = json.loads(path.read_text())
        if missing == "lance":
            config = part / "config.yaml"
            config.write_text(
                yaml.safe_dump({**yaml.safe_load(config.read_text()), "backend": "lerobot_lance"})
            )
            info["storage_format"] = "lance"
        elif missing in ("timestamp", "width", "dtype"):
            frames = part / "data/chunk-000/file-000.parquet"
            data = pd.read_parquet(frames)
            if missing == "timestamp":
                data["timestamp"] = 0.0
            else:
                data["action"] = [[0.0]] * len(data) if missing == "width" else "wrong"
            data.to_parquet(frames, index=False)
        elif missing in ("video", "offset"):
            info["features"]["camera"] = {"dtype": "video", "shape": [32, 32, 3]}
            info["video_path"] = (
                "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4"
            )
            episodes = part / "meta/episodes/chunk-000/file-000.parquet"
            rows = pd.read_parquet(episodes)
            rows["videos/camera/chunk_index"] = 0
            rows["videos/camera/file_index"] = 1
            rows["videos/camera/from_timestamp"] = 1.0 if missing == "offset" else 0.0
            rows["videos/camera/to_timestamp"] = 0.1
            rows.to_parquet(episodes, index=False)
            other = part / "videos/camera/chunk-000/file-000.mp4"
            other.parent.mkdir(parents=True)
            other.write_bytes(b"unreferenced")
        elif missing == "parquet":
            (part / "data/chunk-000/file-000.parquet").unlink()
        elif missing == "frame":
            path_data = part / "data/chunk-000/file-000.parquet"
            pd.read_parquet(path_data).iloc[:1].to_parquet(path_data, index=False)
        elif missing == "feature":
            info["features"]["velocity"] = {"dtype": "float32", "shape": [1]}
        elif missing == "stats":
            (part / "meta/stats.json").write_text("{")
        elif missing == "task":
            pd.DataFrame({"task_index": [0]}, index=pd.Index(["other"])).to_parquet(
                part / "meta/tasks.parquet"
            )
        else:
            (part / "meta" / missing).unlink()
        path.write_text(json.dumps(info))
        with pytest.raises(
            ValueError, match="timestamp range" if missing == "offset" else "payload"
        ):
            publish_append(root, parent, manifest, part, 1)
    assert resolve_collection(root).version == first


@pytest.mark.parametrize(
    "corruption,match",
    [
        ("stats-missing", "episode statistics"),
        ("stats-mean-missing", "episode statistics"),
        ("stats-mean-width", "episode statistics"),
        ("stats-mean-nonfinite", "episode statistics"),
        ("stats-count-zero", "episode statistics"),
        ("stats-count-inflated", "episode statistics"),
        ("stats-std-negative", "episode statistics"),
        ("timestamp-interval", "frame intervals"),
        ("joint-order", "joint order"),
        ("frame-nonfinite", "Nonfinite frame feature"),
    ],
)
def test_invalid_native_payload_keeps_parent(tmp_path, contract, corruption, match):
    root = tmp_path / "data"
    _write_part(root, [("ordinary", "train", "yellow")])
    version = initialize_collection(root, contract, 5)
    snapshot = resolve_collection(root, version)
    with writer_guard(root):
        parent, manifest, part = append_plan(root, contract, 1)
        _write_part(part, [("new", "train", "purple")], frames_per_episode=3)
        if corruption.startswith("stats-"):
            path = part / "meta/episodes/chunk-000/file-000.parquet"
            episodes = pd.read_parquet(path)
            if corruption == "stats-missing":
                episodes = episodes.drop(columns=episodes.filter(regex="^stats/").columns.tolist())
            elif corruption == "stats-mean-missing":
                episodes = episodes.drop(columns="stats/action/mean")
            else:
                statistic, value = {
                    "stats-mean-width": ("mean", [0.0]),
                    "stats-mean-nonfinite": ("mean", [float("inf"), 0.0]),
                    "stats-count-zero": ("count", [0]),
                    "stats-count-inflated": ("count", [1000]),
                    "stats-std-negative": ("std", [-1.0, 0.0]),
                }[corruption]
                episodes[f"stats/action/{statistic}"] = [value]
            episodes.to_parquet(path, index=False)
        elif corruption == "joint-order":
            path = part / "meta/info.json"
            info = json.loads(path.read_text())
            info["features"]["action"]["names"].reverse()
            path.write_text(json.dumps(info))
        else:
            path = part / "data/chunk-000/file-000.parquet"
            frames = pd.read_parquet(path)
            if corruption == "timestamp-interval":
                frames["timestamp"] = [0.0, 0.05009, 0.09991]
            else:
                frames.at[1, "action"] = np.array([0.0, float("inf")], dtype=np.float32)
            frames.to_parquet(path, index=False)
        with pytest.raises(ValueError, match=match):
            publish_append(root, parent, manifest, part, 1)
    assert resolve_collection(root) == snapshot


def test_incompatible_tensor_statistics_keep_parent(tmp_path, contract):
    def write_tensor_part(path, parent, length):
        _write_part(path, [(parent, "train", "yellow")], frames_per_episode=length)
        info_path = path / "meta/info.json"
        info = json.loads(info_path.read_text())
        info["features"]["matrix"] = {"dtype": "float32", "shape": [2, 3]}
        info_path.write_text(json.dumps(info))
        frames = path / "data/chunk-000/file-000.parquet"
        matrix = [np.zeros(3, dtype=np.float32)] * 2
        pd.read_parquet(frames).assign(matrix=[matrix] * length).to_parquet(frames, index=False)
        episodes = path / "meta/episodes/chunk-000/file-000.parquet"
        records = pd.read_parquet(episodes)
        for name in ("min", "max", "mean", "std"):
            records[f"stats/matrix/{name}"] = [matrix if length == 1 else matrix[0]]
        records["stats/matrix/count"] = [[length]]
        records.to_parquet(episodes, index=False)

    root = tmp_path / "data"
    write_tensor_part(root, "first", 1)
    version = initialize_collection(root, contract, 5)
    with writer_guard(root):
        parent, manifest, part = append_plan(root, contract, 1)
        write_tensor_part(part, "second", 2)
        with pytest.raises(ValueError, match="incompatible .*statistics"):
            publish_append(root, parent, manifest, part, 1)
    assert resolve_collection(root).version == version


@pytest.mark.parametrize("child,parent", [(8000, 4400), (4400, 8000)])
def test_generated_start_and_ancestor_cannot_reuse_test_seed(tmp_path, contract, child, parent):
    root = tmp_path / "data"
    _write_part(root, [("ordinary", "train", "yellow"), ("held", "test", "yellow")])
    path = root / "metadata.parquet"
    rows = pd.read_parquet(path)
    rows["seed"] = [child, child, 8000, 8000]
    rows["parent_seed"] = [parent, parent, None, None]
    rows.to_parquet(path, index=False)
    with pytest.raises(ValueError, match="crosses splits"):
        initialize_collection(root, contract, 5)

    rows["seed"] = [10, 10, 8000, 8000]
    rows.drop(columns="parent_seed").to_parquet(path, index=False)
    version = initialize_collection(root, contract, 5)
    with writer_guard(root):
        previous, manifest, part = append_plan(root, contract, 2)
        _write_part(part, [("generated", "train", "purple")])
        path = part / "metadata.parquet"
        pd.read_parquet(path).assign(seed=child, parent_seed=parent).to_parquet(path, index=False)
        with pytest.raises(ValueError, match="Duplicate parent family"):
            publish_append(root, previous, manifest, part, 2)
    assert resolve_collection(root).version == version


@pytest.mark.parametrize(
    "rows,robot,match",
    [
        ([("p0", "train", "yellow")], "arm", "Duplicate"),
        ([("p0", "train", "purple")], "arm", "Duplicate parent family"),
        ([("held", "train", "purple")], "arm", "Duplicate parent family"),
        ([("p1", "train", "yellow")] * 2, "arm", "Duplicate parent/task"),
        ([("p1", "train", "green")], "arm", "undeclared task"),
        ([("p1", "test", "yellow")], "arm", "only training"),
        ([("p1", "train", "yellow")], "other", "incompatible"),
    ],
)
def test_rejected_part_leaves_parent_readable(tmp_path, contract, rows, robot, match):
    root = tmp_path / "data"
    _write_part(root, [("p0", "train", "yellow"), ("held", "test", "yellow")])
    first = initialize_collection(root, contract, 5)
    with writer_guard(root):
        parent, manifest, part = append_plan(root, contract, 1)
        _write_part(part, rows, robot=robot)
        with pytest.raises(ValueError, match=match):
            publish_append(root, parent, manifest, part, 1)
    assert resolve_collection(root).version == first


def test_initial_collection_rejects_undeclared_task(tmp_path, contract):
    root = tmp_path / "data"
    _write_part(root, [("p0", "train", "green")])
    with pytest.raises(ValueError, match="undeclared task"):
        initialize_collection(root, contract, 5)
    assert not (root / ".collection/current").exists()


def test_guard_rejects_legacy_changed_contract_and_overlap(tmp_path, contract):
    root = tmp_path / "data"
    _write_part(root, [("p0", "train", "yellow")])
    before = set(root.rglob("*"))
    with pytest.raises(ValueError, match="legacy"), writer_guard(root):
        append_plan(root, contract, 1)
    assert set(root.rglob("*")) == before
    first = initialize_collection(root, contract, 5)
    with writer_guard(root):
        changed = json.loads(json.dumps(contract))
        changed["inputs"]["tasks"] = ["purple"]
        with pytest.raises(ValueError, match="differ"):
            append_plan(root, changed, 1)
        with pytest.raises(ValueError, match="held-out"):
            append_plan(root, contract, 18)
    assert resolve_collection(root).version == first


def test_append_allows_only_declared_producer_changes(tmp_path):
    recipe = tmp_path / "recipe.py"
    recipe.write_text("""
from typing import Annotated
from nexuml.data.collection import CollectionProducer

def scenario(*, capture_dir: str, episodes: int, tasks: tuple[str, ...] = ("a",),
             train_seed: Annotated[int, CollectionProducer] = 10, test_seed: int = 20,
             test_episodes: int = 2, append_from: int = 0, scale: int = 1,
             producer: Annotated[str | None, CollectionProducer] = None):
    raise AssertionError("inspection must not run the recipe")
""")
    _, source, _, factory = _read_scenario_file(recipe)

    def contract(*parameters):
        return recipe_contract(factory, source, list(parameters), 4, tmp_path / "capture")

    assert contract() == contract("producer=first") == contract("producer=second")
    assert contract() != contract("scale=2")
    assert contract() != contract("train_seed=11")


def test_recipe_parameters_and_attempt_budget(tmp_path):
    recipe = tmp_path / "recipe.py"
    recipe.write_text("""
from typing import Annotated
from nexuml.data.collection import CollectionTaskLabels

labels = CollectionTaskLabels({"a": "pick", "b": "place", "c": "push"})

def scenario(*, capture_dir: str, episodes: int, tasks: Annotated[tuple[str, ...], labels] = ("a",),
             train_seed: int = 10, test_seed: int = 20, test_episodes: int = 2,
             append_from: int = 0):
    raise AssertionError("inspection must not run the recipe")
""")
    _, source, _, factory = _read_scenario_file(recipe)
    contract = recipe_contract(factory, source, ['tasks=["a","b"]'], 4, tmp_path / "capture")
    assert contract is not None
    assert contract["inputs"]["tasks"] == ["a", "b"]
    assert contract["task_labels"] == ["pick", "place"]
    root = tmp_path / "data"
    _write_part(root, [("p0", "train", "pick")])
    first = initialize_collection(root, contract, 4)
    with writer_guard(root):
        parent, manifest, part = append_plan(root, contract, 1)
        _write_part(part, [("p1", "train", "push")])
        with pytest.raises(ValueError, match="undeclared task"):
            publish_append(root, parent, manifest, part, 1)
    assert resolve_collection(root).version == first
    with pytest.raises(ValueError, match="distinct recorded labels"):
        recipe_contract(factory, source, ['tasks=["unknown"]'], 4, tmp_path / "capture")
    with pytest.raises(ValueError, match="controlled"):
        recipe_contract(factory, source, ["append_from=2"], 4, tmp_path / "capture")


def test_append_new_tasks_preserves_previous_snapshot(tmp_path, contract):
    root = tmp_path / "data"
    original = {**contract, "task_labels": ["yellow", "purple"]}
    _write_part(root, [("p0", "train", "yellow"), ("held", "test", "purple")])
    first = initialize_collection(root, original, 5)
    previous = resolve_collection(root, first)
    requested = {
        "recipe_sha256": "updated",
        "compatible_append_recipes": ["recipe"],
        "inputs": {**original["inputs"], "tasks": ["stack", "push"]},
        "task_labels": ["stack", "push"],
    }

    with writer_guard(root):
        with pytest.raises(ValueError, match="recipe bytes"):
            append_plan(root, {**requested, "compatible_append_recipes": []}, 2)
        with pytest.raises(ValueError, match="labels conflict"):
            append_plan(root, {**requested, "task_labels": ["stack", "yellow"]}, 2)
        with pytest.raises(ValueError, match="parameters differ"):
            append_plan(root, {**requested, "inputs": {**requested["inputs"], "train_seed": 1}}, 2)
        parent, manifest, part = append_plan(root, requested, 2)
        assert manifest["attempts"] == 3
        _write_part(part, [("p1", "train", "stack"), ("p2", "train", "push")])
        second = publish_append(root, parent, manifest, part, 2, contract=requested)
    assert resolve_collection(root, first) == previous
    current = resolve_collection(root, second)
    assert current.parts[0] == previous.parts[0]
    assert current.parts[1].split_episodes == {"train": (0, 1)}
    _, saved = collection._manifest(root)
    assert saved["attempts"] == 5
    assert saved["contract"]["inputs"]["tasks"] == ["yellow", "purple", "stack", "push"]

    with writer_guard(root):
        parent, manifest, part = append_plan(root, requested, 1)
        _write_part(part, [("p3", "train", "yellow")])
        with pytest.raises(ValueError, match="undeclared task"):
            publish_append(root, parent, manifest, part, 1, contract=requested)
    assert resolve_collection(root) == current

    subset = {
        **requested,
        "inputs": {**requested["inputs"], "tasks": ["yellow"]},
        "task_labels": ["yellow"],
    }
    with writer_guard(root):
        parent, manifest, part = append_plan(root, subset, 1)
        assert manifest["attempts"] == 5
        _write_part(part, [("p4", "train", "yellow")])
        publish_append(root, parent, manifest, part, 1, contract=subset)
    assert resolve_collection(root).parts[:2] == current.parts
    _, saved = collection._manifest(root)
    assert saved["attempts"] == 6
    assert saved["contract"]["task_labels"] == ["yellow", "purple", "stack", "push"]


@pytest.mark.parametrize(
    "column,value,match",
    [
        ("parent", "other", "inconsistent"),
        ("task", "purple", "inconsistent"),
        ("split", "test", "inconsistent"),
        ("export_index", 3, "frame membership"),
    ],
)
def test_part_checks_every_frame(tmp_path, contract, column, value, match):
    root = tmp_path / "data"
    _write_part(root, [("p0", "train", "yellow")])
    path = root / "metadata.parquet"
    rows = pd.read_parquet(path)
    rows.loc[0, column] = value
    rows.to_parquet(path, index=False)
    with pytest.raises(ValueError, match=match):
        initialize_collection(root, contract, 5)
    assert not (root / ".collection/current").exists()


@pytest.mark.parametrize("mismatch", ["IDs", "declared", "task", "split"])
def test_part_checks_native_and_declared_membership(tmp_path, contract, mismatch):
    root = tmp_path / "data"
    _write_part(root, [("p0", "train", "yellow"), ("held", "test", "yellow")])
    if mismatch == "IDs":
        path = root / "meta/episodes/chunk-000/file-000.parquet"
        rows = pd.read_parquet(path)
        rows["episode_index"] = [0, 0]
        rows.to_parquet(path, index=False)
    elif mismatch == "declared":
        path = root / "config.yaml"
        config = yaml.safe_load(path.read_text())
        config["extra"]["split_episodes"] = {"train": [0, 1]}
        path.write_text(yaml.safe_dump(config))
    else:
        path = root / "metadata.parquet"
        rows = pd.read_parquet(path)
        rows.loc[:1, mismatch] = "test" if mismatch == "split" else "purple"
        rows.to_parquet(path, index=False)
    with pytest.raises(ValueError, match="differs"):
        initialize_collection(root, contract, 5)


def test_append_rechecks_parent_after_sync_without_rewriting(tmp_path, contract, monkeypatch):
    root = tmp_path / "data"
    _write_part(root, [("p0", "train", "yellow")])
    first = initialize_collection(root, contract, 5)
    second = _append(root, contract, "p1")
    old_part = resolve_collection(root).parts[-1].root
    original_sync = collection._sync_part
    synced = []

    def mutate_during_sync(path, **kwargs):
        synced.append(path)
        original_sync(path, **kwargs)
        (old_part / "data/chunk-000/file-000.parquet").write_bytes(b"rewritten")

    monkeypatch.setattr(collection, "_sync_part", mutate_during_sync)
    with writer_guard(root):
        parent, manifest, part = append_plan(root, contract, 1)
        _write_part(part, [("p2", "train", "yellow")])
        with pytest.raises(ValueError, match="integrity"):
            publish_append(root, parent, manifest, part, 1)
    assert synced == [part]
    assert (root / ".collection/current").read_text().strip() == second
    assert (root / ".collection/versions" / f"{second}.json").exists()
    assert resolve_collection(root, first).version == first


def test_append_disallows_rewritten_parent_manifest(tmp_path, contract):
    root = tmp_path / "data"
    _write_part(root, [("p0", "train", "yellow")])
    first = initialize_collection(root, contract, 5)
    with writer_guard(root):
        parent, manifest, part = append_plan(root, contract, 1)
        _write_part(part, [("p1", "train", "yellow")])
        manifest["attempts"] += 1
        with pytest.raises(RuntimeError, match="parent changed"):
            publish_append(root, parent, manifest, part, 1)
    assert resolve_collection(root).version == first


def test_interrupt_before_current_update_keeps_old_snapshot(tmp_path, contract, monkeypatch):
    root = tmp_path / "data"
    _write_part(root, [("p0", "train", "yellow")])
    first = initialize_collection(root, contract, 5)
    original_write = collection._atomic

    def interrupt(path, data):
        if path.name == "current":
            raise KeyboardInterrupt
        original_write(path, data)

    with monkeypatch.context() as patch:
        patch.setattr(collection, "_atomic", interrupt)
        with pytest.raises(KeyboardInterrupt):
            _append(root, contract, "p1")
    assert resolve_collection(root).version == first
    recovered = _append(root, contract, "p1")
    assert recovered != first
    assert len(resolve_collection(root).parts) == 2


@pytest.mark.parametrize("location", [".collection/current", ".collection/versions", "config.yaml"])
def test_collection_refuses_symlink_to_external_path(tmp_path, contract, location):
    root = tmp_path / "data"
    _write_part(root, [("p0", "train", "yellow")])
    initialize_collection(root, contract, 5)
    link = root / location
    target = tmp_path / "external"
    link.rename(target)
    link.symlink_to(target, target_is_directory=target.is_dir())
    with pytest.raises(ValueError, match="symlink"):
        resolve_collection(root)


def test_append_disallows_part_outside_tree(tmp_path, contract):
    root = tmp_path / "data"
    _write_part(root, [("p0", "train", "yellow")])
    first = initialize_collection(root, contract, 5)
    external = tmp_path / "external"
    _write_part(external, [("p1", "train", "yellow")])
    with writer_guard(root):
        parent, manifest, part = append_plan(root, contract, 1)
        part.symlink_to(external, target_is_directory=True)
        with pytest.raises(ValueError, match="symlink"):
            publish_append(root, parent, manifest, part, 1)
        with pytest.raises(ValueError, match="Invalid collection part path"):
            publish_append(root, parent, manifest, root / ".." / "external", 1)
    assert resolve_collection(root).version == first


def _recipe(tmp_path, module_setup=""):
    recipe = tmp_path / "recipe.py"
    recipe.write_text(
        f"""
from pathlib import Path
from nexuml.core.types import ScenarioSpec
{module_setup}

def scenario(*, capture_dir: Path, episodes: int, tasks: tuple[str, ...] = ("a",),
             train_seed: int = 10, test_seed: int = 100, test_episodes: int = 2,
             append_from: int = 0, keep_failed: bool = False):
    capture_dir.mkdir(parents=True)
    (capture_dir / "attempts").write_text(f"{{append_from}}:{{episodes}}")
    return ScenarioSpec(name="capture")
"""
    )
    return recipe


@pytest.fixture
def collect_cli(monkeypatch):
    import nexuml.cli.main as cli
    import nexuml.data.creator as creator
    import nexuml.data.export as export

    calls = []
    writer = SimpleNamespace(
        requires_raw_episodes=True, stage_local_output=True, check_requirements=lambda: None
    )

    def write(_module, output, *, backend):
        calls.append(output)
        _write_part(output, [(f"p{len(calls)}", "train", "a")])
        return output

    monkeypatch.setattr(export, "get_export_backend", lambda _: writer)
    monkeypatch.setattr(export, "export_data_module", write)
    monkeypatch.setattr(creator.NexuDataCreator, "build", lambda *_: None)
    return cli, calls


def _collect(cli, recipe, root, episodes=5, backend="lerobot", append=False):
    args = [
        "collect",
        "--scenario-file",
        str(recipe),
        "--output",
        str(root),
        "--episodes",
        str(episodes),
        "--backend",
        backend,
    ]
    return CliRunner().invoke(cli.app, [*args, "--append"] if append else args)


def test_collect_cli_passes_only_cumulative_attempts(tmp_path, collect_cli):
    cli, calls = collect_cli
    recipe = _recipe(tmp_path)
    root = tmp_path / "data"
    for append, episodes in [(False, 5), (True, 4), (True, 2)]:
        result = _collect(cli, recipe, root, episodes, append=append)
        assert result.exit_code == 0, result.output
        assert f"Part SHA-256: {resolve_collection(root).parts[-1].digest}" in result.output
    snapshot = resolve_collection(root)
    assert len(snapshot.parts) == 3
    assert calls[0].parent == root.parent and calls[0] != root and not calls[0].exists()
    raw = root.with_suffix(".recordings")
    assert (raw / "attempts").read_text() == "0:5"
    assert (raw / snapshot.parts[1].root.name / "attempts").read_text() == "3:4"
    assert (raw / snapshot.parts[2].root.name / "attempts").read_text() == "7:2"


def test_append_rejects_retention_policy_change_before_capture(tmp_path, monkeypatch):
    recipe = _recipe(tmp_path)
    _, text, _, factory = _read_scenario_file(recipe)
    root = tmp_path / "data"
    raw = root.with_suffix(".recordings")
    default = recipe_contract(factory, text, [], 5, raw)
    opted_in = recipe_contract(factory, text, ["keep_failed=true"], 5, raw)
    assert default["inputs"]["keep_failed"] is False
    assert opted_in["inputs"]["keep_failed"] is True
    version = _read_only_snapshot_fixture(
        root, default, [("p0", "train", "a"), ("held", "test", "a")], monkeypatch
    )
    with pytest.raises(ValueError, match="parameters differ from parent"):
        append_plan(root, opted_in, 2)
    assert not raw.exists()
    assert resolve_collection(root).version == version


def test_collect_uses_same_import_and_source_bytes(tmp_path, collect_cli):
    cli, _ = collect_cli
    recipe = _recipe(tmp_path, "Path(__file__).write_text(\"raise RuntimeError('edited')\")")
    original = recipe.read_bytes()
    expected = hashlib.sha256(original).hexdigest()
    root = tmp_path / "data"
    result = _collect(cli, recipe, root)
    assert result.exit_code == 0, result.output
    version = resolve_collection(root).version
    manifest = json.loads((root / ".collection/versions" / f"{version}.json").read_text())
    assert manifest["contract"]["recipe_sha256"] == expected
    _recipe(tmp_path, "# valid but different source")
    result = _collect(cli, recipe, root, append=True)
    assert result.exit_code == 1 and "differ from parent" in " ".join(result.output.split())
    assert expected in result.output
    assert resolve_collection(root).version == version
    restored = tmp_path / "original.py"
    restored.write_bytes(original)
    result = _collect(cli, restored, root, append=True)
    assert result.exit_code == 0, result.output
    assert resolve_collection(root).parts[:1] == resolve_collection(root, version).parts


@pytest.mark.parametrize("failure", ["budget", "filesystem", "backend", "rename"])
def test_fresh_collection_preflight_runs_before_capture(
    tmp_path, collect_cli, monkeypatch, failure
):
    cli, calls = collect_cli
    recipe = _recipe(tmp_path)
    root = tmp_path / "data"

    def unsupported(*_):
        raise ValueError(f"unverified {failure}")

    if failure == "filesystem":
        monkeypatch.setattr(collection, "_verify_filesystem", unsupported)
    if failure == "rename":
        monkeypatch.setattr(collection, "_rename_noreplace", unsupported)
    result = _collect(
        cli,
        recipe,
        root,
        episodes=2 if failure == "budget" else 5,
        backend="other" if failure == "backend" else "lerobot",
    )
    assert result.exit_code == 1, result.output
    assert not calls and not root.exists() and not root.with_suffix(".recordings").exists()


@pytest.mark.parametrize("failure", ["conversion", "interrupt", "conflict"])
def test_fresh_collection_failure_preserves_raw(tmp_path, collect_cli, monkeypatch, failure):
    import nexuml.data.export as export

    cli, _ = collect_cli
    recipe = _recipe(tmp_path)
    root = tmp_path / "data"

    def write(_module, stage, *, backend):
        assert stage != root and not root.exists()
        _write_part(stage, [("p0", "train", "a")])
        if failure == "conversion":
            raise RuntimeError("converter failed")
        if failure == "interrupt":
            raise KeyboardInterrupt
        root.mkdir()  # Even an empty directory created by another writer cannot be replaced.
        return stage

    monkeypatch.setattr(export, "export_data_module", write)
    result = _collect(cli, recipe, root)
    assert result.exit_code == (130 if failure == "interrupt" else 1), result.output
    assert "Raw recordings retained" in result.output
    assert (root.with_suffix(".recordings") / "attempts").read_text() == "0:5"
    assert not list(tmp_path.glob(".data.*"))
    assert root.exists() == (failure == "conflict") and not list(root.glob("*"))


def _concurrent_append(root, contract, group, queue):
    try:
        queue.put(("ok", _append(Path(root), contract, group)))
    except Exception as error:
        queue.put(("error", str(error)))


def test_concurrent_append_keeps_both_writers(tmp_path, contract):
    root = tmp_path / "data"
    _write_part(root, [("p0", "train", "yellow")])
    initialize_collection(root, contract, 5)
    ctx = multiprocessing.get_context("spawn")
    queue = ctx.Queue()
    processes = [
        ctx.Process(target=_concurrent_append, args=(str(root), contract, f"p{i}", queue))
        for i in (1, 2)
    ]
    for process in processes:
        process.start()
    results = [queue.get(timeout=30) for _ in processes]
    for process in processes:
        process.join(timeout=30)
        assert process.exitcode == 0
    assert all(status == "ok" for status, _ in results), results
    assert len(resolve_collection(root).parts) == 3
