"""Immutable snapshots for opt-in local episodic collections."""

from __future__ import annotations

import ctypes
import hashlib
import inspect
import json
import os
import uuid
from collections.abc import Callable, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from stat import S_ISDIR, S_ISREG
from tempfile import TemporaryDirectory
from typing import get_type_hints

import pandas as pd
import yaml

from nexuml.core.scenario_loader import _bind_parameters
from nexuml.data.export.backend import get_export_backend

COLLECTION_BACKENDS = frozenset({"lerobot", "lerobot_lance"})


class CollectionProducer:
    """Mark a recipe input with Annotated when each part records its own producer identity."""


@dataclass(frozen=True)
class CollectionTaskLabels:
    """Map composable task names to stored instructions for collection appends."""

    labels: dict[str, str]
    preflight: Callable[[Sequence[str]], None] | None = None
    compatible_append_recipes: tuple[str, ...] = ()


@dataclass(frozen=True)
class CollectionPart:
    """One independently readable part, with episode IDs local to that part."""

    root: Path
    digest: str
    split_episodes: dict[str, tuple[int, ...]]


@dataclass(frozen=True)
class CollectionSnapshot:
    """A fixed ordered collection membership."""

    version: str
    parts: tuple[CollectionPart, ...]


def recipe_contract(
    factory, source: str, parameters: list[str], episodes: int, capture: Path
) -> dict | None:
    """Inspect the same trusted factory that collect will invoke.

    Returns:
        The recipe contract, or None for a recipe without append support.

    Raises:
        ValueError: If the recipe's append contract or inputs are invalid.
    """
    signature = inspect.signature(factory)
    if "append_from" not in signature.parameters:
        return None
    if any(
        item.partition("=")[0] in {"append_from", "episodes", "capture_dir"} for item in parameters
    ):
        raise ValueError("append_from, episodes and capture_dir are controlled by collect")
    required = ("tasks", "train_seed", "test_seed", "test_episodes", "append_from")
    if (
        any(
            name not in signature.parameters
            or signature.parameters[name].default is inspect.Parameter.empty
            for name in required
        )
        or type(signature.parameters["append_from"].default) is not int
        or signature.parameters["append_from"].default != 0
    ):
        raise ValueError(
            "Append recipe must declare default tasks, seeds, test_episodes and append_from=0"
        )
    args, _ = _bind_parameters(
        factory, [*parameters, f"episodes={episodes}", f"capture_dir={capture}", "append_from=0"]
    )
    if type(args["append_from"]) is not int:
        raise ValueError("append_from must accept an integer attempt offset")
    bound = signature.bind(**args)
    bound.apply_defaults()
    values = bound.arguments
    tasks = values["tasks"]
    seeds = [values["train_seed"], values["test_seed"], values["test_episodes"]]
    if (
        not isinstance(tasks, (list, tuple))
        or not tasks
        or any(not isinstance(t, str) or not t.strip() for t in tasks)
        or len(set(tasks)) != len(tasks)
        or any(type(value) is not int or value < 0 for value in seeds)
    ):
        raise ValueError("Append recipe has invalid tasks or seed stream")
    hints = get_type_hints(factory, include_extras=True)
    inputs = {
        k: v
        for k, v in values.items()
        if k not in {"capture_dir", "episodes", "append_from"}
        and (k in required or CollectionProducer not in getattr(hints.get(k), "__metadata__", ()))
    }
    try:
        inputs = json.loads(json.dumps(inputs))
    except (TypeError, ValueError) as error:
        raise ValueError("Append recipe inputs must be JSON serializable") from error
    contract = {"recipe_sha256": hashlib.sha256(source.encode()).hexdigest(), "inputs": inputs}
    for hint in getattr(hints.get("tasks"), "__metadata__", ()):
        if isinstance(hint, CollectionTaskLabels):
            labels = [hint.labels.get(task) for task in tasks]
            if any(not isinstance(s, str) or not s.strip() for s in labels) or len(
                set(labels)
            ) != len(tasks):
                raise ValueError("Selected tasks require distinct recorded labels")
            if hint.preflight is not None:
                hint.preflight(tasks)
            contract["task_labels"] = labels
            if hint.compatible_append_recipes:
                contract["compatible_append_recipes"] = list(hint.compatible_append_recipes)
    return contract


def _validate_budget(contract: dict, attempts: int, episodes: int, *, fresh: bool) -> int:
    inputs = contract["inputs"]
    tests = inputs["test_episodes"]
    count = episodes - tests if fresh else episodes
    if count <= 0 or tests <= 0:
        raise ValueError("Collection requires positive training and held-out attempt budgets")
    start = inputs["train_seed"] + attempts
    test = inputs["test_seed"]
    if start < test + tests and test < start + count:
        raise ValueError("Training seed range overlaps held-out seeds")
    return count


def _safe_path(root: Path, *parts: str) -> Path:
    for candidate in (root, *(root.joinpath(*parts[:i]) for i in range(1, len(parts) + 1))):
        if candidate.is_symlink():
            raise ValueError(f"Collection path must not contain symlinks: {candidate}")
    return root.joinpath(*parts)


def _part_root(root: Path, name: str, *, initial: bool) -> Path:
    relative = Path(name)
    if initial:
        if name != ".":
            raise ValueError("Invalid initial collection part path")
    elif (
        len(relative.parts) != 3
        or relative.parts[:2] != (".collection", "parts")
        or relative.name == ".."
    ):
        raise ValueError("Invalid collection part path")
    return _safe_path(root, *relative.parts)


def _part_paths(root: Path, *, initial: bool):
    if not _safe_path(root).is_dir():
        raise ValueError(f"Collection part integrity failure: {root}")

    def walk(directory: Path):
        for path in sorted(directory.iterdir()):
            mode = path.lstat().st_mode
            if not (S_ISDIR(mode) or S_ISREG(mode)):
                raise ValueError(f"Collection part contains a symlink or special file: {path}")
            if initial and path == root / ".collection" and S_ISDIR(mode):
                continue
            yield path, S_ISDIR(mode)
            if S_ISDIR(mode):
                yield from walk(path)

    yield from walk(root)


def _digest(root: Path, *, initial: bool = True) -> str:
    result = hashlib.sha256()
    for path, is_dir in _part_paths(root, initial=initial):
        if not is_dir:
            name = path.relative_to(root).as_posix().encode()
            result.update(len(name).to_bytes(8, "big"))
            result.update(name)
            with _open_file(path) as stream:
                result.update(hashlib.file_digest(stream, "sha256").digest())
    return result.hexdigest()


def _open_file(path: Path):
    return os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW), "rb")


def _sync_directory(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _sync_part(root: Path, *, initial: bool = False) -> None:
    for path, is_dir in reversed(list(_part_paths(root, initial=initial))):
        if is_dir:
            _sync_directory(path)
        else:
            with _open_file(path) as file:
                os.fsync(file.fileno())
    _sync_directory(root)
    _sync_directory(root.parent)


def split_families(rows: pd.DataFrame, group: str) -> set[str]:
    """Validate declared groups and any reset seeds shared by generated descendants.

    Returns:
        Namespaced identities for overlap checks across parts.

    Raises:
        ValueError: If a family crosses splits or has invalid seed metadata.
    """
    families = set()
    for split, frames in rows.groupby("split"):
        identities = {f"group:{value}" for value in frames[group].unique()}
        for key in ("seed", "parent_seed"):
            if key not in frames:
                continue
            seeds = frames[key]
            if key == "parent_seed":
                seeds = seeds.dropna()
            if not seeds.empty and (
                not pd.api.types.is_numeric_dtype(seeds)
                or seeds.isna().any()
                or (seeds < 0).any()
                or (seeds % 1 != 0).any()
            ):
                raise ValueError(f"Invalid {key} for split {split}")
            identities.update(f"seed:{int(seed)}" for seed in seeds.unique())
        if overlap := families & identities:
            raise ValueError(f"Parent {sorted(overlap)} crosses splits")
        families.update(identities)
    return families


def _verify_split_membership(root: Path, splits: object) -> tuple[dict, dict[int, str]]:
    if not isinstance(splits, dict) or not splits:
        raise ValueError("Collection part is missing episode membership")
    declared = {}
    for split, ids in splits.items():
        if (
            split not in {"train", "val", "test"}
            or not isinstance(ids, list)
            or not ids
            or any(type(i) is not int or i < 0 or i in declared for i in ids)
            or ids != list(range(ids[0], ids[0] + len(ids)))
        ):
            raise ValueError("Invalid declared collection episode membership")
        declared.update(dict.fromkeys(ids, split))
    info = json.loads(_safe_path(root, "meta", "info.json").read_text())
    if (
        info.get("codebase_version") != "v3.0"
        or info.get("splits") != {s: f"{ids[0]}:{ids[-1] + 1}" for s, ids in splits.items()}
        or info.get("total_episodes") != len(declared)
    ):
        raise ValueError("Declared collection membership differs from native LeRobot metadata")
    return info, declared


def _part(root: Path, contract: dict) -> tuple[dict, dict, set[str]]:
    config = yaml.safe_load(_safe_path(root, "config.yaml").read_text())
    if config.get("backend") not in COLLECTION_BACKENDS:
        raise ValueError("Collection requires finalized LeRobot parts")
    extra = config.get("extra", {})
    temporal = extra.get("temporal", {})
    group = temporal.get("split_group_key")
    if not group:
        raise ValueError("Collection parts require a stable split_group_key")
    with _open_file(_safe_path(root, "metadata.parquet")) as sidecar:
        rows = pd.read_parquet(sidecar)
    keys = [group, "split", "task"]
    if not {*keys, "export_index"} <= set(rows.columns):
        raise ValueError("Collection part is missing split, task or parent identity")
    if rows[keys].isna().any().any():
        raise ValueError("Collection part contains missing split, task or parent identity")
    keys.extend(key for key in ("seed", "parent_seed") if key in rows and key not in keys)
    splits = extra.get("split_episodes")
    info, declared = _verify_split_membership(root, splits)
    if info.get("total_frames") != len(rows):
        raise ValueError("Declared collection membership differs from native LeRobot metadata")
    episode_files = sorted(_safe_path(root, "meta", "episodes").glob("*/*.parquet"))
    if not episode_files:
        raise ValueError("Collection part is missing native LeRobot episode metadata")
    fields = ["episode_index", "dataset_from_index", "dataset_to_index", "tasks"]
    pointers = [
        "data",
        *(f"videos/{k}" for k, v in info["features"].items() if v["dtype"] == "video"),
    ]
    columns = fields + [f"{key}/{suffix}_index" for key in pointers for suffix in ("chunk", "file")]
    columns.extend(f"{key}/{end}_timestamp" for key in pointers[1:] for end in ("from", "to"))
    records = []
    for path in episode_files:
        with _open_file(path) as record:
            records.append(pd.read_parquet(record, columns=columns))
    native = pd.concat(records)
    native = native.sort_values("episode_index", ignore_index=True)
    if (
        not all(pd.api.types.is_integer_dtype(native[key]) for key in fields[:3])
        or native[fields[:3]].isna().any().any()
        or native["episode_index"].tolist() != sorted(declared)
        or sorted(declared) != list(range(len(declared)))
    ):
        raise ValueError("Declared collection membership differs from native episode IDs")
    rows = rows.sort_values("export_index")
    frame_ids = rows["export_index"]
    if (
        not pd.api.types.is_integer_dtype(frame_ids)
        or frame_ids.isna().any()
        or frame_ids.tolist() != list(range(len(rows)))
    ):
        raise ValueError("Collection part has invalid frame membership")

    # Export sidecars retain source IDs; join by the finalized episode's frame range.
    seen: set[tuple[str, str, str]] = set()
    allowed = contract.get("task_labels", contract["inputs"]["tasks"])
    cursor = 0
    for episode, start, stop, tasks in native[fields].itertuples(index=False, name=None):
        if start != cursor or not start < stop <= len(rows):
            raise ValueError(f"Native episode {episode} has invalid frame membership")
        cursor = stop
        identity = rows.iloc[start:stop][keys].drop_duplicates()
        if len(identity) != 1:
            raise ValueError(f"Episode {episode} has inconsistent split, task or parent identity")
        row = identity.iloc[0]
        family, split, task = row.iloc[:3]
        if split != declared[episode] or tasks is None or list(tasks) != [task]:
            raise ValueError(f"Episode {episode} split or task differs from native metadata")
        if task not in allowed:
            raise ValueError(f"Episode {episode} has undeclared task {task!r}")
        # Distinct generated starts can legitimately share one training parent.
        selection = (str(family), str(row.get("seed", "")), task)
        if selection in seen:
            raise ValueError(f"Duplicate parent/task selection: {selection}")
        seen.add(selection)
    if cursor != len(rows):
        raise ValueError("Collection part has frames outside native episodes")
    families = split_families(rows, group)
    inputs = contract["inputs"]
    start = inputs["test_seed"]
    train = rows.loc[rows["split"] == "train"]
    for key in ("seed", "parent_seed"):
        if (
            key in train
            and train[key].dropna().between(start, start + inputs["test_episodes"] - 1).any()
        ):
            raise ValueError(f"Training {key} overlaps held-out seeds")
    backend = get_export_backend(config["backend"])
    statistics = backend.validate_collection_part(root, info, native, temporal)
    return splits, {"temporal": temporal, "statistics": statistics}, families


def _atomic(path: Path, data: bytes) -> None:
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}")
    try:
        with temporary.open("xb") as file:
            file.write(data)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary, path)
        _sync_directory(path.parent)
    finally:
        temporary.unlink(missing_ok=True)


def _verify_filesystem(root: Path) -> None:
    if os.name != "posix":
        raise ValueError("Collection publication requires POSIX file locking")
    root = root.resolve()
    try:
        mounts = Path("/proc/self/mountinfo").read_text().splitlines()
    except OSError as error:
        raise ValueError("Cannot verify collection filesystem guarantees") from error
    candidates = []
    for line in mounts:
        before, separator, after = line.partition(" - ")
        if not separator:
            continue
        fields = before.split()
        mount = Path(
            fields[4]
            .replace("\\040", " ")
            .replace("\\011", "\t")
            .replace("\\012", "\n")
            .replace("\\134", "\\")
        )
        if root == mount or mount in root.parents:
            candidates.append((len(mount.parts), after.split()[0]))
    if not candidates or max(candidates)[1] not in {
        "ext4",
        "xfs",
        "btrfs",
        "tmpfs",
        "overlay",
        "f2fs",
        "zfs",
    }:
        raise ValueError("Collection requires a verified local POSIX filesystem")


def _rename_noreplace(source: Path, target: Path) -> None:
    try:
        rename = ctypes.CDLL(None, use_errno=True).renameat2
    except AttributeError as error:
        raise ValueError("Collection requires atomic no-replace directory rename") from error
    rename.argtypes = (ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint)
    # Linux AT_FDCWD and RENAME_NOREPLACE. A plain rename can replace an empty directory.
    if rename(-100, os.fsencode(source), -100, os.fsencode(target), 1):
        code = ctypes.get_errno()
        raise OSError(code, os.strerror(code), str(target))


@contextmanager
def stage_collection(output: Path, contract: dict, episodes: int):
    """Preflight and stage a new collection before publishing it to an absent path.

    Yields:
        Unique sibling staging path for export and initialization.

    Raises:
        FileExistsError: If the output already exists.
        ValueError: If the filesystem cannot guarantee no-replace semantics.
    """
    _validate_budget(contract, 0, episodes, fresh=True)
    _verify_filesystem(output.parent)
    if _safe_path(output).exists():
        raise FileExistsError(f"Dataset already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{output.name}.", dir=output.parent) as temporary:
        stage = Path(temporary)
        # Probe the same filesystem before the recipe creates any raw recordings.
        with TemporaryDirectory(dir=stage) as probe, writer_guard(Path(probe), initialize=True):
            before, after = Path(probe) / "before", Path(probe) / "after"
            before.mkdir()
            after.mkdir()
            try:
                _rename_noreplace(before, after)
            except FileExistsError:
                after.rmdir()
            else:
                raise ValueError("Collection filesystem does not support no-replace rename")
            _rename_noreplace(before, after)
            _sync_directory(Path(probe))
            _sync_directory(output.parent)
        yield stage
        _rename_noreplace(stage, output)
        _sync_directory(output.parent)


@contextmanager
def writer_guard(root: Path, *, initialize: bool = False):
    """Serialize writers using a persistent POSIX advisory lock.

    Yields:
        Control while the writer holds the lock.
    """
    root = _safe_path(root).absolute()
    _verify_filesystem(root)
    import fcntl

    directory = _safe_path(root, ".collection")
    _verify_filesystem(directory)
    if initialize:
        directory.mkdir(exist_ok=True)
    else:
        # Reject legacy roots before creating a lock. append_plan rechecks under lock.
        _manifest(root)
    lock_path = _safe_path(directory, "lock")
    with os.fdopen(
        os.open(lock_path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600), "r+b"
    ) as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def _publish(root: Path, contract: dict, attempts: int, parts: list[dict]) -> str:
    directory = _safe_path(root, ".collection")
    payload = json.dumps(
        {"schema": 1, "contract": contract, "attempts": attempts, "parts": parts},
        sort_keys=True,
        separators=(",", ":"),
    ).encode()
    version = hashlib.sha256(payload).hexdigest()
    versions = _safe_path(directory, "versions")
    versions.mkdir(exist_ok=True)
    manifest = _safe_path(versions, f"{version}.json")
    if manifest.exists():
        if manifest.read_bytes() != payload:
            raise ValueError("Collection version digest mismatch")
    else:
        _atomic(manifest, payload)
    _atomic(_safe_path(directory, "current"), (version + "\n").encode())
    return version


def initialize_collection(root: Path, contract: dict, episodes: int) -> str:
    """Publish the existing ordinary root as the first part.

    Returns:
        The immutable version digest.

    Raises:
        FileExistsError: If the collection is already initialized.
    """
    count = _validate_budget(contract, 0, episodes, fresh=True)
    with writer_guard(root, initialize=True):
        if _safe_path(root, ".collection", "current").exists():
            raise FileExistsError("Collection already initialized")
        _sync_part(root, initial=True)
        splits, _, _ = _part(root, contract)
        part = {"path": ".", "digest": _digest(root, initial=True), "split_episodes": splits}
        return _publish(root, contract, count, [part])


def _manifest(root: Path, version: str | None = None) -> tuple[str, dict]:
    directory = _safe_path(root, ".collection")
    if version is None:
        try:
            version = _safe_path(directory, "current").read_text().strip()
        except FileNotFoundError as error:
            raise ValueError(
                "No collection provenance; unsafe legacy append is not supported"
            ) from error
    if len(version) != 64 or any(c not in "0123456789abcdef" for c in version):
        raise ValueError("Invalid collection version")
    payload = _safe_path(directory, "versions", f"{version}.json").read_bytes()
    if hashlib.sha256(payload).hexdigest() != version:
        raise ValueError("Collection version digest mismatch")
    manifest = json.loads(payload)
    if manifest.get("schema") != 1:
        raise ValueError("Unsupported collection manifest")
    return version, manifest


def _verified_roots(root: Path, manifest: dict):
    seen = set()
    for index, item in enumerate(manifest["parts"]):
        initial = index == 0
        part_root = _part_root(root, item["path"], initial=initial)
        digest = _digest(part_root, initial=initial)
        if digest in seen or digest != item["digest"]:
            raise ValueError(f"Collection part integrity failure: {part_root}")
        seen.add(digest)
        yield item, part_root


def resolve_collection(root: str | Path, version: str | None = None) -> CollectionSnapshot:
    """Resolve and verify a fixed collection snapshot for scenario composition.

    Returns:
        Ordered part paths, content digests and local split episode IDs.
    """
    root = _safe_path(Path(root).expanduser()).resolve()
    version, manifest = _manifest(root, version)
    parts = []
    for item, part_root in _verified_roots(root, manifest):
        splits = item.get("split_episodes", {})
        _verify_split_membership(part_root, splits)
        parts.append(
            CollectionPart(
                part_root,
                item["digest"],
                {split: tuple(episodes) for split, episodes in splits.items()},
            )
        )
    return CollectionSnapshot(version, tuple(parts))


def _append_contract(parent: dict, requested: dict) -> dict:
    if parent == requested:
        return parent
    expected = parent["recipe_sha256"]
    if expected != requested["recipe_sha256"] and expected not in requested.get(
        "compatible_append_recipes", ()
    ):
        raise ValueError(
            "Append recipe bytes differ from parent. Use the original --scenario-file "
            f"or a recipe that declares this parent compatible. Expected SHA-256:\n{expected}"
        )
    previous_inputs = {k: v for k, v in parent["inputs"].items() if k != "tasks"}
    next_inputs = {k: v for k, v in requested["inputs"].items() if k != "tasks"}
    if (
        previous_inputs != next_inputs
        or "task_labels" not in parent
        or "task_labels" not in requested
    ):
        raise ValueError("Append recipe, tasks, seeds or other parameters differ from parent")
    previous = dict(zip(parent["inputs"]["tasks"], parent["task_labels"], strict=True))
    selected = dict(zip(requested["inputs"]["tasks"], requested["task_labels"], strict=True))
    labels = previous | selected
    if any(labels[task] != label for task, label in previous.items()) or len(
        set(labels.values())
    ) != len(labels):
        raise ValueError("Append task names and instruction labels conflict with the parent")
    return {
        **requested,
        "inputs": {**next_inputs, "tasks": list(labels)},
        "task_labels": list(labels.values()),
    }


def append_plan(root: Path, contract: dict, episodes: int) -> tuple[str, dict, Path]:
    """Validate a pinned parent while holding the writer guard.

    Returns:
        Parent version, parent manifest and unique new part path.
    """
    version, manifest = _manifest(root)
    _append_contract(manifest["contract"], contract)
    # One cursor keeps reset families distinct even when tasks share a layout stream.
    _validate_budget(contract, manifest["attempts"], episodes, fresh=False)
    for _ in _verified_roots(root, manifest):
        pass
    directory = _safe_path(root, ".collection", "parts")
    _verify_filesystem(directory)
    directory.mkdir(exist_ok=True)
    return version, manifest, directory / uuid.uuid4().hex


def publish_append(
    root: Path,
    parent: str,
    manifest: dict,
    part: Path,
    episodes: int,
    *,
    contract: dict | None = None,
) -> str:
    """Publish an already finalized new part while holding the writer guard.

    Returns:
        The immutable version digest.

    Raises:
        RuntimeError: If the parent changed since planning.
        ValueError: If parts are incompatible or the new part is not fresh training data.
    """
    version, current = _manifest(root)
    if version != parent or manifest != current:
        raise RuntimeError("Collection parent changed during append")
    requested = current["contract"] if contract is None else contract
    updated = _append_contract(current["contract"], requested)
    _validate_budget(requested, current["attempts"], episodes, fresh=False)
    name = part.relative_to(root).as_posix()
    if any(entry["path"] == name for entry in current["parts"]):
        raise ValueError("Cannot append an existing collection part")
    _sync_part(_part_root(root, name, initial=False))
    splits, schema, families = _part(part, requested)
    if set(splits) != {"train"}:
        raise ValueError("Appended collection parts must contain only training episodes")
    added = {"path": name, "digest": _digest(part, initial=False), "split_episodes": splits}
    for entry, part_root in _verified_roots(root, current):
        previous_splits, previous_schema, previous_families = _part(part_root, current["contract"])
        if previous_splits != entry["split_episodes"]:
            raise ValueError(
                f"Collection part membership differs from parent manifest: {part_root}"
            )
        if schema != previous_schema:
            raise ValueError(
                "Collection parts have incompatible physical or temporal contracts or statistics"
            )
        if overlap := families & previous_families:
            raise ValueError(f"Duplicate parent family from an earlier part: {sorted(overlap)}")
    if _manifest(root)[0] != parent:
        raise RuntimeError("Collection parent changed during append")
    return _publish(root, updated, current["attempts"] + episodes, [*current["parts"], added])
