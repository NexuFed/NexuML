"""Disk custody for numerical fit checkpoints. Only the local owner can promote."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import stat
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory

from safetensors.torch import load_file, save, save_file

from nexuml.training.sample_continuation import NumericalCheckpoint

# Parameter names and optimizer slot references grow with the number of layers.
_MAX_METADATA_BYTES = 1024 * 1024


def _version(value):
    if not isinstance(value, str) or not re.fullmatch(r"[a-f0-9]{64}", value):
        raise ValueError("Invalid private checkpoint version")
    return value


def _sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _fsync(directory):
    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _checkpoint_metadata(checkpoint, previous, tensor_sha256):
    data = {
        "profile": checkpoint.profile,
        "contract_sha256": checkpoint.contract_sha256,
        "implementation_sha256": checkpoint.implementation_sha256,
        "epochs": checkpoint.epochs,
        "steps": checkpoint.steps,
        "state": checkpoint.state,
        "previous": previous,
        "tensor_sha256": tensor_sha256,
    }
    raw = json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    if len(raw) > _MAX_METADATA_BYTES:
        raise ValueError("Private checkpoint metadata exceeds the supported profile")
    return raw


def _json_budget(value, remaining, depth=0):
    """Conservatively bound temporary JSON allocations before serialization.

    Returns:
        Remaining byte allowance, or a negative number on overflow.
    """
    kind = type(value)
    if kind is str:
        return remaining - 12 * len(value) - 4
    if kind is int:
        return remaining - value.bit_length() - 3
    if value is None or kind in (float, bool):
        return remaining - 32
    if depth >= 32 or kind not in (dict, list, tuple):
        return -1
    remaining -= 4
    if kind is dict:
        if any(type(key) is not str for key in value):
            return -1
        remaining -= sum(12 * len(key) + 4 for key in value)
        value = value.values()
    for child in value:
        if remaining < 0:
            break
        remaining = _json_budget(child, remaining, depth + 1)
    return remaining


class NumericalCheckpointStore:
    """Keep immutable local snapshots and a separately selected committed version."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        info = self.root.lstat()
        if (
            not stat.S_ISDIR(info.st_mode)
            or info.st_uid != os.getuid()
            or stat.S_IMODE(info.st_mode) != 0o700
        ):
            raise ValueError("Private checkpoints require an owner-only directory")
        for name in ("staged", "committed"):
            directory = self.root / name
            directory.mkdir(mode=0o700, exist_ok=True)
            if not stat.S_ISDIR(directory.lstat().st_mode):
                raise ValueError("Invalid private checkpoint directory")
        _fsync(self.root)
        _fsync(self.root.parent)

    @contextmanager
    def _locked(self):
        from fcntl import LOCK_EX, flock

        flags = os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW
        with os.fdopen(os.open(self.root / ".lock", flags, 0o600), "rb+") as lock:
            flock(lock, LOCK_EX)
            yield

    def _current(self):
        try:
            fd = os.open(self.root / "current", os.O_RDONLY | os.O_NOFOLLOW)
            with os.fdopen(fd, "rb") as pointer:
                return _version(pointer.read(65).decode("ascii"))
        except FileNotFoundError:
            return None

    def _record_paths(self, directory, version):
        location = self.root / directory / _version(version)
        blob, manifest = location / "state.safetensors", location / "checkpoint.json"
        if any(path.is_symlink() for path in (location, blob, manifest)):
            raise ValueError("Invalid private checkpoint file")
        return blob, manifest

    def _record(self, directory, version):
        blob, manifest = self._record_paths(directory, version)
        with manifest.open("rb") as stream:
            raw = stream.read(_MAX_METADATA_BYTES + 1)
        if len(raw) > _MAX_METADATA_BYTES:
            raise ValueError("Private checkpoint metadata exceeds the supported profile")
        if hashlib.sha256(raw).hexdigest() != version:
            raise ValueError("Private checkpoint metadata changed")
        metadata = json.loads(raw)
        if metadata.pop("tensor_sha256") != _sha256(blob):
            raise ValueError("Private checkpoint tensors changed")
        return blob, metadata

    def stage(
        self,
        checkpoint: NumericalCheckpoint,
        *,
        expected_previous: str | None,
        max_write_bytes: int | None = None,
        max_serialization_bytes: int | None = None,
    ) -> str:
        """Write a successor without changing the selected predecessor.

        ``max_write_bytes`` limits the combined Safetensors bytes (including its
        header) and JSON metadata for one temporary candidate. Candidates whose
        raw tensor bytes already exceed the allowance are rejected before serialization.
        Other candidates still need memory for the encoded blobs and serializer
        workspace, so the allowance is not a RAM limit. Renaming the directory
        adds no second disk copy. Reserve space separately for retained records,
        filesystem allocation overhead, and both 64-byte selection pointers
        during replacement.

        ``max_serialization_bytes`` conservatively bounds encoder input and
        encoded content; it is independent of the exact disk allowance.

        Returns:
            The immutable candidate's full content identity.

        Raises:
            ValueError: If the predecessor changed or the byte allowance is invalid or exceeded.
            MemoryError: If the checkpoint exceeds the conservative serialization allowance.
        """
        if max_write_bytes is not None and (
            type(max_write_bytes) is not int or max_write_bytes < 0
        ):
            raise ValueError(
                "Private checkpoint stage byte allowance must be a non-negative integer"
            )
        if max_serialization_bytes is not None and (
            type(max_serialization_bytes) is not int or max_serialization_bytes < 0
        ):
            raise ValueError(
                "Private checkpoint serialization allowance must be a non-negative integer"
            )
        with self._locked():
            if self._current() != expected_previous:
                raise ValueError("Private checkpoint predecessor changed")
            tensor_bytes = raw = None
            if max_write_bytes is not None or max_serialization_bytes is not None:
                tensor_payload = sum(
                    tensor.numel() * tensor.element_size() for tensor in checkpoint.tensors.values()
                )
            if max_serialization_bytes is not None:
                header = 128 + sum(
                    128 + 12 * len(name) + 32 * tensor.ndim
                    for name, tensor in checkpoint.tensors.items()
                )
                metadata = (
                    checkpoint.profile,
                    checkpoint.contract_sha256,
                    checkpoint.implementation_sha256,
                    checkpoint.epochs,
                    checkpoint.steps,
                    checkpoint.state,
                )
                if (
                    _json_budget(metadata, max_serialization_bytes - tensor_payload - header - 512)
                    < 0
                ):
                    raise MemoryError("Private checkpoint exceeds its serialization allowance")
            if max_write_bytes is not None:
                if tensor_payload > max_write_bytes:
                    raise ValueError("Private checkpoint exceeds the stage byte allowance")
                tensor_bytes = save(checkpoint.tensors)
                raw = _checkpoint_metadata(
                    checkpoint, expected_previous, hashlib.sha256(tensor_bytes).hexdigest()
                )
                if len(tensor_bytes) + len(raw) > max_write_bytes:
                    raise ValueError("Private checkpoint exceeds the stage byte allowance")
            directory = self.root / "staged"
            with TemporaryDirectory(prefix=".prepare-", dir=directory) as temporary:
                record = Path(temporary)
                blob = record / "state.safetensors"
                if tensor_bytes is None:
                    save_file(checkpoint.tensors, str(blob))
                else:
                    blob.write_bytes(tensor_bytes)
                with blob.open("rb") as stream:
                    os.fsync(stream.fileno())
                if raw is None:
                    raw = _checkpoint_metadata(checkpoint, expected_previous, _sha256(blob))
                with (record / "checkpoint.json").open("xb") as stream:
                    stream.write(raw)
                    stream.flush()
                    os.fsync(stream.fileno())
                version = hashlib.sha256(raw).hexdigest()
                if (directory / version).exists():
                    self._record("staged", version)
                else:
                    _fsync(record)
                    os.rename(record, directory / version)
                    _fsync(directory)
                return version

    def promote(self, version: str, *, expected_previous: str | None) -> None:
        """Select one complete candidate; repeated selection is harmless.

        Raises:
            ValueError: If the candidate is invalid or based on another version.
        """
        version = _version(version)
        with self._locked():
            current = self._current()
            if current not in (version, expected_previous):
                raise ValueError("Private checkpoint predecessor changed")
            retained = self.root / "committed" / version
            directory = "committed" if retained.exists() else "staged"
            _, metadata = self._record(directory, version)
            if metadata["previous"] != expected_previous:
                raise ValueError("Private checkpoint candidate has a different predecessor")
            if current == version:
                return
            if directory == "staged":
                os.rename(self.root / "staged" / version, retained)
                _fsync(self.root / "committed")
                _fsync(self.root / "staged")
            with NamedTemporaryFile(prefix=".current-", dir=self.root, delete=False) as pointer:
                candidate = Path(pointer.name)
                try:
                    pointer.write(version.encode())
                    pointer.flush()
                    os.fsync(pointer.fileno())
                    os.replace(candidate, self.root / "current")
                    _fsync(self.root)
                finally:
                    candidate.unlink(missing_ok=True)

    def discard(self, version: str) -> None:
        """Discard an unaccepted candidate; accepted versions remain retained."""
        with self._locked():
            directory = self.root / "staged" / _version(version)
            if directory.exists():
                shutil.rmtree(directory)
                _fsync(directory.parent)

    def check_selected(self, expected: str | None) -> None:
        """Verify the selected checkpoint without decoding its tensors.

        Raises:
            ValueError: If the selected version or its contents differ.
        """
        with self._locked():
            if self._current() != expected:
                raise ValueError("Private checkpoint is not the selected version")
            if expected is not None:
                self._record("committed", expected)

    def check_staged(self, version: str, *, expected_previous: str | None) -> None:
        """Verify a staged successor before its caller publishes a result."""
        with self._locked():
            self._staged_record(version, expected_previous)

    def staged_size(self, version: str, *, expected_previous: str | None) -> int:
        """Measure a staged record for owner-local accounting.

        Returns:
            Combined bytes of the encoded state and metadata.

        Raises:
            ValueError: If the predecessor changed.
        """
        with self._locked():
            if self._current() != expected_previous:
                raise ValueError("Private checkpoint predecessor changed")
            return sum(path.stat().st_size for path in self._record_paths("staged", version))

    def _staged_record(self, version: str, expected_previous: str | None):
        if self._current() != expected_previous:
            raise ValueError("Private checkpoint predecessor changed")
        blob, metadata = self._record("staged", version)
        if metadata["previous"] != expected_previous:
            raise ValueError("Private checkpoint candidate has a different predecessor")
        return blob, metadata

    def read_staged(self, version: str, *, expected_previous: str | None) -> NumericalCheckpoint:
        """Verify and read a private candidate without promoting or selecting it.

        Returns:
            The authenticated local numerical candidate.
        """
        with self._locked():
            return self._decode(*self._staged_record(version, expected_previous))

    def load(self, expected: str) -> NumericalCheckpoint:
        """Load the selected version only; never silently start a new learner.

        Returns:
            The verified private checkpoint for the local learner.

        Raises:
            ValueError: If the selected version or its contents are incompatible.
        """
        with self._locked():
            if self._current() != _version(expected):
                raise ValueError("Private checkpoint is not the selected version")
            return self._decode(*self._record("committed", expected))

    @staticmethod
    def _decode(blob, metadata) -> NumericalCheckpoint:
        metadata.pop("previous")
        if "state" not in metadata:
            raise ValueError("Incompatible private numerical checkpoint format")
        return NumericalCheckpoint(**metadata, tensors=load_file(str(blob), device="cpu"))
