"""Read an explicitly pinned sequence of archive parts without staging a file."""

from bisect import bisect_right
from collections.abc import Sequence
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from hashlib import sha256 as sha256_hash
from io import RawIOBase
from operator import index
from pathlib import Path
from re import fullmatch
from typing import BinaryIO

_READ_SIZE = 4 * 1024 * 1024


class VerifiedArtifact(RawIOBase):
    """Seek over the same read-only bytes that passed the ordered SHA-256 check."""

    def __init__(
        self,
        parts: Sequence[str | Path | BinaryIO],
        *,
        sha256: str,
        total_bytes: int,
        part_count: int,
    ) -> None:
        super().__init__()
        if type(part_count) is not int or part_count <= 0 or len(parts) != part_count:
            raise ValueError("Artifact part count does not match the pin")
        if type(total_bytes) is not int or total_bytes <= 0:
            raise ValueError("Artifact requires an exact positive byte count")
        if not fullmatch("[0-9a-f]{64}", sha256):
            raise ValueError("Artifact requires a full lowercase SHA-256")

        chunks: list[bytes] = []
        offsets: list[int] = []
        size = 0
        digest = sha256_hash()
        for part in parts:
            start = size
            owner = Path(part).open("rb") if isinstance(part, (str, Path)) else nullcontext(part)
            with owner as stream:
                while chunk := stream.read(min(_READ_SIZE, total_bytes - size + 1)):
                    if not isinstance(chunk, bytes):
                        raise ValueError("Artifact parts must be binary streams")
                    if len(chunk) > total_bytes - size:
                        raise ValueError("Artifact exceeds its pinned byte count")
                    offsets.append(size)
                    chunks.append(chunk)
                    size += len(chunk)
                    digest.update(chunk)
            if size == start:
                raise ValueError("Artifact contains an empty part")
        if size != total_bytes:
            raise ValueError("Artifact byte count does not match the pin")
        if digest.hexdigest() != sha256:
            raise ValueError("Artifact ordered SHA-256 does not match the pin")
        self._chunks = tuple(chunks)
        self._offsets = tuple(offsets)
        self._size = size
        self._position = 0
        self._sha256 = sha256

    @property
    def sha256(self) -> str:
        return self._sha256

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        if self.closed:
            raise ValueError("I/O operation on closed artifact")
        return self._position

    def seek(self, offset: int, whence: int = 0) -> int:
        position = self.tell()
        if whence not in (0, 1, 2):
            raise ValueError("Invalid artifact seek origin")
        target = (0, position, self._size)[whence] + index(offset)
        if target < 0:
            raise ValueError("Negative artifact seek position")
        self._position = target
        return target

    def readinto(self, buffer) -> int:
        data = memoryview(buffer).cast("B")
        position = self.tell()
        remaining = max(0, min(len(data), self._size - position))
        copied = 0
        while copied < remaining:
            chunk_index = bisect_right(self._offsets, position) - 1
            chunk = memoryview(self._chunks[chunk_index])
            start = position - self._offsets[chunk_index]
            count = min(len(chunk) - start, remaining - copied)
            data[copied : copied + count] = chunk[start : start + count]
            position += count
            copied += count
        self._position = position
        return copied

    def close(self) -> None:
        self._chunks = ()
        self._offsets = ()
        super().close()


def open_verified_artifact(
    parts: Sequence[str | Path | BinaryIO],
    *,
    sha256: str,
    total_bytes: int,
    part_count: int,
) -> VerifiedArtifact:
    """Consume ordered parts once; never pass unchecked bytes to a deserializer.

    Returns:
        Seekable reader over the verified bytes.
    """
    return VerifiedArtifact(parts, sha256=sha256, total_bytes=total_bytes, part_count=part_count)


_BOUND_ARTIFACTS: ContextVar[dict[str, VerifiedArtifact]] = ContextVar(
    "bound_verified_artifacts", default={}
)


@contextmanager
def bind_verified_artifact(artifact: VerifiedArtifact):
    """Bind a verified archive to an in-process, serializable digest reference.

    Yields:
        Digest reference usable until the context exits.

    Raises:
        ValueError: If the input is not an open verified archive.
    """
    if not isinstance(artifact, VerifiedArtifact) or artifact.closed:
        raise ValueError("Only open verified artifacts can be bound")
    reference = f"sha256:{artifact.sha256}"
    token = _BOUND_ARTIFACTS.set({**_BOUND_ARTIFACTS.get(), reference: artifact})
    try:
        yield reference
    finally:
        _BOUND_ARTIFACTS.reset(token)


def resolve_verified_artifact(source: str | Path) -> VerifiedArtifact | None:
    """Resolve a digest reference bound in this process.

    Returns:
        The bound reader, or None for an ordinary path.

    Raises:
        ValueError: If the digest reference is unbound or the reader is closed.
    """
    reference = str(source)
    if not reference.startswith("sha256:"):
        return None
    artifact = _BOUND_ARTIFACTS.get().get(reference)
    if artifact is None or artifact.closed:
        raise ValueError(f"Verified artifact is not bound in this process: {reference}")
    return artifact
