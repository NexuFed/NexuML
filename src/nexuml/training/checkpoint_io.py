"""Publish verified local Lightning checkpoints beside their final paths."""

import errno
import logging
import os
from pathlib import Path
from uuid import uuid4
from zipfile import BadZipFile, ZipFile

import torch
from lightning.fabric.plugins.io.torch_io import TorchCheckpointIO


def verify_checkpoint_archive(path: str | Path) -> None:
    """Reject incomplete or corrupt PyTorch ZIP archives.

    Raises:
        ValueError: If the checkpoint cannot be read in full.
    """
    try:
        with ZipFile(path) as archive:
            if not archive.namelist():
                raise ValueError(f"Empty checkpoint archive: {path}")
            if member := archive.testzip():
                raise ValueError(f"Checkpoint archive checksum failed: {path} ({member})")
    except (OSError, EOFError, BadZipFile) as exc:
        raise ValueError(f"Unreadable checkpoint archive: {path}: {exc}") from exc


class LocalCheckpointIO(TorchCheckpointIO):
    """Write a fresh sequential stream and verify it before replacing a checkpoint."""

    def save_checkpoint(self, checkpoint, path, storage_options=None) -> None:
        if storage_options is not None or "://" in str(path):
            super().save_checkpoint(checkpoint, path, storage_options=storage_options)
            return
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        for attempt in range(2):
            pending = path.with_name(f".{path.name}.{uuid4().hex}.pending")
            try:
                # Passing a stream avoids fsspec rewriting the final path in place.
                try:
                    with pending.open("xb", buffering=8 * 1024 * 1024) as stream:
                        torch.save(checkpoint, stream)
                        stream.flush()
                        os.fsync(stream.fileno())
                except OSError as exc:
                    if attempt or exc.errno != errno.EIO:
                        raise
                    logging.getLogger(__name__).warning(
                        "Checkpoint write failed for %s; retrying with a fresh file: %s", path, exc
                    )
                    continue
                verify_checkpoint_archive(pending)
                os.replace(pending, path)
                return
            finally:
                pending.unlink(missing_ok=True)
