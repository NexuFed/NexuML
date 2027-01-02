"""Checkpoint integrity and immutable intermediate-screen publication."""

import errno
import os
from io import BytesIO

import pytest
import torch
from typer.testing import CliRunner

from nexuml.cli.main import app
from nexuml.cli.run_directory import resolve_run_checkpoint, verify_explicit_checkpoint
from nexuml.training import checkpoint_io


def _checkpoint(step):
    return {
        "global_step": step,
        "epoch": 0,
        "hyper_parameters": {"scenario": {"name": "test"}},
        "state_dict": {"weight": torch.arange(64)},
        "loops": {},
        "optimizer_states": [],
        "pytorch-lightning_version": "test",
    }


def _write_corrupted_tensor(path):
    buffer = BytesIO()
    torch.save(_checkpoint(2), buffer)
    data = bytearray(buffer.getvalue())
    payload = torch.arange(64).numpy().tobytes()
    offset = data.index(payload)
    data[offset] ^= 1
    with path.open("xb", buffering=0) as writer:
        assert writer.write(data) == len(data)
        os.fsync(writer.fileno())
    assert path.read_bytes() == data


def test_resume_ignores_corrupted_tensor_payload(tmp_path):
    directory = tmp_path / ".experiments" / "checkpoints"
    prior = directory / "prior.ckpt"
    later = directory / "last.ckpt"
    checkpoint_io.LocalCheckpointIO().save_checkpoint(_checkpoint(1), prior)
    _write_corrupted_tensor(later)
    assert resolve_run_checkpoint(tmp_path) == prior
    with pytest.raises(ValueError, match="stale or incomplete"):
        verify_explicit_checkpoint(later)


@pytest.mark.parametrize("command", ["export", "play", "evaluate"])
def test_explicit_commands_reject_bad_archives_and_stale_last(tmp_path, command):
    flag = "--checkpoint" if command == "export" else "--trainer-checkpoint"
    directory = tmp_path / ".experiments"
    io = checkpoint_io.LocalCheckpointIO()
    last = directory / "checkpoints" / "last.ckpt"
    screen = directory / "screens" / "step-2.ckpt"
    io.save_checkpoint(_checkpoint(1), last)
    io.save_checkpoint(_checkpoint(2), screen)
    assert resolve_run_checkpoint(tmp_path) == screen

    corrupted = tmp_path / "corrupted.ckpt"
    _write_corrupted_tensor(corrupted)
    runner = CliRunner()
    for path, error in ((last, "stale or incomplete"), (corrupted, "checksum failed")):
        result = runner.invoke(app, [command, flag, str(path)])
        assert result.exit_code != 0
        assert error in " ".join(result.output.split())

    io.save_checkpoint(_checkpoint(2), last)
    assert resolve_run_checkpoint(tmp_path) == last


def test_failed_validation_preserves_existing_checkpoint(tmp_path, monkeypatch):
    io = checkpoint_io.LocalCheckpointIO()
    anchor = tmp_path / "last.ckpt"
    io.save_checkpoint(_checkpoint(1), anchor)
    original = anchor.read_bytes()

    def failed(path):
        raise ValueError(f"Rejected staged checkpoint {path}")

    monkeypatch.setattr(checkpoint_io, "verify_checkpoint_archive", failed)
    with pytest.raises(ValueError, match="Rejected staged checkpoint"):
        io.save_checkpoint(_checkpoint(2), anchor)
    assert anchor.read_bytes() == original
    assert list(tmp_path.iterdir()) == [anchor]


def test_io_error_retries_with_a_fresh_pending_file(tmp_path, monkeypatch):
    real_fsync = os.fsync
    files = []

    def fail_first_write(fd):
        files.append(next(tmp_path.glob("*.pending")))
        if len(files) == 1:
            raise OSError(errno.EIO, "simulated writeback error")
        real_fsync(fd)

    monkeypatch.setattr(os, "fsync", fail_first_write)
    checkpoint = tmp_path / "last.ckpt"
    checkpoint_io.LocalCheckpointIO().save_checkpoint(_checkpoint(2), checkpoint)
    assert len(set(files)) == 2
    assert list(tmp_path.iterdir()) == [checkpoint]
    verify_explicit_checkpoint(checkpoint)


def test_same_step_alias_cannot_select_different_tensor_bytes(tmp_path):
    io = checkpoint_io.LocalCheckpointIO()
    directory = tmp_path / ".experiments" / "checkpoints"
    named = directory / "epoch=0-step=3.ckpt"
    last = directory / "last.ckpt"
    io.save_checkpoint(_checkpoint(3), named)
    conflicting = _checkpoint(3)
    conflicting["callbacks"] = {"ModelCheckpoint": {"best_model_path": str(named)}}
    conflicting["state_dict"]["weight"] += 1
    io.save_checkpoint(conflicting, last)
    with pytest.raises(ValueError, match="Ambiguous"):
        verify_explicit_checkpoint(last)
