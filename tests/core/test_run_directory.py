"""Named CLI run paths, isolation and continuation."""

import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
import torch

from nexuml.cli.run_directory import (
    configure_run,
    local_rank_config,
    local_rank_scenario,
    resolve_run_checkpoint,
    run_logging,
)
from nexuml.core.types import ExportSpec, LoggingSpec, MLflowSpec, ScenarioSpec, TensorBoardSpec


def _checkpoint(path, step, *, best=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "global_step": step,
            "epoch": 0,
            "hyper_parameters": {"scenario": {"name": "test"}},
            "state_dict": {},
            "loops": {},
            "optimizer_states": [],
            "pytorch-lightning_version": "test",
            "callbacks": {"ModelCheckpoint": {"best_model_path": str(best or "")}},
        },
        path,
    )
    return path


def test_resolve_interrupted_run_and_ignore_unrelated_artifacts(tmp_path):
    root = tmp_path / "run"
    checkpoint = _checkpoint(root / ".experiments/checkpoints/epoch=0-step=4.ckpt", 4)
    (root / "policy").mkdir()
    (root / "policy" / "untrusted.ckpt").write_bytes(b"not a checkpoint")
    assert resolve_run_checkpoint(root) == checkpoint


def test_resolve_last_or_fall_back_when_incomplete(tmp_path):
    directory = tmp_path / ".experiments/checkpoints"
    prior = _checkpoint(directory / "epoch=0-step=4.ckpt", 4)
    last = _checkpoint(directory / "last.ckpt", 4, best=prior)
    assert resolve_run_checkpoint(tmp_path) == last
    last.write_bytes(b"interrupted")
    assert resolve_run_checkpoint(tmp_path) == prior
    later = _checkpoint(directory / "epoch=0-step=8.ckpt", 8)
    assert resolve_run_checkpoint(tmp_path) == later


def test_resolve_rejects_ambiguous_and_incomplete(tmp_path):
    directory = tmp_path / ".experiments/checkpoints"
    _checkpoint(directory / "first.ckpt", 4)
    _checkpoint(directory / "second.ckpt", 4)
    with pytest.raises(ValueError, match="Ambiguous.*--trainer-checkpoint"):
        resolve_run_checkpoint(tmp_path)
    for path in directory.iterdir():
        path.write_bytes(b"incomplete")
    with pytest.raises(ValueError, match="No complete trainer checkpoint.*--trainer-checkpoint"):
        resolve_run_checkpoint(tmp_path)
    with pytest.raises(ValueError, match="policy is not a checkpoint"):
        resolve_run_checkpoint(tmp_path / "policy")


@pytest.mark.parametrize("tensorboard_dir", [".experiments/tensorboard", "metrics/tensorboard"])
def test_run_logging_roots_local_paths_only(tmp_path, monkeypatch, tensorboard_dir):
    monkeypatch.setenv("NEXUML_LOGS_ROOT", str(tmp_path / "other"))
    root = tmp_path / "named"
    tensorboard = TensorBoardSpec(log_dir=tensorboard_dir)
    mlflow = MLflowSpec(tracking_uri="sqlite:.experiments/robotics.db")
    settings = LoggingSpec(tensorboard=tensorboard, mlflow=mlflow)
    logging = run_logging(settings, root)
    assert logging and logging.tensorboard and logging.mlflow
    assert logging.tensorboard.log_dir == str(root / tensorboard_dir)
    assert logging.mlflow.tracking_uri == f"sqlite:///{root / '.experiments/robotics.db'}"
    assert tensorboard.log_dir == tensorboard_dir
    tensorboard.log_dir = str(tmp_path / "absolute")
    mlflow.tracking_uri = "https://example.invalid"
    logging = run_logging(settings, root)
    assert logging and logging.tensorboard and logging.mlflow
    assert logging.tensorboard.log_dir == tensorboard.log_dir
    assert logging.mlflow.tracking_uri == mlflow.tracking_uri
    assert run_logging(None, root) is None


def test_run_claim_is_exclusive_and_resume_keeps_existing_policy(tmp_path):
    root = tmp_path / "named"

    def claim(_):
        scenario = ScenarioSpec(name="test", exports=[ExportSpec()])
        try:
            configure_run(scenario, root, resumed=False)
        except FileExistsError:
            return None
        return scenario

    with ThreadPoolExecutor(max_workers=2) as executor:
        scenarios = [scenario for scenario in executor.map(claim, range(2)) if scenario is not None]
    assert len(scenarios) == 1
    scenario = scenarios[0]
    policy = Path(scenario.exports[0].output)
    policy.mkdir()
    (policy / "metadata.json").write_text("original")
    configure_run(scenario, root, resumed=True)
    assert Path(scenario.exports[0].output).parent == root
    assert Path(scenario.exports[0].output) != policy
    assert (policy / "metadata.json").read_text() == "original"


def test_local_rank_reuses_the_launchers_resolved_paths(tmp_path, monkeypatch):
    scenario = ScenarioSpec(name="test", exports=[ExportSpec()])
    configure_run(scenario, tmp_path / "named", resumed=False)
    with local_rank_config(scenario):
        assert local_rank_scenario() is None
        monkeypatch.setattr(os, "getppid", os.getpid)
        monkeypatch.setenv("LOCAL_RANK", "1")
        rank = local_rank_scenario()
        assert rank is not None
        assert rank.run_dir == scenario.run_dir
        assert rank.exports == scenario.exports
    assert local_rank_scenario() is None
