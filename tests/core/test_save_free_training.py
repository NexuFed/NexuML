import pytest
import torch
from lightning.pytorch.callbacks import Callback, ModelCheckpoint, OnExceptionCheckpoint

from nexuml.cli.overrides import apply_overrides
from nexuml.cli.run_directory import configure_run
from nexuml.core.config import ResolvedConfig
from nexuml.core.export import export_onnx, export_package, export_safetensors
from nexuml.core.types import CallbackSpec, ExportSpec, PolicyEvaluationSpec
from nexuml.execution import run
from nexuml.training.lightning import NexuSession
from nexuml_library.reinforcement.algorithms.ppo import PPO
from nexuml_library.scenarios.reinforcement.gymnasium import pendulum_ppo


class ObserveUpdates(Callback):
    def __init__(self):
        self.steps = []
        self.before = None

    def on_train_start(self, trainer, module):
        self.steps.append(trainer.global_step)
        self.before = [p.detach().clone() for p in module.policy.parameters()]

    def on_train_batch_end(self, trainer, module, outputs, batch, batch_idx):
        self.steps.append(trainer.global_step)


class FailAfterUpdate(Callback):
    def on_train_batch_end(self, trainer, module, outputs, batch, batch_idx):
        raise RuntimeError("synthetic failure after update")


def recipe():
    pytest.importorskip("torchrl")
    pytest.importorskip("gymnasium")
    spec = pendulum_ppo(total_frames=32, frames_per_batch=16)
    spec.training.algorithm = PPO(update_epochs=1, minibatch_size=8)
    spec.policy_evaluation = PolicyEvaluationSpec(episodes=0)
    spec.logging = None
    apply_overrides(spec, ["save_model_artifacts=false"])
    return ResolvedConfig.from_scenario(spec).to_scenario()


def test_save_free_named_fit_returns_live_actor_and_refuses_writers(tmp_path, monkeypatch):
    spec = recipe()
    root = tmp_path / "named"
    configure_run(spec, root, resumed=False)
    assert spec.save_model_artifacts is False and not spec.exports
    assert spec.model_dump()["save_model_artifacts"] is False
    writes = []

    def unexpected_save(*args, **kwargs):
        writes.append("torch.save")
        pytest.fail("save-free fit called torch.save")

    monkeypatch.setattr(torch, "save", unexpected_save)
    observer = ObserveUpdates()
    completed = []

    def inspect_fit(result):
        module = result.lightning_module
        assert module._collector is None
        assert result.policy is module.policy
        assert result.trainer.checkpoint_callbacks == []
        assert int(module.frames) == 32 and int(module.algorithm.updates) == 4
        assert any(not torch.equal(p, before) for p, before in zip(
            result.policy.parameters(), observer.before, strict=True,
        ))
        for p in result.policy.parameters():
            assert p.isfinite().all()
        with pytest.raises(RuntimeError, match="forbids checkpoint writes"):
            result.trainer.save_checkpoint(root / "forbidden.ckpt")
        for export, payload in ((export_package, result.policy),
                                (export_safetensors, result.pipeline),
                                (export_onnx, result.pipeline)):
            with pytest.raises(ValueError, match="do not export models"):
                export(payload, root / "forbidden" / "model")
        completed.append(result)

    result = run(spec, observer=observer, on_trained=inspect_fit, enable_progress_bar=False,
                 enable_loggers=False)
    assert result is completed[0] and observer.steps == [0, 4, 8]
    assert not result.artifacts and not writes
    assert [p.relative_to(root).as_posix() for p in root.rglob("*")] == [".experiments"]


def test_save_free_failure_does_not_save_or_call_completion(tmp_path, monkeypatch):
    spec = recipe()
    root = tmp_path / "failed"
    configure_run(spec, root, resumed=False)

    def unexpected(*args, **kwargs):
        pytest.fail("failure reached a save or success callback")

    monkeypatch.setattr(torch, "save", unexpected)
    with pytest.raises(RuntimeError, match="synthetic failure after update"):
        run(spec, observer=FailAfterUpdate(), on_trained=unexpected,
            enable_progress_bar=False, enable_loggers=False)
    assert [p.relative_to(root).as_posix() for p in root.rglob("*")] == [".experiments"]


def test_no_save_admission_and_ordinary_named_default(tmp_path):
    spec = recipe()
    root = tmp_path / "forbidden"
    with pytest.raises(ValueError, match="does not resume"):
        NexuSession(spec, trainer_checkpoint=root / "missing.ckpt")
    with pytest.raises(ValueError, match="does not resume"):
        configure_run(spec, root, resumed=True)
    for checkpoint in (ModelCheckpoint, OnExceptionCheckpoint):
        spec.callbacks = [CallbackSpec.from_factory(checkpoint, dirpath=str(root))]
        with pytest.raises(ValueError, match="checkpoint callbacks"):
            NexuSession(spec, enable_loggers=False).trainer_callbacks
        with pytest.raises(ValueError, match="checkpoint observers"):
            run(spec, observer=checkpoint(dirpath=str(root)))
    spec.callbacks = []
    spec.exports = [ExportSpec()]
    with pytest.raises(ValueError, match="cannot request model exports"):
        configure_run(spec, root, resumed=False)
    assert not root.exists()
    ordinary = pendulum_ppo(total_frames=32, frames_per_batch=16)
    assert "save_model_artifacts" not in ordinary.model_dump()
    configure_run(ordinary, tmp_path / "ordinary", resumed=False)
    assert len(ordinary.exports) == 1 and ordinary.exports[0].kind == "train_package"
