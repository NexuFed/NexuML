"""Local training-phase CLI and lineage behavior."""

import json
import subprocess
import sys
from pathlib import Path

from typer.testing import CliRunner

from nexuml.cli.main import app


RECIPE = """
from torch import nn
from nexuml import nn_module
from nexuml.core.types import (CheckpointLoadSpec, DataSpec, ExportSpec, LayerSpec, PipelineSpec,
                               ScenarioSpec, TrainingSpec)
from nexuml_library.data.synthetic import SyntheticDataset
from nexuml_library.layers.loss.regression_loss import RegressionLoss

def child(name):
    return ScenarioSpec(
        name=name,
        data=DataSpec(source=SyntheticDataset(feature_key="observation", feature_shape=(3,),
                                               num_samples=32)),
        pipeline=PipelineSpec(stages={"actor": [
            LayerSpec(component=nn_module(nn.Linear, 3, 3), keys_in=["observation"],
                      keys_out=["command"]),
            LayerSpec(component=RegressionLoss(), keys_in=["command"],
                      keys_out=["loss"], label_key="reconstruction_target"),
        ]}),
        training=TrainingSpec(max_epochs=1, batch_size=8, loss_keys={"loss": 1.0},
                              accelerator="cpu", devices=1, seed=17))

def scenario():
    first, second = child("first"), child("second")
    second.checkpoint = CheckpointLoadSpec(include=["stages.actor.*"], allow_missing=False,
        allow_shape_mismatch=False, require_trainer_checkpoint=True)
    return ScenarioSpec(name="plan", training_phases={"first": first, "second": second})
"""


def _recipe(tmp_path, source=RECIPE):
    path = tmp_path / "recipe.py"
    path.write_text(source)
    return path


def test_real_cli_roundtrip_and_changed_parent(tmp_path):
    import torch

    root = tmp_path / "run"
    runner = CliRunner()
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "nexuml",
            "train",
            "--scenario-file",
            str(_recipe(tmp_path)),
            "--run-dir",
            str(root),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, (result.stdout, result.stderr)
    metadata = json.loads((root / "training-phases.json").read_text())
    first, second = metadata["phases"]
    assert first["status"] == second["status"] == "completed"
    assert second["parent"] == first["output"]
    assert second["parent_transfer"]["parent_checkpoint"]["sha256"] == first["output"]["sha256"]

    manual = tmp_path / "manual.py"
    manual.write_text(
        RECIPE
        + "\n"
        + """
def scenario(phase: str, parent: str = ""):
    spec = child(phase)
    if parent:
        spec.checkpoint = CheckpointLoadSpec(
            source=parent, include=["stages.actor.*"], allow_missing=False,
            allow_shape_mismatch=False, require_trainer_checkpoint=True)
    return spec
"""
    )
    parent = None
    for phase in (first, second):
        manual_root = tmp_path / f"manual-{phase['name']}"
        arguments = [
            "train",
            "--scenario-file",
            str(manual),
            "--run-dir",
            str(manual_root),
            "--param",
            f"phase={phase['name']}",
        ]
        if parent is not None:
            arguments += ["--param", f"parent={parent}"]
        result = runner.invoke(app, arguments)
        assert result.exit_code == 0, (result.output, result.exception)
        parent = manual_root / ".experiments" / "checkpoints" / "last.ckpt"
        manual_checkpoint = torch.load(parent, map_location="cpu", weights_only=False)
        automatic_checkpoint = torch.load(
            phase["output"]["path"], map_location="cpu", weights_only=False
        )
        assert manual_checkpoint["global_step"] == automatic_checkpoint["global_step"]
        torch.testing.assert_close(
            manual_checkpoint["state_dict"], automatic_checkpoint["state_dict"], rtol=0, atol=0
        )

    result = runner.invoke(app, ["train", "--resume", str(root)])
    assert result.exit_code == 0, (result.output, result.exception)
    Path(first["output"]["path"]).write_bytes(b"replaced")
    result = runner.invoke(app, ["train", "--resume", str(root)])
    assert result.exit_code != 0
    assert "missing or changed" in result.output


def test_interrupted_child_resumes_and_preserves_parent(tmp_path, monkeypatch):
    from nexuml import execution
    from nexuml.training.lightning import NexuLightningModule

    original = execution.run
    original_step = NexuLightningModule.training_step
    calls = []
    checkpoints = []
    interrupted = False

    def tracked(scenario, **kwargs):
        calls.append(scenario.name)
        checkpoints.append(kwargs["trainer_checkpoint"])
        return original(scenario, **kwargs)

    def interrupt(module, batch, batch_idx):
        nonlocal interrupted
        if module.scenario.name == "second" and module.current_epoch == 1 and not interrupted:
            interrupted = True
            raise RuntimeError("interrupted")
        return original_step(module, batch, batch_idx)

    monkeypatch.setattr(execution, "run", tracked)
    monkeypatch.setattr(NexuLightningModule, "training_step", interrupt)
    runner = CliRunner()
    root = tmp_path / "run"
    recipe = _recipe(
        tmp_path,
        RECIPE.replace(
            "second.checkpoint =",
            "second.training.max_epochs = 2\n    second.exports = [ExportSpec()]\n"
            "    second.checkpoint =",
        ),
    )
    result = runner.invoke(app, ["train", "--scenario-file", str(recipe), "--run-dir", str(root)])
    assert isinstance(result.exception, RuntimeError), (result.output, result.exception)
    metadata = json.loads((root / "training-phases.json").read_text())
    assert [phase["status"] for phase in metadata["phases"]] == ["completed", "running"]
    parent = metadata["phases"][0]["output"]
    parent_path = Path(parent["path"])
    original_bytes = parent_path.read_bytes()
    replacement = parent_path.with_suffix(".replacement")
    replacement.write_bytes(b"replaced")
    replacement.replace(parent_path)
    result = runner.invoke(app, ["train", "--resume", str(root)])
    assert result.exit_code != 0 and "missing or changed" in result.output
    assert calls == ["first", "second"]
    replacement.write_bytes(original_bytes)
    replacement.replace(parent_path)
    original_policy = root / "second" / "policy"
    original_policy.mkdir()
    (original_policy / "existing").touch()
    result = runner.invoke(app, ["train", "--resume", str(root)])
    assert result.exit_code == 0, (result.output, result.exception)
    assert calls == ["first", "second", "second"]
    assert checkpoints[:2] == [None, None]
    assert checkpoints[2] is not None
    metadata = json.loads((root / "training-phases.json").read_text())
    assert metadata["phases"][0]["output"] == parent
    assert metadata["phases"][1]["parent"] == parent
    package = next(
        Path(entry["path"]).parent
        for entry in metadata["phases"][1]["artifacts"]
        if Path(entry["path"]).name == "metadata.json"
    )
    assert package.name.startswith("policy-resume-")
    assert package.name in result.output.replace("\n", "").replace(" ", "")
    assert (original_policy / "existing").is_file()


def test_invalid_plan_does_not_create_run(tmp_path):
    path = _recipe(tmp_path, RECIPE.replace('"second": second', '"../bad": second'))
    root = tmp_path / "run"
    result = CliRunner().invoke(
        app, ["train", "--scenario-file", str(path), "--run-dir", str(root)]
    )
    assert result.exit_code != 0
    assert "Unsafe phase name" in result.output
    assert not root.exists()


def test_missing_output_stops_before_next_phase(tmp_path, monkeypatch):
    from nexuml import execution

    original = execution.run
    calls = []

    def remove_output(scenario, **kwargs):
        calls.append(scenario.name)
        result = original(scenario, **kwargs)
        directory = Path(scenario.run_dir) / ".experiments" / "checkpoints"
        for path in directory.glob("*.ckpt"):
            path.unlink()
        return result

    monkeypatch.setattr(execution, "run", remove_output)
    root = tmp_path / "run"
    result = CliRunner().invoke(
        app, ["train", "--scenario-file", str(_recipe(tmp_path)), "--run-dir", str(root)]
    )
    assert result.exit_code != 0
    assert calls == ["first"]
    assert not (root / "second").exists()
    result = CliRunner().invoke(app, ["train", "--resume", str(root)])
    assert "no usable checkpoint" in result.output
