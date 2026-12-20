"""Run a linear list of ordinary local training scenarios."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any

from nexuml.cli.run_directory import configure_run, local_rank_config, resolve_run_checkpoint
from nexuml.core.config import ResolvedConfig
from nexuml.core.types import ScenarioSpec, TrainingSpec
from nexuml.execution.definitions import LocalExecution

_METADATA = "training-phases.json"


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _save(root: Path, metadata: dict) -> None:
    path = root / _METADATA
    temp = root / f".{_METADATA}.tmp"
    with temp.open("w") as stream:
        json.dump(metadata, stream, indent=2)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp, path)


def _validate(root: Path, scenario: ScenarioSpec) -> list[dict]:
    phases = []
    for index, (name, child) in enumerate(scenario.training_phases.items()):
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", name):
            raise ValueError(f"Unsafe phase name: {name!r}")
        if child.training_phases or not isinstance(child.execution, LocalExecution):
            raise ValueError(f"Phase {name!r} must be nonnested and local")
        if not isinstance(child.training, TrainingSpec) or (
            child.data.source is None and not child.data.datasets
        ):
            raise ValueError(f"Phase {name!r} must use local dataset training")
        if child.run_dir is not None:
            raise ValueError(f"Phase {name!r} must not specify run_dir")
        checkpoint = child.checkpoint
        initial_parent = None
        if not index and checkpoint is not None and checkpoint.source:
            path = Path(checkpoint.source).expanduser().resolve()
            if not path.is_file() or path.is_relative_to(root):
                raise ValueError(
                    f"Phase {name!r} initial checkpoint must be an existing external file"
                )
            initial_parent = {"path": str(path), "sha256": _digest(path)}
        if index and (
            checkpoint is None
            or checkpoint.source is not None
            or not (checkpoint.include or checkpoint.exclude)
            or checkpoint.allow_missing
            or checkpoint.allow_shape_mismatch
            or not checkpoint.require_trainer_checkpoint
        ):
            raise ValueError(
                f"Phase {name!r} requires source-unset strict selected trainer checkpoint loading"
            )
        child_root = root / name
        outputs = set()
        exports = list(child.exports)
        if (child.policy is not None or child.checkpoint_policy is not None) and not any(
            request.kind == "train_package" for request in exports
        ):
            from nexuml.core.types import ExportSpec

            exports.append(ExportSpec())
        for request in exports:
            output = Path(request.output or "exported_model").expanduser()
            if output.is_absolute():
                raise ValueError(f"Phase {name!r} export must be relative to its run directory")
            output = (
                child_root / ("policy" if request.kind == "train_package" else output)
            ).resolve()
            internal = child_root / ".experiments"
            if (
                output == child_root
                or not output.is_relative_to(child_root)
                or output.is_relative_to(internal)
                or any(
                    output.is_relative_to(other) or other.is_relative_to(output)
                    for other in outputs
                )
            ):
                raise ValueError(f"Phase {name!r} has inconsistent export paths")
            outputs.add(output)
        for callback in child.callbacks:
            from lightning.pytorch.callbacks import ModelCheckpoint

            callback_type = callback.resolve()
            if isinstance(callback_type, type) and issubclass(callback_type, ModelCheckpoint):
                directory = callback.kwargs.get("dirpath")
                if not isinstance(directory, (str, Path)) or Path(directory) != Path(
                    ".experiments/checkpoints"
                ):
                    raise ValueError(
                        f"Phase {name!r} checkpoints must use .experiments/checkpoints"
                    )
            for key in ("dirpath", "filepath"):
                if isinstance(value := callback.kwargs.get(key), str):
                    path = Path(value).expanduser()
                    if path.is_absolute() or not (child_root / path).resolve().is_relative_to(
                        child_root
                    ):
                        raise ValueError(f"Phase {name!r} callback path must stay in its run")
        config = ResolvedConfig.from_scenario(child).to_yaml()
        # Ensure every phase can be restored before any training begins.
        ResolvedConfig.from_yaml(config)
        phases.append(
            {
                "name": name,
                "scenario": config,
                "scenario_sha256": hashlib.sha256(config.encode()).hexdigest(),
                "status": "pending",
                **({"initial_parent": initial_parent} if initial_parent else {}),
            }
        )
    if not phases:
        raise ValueError("Training phase plan must not be empty")
    return phases


def run_phases(root: Path, scenario: ScenarioSpec | None, *, watch: int | None = None) -> None:
    """Create or resume a single-owner phase plan and preserve every child run.

    Raises:
        ValueError: If the plan is invalid, lineage changed, or a phase failed.
    """
    from nexuml.cli.main import _print_training_receipt
    from nexuml.execution import run
    from nexuml.training.lightning import load_scenario_from_trainer_checkpoint

    if os.environ.get("LOCAL_RANK") is not None and os.environ.get("WORLD_SIZE", "1") != "1":
        raise ValueError("Launch a local phase plan with nexuml directly to assign one run owner")
    root = root.expanduser().resolve()
    if scenario is not None:
        phases = _validate(root, scenario)
        root.mkdir(parents=True, exist_ok=True)
        if any(root.iterdir()):
            raise ValueError(f"Phase run directory already holds results: {root}")
    elif not (root / _METADATA).is_file():
        raise ValueError(f"No training phase metadata in {root}")

    with (root / ".training-phases.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        metadata: dict[str, Any]
        if scenario is not None:
            if any(path.name != ".training-phases.lock" for path in root.iterdir()):
                raise ValueError(f"Phase run directory already holds results: {root}")
            metadata = {"version": 1, "phases": phases}
            _save(root, metadata)
        else:
            metadata = json.loads((root / _METADATA).read_text())
            if metadata.get("version") != 1:
                raise ValueError("Unsupported training phase metadata")

        phases = metadata["phases"]
        for phase in phases:
            if hashlib.sha256(phase["scenario"].encode()).hexdigest() != phase["scenario_sha256"]:
                raise ValueError(f"Phase {phase['name']!r} resolved scenario changed")
        previous = phases[0].get("initial_parent")
        if previous is not None:
            path = Path(previous["path"])
            if not path.is_file() or _digest(path) != previous["sha256"]:
                raise ValueError("Initial phase checkpoint missing or changed")
        for phase in phases:
            if phase["status"] == "completed":
                output = phase["output"]
                path = Path(output["path"])
                if not path.is_file() or _digest(path) != output["sha256"]:
                    raise ValueError(
                        f"Completed phase {phase['name']!r} checkpoint missing or changed"
                    )
                if phase.get("parent") != previous:
                    raise ValueError(f"Phase {phase['name']!r} parent checkpoint changed")
                if any(not Path(artifact["path"]).is_file() for artifact in phase["artifacts"]):
                    raise ValueError(f"Completed phase {phase['name']!r} export is missing")
                previous = output
            else:
                break

        for phase in phases:
            if phase["status"] == "completed":
                continue
            name = phase["name"]
            if phase.get("parent") is not None and phase["parent"] != previous:
                raise ValueError(f"Phase {name!r} parent checkpoint changed")
            if previous is not None:
                parent_path = Path(previous["path"])
                if not parent_path.is_file() or _digest(parent_path) != previous["sha256"]:
                    raise ValueError(f"Phase {name!r} parent checkpoint missing or changed")
            child_root = root / name
            child = ResolvedConfig.from_yaml(phase["scenario"]).to_scenario()
            if previous is not None:
                assert child.checkpoint is not None
                child.checkpoint.source = previous["path"]
            checkpoint = None
            if phase["status"] == "running":
                try:
                    checkpoint = resolve_run_checkpoint(child_root)
                except (OSError, ValueError) as exc:
                    raise ValueError(
                        f"Phase {name!r} has no usable checkpoint; preserve its artifacts and "
                        "start a new phase lineage in a fresh run directory."
                    ) from exc
                saved = load_scenario_from_trainer_checkpoint(checkpoint, resume_tracking=True)
                if saved.run_dir != str(child_root):
                    raise ValueError(f"Phase {name!r} checkpoint belongs to a different run")
                child.logging = saved.logging
                child.exports = saved.exports
                child.policy_handoff = child.policy_handoff or saved.policy_handoff
            phase["parent"] = previous
            phase["status"] = "running"
            _save(root, metadata)
            configure_run(child, child_root, resumed=checkpoint is not None)
            print(f"Training phase {name}: {child_root}", flush=True)
            with local_rank_config(child):
                result = run(
                    child,
                    trainer_checkpoint=checkpoint,
                    **({"spectator_port": watch} if watch is not None else {}),
                )
            if result.trainer.interrupted:
                raise ValueError(f"Phase {name!r} did not succeed")
            if previous is not None and _digest(Path(previous["path"])) != previous["sha256"]:
                raise ValueError(f"Phase {name!r} parent checkpoint changed during training")
            output_path = resolve_run_checkpoint(child_root).resolve()
            if not output_path.is_relative_to(child_root / ".experiments" / "checkpoints"):
                raise ValueError(f"Phase {name!r} checkpoint is outside its run directory")
            phase["output"] = {"path": str(output_path), "sha256": _digest(output_path)}
            phase["parameters"] = {
                name: "trainable" if parameter.requires_grad else "frozen"
                for name, parameter in result.pipeline.named_parameters()
            }
            phase["artifacts"] = result.artifacts
            runtime = result.lightning_module.hparams["runtime_metadata"]
            if runtime.get("parent_checkpoint"):
                phase["parent_transfer"] = {
                    key: runtime[key]
                    for key in ("parent_checkpoint", "load_report", "stage_inventory")
                }
            phase["status"] = "completed"
            _save(root, metadata)
            previous = phase["output"]
            _print_training_receipt(result)
            print(f"Completed phase {name}: {output_path}", flush=True)
            del result
