"""NexuML CLI — entry point for all pipeline operations."""

from __future__ import annotations

import inspect
import json
import os
import shlex
import signal
import socket
import sys
import warnings
from contextlib import ExitStack, nullcontext
from pathlib import Path
from threading import current_thread, main_thread
from typing import Any, Literal, Optional, cast

import typer
from rich.console import Console
from rich.table import Table

from nexuml.core.components import BenchmarkEnvironmentDefinition, PlaybackViewer

app = typer.Typer(name="nexuml", help="NexuML pipeline framework CLI")
console = Console()
_runtime_warnings_configured = False


def _configure_runtime_warnings() -> None:
    """Apply suppression before command execution, never during help extraction."""
    global _runtime_warnings_configured
    if _runtime_warnings_configured:
        return
    warnings.filterwarnings(
        "ignore",
        message=r"`isinstance\(treespec, LeafSpec\)` is deprecated",
        category=FutureWarning,
    )
    import lightning_utilities.core.rank_zero as rank_zero

    original_rank_zero_info = rank_zero.rank_zero_info

    def filtered_rank_zero_info(*args: Any, **kwargs: Any) -> None:
        if args and isinstance(args[0], str):
            if "litlogger" in args[0] or "litmodels" in args[0]:
                return
        original_rank_zero_info(*args, **kwargs)

    rank_zero.rank_zero_info = filtered_rank_zero_info
    _runtime_warnings_configured = True


def _get_scenario_fn(name: str):
    """Look up a scenario function by name.

    Returns:
        Callable scenario function matching *name*.

    Raises:
        typer.Exit: If no scenario with the given name is registered.
    """
    from nexuml.core.scenario_registry import get_scenario_registry

    registry = get_scenario_registry()
    try:
        return registry.get(name)
    except KeyError as exc:
        available = ", ".join(sorted(registry.list().keys()))
        console.print(f"[red]Unknown scenario '{name}'. Available: {available}[/red]")
        raise typer.Exit(1) from exc


def _load_scenario(
    scenario_name: Optional[str],
    config_path: Optional[Path],
    scenario_file: Optional[Path] = None,
    parameters: Optional[list[str]] = None,
):
    if parameters and scenario_file is None:
        raise typer.BadParameter("--param requires --scenario-file.")
    sources = [bool(scenario_name), bool(config_path), bool(scenario_file)]
    if sum(sources) > 1:
        console.print("[red]Provide only one of scenario name, --config, or --scenario-file[/red]")
        raise typer.Exit(1)
    if scenario_name:
        scenario_fn = _get_scenario_fn(scenario_name)
        return scenario_fn()
    if config_path:
        from nexuml.core.config import ResolvedConfig

        config = ResolvedConfig.load(config_path)
        return config.to_scenario()
    if scenario_file:
        from nexuml.core.scenario_loader import load_scenario_file

        try:
            return load_scenario_file(scenario_file, parameters=parameters or ()).scenario
        except (ValueError, TypeError, OSError) as exc:
            if not parameters:
                raise
            raise typer.BadParameter(f"Invalid scenario file: {exc}") from exc

    console.print("[red]Provide a scenario name, --config path, or --scenario-file path[/red]")
    raise typer.Exit(1)


@app.command(name="resolve", help="Resolve a scenario to YAML config")
def scenario_resolve(
    name: str = typer.Argument(help="Scenario name"),
    output: Optional[Path] = typer.Option(None, "--output", "-o", help="Output YAML path"),
):
    """Resolve a named scenario to a YAML config file."""
    _configure_runtime_warnings()
    from nexuml.core.compiler import compile

    scenario_fn = _get_scenario_fn(name)
    scenario = scenario_fn()

    pipeline = compile(scenario)

    if output is None:
        output = Path(f"configs/{name}.yaml")

    pipeline.resolved_config.save(output)
    console.print(f"[green]Resolved config saved to {output}[/green]")


@app.command(name="build", help="Compile and validate a pipeline from config")
def build(
    config_path: Path = typer.Argument(help="Path to resolved YAML config"),
):
    """Compile and validate a pipeline from a resolved YAML config."""
    _configure_runtime_warnings()
    from nexuml.core.compiler import compile
    from nexuml.core.config import ResolvedConfig

    config = ResolvedConfig.load(config_path)
    scenario = config.to_scenario()

    pipeline = compile(scenario)

    console.print("[green]Pipeline compiled successfully![/green]")
    console.print(f"  Stages: {list(pipeline.stages.keys())}")
    console.print(f"  Loss keys: {pipeline.loss_keys}")
    console.print(f"  Input sizes: {pipeline.input_sizes}")

    if (
        scenario.logging is not None
        and scenario.logging.diagram is not None
        and scenario.logging.diagram.enabled
    ):
        try:
            from nexuml.core.diagram import export_mermaid_diagram
            from nexuml.core.log_paths import resolve_logs_root

            dspec = scenario.logging.diagram
            output_path = resolve_logs_root(dspec.output_dir) / f"{scenario.name}.md"
            export_mermaid_diagram(
                pipeline,
                output_path,
                depth=dspec.depth,
                direction=dspec.direction,
                show_params=dspec.show_params,
                show_shapes=dspec.show_shapes,
                show_metrics=dspec.show_metrics,
            )
            console.print(f"[green]Diagram exported to {output_path}[/green]")
        except Exception as exc:
            console.print(f"[yellow]Warning: diagram export failed: {exc}[/yellow]")


@app.command(name="train", help="Train a pipeline from a scenario or config")
def train_cmd(
    scenario_name: Optional[str] = typer.Argument(None, help="Scenario name"),
    config_path: Optional[Path] = typer.Option(None, "--config", "-c", help="Config YAML path"),
    scenario_file: Optional[Path] = typer.Option(
        None,
        "--scenario-file",
        help="Trusted Python file exposing scenario() -> ScenarioSpec",
    ),
    param: Optional[list[str]] = typer.Option(
        None, "--param", help="Non-secret typed scenario argument NAME=VALUE. Repeatable."
    ),
    run_dir: Optional[Path] = typer.Option(
        None, "--run-dir", help="Name a fresh run directory for checkpoints, logs and policy."
    ),
    fetch_missing: bool = typer.Option(
        False,
        "--fetch-missing",
        help="Fetch approved, pinned prerequisites declared by the recipe.",
    ),
    artifact_dir: Optional[Path] = typer.Option(
        None,
        "--artifact-dir",
        help="Optional directory for scenario-file provenance snapshots",
    ),
    execution_profile: Optional[Path] = typer.Option(
        None,
        "--execution-profile",
        help="Trusted Ray Jobs YAML profile; wraps training execution before -O overrides.",
    ),
    stage: Optional[list[str]] = typer.Option(
        None, "--stage", help="Ray Jobs: include a sibling file relative to --scenario-file."
    ),
    watch: Optional[int] = typer.Option(
        None,
        "--watch",
        min=1,
        max=64535,
        help="Watch live training in Viser at this loopback port.",
    ),
    max_epochs: Optional[int] = typer.Option(None, "--max-epochs", help="Override max epochs"),
    trainer_checkpoint: Optional[Path] = typer.Option(
        None,
        "--trainer-checkpoint",
        help="Optional Lightning Trainer checkpoint to resume from.",
    ),
    resume: Optional[Path] = typer.Option(
        None, "--resume", help="Continue a named local run from its complete trainer checkpoint."
    ),
    override: Optional[list[str]] = typer.Option(
        None,
        "--override",
        "-O",
        help="Override a scenario field: key.path=value. Repeatable.",
    ),
):
    """Train a pipeline from a scenario name or config file.

    Raises:
        typer.BadParameter: If the selected execution backend cannot carry the spectator.
        typer.Exit: If input validation fails or training encounters an error.
    """
    _configure_runtime_warnings()
    from nexuml.cli.run_directory import local_rank_config, local_rank_scenario

    rank_scenario = local_rank_scenario()
    if resume is not None:
        if any(
            (
                scenario_name,
                config_path,
                scenario_file,
                execution_profile,
                run_dir,
                trainer_checkpoint,
                param,
                fetch_missing,
                stage,
            )
        ):
            raise typer.BadParameter("--resume uses a saved local run; supply only its directory.")
        from nexuml.cli.run_directory import resolve_run_checkpoint

        run_dir = resume.expanduser().resolve()
        phase_plan = (run_dir / "training-phases.json").is_file()
        if phase_plan and rank_scenario is None:
            if max_epochs is not None or override or artifact_dir is not None:
                raise typer.BadParameter(
                    "A phase plan resumes its saved scenarios without overrides."
                )
            from nexuml.cli.training_phases import run_phases

            try:
                run_phases(run_dir, None, watch=watch)
            except (OSError, ValueError) as exc:
                raise typer.BadParameter(str(exc)) from exc
            return
        checkpoint_root = run_dir
        if phase_plan and rank_scenario is not None:
            assert rank_scenario.run_dir is not None
            checkpoint_root = Path(rank_scenario.run_dir)
        try:
            trainer_checkpoint = resolve_run_checkpoint(checkpoint_root)
        except (OSError, ValueError) as exc:
            raise typer.BadParameter(str(exc)) from exc
        if os.environ.get("LOCAL_RANK", "0") == "0":
            console.print(f"  Resuming checkpoint: {trainer_checkpoint}", markup=False)

    if rank_scenario is not None:
        from nexuml.execution import run

        run(
            rank_scenario,
            trainer_checkpoint=trainer_checkpoint,
            enable_loggers=False,
            **({"spectator_port": watch} if watch is not None else {}),
        )
        return
    if (param or fetch_missing) and scenario_file is None:
        raise typer.BadParameter("--param and --fetch-missing require --scenario-file.")
    if (
        scenario_file is not None
        and execution_profile is not None
        and (param or run_dir or fetch_missing)
    ):
        if scenario_name or config_path:
            raise typer.BadParameter("Provide exactly one scenario source.")
        if artifact_dir is not None:
            raise typer.BadParameter("Use the worker --run-dir for named-run provenance.")
        from ruamel.yaml.error import YAMLError

        from nexuml.core.types import ScenarioSpec
        from nexuml.execution import load_ray_job_profile, run

        try:
            execution = load_ray_job_profile(execution_profile)
            submission = ScenarioSpec(name=scenario_file.stem, execution=execution)
            job_id = run(
                submission,
                scenario_file=scenario_file,
                stage_files=tuple(stage or ()),
                worker_recipe=scenario_file.name,
                parameters=tuple(param or ()),
                overrides=tuple(override or ()),
                max_epochs=max_epochs,
                fetch_missing=fetch_missing,
                run_dir=run_dir,
                trainer_checkpoint=trainer_checkpoint,
                spectator_port=watch,
            )
        except (OSError, ValueError, YAMLError) as exc:
            raise typer.BadParameter(str(exc)) from exc
        _print_job_submission(job_id, submission, worker_input=trainer_checkpoint)
        return
    scenario = None
    loaded_file = None
    saved = None
    if scenario_name or config_path or scenario_file:
        if sum([bool(scenario_name), bool(config_path), bool(scenario_file)]) > 1:
            console.print(
                "[red]Provide only one of scenario name, --config, or --scenario-file[/red]"
            )
            raise typer.Exit(1)
        if scenario_file:
            try:
                from nexuml.core.scenario_loader import load_scenario_file

                loaded_file = load_scenario_file(
                    scenario_file, parameters=param or (), fetch_missing=fetch_missing
                )
                scenario = loaded_file.scenario
            except Exception as exc:
                console.print(f"[red]Invalid scenario file: {exc}[/red]")
                raise typer.Exit(1) from exc
        else:
            scenario = _load_scenario(scenario_name, config_path)
    elif trainer_checkpoint is None:
        console.print(
            "[red]Provide a scenario/config/scenario-file, --resume or --trainer-checkpoint[/red]"
        )
        raise typer.Exit(1)

    if scenario is not None and scenario.training_phases:
        if scenario_file is None or run_dir is None:
            raise typer.BadParameter("A phase plan requires --scenario-file and --run-dir.")
        if any((execution_profile, trainer_checkpoint, stage, override, max_epochs, artifact_dir)):
            raise typer.BadParameter(
                "A phase plan uses its authored child settings without overrides."
            )
        from nexuml.cli.training_phases import run_phases

        try:
            run_phases(run_dir, scenario, watch=watch)
        except (OSError, ValueError) as exc:
            raise typer.BadParameter(str(exc)) from exc
        return

    if execution_profile is not None:
        if scenario is None:
            console.print("[red]--execution-profile requires a scenario/config/scenario-file[/red]")
            raise typer.Exit(1)
        from ruamel.yaml.error import YAMLError

        from nexuml.execution import load_ray_job_profile

        try:
            scenario.execution = load_ray_job_profile(
                execution_profile, scenario_execution=scenario.execution
            )
        except (OSError, ValueError, YAMLError) as exc:
            console.print(f"[red]Execution profile error: {exc}[/red]")
            raise typer.Exit(1) from exc

    if scenario is None:
        from nexuml.core.types import ReinforcementLearningSpec
        from nexuml.training.lightning import load_scenario_from_trainer_checkpoint

        assert trainer_checkpoint is not None
        saved = load_scenario_from_trainer_checkpoint(trainer_checkpoint, resume_tracking=True)
        scenario = saved.model_copy(deep=True)
        if (
            (override or max_epochs is not None)
            and not scenario.run_dir
            and not isinstance(scenario.training, ReinforcementLearningSpec)
        ):
            console.print("[red]Checkpoint-only overrides require RL training[/red]")
            raise typer.Exit(1)

    if max_epochs is not None:
        from nexuml.core.types import TrainingSpec

        if not isinstance(scenario.training, TrainingSpec):
            console.print("[red]RL uses frames; use --override training.total_frames=...[/red]")
            raise typer.Exit(1)
        scenario.training.max_epochs = max_epochs
        if (
            trainer_checkpoint is None
            and scenario.training.scheduler is not None
            and "max_epochs" in scenario.training.scheduler.kwargs
        ):
            scenario.training.scheduler.kwargs["max_epochs"] = max_epochs

    if override:
        from nexuml.cli.overrides import apply_overrides

        try:
            apply_overrides(scenario, override)
        except (KeyError, ValueError) as exc:
            console.print(f"[red]Override error: {exc}[/red]")
            raise typer.Exit(1) from exc

    from nexuml.execution import run
    from nexuml.execution.definitions import (
        LocalExecution,
        RayClusterExecution,
        RayJobsSDKExecution,
    )

    job_inputs = {}
    if (
        saved is None
        and trainer_checkpoint is not None
        and trainer_checkpoint.is_file()
        and not isinstance(scenario.execution, RayJobsSDKExecution)
    ):
        from nexuml.training.lightning import load_scenario_from_trainer_checkpoint

        saved = load_scenario_from_trainer_checkpoint(
            trainer_checkpoint, fallback=scenario, resume_tracking=True
        )
    run_root = run_dir or scenario.run_dir or (saved.run_dir if saved is not None else None)
    if run_root is not None:
        from dataclasses import replace

        from nexuml.cli.run_directory import configure_run
        from nexuml.core.config import ResolvedConfig

        # Whole-field -O values can still be plain dictionaries at this point.
        scenario = ResolvedConfig.from_scenario(scenario).to_scenario()
        if loaded_file is not None:
            loaded_file = replace(loaded_file, scenario=scenario)
        root = Path(run_root).expanduser()
        if isinstance(scenario.execution, RayJobsSDKExecution):
            if not root.is_absolute():
                raise typer.BadParameter("--run-dir must be an absolute worker path for Ray Jobs.")
            if fetch_missing:
                raise typer.BadParameter(
                    "Stage fetched resources on the Ray worker before training."
                )
            job_inputs["run_dir"] = root
        else:
            if not isinstance(scenario.execution, LocalExecution):
                raise typer.BadParameter(
                    "--run-dir requires local training on the execution worker."
                )
            if (
                os.environ.get("LOCAL_RANK") is not None
                and os.environ.get("WORLD_SIZE", "1") != "1"
            ):
                raise typer.BadParameter(
                    "Launch named local runs with nexuml directly to assign one run owner."
                )
            root = root.resolve()
            if trainer_checkpoint is not None:
                if saved is None or saved.run_dir != str(root):
                    raise typer.BadParameter(
                        f"Checkpoint does not belong to run directory {str(root)!r}."
                    )
                scenario.logging = saved.logging
                scenario.exports = saved.exports
                scenario.policy_handoff = scenario.policy_handoff or saved.policy_handoff
            try:
                configure_run(scenario, root, resumed=trainer_checkpoint is not None)
            except (OSError, ValueError) as exc:
                raise typer.BadParameter(f"Cannot use --run-dir: {exc}") from exc
            if loaded_file is not None and artifact_dir is None and trainer_checkpoint is None:
                artifact_dir = root / ".experiments" / "provenance"
        console.print(f"  Run directory: {root}", markup=False)

    console.print(f"[blue]Training scenario: {scenario.name}[/blue]")
    if scenario.scenario_parameters:
        console.print(f"  Scenario parameters: {scenario.scenario_parameters}", markup=False)

    if (
        scenario is not None
        and scenario.execution.capabilities.get("process_ownership", False)
        and scenario.logging is not None
        and scenario.logging.diagram is not None
        and scenario.logging.diagram.enabled
    ):
        try:
            from nexuml.core.compiler import compile as compile_pipeline
            from nexuml.core.diagram import export_mermaid_diagram
            from nexuml.core.log_paths import resolve_logs_root

            pipeline = compile_pipeline(scenario)
            dspec = scenario.logging.diagram
            output_path = resolve_logs_root(dspec.output_dir) / f"{scenario.name}.md"
            export_mermaid_diagram(
                pipeline,
                output_path,
                depth=dspec.depth,
                direction=dspec.direction,
                show_params=dspec.show_params,
                show_shapes=dspec.show_shapes,
                show_metrics=dspec.show_metrics,
            )
            console.print(f"[green]Diagram exported to {output_path}[/green]")
        except Exception as exc:
            console.print(f"[yellow]Warning: diagram export failed: {exc}[/yellow]")

    if watch is not None and not isinstance(
        scenario.execution, (LocalExecution, RayClusterExecution, RayJobsSDKExecution)
    ):
        raise typer.BadParameter("--watch requires local execution, Ray Jobs SDK, or Ray Train.")

    if isinstance(scenario.execution, RayJobsSDKExecution) and loaded_file is not None:
        job_inputs.update(scenario_file=scenario_file, stage_files=tuple(stage or ()))
    elif stage:
        console.print("[red]--stage requires --scenario-file and Ray Jobs execution[/red]")
        raise typer.Exit(1)

    provenance_captured = False

    def capture_provenance(result):
        nonlocal provenance_captured
        if loaded_file is not None and artifact_dir is not None:
            from nexuml.core.provenance import snapshot_scenario_file_run

            snapshot_scenario_file_run(
                loaded_file,
                artifact_dir,
                command="train",
                command_args={
                    "scenario_file": str(scenario_file),
                    "max_epochs": max_epochs,
                    "trainer_checkpoint": str(trainer_checkpoint) if trainer_checkpoint else None,
                    "execution": scenario.execution.component_name,
                    **({"submission_id": result} if isinstance(result, str) else {}),
                },
            )
        provenance_captured = True

    receipt_printed = False

    def report_completed(result):
        nonlocal receipt_printed
        _print_training_receipt(result)
        receipt_printed = True

    rank_config = (
        local_rank_config(scenario)
        if isinstance(scenario.execution, LocalExecution)
        else nullcontext()
    )
    with rank_config:
        result = run(
            scenario,
            trainer_checkpoint=trainer_checkpoint,
            on_trained=capture_provenance,
            on_completed=report_completed,
            **({"spectator_port": watch} if watch is not None else {}),
            **job_inputs,
        )
    if not provenance_captured:
        capture_provenance(result)

    if isinstance(result, str):
        _print_job_submission(result, scenario, worker_input=trainer_checkpoint)
    elif not receipt_printed:
        _print_training_receipt(result)


def _print_training_receipt(result: Any) -> None:
    """Report fit and artifacts before a native job can exit during shutdown.

    Raises:
        typer.Exit: If a backend reported an unsuccessful run.
    """
    status = result.get("status", "unknown") if isinstance(result, dict) else "succeeded"
    console.print(
        f"Execution finished: {status}"
        if isinstance(result, dict)
        else "[green]Training complete![/green]"
    )
    if isinstance(result, dict):
        console.print_json(data=result)
        if status != "succeeded":
            raise typer.Exit(1)
    elif getattr(result, "test_results", None):
        console.print(f"  Test results: {result.test_results}")
    elif getattr(result, "metrics", None):
        console.print(f"  Metrics: {result.metrics}")
    if getattr(result, "interaction_results", None):
        console.print(f"  RL evaluation: {result.interaction_results}")
    module = getattr(result, "lightning_module", None)
    frames = getattr(module, "frames", None)
    if frames is not None:
        console.print(f"  Physical training frames: {int(frames)}")
    trainer = getattr(result, "trainer", None)
    steps = getattr(trainer, "global_step", None)
    if steps is not None:
        console.print(f"  Optimizer steps: {steps}")
    fit_device = getattr(module, "fit_device", None)
    if fit_device is not None:
        console.print(f"  Fit device observed at start: {fit_device}", markup=False)
    completed_device = getattr(module, "device", None)
    if completed_device is not None:
        console.print(f"  Module device after completion: {completed_device}", markup=False)
    scenario = getattr(module, "scenario", None)
    interaction = getattr(scenario, "interaction", None)
    viewer = getattr(getattr(interaction, "environment", None), "viewer", None)
    training_viewer = frames is not None and "train" in getattr(viewer, "purposes", ())
    if training_viewer:
        console.print("  Configured training viewer: run finished, not stalled training.")
        console.print(
            "  To watch again, play the export in a development scenario with explicit "
            "viewer opt-in and an approved private worker route."
        )
    checkpoints = {
        Path(path)
        for callback in getattr(trainer, "checkpoint_callbacks", [])
        for path in (
            getattr(callback, "last_model_path", ""),
            getattr(callback, "best_model_path", ""),
        )
        if path and Path(path).is_file()
    }
    for checkpoint_path in sorted(checkpoints):
        console.print(f"  Resumable trainer checkpoint: {checkpoint_path}", markup=False)
        command = shlex.join(["nexuml", "train", "--trainer-checkpoint", str(checkpoint_path)])
        console.print(f"  Worker-local resume: {command}", markup=False, soft_wrap=True)
    if checkpoints:
        if root := getattr(scenario, "run_dir", None):
            command = shlex.join(["nexuml", "train", "--resume", root])
            console.print(f"  Named-run resume: {command}", markup=False, soft_wrap=True)
            console.print(
                "  To extend a finished fit, increase the cumulative budget with -O. "
                "Earlier policy exports are kept."
            )
        else:
            console.print(
                "  Resume an interrupted budget. To extend a finished fit, increase the "
                "cumulative budget and set a fresh export path."
            )
    for logger in getattr(trainer, "loggers", ()):
        if identifier := getattr(logger, "run_id", None):
            console.print(f"  MLflow training run: {identifier}", markup=False)
        if log_dir := getattr(logger, "log_dir", None):
            console.print(f"  Logs: {log_dir}", markup=False)
    if logging := getattr(scenario, "logging", None):
        if logging.mlflow and logging.mlflow.tracking_uri.startswith("sqlite:"):
            console.print(f"  MLflow store: {logging.mlflow.tracking_uri}", markup=False)
    packages = {
        Path(artifact["path"]).parent
        for artifact in getattr(result, "artifacts", [])
        if artifact["kind"] == "train_package" and Path(artifact["path"]).name == "metadata.json"
    }
    for package in sorted(packages):
        console.print(f"  Complete inference package: {package}")
        device_args = ["--device", fit_device or "cpu"]
        evaluate = ["nexuml", "evaluate", str(package), *device_args]
        if (root := getattr(scenario, "run_dir", None)) and (
            handoff := getattr(scenario, "policy_handoff", None)
        ):
            if getattr(handoff, "evaluation_scenario", None) is not None:
                play = ["nexuml", "play", str(package), "--viewer", "viser", "--real-time"]
                score = ["nexuml", "evaluate", str(package)]
                console.print(
                    f"  Worker-local playback: {shlex.join(play)}", markup=False, soft_wrap=True
                )
                console.print(
                    f"  Worker-local evaluation: {shlex.join(score)}", markup=False, soft_wrap=True
                )
                if len(handoff.tasks) > 1:
                    score.extend(["--param", "tasks=all"])
                    console.print(
                        f"  Evaluate all tasks: {shlex.join(score)}", markup=False, soft_wrap=True
                    )
                continue
            selection = ["--scenario-file", handoff.evaluation_file]
            for name, value in handoff.parameters.items():
                selection.extend(["--param", f"{name}={value}"])
            play = [
                "nexuml",
                "play",
                str(package),
                *selection,
                *device_args,
                "--episodes",
                "3",
                "--viewer",
                "viser",
                "--real-time",
            ]
            if handoff.playback_seed is not None:
                play.extend(["--seed", str(handoff.playback_seed)])
            evaluate.extend([*selection, "--run-dir", root])
            console.print(
                f"  Worker-local playback: {shlex.join(play)}", markup=False, soft_wrap=True
            )
            console.print(
                f"  Worker-local evaluation: {shlex.join(evaluate)}", markup=False, soft_wrap=True
            )
            continue
        if interaction is not None and getattr(scenario, "policy", None) is not None:
            playback = interaction.environment
            try:
                playback.validate_playback("headless")
            except ValueError:
                console.print("  Playback needs a compatible development scenario.")
            else:
                command = shlex.join(
                    ["nexuml", "play", str(package), *device_args, "--steps", "120"]
                )
                console.print(f"  Worker-local playback: {command}", markup=False, soft_wrap=True)
                console.print("  For Viser, use the matching play-enabled development scenario.")
            evaluation = getattr(scenario, "policy_evaluation", None)
            if evaluation is None or evaluation.episodes <= 0:
                console.print(
                    "  Independent scoring requires the matching evaluation scenario with a "
                    "positive episode budget."
                )
                evaluate.extend(["--scenario-file", "PATH_TO_EVALUATION_SCENARIO.py"])
                console.print(f"  Evaluation template: {shlex.join(evaluate)}", markup=False)
                continue
        console.print(
            f"  Worker-local evaluation: {shlex.join(evaluate)}", markup=False, soft_wrap=True
        )
    if checkpoints or packages:
        console.print(
            "  These are worker-local commands. From the submitter, select a trusted "
            "ray-jobs-sdk config; worker inputs are not uploaded automatically."
        )
    _print_worker_identity("train")


def _checkpoint_policy_package(checkpoint: Path, artifacts: ExitStack) -> Path:
    from tempfile import TemporaryDirectory

    from nexuml.cli.run_directory import verify_explicit_checkpoint
    from nexuml.core.export import export_package
    from nexuml.execution.artifacts import export_adapted_policy
    from nexuml.training.lightning import (
        create_runtime_artifacts_from_trainer_checkpoint,
        load_scenario_from_trainer_checkpoint,
    )

    verify_explicit_checkpoint(checkpoint)
    directory = artifacts.enter_context(TemporaryDirectory(prefix="nexuml-policy-"))
    saved = load_scenario_from_trainer_checkpoint(checkpoint)
    if saved.checkpoint_policy is not None:
        return export_adapted_policy(
            saved.checkpoint_policy, checkpoint, Path(directory), checkpoint=checkpoint
        )
    runtime = create_runtime_artifacts_from_trainer_checkpoint(checkpoint, require_policy=True)
    assert runtime.policy is not None
    return export_package(runtime.policy, Path(directory), checkpoint_path=checkpoint)


@app.command(name="play", help="Run a fixed policy in a simulation without training or scoring")
def play_cmd(
    model_package: Optional[Path] = typer.Argument(None, help="Trusted complete policy package."),
    trainer_checkpoint: Optional[Path] = typer.Option(None, "--trainer-checkpoint"),
    config_path: Optional[Path] = typer.Option(None, "--config", "-c"),
    scenario_file: Optional[Path] = typer.Option(None, "--scenario-file"),
    param: Optional[list[str]] = typer.Option(
        None, "--param", help="Non-secret typed scenario argument NAME=VALUE. Repeatable."
    ),
    execution_profile: Optional[Path] = typer.Option(
        None, "--execution-profile", help="Trusted Ray Jobs profile for an explicit scenario."
    ),
    device: Optional[str] = typer.Option(None, "--device"),
    viewer: Optional[PlaybackViewer] = typer.Option(
        None, "--viewer", help="Override the trusted scenario's viewer (default: headless)."
    ),
    num_envs: int = typer.Option(1, "--num-envs", min=1),
    steps: Optional[int] = typer.Option(None, "--steps", min=1, help="Native control ticks."),
    episodes: Optional[int] = typer.Option(None, "--episodes", min=1),
    seed: Optional[int] = typer.Option(None, "--seed", min=0),
    stochastic: bool = typer.Option(False, "--stochastic"),
    real_time: bool = typer.Option(False, "--real-time"),
    record: Optional[Path] = typer.Option(None, "--record", help="New media output directory."),
    record_frames: Optional[int] = typer.Option(None, "--record-frames", min=1),
    record_format: Literal["gif", "mp4", "both"] = typer.Option("gif", "--record-format"),
):
    """Play locally or submit to a trusted worker without replacing packaged weights.

    Raises:
        typer.BadParameter: If the source, viewer or supplied environment is unsupported.
        typer.Exit: If loading or playback fails.
        ValueError: If no playable interaction environment is supplied.
    """
    from nexuml.execution.definitions import LocalExecution, RayJobsSDKExecution

    if (model_package is None) == (trainer_checkpoint is None):
        raise typer.BadParameter("Provide exactly one MODEL_PACKAGE or --trainer-checkpoint.")
    if (record is None) != (record_frames is None):
        raise typer.BadParameter("Use --record and a finite --record-frames limit together.")
    supplied = (
        _load_scenario(None, config_path, scenario_file, param)
        if config_path is not None or scenario_file is not None
        else None
    )
    # Artifacts supply weights and task semantics, not permission to open a viewer.
    viewer = viewer or (supplied.playback_viewer if supplied is not None else "headless")
    if execution_profile is not None:
        from ruamel.yaml.error import YAMLError

        from nexuml.execution import load_ray_job_profile

        if supplied is None:
            raise typer.BadParameter("--execution-profile requires --config or --scenario-file.")
        try:
            supplied.execution = load_ray_job_profile(execution_profile)
        except (OSError, ValueError, YAMLError) as error:
            raise typer.BadParameter(f"Invalid Ray Jobs profile: {error}") from error
    if supplied is not None and isinstance(supplied.execution, RayJobsSDKExecution):
        from nexuml.execution.ray_job import submit_ray_job

        try:
            job_id = submit_ray_job(
                supplied,
                operation="play",
                model_package=model_package,
                trainer_checkpoint=trainer_checkpoint,
                device=device or "cpu",
                playback={
                    "viewer": viewer,
                    "num_envs": num_envs,
                    "steps": steps,
                    "episodes": episodes,
                    "seed": seed,
                    "stochastic": stochastic,
                    "real_time": real_time,
                    "record": record,
                    "record_frames": record_frames,
                    "record_format": record_format,
                },
            )
        except (ValueError, RuntimeError, OSError, ImportError) as error:
            console.print(f"Playback submission failed: {error}", markup=False)
            raise typer.Exit(1) from error
        _print_job_submission(
            job_id, supplied, operation="play", worker_input=model_package or trainer_checkpoint
        )
        if record is not None:
            console.print(f"  Worker recording output (not yet produced): {record}", markup=False)
        return
    if supplied is not None and not isinstance(supplied.execution, LocalExecution):
        raise typer.BadParameter("Playback accepts local or Ray Jobs SDK execution only.")

    from nexuml.core.export import (
        PACKAGE_FILENAME,
        _restore_packaged_policy,
        load_inference_package,
    )
    from nexuml.interaction.playback import play_policy

    with ExitStack() as job, ExitStack() as artifacts:
        if current_thread() is main_thread():

            def cancel(signum, _frame):
                raise SystemExit(128 + signum)

            previous = signal.signal(signal.SIGTERM, cancel)
            job.callback(signal.signal, signal.SIGTERM, previous)
        try:
            _print_worker_identity("play")
            if trainer_checkpoint is not None:
                model_package = _checkpoint_policy_package(trainer_checkpoint, artifacts)
            assert model_package is not None
            model, config, metadata = load_inference_package(model_package)
            policy = _restore_packaged_policy(model, metadata)
            if supplied is None:
                from nexuml.cli.policy_handoff import resolve_handoff

                supplied, handoff = resolve_handoff(metadata, param)
                if supplied is not None and handoff is not None:
                    from hashlib import file_digest

                    device = device or handoff.device
                    seed = handoff.playback_seed if seed is None else seed
                    if episodes is None and steps is None:
                        episodes = 3
                    artifact = (
                        model_package / PACKAGE_FILENAME
                        if model_package.is_dir()
                        else model_package
                    )
                    with artifact.open("rb") as stream:
                        digest = file_digest(stream, "sha256").hexdigest()
                    console.print(
                        f"  Playback package: {artifact} (SHA-256 {digest})", markup=False
                    )
            scenario = supplied if supplied is not None else config.to_scenario()
            if scenario.interaction is None:
                raise ValueError("Playback requires a playable interaction environment")
            # Training and benchmark viewer settings are not playback overrides.
            definition = scenario.interaction.environment
            definition.validate_playback(viewer)
            video = media_sink = None
            if record is not None and record_frames is not None:
                from hashlib import file_digest

                from nexuml.core.serialization import lower_component
                from nexuml.core.types import PolicyVideoSpec
                from nexuml.interaction.media import write_playback_media
                from nexuml.tracking.logger import _evaluation_mp4_info, _evaluation_pillow

                if record.exists() or not record.parent.is_dir():
                    raise ValueError(
                        "Playback recording requires a new directory with an existing parent"
                    )
                _evaluation_pillow()
                if record_format != "gif":
                    _evaluation_mp4_info()
                video = PolicyVideoSpec(
                    enabled=True, max_frames=record_frames, format=record_format
                )
                source = (
                    model_package / PACKAGE_FILENAME if model_package.is_dir() else model_package
                )
                with (trainer_checkpoint or source).open("rb") as stream:
                    source_sha256 = file_digest(stream, "sha256").hexdigest()

                def publish(frames, capture):
                    write_playback_media(
                        record,
                        frames,
                        {
                            **capture,
                            "source_artifact": "checkpoint" if trainer_checkpoint else "policy",
                            "source_sha256": source_sha256,
                            "environment": lower_component(definition),
                        },
                        video,
                    )

                media_sink = publish
            policy.to(device or "cpu")
            job.enter_context(definition.job_scope())
            result = play_policy(
                policy,
                definition,
                num_envs=num_envs,
                steps=steps,
                episodes=episodes,
                seed=seed,
                viewer=viewer,
                deterministic=not stochastic,
                real_time=real_time,
                video=video,
                media_sink=media_sink,
            )
            console.print(
                f"Playback complete: {result.steps} steps, {result.transitions} transitions, "
                f"{result.completed_episodes} episodes ({result.reason}).",
                markup=False,
            )
            if result.interventions:
                console.print("Playback interventions: " + json.dumps(result.interventions))
        except (ValueError, RuntimeError, OSError, ImportError) as error:
            console.print(f"Playback failed: {error}", markup=False)
            raise typer.Exit(1) from error


@app.command(
    name="evaluate", help="Evaluate a trusted package or policy checkpoint without training"
)
def evaluate_cmd(
    model_package: Optional[Path] = typer.Argument(
        None, help="Trusted model or complete policy package directory or file"
    ),
    trainer_checkpoint: Optional[Path] = typer.Option(
        None, "--trainer-checkpoint", help="Trusted policy trainer checkpoint instead of a package."
    ),
    config_path: Optional[Path] = typer.Option(
        None, "--config", "-c", help="Execution and evaluation inputs; never replacement weights."
    ),
    scenario_file: Optional[Path] = typer.Option(
        None,
        "--scenario-file",
        help="Trusted scenario() file supplying evaluation inputs/reporting, not model weights.",
    ),
    param: Optional[list[str]] = typer.Option(
        None, "--param", help="Non-secret typed scenario argument NAME=VALUE. Repeatable."
    ),
    run_dir: Optional[Path] = typer.Option(
        None, "--run-dir", help="Route evaluation logs into an existing named training run."
    ),
    device: Optional[str] = typer.Option(
        None,
        "--device",
        help="Explicit evaluation device; defaults to CPU.",
    ),
    watch: Optional[int] = typer.Option(
        None, "--watch", min=1, max=64535, help="Watch live policy evaluation on loopback."
    ),
    override: Optional[list[str]] = typer.Option(
        None,
        "--override",
        "-O",
        help="Override data/evaluation/logging or policy replay settings: key.path=value.",
    ),
):
    """Select execution before reading any worker-owned weights.

    Raises:
        typer.BadParameter: If the weight input is missing or ambiguous.
    """
    if (model_package is None) == (trainer_checkpoint is None):
        raise typer.BadParameter("Provide exactly one MODEL_PACKAGE or --trainer-checkpoint.")

    from nexuml.core.types import ScenarioSpec
    from nexuml.execution import run

    explicit = config_path is not None or scenario_file is not None
    if not explicit and param and "tasks=all" in param:
        if model_package is None:
            raise typer.BadParameter("Export the checkpoint before evaluating all tasks.")
        if watch is not None:
            raise typer.BadParameter("Use play for paced viewing of one task at a time.")
        _evaluate_catalog(model_package, param, run_dir=run_dir, device=device, override=override)
        return
    supplied = _load_scenario(None, config_path, scenario_file, param) if explicit else None
    selected = supplied if supplied is not None else ScenarioSpec(name="package-evaluation")
    if run_dir is not None and supplied is not None:
        from nexuml.cli.run_directory import run_logging
        from nexuml.execution.definitions import LocalExecution

        root = run_dir.expanduser()
        if isinstance(selected.execution, LocalExecution):
            if not (root / ".experiments").is_dir():
                raise typer.BadParameter(f"Named run not found: {root.resolve()}")
            root = root.resolve()
        elif not root.is_absolute():
            raise typer.BadParameter("--run-dir must be an absolute worker path.")
        selected.logging = run_logging(selected.logging, root)
    result = run(
        selected,
        operation="evaluate",
        model_package=model_package,
        trainer_checkpoint=trainer_checkpoint,
        device=device,
        overrides=tuple(override or ()),
        evaluation_inputs=supplied is not None,
        evaluation_scenario_file=scenario_file,
        **({"handoff_parameters": param} if param and not explicit else {}),
        **({"handoff_run_dir": run_dir} if run_dir is not None and not explicit else {}),
        **({"spectator_port": watch} if watch is not None else {}),
    )
    if isinstance(result, str):
        _print_job_submission(
            result, selected, operation="evaluate", worker_input=model_package or trainer_checkpoint
        )


def _evaluate_catalog(model_package, param, *, run_dir, device, override):
    import subprocess

    from nexuml.core.export import load_inference_package
    from nexuml.core.types import PolicyHandoffSpec

    try:
        loaded = load_inference_package(model_package)
        metadata = loaded[2]
        del loaded
        handoff = PolicyHandoffSpec.model_validate(metadata.get("policy_handoff"))
        if not handoff.evaluation_scenario or not handoff.tasks:
            raise ValueError("This package does not declare an installed task catalog.")
    except (OSError, ValueError) as error:
        raise typer.BadParameter(f"Cannot evaluate all tasks: {error}") from error
    remaining = [value for value in param if value != "tasks=all"]
    if any(value.startswith(("task=", "tasks=")) for value in remaining):
        raise typer.BadParameter("Choose either --param tasks=all or a single task.")
    args = [sys.executable, "-m", "nexuml", "evaluate", str(model_package)]
    for flag, values in (
        ("--param", remaining),
        ("-O", override or ()),
        ("--run-dir", (str(run_dir),) if run_dir else ()),
        ("--device", (device,) if device else ()),
    ):
        for value in values:
            args.extend((flag, value))
    failures = []
    for task in handoff.tasks:
        console.print(f"Evaluating task: {task}", markup=False)
        code = subprocess.run([*args, "--param", f"task={task}"], check=False).returncode
        if code:
            failures.append(f"{task} (exit {code})")
            console.print(f"Evaluation stopped for {failures[-1]}", markup=False)
    if failures:
        console.print(f"Evaluation incomplete for: {', '.join(failures)}", markup=False)
        raise typer.Exit(1)


def _print_job_submission(
    job_id: str,
    scenario: Any,
    *,
    operation: Literal["train", "evaluate", "export", "play"] = "train",
    worker_input: Path | None = None,
    output: Path | None = None,
) -> None:
    """Report asynchronous submission without implying remote completion."""
    console.print(f"[green]Ray job submitted: {job_id}[/green]")
    execution = scenario.execution
    memory = getattr(execution, "entrypoint_memory", None)
    console.print(
        f"  Scenario: {scenario.name}; backend: {execution.component_name}; operation: {operation}",
        markup=False,
    )
    console.print(
        "  Requested resources (logical): "
        f"GPUs={getattr(execution, 'entrypoint_num_gpus', 'unknown')}; "
        f"CPUs={getattr(execution, 'entrypoint_num_cpus', 'unknown')}; "
        f"RAM bytes={memory if memory is not None else 'unspecified'}",
        markup=False,
    )
    console.print(
        f"  Requested resource tags: {getattr(execution, 'entrypoint_resources', {})}",
        markup=False,
    )
    if operation == "train":
        training = scenario.training
        console.print(f"  Requested training device: {training.accelerator}", markup=False)
        frames = getattr(training, "total_frames", None)
        if frames is not None:
            console.print(f"  Configured physical frame budget: {frames}", markup=False)
        else:
            console.print(f"  Configured epoch budget: {training.max_epochs}", markup=False)
    if worker_input is not None:
        console.print(f"  Worker {operation} input: {worker_input}", markup=False)
        if operation == "train":
            console.print("  Resume keeps the checkpoint's saved semantics and output paths.")
    if output is not None:
        console.print(
            f"  Requested worker export output (not yet produced): {output}", markup=False
        )
    console.print("  Worker allocation/device and progress: unknown until observed in job logs.")
    console.print("Submission only; use Ray Jobs status/logs to monitor remote execution.")


def _print_worker_identity(operation: Literal["train", "evaluate", "export", "play"]) -> None:
    """Read only Ray's declared submission identity; never initialize a Ray client."""
    raw = os.environ.get("RAY_JOB_CONFIG_JSON_ENV_VAR")
    if not raw:
        return
    job_id = None
    try:
        config = json.loads(raw)
    except json.JSONDecodeError:
        config = None
    if isinstance(config, dict) and isinstance(config.get("metadata"), dict):
        value = config["metadata"].get("job_submission_id")
        if isinstance(value, str) and value.strip():
            job_id = value
    console.print(
        f"  Ray submission ID: {job_id if job_id is not None else 'unavailable'}", markup=False
    )
    console.print(
        f"  Worker operation: {operation}; host: {socket.gethostname()}; PID: {os.getpid()}",
        markup=False,
    )


def _evaluate_local(
    model_package: Path | None,
    *,
    spectator_port: int | None = None,
    trainer_checkpoint: Path | None = None,
    supplied: Any = None,
    scenario_file: Optional[Path] = None,
    device: Optional[str] = None,
    override: Optional[list[str]] = None,
    handoff_parameters: list[str] | None = None,
    handoff_run_dir: Path | None = None,
):
    """Evaluate packaged models on test data or policies in fresh environments.

    Raises:
        ValueError: Invalid packages/overrides are diagnosed and converted to a CLI exit.
        typer.Exit: If loading, overrides, evaluation, logging, or finalization fails.
        SystemExit: Preserves signal-derived cancellation status after failed-job cleanup.
    """
    from nexuml.cli.overrides import apply_overrides
    from nexuml.core.config import ResolvedConfig
    from nexuml.core.export import (
        PACKAGE_FILENAME,
        _restore_packaged_policy,
        load_inference_package,
    )
    from nexuml.core.serialization import lower_model, restore_model_data
    from nexuml.core.types import ScenarioSpec
    from nexuml.tracking.logger import (
        create_loggers,
        log_artifact,
        log_text_artifact,
        mlflow_run_id,
    )
    from nexuml.evaluation.policy import evaluate_policy, resolve_policy_evaluation

    # Kit can exit the process when its job scope closes. Remove the temporary
    # checkpoint export after logging but before Kit shutdown.
    with ExitStack() as job, ExitStack() as artifacts:
        loggers = []
        failed = False
        try:
            if (model_package is None) == (trainer_checkpoint is None):
                raise ValueError("Provide exactly one MODEL_PACKAGE or --trainer-checkpoint.")
            if trainer_checkpoint is not None:
                model_package = _checkpoint_policy_package(trainer_checkpoint, artifacts)
            assert model_package is not None
            model, config, metadata = load_inference_package(model_package)
            is_policy = metadata.get("artifact_kind") == "policy"
            handoff = None
            if supplied is None and (is_policy or handoff_parameters or handoff_run_dir):
                from nexuml.cli.policy_handoff import package_run_root, resolve_handoff
                from nexuml.cli.run_directory import run_logging

                supplied, handoff = resolve_handoff(metadata, handoff_parameters)
                if supplied is not None and handoff is not None:
                    device = device or handoff.device
                    root = handoff_run_dir or package_run_root(model_package)
                    if root is not None:
                        root = root.expanduser().resolve()
                        if not (root / ".experiments").is_dir():
                            raise ValueError(f"Named run not found: {root}")
                        supplied.logging = run_logging(supplied.logging, root)
                elif handoff_run_dir is not None:
                    raise ValueError(
                        "--run-dir requires an explicit or installed evaluation scenario."
                    )
            elif is_policy and metadata.get("policy_handoff") is not None:
                from nexuml.core.types import PolicyHandoffSpec

                handoff = PolicyHandoffSpec.model_validate(metadata["policy_handoff"])
            if spectator_port is not None and not is_policy:
                raise ValueError("--watch requires policy evaluation")
            scenario = config.to_scenario()
            if supplied is not None:
                scenario.logging = supplied.logging
                if is_policy:
                    if scenario.interaction is None or supplied.interaction is None:
                        raise ValueError("Policy evaluation scenario file requires an environment")
                    scenario.interaction = scenario.interaction.model_copy(
                        update={
                            "evaluation_environment": supplied.interaction.evaluation_environment
                            or supplied.interaction.environment
                        }
                    )
                    if supplied.policy_evaluation is not None:
                        scenario.policy_evaluation = supplied.policy_evaluation
                else:
                    scenario.data = supplied.data
                    scenario.evaluation = supplied.evaluation
            if is_policy:
                policy = _restore_packaged_policy(model, metadata)
                if scenario.interaction is None or scenario.policy is None:
                    raise ValueError(
                        "policy package requires an embedded RL scenario or an offline scenario "
                        "with "
                        "interaction, policy and policy_evaluation configuration"
                    )
                allowed = ("policy_evaluation", "logging", "interaction.evaluation_environment")
                operation = "replay"
            else:
                if metadata.get("artifact_kind") not in (None, "pipeline") or not all(
                    callable(getattr(model, name, None))
                    for name in ("forward", "iter_layers", "parameters")
                ):
                    raise ValueError(
                        "evaluate requires a complete exported policy package or model pipeline"
                    )
                allowed = ("data", "evaluation", "logging")
                operation = "model evaluation"
            for item in override or []:
                key, separator, _ = item.partition("=")
                if separator and not any(
                    key == prefix or key.startswith(f"{prefix}.") for prefix in allowed
                ):
                    raise ValueError(
                        f"Override {key!r} is not supported for {operation}: "
                        f"only {', '.join(allowed)} may change; "
                        "the packaged policy/pipeline cannot be replaced"
                    )
            apply_overrides(scenario, override or [])
            # Assignment does not validate specs; serialization also restores whole-dict overrides.
            scenario = ScenarioSpec.model_validate(
                restore_model_data(lower_model(scenario), ScenarioSpec)
            )
            if is_policy:
                definition, evaluation, _ = resolve_policy_evaluation(scenario)
                if evaluation.episodes == 0:
                    console.print(
                        "[yellow]Evaluation skipped: zero episodes configured. "
                        "Supply the matching --scenario-file or a config with a positive "
                        "policy_evaluation.episodes budget.[/yellow]"
                    )
                    raise SystemExit(2)
                job.enter_context(definition.job_scope())
                if device is not None:
                    policy.to(device)
            source_frames = metadata.get("training_frames")
            if type(source_frames) is not int or source_frames < 0:
                source_frames = None
            frame_step = source_frames if source_frames is not None else 0
            provenance = {
                "source_package": str(model_package.resolve())
                if trainer_checkpoint is None
                else None,
                "source_config_hash": metadata.get("config_hash"),
                "source_training_frames": source_frames,
                "source_policy_files_sha256": metadata.get("policy_files_sha256"),
                "source_checkpoint": metadata.get("checkpoint"),
                "interaction_contract_hash": metadata.get("interaction_contract_hash"),
                "resolved_config": lower_model(scenario),
            }
            if scenario_file is not None:
                provenance["evaluation_scenario_file"] = str(scenario_file.resolve())
            if supplied is not None and supplied.scenario_parameters:
                provenance["evaluation_scenario_parameters"] = supplied.scenario_parameters
                task = supplied.scenario_parameters.get("task")
                if handoff is not None and handoff.training_tasks and task in handoff.tasks:
                    selected = task in handoff.training_tasks
                    provenance["task_selected_for_training"] = selected
                    console.print(f"  Task selected for training: {selected}", markup=False)
            logging_spec = scenario.logging
            if is_policy:
                from hashlib import file_digest

                artifact = (
                    model_package / PACKAGE_FILENAME if model_package.is_dir() else model_package
                )
                if artifact.is_file():
                    with artifact.open("rb") as stream:
                        provenance["source_package_sha256"] = file_digest(
                            stream, "sha256"
                        ).hexdigest()
                run_id = metadata.get("source_mlflow_run_id")
                if isinstance(run_id, str) and run_id:
                    provenance["source_mlflow_run_id"] = run_id
                if logging_spec is not None and (mlflow := logging_spec.mlflow) is not None:
                    checkpoint = metadata.get("checkpoint")
                    source_tags = {
                        "nexuml.source_training_run_id": provenance.get("source_mlflow_run_id"),
                        "nexuml.source_package_sha256": provenance.get("source_package_sha256"),
                        "nexuml.source_checkpoint_sha256": (
                            checkpoint.get("sha256") if isinstance(checkpoint, dict) else None
                        ),
                    }
                    tags = {key: value for key, value in source_tags.items() if value is not None}
                    if tags:
                        logging_spec = logging_spec.model_copy(
                            update={
                                "mlflow": mlflow.model_copy(
                                    update={"tags": {**mlflow.tags, **tags}}
                                )
                            }
                        )
            evaluation_name = supplied.name if supplied is not None else scenario.name
            loggers = create_loggers(logging_spec, run_name=f"{evaluation_name}-evaluation")
            media_sink = None
            if is_policy and evaluation.video.enabled:
                from nexuml.tracking.logger import log_evaluation_media, preflight_evaluation_media

                video = evaluation.video
                preflight_evaluation_media(loggers, video)

                def media_sink(frames, metadata):
                    log_evaluation_media(loggers, frames, metadata, video, step=frame_step)

            if loggers:
                log_text_artifact(loggers, json.dumps(provenance, indent=2), "source_package.json")
                log_text_artifact(
                    loggers, ResolvedConfig.from_scenario(scenario).to_yaml(), "config.yaml"
                )
            if is_policy:
                artifact_sink = None
                if loggers and isinstance(definition, BenchmarkEnvironmentDefinition):

                    def artifact_sink(path, destination):
                        log_artifact(loggers, path, artifact_path=destination)

                episode_report_sink = None
                if loggers:

                    def episode_report_sink(report):
                        log_text_artifact(
                            loggers, json.dumps(report, allow_nan=False), "evaluation-episodes.json"
                        )

                metrics = evaluate_policy(
                    policy,
                    scenario,
                    media_sink=media_sink,
                    episode_report_sink=episode_report_sink,
                    frame_step=frame_step,
                    provenance=provenance,
                    spectator_port=spectator_port,
                    **({"artifact_sink": artifact_sink} if artifact_sink is not None else {}),
                )
                if not metrics or metrics.get("eval/rl/episodes") == 0:
                    raise ValueError("Policy evaluation returned no completed episodes")
            else:
                from nexuml.evaluation.dataset import evaluate_model
                from nexuml.core.pipeline import CompiledPipeline

                metrics = evaluate_model(
                    cast(CompiledPipeline, model), scenario, device=device, loggers=loggers
                )
                # Trainer.test logs and finalizes on success; CLI retains failure cleanup.
                loggers = []
            for logger in loggers:
                logger.log_metrics(metrics, step=frame_step)
        except SystemExit:
            failed = True
            raise
        except (Exception, KeyboardInterrupt) as exc:
            failed = True
            console.print(f"[red]Evaluation failed: {str(exc) or 'cancelled'}[/red]")
            raise typer.Exit(1) from exc
        finally:
            failed = failed or sys.exception() is not None
            finalization_error = None
            for logger in loggers:
                try:
                    logger.finalize("failed" if failed else "success")
                except (Exception, KeyboardInterrupt) as exc:
                    finalization_error = exc
                    console.print(f"[red]Evaluation logger finalization failed: {exc}[/red]")
            if finalization_error is not None and not failed:
                raise typer.Exit(1) from finalization_error

        console.print("[green]Evaluation complete![/green]")
        label = (
            f"Policy evaluation (frame step {frame_step})"
            if is_policy
            else "Model evaluation (test split)"
        )
        console.print(f"  {label}: {metrics}")
        if is_policy:
            console.print(
                f"  Evaluation scenario: {evaluation_name}; environment: "
                f"{definition.component_name}",
                markup=False,
            )
            _print_policy_evaluation_summary(metrics, evaluation, source_frames)
            if evaluation_run_id := mlflow_run_id(loggers):
                console.print(
                    f"  MLflow evaluation run: {evaluation_run_id}; "
                    "episode report: evaluation-episodes.json",
                    markup=False,
                )
        _print_worker_identity("evaluate")


def _print_policy_evaluation_summary(metrics: dict, evaluation: Any, source_frames: int | None):
    episodes = metrics.get("eval/rl/episodes", 0)
    console.print(
        f"  Episodes: {episodes:g}/{evaluation.episodes}; source physical frames: "
        f"{source_frames if source_frames is not None else 'unavailable'}"
    )
    console.print(
        f"  Evaluation episode return (not training reward): "
        f"{metrics.get('eval/rl/return_mean', 'unavailable')}"
    )
    console.print(
        f"  Measured task successes: {metrics.get('eval/rl/task_successes', 'unavailable')}"
        f"/{episodes:g}; rate: {metrics.get('eval/rl/task_success_rate', 'unavailable')}"
    )
    console.print(
        f"  Native truncations (not necessarily timeouts): "
        f"{metrics.get('eval/rl/native_truncated', 'unavailable')}; evaluator horizon limits: "
        f"{metrics.get('eval/rl/evaluation_horizon_limits', 'unavailable')}"
    )
    console.print(
        f"  Action violations: {metrics.get('eval/rl/action_violations', 'unavailable')}; "
        "action rejections: unavailable (not inferred from violations)"
    )
    for key, value in metrics.items():
        if key.startswith("eval/rl/") and key.count("/") == 4 and key.endswith("/return_mean"):
            group_agent = key.removeprefix("eval/rl/").removesuffix("/return_mean")
            console.print(f"  Group/agent {group_agent}: {value}")
    if evaluation.video.enabled:
        console.print(
            f"  Recording: first episode only; capture cap {evaluation.video.max_frames} "
            "frames does not limit the metric episode budget"
        )


@app.command(name="collect", help="Record episodes with a trusted recipe and export a dataset")
def collect_cmd(
    scenario_file: Path = typer.Option(..., "--scenario-file"),
    output: Path = typer.Option(..., "--output", "-o"),
    episodes: int = typer.Option(..., "--episodes", min=1, help="Attempt budget for the recipe."),
    backend: str = typer.Option("lerobot_lance", "--backend"),
    param: list[str] | None = typer.Option(None, "--param", help="Scenario input as NAME=VALUE."),
    append: bool = typer.Option(
        False, "--append", help="Append fresh training attempts to an opted-in local collection."
    ),
):
    """Run the recipe with a new capture directory and publish a finalized dataset.

    Raises:
        ValueError: If the selected writer cannot stage raw episodes.
        FileExistsError: If an output or its raw recordings already exist.
        typer.Exit: If recording or conversion fails.
    """
    from nexuml.core.scenario_loader import _load_scenario, _read_scenario_file
    from nexuml.data.collection import (
        COLLECTION_BACKENDS,
        _manifest,
        append_plan,
        initialize_collection,
        publish_append,
        recipe_contract,
        stage_collection,
        writer_guard,
    )
    from nexuml.data.creator import NexuDataCreator
    from nexuml.data.export import export_data_module, get_export_backend

    _configure_runtime_warnings()
    output = output.expanduser().absolute()
    output = output.parent.resolve() / output.name
    recordings = output.with_name(f"{output.name}.recordings")
    parameters = list(param or ())

    def capture(target: Path, *, offset: int | None = None) -> Path:
        controls = [f"episodes={episodes}", f"capture_dir={recordings}"]
        if offset is not None:
            controls.append(f"append_from={offset}")
        scenario = _load_scenario(*prepared, parameters=[*parameters, *controls]).scenario
        return export_data_module(NexuDataCreator().build(scenario.data), target, backend=backend)

    try:
        try:
            writer = get_export_backend(backend)
        except KeyError as error:
            raise ValueError(error.args[0]) from error
        if not writer.requires_raw_episodes or not writer.stage_local_output:
            raise ValueError(f"{backend!r} does not stage a raw-episode export")
        if output.is_symlink() or (not append and output.exists()):
            raise FileExistsError(f"Dataset already exists: {output}")
        if recordings.is_symlink() or (not append and recordings.exists()):
            raise FileExistsError(
                f"Raw recordings already exist at {recordings}; choose a new --output "
                "or convert the existing recordings with export-dataset."
            )
        writer.check_requirements()
        prepared = _read_scenario_file(scenario_file)
        _, source, _, factory = prepared
        contract = recipe_contract(factory, source, parameters, episodes, recordings)
        if contract is not None and backend not in COLLECTION_BACKENDS:
            raise ValueError(f"{backend!r} does not support collection snapshots")
        if append:
            if contract is None:
                raise ValueError("Recipe does not explicitly support append_from")
            if not output.is_dir():
                raise ValueError("Append requires an existing collection root")
            with writer_guard(output):
                parent, manifest, part = append_plan(output, contract, episodes)
                recordings = recordings / part.name
                if recordings.exists() or recordings.is_symlink():
                    raise FileExistsError(f"Raw recordings already exist at {recordings}")
                result = capture(part, offset=manifest["attempts"])
                version = publish_append(
                    output, parent, manifest, part, episodes, contract=contract
                )
        elif contract is not None:
            with stage_collection(output, contract, episodes) as stage:
                capture(stage)
                version = initialize_collection(stage, contract, episodes)
            result = output
        else:
            result, version = capture(output), None
    except (
        OSError,
        ValueError,
        RuntimeError,
        TypeError,
        ImportError,
        KeyError,
        SyntaxError,
        KeyboardInterrupt,
    ) as error:
        console.print(
            f"Collection failed; no new dataset finalized: {str(error) or type(error).__name__}",
            markup=False,
        )
        if recordings.exists():
            console.print(f"Raw recordings retained: {recordings}", markup=False)
        raise typer.Exit(130 if isinstance(error, KeyboardInterrupt) else 1) from error
    assert isinstance(result, Path)
    console.print(f"Raw recordings: {recordings}", markup=False)
    _print_episode_dataset(result)
    if version is not None:
        console.print(f"Collection: {output} (version {version})", markup=False)
        _, published = _manifest(output, version)
        console.print(f"Part SHA-256: {published['parts'][-1]['digest']}", soft_wrap=True)


def _print_episode_dataset(result: Path) -> None:
    import pandas as pd
    import yaml

    result = result.resolve()
    manifest = yaml.safe_load((result / "config.yaml").read_text())
    console.print(f"Finalized dataset: {result}", markup=False, soft_wrap=True)
    for split_name, episodes in manifest["extra"].get("split_episodes", {}).items():
        unit = "episode" if len(episodes) == 1 else "episodes"
        console.print(f"  {split_name}: {len(episodes)} {unit}", markup=False)
    rows = pd.read_parquet(result / "metadata.parquet")
    if {"task", "split", "episode", "source_dataset"} <= set(rows):
        counts = (
            rows.drop_duplicates(["source_dataset", "episode"])
            .groupby(["split", "task"], as_index=False)
            .size()
        )
        for split, task, count in counts.itertuples(index=False, name=None):
            console.print(f"  {split}: {count} × {task}", markup=False)


@app.command(name="export-dataset", help="Export a dataset view from a scenario or config")
def export_dataset_cmd(
    ctx: typer.Context,
    scenario_name: Optional[str] = typer.Argument(None, help="Scenario name"),
    from_lerobot: Optional[Path] = typer.Option(
        None, "--from-lerobot", help="Finalized native export"
    ),
    collection_part: Optional[str] = typer.Option(
        None, "--collection-part", help="Collection part directory name or . for the initial part"
    ),
    config_path: Optional[Path] = typer.Option(None, "--config", "-c", help="Config YAML path"),
    scenario_file: Optional[Path] = typer.Option(
        None, "--scenario-file", help="Trusted scenario() file"
    ),
    param: list[str] | None = typer.Option(None, "--param", help="Scenario input as NAME=VALUE"),
    output: str = typer.Option("exported_dataset", "--output", "-o", help="Path or s3:// URI"),
    backend: str = typer.Option("numpy", "--backend", help="Dataset export backend"),
    split: list[str] | None = typer.Option(
        None,
        "--split",
        help="Split to export. Repeat the option to export multiple splits.",
    ),
    preprocess: bool = typer.Option(
        False,
        "--preprocess/--no-preprocess",
        help="Run the compiled pipeline until the requested preprocessing keys exist.",
    ),
    preprocess_until_key: list[str] | None = typer.Option(
        None,
        "--preprocess-until-key",
        help="TensorDict x key marking the preprocessing boundary. Repeatable.",
    ),
    x_key: list[str] | None = typer.Option(
        None,
        "--x-key",
        help="x TensorDict keys to persist. Repeatable. Default: all.",
    ),
    y_key: list[str] | None = typer.Option(
        None,
        "--y-key",
        help="label TensorDict keys to persist. Repeatable. Default: all.",
    ),
    include_labels: bool = typer.Option(
        True,
        "--labels/--no-labels",
        help="Include labels from the batch y TensorDict.",
    ),
    dtype: str | None = typer.Option(
        None,
        "--dtype",
        help="Optional storage dtype passed to the export backend, e.g. float16.",
    ),
    samples_per_shard: int = typer.Option(
        256, "--samples-per-shard", help="Samples per WebDataset tar shard"
    ),
    s3_endpoint_url: str | None = typer.Option(
        None, "--s3-endpoint-url", help="Optional S3-compatible endpoint"
    ),
    s3_region: str | None = typer.Option(None, "--s3-region", help="Optional S3 region"),
    s3_profile: str | None = typer.Option(
        None, "--s3-profile", help="Optional AWS credential profile name"
    ),
):
    """Export a dataset view to disk or S3 from a scenario or config.

    Raises:
        typer.Exit: If options are incompatible or episodic export fails.
        ImportError: If a generic export backend dependency is missing.
        KeyError: If a backend or required generic export field is unavailable.
        OSError: If generic export cannot read or write its files.
        RuntimeError: If the generic export runtime fails.
        TypeError: If generic export receives unsupported data.
        ValueError: If generic export receives invalid data or configuration.
    """
    _configure_runtime_warnings()
    from nexuml.data.export import export_data_module, get_export_backend

    if from_lerobot is not None:
        incompatible = (
            "scenario_name",
            "config_path",
            "scenario_file",
            "param",
            "split",
            "preprocess",
            "preprocess_until_key",
            "x_key",
            "y_key",
            "include_labels",
            "dtype",
            "samples_per_shard",
            "s3_endpoint_url",
            "s3_region",
            "s3_profile",
        )
        if (
            backend != "lerobot_lance"
            or output.startswith(("s3://", "http://", "https://"))
            or any(
                getattr(ctx.get_parameter_source(key), "name", None) == "COMMANDLINE"
                for key in incompatible
            )
        ):
            console.print(
                "Conversion requires a local Lance destination and "
                "no selection or preprocessing options."
            )
            raise typer.Exit(1)
        try:
            from nexuml_library.data.lerobot_export import convert_finalized_lerobot

            result = convert_finalized_lerobot(from_lerobot, Path(output), collection_part)
        except (OSError, ValueError, RuntimeError, TypeError, KeyError, ImportError) as error:
            console.print(f"Dataset export did not finalize: {error}", markup=False)
            raise typer.Exit(1) from error
        _print_episode_dataset(result)
        return
    if collection_part is not None:
        console.print("--collection-part requires --from-lerobot")
        raise typer.Exit(1)
    scenario = _load_scenario(scenario_name, config_path, scenario_file, parameters=param)
    preprocess_until_key = preprocess_until_key or []
    use_preprocessing = preprocess or bool(preprocess_until_key)
    if use_preprocessing and not preprocess_until_key:
        console.print(
            "[red]Provide at least one --preprocess-until-key when --preprocess is enabled.[/red]"
        )
        raise typer.Exit(1)

    console.print(f"[blue]Preparing dataset export for scenario: {scenario.name}[/blue]")
    transform = None
    raw_episodes = get_export_backend(backend).requires_raw_episodes
    if raw_episodes:
        from nexuml.data.creator import NexuDataCreator

        if use_preprocessing:
            console.print(
                f"[red]{backend} export requires raw episodes without preprocessing.[/red]"
            )
            raise typer.Exit(1)
        try:
            data_module = NexuDataCreator().build(scenario.data)
        except (OSError, ValueError, RuntimeError, TypeError, KeyError) as error:
            console.print(f"Dataset export did not finalize: {error}", markup=False)
            raise typer.Exit(1) from error
    else:
        from nexuml.training.lightning import (
            LightningFeatureExtractor,
            NexuLightningModule,
            create_runtime_artifacts,
        )

        runtime = create_runtime_artifacts(scenario)
        if runtime.data_module is None or not isinstance(
            runtime.lightning_module, NexuLightningModule
        ):
            console.print("[red]Dataset export requires a supervised data-module runtime.[/red]")
            raise typer.Exit(1)
        data_module = runtime.data_module
        if use_preprocessing:
            transform = LightningFeatureExtractor(
                runtime.lightning_module,
                x_keys=preprocess_until_key,
            )
            console.print(
                f"[blue]Preprocessing enabled until keys: {', '.join(preprocess_until_key)}[/blue]"
            )
        else:
            console.print("[blue]Exporting raw data-module batches (no preprocessing).[/blue]")

    backend_kwargs: dict[str, Any] = {}
    if backend == "webdataset":
        backend_kwargs.update(
            {
                "samples_per_shard": samples_per_shard,
                "s3_endpoint_url": s3_endpoint_url,
                "s3_region": s3_region,
                "s3_profile": s3_profile,
            }
        )

    try:
        result = export_data_module(
            data_module,
            output,
            backend=backend,
            splits=split,
            transform=transform,
            x_keys=x_key,
            y_keys=y_key,
            include_labels=include_labels,
            dtype=dtype,
            **backend_kwargs,
        )
    except (OSError, ValueError, RuntimeError, TypeError, KeyError, ImportError) as error:
        if not raw_episodes:
            raise
        console.print(f"Dataset export did not finalize: {error}", markup=False)
        raise typer.Exit(1) from error
    if raw_episodes and isinstance(result, Path):
        _print_episode_dataset(result)
    else:
        console.print(f"[green]Dataset exported to {result}[/green]")


@app.command(name="export", help="Export a trained pipeline")
def export_cmd(
    scenario_name: Optional[str] = typer.Argument(None, help="Scenario name to export"),
    config_path: Optional[Path] = typer.Option(None, "--config", "-c", help="Config YAML path"),
    scenario_file: Optional[Path] = typer.Option(
        None, "--scenario-file", help="Trusted scenario() file"
    ),
    param: Optional[list[str]] = typer.Option(
        None, "--param", help="Non-secret typed scenario argument NAME=VALUE. Repeatable."
    ),
    output: Optional[Path] = typer.Option(None, "--output", "-o", help="Export directory"),
    checkpoint: Optional[Path] = typer.Option(
        None, "--checkpoint", help="Optional checkpoint to export"
    ),
):
    """Export a trained pipeline to a portable model package."""
    _configure_runtime_warnings()
    from nexuml.cli.run_directory import verify_explicit_checkpoint
    from nexuml.execution import run
    from nexuml.execution.definitions import LocalExecution

    def verify(path):
        try:
            verify_explicit_checkpoint(path)
        except ValueError as exc:
            raise typer.BadParameter(str(exc)) from exc

    if checkpoint is not None and not (scenario_name or config_path or scenario_file or param):
        from nexuml.training.lightning import load_scenario_from_trainer_checkpoint

        verify(checkpoint)
        scenario = load_scenario_from_trainer_checkpoint(checkpoint)
    else:
        scenario = _load_scenario(scenario_name, config_path, scenario_file, param)
        if checkpoint is not None and isinstance(scenario.execution, LocalExecution):
            verify(checkpoint)
    result = run(scenario, operation="export", checkpoint=checkpoint, output=output)
    if isinstance(result, str):
        _print_job_submission(
            result, scenario, operation="export", worker_input=checkpoint, output=output
        )


def _export_local(
    scenario: Any,
    *,
    output: Path,
    checkpoint: Optional[Path] = None,
    export_kind: Literal["train_package", "onnx", "safetensors"] = "train_package",
) -> dict[str, Any]:
    """Use the canonical checkpoint loader and complete inference-package exporter.

    Returns:
        References to the actual exported files.
    """
    from nexuml.core.export import export_package
    from nexuml.training.lightning import (
        NexuSession,
        create_runtime_artifacts_from_trainer_checkpoint,
        load_scenario_from_trainer_checkpoint,
    )

    if checkpoint is not None and export_kind == "train_package":
        saved = (
            scenario
            if scenario.checkpoint_policy
            else load_scenario_from_trainer_checkpoint(checkpoint, fallback=scenario)
        )
        if factory := saved.checkpoint_policy:
            from nexuml.execution.artifacts import export_adapted_policy

            export_adapted_policy(factory, checkpoint, output, checkpoint=checkpoint)
        elif saved.run_dir and saved.policy is not None:
            runtime = create_runtime_artifacts_from_trainer_checkpoint(
                checkpoint, scenario=saved, require_policy=True
            )
            assert runtime.policy is not None
            export_package(
                runtime.policy,
                output,
                checkpoint_path=checkpoint,
                source_metadata={"source": {"checkpoint": str(checkpoint)}},
            )
        else:
            saved = None
        if saved is not None:
            console.print(f"[green]Exported to {output}[/green]")
            _print_worker_identity("export")
            return {
                "artifacts": [
                    {"path": str(path.resolve()), "kind": "train_package"}
                    for path in output.rglob("*")
                    if path.is_file()
                ]
            }

    console.print(f"[blue]Creating pipeline with scenario: {scenario.name}[/blue]")
    session = (
        NexuSession(scenario=scenario, trainer_checkpoint=checkpoint)
        if checkpoint is not None
        else NexuSession.from_scenario(scenario)
    )
    try:
        session.setup()
        console.print("[green]Pipeline created successfully![/green]")

        if export_kind != "train_package":
            from nexuml.core.types import ExportSpec
            from nexuml.execution.artifacts import export_requests

            result = {
                "artifacts": export_requests(
                    session,
                    [ExportSpec(kind=export_kind, output=str(output))],
                    str(checkpoint) if checkpoint is not None else None,
                )
            }
        else:
            source_metadata: dict[str, Any] = {}
            if checkpoint is not None:
                source_metadata["source"] = {"checkpoint": str(checkpoint)}

            export_package(
                session.runtime.policy if session.runtime.policy is not None else session.pipeline,
                output,
                lightning_module=session.lightning_module,
                trainer=session.trainer,
                checkpoint_path=checkpoint,
                source_metadata=source_metadata,
            )
            console.print(f"[green]Exported to {output}[/green]")
            result = {
                "artifacts": [
                    {"path": str(path.resolve()), "kind": "train_package"}
                    for path in output.rglob("*")
                    if path.is_file()
                ]
            }
    except BaseException as primary:
        try:
            session.finalize_loggers("failed")
        except BaseException as error:
            primary.add_note(f"Logger finalization also failed: {error!r}")
            for note in tuple(getattr(error, "__notes__", ())):
                primary.add_note(note)
        raise
    else:
        session.finalize_loggers("success")
        _print_worker_identity("export")
        return result


@app.command(
    name="smoke", help="Run full smoke test: resolve → build → train → export → reload → infer"
)
def smoke(
    scenario_name: str = typer.Argument(
        default="synthetic-linear-ae-reconstruction",
        help="Scenario name",
    ),
    max_epochs: int = typer.Option(3, "--max-epochs", help="Training epochs"),
    download: bool = typer.Option(False, "--download", help="Download datasets before training"),
):
    """Run a full smoke-test: resolve → build → train → export → reload → infer."""
    _configure_runtime_warnings()
    from tensordict import TensorDict

    from nexuml.core.compiler import compile
    from nexuml.core.export import export_package, infer, load_package
    from nexuml.core.log_paths import resolve_logs_root
    from nexuml.training.lightning import create_data_module_from_spec, train

    scenario_fn = _get_scenario_fn(scenario_name)

    sig = inspect.signature(scenario_fn)
    kwargs: dict[str, Any] = {}
    if "download" in sig.parameters:
        kwargs["download"] = download
    scenario = scenario_fn(**kwargs)
    scenario.training.max_epochs = max_epochs

    console.print("[blue]1. Resolving scenario...[/blue]")
    pipeline = compile(scenario)
    config_path = Path(f"configs/{scenario_name}.yaml")
    pipeline.resolved_config.save(config_path)
    console.print(f"   Config saved to {config_path}")

    console.print("[blue]2. Pipeline built successfully[/blue]")
    console.print(f"   Stages: {list(pipeline.stages.keys())}")

    console.print("[blue]3. Training...[/blue]")
    result = train(scenario, enable_progress_bar=True)
    console.print("   Training complete!")

    console.print("[blue]4. Exporting...[/blue]")
    export_dir = resolve_logs_root(f".experiments/{scenario_name}_export")
    export_package(result.policy if result.policy is not None else result.pipeline, export_dir)
    console.print(f"   Exported to {export_dir}")

    console.print("[blue]5. Reloading...[/blue]")
    loaded_pipeline, loaded_config, metadata = load_package(export_dir)
    console.print(f"   Config hash: {metadata.get('config_hash', 'N/A')}")

    console.print("[blue]6. Running inference...[/blue]")
    data_module = create_data_module_from_spec(scenario)
    data_module.setup()
    x_sample, y_sample = data_module.dataset[0]
    x_batch = TensorDict(
        {k: v.unsqueeze(0) for k, v in x_sample.items()},
        batch_size=[1],
    )
    x_out = infer(loaded_pipeline, x_batch)
    console.print(f"   Inference output keys: {list(x_out.keys())}")

    console.print("[bold green]Smoke test PASSED![/bold green]")


@app.command(name="tune", help="Run Optuna hyperparameter search on a scenario")
def tune_cmd(
    scenario_name: Optional[str] = typer.Argument(None, help="Scenario name"),
    scenario_file: Optional[Path] = typer.Option(
        None,
        "--scenario-file",
        help="Trusted Python file exposing scenario() -> ScenarioSpec",
    ),
    artifact_dir: Optional[Path] = typer.Option(
        None,
        "--artifact-dir",
        help="Optional directory for scenario-file provenance snapshots",
    ),
    n_trials: Optional[int] = typer.Option(None, "--n-trials", help="Number of Optuna trials"),
    metric_key: Optional[str] = typer.Option(
        None, "--metric", help="Metric to optimise (default: tuning_spec.metric_key or val/loss)"
    ),
    direction: Optional[str] = typer.Option(
        None,
        "--direction",
        help="Optuna direction: minimize or maximize (default: from tuning_spec)",
    ),
    storage: Optional[str] = typer.Option(None, "--storage", help="Optuna storage path"),
    prune: Optional[bool] = typer.Option(None, "--prune/--no-prune", help="Enable Optuna pruning"),
    override: Optional[list[str]] = typer.Option(
        None,
        "--override",
        "-O",
        help="Override a scenario field: key.path=value. Repeatable.",
    ),
):
    """Tune a scenario's hyperparameters with Optuna using a default search space.

    Raises:
        typer.Exit: If scenario input is ambiguous or loading fails.
    """
    _configure_runtime_warnings()
    from nexuml.core.types import TuningSpec
    from nexuml.tuning.optuna_tuner import tune

    if bool(scenario_name) == bool(scenario_file):
        console.print("[red]Provide exactly one of scenario name or --scenario-file[/red]")
        raise typer.Exit(1)

    loaded_file = None
    if scenario_file:
        try:
            from nexuml.core.scenario_loader import load_scenario_file

            loaded_file = load_scenario_file(scenario_file)
            scenario = loaded_file.scenario
        except Exception as exc:
            console.print(f"[red]Invalid scenario file: {exc}[/red]")
            raise typer.Exit(1) from exc
    else:
        scenario_fn = _get_scenario_fn(scenario_name or "")
        scenario = scenario_fn()

    if loaded_file and loaded_file.search_space:
        search_space = loaded_file.search_space
    else:
        from nexuml.tuning.optuna_tuner import DEFAULT_SEARCH_SPACE

        search_space = DEFAULT_SEARCH_SPACE

    tuning_spec = (
        loaded_file.tuning_spec
        if loaded_file and loaded_file.tuning_spec
        else TuningSpec(
            n_trials=n_trials if n_trials is not None else 50,
            directions=[direction or "minimize"],
            metric_key=metric_key or "val/loss",
            storage=storage or ".experiments/optuna/optuna.log",
            prune=bool(prune) if prune is not None else False,
        )
    )
    if loaded_file and loaded_file.tuning_spec:
        if n_trials is not None:
            tuning_spec.n_trials = n_trials
        if storage is not None:
            tuning_spec.storage = storage
        if prune is not None:
            tuning_spec.prune = prune
        if direction is not None:
            tuning_spec.directions = [direction]
        if metric_key is not None:
            tuning_spec.metric_key = metric_key

    if override:
        from nexuml.cli.overrides import apply_overrides

        try:
            apply_overrides(scenario, override)
        except (KeyError, ValueError) as exc:
            console.print(f"[red]Override error: {exc}[/red]")
            raise typer.Exit(1) from exc

    effective_metric = tuning_spec.metric_key
    console.print(
        f"[blue]Tuning scenario: {scenario.name} "
        f"({tuning_spec.n_trials} trials, metric={effective_metric}, "
        f"direction={tuning_spec.directions[0]})[/blue]"
    )
    study = tune(
        scenario=scenario,
        search_space=search_space,
        tuning_spec=tuning_spec,
        metric_key=effective_metric,
        build_factory=loaded_file.build_factory if loaded_file else None,
    )
    if loaded_file is not None and artifact_dir is not None:
        from nexuml.core.provenance import snapshot_scenario_file_run

        snapshot_scenario_file_run(
            loaded_file,
            artifact_dir,
            command="tune",
            command_args={
                "scenario_file": str(scenario_file),
                "n_trials": tuning_spec.n_trials,
                "metric": effective_metric,
                "storage": tuning_spec.storage,
                "prune": tuning_spec.prune,
            },
            search_space=search_space,
            study=study,
        )

    console.print("[green]Tuning complete![/green]")
    console.print(f"  Best trial: {study.best_trial.number}")
    console.print(f"  Best params: {study.best_trial.params}")
    console.print(f"  Best value: {study.best_trial.value:.6f}")


registry_app = typer.Typer(help="Inspect discovered registry contents")
app.add_typer(registry_app, name="registry")

backend_app = typer.Typer(help="Inspect available backend implementations")
app.add_typer(backend_app, name="backend")


def _print_discovery_errors(registry: Any, verbose: bool = False) -> None:
    """Surface modules that failed to import/register during discovery.

    Discovery is resilient — a broken module is skipped, not fatal — so the
    only place the failure becomes visible is here. Without this the list would
    silently omit items with no hint as to why.
    """
    errors = getattr(registry, "errors", None)
    if not errors:
        return
    table = Table(title=f"[bold yellow]Discovery errors ({len(errors)})[/bold yellow]")
    table.add_column("Module", style="yellow")
    table.add_column("Phase", style="magenta")
    table.add_column("Error", style="red")
    for err in sorted(errors, key=lambda e: (e.module, e.key or "")):
        where = err.module if err.key is None else f"{err.module}\n[dim]→ {err.key}[/dim]"
        table.add_row(where, err.phase, f"{err.error_type}: {err.message}")
    console.print(table)
    if verbose:
        for err in errors:
            console.print(f"[dim]── {err.module} ──[/dim]")
            console.print(err.traceback)
    else:
        console.print(
            "[dim]Run with --verbose for full tracebacks. "
            "Fix or remove the listed modules to restore them.[/dim]"
        )


@registry_app.command(name="list", help="List registered items by kind: layers|data|scenarios|eval")
def registry_list(
    kind: str = typer.Argument("layers", help="Kind to list: layers, data, scenarios, eval"),
    verbose: bool = typer.Option(
        False, "--verbose", "-v", help="Show full tracebacks for discovery errors"
    ),
):
    """List registered items by kind (layers, data, scenarios, eval).

    Raises:
        typer.Exit: If *kind* is not one of the recognised values.
    """
    _configure_runtime_warnings()
    kind = kind.lower()
    component_kinds = {
        "layers": ("layer", "Registered Layers"),
        "data": ("data_source", "Registered Data Sources"),
        "eval": ("eval_algorithm", "Registered Evaluation Algorithms"),
    }
    if kind in component_kinds:
        from nexuml.core.registry import get_component_registry

        registry = get_component_registry()
        component_kind, title = component_kinds[kind]
        table = Table(title=title)
        table.add_column("Name", style="cyan")
        table.add_column("Version", style="magenta")
        table.add_column("Type", style="green")
        table.add_column("Fields", style="white")
        for entry in registry.entries(kind=component_kind):
            fields = ", ".join(entry.definition_type.model_json_schema()["properties"])
            table.add_row(entry.name, entry.version, entry.import_target, fields)
        console.print(table)
        _print_discovery_errors(registry, verbose)
    elif kind == "scenarios":
        from nexuml.core.scenario_registry import get_scenario_registry

        registry = get_scenario_registry()
        items = registry.list()
        table = Table(title="Registered Scenarios")
        table.add_column("Name", style="cyan")
        table.add_column("Module", style="green")
        for name, fn in sorted(items.items()):
            table.add_row(
                name, f"{getattr(fn, '__module__', '?')}.{getattr(fn, '__name__', repr(fn))}"
            )
        console.print(table)
        _print_discovery_errors(registry, verbose)
    else:
        console.print(f"[red]Unknown kind '{kind}'. Use: layers, data, scenarios, eval[/red]")
        raise typer.Exit(1)


@backend_app.command(name="list", help="List available backend implementations")
def backend_list(
    category: Optional[str] = typer.Argument(
        None,
        help="Optional category filter, e.g. data-export, data-loader, training",
    ),
):
    """List available backend implementations.

    Raises:
        typer.Exit: If *category* does not match any registered backends.
    """
    _configure_runtime_warnings()
    from nexuml.core.backends import backend_rows

    rows = [row for row in backend_rows() if category is None or row[0] == category]

    if category is not None and not rows:
        console.print(f"[red]Unknown backend category or no backends found: {category}[/red]")
        raise typer.Exit(1)

    table = Table(title="Available Backends")
    table.add_column("Category", style="cyan")
    table.add_column("Name", style="green")
    table.add_column("Implementation", style="white")
    for row in sorted(rows):
        table.add_row(*row)
    console.print(table)


@backend_app.command(name="catalog")
def execution_catalog():
    """List registered execution schemas and installation support without probing targets."""
    _configure_runtime_warnings()
    from nexuml.execution import catalog

    console.print_json(data=catalog())


@backend_app.command(name="discover")
def execution_discover(
    config: Path = typer.Option(..., "--config", "-c"),
    timeout: float = typer.Option(10, min=0.1, max=60),
):
    """Read the configured target's sourced capacity, without starting training."""
    _configure_runtime_warnings()
    from nexuml.execution import discover

    scenario = _load_scenario(None, config)
    console.print_json(
        data=discover(scenario.execution, scenario=scenario, timeout=timeout).model_dump(
            mode="json"
        )
    )


@backend_app.command(name="preflight")
def execution_preflight(config: Path = typer.Option(..., "--config", "-c")):
    """Validate the exact configured execution selection without submitting a job."""
    _configure_runtime_warnings()
    from nexuml.execution import preflight

    review = preflight(_load_scenario(None, config))
    console.print_json(data=review.get("summary", review) or {"validated": True})


@backend_app.command(name="inspect")
def execution_inspect(reference: Path = typer.Argument(...)):
    """Inspect a recorded native reference, refusing a same-named UID replacement."""
    _configure_runtime_warnings()
    import json
    from nexuml.execution import inspect
    from nexuml.execution.schemas import NativeReference

    console.print_json(
        data=inspect(NativeReference.model_validate(json.loads(reference.read_text())))
    )


library_app = typer.Typer(help="Manage local library roots")
app.add_typer(library_app, name="library")


@library_app.command(name="add", help="Add a local library root path")
def library_add(
    path: Path = typer.Argument(
        ..., help="Path to local library root", exists=True, file_okay=False, dir_okay=True
    ),
):
    """Add a local library root path to the NexuML config."""
    _configure_runtime_warnings()
    from nexuml.core.discovery import LibraryConfig

    config = LibraryConfig.load()
    config.add_root(str(path))
    config.save()
    console.print(f"[green]Added library root: {path.resolve()}[/green]")


@library_app.command(name="delete", help="Remove a local library root path")
def library_delete(
    path: Path = typer.Argument(..., help="Path to local library root"),
):
    """Remove a local library root path from the NexuML config.

    Raises:
        typer.Exit: If the path is not currently configured as a library root.
    """
    _configure_runtime_warnings()
    from nexuml.core.discovery import LibraryConfig

    config = LibraryConfig.load()
    normalized = str(Path(path).expanduser().resolve())
    if normalized not in config.roots:
        console.print(f"[red]Library root not configured: {normalized}[/red]")
        raise typer.Exit(1)
    config.remove_root(normalized)
    config.save()
    console.print(f"[green]Removed library root: {normalized}[/green]")


@library_app.command(name="list", help="List available library sources")
def library_list():
    """List all available library sources (installed and local)."""
    _configure_runtime_warnings()
    from nexuml.core.discovery import LibraryConfig, discover_entry_point_packages

    config = LibraryConfig.load()
    entry_point_packages = discover_entry_point_packages()

    if not config.roots and not entry_point_packages:
        console.print("[yellow]No libraries are available or configured.[/yellow]")
        return

    table = Table(title="Library Sources")
    table.add_column("Kind", style="magenta", no_wrap=True)
    table.add_column("Source", style="cyan", no_wrap=True, overflow="ignore")

    for package in entry_point_packages:
        kind = "base" if package == "nexuml_library" else "entry-point"
        table.add_row(kind, package)

    for root in config.roots:
        table.add_row("path", root)

    console.print(table)


@app.command(name="serve", help="Serve the protected local Studio API (requires nexuml[studio])")
def serve_cmd(
    directory: Path = typer.Option(
        Path("."),
        "--directory",
        exists=True,
        file_okay=False,
        resolve_path=True,
    ),
    port: int = typer.Option(8000, "--port", min=1, max=65535),
    origin: str = typer.Option("http://127.0.0.1:3000", "--origin"),
    token_file: Optional[Path] = typer.Option(None, "--token-file", exists=True, dir_okay=False),
):
    """Start a loopback API using this installation; never install dependencies.

    Raises:
        typer.Exit: If API dependencies or protected startup settings are missing.
    """
    _configure_runtime_warnings()
    try:
        import uvicorn
        import websockets  # noqa: F401 - verify the required WebSocket implementation

        from nexuml.api.app import create_app
        from nexuml.api.security import Settings, read_token
    except ImportError as exc:
        console.print(
            "Server dependencies missing. Install nexuml[studio] in this same environment "
            "(uv tool install 'nexuml[studio]' or uv add 'nexuml[studio]').",
            style="red",
            markup=False,
        )
        raise typer.Exit(1) from exc

    try:
        settings = Settings(directory=directory, origin=origin, token=read_token(token_file))
    except (OSError, ValueError) as exc:
        console.print(str(exc), style="red", markup=False)
        raise typer.Exit(1) from exc

    console.print("Local API: discovery and build execute trusted Python, not sandboxed code.")
    uvicorn.run(
        create_app(settings),
        host="127.0.0.1",
        port=port,
        access_log=False,
        ws_max_size=65536,
    )


if __name__ == "__main__":
    app()

click_app = typer.main.get_command(app)
