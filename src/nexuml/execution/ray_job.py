"""Asynchronous Ray Jobs submission of the canonical local CLI lifecycle."""

from __future__ import annotations

import json
import shlex
from collections.abc import Sequence
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any
from uuid import uuid4

if TYPE_CHECKING:
    from nexuml.core.types import ScenarioSpec


def _playback_worker_path(name: str, value: Any) -> str:
    """Validate a worker path lexically without accessing it on the submitter.

    Returns:
        The literal path to pass to the worker.

    Raises:
        ValueError: If the path is not absolute or contains traversal or NUL.
    """
    if type(value) is str or isinstance(value, Path):
        text = str(value)
        path = PurePosixPath(text)
        if path.is_absolute() and ".." not in path.parts and "\x00" not in text:
            return text
    raise ValueError(f"playback {name} must be an absolute worker path without traversal or NUL")


def _playback_argv(playback: dict[str, Any] | None) -> list[str]:
    """Validate and encode only the existing play CLI options.

    Returns:
        Literal arguments for the worker play command.

    Raises:
        ValueError: If the options contain unknown keys or invalid values.
    """
    if playback is None:
        return []
    if type(playback) is not dict:
        raise ValueError("playback must be a plain dict of play options")
    argv = []
    for name, value in playback.items():
        if type(name) is not str:
            raise ValueError("playback option names must be strings")
        if value is None and name in {"steps", "episodes", "seed", "record", "record_frames"}:
            continue
        flag = "--" + name.replace("_", "-")
        if name in {"stochastic", "real_time"}:
            if type(value) is not bool:
                raise ValueError(f"playback {name} must be a bool")
            if value:
                argv.append(flag)
            continue
        if name in {"num_envs", "steps", "episodes", "seed", "record_frames"}:
            minimum = 0 if name == "seed" else 1
            if type(value) is not int or value < minimum:
                raise ValueError(f"playback {name} must be an integer >= {minimum}")
        elif name == "viewer":
            if type(value) is not str or value not in {"headless", "viser", "webrtc", "local"}:
                raise ValueError("playback viewer must be headless, viser, webrtc or local")
        elif name == "record_format":
            if type(value) is not str or value not in {"gif", "mp4", "both"}:
                raise ValueError("playback record_format must be gif, mp4 or both")
        elif name == "record":
            value = _playback_worker_path(name, value)
        else:
            raise ValueError(f"unknown playback option: {name}")
        argv += [flag, str(value)]
    recording = playback.get("record") is not None
    if recording != (playback.get("record_frames") is not None):
        raise ValueError("playback record and finite record_frames are required together")
    if recording and playback.get("num_envs", 1) != 1:
        raise ValueError("playback recording requires a single environment")
    return argv


def _ray_job_argv(
    config_path: str,
    *,
    operation: str = "train",
    trainer_checkpoint: str | Path | None = None,
    model_package: str | Path | None = None,
    checkpoint: str | Path | None = None,
    output: str | Path | None = None,
    device: str | None = None,
    overrides: Sequence[str] = (),
    export_kind: str = "train_package",
    playback: dict[str, Any] | None = None,
    spectator_port: int | None = None,
    run_dir: str | Path | None = None,
    worker_recipe: str | None = None,
    parameters: Sequence[str] = (),
    fetch_missing: bool = False,
    max_epochs: int | None = None,
    **_kwargs: Any,
) -> list[str]:
    """Validate operation inputs without reading worker paths and build literal CLI argv.

    Returns:
        The allowlisted CLI arguments, with the supplied temporary configuration path.

    Raises:
        ValueError: If an input is missing, malformed or irrelevant to the operation.
    """
    if operation not in {"train", "evaluate", "export", "play"}:
        raise ValueError("ray-jobs-sdk operation must be train, evaluate, export or play")
    if run_dir is not None and (operation != "train" or not Path(run_dir).is_absolute()):
        raise ValueError("Named Ray Jobs training requires an absolute --run-dir on the worker")
    if worker_recipe is not None and operation != "train":
        raise ValueError("Worker recipe construction is available for training")
    if (parameters or fetch_missing or max_epochs is not None) and worker_recipe is None:
        raise ValueError("Ray Jobs recipe arguments require a staged worker recipe")
    if playback is not None and operation != "play":
        raise ValueError(f"{operation} does not accept playback")
    if spectator_port is not None and (
        operation not in ("train", "evaluate")
        or type(spectator_port) is not int
        or not 1 <= spectator_port <= 64535
    ):
        raise ValueError("Viser requires a port from 1 to 64535 and operation=train or evaluate")
    if export_kind != "train_package":
        raise ValueError("Ray Jobs SDK checkpoint export supports complete train_package only")
    inputs = {
        "trainer_checkpoint": trainer_checkpoint,
        "model_package": model_package,
        "checkpoint": checkpoint,
        "output": output,
        "device": device,
    }
    allowed = {
        "train": {"trainer_checkpoint"},
        "evaluate": {"model_package", "trainer_checkpoint", "device"},
        "play": {"model_package", "trainer_checkpoint", "device"},
        "export": {"checkpoint", "output"},
    }[operation]
    if operation != "play":
        extra = _kwargs.keys() - {"review", "on_trained", "on_completed"}
        if operation == "train":
            # API controls apply to local execution, not the submitted worker command.
            extra -= {
                "scenario_file",
                "stage_files",
                "authorized_root",
                "enable_progress_bar",
                "observer",
                "frozen_plan",
            }
        elif operation == "evaluate":
            extra -= {"evaluation_inputs", "evaluation_scenario_file"}
        if extra:
            raise ValueError(f"{operation} does not accept {min(extra)}")
    for name, value in inputs.items():
        if value is not None:
            if name not in allowed:
                raise ValueError(f"{operation} does not accept {name}")
            if operation == "play":
                if name != "device":
                    _playback_worker_path(name, value)
                    continue
                if type(value) is not str:
                    raise ValueError("playback device must be a string")
            if not isinstance(value, (str, Path)) or not str(value).strip() or "\x00" in str(value):
                raise ValueError(f"{name} must be a nonempty argument without NUL bytes")
    if isinstance(overrides, str) or not isinstance(overrides, (list, tuple)):
        raise ValueError("overrides must be a sequence of literal -O arguments")
    if overrides and operation != "evaluate" and worker_recipe is None:
        raise ValueError(f"{operation} does not accept overrides; use the resolved scenario")
    if any(
        not isinstance(value, str) or not value.strip() or "\x00" in value for value in overrides
    ):
        raise ValueError("overrides must contain nonempty strings without NUL bytes")
    if operation in {"evaluate", "play"}:
        if (model_package is None) == (trainer_checkpoint is None):
            raise ValueError(
                f"{operation} requires exactly one model_package or trainer_checkpoint"
            )
        weights = (
            str(model_package)
            if model_package is not None
            else f"--trainer-checkpoint={trainer_checkpoint}"
        )
        argv = [operation, weights, "--config", config_path]
        if device is not None:
            argv += ["--device", str(device)]
        if operation == "play":
            if _kwargs.keys() - {"review"}:
                raise ValueError("play accepts only fixed inputs and playback options")
            return argv + _playback_argv(playback)
        if spectator_port is not None:
            argv += ["--watch", str(spectator_port)]
        for value in overrides:
            argv += ["-O", value]
        return argv
    if operation == "export":
        if checkpoint is None or output is None:
            raise ValueError("export requires checkpoint and explicit output")
        return [
            "export",
            "--config",
            config_path,
            "--checkpoint",
            str(checkpoint),
            "--output",
            str(output),
        ]
    argv = (
        ["train", "--scenario-file", worker_recipe]
        if worker_recipe is not None
        else ["train", "--config", config_path]
    )
    for value in parameters:
        argv += ["--param", value]
    for value in overrides:
        argv += ["-O", value]
    if fetch_missing:
        argv += ["--fetch-missing"]
    if max_epochs is not None:
        argv += ["--max-epochs", str(max_epochs)]
    if run_dir is not None:
        argv += ["--run-dir", str(run_dir)]
    if trainer_checkpoint is not None:
        argv += ["--trainer-checkpoint", str(trainer_checkpoint)]
    if spectator_port is not None:
        argv += ["--watch", str(spectator_port)]
    return argv


def submit_ray_job(
    scenario: ScenarioSpec,
    *,
    operation: str = "train",
    trainer_checkpoint: str | Path | None = None,
    model_package: str | Path | None = None,
    checkpoint: str | Path | None = None,
    output: str | Path | None = None,
    device: str | None = None,
    overrides: Sequence[str] = (),
    playback: dict[str, Any] | None = None,
    spectator_port: int | None = None,
    scenario_file: Path | None = None,
    stage_files: tuple[str, ...] = (),
) -> str:
    """Submit through shared execution dispatch without constructing a local runtime.

    Play requires one absolute worker-local package or checkpoint path. The optional
    ``playback`` mapping takes existing play CLI options; recording paths are worker-local.

    Returns:
        Ray's asynchronous submission ID, not a training result.

    Raises:
        ValueError: If execution is not ray-jobs-sdk or launch inputs are invalid.
    """
    from nexuml.execution.definitions import RayJobsSDKExecution
    from nexuml.execution.service import run

    if operation not in {"train", "evaluate", "export", "play"}:
        raise ValueError("submit_ray_job operation must be train, evaluate, export or play")
    if not isinstance(scenario.execution, RayJobsSDKExecution):
        raise ValueError("submit_ray_job requires registered execution type='ray-jobs-sdk'")
    return run(
        scenario,
        operation=operation,
        trainer_checkpoint=trainer_checkpoint,
        model_package=model_package,
        checkpoint=checkpoint,
        output=output,
        device=device,
        overrides=overrides,
        playback=playback,
        spectator_port=spectator_port,
        **(
            {"scenario_file": scenario_file, "stage_files": stage_files}
            if scenario_file is not None or stage_files
            else {}
        ),
    )


def _validate_remote_resume(config_path: Path, checkpoint_path: str) -> None:
    """Reject changed learner/task semantics on the worker before native allocation.

    Raises:
        ValueError: If the explicit request differs from the frozen checkpoint semantics.
    """
    from nexuml.core.config import ResolvedConfig
    from nexuml.core.types import ReinforcementLearningSpec
    from nexuml.training.lightning import load_scenario_from_trainer_checkpoint

    requested = ResolvedConfig.load(config_path).to_scenario()
    if isinstance(requested.training, ReinforcementLearningSpec):
        import torch

        from nexuml.training.reinforcement import validate_rl_continuation

        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        validate_rl_continuation(checkpoint, requested)
        return
    saved = load_scenario_from_trainer_checkpoint(checkpoint_path, fallback=requested)
    for field in ("pipeline", "training", "interaction", "policy", "policy_evaluation"):
        if getattr(requested, field) != getattr(saved, field):
            raise ValueError(f"Remote resume requires unchanged checkpoint {field} settings")


def _submit_ray_job(
    scenario: ScenarioSpec,
    *,
    scenario_file: Path | None = None,
    stage_files: tuple[str, ...] = (),
    **kwargs: Any,
) -> str:
    """Launch once after shared preflight; never re-enter the execution service.

    Returns:
        The SDK submission ID.

    Raises:
        ValueError: If execution or command inputs are invalid.
        RuntimeError: If the optional Jobs SDK is unavailable.
    """
    from nexuml.execution._ray_job_inputs import _SCENARIO_ROOT, stage_job_inputs
    from nexuml.execution.definitions import RayClusterExecution, RayJobsSDKExecution

    if not isinstance(scenario.execution, RayJobsSDKExecution):
        raise ValueError("Ray Jobs transport requires registered execution type='ray-jobs-sdk'")
    argv = _ray_job_argv("<remote-config>", **kwargs)
    execution = scenario.execution.model_copy(deep=True)
    run_id = uuid4().hex
    python = execution.py_executable.replace("{run_id}", run_id)
    runtime_env = execution.runtime_env
    if "env_vars" in runtime_env:
        runtime_env["env_vars"] = {
            key: value.replace("{run_id}", run_id) if isinstance(value, str) else value
            for key, value in runtime_env["env_vars"].items()
        }
    command = shlex.split(python)
    if not command:
        raise ValueError("ray-jobs-sdk py_executable must contain a Python command")

    try:
        from ray.job_submission import JobSubmissionClient
    except ImportError as error:
        raise RuntimeError(
            "Ray Jobs execution requires nexuml[classic] or nexuml[robotics]"
        ) from error

    # The outer transport never crosses the worker configuration boundary.
    inner = execution.inner
    if isinstance(inner, RayClusterExecution):
        if scenario_file is not None:
            # Keep Ray's unpacked working directory when Train starts each rank.
            runtime_env.setdefault("env_vars", {})["RAY_CHDIR_TO_TRIAL_DIR"] = "0"
        worker_python = inner.target.py_executable
        if execution.setup_command is not None:
            worker_python = shlex.join(
                ["uv", "run", "--exact", *execution.setup_command[2:], "python"]
            )
        elif worker_python is None and python != "python":
            worker_python = python
        target = inner.target.model_copy(
            update={"working_dir": None, "py_executable": worker_python}
        )
        inner = inner.model_copy(update={"target": target})
    remote = scenario.model_copy(update={"execution": inner})
    with TemporaryDirectory(prefix="nexuml-ray-inputs-") as directory:
        if kwargs.get("worker_recipe") is not None:
            from nexuml.core.serialization import lower_component

            if scenario_file is None or argv[2] != scenario_file.name:
                raise ValueError("Ray Jobs worker recipe must select the staged scenario file")
            argv[2] = str(Path(_SCENARIO_ROOT) / scenario_file.name)
            argv += ["-O", f"execution={json.dumps(lower_component(inner))}"]
        remote = stage_job_inputs(
            Path(directory),
            remote,
            execution,
            runtime_env,
            scenario_file=scenario_file,
            stage_files=stage_files,
        )
        entrypoint = _remote_entrypoint(
            remote, argv, command, execution.setup_command, kwargs.get("trainer_checkpoint")
        )
        client = JobSubmissionClient(execution.address, verify=execution.verify)
        return client.submit_job(
            entrypoint=entrypoint,
            runtime_env=runtime_env,
            entrypoint_num_cpus=execution.entrypoint_num_cpus,
            entrypoint_num_gpus=execution.entrypoint_num_gpus,
            entrypoint_memory=execution.entrypoint_memory,
            entrypoint_resources=execution.entrypoint_resources,
        )


def _remote_entrypoint(
    scenario: ScenarioSpec,
    argv: list[str],
    command: list[str],
    setup_command: list[str] | None,
    trainer_checkpoint: str | Path | None,
) -> str:
    from nexuml.core.config import ResolvedConfig

    uses_config = argv[1] != "--scenario-file"
    config = ResolvedConfig.from_scenario(scenario).to_yaml() if uses_config else ""
    config_index = 3 if argv[0] in {"evaluate", "play"} else 2
    bootstrap = "\n".join(
        [
            "from pathlib import Path",
            "from tempfile import TemporaryDirectory",
            "import signal",
            "import subprocess",
            "import sys",
            "cancel_signal = 0",
            "def on_stop(signum, frame):",
            "    global cancel_signal",
            "    cancel_signal = signum",
            "signal.signal(signal.SIGTERM, on_stop)",
            "signal.signal(signal.SIGINT, on_stop)",
            "with TemporaryDirectory(prefix='nexuml-ray-job-') as directory:",
            "    config = Path(directory) / 'scenario.yaml'",
            f"    argv = {argv!r}",
            *(
                [
                    f"    config.write_text({config!r}, encoding='utf-8')",
                    f"    argv[{config_index}] = str(config)",
                ]
                if uses_config
                else []
            ),
            *(
                [
                    "    from nexuml.execution.ray_job import _validate_remote_resume",
                    f"    _validate_remote_resume(config, {str(trainer_checkpoint)!r})",
                ]
                if uses_config and argv[0] == "train" and trainer_checkpoint is not None
                else []
            ),
            "    if cancel_signal: raise SystemExit(128 + cancel_signal)",
            # Kit can segfault when the CLI is embedded in Python -c.
            '    child = subprocess.Popen([sys.executable, "-u", "-X", '
            '"faulthandler", "-m", "nexuml.cli.main", *argv])',
            # Ray signals existing descendants; cover a stop during spawn.
            "    if cancel_signal and child.poll() is None:",
            "        try: child.send_signal(cancel_signal)",
            "        except ProcessLookupError: pass",
            "    code = child.wait()",
            "    if cancel_signal: raise SystemExit(128 + cancel_signal)",
            "    raise SystemExit(128 - code if code < 0 else code)",
        ]
    )
    entrypoint = shlex.join([*command, "-c", bootstrap])
    if setup_command is not None:
        entrypoint = f"{shlex.join(setup_command)} && exec {entrypoint}"
    return entrypoint
