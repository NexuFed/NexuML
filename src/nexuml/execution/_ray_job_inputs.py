"""Stage only the files selected for one trusted Ray Jobs submission."""

from __future__ import annotations

import os
from pathlib import Path
from shutil import copyfile
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from nexuml.core.types import ScenarioSpec
    from nexuml.execution.definitions import RayJobsSDKExecution

_SCENARIO_ROOT = "_nexuml_scenario"


def _copy_input(root: Path, relative: str, stage: Path, *, allow_directory: bool = False) -> None:
    path = Path(relative)
    if not path.parts or path.is_absolute() or ".." in path.parts or "\0" in relative:
        raise ValueError(f"Ray Jobs input must be relative to its selected root: {relative!r}")
    source = root
    for part in path.parts:
        source /= part
        if source.is_symlink() or part.startswith("."):
            raise ValueError(
                f"Ray Jobs input cannot contain a symlink or hidden path: {relative!r}"
            )
    destination = stage / path
    if allow_directory and source.is_dir():
        for child in sorted(source.iterdir()):
            if (
                child.name.startswith(".")
                or child.name == "__pycache__"
                or child.suffix in {".pyc", ".pyo"}
            ):
                continue
            _copy_input(root, str(child.relative_to(root)), stage, allow_directory=True)
    elif source.is_file():
        destination.parent.mkdir(parents=True, exist_ok=True)
        copyfile(source, destination)
    else:
        raise ValueError(f"Ray Jobs selected input must be a regular file: {relative!r}")


def stage_job_inputs(
    stage: Path,
    scenario: ScenarioSpec,
    execution: RayJobsSDKExecution,
    runtime_env: dict[str, Any],
    *,
    scenario_file: Path | None,
    stage_files: tuple[str, ...],
) -> ScenarioSpec:
    """Prepare a scoped working directory and preserve sibling imports on workers.

    Returns:
        Scenario with any staged initial weights addressed relative to the job root.

    Raises:
        ValueError: If selected inputs are unscoped, missing or linked.
    """
    root = runtime_env.pop("working_dir", None)
    if runtime_env.get("py_modules"):
        raise ValueError("Ray Jobs source upload requires project_files or --stage, not py_modules")
    if not isinstance(stage_files, (list, tuple)) or not all(
        isinstance(file, str) for file in stage_files
    ):
        raise ValueError("Ray Jobs staged sibling files must be a sequence of relative paths")
    project_files = execution.project_files
    if execution.setup_command and execution.setup_command[:2] == ["uv", "sync"]:
        project_files = ("pyproject.toml", "uv.lock", *project_files)
    for name in dict.fromkeys(project_files):
        if Path(name).parts[:1] == (_SCENARIO_ROOT,):
            raise ValueError(f"Ray Jobs project input uses reserved path {_SCENARIO_ROOT}")
        _copy_input(Path(root or ".").resolve(strict=True), name, stage, allow_directory=True)

    if scenario_file is not None:
        source = Path(scenario_file)
        root = source.parent.resolve(strict=True)
        if source.is_symlink() or source.suffix != ".py":
            raise ValueError("Ray Jobs scenario entrypoint must be a regular .py file")
        for name in dict.fromkeys((source.name, *stage_files)):
            _copy_input(root, name, stage / _SCENARIO_ROOT)
        checkpoint = scenario.checkpoint
        if checkpoint is not None and checkpoint.source:
            path = Path(checkpoint.source)
            if not path.is_absolute() and "://" not in checkpoint.source:
                _copy_input(root, checkpoint.source, stage / _SCENARIO_ROOT)
                checkpoint = checkpoint.model_copy(update={"source": str(_SCENARIO_ROOT / path)})
                scenario = scenario.model_copy(update={"checkpoint": checkpoint})
        env_vars = runtime_env.setdefault("env_vars", {})
        existing = env_vars.get("PYTHONPATH")
        env_vars["PYTHONPATH"] = os.pathsep.join(
            (_SCENARIO_ROOT, existing) if existing else (_SCENARIO_ROOT,)
        )
    elif stage_files:
        raise ValueError("Ray Jobs staged sibling files require a scenario entrypoint")

    if any(stage.iterdir()):
        runtime_env["working_dir"] = str(stage)
    else:
        runtime_env.pop("excludes", None)
    return scenario
