"""Resolve the existing training and tracking outputs for a named CLI run."""

from pathlib import Path
from uuid import uuid4

from nexuml.core.log_paths import resolve_logs_file_uri, resolve_logs_root
from nexuml.core.types import ExportSpec, LoggingSpec, ScenarioSpec


def run_logging(logging: LoggingSpec | None, root: Path) -> LoggingSpec | None:
    """Keep local output paths under the named run.

    Returns:
        Logging settings with relative paths resolved, or no logging settings.
    """
    if logging is None:
        return None

    from nexuml.tracking.logger import _normalize_mlflow_tracking_uri

    logging = logging.model_copy(deep=True)
    if logging.tensorboard is not None:
        logging.tensorboard.log_dir = str(resolve_logs_root(logging.tensorboard.log_dir, root=root))
    if logging.dvclive is not None:
        logging.dvclive.dir = str(resolve_logs_root(logging.dvclive.dir, root=root))
    if logging.diagram is not None:
        logging.diagram.output_dir = str(resolve_logs_root(logging.diagram.output_dir, root=root))
    logging.temp_artifact_dir = str(resolve_logs_root(logging.temp_artifact_dir, root=root))
    if logging.mlflow is not None:
        mlflow = logging.mlflow
        mlflow.tracking_uri = _normalize_mlflow_tracking_uri(mlflow.tracking_uri, root=root)
        location = mlflow.artifact_location
        if location:
            if location.startswith("file:"):
                mlflow.artifact_location = resolve_logs_file_uri(location, root=root)
            elif "://" not in location:
                mlflow.artifact_location = resolve_logs_root(location, root=root).resolve().as_uri()
    return logging


def configure_run(scenario: ScenarioSpec, root: Path, *, resumed: bool) -> None:
    """Claim a fresh run and resolve its outputs without changing input paths.

    Raises:
        FileExistsError: If a fresh directory or an export destination is already in use.
        ValueError: If export requests resolve to the same destination.
    """
    if scenario.policy is not None or scenario.checkpoint_policy is not None:
        if not any(request.kind == "train_package" for request in scenario.exports):
            scenario.exports = [*scenario.exports, ExportSpec()]

    outputs = set()
    for request in scenario.exports:
        output = Path(request.output or "exported_model").expanduser()
        if not output.is_absolute():
            output = root / ("policy" if request.kind == "train_package" else output)
        if resumed and output.parent == root and output.name.startswith("policy-resume-"):
            output = root / "policy"
        if output.exists():
            if not resumed or request.kind != "train_package":
                raise FileExistsError(f"Export destination already exists: {output}")
            output = output.with_name(f"{output.name}-resume-{uuid4().hex[:8]}")
        if output in outputs:
            raise ValueError(f"Multiple exports target {output}; give each an explicit destination")
        outputs.add(output)
        request.output = str(output)

    if not resumed:
        root.mkdir(parents=True, exist_ok=True)
        if any(root.iterdir()):
            raise FileExistsError(f"Run directory already holds results: {root}")
        # mkdir on the shared destination is the atomic claim, even for an empty root.
        (root / ".experiments").mkdir()

    scenario.run_dir = str(root)
    scenario.logging = run_logging(scenario.logging, root)
    for callback in scenario.callbacks:
        for key in ("dirpath", "filepath"):
            if isinstance(value := callback.kwargs.get(key), str):
                callback.kwargs[key] = str(resolve_logs_root(value, root=root))
