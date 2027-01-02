"""Resolve the existing training and tracking outputs for a named CLI run."""

from __future__ import annotations

import os
import pickle
import zipfile
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING
from uuid import uuid4

from nexuml.core.log_paths import resolve_logs_file_uri, resolve_logs_root

if TYPE_CHECKING:
    from nexuml.core.types import LoggingSpec, ScenarioSpec

_RANK_CONFIG = "NEXUML_NAMED_RUN_RANK_CONFIG"


def resolve_run_checkpoint(root: Path) -> Path:
    """Find the most advanced complete trainer checkpoint in a named run.

    Checkpoints and immutable step screens inside the run are trusted, like an
    explicit ``--trainer-checkpoint``. Other artifacts are never deserialized.

    Returns:
        The checkpoint to continue.

    Raises:
        ValueError: If no complete checkpoint is available or the selection is ambiguous.
    """
    import torch

    from nexuml.training.checkpoint_io import verify_checkpoint_archive

    root = root.expanduser()
    directory = root / ".experiments" / "checkpoints"
    screens = directory.with_name("screens")

    candidates = []
    paths = sorted(directory.glob("*.ckpt")) + sorted(screens.glob("step-*.ckpt"))
    for path in paths:
        if not path.is_file():
            continue
        try:
            verify_checkpoint_archive(path)
            checkpoint = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
            if not isinstance(checkpoint, dict):
                continue
            step, epoch = checkpoint.get("global_step"), checkpoint.get("epoch")
            hparams = checkpoint.get("hyper_parameters")
            if (
                type(step) is not int
                or type(epoch) is not int
                or step < 0
                or epoch < 0
                or not isinstance(hparams, dict)
                or not hparams.get("scenario")
                or not isinstance(checkpoint.get("state_dict"), dict)
                or not isinstance(checkpoint.get("loops"), dict)
                or not isinstance(checkpoint.get("optimizer_states"), list)
                or "pytorch-lightning_version" not in checkpoint
                or (path.parent == screens and path.stem != f"step-{step}")
            ):
                continue
            callbacks = checkpoint.get("callbacks") or {}
            best_paths = (
                {
                    Path(state["best_model_path"]).name
                    for key, state in callbacks.items()
                    if "ModelCheckpoint" in str(key)
                    and isinstance(state, dict)
                    and isinstance(state.get("best_model_path"), str)
                    and state["best_model_path"]
                }
                if isinstance(callbacks, dict)
                else set()
            )
            candidates.append(((step, epoch), path, best_paths))
        except (
            EOFError,
            OSError,
            RuntimeError,
            ValueError,
            pickle.UnpicklingError,
            zipfile.BadZipFile,
        ):
            # A write interrupted mid-checkpoint must not hide an earlier one.
            continue

    if not candidates:
        raise ValueError(
            f"No complete trainer checkpoint found in {directory}. "
            "Pass a complete checkpoint with --trainer-checkpoint; a policy is not a checkpoint."
        )
    progress = max(candidate[0] for candidate in candidates)
    latest = [candidate for candidate in candidates if candidate[0] == progress]
    screen = next((candidate for candidate in latest if candidate[1].parent == screens), None)
    if screen and len(latest) > 1:
        screen_members = _checkpoint_tensor_members(screen[1])
        if all(
            _checkpoint_tensor_members(candidate[1]) == screen_members
            for candidate in latest
            if candidate is not screen
        ):
            latest.remove(screen)
    if len(latest) == 1:
        return latest[0][1]

    last = next((candidate for candidate in latest if candidate[1].name == "last.ckpt"), None)
    if last and len(latest) == 2:
        named = next(candidate[1] for candidate in latest if candidate is not last)
        if named.name in last[2] and _checkpoint_tensor_members(last[1]) == (
            _checkpoint_tensor_members(named)
        ):
            return last[1]
    raise ValueError(
        f"Ambiguous trainer checkpoints at step {progress[0]}, epoch {progress[1]} in "
        f"{directory}: {', '.join(str(candidate[1]) for candidate in latest)}. "
        "Choose one explicitly with --trainer-checkpoint."
    )


def _checkpoint_tensor_members(path: Path) -> dict[str, tuple[int, int]]:
    # Lightning can write the same update with different callback and progress metadata.
    with zipfile.ZipFile(path) as archive:
        return {
            entry.filename.split("/", 1)[1]: (entry.file_size, entry.CRC)
            for entry in archive.infolist()
            if "/data/" in entry.filename
        }


def verify_explicit_checkpoint(path: Path) -> None:
    """Check a local trainer archive, including current progress for named aliases.

    Raises:
        ValueError: If the checkpoint is unreadable, stale, incomplete or ambiguous.
    """
    from nexuml.training.checkpoint_io import verify_checkpoint_archive

    path = path.expanduser()
    experiment = path.parent.parent
    if (
        path.name != "last.ckpt"
        or path.parent.name != "checkpoints"
        or experiment.name != ".experiments"
    ):
        verify_checkpoint_archive(path)
        return
    latest = resolve_run_checkpoint(experiment.parent)
    if path != latest:
        raise ValueError(f"{path} is stale or incomplete; pass the verified checkpoint {latest}")


def local_rank_scenario() -> ScenarioSpec | None:
    """Load the launching process's output settings on a local Lightning child.

    Returns:
        The shared scenario for a subprocess rank, or no scenario for the launcher.
    """
    owner, _, filename = os.environ.get(_RANK_CONFIG, "").partition(":")
    if owner != str(os.getppid()) or os.environ.get("LOCAL_RANK", "0") == "0":
        return None

    from nexuml.core.config import ResolvedConfig

    return ResolvedConfig.load(Path(filename)).to_scenario()


@contextmanager
def local_rank_config(scenario: ScenarioSpec) -> Generator[None]:
    """Share the already claimed paths when Lightning relaunches the CLI."""
    if not scenario.run_dir:
        yield
        return

    from nexuml.core.config import ResolvedConfig

    with TemporaryDirectory(prefix=".ranks-", dir=Path(scenario.run_dir) / ".experiments") as temp:
        path = Path(temp) / "scenario.yaml"
        ResolvedConfig.from_scenario(scenario).save(path)
        previous = os.environ.get(_RANK_CONFIG)
        os.environ[_RANK_CONFIG] = f"{os.getpid()}:{path}"
        try:
            yield
        finally:
            if previous is None:
                os.environ.pop(_RANK_CONFIG, None)
            else:
                os.environ[_RANK_CONFIG] = previous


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
    from nexuml.core.types import ExportSpec

    scenario.validate_model_persistence()
    if resumed and not scenario.save_model_artifacts:
        raise ValueError("Save-free training does not resume a trainer checkpoint")
    if scenario.save_model_artifacts and (
        scenario.policy is not None or scenario.checkpoint_policy is not None
    ):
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
