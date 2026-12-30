"""Thin Ray Train execution for the canonical NexuML Lightning session."""

from __future__ import annotations

import os
from collections.abc import Mapping
from contextlib import ExitStack
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, cast
from uuid import uuid4

import lightning as L

from nexuml.core.serialization import lower_model, restore_model_data
from nexuml.core.types import ReinforcementLearningSpec, ScenarioSpec, StrategySpec
from nexuml.execution.definitions import RayClusterExecution, RayClusterTarget
from nexuml.execution.semantics import ExecutionError, ensure_distributed_semantics


class RayExecutionError(ExecutionError):
    """Ray placement cannot preserve the requested execution semantics."""


def _ensure_distributed_semantics(scenario: ScenarioSpec) -> None:
    try:
        ensure_distributed_semantics(scenario)
    except ExecutionError as error:
        raise RayExecutionError(str(error)) from error


def _ray_strategy(config: str | StrategySpec) -> Any:
    """Map the NexuML strategy to Ray's official Lightning strategy.

    Returns:
        Ray Lightning strategy instance.

    Raises:
        RayExecutionError: If Ray is unavailable or the strategy is unsupported.
    """
    if isinstance(config, StrategySpec):
        return config.build()

    try:
        from ray.train.lightning import RayDDPStrategy, RayDeepSpeedStrategy, RayFSDPStrategy
    except ImportError as error:
        raise RayExecutionError(
            "Ray execution requires nexuml[classic] or nexuml[robotics]"
        ) from error

    if config in {"auto", "ddp"}:
        return RayDDPStrategy()
    if config == "fsdp":
        return RayFSDPStrategy()
    if config == "deepspeed":
        return RayDeepSpeedStrategy()
    raise RayExecutionError(
        "Ray supports training.strategy values 'auto', 'ddp', 'fsdp', or 'deepspeed', "
        f"or a typed strategy(...); got {config!r}"
    )


def _prepare_session_trainer(session: Any) -> L.Trainer:
    """Build and attach the Ray-aware Lightning Trainer.

    Returns:
        Trainer prepared by Ray for the current worker.

    Raises:
        RayExecutionError: If the Ray Lightning integration is unavailable.
    """
    try:
        from ray.train.lightning import (
            RayLightningEnvironment,
            RayTrainReportCallback,
            prepare_trainer,
        )
    except ImportError as error:
        raise RayExecutionError(
            "Ray execution requires nexuml[classic] or nexuml[robotics]"
        ) from error

    training = session.scenario.training
    reinforcement = isinstance(training, ReinforcementLearningSpec)
    if reinforcement and training.algorithm.requires_single_learner:
        # Ray owns placement. Even one-rank DDP expects gradients during replay warm-up.
        return session.build_trainer()
    callbacks = list(session.trainer_callbacks)
    if not reinforcement:
        callbacks.append(RayTrainReportCallback())
    max_epochs = -1 if reinforcement else training.max_epochs
    resolved_accelerator = (
        session.accelerator if session.accelerator != "auto" else training.accelerator
    )

    trainer = L.Trainer(
        max_epochs=max_epochs,
        max_steps=-1 if reinforcement else (training.max_steps or -1),
        accumulate_grad_batches=1 if reinforcement else training.accumulate_grad_batches,
        accelerator=resolved_accelerator,
        devices="auto",
        strategy=_ray_strategy(training.strategy),
        plugins=[RayLightningEnvironment()],
        precision=training.precision,
        default_root_dir=str(session.log_dir),
        enable_progress_bar=session.enable_progress_bar,
        enable_model_summary=False,
        logger=session.trainer_loggers,
        callbacks=callbacks,
        num_sanity_val_steps=0 if reinforcement or max_epochs == 0 else 2,
        use_distributed_sampler=not reinforcement,
        log_every_n_steps=1,
    )
    prepared = prepare_trainer(trainer)
    session._trainer = prepared
    return prepared


def _final_metrics(result: Any) -> dict[str, float | int]:
    """Flatten final NexuML metrics into Ray's scalar result payload.

    Returns:
        Scalar validation, test, and evaluation metrics.
    """
    metrics: dict[str, float | int] = {}
    for prefix, rows in (
        ("val", getattr(result, "validation_results", ())),
        ("test", getattr(result, "test_results", ())),
    ):
        if not rows:
            continue
        row = rows[-1]
        if not isinstance(row, Mapping):
            continue
        for key, value in row.items():
            name = str(key)
            metric_key = name if name.startswith(f"{prefix}/") else f"{prefix}/{name}"
            if isinstance(value, bool):
                metrics[metric_key] = int(value)
            elif isinstance(value, (int, float)):
                metrics[metric_key] = value

    evaluation = getattr(result, "eval_algorithm_results", {})
    if isinstance(evaluation, Mapping):
        for key, value in evaluation.items():
            if isinstance(value, bool):
                metrics[str(key)] = int(value)
            elif isinstance(value, (int, float)):
                metrics[str(key)] = value
    metrics.update(getattr(result, "interaction_results", {}))
    metrics.setdefault("nexuml/completed", 1)
    return metrics


def train_loop_per_worker(config: dict[str, Any]) -> None:
    """Run one Ray worker through the normal NexuML session lifecycle.

    Raises:
        RayExecutionError: If Ray Train is unavailable in the worker environment.
    """
    try:
        import ray.train as train
    except ImportError as error:
        raise RayExecutionError(
            "Ray execution requires nexuml[classic] or nexuml[robotics]"
        ) from error

    from nexuml.training.lightning import NexuSession

    scenario = ScenarioSpec.model_validate(restore_model_data(config["scenario"], ScenarioSpec))
    if isinstance(scenario.training, ReinforcementLearningSpec):
        _train_rl_worker(
            train, scenario, config.get("trainer_checkpoint"), config.get("spectator_port")
        )
        return
    session = NexuSession.from_scenario(
        scenario,
        enable_loggers=train.get_context().get_world_rank() == 0,
    )
    _prepare_session_trainer(session)
    result = session.run()
    train.report(_final_metrics(result))


def _train_rl_worker(
    train: Any, scenario: ScenarioSpec, checkpoint_ref: Any, spectator_port: int | None = None
) -> None:
    from nexuml.execution.artifacts import export_requests
    from nexuml.training.lightning import NexuSession
    from nexuml.training.reinforcement import NexuRLLightningModule

    assert scenario.interaction is not None
    assert isinstance(scenario.training, ReinforcementLearningSpec)
    environment = scenario.interaction.environment
    environment.validate_ray_train(collector_backend=scenario.training.collector.backend)
    with ExitStack() as resources:
        trainer_checkpoint = None
        checkpoint = train.get_checkpoint()
        if checkpoint is not None:
            directory = resources.enter_context(checkpoint.as_directory())
            trainer_checkpoint = str(Path(directory) / "checkpoint.ckpt")
        elif checkpoint_ref is not None:
            import ray

            directory = resources.enter_context(TemporaryDirectory(prefix="nexuml-ray-resume-"))
            target = Path(directory) / "checkpoint.ckpt"
            target.write_bytes(ray.get(checkpoint_ref))
            trainer_checkpoint = str(target)
        session = NexuSession.from_scenario(
            scenario,
            enable_loggers=train.get_context().get_world_rank() == 0,
            trainer_checkpoint=trainer_checkpoint,
            **({"spectator_port": spectator_port} if spectator_port is not None else {}),
        )
        trainer = _prepare_session_trainer(session)
        session._log_run_metadata_artifacts()
        resources.enter_context(environment.rollout_scope())
        result = session.run()
        module = result.lightning_module
        assert isinstance(module, NexuRLLightningModule)
        metrics = _final_metrics(result)
        metrics.update(
            {
                "train/rl/frames": int(module.frames),
                "train/rl/batches": int(module.batches),
                "train/rl/optimizer_steps": trainer.global_step,
            }
        )
        with TemporaryDirectory(prefix="nexuml-ray-rl-") as directory:
            path = Path(directory) / "checkpoint.ckpt"
            trainer.save_checkpoint(path)
            with module._rank_guard("export"):
                if trainer.is_global_zero:
                    result.artifacts.extend(export_requests(result, scenario.exports, str(path)))
            checkpoint = (
                train.Checkpoint.from_directory(directory) if trainer.is_global_zero else None
            )
            train.report(metrics, checkpoint=checkpoint)


def _scaling_config(execution: RayClusterExecution) -> Any:
    """Build Ray's native placement configuration.

    Returns:
        Ray ``ScalingConfig`` matching the execution specification.

    Raises:
        RayExecutionError: If Ray Train is unavailable.
    """
    try:
        from ray.train import ScalingConfig
    except ImportError as error:
        raise RayExecutionError(
            "Ray execution requires nexuml[classic] or nexuml[robotics]"
        ) from error

    resources = dict(execution.resources_per_worker)
    return ScalingConfig(
        num_workers=cast(Any, execution.workers),
        use_gpu=resources.get("GPU", 0) > 0,
        resources_per_worker=resources,
    )


def _run_config(
    scenario: ScenarioSpec,
    execution: RayClusterExecution,
    worker_runtime_env: dict[str, Any],
    run_name: str | None = None,
) -> Any:
    """Build Ray's native run configuration.

    Returns:
        Ray ``RunConfig`` with NexuML's run name and storage path.

    Raises:
        RayExecutionError: If Ray Train is unavailable.
    """
    try:
        from ray.train import RunConfig
    except ImportError as error:
        raise RayExecutionError(
            "Ray execution requires nexuml[classic] or nexuml[robotics]"
        ) from error

    storage_path = execution.storage_path
    endpoint = os.getenv("AWS_ENDPOINT_URL_S3") or os.getenv("AWS_ENDPOINT_URL")
    storage_filesystem = None
    if storage_path and storage_path.startswith("s3://") and endpoint:
        from pyarrow.fs import S3FileSystem

        scheme, separator, endpoint_override = endpoint.partition("://")
        if not separator:
            scheme = "https"
            endpoint_override = endpoint
        access_key = os.getenv("AWS_ACCESS_KEY_ID")
        secret_key = os.getenv("AWS_SECRET_ACCESS_KEY")
        anonymous = access_key == secret_key == "anonymous"
        storage_filesystem = S3FileSystem(
            access_key=None if anonymous else access_key,
            secret_key=None if anonymous else secret_key,
            session_token=os.getenv("AWS_SESSION_TOKEN"),
            anonymous=anonymous,
            region=os.getenv("AWS_REGION", os.getenv("AWS_DEFAULT_REGION")),
            scheme=scheme,
            endpoint_override=endpoint_override.rstrip("/"),
            background_writes=False,
        )
        storage_path = storage_path.removeprefix("s3://").partition("?")[0]

    return cast(Any, RunConfig)(
        name=run_name or scenario.name,
        storage_path=storage_path,
        storage_filesystem=storage_filesystem,
        worker_runtime_env=worker_runtime_env,
    )


def _connect(execution: RayClusterExecution) -> dict[str, Any]:
    """Connect to the configured existing cluster without wrapping Ray Jobs.

    Returns:
        Runtime environment shared by the Ray Client server and Train workers.

    Raises:
        RayExecutionError: If Ray is unavailable.
    """
    try:
        import ray
    except ImportError as error:
        raise RayExecutionError(
            "Ray execution requires nexuml[classic] or nexuml[robotics]"
        ) from error

    if os.getenv("AWS_ENDPOINT_URL_S3") or os.getenv("AWS_ENDPOINT_URL"):
        os.environ.setdefault("AWS_REQUEST_CHECKSUM_CALCULATION", "WHEN_REQUIRED")
        os.environ.setdefault("AWS_RESPONSE_CHECKSUM_VALIDATION", "WHEN_REQUIRED")

    env_vars = {
        name: os.environ[name]
        for name in (
            "AWS_ACCESS_KEY_ID",
            "AWS_SECRET_ACCESS_KEY",
            "AWS_SESSION_TOKEN",
            "AWS_DEFAULT_REGION",
            "AWS_REGION",
            "AWS_ENDPOINT_URL",
            "AWS_ENDPOINT_URL_S3",
            "AWS_CA_BUNDLE",
            "AWS_REQUEST_CHECKSUM_CALCULATION",
            "AWS_RESPONSE_CHECKSUM_VALIDATION",
        )
        if name in os.environ
    }
    runtime_env: dict[str, Any] = {
        "env_vars": {
            "RAY_ENABLE_UV_RUN_RUNTIME_ENV": "0",
            "RAY_TRAIN_V2_ENABLED": "1",
            "RAY_TRAIN_WORKER_GROUP_START_TIMEOUT_S": "600",
            "TIMEOUT_FOR_SPECIFIC_SERVER_S": "600",
            **env_vars,
        }
    }
    working_dir = execution.target.working_dir
    if working_dir:
        runtime_env["working_dir"] = working_dir
    if execution.target.py_executable:
        runtime_env["py_executable"] = execution.target.py_executable
    if not ray.is_initialized():
        address = execution.target.address
        if address == "auto" and os.getenv("RAY_ADDRESS"):
            address = RayClusterTarget(address=os.environ["RAY_ADDRESS"]).address
        ray.init(address=address, runtime_env=runtime_env)
    else:
        raise RayExecutionError(
            "Ray is already connected. Shut down the caller-owned runtime before selecting "
            "a cluster; NexuML will not silently reuse an unverified target."
        )
    return dict(ray.get_runtime_context().runtime_env)


def run_ray(
    scenario: ScenarioSpec,
    *,
    trainer_checkpoint: str | Path | None = None,
    spectator_port: int | None = None,
) -> Any:
    """Execute one resolved scenario with Ray Train and return Ray's native Result.

    Returns:
        The ``ray.train.Result`` returned by ``TorchTrainer.fit``.

    Raises:
        RayExecutionError: If the scenario cannot be executed safely with Ray or
            Ray dependencies are unavailable.
    """
    execution = scenario.execution
    if not isinstance(execution, RayClusterExecution):
        raise RayExecutionError("run_ray requires the registered ray-cluster execution definition")

    _ensure_distributed_semantics(scenario)
    execution.preflight(scenario)
    reinforcement = isinstance(scenario.training, ReinforcementLearningSpec)
    if spectator_port is not None and not reinforcement:
        raise RayExecutionError("Watching requires a reinforcement-learning scenario")
    if trainer_checkpoint is not None and not reinforcement:
        raise RayExecutionError("Ray Train checkpoint input is supported for RL only")
    if trainer_checkpoint is not None and not Path(trainer_checkpoint).is_file():
        raise RayExecutionError("Ray Train requires a readable local trainer checkpoint file")
    runtime_env = _connect(execution)
    try:
        from ray.train.torch import TorchConfig, TorchTrainer
    except ImportError as error:
        raise RayExecutionError(
            "Ray execution requires nexuml[classic] or nexuml[robotics]"
        ) from error

    run_name = f"{scenario.name}-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-{uuid4().hex[:8]}"
    worker_config: dict[str, Any] = {"scenario": lower_model(scenario)}
    torch_config = None
    if reinforcement:
        if spectator_port is not None:
            worker_config["spectator_port"] = spectator_port
        assert isinstance(scenario.training, ReinforcementLearningSpec)
        spec = scenario.policy_evaluation
        evaluator = (spec.process or spec.ray) if spec is not None else None
        timeout = max(180, int(evaluator.timeout_s) + 30) if evaluator else 180
        torch_config = TorchConfig(timeout_s=timeout)
        if trainer_checkpoint is not None:
            import ray

            worker_config["trainer_checkpoint"] = ray.put(Path(trainer_checkpoint).read_bytes())
    trainer = TorchTrainer(
        train_loop_per_worker=train_loop_per_worker,
        train_loop_config=worker_config,
        scaling_config=_scaling_config(execution),
        run_config=_run_config(scenario, execution, runtime_env, run_name),
        torch_config=torch_config,
    )
    return trainer.fit()


__all__ = [
    "RayExecutionError",
    "run_ray",
    "train_loop_per_worker",
]
