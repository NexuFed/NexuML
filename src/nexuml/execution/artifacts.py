"""Requested exports reuse existing NexuML export functions and native results."""

from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any


def export_adapted_policy(
    factory: Any, source: Any, output: Path, *, checkpoint: Path | None = None
) -> Path:
    """Export a checkpoint or fitted module through the recipe's policy adapter.

    Returns:
        The exported policy directory.

    Raises:
        TypeError: If the adapter builds something other than a compiled policy.
    """
    from nexuml.core.export import export_package
    from nexuml.core.policy import CompiledPolicy

    policy = factory.build(source)
    if not isinstance(policy, CompiledPolicy):
        raise TypeError("The checkpoint policy factory must return a CompiledPolicy")
    return export_package(
        policy,
        output,
        lightning_module=None if isinstance(source, Path) else source,
        checkpoint_path=checkpoint,
    )


def export_checkpoint_policy(
    checkpoint: Path, output: Path, *, scenario: Any = None
) -> Path | None:
    """Export a policy without training inputs.

    Returns:
        The package path, or None if the supplied scenario needs pipeline export.
    """
    from nexuml.core.export import export_package
    from nexuml.training.lightning import (
        create_runtime_artifacts_from_trainer_checkpoint,
        load_scenario_from_trainer_checkpoint,
    )

    saved = (
        scenario
        if scenario is not None and scenario.checkpoint_policy
        else load_scenario_from_trainer_checkpoint(checkpoint, fallback=scenario)
    )
    offline = getattr(saved, "offline_policy", None) is not None
    if not offline and saved.checkpoint_policy is not None:
        return export_adapted_policy(
            saved.checkpoint_policy, checkpoint, output, checkpoint=checkpoint
        )
    if scenario is not None and not (offline or saved.run_dir and saved.policy is not None):
        return None

    runtime = create_runtime_artifacts_from_trainer_checkpoint(
        checkpoint, scenario=saved, require_policy=True
    )
    assert runtime.policy is not None
    return export_package(
        runtime.policy,
        output,
        checkpoint_path=checkpoint,
        source_metadata={"source": {"checkpoint": str(checkpoint)}}
        if scenario is not None and not offline
        else None,
    )


def fitted_export_source(scenario: Any, pipeline: Any, policy: Any) -> Any:
    """Assemble a deferred offline policy only for export.

    Returns:
        The fitted policy, or the pipeline for non-policy models.
    """
    if policy is not None:
        return policy
    if getattr(scenario, "offline_policy", None) is not None:
        from nexuml.evaluation.policy import load_offline_policy

        return load_offline_policy(scenario, pipeline.state_dict())
    return pipeline


def export_local_training(result: Any, scenario: Any) -> list[dict[str, str]]:
    """Write one export after the required ranks participate in checkpointing.

    Returns:
        Artifact references on the exporting rank, or none on non-owner ranks.
    """
    from nexuml.training.reinforcement import NexuRLLightningModule

    module = result.lightning_module
    requests = scenario.exports
    reinforcement = isinstance(module, NexuRLLightningModule)
    if not (
        reinforcement or scenario.run_dir or scenario.checkpoint_policy or scenario.offline_policy
    ):
        return export_requests(result, requests)

    trainer = result.trainer
    if trainer.world_size == 1:
        return export_requests(result, requests)
    temp = (
        TemporaryDirectory(prefix=".nexuml-export-", dir=scenario.run_dir)
        if trainer.is_global_zero
        else nullcontext()
    )
    with temp as directory:
        checkpoint = None
        if any(request.kind == "train_package" for request in requests):
            checkpoint = trainer.strategy.broadcast(
                str(Path(directory) / "checkpoint.ckpt") if directory is not None else None
            )
            trainer.save_checkpoint(checkpoint)
        with module._rank_guard("export") if reinforcement else nullcontext():
            if trainer.is_global_zero:
                return export_requests(result, requests, checkpoint)
    return []


def export_requests(
    source: Any, requests: list[Any], checkpoint: str | None = None
) -> list[dict[str, str]]:
    """Export configured formats from the actual pipeline/trainer.

    Returns:
        Existing-format local artifact references, not invented remote downloads.
    """
    from nexuml.core.export import export_onnx, export_package, export_safetensors

    artifacts = []
    for request in requests:
        output = Path(request.output or "exported_model")
        if request.kind == "train_package":
            scenario = getattr(source.lightning_module, "scenario", None)
            factory = getattr(scenario, "checkpoint_policy", None)
            if factory is None or getattr(scenario, "offline_policy", None) is not None:
                path = export_package(
                    fitted_export_source(
                        scenario, source.pipeline, getattr(source, "policy", None)
                    ),
                    output,
                    lightning_module=source.lightning_module,
                    trainer=source.trainer if checkpoint is None else None,
                    checkpoint_path=checkpoint,
                )
            else:
                path = export_adapted_policy(
                    factory,
                    source.lightning_module,
                    output,
                    checkpoint=Path(checkpoint) if checkpoint else None,
                )
            paths = [file for file in path.rglob("*") if file.is_file()]
        elif request.kind == "safetensors":
            path = export_safetensors(
                source.pipeline, output, include=request.include, exclude=request.exclude
            )
            paths = [path, path.with_suffix(".json")]
        else:
            paths = [export_onnx(source.pipeline, output)]
        artifacts.extend({"path": str(path.resolve()), "kind": request.kind} for path in paths)
    return artifacts
