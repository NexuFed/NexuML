"""Lightning-based training backend for NexuML."""

from __future__ import annotations

import builtins
import io
import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
import random
from typing import TYPE_CHECKING, Any, cast

import lightning as L
import numpy as np
import torch
import yaml
from tensordict import TensorDict

from nexuml.core.compiler import compile
from nexuml.core.log_paths import resolve_logs_root
from nexuml.core.pipeline import CompiledPipeline
from nexuml.core.policy import CompiledPolicy
from nexuml.core.serialization import lower_model, restore_model_data
from nexuml.core.types import (
    AutoBatchSizeSpec,
    EpisodeSamplingSpec,
    EpisodeView,
    EvalAlgorithmSpec,
    PolicyEvaluationSpec,
    ReinforcementLearningSpec,
    ScenarioSpec,
    StrategySpec,
    TrainingSpec,
)
from nexuml.data.auto_batch import resolve_with_probe
from nexuml.data.dataset import NexuDataset
from nexuml.data.export import export_data_module
from nexuml.data.exported import ExportedDataset
from nexuml.data.module import NexuDataModule
from nexuml.evaluation.algorithm import EvalAlgorithm
from nexuml.evaluation.registry import create_algorithm
from nexuml.training.reinforcement import NexuRLLightningModule

if TYPE_CHECKING:
    from nexuml.interaction.task_sampling import EnvironmentSamplingSpec
    from nexuml.training.local_fit import (
        EpisodeAssignment,
        FitBudget,
        FitHistory,
        FitOverrides,
        FitPlan,
        LocalAssignment,
        LocalFitResult,
        NumericalStart,
        ProximalObjective,
        SampleAssignment,
        SampleMetadata,
        ScenarioDescription,
        SnapshotEvaluation,
    )

logger = logging.getLogger("lightning.pytorch.nexuml.training")
AdditionalObjective = Callable[[Mapping[str, torch.nn.Parameter]], torch.Tensor]

# Enable Tensor Cores on Ampere+ GPUs (suppresses the "trade-off precision for performance" tip)
if torch.cuda.is_available():
    torch.set_float32_matmul_precision("medium")


class NexuLightningModule(L.LightningModule):
    """Lightning module wrapping a CompiledPipeline."""

    snapshot_port: int | None = None
    _pending_snapshot = None
    _last_snapshot_step = 0

    def __init__(
        self,
        pipeline: CompiledPipeline | None = None,
        scenario: ScenarioSpec | dict[str, Any] | None = None,
        runtime_metadata: dict[str, Any] | None = None,
    ):
        super().__init__()
        if scenario is not None and not isinstance(scenario, ScenarioSpec):
            scenario = ScenarioSpec.model_validate(restore_model_data(scenario, ScenarioSpec))
        if pipeline is None:
            if scenario is None:
                raise ValueError("Either 'pipeline' or 'scenario' must be provided.")
            pipeline = compile(scenario)

        self.pipeline = pipeline
        self.scenario = scenario
        self.fit_device: str | None = None
        self.additional_objective: AdditionalObjective | None = None
        self.optimizer_history = None
        self.capture_batch_losses = False
        self.sample_batch_losses = {}
        self._eval_results: dict[str, float] = {}
        self._stage_metric_results: dict[str, dict[str, float]] = {"val": {}, "test": {}}
        self._resume_rng: dict[str, Any] | None = None
        self._evaluation_algorithms = self._instantiate_evaluation_algorithms(
            scenario.evaluation.algorithms if scenario is not None else []
        )
        self.save_hyperparameters(
            {
                "scenario": lower_model(scenario) if scenario is not None else None,
                "runtime_metadata": runtime_metadata or {},
            }
        )

    def forward(
        self, x: TensorDict, y: TensorDict | None = None
    ) -> tuple[TensorDict, TensorDict | None]:
        return self.pipeline(x, y)

    def forward_until(
        self,
        x: TensorDict,
        y: TensorDict | None = None,
        *,
        x_keys: Sequence[str] | None = None,
        y_keys: Sequence[str] | None = None,
    ) -> tuple[TensorDict, TensorDict | None]:
        return self.pipeline.forward_until(x, y, x_keys=x_keys, y_keys=y_keys)

    def _compute_loss(
        self, x: TensorDict, *, prefix_components: bool = False
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Aggregate weighted losses from pipeline output.

        Returns:
            Tuple of ``(loss, loss_dict)`` where *loss* is the weighted sum
            tensor and *loss_dict* maps loss names to their scalar values.
        """
        losses: list[torch.Tensor] = []
        loss_dict: dict[str, float] = {}

        for loss_key, weight in self.pipeline.loss_keys.items():
            if loss_key in x.keys():
                val_tensor = cast(torch.Tensor, x[loss_key])
                if val_tensor.dim() == 0:
                    losses.append(weight * val_tensor)
                else:
                    losses.append(weight * val_tensor.mean())
                name = f"loss/{loss_key}" if prefix_components else loss_key
                loss_dict[name] = (
                    val_tensor.item() if val_tensor.dim() == 0 else val_tensor.mean().item()
                )

        if not losses:
            loss = torch.tensor(0.0, device=self.device, requires_grad=True)
        else:
            loss = torch.stack(losses).sum()

        loss_dict["loss"] = loss.item()
        return loss, loss_dict

    def training_step(self, batch, batch_idx):
        x, y = batch
        x_out, y_out = self.pipeline(x, y)
        loss, loss_dict = self._compute_loss(x_out, prefix_components=self.capture_batch_losses)
        if self.additional_objective is not None:
            parameters = {
                name: parameter
                for name, parameter in self.pipeline.named_parameters()
                if parameter.requires_grad
            }
            auxiliary = self.additional_objective(parameters)
            if (
                not isinstance(auxiliary, torch.Tensor)
                or auxiliary.ndim != 0
                or not auxiliary.is_floating_point()
                or auxiliary.device != loss.device
                or not auxiliary.requires_grad
                or not torch.isfinite(auxiliary).item()
            ):
                raise ValueError(
                    "Additional objective must be a finite differentiable floating scalar "
                    "on the training device"
                )
            gradients = [
                gradient
                for gradient in torch.autograd.grad(
                    auxiliary, tuple(parameters.values()), retain_graph=True, allow_unused=True
                )
                if gradient is not None
            ]
            if not gradients or not all(
                torch.isfinite(gradient).all().item() for gradient in gradients
            ):
                raise ValueError(
                    "Additional objective must have finite gradients on authorized trainables"
                )
            loss = loss + auxiliary
            loss_dict.update({"loss/auxiliary": auxiliary.item(), "loss/total": loss.item()})

        if self.capture_batch_losses:
            if self.additional_objective is None:
                loss_dict["loss/total"] = loss_dict["loss"]
            self.sample_batch_losses = loss_dict.copy()
        for name, val in loss_dict.items():
            self.log(
                f"train/{name}",
                val,
                prog_bar=self._should_show_in_progress_bar("train", name),
            )

        # Log pipeline metrics (e.g. adaptive_scale) to tensorboard/logger
        for metric_name in self.pipeline.metric_keys:
            if metric_name not in x_out.keys():
                continue
            value = x_out[metric_name]
            scalar = value.mean() if isinstance(value, torch.Tensor) and value.dim() > 0 else value
            self.log(
                f"train/{metric_name}",
                scalar,
                on_step=True,
                on_epoch=False,
                prog_bar=self._should_show_in_progress_bar("train", metric_name),
            )

        return loss

    def validation_step(self, batch, batch_idx):
        x, y = batch
        x_out, y_out = self.pipeline(x, y)
        loss, loss_dict = self._compute_loss(x_out)

        for name, val in loss_dict.items():
            self.log(
                f"val/{name}",
                val,
                prog_bar=self._should_show_in_progress_bar("val", name),
                sync_dist=True,
                batch_size=x.batch_size[0] if x.ndim else 1,
            )
        self._log_running_pipeline_metrics("val", x_out)

        return loss

    def test_step(self, batch, batch_idx):
        x, y = batch
        x_out, y_out = self.pipeline(x, y)
        # TODO: Why does it need _attach_eval_metadata in test_step?
        x_out = self._attach_eval_metadata(x_out, x, dataloader_idx=0)
        self._run_eval_batch(x_out, y_out)
        loss, loss_dict = self._compute_loss(x_out)

        # Use the sample axis; Lightning cannot infer it from nested non-tensor metadata.
        for name, val in loss_dict.items():
            self.log(
                f"test/{name}",
                val,
                prog_bar=self._should_show_in_progress_bar("test", name),
                sync_dist=True,
                batch_size=x.batch_size[0] if x.ndim else 1,
            )
        self._log_running_pipeline_metrics("test", x_out)

        return loss

    def configure_optimizers(self):
        optimizer = self.pipeline.create_optimizer()
        history = self.optimizer_history
        state = history.optimizer_state(self.pipeline, optimizer) if history is not None else None
        scheduler = self.pipeline.create_scheduler(optimizer)
        if history is not None:
            history.restore_scheduler(scheduler, state)
        training = self.scenario.training if self.scenario is not None else None
        interval = training.scheduler.interval if isinstance(training, TrainingSpec) else "epoch"
        return [optimizer], [{"scheduler": scheduler, "interval": interval}]

    def lr_scheduler_step(self, scheduler, metric):
        if self.optimizer_history is None or self.global_step != self.trainer.max_steps:
            super().lr_scheduler_step(scheduler, metric)

    def on_fit_start(self):
        if self.scenario is not None:
            self.scenario.validate_offline_snapshots()
        self.fit_device = str(self.device)
        self.pipeline.call_layer_hook("on_fit_start")

    def on_fit_end(self):
        self._finish_snapshot(wait=True)
        self.pipeline.call_layer_hook("on_fit_end")

    def on_train_batch_end(self, outputs, batch, batch_idx):
        if self.scenario is None or not isinstance(self.scenario.training, TrainingSpec):
            return
        interval = self.scenario.training.snapshot_every_n_steps
        if not interval or not self.trainer.is_global_zero:
            return
        self._finish_snapshot(wait=False)
        step = self.global_step
        if step <= self._last_snapshot_step or step % interval:
            return
        self._last_snapshot_step = step
        spec = self.scenario.policy_evaluation
        assert spec is not None
        placement = spec.process or spec.ray
        assert placement is not None
        blocking = placement.scheduling == "blocking"
        if self._pending_snapshot is not None:
            logger.info("Skipped offline snapshot at step %d: evaluator busy", step)
            return
        from nexuml.evaluation._process import launch_snapshot

        self._pending_snapshot = launch_snapshot(
            _offline_policy(self.pipeline),
            self.scenario,
            owner=self,
            spectator_port=self.snapshot_port,
        )
        if blocking:
            self._finish_snapshot(wait=True)

    def _finish_snapshot(self, *, wait):
        if self._pending_snapshot is None:
            return
        from lightning.pytorch.utilities.exceptions import SIGTERMException
        from nexuml.tracking.logger import log_text_artifact
        import json

        def check_cancelled():
            if self.trainer.received_sigterm:
                raise SIGTERMException

        report = self._pending_snapshot.result(wait=wait, check_cancelled=check_cancelled)
        if report is None:
            return
        self.close_snapshot()
        step = report["source_training_batches"]
        logger.info("Offline policy snapshot step %d: %s", step, report["metrics"])
        if self.trainer.loggers:
            log_text_artifact(
                self.trainer.loggers,
                json.dumps(report, allow_nan=False),
                f"evaluation-step-{step:012d}.json",
            )
            for sink in self.trainer.loggers:
                sink.log_metrics(report["metrics"], step=step)

    def close_snapshot(self):
        if self._pending_snapshot is not None:
            pending, self._pending_snapshot = self._pending_snapshot, None
            pending.close()

    def on_train_epoch_end(self):
        self.pipeline.call_layer_hook("on_train_epoch_end")

    def on_validation_start(self):
        self.pipeline.call_layer_hook("on_validation_start")
        self._stage_metric_results["val"] = {}

    def on_validation_epoch_end(self):
        self.pipeline.call_layer_hook("on_validation_epoch_end")
        self._finalize_stage_metrics("val")

    def on_validation_end(self):
        self.pipeline.call_layer_hook("on_validation_end")

    def on_test_start(self):
        self.pipeline.call_layer_hook("on_test_start")
        self._stage_metric_results["test"] = {}

    def on_test_end(self):
        self.pipeline.call_layer_hook("on_test_end")

    def predict_step(self, batch, batch_idx, dataloader_idx=0):
        x, y = batch
        x_out, y_out = self.pipeline(x, y)
        return x_out

    def on_predict_start(self):
        self.pipeline.call_layer_hook("on_predict_start")

    def on_predict_end(self):
        self.pipeline.call_layer_hook("on_predict_end")

    def on_test_epoch_end(self) -> None:
        self._finalize_stage_metrics("test")
        self.pipeline.call_layer_hook("on_test_epoch_end")
        self._finalize_eval_phase()

    @property
    def evaluation_results(self) -> dict[str, float]:
        return dict(self._eval_results)

    def get_stage_metric_results(self, stage: str) -> dict[str, float]:
        return dict(self._stage_metric_results.get(stage, {}))

    @property
    def test_result_eval_metrics(self) -> dict[str, float]:
        return {
            f"test/{metric_path}": value
            for metric_path, value in self._eval_results.items()
            if self._should_show_eval_metric_in_test_results(*metric_path.split("/", 1))
        }

    def on_save_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        from nexuml.tracking.logger import mlflow_run_id

        if run_id := mlflow_run_id(getattr(self._trainer, "loggers", None)):
            checkpoint["nexuml_mlflow_run_id"] = run_id
        training = self.scenario.training if self.scenario is not None else None
        if (
            self._trainer is not None
            and self._trainer.world_size == 1
            and isinstance(training, TrainingSpec)
            and training.deterministic
        ):
            algorithm, keys, position, has_gaussian, gaussian = np.random.get_state()
            checkpoint["nexuml_fit_rng"] = {
                "python": random.getstate(),
                "numpy": (algorithm, np.asarray(keys).tolist(), position, has_gaussian, gaussian),
                "torch": torch.get_rng_state(),
                "cuda": torch.cuda.get_rng_state(self.device)
                if self.device.type == "cuda"
                else None,
            }
        checkpoint["nexuml_frozen_parameters"] = [
            name
            for name, parameter in self.pipeline.named_parameters()
            if not parameter.requires_grad
        ]
        checkpoint["nexuml_eval"] = {
            "results": dict(self._eval_results),
            "algorithms_blob": self._serialize_algorithms(),
        }
        # Persist fitted PostTrainFitLayer state (not captured by state_dict)
        from nexuml.core.post_train_layer import PostTrainFitLayer

        post_train_states: dict[str, dict] = {}
        for stage, name, layer in self.pipeline.iter_layers():
            if isinstance(layer, PostTrainFitLayer):
                key = f"{stage}/{name}"
                post_train_states[key] = {
                    "fitted": layer._fitted,
                    "state": layer._get_fit_state(),
                }
        if post_train_states:
            checkpoint["nexuml_post_train"] = post_train_states

    def on_load_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        self._resume_rng = checkpoint.get("nexuml_fit_rng")
        fit_loop = checkpoint.get("loops", {}).get("fit_loop", {})
        loaders = fit_loop.get("state_dict", {}).get("combined_loader", [])
        if self._resume_rng is not None and len(loaders) == 1:
            consumed = loaders[0].get("nexuml_consumed_batches")
            if consumed is not None:
                self._restore_epoch_position(fit_loop, consumed)
        saved = checkpoint.get("hyper_parameters", {}).get("runtime_metadata", {})
        if "parent_checkpoint" in saved:
            self.hparams["runtime_metadata"].update(
                parent_checkpoint=saved["parent_checkpoint"], load_report=saved["load_report"]
            )
            if "stage_inventory" in saved:
                self.hparams["runtime_metadata"]["stage_inventory"] = saved["stage_inventory"]
        if "nexuml_frozen_parameters" in checkpoint:
            frozen = set(checkpoint["nexuml_frozen_parameters"])
            parameters = dict(self.pipeline.named_parameters())
            if unknown := frozen - parameters.keys():
                raise ValueError(f"Checkpoint has unknown frozen parameters: {sorted(unknown)}")
            for name, parameter in parameters.items():
                parameter.requires_grad_(name not in frozen)
        state = checkpoint.get("nexuml_eval", {}) or {}
        self._eval_results = dict(state.get("results", {}))
        blob = state.get("algorithms_blob")
        if blob:
            self._evaluation_algorithms = self._deserialize_algorithms(blob)
        # Restore fitted PostTrainFitLayer state
        from nexuml.core.post_train_layer import PostTrainFitLayer

        post_train_states = checkpoint.get("nexuml_post_train") or {}
        if post_train_states:
            for stage, name, layer in self.pipeline.iter_layers():
                if isinstance(layer, PostTrainFitLayer):
                    key = f"{stage}/{name}"
                    saved = post_train_states.get(key) or {}
                    if saved.get("fitted"):
                        layer._set_fit_state(saved.get("state") or {})
                        layer._fitted = True

    @staticmethod
    def _restore_epoch_position(fit_loop: dict[str, Any], consumed: int) -> None:
        # Step caps close Lightning's epoch even if only part of the stream ran.
        epoch = fit_loop["epoch_progress"]
        if epoch["current"]["processed"] != epoch["current"]["started"]:
            return
        for progress in epoch.values():
            if consumed:
                progress["processed"] -= 1
            progress["completed"] = progress["processed"]
        if not consumed:
            # The next iterator represents a new epoch, not the finished one.
            batch = fit_loop["epoch_loop.batch_progress"]
            batch["current"] = dict.fromkeys(batch["current"], 0)
            batch["is_last_batch"] = False

    def on_train_start(self) -> None:
        if self._resume_rng is None:
            training = self.scenario.training if self.scenario is not None else None
            if (
                self.trainer.ckpt_path
                and isinstance(training, TrainingSpec)
                and training.deterministic
            ):
                logger.warning(
                    "Checkpoint has no exact training RNG state; continuation can differ"
                )
            return
        state = self._resume_rng
        random.setstate(state["python"])
        algorithm, keys, position, has_gaussian, gaussian = state["numpy"]
        np.random.set_state(
            (algorithm, np.asarray(keys, dtype=np.uint32), position, has_gaussian, gaussian)
        )
        torch.set_rng_state(state["torch"].cpu())
        if self.device.type == "cuda" and state["cuda"] is not None:
            torch.cuda.set_rng_state(state["cuda"].cpu(), device=self.device)
        self._resume_rng = None

    @classmethod
    def load_from_checkpoint(
        cls,
        checkpoint_path: Any,
        map_location: Any = None,
        hparams_file: str | Path | None = None,
        strict: bool | None = None,
        weights_only: bool | None = None,
        allow_unsafe_globals: bool = True,
        **kwargs,
    ):
        if allow_unsafe_globals and hasattr(
            torch.serialization, "get_unsafe_globals_in_checkpoint"
        ):
            unsafe_globals = set()
            for value in torch.serialization.get_unsafe_globals_in_checkpoint(str(checkpoint_path)):
                try:
                    unsafe_globals.add(_resolve_global(value))
                except Exception:
                    continue
            if unsafe_globals:
                torch.serialization.add_safe_globals(list(unsafe_globals))
        return super().load_from_checkpoint(
            checkpoint_path,
            map_location=map_location,
            hparams_file=hparams_file,
            strict=False if strict is None else strict,
            weights_only=weights_only,
            **kwargs,
        )

    def _instantiate_evaluation_algorithms(
        self,
        algorithm_specs: list[EvalAlgorithmSpec],
    ) -> list[tuple[str, EvalAlgorithm]]:
        return [
            (spec.name or spec.algorithm.component_name, create_algorithm(spec))
            for spec in algorithm_specs
        ]

    # TODO: Do we need _attach_eval_metadata?
    def _attach_eval_metadata(
        self, x_out: TensorDict, x_in: TensorDict, dataloader_idx: int = 0
    ) -> TensorDict:
        """Attach dataset metadata columns to an eval/test batch TensorDict.

        Metadata originates from a pandas DataFrame stored on the dataset object
        (``dataset.metadata``).  Each row corresponds to one sample; rows are
        identified via the integer ``sample_index`` tensor carried in *x_in*.

        Typical columns attached for DCASE scenarios:
        ``basename``, ``machine``, ``domain``, ``target``, ``section``.

        These columns are needed by grouped evaluation (e.g. per-machine AUC) where
        the grouping key comes from metadata rather than from a tensor in the batch.
        They map to ``AxisKeySpec(source="metadata")`` declarations in eval specs.

        Only available during eval/test phases (the test dataloader exposes the
        dataset with its metadata DataFrame).  Not populated during training or
        validation where sample identity is not required.

        Falls back to copying keys already present in *x_in* if ``sample_index``
        is absent (e.g. when the dataset does not expose a metadata DataFrame).

        Returns:
            The *x_out* TensorDict with metadata columns attached (if available).
        """
        from tensordict import NonTensorData

        # First: copy any direct x_in keys not already in x_out
        for key in x_in.keys():
            if key not in x_out.keys():
                try:
                    x_out[key] = x_in[key]
                except Exception:
                    pass

        # Then: if sample_index is available, do a full metadata lookup from the loader
        if "sample_index" not in x_in.keys():
            return x_out
        loader = None
        trainer = getattr(self, "_trainer", None) or getattr(self, "trainer", None)
        loaders = None
        if trainer:
            loaders = getattr(trainer, "test_dataloaders", None)
            if loaders is None:
                loaders = getattr(trainer, "predict_dataloaders", None)
        if isinstance(loaders, (list, tuple)):
            loader = loaders[dataloader_idx] if dataloader_idx < len(loaders) else None
        elif loaders is not None:
            loader = loaders
        if loader is None:
            return x_out
        meta = getattr(loader, "metadata", None)
        if meta is None:
            dataset = getattr(loader, "dataset", None)
            meta = getattr(dataset, "meta", None)
        if meta is None or (hasattr(meta, "empty") and meta.empty):
            return x_out
        if hasattr(meta, "reset_index"):
            meta = meta.reset_index(drop=True)
        try:
            indices = x_in["sample_index"].detach().cpu().reshape(-1).tolist()
            batch_meta = meta.iloc[indices].reset_index(drop=True)
            for column in batch_meta.columns:
                if column in x_out.keys():
                    continue
                values = batch_meta[column].tolist()
                try:
                    x_out[column] = torch.as_tensor(values, device=x_out.device)
                except Exception:
                    x_out[column] = NonTensorData(values, batch_size=x_out.batch_size)
        except Exception as exc:
            logger.debug("eval metadata attach skipped: %s", exc)
        return x_out

    def _run_eval_batch(self, x: TensorDict, y: TensorDict | None) -> None:
        for prefix, algorithm in self._evaluation_algorithms:
            algorithm.eval_batch(x, y)

    def _finalize_eval_phase(self) -> None:
        for prefix, algorithm in self._evaluation_algorithms:
            algorithm.eval_end()

        logger_obj = getattr(self, "loggers", None) or self.logger
        for prefix, algorithm in self._evaluation_algorithms:
            algorithm.visualize(logger_obj)

        self._eval_results = {}
        for prefix, algorithm in self._evaluation_algorithms:
            algo_results = algorithm.results()
            for key, value in algo_results.items():
                if isinstance(value, torch.Tensor):
                    if value.numel() != 1:
                        continue
                    scalar = float(value.detach().cpu().item())
                elif isinstance(value, (float, int)):
                    scalar = float(value)
                else:
                    continue
                self._eval_results[f"{prefix}/{key}"] = scalar
                self.log(
                    f"eval/{prefix}/{key}",
                    scalar,
                    on_step=False,
                    on_epoch=True,
                    prog_bar=False,
                    logger=bool(self.logger),
                    sync_dist=True,
                )
                if self._should_show_eval_metric_in_test_results(prefix, key):
                    self.log(
                        f"test/{prefix}/{key}",
                        scalar,
                        on_step=False,
                        on_epoch=True,
                        prog_bar=False,
                        logger=bool(self.logger),
                        sync_dist=True,
                    )
        self._eval_phase = "idle"

    def _should_show_eval_metric_in_test_results(self, prefix: str, key: str) -> bool:
        if self.scenario is None:
            return False

        policy = getattr(self.scenario.evaluation, "test_result_metrics", "none")
        if policy == "all":
            return True
        if policy == "none":
            return False

        metric_path = f"{prefix}/{key}"
        return key in policy or metric_path in policy

    def _serialize_algorithms(self) -> bytes:
        buffer = io.BytesIO()
        torch.save(self._evaluation_algorithms, buffer)
        return buffer.getvalue()

    def _deserialize_algorithms(self, blob: bytes) -> list[tuple[str, EvalAlgorithm]]:
        buffer = io.BytesIO(blob)
        return torch.load(buffer, map_location="cpu", weights_only=False)

    def _finalize_stage_metrics(self, stage: str) -> None:
        requested_metrics = {metric.lower() for metric in self.pipeline.metric_keys}
        if not requested_metrics:
            return

        finalized_metrics: dict[str, float] = {}
        for _stage_name, _layer_name, layer in self.pipeline.iter_layers():
            get_epoch_metrics = getattr(layer, "get_epoch_metrics", None)
            if not callable(get_epoch_metrics):
                continue

            for metric_name, value in get_epoch_metrics(stage).items():
                if metric_name.lower() not in requested_metrics:
                    continue
                scalar = (
                    float(value.detach().cpu().item())
                    if isinstance(value, torch.Tensor)
                    else float(value)
                )
                finalized_metrics[f"{stage}/{metric_name}"] = scalar
                self.log(
                    f"{stage}/{metric_name}",
                    scalar,
                    on_step=False,
                    on_epoch=True,
                    prog_bar=self._should_show_in_progress_bar(stage, metric_name),
                    logger=bool(self.logger),
                    sync_dist=True,
                )
        self._stage_metric_results[stage] = finalized_metrics

    def _log_running_pipeline_metrics(self, stage: str, x: TensorDict) -> None:
        requested_metrics = {metric.lower() for metric in self.pipeline.metric_keys}
        if not requested_metrics:
            return

        for metric_name in self.pipeline.metric_keys:
            if metric_name not in x.keys():
                continue
            raw_value = cast(torch.Tensor, x[metric_name])
            scalar: torch.Tensor | float = raw_value.mean() if raw_value.dim() > 0 else raw_value
            self.log(
                f"{stage}/{metric_name}",
                scalar,
                on_step=True,
                on_epoch=False,
                prog_bar=self._should_show_in_progress_bar(stage, metric_name),
                logger=False,
                sync_dist=False,
            )

    def _should_show_in_progress_bar(self, stage: str, name: str) -> bool:
        if self.scenario is None:
            return name == "loss"

        policy = getattr(self.scenario.training, "progress_bar_keys", ["loss"])
        if policy == "all":
            return True
        if policy == "none":
            return False

        metric_path = f"{stage}/{name}"
        lowered = {entry.lower() for entry in policy}
        return name.lower() in lowered or metric_path.lower() in lowered


class LightningFeatureExtractor(torch.nn.Module):
    """Partial pipeline wrapper for dataset preprocessing/export."""

    def __init__(
        self,
        lightning_module: NexuLightningModule,
        *,
        x_keys: Sequence[str] | None = None,
        y_keys: Sequence[str] | None = None,
    ):
        super().__init__()
        self.lightning_module = lightning_module
        self.x_keys = list(x_keys or [])
        self.y_keys = list(y_keys or [])

    def forward(
        self,
        x: TensorDict,
        y: TensorDict | None = None,
    ) -> tuple[TensorDict, TensorDict | None]:
        return self.lightning_module.forward_until(
            x,
            y,
            x_keys=self.x_keys,
            y_keys=self.y_keys,
        )

    def on_predict_start(self) -> None:
        self.lightning_module.on_predict_start()

    def on_predict_end(self) -> None:
        self.lightning_module.on_predict_end()


@dataclass
class TrainResult:
    """Result of a training run."""

    pipeline: CompiledPipeline
    lightning_module: NexuLightningModule | NexuRLLightningModule
    trainer: L.Trainer
    validation_results: list[dict[str, float]] = field(default_factory=list)
    test_results: list[dict[str, float]] = field(default_factory=list)
    load_report: dict[str, list[str]] | None = None
    eval_algorithm_results: dict[str, float] = field(default_factory=dict)
    policy: CompiledPolicy | None = None
    interaction_results: dict[str, float] = field(default_factory=dict)
    artifacts: list[dict[str, str]] = field(default_factory=list)


@dataclass
class RuntimeArtifacts:
    """Compiled runtime objects shared by training and dataset export."""

    pipeline: CompiledPipeline
    lightning_module: NexuLightningModule | NexuRLLightningModule
    data_module: NexuDataModule | None
    load_report: dict[str, list[str]] | None = None
    policy: CompiledPolicy | None = None


class NexuSession:
    """Thin orchestration layer for building and running a NexuML session."""

    def __init__(
        self,
        scenario: ScenarioSpec | None,
        accelerator: str = "auto",
        devices: int | str = "auto",
        log_dir: str | Path = ".experiments",
        enable_progress_bar: bool = True,
        enable_loggers: bool = True,
        trainer_checkpoint: str | Path | None = None,
        run_name: str | None = None,
        num_nodes: int = 1,
        spectator_port: int | None = None,
    ) -> None:
        if scenario is None and trainer_checkpoint is None:
            raise ValueError("Either 'scenario' or 'trainer_checkpoint' must be provided.")

        self.accelerator = accelerator
        self.devices = devices
        self.enable_progress_bar = enable_progress_bar
        self.enable_loggers = enable_loggers
        self.trainer_checkpoint = (
            Path(trainer_checkpoint) if trainer_checkpoint is not None else None
        )
        self.run_name = run_name
        if num_nodes < 1:
            raise ValueError("num_nodes must be positive.")
        self.num_nodes = num_nodes
        self.scenario = self._resolve_scenario(scenario)
        self._source_sha256: str | None = None
        self.log_dir = resolve_logs_root(
            log_dir, root=Path(self.scenario.run_dir) if self.scenario.run_dir else None
        )
        self.spectator_port = spectator_port
        if spectator_port is not None:
            from nexuml.core.components import EnvironmentBuildContext
            from nexuml.execution.definitions import RayClusterExecution

            EnvironmentBuildContext("train", spectator_port=spectator_port)
            if self.scenario.interaction is None:
                raise ValueError("Watching requires a training environment")
            if isinstance(self.scenario.training, ReinforcementLearningSpec):
                self.scenario.interaction.environment.validate_training_spectator(
                    ray_train=isinstance(self.scenario.execution, RayClusterExecution),
                    collector_backend=self.scenario.training.collector.backend,
                )
            else:
                spec = self.scenario.policy_evaluation
                if (
                    not self.scenario.training.snapshot_every_n_steps
                    or not spec
                    or not spec.process
                ):
                    raise ValueError("Offline --watch requires scheduled process snapshots")
                interaction = self.scenario.interaction
                (
                    interaction.evaluation_environment or interaction.environment
                ).validate_evaluation_spectator()

        self._runtime: RuntimeArtifacts | None = None
        self._trainer: L.Trainer | None = None
        self._trainer_loggers: list[Any] | bool | None = None
        self._trainer_callbacks: list[Any] | None = None
        self._service_info_printed = False
        self._run_metadata_logged = False

    @classmethod
    def from_scenario(
        cls,
        scenario: ScenarioSpec,
        **kwargs,
    ) -> "NexuSession":
        """Create a session from a scenario definition.

        Returns:
            New ``NexuSession`` instance.
        """
        return cls(scenario=scenario, **kwargs)

    @classmethod
    def from_file(
        cls,
        path: str | Path,
        *,
        project_root: str | Path | None = None,
        parameters: Mapping[str, Any] | Sequence[str] | None = None,
        fetch_missing: bool = False,
        validate=None,
        **session_options,
    ) -> "NexuSession":
        """Load an already trusted Python scenario file into an ordinary session.

        Returns:
            A lazy session bound to the selected file and parameters.
        """
        from nexuml.core.scenario_loader import load_scenario_file

        loaded = load_scenario_file(
            path,
            project_root=project_root,
            parameters=parameters or (),
            fetch_missing=fetch_missing,
            validate=validate,
        )
        session = cls(loaded.scenario, **session_options)
        session._source_sha256 = loaded.implementation_sha256
        return session

    @classmethod
    def from_name(
        cls,
        name: str,
        *,
        parameters: Mapping[str, Any] | Sequence[str] | None = None,
        fetch_missing: bool = False,
        input_root: str | Path | None = None,
        validate=None,
        **session_options,
    ) -> "NexuSession":
        """Bind an installed scenario using the same parameters as trusted files.

        A trusted input root anchors explicitly supplied, top-level Path arguments.
        Omitted arguments use the installed factory's defaults unchanged.

        Returns:
            A lazy session bound to the installed scenario.
        """
        from nexuml.core.scenario_loader import bind_scenario, scenario_factory_identity
        from nexuml.core.scenario_registry import get_scenario_registry

        factory = get_scenario_registry().get(name)
        scenario = bind_scenario(
            factory,
            parameters=parameters or (),
            fetch_missing=fetch_missing,
            input_root=input_root,
            validate=validate,
        )
        session = cls(scenario, **session_options)
        session._source_sha256 = scenario_factory_identity(factory)
        return session

    @staticmethod
    def fit_contract(scenario: ScenarioSpec):
        """Describe the work kind and budget units without opening sources or constructing models."""
        from nexuml.training.local_fit import _assignment_kind

        kind = _assignment_kind(scenario)
        units = ("transitions",) if kind == "environment" else ("steps", "epochs")
        return kind, units

    def scenario_identity(self, *, project_root: Path | None = None) -> str:
        """Bind the effective scenario and content independently of an approved mount path."""
        from nexuml.training.local_fit import _scenario_identity

        return _scenario_identity(self.scenario, self._source_sha256, project_root)

    def describe(
        self,
        *,
        tensors: Mapping[str, torch.Tensor] | None = None,
        trainable_names: tuple[str, ...] | None = None,
        state_scope: str | None = None,
        include_source: bool = True,
        fallback_seed: int = 0,
    ) -> ScenarioDescription:
        """Describe numerical capabilities and choose or validate a complete numerical start.

        Returns:
            Effective defaults, supported operations and the approved local numeric state.
        """
        from nexuml.training.local_fit import _describe

        return _describe(
            self.scenario,
            self._source_sha256,
            tensors,
            trainable_names,
            state_scope,
            include_source,
            fallback_seed,
        )

    def sample_metadata(
        self,
        split: str,
        *,
        label_column: str | None = None,
        identity_columns: tuple[str, ...] | None = None,
        require_identity: bool = False,
    ) -> SampleMetadata:
        """Read an ordered split inventory with only the requested scalar labels.

        Explicit identity columns must uniquely identify rows within the split.
        When identity is required and columns are omitted, use the canonical
        source pair or fall back to ``sample_id``.

        Returns:
            The owner-local split count, scope and optional labels.
        """
        from nexuml.training.local_fit import _sample_metadata

        return _sample_metadata(
            self.scenario, split, label_column, identity_columns, require_identity
        )

    def episode_tasks(self, split: str) -> dict[int, str]:
        """Read the owner-local episode inventory without reading windows.

        Returns:
            Ordered episode IDs and their recorded tasks.

        Raises:
            ValueError: If the installed source does not offer a compatible split.
        """
        from nexuml.training.local_fit import _episode_source

        episodes = getattr(_episode_source(self.scenario), "episode_tasks", None)
        if episodes is None or split not in ("train", "val", "test"):
            raise ValueError("The scenario does not expose a compatible episode split")
        return episodes(split)

    def episode_assignment(
        self, view: EpisodeView, sampling: EpisodeSamplingSpec | None = None
    ) -> EpisodeAssignment:
        """Bind a selected episode view without opening its windows."""
        from nexuml.training.local_fit import EpisodeAssignment

        inventory = self.episode_tasks(view.split)
        if not set(view.episodes) <= inventory.keys():
            raise ValueError("Episode assignment exceeds the installed source split")
        if sampling is not None and not sampling.weights.keys() <= {
            inventory[episode] for episode in view.episodes
        }:
            raise ValueError("Episode sampling requests tasks outside the selected episodes")
        return EpisodeAssignment(view=view, sampling=sampling)

    def environment_work_counts(
        self, transitions: int, sampling: EnvironmentSamplingSpec | None
    ) -> dict[str, int]:
        """Describe public work for one installed environment without planning a FIT."""
        from nexuml.interaction.task_sampling import scene_lane_quotas
        from nexuml.training.local_fit import _environment_work_counts

        training = self.scenario.training
        if not isinstance(training, ReinforcementLearningSpec):
            raise ValueError("The scenario does not expose an environment FIT")
        tasks = None
        if sampling is not None and sampling.unit == "transition":
            width = training.collector.num_envs_per_collector
            quotas = scene_lane_quotas(sampling, width)
            tasks = {
                task: quotas.get(task, 0) * (transitions // width)
                for task, weight in sampling.weights.items()
                if weight > 0
            }
        return _environment_work_counts(training, transitions, tasks)

    def plan_fit(
        self,
        assignment: LocalAssignment,
        *,
        budget: FitBudget,
        seed: int,
        device: str = "cpu",
        overrides: FitOverrides | None = None,
        use_worker_device: bool = False,
    ) -> FitPlan:
        """Validate one assigned operation and compute counts before interaction.

        For environment work, a trusted caller may set ``use_worker_device`` to use
        its independently authorized ``device`` despite the recipe accelerator.

        Returns:
            The authorized work bounds and process-local execution plan.
        """
        from nexuml.training.local_fit import _plan_fit

        plan, _ = _plan_fit(
            self.scenario,
            assignment,
            budget,
            seed,
            device,
            overrides,
            use_worker_device=use_worker_device,
        )
        return plan

    def fit_once(
        self,
        assignment: LocalAssignment,
        *,
        start: NumericalStart,
        budget: FitBudget,
        seed: int,
        device: str = "cpu",
        overrides: FitOverrides | None = None,
        history: FitHistory | None = None,
        objective: ProximalObjective | None = None,
        plan: FitPlan | None = None,
        use_worker_device: bool = False,
    ) -> LocalFitResult:
        """Fit one authorized assignment through the ordinary learner.

        For environment work, a trusted caller may set ``use_worker_device`` to use
        its independently authorized ``device``. A supplied plan grants no placement.

        Returns:
            The clean endpoint, actual work, metrics, and any requested private successor.
        """
        from nexuml.training.local_fit import _fit_once

        return _fit_once(
            self.scenario,
            assignment,
            start,
            budget,
            seed,
            device,
            overrides,
            history,
            objective,
            plan,
            use_worker_device=use_worker_device,
        )

    def policy_evaluation_identity(
        self, *, request: PolicyEvaluationSpec | None = None, scene_task: str | None = None
    ) -> str:
        """Fingerprint the selected policy evaluation without preparing a simulator.

        Returns:
            The SHA-256 digest of the bound evaluation inputs.
        """
        from nexuml.evaluation.policy import _snapshot_policy_evaluation

        _, _, digest = _snapshot_policy_evaluation(
            self.scenario, request, scene_task, self._source_sha256
        )
        return digest

    def evaluate_snapshot(
        self,
        snapshot: NumericalStart,
        request: SampleAssignment | EpisodeAssignment | PolicyEvaluationSpec | None = None,
        *,
        evaluation: NexuSession | ScenarioSpec | None = None,
        seed: int | None = None,
        device: str = "cpu",
        batch_size: int | None = None,
        scene_task: str | None = None,
        expected_evaluation_sha256: str | None = None,
    ) -> SnapshotEvaluation:
        """Evaluate separately from training on an approved immutable snapshot.

        An independent policy evaluator must already be authorized by the caller.
        Its declared sampling applies, and the optional digest pins its selection.

        Returns:
            Finite scoped metrics and numerical provenance.
        """
        from nexuml.training.local_fit import _evaluate_snapshot

        return _evaluate_snapshot(
            self.scenario,
            snapshot,
            request,
            seed,
            device,
            batch_size,
            scene_task,
            evaluation=evaluation,
            expected_evaluation_sha256=expected_evaluation_sha256,
        )

    def export_snapshot(
        self,
        snapshot: NumericalStart,
        output: str | Path,
        *,
        source_metadata: dict[str, Any] | None = None,
    ) -> Path:
        """Strictly restore and export an approved complete inference snapshot.

        Returns:
            The path of the atomically published local package.
        """
        from nexuml.training.local_fit import _export_snapshot

        return _export_snapshot(self.scenario, snapshot, Path(output), source_metadata)

    @classmethod
    def from_trainer_checkpoint(
        cls,
        trainer_checkpoint: str | Path,
        scenario: ScenarioSpec | None = None,
        **kwargs,
    ) -> "NexuSession":
        """Create a session from a Lightning Trainer checkpoint.

        Returns:
            New ``NexuSession`` instance restored from the checkpoint.
        """
        return cls(
            scenario=scenario,
            trainer_checkpoint=trainer_checkpoint,
            **kwargs,
        )

    @property
    def runtime(self) -> RuntimeArtifacts:
        return self.build_runtime()

    @property
    def pipeline(self) -> CompiledPipeline:
        return self.runtime.pipeline

    @property
    def lightning_module(self) -> NexuLightningModule | NexuRLLightningModule:
        return self.runtime.lightning_module

    @property
    def data_module(self) -> NexuDataModule:
        data = self.runtime.data_module
        if data is None:
            raise RuntimeError("Reinforcement sessions do not own a NexuDataModule")
        return data

    @property
    def trainer(self) -> L.Trainer:
        return self.build_trainer()

    @property
    def trainer_loggers(self) -> list[Any] | bool:
        self._build_logging_components()
        return self._trainer_loggers if self._trainer_loggers is not None else False

    @property
    def trainer_callbacks(self) -> list[Any]:
        self._build_logging_components()
        return self._trainer_callbacks or []

    def setup(self) -> "NexuSession":
        """Build runtime objects and trainer.

        Returns:
            The same ``NexuSession`` instance (for chaining).
        """
        self.build_runtime()
        self.build_trainer()
        return self

    def build_runtime(self, *, data_module=None, pipeline=None, policy=None) -> RuntimeArtifacts:
        """Create runtime artifacts lazily.

        Returns:
            The ``RuntimeArtifacts`` (creating them on first call).
        """
        if self._runtime is None:
            if self.trainer_checkpoint is not None:
                self._runtime = create_runtime_artifacts_from_trainer_checkpoint(
                    self.trainer_checkpoint,
                    scenario=self.scenario,
                )
            else:
                self._runtime = create_runtime_artifacts(
                    self.scenario, data_module=data_module, pipeline=pipeline, policy=policy
                )
            if self.spectator_port is not None:
                module = self._runtime.lightning_module
                if isinstance(module, NexuRLLightningModule):
                    module.spectator_port = self.spectator_port
                else:
                    module.snapshot_port = self.spectator_port
        return self._runtime

    def build_trainer(self) -> L.Trainer:
        """Create the Lightning Trainer lazily.

        Returns:
            The ``lightning.Trainer`` instance (creating it on first call).
        """
        if self._trainer is not None:
            return self._trainer

        self.build_runtime()
        self._build_logging_components()
        self._log_run_metadata_artifacts()

        if not self._service_info_printed:
            from nexuml.tracking.logger import print_service_info

            data_backend = None
            if self._runtime is not None and self._runtime.data_module is not None:
                data_backend = self._runtime.data_module.loader_spec.backend.component_name

            interaction = self.scenario.interaction
            spectator = getattr(interaction.environment, "viewer", None) if interaction else None
            print_service_info(
                trainer_loggers=(
                    self.trainer_loggers if isinstance(self.trainer_loggers, list) else []
                ),
                scenario_name=self.scenario.name,
                log_dir=self.log_dir,
                logging_spec=getattr(self.scenario, "logging", None),
                tuning_spec=getattr(self.scenario, "tuning", None),
                data_backend=data_backend,
                training_backend="lightning",
                spectator_port=(
                    getattr(spectator, "port", None)
                    if "train" in getattr(spectator, "purposes", ())
                    else None
                ),
            )
            self._service_info_printed = True

        tr = self.scenario.training
        reinforcement = isinstance(tr, ReinforcementLearningSpec)
        max_epochs = -1 if reinforcement else tr.max_epochs
        resolved_accelerator = self.accelerator if self.accelerator != "auto" else tr.accelerator
        resolved_devices = self.devices if self.devices != "auto" else tr.devices
        if reinforcement:
            ReinforcementLearningSpec.validate_learner_devices(
                resolved_devices, resolved_accelerator
            )
            if resolved_devices == "auto":
                resolved_devices = 1
            if type(resolved_devices) is int:
                from nexuml.execution.semantics import ensure_distributed_semantics

                world_size = resolved_devices * self.num_nodes
                if world_size > 1:
                    policy = self.runtime.policy
                    ensure_distributed_semantics(
                        self.scenario,
                        world_size=world_size,
                        accelerator=resolved_accelerator,
                        contract=policy.contract if policy is not None else None,
                    )
        resolved_strategy = (
            cast(Any, tr.strategy.build()) if isinstance(tr.strategy, StrategySpec) else tr.strategy
        )
        resolved_precision = tr.precision if tr.precision != "32-true" else "32-true"

        self._trainer = L.Trainer(
            max_epochs=max_epochs,
            max_steps=-1 if reinforcement else (tr.max_steps or -1),
            deterministic=None if reinforcement else tr.deterministic,
            accelerator=resolved_accelerator,
            devices=resolved_devices,
            num_nodes=self.num_nodes,
            strategy=resolved_strategy,
            precision=resolved_precision,  # ty: ignore[invalid-argument-type]
            default_root_dir=str(self.log_dir),
            enable_progress_bar=self.enable_progress_bar,
            enable_model_summary=False,
            logger=self.trainer_loggers,
            callbacks=self.trainer_callbacks or None,
            num_sanity_val_steps=0 if reinforcement or max_epochs == 0 else 2,
            use_distributed_sampler=not reinforcement,
            log_every_n_steps=1,
        )
        return self._trainer

    def fit(self) -> "NexuSession":
        """Run Trainer.fit(), preserving a failed fit or cancellation through RL cleanup.

        Returns:
            The same ``NexuSession`` instance (for chaining).
        """
        from lightning.pytorch.utilities.exceptions import SIGTERMException

        module = self.lightning_module
        try:
            self.trainer.fit(
                module,
                datamodule=None if isinstance(module, NexuRLLightningModule) else self.data_module,
                ckpt_path=str(self.trainer_checkpoint)
                if self.trainer_checkpoint is not None
                else None,
            )
        except BaseException as error:
            if isinstance(error, SIGTERMException) and error.code is None:
                error.code = 143
            try:
                if isinstance(module, NexuRLLightningModule):
                    module.close_fit_resources()
                else:
                    module.close_snapshot()
            except BaseException as cleanup_error:
                error.add_note(f"Fit cleanup also failed: {cleanup_error!r}")
            raise
        if isinstance(module, NexuRLLightningModule):
            module.close_fit_resources()
        return self

    def validate(self) -> list[dict[str, float]]:
        """Run Trainer.validate() with the session datamodule.

        Returns:
            List of metric dictionaries from the validation stage.

        Raises:
            RuntimeError: If used for an RL session.
        """
        module = self.lightning_module
        if not isinstance(module, NexuLightningModule):
            raise RuntimeError("Use RL episode evaluation, not dataset validation")
        raw_results = self.trainer.validate(
            self.lightning_module,
            datamodule=self.data_module,
        )
        results: list[dict[str, float]] = [dict(r) for r in raw_results]
        stage_metrics = module.get_stage_metric_results("val")
        if stage_metrics:
            for result in results:
                result.update(stage_metrics)
        return results

    def predict(
        self,
        dataloaders: Any = None,
        datamodule: NexuDataModule | None = None,
        return_predictions: bool = False,
    ) -> Any:
        """Run Trainer.predict() with session defaults unless explicitly overridden.

        Returns:
            Prediction outputs from ``Trainer.predict()``, or ``None`` when
            *return_predictions* is ``False``.
        """
        if dataloaders is None and datamodule is None:
            datamodule = self.data_module
        return self.trainer.predict(
            self.lightning_module,
            dataloaders=dataloaders,
            datamodule=datamodule,
            return_predictions=return_predictions,
        )

    def test(
        self,
        dataloaders: Any = None,
        datamodule: NexuDataModule | None = None,
    ) -> list[dict[str, float]]:
        """Run Trainer.test() with session defaults unless explicitly overridden.

        Returns:
            List of metric dictionaries from the test stage.

        Raises:
            RuntimeError: If used for an RL session.
        """
        module = self.lightning_module
        if not isinstance(module, NexuLightningModule):
            raise RuntimeError("Use RL episode evaluation, not dataset testing")
        if dataloaders is None and datamodule is None:
            datamodule = self.data_module
        raw_results = self.trainer.test(
            self.lightning_module,
            dataloaders=dataloaders,
            datamodule=datamodule,
        )
        results: list[dict[str, float]] = [dict(r) for r in raw_results]
        stage_metrics = module.get_stage_metric_results("test")
        if stage_metrics:
            for result in results:
                result.update(stage_metrics)
        mirrored_eval_metrics = module.test_result_eval_metrics
        if mirrored_eval_metrics:
            for result in results:
                result.update(mirrored_eval_metrics)
        return results

    def finalize_loggers(self, status: str) -> None:
        """Attempt all initialized loggers without allocation, then raise the first failure."""
        if not isinstance(self._trainer_loggers, list):
            return
        first_error = None
        for initialized_logger in self._trainer_loggers:
            try:
                initialized_logger.finalize(status)
            except BaseException as error:
                if first_error is None:
                    first_error = error
                else:
                    first_error.add_note(f"Logger finalization also failed: {error!r}")
        if first_error is not None:
            raise first_error

    def run(self) -> TrainResult:
        """Execute the standard fit → validate → post-train fit → test flow.

        Returns:
            ``TrainResult`` containing the pipeline, module, trainer, and
            metric results.
        """
        try:
            self.fit()
            module = self.lightning_module
            if isinstance(module, NexuRLLightningModule):
                metrics = module.evaluate_current_policy()
                return TrainResult(
                    pipeline=self.pipeline,
                    policy=module.policy,
                    lightning_module=module,
                    trainer=self.trainer,
                    interaction_results=metrics,
                    load_report=self.runtime.load_report,
                )
            # Skip validation for frozen eval runs (max_epochs=0) — no training happened
            if (
                isinstance(self.scenario.training, TrainingSpec)
                and self.scenario.training.max_epochs == 0
            ):
                validation_results = []
            else:
                validation_results = self.validate()

            self._fit_post_train_layers(self.data_module.train_dataloader())

            test_results = self.test()
            eval_algorithm_results = module.evaluation_results
            if eval_algorithm_results:
                logger.info("Eval algorithm results: %s", eval_algorithm_results)

            return TrainResult(
                pipeline=self.pipeline,
                policy=self.runtime.policy,
                lightning_module=self.lightning_module,
                trainer=self.trainer,
                validation_results=validation_results,
                test_results=test_results,
                load_report=self.runtime.load_report,
                eval_algorithm_results=eval_algorithm_results,
            )
        except BaseException as primary:
            try:
                self.finalize_loggers("failed")
            except BaseException as error:
                primary.add_note(f"Logger finalization also failed: {error!r}")
                for note in tuple(getattr(error, "__notes__", ())):
                    primary.add_note(note)
            raise

    def _fit_post_train_layers(self, train_loader) -> None:
        """Run one predict pass per unfitted PostTrainFitLayer in pipeline order.

        Raises:
            RuntimeError: If a ``PostTrainFitLayer`` is not fitted after its
                predict pass.
        """
        from nexuml.core.post_train_layer import PostTrainFitLayer

        layers = [
            layer
            for _stage, _name, layer in self.pipeline.iter_layers()
            if isinstance(layer, PostTrainFitLayer)
        ]
        if not layers:
            return

        # All already fitted (checkpoint resume) — skip all passes
        if all(layer._fitted for layer in layers):
            logger.info("Post-train fit: all layers already fitted (checkpoint). Skipping.")
            return

        for layer in layers:
            if layer._fitted:
                continue
            logger.info("Post-train fit: fitting %s...", layer.__class__.__name__)
            layer._armed = True
            self.predict(dataloaders=train_loader, return_predictions=False)
            if not layer._fitted:
                raise RuntimeError(
                    f"PostTrainFitLayer {layer.__class__.__name__} "
                    "was not fitted after predict pass."
                )
            logger.info("Post-train fit: %s done.", layer.__class__.__name__)

    def _resolve_scenario(self, scenario: ScenarioSpec | None) -> ScenarioSpec:
        if self.trainer_checkpoint is not None:
            if scenario is not None and isinstance(scenario.training, ReinforcementLearningSpec):
                return scenario
            saved = load_scenario_from_trainer_checkpoint(
                self.trainer_checkpoint,
                fallback=scenario,
            )
            return _offline_continuation(saved, scenario)
        assert scenario is not None
        return scenario

    def _build_logging_components(self) -> None:
        if self._trainer_loggers is not None and self._trainer_callbacks is not None:
            return

        from nexuml.tracking.logger import create_loggers
        from nexuml.training.callbacks import build_callbacks

        if self.enable_loggers:
            self._trainer_loggers = create_loggers(
                getattr(self.scenario, "logging", None),
                run_name=self.run_name or self.scenario.name,
            )
        else:
            from lightning.pytorch.loggers.logger import DummyLogger

            self._trainer_loggers = [DummyLogger()]
        self._trainer_callbacks = build_callbacks(getattr(self.scenario, "callbacks", []))
        if self.scenario.run_dir:
            from lightning.pytorch.callbacks import ModelCheckpoint

            if not any(
                isinstance(callback, ModelCheckpoint) for callback in self._trainer_callbacks
            ):
                self._trainer_callbacks.append(
                    ModelCheckpoint(dirpath=self.log_dir / "checkpoints", save_last=True)
                )

    def _log_run_metadata_artifacts(self) -> None:
        if self._run_metadata_logged:
            return
        if not self.enable_loggers:
            self._run_metadata_logged = True
            return
        if not self.trainer_loggers:
            self._run_metadata_logged = True
            return

        from nexuml.tracking.logger import log_text_artifact

        scenario = self.lightning_module.scenario
        if scenario is None:
            self._run_metadata_logged = True
            return
        scenario_dump = lower_model(scenario)
        log_text_artifact(
            self.trainer_loggers,
            yaml.safe_dump(scenario_dump, sort_keys=False),
            "config.yaml",
        )
        runtime_metadata = self.lightning_module.hparams.get("runtime_metadata", {})
        if runtime_metadata:
            log_text_artifact(
                self.trainer_loggers,
                yaml.safe_dump(runtime_metadata, sort_keys=False),
                "runtime_metadata.yaml",
            )

        self._run_metadata_logged = True


def create_dataset_from_spec(scenario: ScenarioSpec) -> NexuDataset:
    """Create a dataset from a ScenarioSpec's data configuration.

    Returns:
        A ``NexuDataset`` built from the scenario's data config.
    """
    from nexuml.data.creator import NexuDataCreator

    creator = NexuDataCreator()
    return creator.build_dataset(scenario.data)


def create_data_module_from_spec(scenario: ScenarioSpec) -> NexuDataModule:
    """Create a LightningDataModule from a ScenarioSpec.

    Returns:
        A ``NexuDataModule`` configured for the scenario.

    Raises:
        ValueError: If the scenario is not dataset-trained.
    """
    if not isinstance(scenario.training, TrainingSpec):
        raise ValueError("Dataset training requires TrainingSpec")
    if scenario.data.preprocessing.enabled:
        export_path = materialize_preprocessed_dataset(scenario)
        batch_size = scenario.data.loader.batch_size or scenario.training.batch_size
        if isinstance(batch_size, AutoBatchSizeSpec):
            batch_size = batch_size.min
        loader_spec = scenario.data.loader.model_copy(update={"batch_size": batch_size})
        dataset = ExportedDataset(export_path)
        return NexuDataModule(
            dataset=dataset,
            loader_spec=loader_spec,
            train_split=scenario.data.train_split,
            val_split=scenario.data.val_split,
            test_split=scenario.data.test_split,
            split_by_column=True,
        )

    return _create_base_data_module_from_spec(scenario)


def _create_base_data_module_from_spec(scenario: ScenarioSpec) -> NexuDataModule:
    """Create a data module without applying preprocessing materialization.

    Returns:
        A ``NexuDataModule`` without preprocessing materialization applied.

    Raises:
        ValueError: If the scenario is not dataset-trained.
    """
    from nexuml.data.creator import NexuDataCreator

    if not isinstance(scenario.training, TrainingSpec):
        raise ValueError("Dataset training requires TrainingSpec")
    creator = NexuDataCreator()
    return creator.build(scenario.data, default_batch_size=scenario.training.batch_size)


def materialize_preprocessed_dataset(scenario: ScenarioSpec) -> Path:
    """Materialize the configured preprocessing view and return its export path.

    Returns:
        ``Path`` to the directory containing the materialized dataset.
    """
    preprocessing = scenario.data.preprocessing
    export_path = resolve_preprocessing_path(scenario)
    config_path = export_path / "config.yaml"
    if config_path.exists() and not preprocessing.overwrite:
        return export_path

    raw_loader = scenario.data.loader

    if raw_loader.backend.component_name == "tensor_shards":
        from nexuml.data.loaders.definitions import TorchLoader

        raw_loader = raw_loader.model_copy(update={"backend": TorchLoader()})

    raw_scenario = scenario.model_copy(
        update={
            "data": scenario.data.model_copy(
                update={
                    "loader": raw_loader,
                    "skip_pipeline_stages": [],
                    "preprocessing": scenario.data.preprocessing.model_copy(
                        update={"enabled": False}
                    ),
                }
            )
        }
    )

    raw_data_module = _create_base_data_module_from_spec(raw_scenario)
    hydrated_raw_scenario = _hydrate_scenario_from_dataset(raw_scenario, raw_data_module)
    raw_pipeline = compile(hydrated_raw_scenario)
    raw_lightning_module = NexuLightningModule(raw_pipeline)

    transform = None
    if preprocessing.until_x_keys or preprocessing.until_y_keys:
        transform = LightningFeatureExtractor(
            raw_lightning_module,
            x_keys=preprocessing.until_x_keys,
            y_keys=preprocessing.until_y_keys,
        )

    export_data_module(
        raw_data_module,
        export_path,
        backend=preprocessing.writer,
        transform=transform,
        x_keys=preprocessing.x_keys,
        y_keys=preprocessing.y_keys,
        include_labels=preprocessing.include_labels,
        label_prefix=preprocessing.label_prefix,
    )
    return export_path


def resolve_preprocessing_path(scenario: ScenarioSpec) -> Path:
    """Resolve the configured preprocessing output directory.

    Returns:
        Resolved ``Path`` for the preprocessing output directory.
    """
    preprocessing = scenario.data.preprocessing
    if preprocessing.path:
        return resolve_logs_root(preprocessing.path)
    return (
        resolve_logs_root(".experiments")
        / "preprocessed"
        / scenario.name
        / preprocessing.target_view
        / preprocessing.writer.backend_name()
    )


def _offline_policy(pipeline: CompiledPipeline) -> CompiledPolicy | None:
    """Assemble a policy only when its checkpoint owns the full inference state.

    Returns:
        The complete offline policy, or None for an ordinary model pipeline.

    Raises:
        ValueError: If the offline action adapter has unowned checkpoint state.
    """
    config = pipeline.resolved_config
    if config.interaction is None or config.policy is None:
        return None
    policy = CompiledPolicy.from_pipeline(pipeline)
    # Offline checkpoints own only the pipeline, not action-adapter state.
    adapter = policy.action_adapter
    if list(adapter.parameters()) or list(adapter.buffers()) or adapter.state_dict():
        raise ValueError(
            "Offline policy training requires a stateless action adapter; "
            "adapter parameters/buffers have no checkpoint owner"
        )
    return policy


def create_runtime_artifacts(
    scenario: ScenarioSpec,
    apply_selective_checkpoint: bool = True,
    *,
    data_module: NexuDataModule | None = None,
    pipeline: CompiledPipeline | None = None,
    policy: CompiledPolicy | None = None,
) -> RuntimeArtifacts:
    """Compile the pipeline and create the matching Lightning/DataModule runtime.

    Returns:
        ``RuntimeArtifacts`` containing the compiled pipeline, Lightning module,
        data module, and optional load report.

    """
    if isinstance(scenario.training, ReinforcementLearningSpec):
        if policy is None:
            if scenario.training.seed is not None:
                L.seed_everything(scenario.training.seed, workers=True)
            policy = CompiledPolicy.from_pipeline(compile(scenario))
        pipeline = policy.pipeline
        load_report = None
        if apply_selective_checkpoint and scenario.checkpoint and scenario.checkpoint.source:
            from nexuml.core.export import load_weights

            load_report = load_weights(
                pipeline, scenario.checkpoint.source, checkpoint=scenario.checkpoint
            ).to_dict()
        module = NexuRLLightningModule(scenario, policy=policy)
        return RuntimeArtifacts(pipeline, module, None, load_report, policy)
    seed = getattr(scenario.training, "seed", None)
    if seed is not None and data_module is None:
        L.seed_everything(seed, workers=True)
    provided_data = data_module is not None
    if data_module is None:
        data_module = create_data_module_from_spec(scenario)
    if pipeline is None:
        sample_dataset = (
            data_module.bind_episode_training() if scenario.data.loader.episode_sampling else None
        )
        if sample_dataset is None and provided_data:
            data_module.setup("fit")
            sample_dataset = data_module._train_ds
        hydrated_scenario = _hydrate_scenario_from_dataset(
            scenario, data_module, sample_dataset=sample_dataset
        )
        pipeline = compile(hydrated_scenario)
    else:
        hydrated_scenario = scenario
    # Factory-backed policies are assembled from fitted state, not the loss graph.
    policy = None if hydrated_scenario.offline_policy is not None else _offline_policy(pipeline)

    runtime_metadata: dict[str, Any] = {}
    load_report = None
    if (
        apply_selective_checkpoint
        and hydrated_scenario.checkpoint
        and hydrated_scenario.checkpoint.source
    ):
        from nexuml.core.export import load_weights

        report = load_weights(
            pipeline,
            hydrated_scenario.checkpoint.source,
            checkpoint=hydrated_scenario.checkpoint,
        )
        load_report = report.to_dict()
        if report.parent_checkpoint:
            runtime_metadata["parent_checkpoint"] = report.parent_checkpoint
            runtime_metadata["stage_inventory"] = report.stage_inventory
        logger.info(
            "Selective checkpoint load matched=%d missing=%d unexpected=%d mismatched=%d",
            len(report.matched),
            len(report.missing),
            len(report.unexpected),
            len(report.shape_mismatched),
        )

    runtime_metadata["load_report"] = load_report or {}
    lightning_module = NexuLightningModule(pipeline, scenario=hydrated_scenario)
    auto_result = _resolve_auto_batch_size_if_needed(
        scenario=hydrated_scenario,
        lightning_module=lightning_module,
    )
    if auto_result is not None:
        data_module, auto_metadata = auto_result
        runtime_metadata["auto_batch_size"] = auto_metadata
    lightning_module = NexuLightningModule(
        pipeline,
        scenario=hydrated_scenario,
        runtime_metadata=runtime_metadata,
    )
    return RuntimeArtifacts(
        pipeline=pipeline,
        lightning_module=lightning_module,
        data_module=data_module,
        load_report=load_report,
        policy=policy,
    )


def _resolve_auto_batch_size_if_needed(
    *,
    scenario: ScenarioSpec,
    lightning_module: NexuLightningModule,
) -> tuple[NexuDataModule, dict[str, Any]] | None:
    """Probe structured auto training.batch_size and rebuild final datamodule.

    Returns:
        Tuple of ``(NexuDataModule, metadata_dict)`` with the auto-selected
        batch size, or ``None`` if auto batch-size probing is not applicable.

    Raises:
        RuntimeError: If CUDA is unavailable when auto batch-size probing is
            requested.
    """
    if not isinstance(scenario.training, TrainingSpec):
        return None
    config = scenario.training.batch_size
    if not isinstance(config, AutoBatchSizeSpec):
        return None
    if scenario.data.loader.batch_size is not None:
        return None
    if not torch.cuda.is_available():
        raise RuntimeError("Automatic batch-size probing requires CUDA")

    def probe(candidate: int) -> None:
        candidate_scenario = scenario.model_copy(
            update={"training": scenario.training.model_copy(update={"batch_size": candidate})}
        )
        candidate_data_module = create_data_module_from_spec(candidate_scenario)
        candidate_data_module.setup("fit")
        batch = next(iter(candidate_data_module.train_dataloader()))
        batch = _move_batch_to_device(batch, torch.device("cuda"))
        lightning_module.to("cuda")
        lightning_module.zero_grad(set_to_none=True)
        x, y = batch
        x_out, _y_out = lightning_module.pipeline(x, y)
        loss, _loss_dict = lightning_module._compute_loss(x_out)
        loss.backward()
        lightning_module.zero_grad(set_to_none=True)

    result = resolve_with_probe(config, probe)
    final_scenario = scenario.model_copy(
        update={
            "training": scenario.training.model_copy(
                update={"batch_size": result.selected_batch_size}
            )
        }
    )
    return create_data_module_from_spec(final_scenario), result.to_dict()


def _move_batch_to_device(value: Any, device: torch.device) -> Any:
    if hasattr(value, "to"):
        return value.to(device)
    if isinstance(value, tuple):
        return tuple(_move_batch_to_device(item, device) for item in value)
    if isinstance(value, list):
        return [_move_batch_to_device(item, device) for item in value]
    if isinstance(value, dict):
        return {key: _move_batch_to_device(item, device) for key, item in value.items()}
    return value


def _hydrate_scenario_from_dataset(
    scenario: ScenarioSpec,
    data_module: NexuDataModule,
    *,
    sample_dataset: Any = None,
) -> ScenarioSpec:
    """Refresh data-related compile hints from the actual dataset view.

    Returns:
        Updated ``ScenarioSpec`` with hydrated ``input_shapes`` and
        ``num_classes``.
    """
    dataset = data_module.dataset
    sample = dataset if sample_dataset is None else sample_dataset
    if len(sample) == 0:
        return scenario

    if scenario.data.input_contracts:
        x_sample, _ = sample[0]
        CompiledPolicy._validate_fields(x_sample, scenario.data.input_contracts, "Dataset input")
    contract = None
    # Factory-backed learners can use training inputs distinct from deployment observations.
    if (
        scenario.interaction is not None
        and scenario.policy is not None
        and scenario.offline_policy is None
    ):
        x_sample, _ = sample[0]
        contract = scenario.interaction.environment.describe()
        CompiledPolicy._validate_fields(x_sample, contract.observations, "Dataset input")

    feature_shapes = cast(dict[str, tuple[int, ...]], getattr(dataset, "feature_shapes", {}))
    input_shapes = {
        key: list(feature_shapes[key])
        for key in getattr(dataset, "x_keys", feature_shapes)
        if key in feature_shapes
    }
    if not input_shapes:
        x_sample, _y_sample = sample[0]
        input_shapes = {
            key: list(value.shape)
            for key, value in x_sample.items()
            if isinstance(value, torch.Tensor)
        }
    merged_input_shapes = dict(scenario.data.input_shapes)
    for key, shape in input_shapes.items():
        if key not in merged_input_shapes:
            merged_input_shapes[key] = shape

    update = {
        "input_shapes": merged_input_shapes,
    }

    if scenario.data.num_classes is None and len(getattr(dataset, "label_names", [])) == 1:
        label_name = dataset.label_names[0]
        num_classes = getattr(dataset, "num_classes", {}).get(label_name)
        if num_classes is not None:
            update["num_classes"] = num_classes

    hydrated_scenario = scenario.model_copy(
        update={
            "data": scenario.data.model_copy(update=update),
        }
    )
    if contract is not None:
        CompiledPolicy._validate_dataset_contract(hydrated_scenario.data, contract)
    return hydrated_scenario


def train(
    scenario: ScenarioSpec | None,
    accelerator: str = "auto",
    devices: int | str = "auto",
    log_dir: str | Path = ".experiments",
    enable_progress_bar: bool = True,
    trainer_checkpoint: str | Path | None = None,
    run_name: str | None = None,
) -> TrainResult:
    """Compatibility wrapper around ``NexuSession.run()``.

    Returns:
        ``TrainResult`` from the session run.
    """
    session = NexuSession(
        scenario=scenario,
        accelerator=accelerator,
        devices=devices,
        log_dir=log_dir,
        enable_progress_bar=enable_progress_bar,
        trainer_checkpoint=trainer_checkpoint,
        run_name=run_name,
    )
    return session.run()


def load_scenario_from_trainer_checkpoint(
    checkpoint_path: str | Path,
    fallback: ScenarioSpec | None = None,
    *,
    resume_tracking: bool = False,
) -> ScenarioSpec:
    """Load serialized scenario metadata from a Lightning Trainer checkpoint.

    Returns:
        ``ScenarioSpec`` deserialized from the checkpoint, or *fallback* if
        the checkpoint contains no scenario metadata and *fallback* is provided.

    Raises:
        ValueError: If the checkpoint lacks scenario metadata and no
            *fallback* is given.
    """
    checkpoint = torch.load(Path(checkpoint_path), map_location="cpu", weights_only=False)
    hyper_parameters = checkpoint.get("hyper_parameters", {}) or {}
    scenario_data = hyper_parameters.get("scenario")
    if scenario_data is None:
        if fallback is None:
            raise ValueError(
                f"Checkpoint '{checkpoint_path}' does not contain serialized scenario metadata."
            )
        return fallback
    scenario = ScenarioSpec.model_validate(restore_model_data(scenario_data, ScenarioSpec))
    if resume_tracking and scenario.run_dir and scenario.logging and scenario.logging.mlflow:
        if run_id := checkpoint.get("nexuml_mlflow_run_id"):
            # A continuation can change the fit budget; the original run's parameters are immutable.
            scenario.logging.mlflow.run_id = None
            scenario.logging.mlflow.parent_run_id = run_id
    return scenario


def _offline_continuation(saved: ScenarioSpec, requested: ScenarioSpec | None) -> ScenarioSpec:
    if requested is None or not isinstance(saved.training, TrainingSpec):
        return saved
    # An unextended resume uses the checkpoint's own job scope and exports.
    if (
        not requested.run_dir
        and isinstance(requested.training, TrainingSpec)
        and (
            requested.training.max_steps,
            requested.training.max_epochs,
        )
        == (saved.training.max_steps, saved.training.max_epochs)
    ):
        return saved
    for name in ("pipeline", "interaction", "policy"):
        if getattr(requested, name) != getattr(saved, name):
            raise ValueError(f"Offline resume requires unchanged checkpoint {name}")
    # Compile hints are filled from the actual dataset before checkpointing.
    if (
        requested.data.model_copy(
            update={"input_shapes": saved.data.input_shapes, "num_classes": saved.data.num_classes}
        )
        != saved.data
    ):
        raise ValueError("Offline resume requires unchanged checkpoint data")
    budget = {"max_steps", "max_epochs"}
    if not isinstance(requested.training, TrainingSpec) or requested.training.model_dump(
        exclude=budget
    ) != saved.training.model_dump(exclude=budget):
        raise ValueError("Offline resume only supports changing the training budget")
    updates = {"training": requested.training, "exports": requested.exports}
    if requested.run_dir:
        updates.update(
            run_dir=requested.run_dir,
            logging=requested.logging,
        )
    return saved.model_copy(update=updates)


def create_runtime_artifacts_from_trainer_checkpoint(
    checkpoint_path: str | Path,
    scenario: ScenarioSpec | None = None,
    *,
    require_policy: bool = False,
) -> RuntimeArtifacts:
    """Rebuild runtime objects from a Lightning Trainer checkpoint.

    Policy-only restoration uses the saved compile inputs, never the training dataset.

    Returns:
        ``RuntimeArtifacts`` reconstructed from the checkpoint.

    Raises:
        ValueError: If policy reconstruction was requested for a non-policy checkpoint.
    """
    restored_scenario = load_scenario_from_trainer_checkpoint(checkpoint_path, fallback=scenario)
    if require_policy and (
        restored_scenario.interaction is None or restored_scenario.policy is None
    ):
        raise ValueError("--trainer-checkpoint requires a complete policy checkpoint")
    restored_scenario = restored_scenario.model_copy(update={"checkpoint": None})
    if isinstance(restored_scenario.training, ReinforcementLearningSpec):
        module = NexuRLLightningModule.load_from_checkpoint(
            checkpoint_path,
            scenario=restored_scenario if require_policy else scenario or restored_scenario,
        )
        return RuntimeArtifacts(module.pipeline, module, None, None, module.policy)
    if require_policy:
        pipeline = compile(restored_scenario, restore_policy=True)
        module = NexuLightningModule.load_from_checkpoint(
            checkpoint_path, pipeline=pipeline, scenario=restored_scenario, strict=True
        )
        if restored_scenario.offline_policy is not None:
            from nexuml.evaluation.policy import _assemble_factory_policy

            policy = _assemble_factory_policy(restored_scenario, pipeline)
        else:
            policy = _offline_policy(pipeline)
        return RuntimeArtifacts(pipeline, module, None, policy=policy)
    restored_scenario = _offline_continuation(restored_scenario, scenario)
    if restored_scenario.interaction is None or restored_scenario.policy is None:
        seed = getattr(restored_scenario.training, "seed", None)
        if seed is not None:
            L.seed_everything(seed, workers=True)
        data_module = create_data_module_from_spec(restored_scenario)
        module = NexuLightningModule.load_from_checkpoint(
            checkpoint_path, scenario=restored_scenario
        )
        return RuntimeArtifacts(module.pipeline, module, data_module)
    runtime = create_runtime_artifacts(restored_scenario, apply_selective_checkpoint=False)
    runtime.lightning_module = NexuLightningModule.load_from_checkpoint(
        checkpoint_path,
        pipeline=runtime.pipeline,
        scenario=runtime.lightning_module.scenario,
    )
    return runtime


def _resolve_global(path: str) -> Any:
    if "." not in path:
        return getattr(builtins, path)

    parts = path.split(".")
    for idx in range(len(parts), 0, -1):
        module_name = ".".join(parts[:idx])
        try:
            module = __import__(module_name, fromlist=["_unused"])
        except Exception:
            continue
        obj: Any = module
        try:
            for attr in parts[idx:]:
                obj = getattr(obj, attr)
            return obj
        except AttributeError:
            continue
    raise ValueError(f"Could not resolve checkpoint global '{path}'")
