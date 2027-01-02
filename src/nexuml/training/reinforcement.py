"""Lightning-owned manual optimization; episode evaluation has a shared owner."""

import logging
from contextlib import nullcontext
from typing import TYPE_CHECKING, Any

import lightning as L
import torch
from tensordict import TensorDict
from torch.utils.data import DataLoader

from nexuml.core.compiler import compile
from nexuml.core.components import RLAlgorithmBuildContext
from nexuml.core.policy import CompiledPolicy
from nexuml.core.serialization import lower_model, restore_model_data
from nexuml.core.types import InteractionContract, ReinforcementLearningSpec, ScenarioSpec
from nexuml.evaluation.policy import (
    _validate_evaluation_contract as _validate_evaluation_contract,
    evaluate_policy,
    resolve_policy_evaluation,
)
from nexuml.execution.semantics import ensure_distributed_semantics, preflight_rl_training
from nexuml.reinforcement.collector import (
    RolloutDataset,
    build_collector,
    collective_guard,
    synchronize_policy,
)

if TYPE_CHECKING:
    from nexuml.evaluation._process import ProcessEvaluation
    from nexuml.evaluation._ray import RayEvaluation


def _strip_field_descriptions(value):
    if isinstance(value, dict):
        return {
            key: _strip_field_descriptions(item)
            for key, item in value.items()
            if not (key == "description" and {"shape", "dtype"} <= value.keys())
        }
    if isinstance(value, list):
        return [_strip_field_descriptions(item) for item in value]
    return value


def _resume_task(scenario):
    return _strip_field_descriptions(scenario.interaction.environment.checkpoint_identity())


def validate_rl_continuation(checkpoint, requested, *, contract=None):
    """Apply the same learner admission rules locally and in a Ray worker.

    Returns:
        The saved world size and original frame budget.

    Raises:
        ValueError: If the requested learner would not continue the saved run.
    """
    saved_data = (checkpoint.get("hyper_parameters") or {}).get("scenario")
    if saved_data is None:
        raise ValueError("RL continuation requires serialized scenario metadata")
    saved = ScenarioSpec.model_validate(restore_model_data(saved_data, ScenarioSpec))
    if (
        not isinstance(saved.training, ReinforcementLearningSpec)
        or not isinstance(requested.training, ReinforcementLearningSpec)
        or saved.interaction is None
        or requested.interaction is None
    ):
        raise ValueError("RL continuation requires saved and requested learner and task settings")
    training = requested.training
    if [cb for cb in saved.callbacks if cb.required] != [
        cb for cb in requested.callbacks if cb.required
    ]:
        raise ValueError("RL checkpoint requires unchanged required callbacks")
    if list(saved.pipeline.stages.items()) != list(requested.pipeline.stages.items()):
        raise ValueError("RL checkpoint requires an unchanged actor graph")
    current_contract = contract or requested.interaction.environment.describe()
    saved_contract = checkpoint.get("rl_interaction_contract")
    if saved_contract is None:
        saved_contract = lower_model(saved.interaction.environment.describe())
    else:
        saved_contract = lower_model(InteractionContract.model_validate(saved_contract))
    saved_task = checkpoint.get("rl_task_identity")
    current_task = _resume_task(requested)
    if saved_task is None:
        if "task_sources" in current_task:
            raise ValueError("RL checkpoint has no saved native task source identity")
        saved_task = _resume_task(saved)
    if (
        _strip_field_descriptions(saved_contract)
        != _strip_field_descriptions(lower_model(current_contract))
        or _strip_field_descriptions(saved_task) != current_task
        or saved.policy != requested.policy
        or saved.training.algorithm != training.algorithm
        or saved.training.precision != training.precision
        or saved.training.collector.num_envs_per_collector
        != training.collector.num_envs_per_collector
        or saved.training.collector.num_collectors != training.collector.num_collectors
        or saved.training.collector.policy_sync_interval_batches
        != training.collector.policy_sync_interval_batches
    ):
        kind = "Grouped" if current_contract.groups else "RL"
        raise ValueError(
            f"{kind} checkpoint requires unchanged task configuration, contracts, "
            "sharing, algorithm and count"
        )
    world_size = checkpoint.get("rl_world_size", 1)
    initialization = checkpoint["hyper_parameters"].get("runtime_metadata") or {}
    if (
        world_size > 1 or initialization.get("parent_checkpoint")
        or training.algorithm.supports_action_chunks
    ) and (
        saved.training.frames_per_batch != training.frames_per_batch
        or saved.training.seed != training.seed
    ):
        raise ValueError("RL checkpoint requires unchanged frame geometry and base seed")
    return world_size, saved.training.total_frames


class NexuRLLightningModule(L.LightningModule):
    """Finite rollout batches with checkpoint-visible algorithm-owned auxiliaries."""

    automatic_optimization = False
    frames: torch.Tensor
    batches: torch.Tensor

    def __init__(self, scenario, policy=None, runtime_metadata=None):
        super().__init__()
        if not isinstance(scenario, ScenarioSpec):
            scenario = ScenarioSpec.model_validate(restore_model_data(scenario, ScenarioSpec))
        if not isinstance(scenario.training, ReinforcementLearningSpec):
            raise ValueError("NexuRLLightningModule requires reinforcement training")
        assert scenario.interaction is not None and scenario.policy is not None
        _, evaluation, _ = resolve_policy_evaluation(scenario)
        preflight_rl_training(
            scenario.interaction.environment, scenario.training, evaluation=evaluation
        )
        self.scenario = scenario
        self.fit_device: str | None = None
        self.training_spec = scenario.training
        if policy is None:
            if scenario.training.seed is not None:
                L.seed_everything(scenario.training.seed, workers=True)
            policy = CompiledPolicy.from_pipeline(compile(scenario))
        self.policy: CompiledPolicy = policy
        self.algorithm: Any = scenario.training.algorithm.build(
            RLAlgorithmBuildContext(policy, policy.contract)
        )
        if not isinstance(self.algorithm, torch.nn.Module):
            raise TypeError("RL algorithms must build a checkpointable nn.Module")
        self._collector = None
        self._bounded_collector_factory = None
        self.spectator_port: int | None = None
        self._evaluation_cache = None
        self._pending_evaluation: tuple[tuple, ProcessEvaluation | RayEvaluation] | None = None
        self._next_evaluation_frame = None
        self._resume_world_size = None
        self._resume_frame_budget = None
        self.register_buffer("frames", torch.tensor(0, dtype=torch.int64))
        self.register_buffer("batches", torch.tensor(0, dtype=torch.int64))
        self.save_hyperparameters(
            {"scenario": lower_model(scenario), "runtime_metadata": runtime_metadata or {}}
        )

    @property
    def pipeline(self):
        return self.policy.pipeline

    @property
    def evaluation_spec(self):
        return self.scenario.policy_evaluation

    def forward(self, observation: TensorDict, *, deterministic=True):
        return self.policy(observation, deterministic=deterministic)

    def configure_optimizers(self):
        return self.algorithm.configure_optimizers()

    def on_save_checkpoint(self, checkpoint):
        from nexuml.tracking.logger import mlflow_run_id

        if run_id := mlflow_run_id(getattr(self._trainer, "loggers", None)):
            checkpoint["nexuml_mlflow_run_id"] = run_id
        checkpoint["rl_interaction_contract"] = lower_model(self.policy.contract)
        checkpoint["rl_task_identity"] = _resume_task(self.scenario)
        checkpoint["nexuml_frozen_parameters"] = [
            name
            for name, parameter in self.pipeline.named_parameters()
            if not parameter.requires_grad
        ]
        if self.trainer.world_size > 1:
            checkpoint["rl_world_size"] = self.trainer.world_size

    def on_load_checkpoint(self, checkpoint):
        self._resume_world_size, self._resume_frame_budget = validate_rl_continuation(
            checkpoint, self.scenario, contract=self.policy.contract
        )
        # A full restore supersedes any initialization applied to this module.
        self.hparams["runtime_metadata"] = (
            checkpoint["hyper_parameters"].get("runtime_metadata") or {}
        )
        if "nexuml_frozen_parameters" in checkpoint:
            self.pipeline._restore_frozen_parameters(checkpoint["nexuml_frozen_parameters"])
        self._close_snapshot()
        self._evaluation_cache = None

    def _fit_training(self, **updates):
        spec = self.training_spec
        collector = spec.collector
        if self.trainer.world_size > 1 and self.device.type == "cuda":
            collector = collector.model_copy(
                update={
                    "env_device": str(self.device),
                    "policy_device": str(self.device),
                    "storing_device": str(self.device),
                }
            )
        return spec.model_copy(update={"collector": collector, **updates})

    def _rank_guard(self, phase):
        return (
            collective_guard(self.trainer.strategy.root_device, phase)
            if self.trainer.world_size > 1
            else nullcontext()
        )

    def train_dataloader(self):
        remaining = max(0, self.training_spec.total_frames - int(self.frames))
        world_size = self.trainer.world_size
        global_batch = self.training_spec.frames_per_batch
        if world_size > 1 and remaining % global_batch:
            raise ValueError("Remaining DDP RL frames must be divisible by global frames_per_batch")
        rank_batch = global_batch // world_size
        if remaining and self._collector is None:
            assert self.scenario.interaction is not None
            seed = self.training_spec.seed
            if world_size > 1:
                assert seed is not None
                # A resumed rank starts a new stream, not the previous simulator trajectory.
                seed += (
                    int(self.batches)
                    * world_size
                    * self.training_spec.collector.num_envs_per_collector
                )
            with self._rank_guard("collector setup"):
                factory = (
                    self._bounded_collector_factory
                    or getattr(self.algorithm, "build_collector", build_collector)
                )
                algorithm = self.training_spec.algorithm
                warmup = getattr(algorithm, "warmup_frames", 0)
                if warmup:
                    algorithm = algorithm.model_copy(
                        update={"warmup_frames": max(0, warmup - int(self.frames))}
                    )
                self._collector = factory(
                    self.scenario.interaction.environment,
                    self._fit_training(
                        total_frames=remaining // world_size,
                        frames_per_batch=rank_batch,
                        seed=seed,
                        algorithm=algorithm,
                    ),
                    self.algorithm.rollout_policy,
                    self.device,
                    self.global_rank,
                    contract=self.policy.contract,
                    spectator_port=self.spectator_port,
                )
                if world_size > 1:
                    assert seed is not None
                    rank_seed = seed + self.global_rank
                    torch.random.default_generator.manual_seed(rank_seed)
                    if self.device.type == "cuda":
                        with torch.cuda.device(self.device):
                            torch.cuda.manual_seed(rank_seed)
        return DataLoader(
            RolloutDataset(
                self._collector if self._collector is not None else (),
                # Lightning adds restored epoch progress; collection owns only remaining frames.
                batches=int(self.batches) + -(-remaining // global_batch) if remaining else 0,
                rank_batch=rank_batch if world_size > 1 else None,
                remaining_batches=remaining // global_batch,
                device=self.device,
            ),
            batch_size=None,
            num_workers=0,
            collate_fn=lambda rollout: rollout,
        )

    def transfer_batch_to_device(self, batch, device, dataloader_idx):
        return batch.to(device)

    def training_step(self, rollout, batch_idx):
        self._evaluation_cache = None
        optimizers = self.optimizers()
        if not isinstance(optimizers, (list, tuple)):
            optimizers = [optimizers]
        metrics = self.algorithm.update(rollout, lightning_module=self, optimizers=optimizers)
        if isinstance(rollout, TensorDict) and "reward" in rollout["next"].keys():
            metrics["reward"] = rollout["next", "reward"].float().mean()
        if self.trainer.world_size > 1:
            # Equal rank-local batch sizes make one vector mean equivalent to scalar syncs.
            names = sorted(metrics)
            values = torch.stack(
                [torch.as_tensor(metrics[name], device=self.device).reshape(()) for name in names]
            )
            reduced = self.trainer.strategy.reduce(values, reduce_op="mean")
            metrics = dict(zip(names, reduced.unbind(), strict=True))
        self.frames.add_(rollout.numel() * self.trainer.world_size)
        self.batches.add_(1)
        self.log_dict(
            {f"train/rl/{name}": value for name, value in metrics.items()},
            on_step=True,
            on_epoch=False,
            batch_size=rollout.numel(),
        )
        self.log("train/rl/frames", self.frames.float(), on_step=True, on_epoch=False, batch_size=1)
        for group in self.policy.contract.groups:
            self.log(
                f"train/rl/{group}/agent_reward_mean",
                rollout["next", group, "reward"].float().mean(),
                on_step=True,
                on_epoch=False,
                batch_size=1,
            )
        collector = self.training_spec.collector
        shared_actor = (
            collector.backend == "direct"
            and getattr(self._collector, "policy", None) is self.algorithm.rollout_policy
        )
        sync_interval = collector.policy_sync_interval_batches
        if not shared_actor and (sync_interval == 1 or int(self.batches) % sync_interval == 0):
            with self._rank_guard("policy synchronization"):
                synchronize_policy(self._collector, self.algorithm.rollout_policy)
        interval = self.training_spec.evaluation.every_n_frames
        if self.evaluation_spec.episodes and interval is not None:
            with self._rank_guard("periodic evaluation"):
                if self.trainer.is_global_zero:
                    if (
                        self._next_evaluation_frame is not None
                        and int(self.frames) >= self._next_evaluation_frame
                    ):
                        self._request_fit_evaluation()
                        self._next_evaluation_frame = (int(self.frames) // interval + 1) * interval
                    else:
                        self._finish_snapshot(wait=False)

    def on_fit_start(self):
        self.fit_device = str(self.device)
        assert self.scenario.interaction is not None
        world_size = self.trainer.world_size
        if self._resume_world_size is not None and world_size != self._resume_world_size:
            raise ValueError("RL checkpoint continuation requires the saved learner world size")
        if (
            self._resume_world_size is not None
            and (world_size > 1 or self._resume_frame_budget != self.training_spec.total_frames)
            and int(self.frames) > self.training_spec.total_frames
        ):
            raise ValueError(
                "RL total_frames is smaller than the checkpoint's restored frame count"
            )
        if world_size > 1:
            from lightning.pytorch.strategies import DDPStrategy

            ensure_distributed_semantics(
                self.scenario,
                world_size=world_size,
                accelerator=self.device.type,
                contract=self.policy.contract,
            )
            if not isinstance(self.trainer.strategy, DDPStrategy):
                raise ValueError("Distributed RL requires Lightning DDP")
            backend = "nccl" if self.device.type == "cuda" else "gloo"
            if torch.distributed.get_backend() != backend:
                raise ValueError(f"Distributed RL on {self.device.type} requires {backend}")
            if any(
                isinstance(module, torch.nn.modules.batchnorm._BatchNorm)
                for module in self.modules()
            ):
                raise ValueError("DDP PPO does not support batch-dependent BatchNorm")
        from nexuml.tracking.logger import preflight_evaluation_media

        spec = self.evaluation_spec
        schedule = self.training_spec.evaluation
        with self._rank_guard("fit setup"):
            preflight_rl_training(
                self.scenario.interaction.environment,
                self._fit_training(),
                device=str(self.device),
                evaluation=spec,
            )
            if not self.trainer.is_global_zero:
                return
            if (
                spec.episodes
                and spec.process is not None
                and spec.process.device.startswith("cuda:")
            ):
                evaluator = torch.device(spec.process.device)
                if world_size > 1:
                    raise ValueError(
                        "DDP GPU evaluation requires an independently reserved Ray GPU"
                    )
                if evaluator.index >= torch.cuda.device_count():
                    raise ValueError(f"Snapshot evaluator GPU {evaluator} is unavailable")
                if self.device == evaluator:
                    raise ValueError("Snapshot evaluator GPU must differ from the learner GPU")
                collector = self.training_spec.collector
                if collector.backend != "ray" and any(
                    device.type == "cuda" and (device.index or 0) == evaluator.index
                    for device in map(
                        torch.device,
                        (
                            collector.env_device,
                            collector.storing_device,
                            str(self.device)
                            if collector.policy_device == "auto"
                            else collector.policy_device,
                        ),
                    )
                ):
                    raise ValueError(
                        "Snapshot evaluator GPU must differ from local collection GPUs"
                    )
            if spec.episodes and spec.ray is not None:
                from nexuml.evaluation._ray import require_ray_runtime

                require_ray_runtime()
            preflight_evaluation_media(self.trainer.loggers, spec.video)
            if schedule.every_n_frames is not None:
                self._next_evaluation_frame = (
                    int(self.frames) // schedule.every_n_frames + 1
                ) * schedule.every_n_frames
            if spec.episodes and schedule.at_start and int(self.frames) == 0:
                self._request_fit_evaluation()

    def on_fit_end(self):
        spec = self.evaluation_spec
        schedule = self.training_spec.evaluation
        # Fit-end also runs when a resumed checkpoint has no remaining training batches.
        if spec.episodes and (
            schedule.at_start
            or schedule.every_n_frames
            or spec.video.enabled
            or spec.ray is not None
            or spec.process is not None
        ):
            with self._rank_guard("final evaluation"):
                self.evaluate_current_policy()

    def on_train_epoch_end(self):
        # RL runs one finite rollout stream, including when reopening a completed checkpoint.
        self.trainer.should_stop = True

    def _request_fit_evaluation(self) -> None:
        placement = self.evaluation_spec.process or self.evaluation_spec.ray
        if placement is not None and placement.scheduling == "skip_if_busy":
            self.evaluate_current_policy(allow_skip=True)
        else:
            self.evaluate_current_policy()

    def _finish_snapshot(self, *, wait: bool) -> None:
        if self._pending_evaluation is None:
            return
        key, pending = self._pending_evaluation
        report = pending.result(wait=wait, check_cancelled=self._check_snapshot_cancelled)
        if report is not None:
            from nexuml.evaluation._process import ProcessEvaluation

            self._check_snapshot_cancelled()
            if isinstance(pending, ProcessEvaluation):
                pending.publish_media(self.trainer.loggers, report)
            self._close_snapshot()
            self._publish_snapshot(report)
            self._evaluation_cache = (key, dict(report["metrics"]))

    def _check_snapshot_cancelled(self) -> None:
        if self.trainer.received_sigterm:
            from lightning.pytorch.utilities.exceptions import SIGTERMException

            raise SIGTERMException

    def _close_snapshot(self) -> None:
        if self._pending_evaluation is not None:
            _, pending = self._pending_evaluation
            self._pending_evaluation = None
            pending.close()

    def _publish_snapshot(self, report: dict) -> None:
        import json

        from nexuml.tracking.logger import log_text_artifact

        step = report["source_training_frames"]
        if self.trainer.loggers:
            log_text_artifact(
                self.trainer.loggers,
                json.dumps(report, allow_nan=False),
                f"evaluation-frame-{step:012d}.json",
            )
        self._publish_evaluation_metrics(report["metrics"], step)

    def _publish_evaluation_metrics(self, metrics: dict, step: int) -> None:
        if metrics:
            for logger in self.trainer.loggers:
                logger.log_metrics(metrics, step=step)

    def evaluate_current_policy(self, *, allow_skip: bool = False) -> dict[str, float]:
        """Report one evaluation per unchanged policy/frame/configuration state.

        Returns:
            Scalar episode metrics, or an empty dict when scheduled without waiting.
        """
        from nexuml.tracking.logger import log_evaluation_media

        if not self.trainer.is_global_zero:
            return {}
        self._finish_snapshot(wait=not allow_skip)
        definition, spec, seed = resolve_policy_evaluation(self.scenario)
        if not spec.episodes:
            return {}
        step = int(self.frames)
        key = (
            id(self.policy),
            step,
            int(self.batches),
            spec.model_dump_json(),
            seed,
            type(definition),
            lower_model(definition),
        )
        state = dict(self.policy.named_parameters()) | dict(self.policy.named_buffers())
        if self._evaluation_cache is not None:
            (cached_key, cached_state), metrics = self._evaluation_cache
            if key == cached_key:
                try:
                    torch.testing.assert_close(
                        {name: value.detach().cpu() for name, value in state.items()},
                        cached_state,
                        rtol=0,
                        atol=0,
                        equal_nan=True,
                    )
                except AssertionError:
                    pass
                else:
                    return dict(metrics)

        def publish(frames, metadata):
            log_evaluation_media(self.trainer.loggers, frames, metadata, spec.video, step=step)

        independent = spec.process is not None or spec.ray is not None
        if independent:
            self._check_snapshot_cancelled()
            if self._pending_evaluation is not None:
                _, pending = self._pending_evaluation
                self._publish_evaluation_metrics({"eval/rl/snapshot_skipped": 1}, step)
                if not self.trainer.loggers:
                    logging.getLogger(__name__).info(
                        "Skipped evaluation at frame %d: snapshot %d still running",
                        step,
                        pending.frame,
                    )
                return {}

        # A late result belongs to the values evaluated at request time.
        request = (
            key,
            {name: value.detach().to("cpu", copy=True) for name, value in state.items()},
        )
        if independent:
            from nexuml.evaluation._process import launch_snapshot

            pending = launch_snapshot(self.policy, self.scenario, owner=self)
            self._pending_evaluation = (request, pending)
            if allow_skip:
                return {}
            self._finish_snapshot(wait=True)
            assert self._evaluation_cache is not None and self._evaluation_cache[0] is request
            return dict(self._evaluation_cache[1])
        metrics = evaluate_policy(self.policy, self.scenario, media_sink=publish, frame_step=step)
        self._publish_evaluation_metrics(metrics, step)
        self._evaluation_cache = (request, dict(metrics))
        return metrics

    def teardown(self, stage):
        self.close_fit_resources()

    def close_fit_resources(self):
        try:
            self._close_snapshot()
        finally:
            self.close_collection()

    def close_collection(self):
        if self._collector is not None:
            collector, self._collector = self._collector, None
            collector.shutdown()
