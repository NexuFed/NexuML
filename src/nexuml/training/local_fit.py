"""Bounded, in-process fits of an operator-owned recipe; no transport or code loading."""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import contextmanager, nullcontext
from dataclasses import asdict, dataclass
from functools import partial
import hashlib
from itertools import groupby
import json
import math
import os
from pathlib import Path
import random
import re
import signal
import sys
from tempfile import TemporaryDirectory
from threading import RLock, current_thread, main_thread
from typing import Any, Literal

import lightning as L
import numpy as np
import torch

from nexuml.core.base_layer import PipelineLayer
from nexuml.core.compiler import compile
from nexuml.core.components import EnvironmentDefinition
from nexuml.core.policy import CompiledPolicy
from nexuml.core.post_train_layer import PostTrainFitLayer
from nexuml.core.serialization import lower_component, lower_model
from nexuml.core.types import DataSpec, ReinforcementLearningSpec, ScenarioSpec, TrainingSpec
from nexuml.data.episode_sampling import EpisodeSchedule
from nexuml.data.module import SampleSplit, SampleViewTransform
from nexuml.interaction.task_sampling import (
    EnvironmentSamplingSpec,
    SceneTaskSampling,
    allocate_task_quotas,
)
from nexuml.reinforcement.collector import TaskBatchCollector, build_collector
from nexuml.training.interactive_continuation import (
    InteractiveContinuation,
    _InteractiveCheckpoint,
    preserve_learner_rng,
)
from nexuml.training.lightning import AdditionalObjective, NexuLightningModule, NexuSession
from nexuml.training.reinforcement import NexuRLLightningModule
from nexuml.training.sample_continuation import (
    NumericalCheckpoint,
    SampleCheckpoint,
    SampleOptimizerHistory,
    _SampleContinuation,
)

_SCHEMA_VERSION = 4
_StateScope = Literal["pipeline", "actor"]
_SAMPLE_OPERATIONS = RLock()


@dataclass(frozen=True)
class SampleView:
    """Ordered positions in a fixed split of an installed dataset revision."""

    source_revision: str
    split: SampleSplit
    indices: tuple[int, ...]
    digest: str | None = None

    def __post_init__(self) -> None:
        if (
            type(self.source_revision) is not str
            or not self.source_revision.strip()
            or self.split not in ("train", "val", "test")
        ):
            raise ValueError("A sample view requires a source revision and a valid split")
        if (
            not isinstance(self.indices, tuple)
            or not self.indices
            or any(type(index) is not int or index < 0 for index in self.indices)
            or len(set(self.indices)) != len(self.indices)
        ):
            raise ValueError("Sample view indices must be distinct nonnegative integers")
        if self.digest is not None and self.digest != self.sha256:
            raise ValueError("Sample view digest does not match the ordered assignment")

    @property
    def sha256(self) -> str:
        return _hash([self.source_revision, self.split, self.indices])


@dataclass(frozen=True)
class SampleScope:
    """Local authorization for the installed recipe's split; None allows the entire split."""

    source_revision: str
    split: SampleSplit
    allowed_indices: frozenset[int] | None = None
    identity_columns: tuple[str, ...] = ()
    identity_sha256: str | None = None

    def authorize(self, view: SampleView) -> None:
        if view.source_revision != self.source_revision:
            raise ValueError("Sample view source revision is not authorized")
        if view.split != self.split:
            raise ValueError("Sample view split is not authorized")
        if self.allowed_indices is not None and not self.allowed_indices.issuperset(view.indices):
            raise ValueError("Sample view includes an unauthorized index")

    @staticmethod
    def metadata_sha256(columns, rows) -> str:
        """Hash ordered scalar source identities and any approved label columns.

        Returns:
            Hex SHA-256 of the column names and ordered rows.

        Raises:
            ValueError: If column names are missing or a value is not a supported scalar.
        """
        values = tuple(rows)
        if not columns or any(
            type(value) not in (int, str, bool) for row in values for value in row
        ):
            raise ValueError("Sample identities require non-null scalar metadata")
        return _hash([columns, values])

    def verify_metadata(self, meta) -> None:
        """Check the approved full split before binding the requested positions.

        Raises:
            ValueError: If required identity columns or ordered identities differ.
        """
        if self.identity_sha256 is None and not self.identity_columns:
            return
        if meta is None or not {"split", *self.identity_columns} <= set(meta):
            raise ValueError("The installed source is missing approved sample identity columns")
        rows = meta.loc[meta["split"] == self.split, list(self.identity_columns)]
        if (
            self.metadata_sha256(self.identity_columns, rows.itertuples(index=False, name=None))
            != self.identity_sha256
        ):
            raise ValueError("The installed sample identities or split order differ from approval")


def _hash(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _state_hash(tensors: Mapping[str, torch.Tensor]) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(tensors.items()):
        value = tensor.detach().cpu().contiguous()
        digest.update(json.dumps([name, str(value.dtype), list(value.shape)]).encode())
        flat = value.reshape(-1)
        # A singleton is considered contiguous even when its element stride is zero.
        if flat.stride(0) != 1:
            flat = flat.clone(memory_format=torch.contiguous_format)
        digest.update(flat.view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def _validate_tensors(tensors, expected) -> None:
    if not isinstance(tensors, Mapping) or set(tensors) != set(expected):
        raise ValueError("Model state requires exactly the approved named tensors")
    for name, reference in expected.items():
        tensor = tensors[name]
        if (
            type(tensor) is not torch.Tensor
            or tensor.layout != torch.strided
            or tensor.device.type == "meta"
            or tensor.shape != reference.shape
            or tensor.dtype != reference.dtype
            or not torch.isfinite(tensor).all()
        ):
            raise ValueError("Model tensor shape, dtype, layout or finiteness differs")


def _check_recipe(recipe, *, sample_view: bool = False) -> None:
    from nexuml.execution.definitions import LocalExecution

    if not isinstance(recipe, ScenarioSpec) or not isinstance(recipe.training, TrainingSpec):
        raise ValueError(
            "trusted_recipe must be an operator-installed dataset-training ScenarioSpec"
        )
    if (
        recipe.checkpoint is not None
        or recipe.callbacks
        or not isinstance(recipe.execution, LocalExecution)
    ):
        raise ValueError(
            "Local fit requires a fresh local session without checkpoints or callbacks"
        )
    if recipe.data.preprocessing.enabled or not isinstance(recipe.training.batch_size, int):
        raise ValueError("Local fit requires explicit prepared inputs and a fixed batch size")
    loader = recipe.data.loader
    if loader.backend.component_name != "torch":
        raise ValueError("Local fit requires the native TorchLoader")
    if not sample_view and (loader.num_workers or loader.weighted_sampling):
        raise ValueError("Local fit requires the deterministic single-process TorchLoader")
    if sample_view and loader.episode_sampling is not None:
        raise ValueError("Sample fits cannot use episode sampling")
    if sample_view and loader.num_workers and loader.persistent_workers:
        raise ValueError("Sample views require operation-owned, nonpersistent loader workers")


def _apply_trainable_scope(
    pipeline: torch.nn.Module, trainable_names: tuple[str, ...] | None
) -> set[str]:
    eligible = {name for name, param in pipeline.named_parameters() if param.requires_grad}
    trainable = eligible
    if trainable_names is not None:
        if (
            not isinstance(trainable_names, tuple)
            or not trainable_names
            or any(type(name) is not str for name in trainable_names)
            or len(set(trainable_names)) != len(trainable_names)
        ):
            raise ValueError("Trainable scope requires a nonempty tuple of unique parameter names")
        trainable = set(trainable_names)
        if not trainable <= eligible:
            raise ValueError("Trainable scope requires originally trainable parameter names")
    if not trainable:
        raise ValueError("Local fit requires a nonempty trainable scope")
    for name, param in pipeline.named_parameters():
        param.requires_grad_(name in trainable)
    return trainable


def _resolve_state_scope(interactive: bool, state_scope: _StateScope | None) -> _StateScope:
    if state_scope is None:
        return "actor" if interactive else "pipeline"
    if state_scope not in ("pipeline", "actor"):
        raise ValueError("state_scope must be 'pipeline' or 'actor'")
    if interactive and state_scope != "actor":
        raise ValueError("Interactive local fit requires complete actor state")
    return state_scope


def local_fit_manifest(
    trusted_recipe: ScenarioSpec,
    initial_tensors: Mapping[str, torch.Tensor],
    *,
    trainable_names: tuple[str, ...] | None = None,
    state_scope: _StateScope | None = None,
    sample_scope: SampleScope | None = None,
) -> dict[str, Any]:
    """Describe exact numeric state and locally installed model/physical semantics.

    The caller, not a remote request, owns ``trusted_recipe``. Build the expected
    manifest locally; never resolve an import, recipe or dataset from this manifest.
    ``trainable_names`` may select only originally trainable parameters by exact name.
    Dataset recipes default to ``state_scope="pipeline"`` and may opt into ``"actor"``.
    Interactive recipes require complete named actor state.
    Pass ``sample_scope`` to include the installed sample buffer policies.

    Returns:
        A numeric-state schema with content-pinned architecture and base identity.

    Raises:
        ValueError: If the recipe, numeric state or scope is unsupported.
    """
    interactive = isinstance(trusted_recipe, ScenarioSpec) and isinstance(
        trusted_recipe.training, ReinforcementLearningSpec
    )
    scope = _resolve_state_scope(interactive, state_scope)
    if sample_scope is not None and (interactive or scope != "pipeline"):
        raise ValueError("A sample manifest requires a dataset pipeline")
    if interactive:
        _check_interactive_recipe(trusted_recipe)
    else:
        _check_recipe(trusted_recipe, sample_view=sample_scope is not None)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(0)
        pipeline = compile(trusted_recipe)
        if scope == "actor" and isinstance(trusted_recipe.training, TrainingSpec):
            _remove_dataset_objective(pipeline, trusted_recipe.training)
        model = CompiledPolicy.from_pipeline(pipeline) if scope == "actor" else pipeline
    return _model_manifest(
        model, initial_tensors, trainable_names, sample_view=sample_scope is not None
    )


def _remove_dataset_objective(pipeline, training):
    """Keep the actor prefix of a trusted recipe with a stateless supervised objective suffix.

    Raises:
        ValueError: If objective state or interleaved losses prevent an exact actor binding.
    """
    for name in reversed(tuple(pipeline.stages)):
        stage = pipeline.resolved_config.pipeline.stages[name]
        if not stage or not all(
            layer.label_key is not None
            and not layer.label_in_x
            and layer.keys_out
            and set(layer.keys_out) <= training.loss_keys.keys()
            for layer in stage
        ):
            break
        if pipeline.stages[name].state_dict():
            raise ValueError("A local dataset objective outside the actor must be stateless")
        del pipeline.stages[name]
    if not pipeline.stages or any(
        key in training.loss_keys
        for name in pipeline.stages
        for layer in pipeline.resolved_config.pipeline.stages[name]
        for key in layer.keys_out
    ):
        raise ValueError("Actor local fit requires a separate terminal dataset objective")


@dataclass(frozen=True)
class LocalFitResult:
    """Shareable full numeric update; no session, paths, episodes or optimizer state."""

    updated_tensors: dict[str, torch.Tensor]
    metrics: dict[str, float]
    train_windows: int
    episodes: int
    provenance: dict[str, Any]


class _Consumption(L.Callback):
    def __init__(self, *, record_lr: bool = False, record_epochs: bool = False):
        self.samples = 0
        self.batches = 0
        self.loss_totals: dict[str, float] = {}
        self.record_lr = record_lr
        self.record_epochs = record_epochs
        self.lr_changes: list[dict[str, Any]] = []
        self.epoch_windows: dict[int, int] = {}

    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
        if self.record_lr:
            rates = [
                float(group["lr"])
                for optimizer in trainer.optimizers
                for group in optimizer.param_groups
            ]
            if not self.lr_changes or rates != self.lr_changes[-1]["rates"]:
                if not all(math.isfinite(rate) for rate in rates):
                    raise ValueError("Local fit produced a nonfinite learning rate")
                self.lr_changes.append({"step": trainer.global_step, "rates": rates})

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if outputs is None or not torch.isfinite(outputs["loss"]).all():
            raise ValueError("Local fit produced a nonfinite loss")
        size = batch[0].batch_size[0]
        self.samples += size
        self.batches += 1
        for key, value in outputs.get("batch_losses", {}).items():
            self.loss_totals[key] = self.loss_totals.get(key, 0.0) + value
        if self.record_epochs:
            epoch = trainer.current_epoch
            self.epoch_windows[epoch] = self.epoch_windows.get(epoch, 0) + size


def _weighted_episode_receipt(schedule: EpisodeSchedule, consumed: Mapping[int, int]):
    counts = {
        task: {
            "eligible_episodes": schedule.eligible.get(task, (0, 0))[0],
            "eligible_windows": schedule.eligible.get(task, (0, 0))[1],
            "requested_draws_per_epoch": schedule.requested.get(task, 0),
            "scheduled_draws_per_epoch": 0,
            "completed_draws": 0,
            "partial_draws": 0,
            "consumed_windows": 0,
        }
        for task in sorted(schedule.eligible.keys() | schedule.requested.keys())
    }
    for task, _ in schedule.draws:
        counts[task]["scheduled_draws_per_epoch"] += 1
    for remaining in consumed.values():
        for task, windows in schedule.draws:
            if not remaining:
                break
            visited = min(remaining, len(windows))
            remaining -= visited
            counts[task]["consumed_windows"] += visited
            key = "completed_draws" if visited == len(windows) else "partial_draws"
            counts[task][key] += 1
        if remaining:
            raise ValueError("Weighted fit consumed windows outside its scheduled draws")
    return counts


def _check_interactive_recipe(recipe: ScenarioSpec) -> None:
    from nexuml.execution.definitions import LocalExecution

    training = recipe.training
    assert isinstance(training, ReinforcementLearningSpec)
    if recipe.interaction is None or recipe.policy is None:
        raise ValueError("Interactive local fit requires an installed environment and actor")
    env = recipe.interaction.environment
    env.validate_local_fit()
    collector = training.collector
    if (
        recipe.checkpoint is not None
        or recipe.callbacks
        or not isinstance(recipe.execution, LocalExecution)
        or not training.algorithm.supports_bounded_local_fit
        or training.strategy != "auto"
        or training.devices != 1
        or training.precision != "32-true"
        or collector.backend != "direct"
        or not collector.sync
        or collector.num_collectors != 1
        or collector.policy_sync_interval_batches != 1
        or training.frames_per_batch % collector.num_envs_per_collector
    ):
        raise ValueError("Interactive local fit requires a fresh direct synchronous local recipe")
    evaluation = recipe.policy_evaluation
    schedule = training.evaluation
    if (
        (evaluation is not None and evaluation.episodes)
        or schedule.at_start
        or schedule.every_n_frames
    ):
        raise ValueError("Interactive local fit does not perform evaluation or recording")
    contract = env.describe()
    if (
        contract.groups
        or contract.physical is None
        or contract.control_period_s is None
        or any(
            field.physical is None and field.sensor is None
            for field in contract.observations.values()
        )
        or any(
            field.physical is None or field.physical.control_mode is None
            for field in contract.actions.values()
        )
    ):
        raise ValueError("Interactive local fit requires typed single-actor physical semantics")


def _model_manifest(model, initial_tensors, trainable_names, *, sample_view=False):
    actor = isinstance(model, CompiledPolicy)
    pipeline = model.pipeline if actor else model
    config = pipeline.resolved_config
    state = model.state_dict()
    _validate_tensors(initial_tensors, state)
    parameters = dict(model.named_parameters())
    buffers = dict(model.named_buffers())
    if set(state) - (parameters.keys() | buffers.keys()):
        raise ValueError("Shared model state must contain only named parameters and buffers")
    persistent_buffers = buffers.keys() & state.keys()
    mutable = _sample_buffer_roles(pipeline) if sample_view else {}
    fixed_buffers = persistent_buffers - {
        name for name, role in mutable.items() if role == "returned_buffer"
    }
    if (actor or sample_view or config.data.loader.episode_sampling is not None) and (
        _state_hash({name: initial_tensors[name] for name in fixed_buffers})
        != _state_hash({name: state[name] for name in fixed_buffers})
    ):
        raise ValueError("Shared buffers must match the installed immutable model buffers")
    trainable = _apply_trainable_scope(model, trainable_names)
    if not trainable <= set(state) or (
        actor and any(not name.startswith("pipeline.") for name in trainable)
    ):
        raise ValueError("Local fit only updates parameters of the shared pipeline")
    graph = [
        (name, [lower_model(layer) for layer in config.pipeline.stages[name]])
        for name in pipeline.stages
    ]
    for _, layers in graph:
        for layer in layers:
            if isinstance(layer["keys_in"], dict):
                layer["keys_in"] = list(layer["keys_in"].items())
    contract = (
        model.contract
        if actor
        else (config.interaction.environment.describe() if config.interaction is not None else None)
    )
    semantics = lower_model(contract) if contract is not None else None
    if semantics is not None:
        for key in ("num_envs", "critic_observations", "team_reward"):
            semantics.pop(key, None)
        if semantics.get("physical") is not None:
            for key in ("asset_source", "asset_id"):
                semantics["physical"].pop(key)
        for role in ("observations", "actions"):
            for field in semantics[role].values():
                field.pop("description", None)
    data = lower_model(config.data)
    architecture = _hash(
        {
            "pipeline": graph,
            "policy": lower_model(config.policy) if config.policy is not None else None,
            "inputs": None if actor else data["input_contracts"],
            "input_shapes": None if actor else data["input_shapes"],
            "num_classes": None if actor else data["num_classes"],
            **({"sample_buffer_roles": mutable} if mutable else {}),
        }
    )
    return {
        "schema_version": _SCHEMA_VERSION,
        "update_kind": "full",
        "scope": "actor" if actor else "pipeline",
        "base": {"tensor_sha256": _state_hash(initial_tensors)},
        "manifest": {
            "architecture_sha256": architecture,
            "actor_semantics": semantics,
            "tensors": {
                name: {
                    "shape": list(value.shape),
                    "dtype": str(value.dtype).removeprefix("torch."),
                    "role": (
                        "trainable_parameter"
                        if name in trainable
                        else "frozen_parameter"
                        if name in parameters
                        else mutable.get(name, "frozen_buffer")
                    ),
                }
                for name, value in state.items()
            },
        },
    }


def _approved_base(model_manifest, expected, initial_tensors):
    try:
        matches = _hash(dict(model_manifest)) == _hash(expected)
    except (TypeError, ValueError):
        matches = False
    if not matches:
        raise ValueError(
            "Model manifest or approved base differs from installed physical semantics"
        )
    state = {name: value.detach().cpu().clone() for name, value in initial_tensors.items()}
    if _state_hash(state) != expected["base"]["tensor_sha256"]:
        raise ValueError("Model base changed during validation")
    return state


def _validate_update(updated, base, expected):
    _validate_tensors(updated, base)
    frozen = [
        name
        for name, field in expected["manifest"]["tensors"].items()
        if field["role"] not in ("trainable_parameter", "returned_buffer")
    ]
    if _state_hash({name: updated[name] for name in frozen}) != _state_hash(
        {name: base[name] for name in frozen}
    ):
        raise ValueError("Local fit changed a tensor outside the shared trainable scope")


def _implementation_hash(model):
    sources = {}
    for module_name in {type(module).__module__ for module in model.modules()}:
        filename = getattr(sys.modules.get(module_name), "__file__", None)
        if filename is not None and Path(filename).is_file():
            with Path(filename).open("rb") as stream:
                sources[module_name] = hashlib.file_digest(stream, "sha256").hexdigest()
    return _hash(sources)


class _RolloutReceipt(L.Callback):
    def __init__(self, planned: dict[str, int] | None = None):
        self.episodes = 0
        self.tasks = (
            None
            if planned is None
            else {
                task: {
                    "planned_frames": frames,
                    "frames": 0,
                    "completed_episodes": 0,
                    "rollout_batches": 0,
                    "optimizer_steps": 0,
                }
                for task, frames in planned.items()
            }
        )
        self.steps = 0

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        episodes = int(batch["next", "done"].sum())
        self.episodes += episodes
        if self.tasks is not None:
            collector = pl_module._collector
            assert isinstance(collector, TaskBatchCollector)
            task = self.tasks[collector.current_task]
            task["frames"] += batch.numel()
            task["completed_episodes"] += episodes
            task["rollout_batches"] += 1
            task["optimizer_steps"] += trainer.global_step - self.steps
            self.steps = trainer.global_step
        if any(
            not torch.isfinite(value).all()
            for name, value in trainer.callback_metrics.items()
            if name.startswith("train/rl/")
        ):
            raise ValueError("Interactive local fit produced a nonfinite training metric")


def _environment_batches(env, tasks, sampling, training, device):
    from nexuml.evaluation.policy import _validate_actor_fields, _validate_evaluation_contract
    from nexuml.execution.semantics import preflight_rl_training

    if not isinstance(tasks, Mapping) or not isinstance(sampling, EnvironmentSamplingSpec):
        raise ValueError("Weighted environment fits need an installed task set and sampling spec")
    sampling = EnvironmentSamplingSpec.model_validate(sampling.model_dump())
    if sampling.unit != "transition":
        raise ValueError("Reset task sampling requires an installed scene")
    if sampling.planned_lanes is not None:
        raise ValueError("Planned lanes require sampling inside one installed scene")
    if sampling.weights.keys() - tasks.keys():
        raise ValueError("Environment sampling requests an unauthorized task")
    contract = env.describe()
    for task, mass in sampling.weights.items():
        if not mass:
            continue
        definition = tasks[task]
        if not isinstance(definition, EnvironmentDefinition):
            raise ValueError("Weighted fits require installed environment definitions")
        definition.validate_local_fit()
        actual = definition.describe()
        _validate_evaluation_contract(contract, actual, num_envs=contract.num_envs)
        _validate_actor_fields(contract, actual, exact=True)
        if (
            tuple(actual.observations) != tuple(contract.observations)
            or tuple(actual.actions) != tuple(contract.actions)
            or list(actual.critic_observations.items())
            != list(contract.critic_observations.items())
        ):
            raise ValueError("Task observation, action or critic order differs from the base")
    batches = training.total_frames // training.frames_per_batch
    counts = allocate_task_quotas(sampling.weights, batches, exact=sampling.rounding == "exact")
    order = [task for task in sorted(counts) for _ in range(counts[task])]
    random.Random(training.seed).shuffle(order)
    planned_tasks = tuple(tasks[task] for task in sorted(set(order)))
    env.validate_local_task_sequence(planned_tasks)
    for definition in planned_tasks:
        definition.validate_local_task_sequence(planned_tasks)
    segments = []
    seed = training.seed
    for task, draws in groupby(order):
        frames = sum(1 for _ in draws) * training.frames_per_batch
        settings = training.model_copy(update={"total_frames": frames, "seed": seed})
        preflight_rl_training(tasks[task], settings, device=device)
        segments.append((task, settings))
        seed = (seed + frames) % 2**32
    return segments, {
        task: counts.get(task, 0) * training.frames_per_batch for task in sampling.weights
    }


def _fit_interactive(
    recipe,
    initial_tensors,
    model_manifest,
    budget,
    seed,
    scope,
    device,
    environment_tasks,
    environment_sampling,
    continuation,
):
    from nexuml.execution.semantics import preflight_rl_training

    _check_interactive_recipe(recipe)
    training = recipe.training
    frames = budget.get("frames") if isinstance(budget, Mapping) else None
    if (
        type(frames) is not int
        or set(budget) != {"frames"}
        or not 0 < frames <= training.total_frames
        or frames % training.frames_per_batch
    ):
        raise ValueError(
            "Interactive local fit requires whole rollouts within the approved frame budget"
        )
    if device not in ("cpu", "cuda:0"):
        raise ValueError("Interactive local fit requires CPU or one visible CUDA device at cuda:0")
    env = recipe.interaction.environment
    effective = training.model_copy(update={"total_frames": frames, "seed": seed})
    preflight_rl_training(env, effective, device=device)
    segments, planned = [], None
    scene_sampling = None
    task_provenance: dict[str, Any] = {}
    if environment_tasks is not None:
        segments, planned = _environment_batches(
            env, environment_tasks, environment_sampling, effective, device
        )
        task_provenance = {
            "sampling": lower_model(environment_sampling),
            "task_set_sha256": _hash(
                {task: environment_tasks[task].checkpoint_identity() for task, _ in segments}
            ),
        }
    elif environment_sampling is not None:
        scene_tasks = env.describe_scene_tasks()
        if scene_tasks is None or not isinstance(environment_sampling, EnvironmentSamplingSpec):
            raise ValueError("Scene task sampling requires an installed scene task contract")
        sampling = EnvironmentSamplingSpec.model_validate(environment_sampling.model_dump())
        scene_sampling = SceneTaskSampling(
            scene_tasks, sampling, effective.collector.num_envs_per_collector, seed
        )
        task_provenance = {"sampling": lower_model(sampling)}
    recipe_hash = _hash(
        {
            "environment": env.checkpoint_identity(),
            "contract": lower_model(env.describe()),
            "training": lower_model(effective),
            "device": device,
            **task_provenance,
        }
    )
    scenario = recipe.model_copy(deep=True, update={"training": effective})
    with TemporaryDirectory(prefix="nexuml-local-fit-") as root:
        session = NexuSession(
            scenario,
            accelerator="cpu" if device == "cpu" else "gpu",
            devices=1,
            log_dir=root,
            enable_loggers=False,
            enable_progress_bar=False,
        )
        module = session.lightning_module
        assert isinstance(module, NexuRLLightningModule)
        expected = _model_manifest(module.policy, initial_tensors, scope)
        state = _approved_base(model_manifest, expected, initial_tensors)
        module.policy.load_state_dict(state, strict=True)
        rng_scope = (
            partial(preserve_learner_rng, torch.device(device)) if continuation else nullcontext
        )
        if segments:
            tasks = {task: environment_tasks[task].model_copy(deep=True) for task, _ in segments}

            def collector_factory(
                _env, _settings, policy, selected_device, rank, *, contract, spectator_port
            ):
                if spectator_port is not None:
                    raise ValueError("Weighted environment fits do not open a training viewer")
                return TaskBatchCollector(
                    tasks,
                    segments,
                    policy,
                    selected_device,
                    rank,
                    contract=contract,
                    rng_scope=rng_scope,
                )

            module._bounded_collector_factory = collector_factory
        elif scene_sampling is not None or continuation is not None:
            module._bounded_collector_factory = partial(
                build_collector, scene_sampling=scene_sampling, rng_scope=rng_scope
            )
        receipt = _RolloutReceipt(planned)
        trainer = session.trainer
        implementation = _implementation_hash(module)
        callbacks = getattr(trainer, "callbacks")
        callbacks.append(receipt)
        if continuation is not None:
            contract = _hash(
                {
                    "selection": asdict(continuation.selection),
                    "actor": expected["manifest"],
                    "environment": env.checkpoint_identity(),
                    "training": {
                        key: value
                        for key, value in lower_model(training).items()
                        if key not in ("seed", "total_frames")
                    },
                    "device": device,
                    "tasks": {
                        task: definition.checkpoint_identity()
                        for task, definition in (environment_tasks or {}).items()
                    },
                }
            )
            continuation.bind(module, contract, implementation)
            callbacks.append(continuation)
        session.fit()
        updated = {
            name: tensor.detach().cpu().clone()
            for name, tensor in module.policy.state_dict().items()
        }
        updates, steps = int(module.algorithm.updates), int(trainer.global_step)
        if int(module.frames) != frames or updates < 1 or steps < 1:
            raise ValueError("Interactive local fit did not meet the approved learning budget")
        if receipt.tasks is not None:
            if any(row["frames"] != row["planned_frames"] for row in receipt.tasks.values()):
                raise ValueError("Interactive local fit did not meet the allocated task budgets")
            task_provenance.update(tasks=receipt.tasks, stop_reason="transition_limit")
        elif scene_sampling is not None:
            task_provenance.update(
                tasks=scene_sampling.receipt(frames, receipt.episodes),
                stop_reason="transition_limit",
            )
        if not all(torch.isfinite(tensor).all() for tensor in module.state_dict().values()):
            raise ValueError("Interactive local fit produced nonfinite learning state")
    _validate_update(updated, state, expected)
    return LocalFitResult(
        updated,
        {"optimizer_steps": float(steps)},
        0,
        receipt.episodes,
        {
            "schema_version": _SCHEMA_VERSION,
            "update_kind": "full",
            "scope": expected["scope"],
            "model_manifest": expected,
            "recipe_sha256": recipe_hash,
            "implementation_sha256": implementation,
            "objective": lower_component(training.algorithm)["type"],
            "critic_mode": (
                "continue"
                if continuation and continuation.previous and continuation.selection.critic
                else "fresh"
            ),
            "optimizer_mode": (
                "continue"
                if continuation
                and continuation.previous
                and (
                    continuation.selection.critic_optimizer
                    or continuation.selection.actor_optimizer
                )
                else "reset"
            ),
            "frames": frames,
            "rollout_batches": int(module.batches),
            "completed_episodes": receipt.episodes,
            "minibatch_updates": updates,
            "optimizer_steps": steps,
            "updated_tensor_sha256": _state_hash(updated),
            **task_provenance,
        },
    )


def _episode_receipt(dataset, recipe) -> tuple[int, int, str]:
    meta = dataset.meta
    if meta is None or not {"episode_index", "frame_index", "timestamp", "split"} <= set(meta):
        raise ValueError("Local fit requires explicit episodic split/clock metadata")
    if (
        meta.empty
        or meta[["episode_index", "frame_index", "timestamp", "split"]].isna().any().any()
    ):
        raise ValueError("Local episode metadata is incomplete")
    if not set(meta["split"]) <= {"train", "val", "test"}:
        raise ValueError("Local fit requires fixed train/val/test partitions")
    for _, episode in meta.groupby("episode_index", sort=False):
        if episode["split"].nunique() != 1:
            raise ValueError("An episode crosses local data partitions")
        frames = episode["frame_index"].tolist()
        times = episode["timestamp"].tolist()
        if dataset.has_curated_episode_windows:
            if any(type(frame) is not int or frame < 0 for frame in frames) or any(
                b <= a for a, b in zip(frames, frames[1:])
            ):
                raise ValueError("Curated episode windows require ordered frame indices")
        elif frames != list(range(len(frames))):
            raise ValueError("Local episodes require complete ordered frames and finite timestamps")
        if not all(math.isfinite(t) for t in times):
            raise ValueError("Local episodes require finite timestamps")
        if (
            times[0] < 0
            or (not dataset.has_curated_episode_windows and times[0] != 0)
            or any(b <= a for a, b in zip(times, times[1:]))
        ):
            raise ValueError("Local episodes require a reset clock and increasing timestamps")
    train = meta[meta["split"] == "train"]
    if train.empty:
        raise ValueError("Local fit has no eligible training windows")
    contract = recipe.interaction.environment.describe() if recipe.interaction is not None else None
    chunk = recipe.policy.action_chunk if recipe.policy is not None else None
    if contract is not None:
        recorded = getattr(dataset, "info", {}).get("provenance", {}).get("interaction_contract")
        expected = lower_model(contract)
        if recorded != expected:
            raise ValueError("Local episode physical/processor contract differs from the recipe")
    digest = hashlib.sha256()
    digest.update(meta[["episode_index", "frame_index", "timestamp", "split"]].to_json().encode())
    for index in range(len(dataset)):
        x, y = dataset[index]
        if y is None:
            raise ValueError("Local fit requires numeric target windows")
        if contract is not None:
            if set(x.keys()) != set(contract.observations):
                raise ValueError("Local data includes undeclared actor inputs")
            CompiledPolicy._validate_fields(x, contract.observations, "Local observation")
            batch_suffix = ()
            if chunk is not None:
                # Bound policies can train on single actions or on a declared future-action window.
                for key, field in contract.actions.items():
                    mask = y.get(f"{key}_is_pad")
                    target = y.get(key)
                    if mask is not None or (
                        isinstance(target, torch.Tensor) and target.ndim > y.ndim + len(field.shape)
                    ):
                        batch_suffix = (chunk.horizon,)
                    if mask is not None and (
                        not isinstance(mask, torch.Tensor)
                        or mask.dtype != torch.bool
                        or mask.shape != (*y.batch_size, chunk.horizon)
                    ):
                        raise ValueError(
                            f"Local target {key + '_is_pad'!r} must be a boolean horizon mask"
                        )
            CompiledPolicy._validate_fields(
                y, contract.actions, "Local target", batch_suffix=batch_suffix
            )
        for side, values in (("x", x), ("y", y)):
            numeric = dict(values.items())
            for value in numeric.values():
                if type(value) is not torch.Tensor or not torch.isfinite(value).all():
                    raise ValueError("Local data must contain finite numeric windows")
            digest.update(side.encode())
            digest.update(_state_hash(numeric).encode())
    return len(train), int(train["episode_index"].nunique()), digest.hexdigest()


def _require_manifest(model_manifest):
    if (
        not isinstance(model_manifest, Mapping)
        or type(model_manifest.get("schema_version")) is not int
        or model_manifest["schema_version"] != _SCHEMA_VERSION
    ):
        raise ValueError(
            f"Local fit requires manifest schema {_SCHEMA_VERSION}; "
            "regenerate from the trusted ordered recipe and verified base tensors"
        )


def _device_and_seed(device, seed):
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("seed must be an unsigned 32-bit integer")
    if device == "cpu":
        return "cpu", 1
    if isinstance(device, str) and re.fullmatch(r"cuda:(0|[1-9][0-9]*)", device):
        index = int(device.split(":")[1])
        if not torch.cuda.is_available() or index >= torch.cuda.device_count():
            raise ValueError("Selected CUDA device is not available")
        return "gpu", f"{index},"  # An unseparated integer means a device count.
    raise ValueError("device must be 'cpu' or one explicit 'cuda:N' device")


def _seed_sample_rng(seed, device):
    random.seed(seed)
    np.random.seed(seed)
    torch.random.default_generator.manual_seed(seed)
    if device.type == "cuda":
        with torch.cuda.device(device):
            torch.cuda.manual_seed(seed)


@contextmanager
def _fit_rng(device, seed):
    # Lightning, Python transforms and worker initialization use process-global settings.
    devices = [] if device == "cpu" else [int(device.split(":")[1])]
    env_keys = ("PL_GLOBAL_SEED", "PL_SEED_WORKERS", "CUBLAS_WORKSPACE_CONFIG")
    with _SAMPLE_OPERATIONS, torch.random.fork_rng(devices=devices):
        env = {key: os.environ.get(key) for key in env_keys}
        python_state, numpy_state = random.getstate(), np.random.get_state()
        deterministic = torch.get_deterministic_debug_mode()
        benchmark = torch.backends.cudnn.benchmark
        matmul_precision = torch.get_float32_matmul_precision()
        sigint = signal.getsignal(signal.SIGINT) if current_thread() is main_thread() else None
        try:
            torch.set_float32_matmul_precision("highest")
            _seed_sample_rng(seed, torch.device(device))
            os.environ.update(PL_GLOBAL_SEED=str(seed), PL_SEED_WORKERS="1")
            yield
        except SystemExit as error:
            if isinstance(error.__context__, KeyboardInterrupt):
                raise error.__context__ from None
            raise
        finally:
            if sigint is not None and signal.getsignal(signal.SIGINT) != sigint:
                signal.signal(signal.SIGINT, sigint)
            random.setstate(python_state)
            np.random.set_state(numpy_state)
            torch.set_deterministic_debug_mode(deterministic)
            torch.backends.cudnn.benchmark = benchmark
            torch.set_float32_matmul_precision(matmul_precision)
            for key, value in env.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value


def _validate_sample_request(recipe, sample_scope, sample_view, splits):
    if (
        not isinstance(sample_scope, SampleScope)
        or not isinstance(sample_view, SampleView)
        or sample_view.split not in splits
    ):
        raise ValueError(
            f"A trusted sample scope and an authorized {' or '.join(splits)} view are required"
        )
    sample_scope.authorize(sample_view)
    if recipe.interaction is not None or recipe.policy is not None:
        raise ValueError("Sample views require an ordinary supervised dataset recipe")
    if recipe.training.strategy != "auto" or recipe.training.precision != "32-true":
        raise ValueError("Sample views require the single-device, full precision learning profile")


def local_fit(
    *,
    trusted_recipe: ScenarioSpec,
    initial_tensors: Mapping[str, torch.Tensor],
    model_manifest: Mapping[str, Any],
    local_data: DataSpec | None = None,
    budget: Mapping[str, int],
    seed: int,
    optimizer_mode: str = "reset",
    trainable_names: tuple[str, ...] | None = None,
    device: str = "cpu",
    state_scope: _StateScope | None = None,
    sample_scope: SampleScope | None = None,
    sample_view: SampleView | None = None,
    batch_size: int | None = None,
    learning_rate: float | None = None,
    sampler_seed: int | None = None,
    environment_tasks: Mapping[str, EnvironmentDefinition] | None = None,
    environment_sampling: EnvironmentSamplingSpec | None = None,
    additional_objective: AdditionalObjective | None = None,
    sample_optimizer: SampleOptimizerHistory | None = None,
    sample_view_transform: SampleViewTransform | None = None,
    _sample_continuation: _SampleContinuation | None = None,
    _interactive_continuation: _InteractiveCheckpoint | None = None,
) -> LocalFitResult:
    """Fit an approved dataset view or environment with NexuSession.

    ``local_data`` must exactly match the operator-owned recipe binding. Budgets
    contain exactly one positive integer, ``steps`` or ``epochs``. One frame is
    one eligible window in this first, non-chunked contract; counts are not steps.
    Calls are sequential single-process fits on CPU or one explicitly selected
    available ``cuda:N`` device, independent of any simulator. ``trainable_names``
    and ``state_scope`` must match the operator-approved manifest. An actor-scope
    dataset fit uses a stateless terminal loss stage outside the actor and
    carries the immutable adapter and processor state through unchanged.

    For supervised sample fits, pass the locally authorized ``sample_scope`` and
    requested ``sample_view`` instead of ``local_data``. An epoch budget may also
    include a step cap. A step-only budget must finish exactly.
    Explicit ``batch_size`` and ``learning_rate`` replace recipe defaults.
    ``sampler_seed`` can set sample-loader randomness independently of ``seed``.
    A trusted ``additional_objective`` may contribute a differentiable scalar loss.
    A trusted ``sample_view_transform`` wraps only the authorized training rows.
    It must preserve their count and position and is not part of private recovery.
    Pass ``sample_optimizer`` to retain only optimizer slots and group settings
    after a successful fit. The caller still assigns the model, view and seeds.
    The saved group rate is restored before a fresh scheduler starts; its
    initial adjustment can change the first update rate. Set ``keep_scheduler``
    on the history to resume the epoch schedule. Any explicit rate must agree
    with the history's configured rate.

    For interactive fits, omit ``local_data`` and supply ``budget={"frames": n}``
    and the approved manifest. The caller owns the
    environment's whole-job scope, including persisting any returned update.
    Pass ``environment_sampling`` to sample the installed scene's task choices.
    Reset weights draw at episode reset; transition weights allocate entire
    vectorized rollout slots. With separate ``environment_tasks``, transition
    weights instead allocate whole rollouts to compatible environment definitions.

    Returns:
        Validated CPU numeric tensors, allowlisted scalars and opaque fingerprints.

    Raises:
        ValueError: If authorization, compatibility, budget or numerical checks fail.
    """
    interactive = isinstance(trusted_recipe, ScenarioSpec) and isinstance(
        trusted_recipe.training, ReinforcementLearningSpec
    )
    samples = sample_view is not None or sample_scope is not None
    if sample_view_transform is not None and (
        not callable(sample_view_transform) or not samples or interactive or _sample_continuation
    ):
        raise ValueError(
            "Sample view transforms require a bounded sample fit without private state"
        )
    if sample_optimizer is not None and (not samples or interactive or _sample_continuation):
        raise ValueError(
            "Optimizer-only history requires a sample fit without a private checkpoint"
        )
    if any(value is not None for value in (batch_size, learning_rate, sampler_seed)):
        if not samples or interactive:
            raise ValueError("Batch size, learning rate and sampler seed require a sample view")
        if batch_size is not None and (type(batch_size) is not int or batch_size < 1):
            raise ValueError("Sample fit batch size must be a positive integer")
        if learning_rate is not None and (
            type(learning_rate) not in (int, float) or not 0 < learning_rate < math.inf
        ):
            raise ValueError("Sample fit learning rate must be finite and positive")
        if learning_rate is not None and sample_optimizer is not None:
            history = sample_optimizer.state_dict
            if history is not None and any(
                group.get("initial_lr", group["lr"]) != learning_rate
                for group in history["param_groups"]
            ):
                raise ValueError("Sample fit learning rate differs from optimizer history")
        if sampler_seed is not None and (
            type(sampler_seed) is not int or not 0 <= sampler_seed < 2**64
        ):
            raise ValueError("Sampler seed must be an unsigned 64-bit integer")
    if additional_objective is not None and (not callable(additional_objective) or interactive):
        raise ValueError("Additional objective requires a callable and a supported dataset fit")
    scope = _resolve_state_scope(interactive, state_scope)
    if additional_objective is not None and scope != "pipeline":
        raise ValueError("Additional objective requires pipeline state")
    if not interactive:
        _check_recipe(trusted_recipe, sample_view=samples)
    _require_manifest(model_manifest)
    if optimizer_mode != "reset":
        raise ValueError("Only optimizer_mode='reset' is supported")
    accelerator, devices = _device_and_seed(device, seed)
    if interactive:
        if local_data is not None or samples:
            raise ValueError("Interactive local fit cannot consume a dataset")
        with _fit_rng(device, seed) if _interactive_continuation is not None else nullcontext():
            return _fit_interactive(
                trusted_recipe,
                initial_tensors,
                model_manifest,
                budget,
                seed,
                trainable_names,
                device,
                environment_tasks,
                environment_sampling,
                _interactive_continuation,
            )
    if environment_tasks is not None or environment_sampling is not None:
        raise ValueError("Only interactive fits can bind environment tasks")
    allowed_budgets = ({"steps"}, {"epochs"})
    if samples or trusted_recipe.data.loader.episode_sampling is not None:
        allowed_budgets += ({"steps", "epochs"},)
    if not isinstance(budget, Mapping) or set(budget) not in allowed_budgets:
        raise ValueError("Invalid local fit budget: use steps or epochs")
    if any(type(amount) is not int or amount <= 0 for amount in budget.values()):
        raise ValueError("Local fit budget must be a positive integer")
    if samples:
        _validate_sample_request(trusted_recipe, sample_scope, sample_view, ("train",))
        if local_data is not None or scope != "pipeline":
            raise ValueError("A sample fit requires a pipeline and cannot also bind episodes")
    else:
        if not isinstance(local_data, DataSpec) or lower_model(local_data) != lower_model(
            trusted_recipe.data
        ):
            raise ValueError("Local data binding is not authorized by the installed recipe")
        # shortcut: one complete episode source, extend only with tested multi-source accounting.
        if local_data.source is not None or len(local_data.datasets) != 1:
            raise ValueError("Local fit requires one explicit episode source")
        source = local_data.datasets[0]
        root = getattr(source.source, "root", None)
        if (
            source.split_type != "keep"
            or source.max_samples is not None
            or not isinstance(root, str)
            or "://" in root
            or not Path(root).is_dir()
        ):
            raise ValueError(
                "Local fit requires complete approved on-disk episodes with preserved splits"
            )
    with _fit_rng(device, seed) if samples else nullcontext():
        return _fit_dataset(
            trusted_recipe,
            initial_tensors,
            model_manifest,
            trainable_names,
            scope,
            budget,
            seed,
            accelerator,
            devices,
            sample_scope,
            sample_view,
            _sample_continuation,
            sample_optimizer,
            additional_objective,
            batch_size,
            learning_rate,
            sampler_seed,
            sample_view_transform,
        )


def fit_interactive_checkpoint(
    *,
    trusted_recipe: ScenarioSpec,
    initial_tensors: Mapping[str, torch.Tensor],
    model_manifest: Mapping[str, Any],
    budget: Mapping[str, int],
    seed: int,
    selection: InteractiveContinuation,
    previous: NumericalCheckpoint | None,
    device: str = "cpu",
    environment_tasks: Mapping[str, EnvironmentDefinition] | None = None,
    environment_sampling: EnvironmentSamplingSpec | None = None,
) -> tuple[LocalFitResult, NumericalCheckpoint]:
    """Run a fresh collection with the assigned actor and an optional private predecessor.

    The seed selects fresh environment resets. Python, NumPy and Torch learner
    streams resume from the predecessor when supplied. Explicit ``previous=None``
    initializes a new private learner. Only a successful fit returns a candidate;
    the caller chooses whether to retain it.

    Returns:
        The shareable actor update and the separate private successor.

    Raises:
        ValueError: If the interactive recipe or selected private state is incompatible.
        RuntimeError: If the fit did not produce a private successor.
    """
    if not isinstance(trusted_recipe.training, ReinforcementLearningSpec):
        raise ValueError("A private interactive checkpoint requires reinforcement training")
    checkpoint = _InteractiveCheckpoint(selection, previous)
    result = local_fit(
        trusted_recipe=trusted_recipe,
        initial_tensors=initial_tensors,
        model_manifest=model_manifest,
        budget=budget,
        seed=seed,
        device=device,
        environment_tasks=environment_tasks,
        environment_sampling=environment_sampling,
        _interactive_continuation=checkpoint,
    )
    if checkpoint.successor is None:
        raise RuntimeError("Interactive fit did not produce a private numerical checkpoint")
    return result, checkpoint.successor


def fit_sample_checkpoint(
    *,
    trusted_recipe: ScenarioSpec,
    initial_tensors: Mapping[str, torch.Tensor],
    model_manifest: Mapping[str, Any],
    sample_scope: SampleScope,
    sample_view: SampleView,
    budget: Mapping[str, int],
    seed: int,
    previous: SampleCheckpoint | None,
    device: str = "cpu",
    batch_size: int | None = None,
    learning_rate: float | None = None,
    sampler_seed: int | None = None,
    additional_objective: AdditionalObjective | None = None,
    additional_objective_id: str | None = None,
) -> tuple[LocalFitResult, SampleCheckpoint]:
    """Fit the assigned base and return a separate local numerical successor.

    Explicitly pass ``previous=None`` to start a new private learner. A resume
    uses the committed checkpoint selected by the local owner. Its tensors
    never enter the returned shared result or replace the assigned base.
    A resumed fit starts a new bounded pass over the supplied view with the
    saved random streams. A step cap does not retain an unfinished iterator.
    A trusted caller supplying an additional objective must identify its
    implementation and fixed numerical settings with ``additional_objective_id``.

    Returns:
        The shareable fit result and a separate private sample checkpoint.

    Raises:
        ValueError: If an additional objective is missing its compatibility identity.
        RuntimeError: If the fit does not produce a private boundary checkpoint.
    """
    _check_recipe(trusted_recipe, sample_view=True)
    _validate_sample_request(trusted_recipe, sample_scope, sample_view, ("train",))
    _require_manifest(model_manifest)
    if (additional_objective is None) != (additional_objective_id is None) or (
        additional_objective_id is not None
        and (not isinstance(additional_objective_id, str) or not additional_objective_id.strip())
    ):
        raise ValueError("A checkpointed additional objective requires a compatibility identity")
    continuation = _SampleContinuation(
        previous,
        _hash(
            {
                "recipe": lower_model(trusted_recipe),
                "actor": model_manifest["manifest"],
                "source_revision": sample_view.source_revision,
                "split": sample_view.split,
                "source_metadata": sample_scope.identity_sha256,
                "device_type": device.split(":")[0],
                "learning_rate": learning_rate,
                **(
                    {"additional_objective_id": additional_objective_id}
                    if additional_objective_id is not None
                    else {}
                ),
            }
        ),
    )
    result = local_fit(
        trusted_recipe=trusted_recipe,
        initial_tensors=initial_tensors,
        model_manifest=model_manifest,
        sample_scope=sample_scope,
        sample_view=sample_view,
        budget=budget,
        seed=seed,
        device=device,
        batch_size=batch_size,
        learning_rate=learning_rate,
        sampler_seed=sampler_seed,
        additional_objective=additional_objective,
        _sample_continuation=continuation,
    )
    if continuation.successor is None:
        raise RuntimeError("Private sample fit did not produce a boundary checkpoint")
    return result, continuation.successor


def _fit_dataset(
    trusted_recipe,
    initial_tensors,
    model_manifest,
    trainable_names,
    scope,
    budget,
    seed,
    accelerator,
    devices,
    sample_scope,
    sample_view,
    sample_continuation,
    sample_optimizer,
    additional_objective,
    batch_size,
    learning_rate,
    sampler_seed,
    sample_view_transform,
):
    if sample_view is not None:
        scheduler = trusted_recipe.training.scheduler
        factory = scheduler.resolve()
        if (
            not isinstance(factory, type)
            or not issubclass(factory, torch.optim.lr_scheduler.LRScheduler)
            or issubclass(factory, torch.optim.lr_scheduler.ReduceLROnPlateau)
            or scheduler.warmup is not None
        ):
            raise ValueError(
                "Sample fits require an epoch-stepped scheduler without validation or warmup"
            )
    expected = local_fit_manifest(
        trusted_recipe,
        initial_tensors,
        trainable_names=trainable_names,
        state_scope=scope,
        sample_scope=sample_scope,
    )
    state = _approved_base(model_manifest, expected, initial_tensors)
    scenario = trusted_recipe.model_copy(deep=True)
    scenario.training = scenario.training.model_copy(
        update={
            "max_epochs": budget.get("epochs", -1),
            "max_steps": budget.get("steps"),
            "seed": seed,
            "deterministic": True,
            "accelerator": accelerator,
            "devices": devices,
            "strategy": "auto",
            "precision": "32-true",
        },
    )
    if batch_size is not None:
        scenario.data.loader.batch_size = batch_size
        scenario.training.batch_size = batch_size
    if learning_rate is not None:
        scenario.training.lr = learning_rate
        scenario.training.optimizer.kwargs = {
            **scenario.training.optimizer.kwargs,
            "lr": learning_rate,
        }
    prefix = "pipeline." if scope == "actor" else ""
    if scope == "actor":
        # The dataset trainer owns the neural pipeline. Adapter/processor state stays in the base.
        scenario = scenario.model_copy(
            update={"interaction": None, "policy": None, "policy_evaluation": None}
        )
    pipeline_state = {
        name.removeprefix(prefix): tensor
        for name, tensor in state.items()
        if name.startswith(prefix)
    }
    trainable = tuple(
        name.removeprefix(prefix)
        for name, field in expected["manifest"]["tensors"].items()
        if field["role"] == "trainable_parameter"
    )
    local_buffers = tuple(
        name
        for name, field in expected["manifest"]["tensors"].items()
        if field["role"] == "local_buffer"
    )
    with TemporaryDirectory(prefix="nexuml-local-fit-") as private_run:
        session = NexuSession(
            scenario,
            accelerator=accelerator,
            devices=devices,
            log_dir=private_run,
            enable_loggers=False,
            enable_progress_bar=False,
            _sample_view=sample_view,
            _sample_scope=sample_scope,
        )
        if sample_view is not None:
            _check_sample_pipeline(session.pipeline)
            actual = _model_manifest(session.pipeline, state, trainable_names, sample_view=True)
            if actual != expected:
                raise ValueError("The bound sample source changes the approved model manifest")
        session.pipeline.load_state_dict(pipeline_state, strict=True)
        _apply_trainable_scope(session.pipeline, trainable)
        module = session.lightning_module
        assert isinstance(module, NexuLightningModule)
        module.additional_objective = additional_objective
        module.sample_optimizer = sample_optimizer
        if sample_optimizer is not None:
            module.sample_optimizer_step_cap = budget.get("steps")
        if sample_view is not None:
            module.capture_batch_losses = True
            loader_seed = seed if sampler_seed is None else sampler_seed
            session.data_module.train_generator = torch.Generator().manual_seed(loader_seed)
            session.data_module.train_view_transform = sample_view_transform
        if sample_view is None:
            windows, episodes, data_hash = _episode_receipt(
                session.data_module.dataset, trusted_recipe
            )
        else:
            windows, episodes, data_hash = 0, 0, sample_view.sha256
        implementation = _implementation_hash(session.pipeline)
        episode_sampling = trusted_recipe.data.loader.episode_sampling
        consumption = _Consumption(
            record_lr=sample_view is not None, record_epochs=episode_sampling is not None
        )
        callbacks = getattr(session.trainer, "callbacks")
        callbacks.append(consumption)
        if sample_continuation is not None:
            sample_continuation.bind_implementation(implementation, local_buffers)
            callbacks.append(sample_continuation)
        if sample_view is not None:
            # Setup probes and model construction must not advance the training stream.
            _seed_sample_rng(seed, session.trainer.strategy.root_device)
        session.fit()
        steps = session.trainer.global_step
        if not steps:
            raise ValueError("Local fit executed no optimizer updates")
        metrics = {"optimizer_steps": float(steps)}
        if sample_view is not None:
            metrics.update(
                (f"train/{key}", total / consumption.batches)
                for key, total in consumption.loss_totals.items()
            )
        else:
            reported = session.trainer.callback_metrics
            metrics.update(
                (key, float(reported[key]))
                for key in ("train/loss", "train/loss/auxiliary", "train/loss/total")
                if key in reported
            )
        fit_receipt = {}
        if sample_view is None:
            metrics["consumed_windows"] = float(consumption.samples)
            if episode_sampling is not None:
                schedule = session.data_module.episode_schedule
                assert schedule is not None  # The training loader owns the realized draw order.
                hit_steps = steps == budget.get("steps")
                if not hit_steps and session.trainer.current_epoch < budget.get("epochs", math.inf):
                    raise ValueError("Weighted fit did not meet the approved budget")
                fit_receipt = {
                    "stop_reason": "step_limit" if hit_steps else "epoch_limit",
                    "episode_sampling": {
                        "unit": episode_sampling.unit,
                        "schedule_sha256": _hash([lower_model(episode_sampling), schedule.draws]),
                        "tasks": _weighted_episode_receipt(schedule, consumption.epoch_windows),
                    },
                }
            meta = session.data_module.dataset.meta
            assert meta is not None  # Checked before fitting by _episode_receipt.
            if (meta["split"] == "val").any():
                for key, value in session.validate()[0].items():
                    if key == "val/loss":
                        metrics[key] = float(value)
        else:
            step_limit = budget.get("steps")
            epoch_limit = budget.get("epochs")
            hit_steps = steps == step_limit
            if not hit_steps and (
                epoch_limit is None or session.trainer.current_epoch < epoch_limit
            ):
                raise ValueError("Local fit did not meet the approved sample budget")
            metrics.update(
                eligible_samples=float(len(sample_view.indices)),
                consumed_samples=float(consumption.samples),
            )
            (optimizer,) = session.trainer.optimizers
            (schedule,) = session.trainer.lr_scheduler_configs
            fit_receipt = {
                "stop_reason": "step_limit" if hit_steps else "epoch_limit",
                "lr_changes": consumption.lr_changes,
                "batch_size": session.data_module.loader_spec.batch_size,
                "shuffle": session.data_module.loader_spec.shuffle_train,
                "optimizer": type(optimizer).__name__,
                "scheduler": type(schedule.scheduler).__name__,
                "precision": scenario.training.precision,
                "matmul_precision": torch.get_float32_matmul_precision(),
                "sampler_seed": (
                    loader_seed
                    if sample_continuation is None or sample_continuation.previous is None
                    else None
                ),
                "loss_reduction": "batch_mean",
                "overrides": {
                    key: value
                    for key, value in (("batch_size", batch_size), ("learning_rate", learning_rate))
                    if value is not None
                },
            }
        fitted = session.pipeline.state_dict()
        _validate_tensors(
            {name: fitted[name] for name in local_buffers if name in fitted},
            {name: state[name] for name in local_buffers},
        )
        updated = dict(state)
        updated.update(
            {
                prefix + name: value.detach().cpu().contiguous().clone()
                for name, value in fitted.items()
                if name not in local_buffers
            }
        )
    _validate_update(updated, state, expected)
    if not all(math.isfinite(value) for value in metrics.values()):
        raise ValueError("Local fit produced a nonfinite approved metric")
    continued_optimizer = sample_optimizer is not None and sample_optimizer.state_dict is not None
    if sample_optimizer is not None:
        (optimizer,) = session.trainer.optimizers
        (scheduler,) = session.trainer.lr_scheduler_configs
        sample_optimizer.capture(session.pipeline, optimizer, scheduler=scheduler.scheduler)
    return LocalFitResult(
        updated,
        metrics,
        windows,
        episodes,
        {
            "schema_version": _SCHEMA_VERSION,
            "update_kind": "full",
            "scope": scope,
            "objective": "dataset_loss",
            "optimizer_mode": "private_continuation"
            if sample_continuation is not None and sample_continuation.previous is not None
            else "optimizer_continuation"
            if continued_optimizer
            else "reset",
            "seed": seed,
            "budget": dict(budget),
            "model_manifest": expected,
            "updated_tensor_sha256": _state_hash(updated),
            "data_hash": data_hash,
            "fit_config_hash": _hash(lower_model(scenario.training)),
            "implementation_sha256": implementation,
            **fit_receipt,
        },
    )


def _check_sample_pipeline(pipeline):
    for _, _, layer in pipeline.iter_layers():
        if (
            isinstance(layer, PostTrainFitLayer)
            or type(layer).on_fit_end is not PipelineLayer.on_fit_end
        ):
            raise ValueError("Sample fits cannot use layers that require post-training mutation")


def _sample_buffer_roles(pipeline):
    qualified = {}
    for _, _, layer in pipeline.iter_layers():
        roles = layer.declared_sample_buffers()
        if roles:
            buffers = dict(layer.named_buffers())
            qualified.update((id(buffers[name]), role) for name, role in roles.items())
    buffers = dict(pipeline.named_buffers())
    if any(id(buffer) not in qualified for buffer in buffers.values()):
        raise ValueError("Sample fits require a pipeline without unqualified model buffers")
    return {
        name: qualified[id(buffer)]
        for name, buffer in buffers.items()
        if qualified[id(buffer)] != "frozen_buffer"
    }


@dataclass(frozen=True)
class SampleEvaluation:
    """Scalar results from one independently evaluated snapshot and held-out view."""

    metrics: dict[str, float]
    samples: int
    provenance: dict[str, Any]


def evaluate_view(
    trusted_recipe: ScenarioSpec,
    snapshot: Mapping[str, torch.Tensor],
    view: SampleView,
    *,
    sample_scope: SampleScope,
    model_manifest: Mapping[str, Any],
    seed: int,
    device: str = "cpu",
    trainable_names: tuple[str, ...] | None = None,
    batch_size: int | None = None,
) -> SampleEvaluation:
    """Evaluate an approved snapshot with the recipe's test metric lifecycle.

    Returns:
        Finite scalar metrics with the evaluated snapshot and view identities.

    Raises:
        ValueError: If authorization, state or numerical checks fail.
    """
    _check_recipe(trusted_recipe, sample_view=True)
    _validate_sample_request(trusted_recipe, sample_scope, view, ("val", "test"))
    _require_manifest(model_manifest)
    if batch_size is not None and (type(batch_size) is not int or batch_size < 1):
        raise ValueError("Evaluation batch size must be a positive integer")
    accelerator, devices = _device_and_seed(device, seed)
    with _fit_rng(device, seed), TemporaryDirectory(prefix="nexuml-sample-eval-") as root:
        expected = local_fit_manifest(
            trusted_recipe,
            snapshot,
            trainable_names=trainable_names,
            sample_scope=sample_scope,
        )
        base = _approved_base(model_manifest, expected, snapshot)
        scenario = trusted_recipe.model_copy(deep=True)
        if batch_size is not None:
            scenario.data.loader.batch_size = batch_size
        session = NexuSession(
            scenario,
            accelerator=accelerator,
            devices=devices,
            log_dir=root,
            enable_loggers=False,
            enable_progress_bar=False,
            _sample_view=view,
            _sample_scope=sample_scope,
        )
        if _model_manifest(session.pipeline, base, trainable_names, sample_view=True) != expected:
            raise ValueError("The bound sample source changes the approved model manifest")
        session.pipeline.load_state_dict(base, strict=True)
        data_module = session.data_module
        data_module.setup()
        loader = (
            data_module.val_dataloader() if view.split == "val" else data_module.test_dataloader()
        )
        (report,) = session.test(dataloaders=loader)
        if _state_hash(session.pipeline.state_dict()) != expected["base"]["tensor_sha256"]:
            raise ValueError("Snapshot evaluation changed numeric model state")
        module = session.lightning_module
        assert isinstance(module, NexuLightningModule)
        results = {
            **report,
            **{f"test/{key}": value for key, value in module.evaluation_results.items()},
        }
        metrics = {key: float(value) for key, value in results.items()}
        if not all(math.isfinite(value) for value in metrics.values()):
            raise ValueError("Snapshot evaluation produced a nonfinite metric")
    return SampleEvaluation(
        metrics,
        len(view.indices),
        {"base": expected["base"], "split": view.split, "view_sha256": view.sha256, "seed": seed},
    )
