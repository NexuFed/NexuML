"""Bounded, in-process fits of an operator-owned recipe; no transport or code loading."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterator, Mapping
from contextlib import contextmanager, nullcontext
from dataclasses import asdict, dataclass
from functools import partial, wraps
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
from tensordict import TensorDict
from torch.utils.data import Subset

from nexuml.core.compiler import compile
from nexuml.core.components import EnvironmentDefinition
from nexuml.core.factory import normalize_json_value
from nexuml.core.policy import CompiledPolicy
from nexuml.core.serialization import lower_component, lower_model
from nexuml.core.types import (
    DataSpec,
    EpisodeSamplingSpec,
    ReinforcementLearningSpec,
    ScenarioSpec,
    TrainingSpec,
)
from nexuml.data.episode_sampling import EpisodeSchedule
from nexuml.data.module import SampleViewTransform
from nexuml.interaction.task_sampling import (
    EnvironmentSamplingSpec,
    SceneTaskSampling,
    allocate_task_quotas,
)
from nexuml.reinforcement.collector import TaskBatchCollector, build_collector
from nexuml.training.lightning import AdditionalObjective, NexuLightningModule, NexuSession
from nexuml.training.interactive_continuation import (
    InteractiveContinuation,
    _InteractiveCheckpoint,
    preserve_learner_rng,
)
from nexuml.training.reinforcement import NexuRLLightningModule
from nexuml.training.sample_continuation import (
    _EPISODE_FORMAT,
    _DatasetContinuation,
    NumericalCheckpoint,
    SampleOptimizerHistory,
)

_SCHEMA_VERSION = 3
_StateScope = Literal["pipeline", "actor"]
_FIT_OPERATIONS = RLock()


def _seed_fit_rng(seed: int, device: str) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.random.default_generator.manual_seed(seed)
    if device != "cpu":
        with torch.cuda.device(device):
            torch.cuda.manual_seed(seed)


@contextmanager
def _fit_rng(device: str, seed: int):
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("seed must be an unsigned 32-bit integer")
    if device == "cpu":
        devices = []
    elif isinstance(device, str) and re.fullmatch(r"cuda:(0|[1-9][0-9]*)", device):
        index = int(device.split(":")[1])
        if not torch.cuda.is_available() or index >= torch.cuda.device_count():
            raise ValueError("Selected CUDA device is not available")
        devices = [index]
    else:
        raise ValueError("device must be 'cpu' or one explicit 'cuda:N' device")
    keys = ("PL_GLOBAL_SEED", "PL_SEED_WORKERS", "CUBLAS_WORKSPACE_CONFIG")
    with _FIT_OPERATIONS, torch.random.fork_rng(devices=devices):
        env = {key: os.environ.get(key) for key in keys}
        python_state, numpy_state = random.getstate(), np.random.get_state()
        deterministic = torch.get_deterministic_debug_mode()
        benchmark = torch.backends.cudnn.benchmark
        precision = torch.get_float32_matmul_precision()
        sigint = signal.getsignal(signal.SIGINT) if current_thread() is main_thread() else None
        try:
            torch.set_float32_matmul_precision("highest")
            _seed_fit_rng(seed, device)
            os.environ.update(PL_GLOBAL_SEED=str(seed), PL_SEED_WORKERS="1")
            yield
        finally:
            if sigint is not None and signal.getsignal(signal.SIGINT) != sigint:
                signal.signal(signal.SIGINT, sigint)
            random.setstate(python_state)
            np.random.set_state(numpy_state)
            torch.set_deterministic_debug_mode(deterministic)
            torch.backends.cudnn.benchmark = benchmark
            torch.set_float32_matmul_precision(precision)
            for key, value in env.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value


def _sample_rng(fit):
    @wraps(fit)
    def run(**kwargs):
        if kwargs.get("sample_scope") is None and kwargs.get("sample_view") is None:
            return fit(**kwargs)
        with _fit_rng(kwargs.get("device", "cpu"), kwargs["seed"]):
            return fit(**kwargs)

    return run


@dataclass(frozen=True)
class SampleView:
    """Ordered positions in a fixed split of an installed dataset revision."""

    source_revision: str
    split: Literal["train", "val", "test"]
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
    """Local authorization for the installed recipe's split."""

    source_revision: str
    split: Literal["train", "val", "test"]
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
        values = tuple(rows)
        if not columns or any(
            type(value) not in (int, str, bool) for row in values for value in row
        ):
            raise ValueError("Sample identities require non-null scalar metadata")
        return _hash([columns, values])

    def verify_metadata(self, meta) -> None:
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


def _check_recipe(recipe) -> None:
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
    if loader.num_workers or loader.weighted_sampling or loader.backend.component_name != "torch":
        raise ValueError("Local fit requires the deterministic single-process TorchLoader")
    if loader.episode_sampling is not None:
        if not isinstance(loader.episode_sampling, EpisodeSamplingSpec):
            raise ValueError("Local fit requires a validated episode sampling specification")
        EpisodeSamplingSpec.model_validate(loader.episode_sampling.model_dump())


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
    global_version: str | None = None,
    state_scope: _StateScope | None = None,
    sample_scope: SampleScope | None = None,
) -> dict[str, Any]:
    """Describe exact numeric state and locally installed model/physical semantics.

    The caller, not a remote request, owns ``trusted_recipe``. Build the expected
    manifest locally; never resolve an import, recipe or dataset from this manifest.
    ``trainable_names`` may select only originally trainable parameters by exact name.
    Dataset recipes default to ``state_scope="pipeline"`` and may opt into ``"actor"``.
    Interactive recipes require complete named actor state. When supplied,
    ``global_version`` is bound to the approved numeric base.
    Unsupported recipes, initial states or scopes raise ``ValueError``.

    Returns:
        A numeric-state schema with content-pinned architecture and base identity.

    Raises:
        ValueError: If the recipe, state, version or trainable scope is not supported.
    """
    interactive = isinstance(trusted_recipe, ScenarioSpec) and isinstance(
        trusted_recipe.training, ReinforcementLearningSpec
    )
    scope = _resolve_state_scope(interactive, state_scope)
    if sample_scope is not None and (
        not isinstance(sample_scope, SampleScope) or interactive or scope != "pipeline"
    ):
        raise ValueError("A sample manifest requires a dataset pipeline")
    if interactive:
        _check_interactive_recipe(trusted_recipe)
    else:
        _check_recipe(trusted_recipe)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(0)
        pipeline = compile(trusted_recipe)
        if scope == "actor" and isinstance(trusted_recipe.training, TrainingSpec):
            _remove_dataset_objective(pipeline, trusted_recipe.training)
        model = CompiledPolicy.from_pipeline(pipeline) if scope == "actor" else pipeline
    return _model_manifest(
        model,
        initial_tensors,
        trainable_names,
        global_version,
        sample_view=sample_scope is not None,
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
        self.record_lr = record_lr
        self.record_epochs = record_epochs
        self.lr_changes = []
        self.epoch_windows: dict[int, int] = {}
        self.batches = 0
        self.loss_totals: dict[str, float] = {}

    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
        if self.record_lr:
            rates = [
                float(group["lr"])
                for optimizer in trainer.optimizers
                for group in optimizer.param_groups
            ]
            if not all(math.isfinite(rate) for rate in rates):
                raise ValueError("Local fit produced a nonfinite learning rate")
            if not self.lr_changes or rates != self.lr_changes[-1]["rates"]:
                self.lr_changes.append({"step": trainer.global_step, "rates": rates})

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if outputs is None or not torch.isfinite(outputs["loss"]).all():
            raise ValueError("Local fit produced a nonfinite loss")
        self.samples += batch[0].batch_size[0]
        self.batches += 1
        if self.record_lr:
            for name, value in pl_module.sample_batch_losses.items():
                self.loss_totals[name] = self.loss_totals.get(name, 0.0) + value
        if self.record_epochs:
            epoch = trainer.current_epoch
            self.epoch_windows[epoch] = self.epoch_windows.get(epoch, 0) + batch[0].batch_size[0]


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
            counts[task]["completed_draws" if visited == len(windows) else "partial_draws"] += 1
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
            field.physical is None
            or (
                field.physical.control_mode is None
                and (field.mapping_id is None or not field.physical.joints)
            )
            for field in contract.actions.values()
        )
    ):
        raise ValueError("Interactive local fit requires typed single-actor physical semantics")


def _declared_strings(value: Any) -> Iterator[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        yield from value
        for item in value.values():
            yield from _declared_strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from _declared_strings(item)


def _training_output_aliases(pipeline, policy, semantics) -> set[str]:
    reported = set(pipeline.loss_keys) | set(pipeline.metric_keys)
    if not reported:
        return set()
    config = pipeline.resolved_config
    inputs = set(config.data.input_shapes) | set(config.data.input_contracts)
    inputs.add(config.data.feature_key)
    if policy is not None:
        for route in (policy, *policy.get("groups", {}).values()):
            inputs.update(_declared_strings(route.get("action_adapter", {}).get("params")))
            if "action_chunk" in route:
                inputs.add(route["action_chunk"]["output_key"])
    if semantics is not None:
        inputs.update(semantics["observations"])
        inputs.update(semantics["actions"])
    outputs: Counter[str] = Counter()
    for name in pipeline.stages:
        for layer in config.pipeline.stages[name]:
            outputs.update(layer.keys_out)
            inputs.update(layer.keys_in)
            if isinstance(layer.keys_in, dict):
                inputs.update(layer.keys_in.values())
            if layer.label_in_x and layer.label_key is not None:
                inputs.update(_declared_strings(layer.label_key))
    return {key for key in reported - inputs if outputs[key] == 1}


def _model_manifest(model, initial_tensors, trainable_names, global_version, *, sample_view=False):
    if global_version is not None and (
        not isinstance(global_version, str)
        or not re.fullmatch(r"[A-Za-z0-9._:-]{1,128}", global_version)
    ):
        raise ValueError("Local fit requires a valid global_version")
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
    if (actor or sample_view) and (
        _state_hash({name: initial_tensors[name] for name in fixed_buffers})
        != _state_hash({name: state[name] for name in fixed_buffers})
    ):
        raise ValueError("Shared buffers must match the installed immutable model buffers")
    trainable = _apply_trainable_scope(model, trainable_names)
    if not trainable <= set(state) or (
        actor and any(not name.startswith("pipeline.") for name in trainable)
    ):
        raise ValueError("Local fit only updates parameters of the shared pipeline")
    contract = (
        model.contract
        if actor
        else (config.interaction.environment.describe() if config.interaction is not None else None)
    )
    semantics = lower_model(contract) if contract is not None else None
    policy = lower_model(config.policy) if config.policy is not None else None
    aliases = _training_output_aliases(pipeline, policy, semantics)
    graph = []
    for name, stage in pipeline.stages.items():
        layers = []
        for layer, runtime in zip(config.pipeline.stages[name], stage.values(), strict=True):
            lowered = lower_model(layer)
            if aliases.intersection(layer.keys_out) and not layer.meta_out:
                training_outputs = runtime.training_output_positions
                if (
                    not training_outputs
                    and (policy is None or (layer.label_key is not None and not layer.label_in_x))
                    and not runtime.state_dict()
                ):
                    training_outputs = tuple(range(len(layer.keys_out)))
                # Preserve executable routes and output order; only a local report label varies.
                lowered["keys_out"] = [
                    None if index in training_outputs and key in aliases else key
                    for index, key in enumerate(layer.keys_out)
                ]
            if isinstance(layer.keys_in, dict):
                lowered["keys_in"] = list(layer.keys_in.items())
            identities = layer.component.content_identities()
            if identities is not None:
                params = lowered["component"]["params"]
                if not isinstance(identities, Mapping) or not identities:
                    raise ValueError("Layer content identities must be a nonempty mapping")
                for key, digest in identities.items():
                    location = params.get(key) if isinstance(key, str) else None
                    named_paths = (
                        isinstance(location, dict)
                        and bool(location)
                        and all(isinstance(value, str) for value in location.values())
                    )
                    if (
                        not (isinstance(location, str) or named_paths)
                        or not isinstance(digest, str)
                        or re.fullmatch(r"[0-9a-f]{64}", digest) is None
                    ):
                        raise ValueError("Layer content identities require path fields and SHA-256")
                    content: dict[str, Any] = {"content_sha256": digest}
                    if isinstance(location, dict):
                        content["names"] = list(location)
                    params[key] = content
            layers.append(lowered)
        graph.append((name, layers))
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
    sources = ([config.data.source] if config.data.source is not None else []) + [
        dataset.source for dataset in config.data.datasets
    ]
    data_semantics = []
    for source in sources:
        declared = source.numeric_policy_semantics()
        if declared is not None:
            if not isinstance(declared, dict) or not declared:
                raise ValueError("Numeric policy semantics must be a nonempty JSON object")
            data_semantics.append(normalize_json_value(declared, "numeric_policy_semantics"))
    architecture = _hash(
        {
            "pipeline": graph,
            "policy": policy,
            "inputs": None if actor else data["input_contracts"],
            "input_shapes": None if actor else data["input_shapes"],
            "num_classes": None if actor else data["num_classes"],
            **({"numeric_policy_semantics": data_semantics} if data_semantics else {}),
            **({"sample_buffer_roles": mutable} if mutable else {}),
        }
    )
    return {
        "schema_version": _SCHEMA_VERSION,
        "update_kind": "full",
        "scope": "actor" if actor else "pipeline",
        "base": {"global_version": global_version, "tensor_sha256": _state_hash(initial_tensors)},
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


def _sample_buffer_roles(pipeline):
    qualified = {}
    for _, _, layer in pipeline.iter_layers():
        buffers = dict(layer.named_buffers())
        qualified.update(
            (id(buffers[name]), role) for name, role in layer.declared_sample_buffers().items()
        )
    buffers = dict(pipeline.named_buffers())
    if any(id(buffer) not in qualified for buffer in buffers.values()):
        raise ValueError("Sample fits require a pipeline without unqualified model buffers")
    return {
        name: qualified[id(buffer)]
        for name, buffer in buffers.items()
        if qualified[id(buffer)] != "frozen_buffer"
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
    global_version,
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
    task_provenance: dict[str, object] = {}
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
            _bounded_fit=continuation is not None,
        )
        module = session.lightning_module
        assert isinstance(module, NexuRLLightningModule)
        expected = _model_manifest(module.policy, initial_tensors, scope, global_version)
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
        getattr(trainer, "callbacks").append(receipt)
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
            getattr(trainer, "callbacks").append(continuation)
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
            "critic_mode": "continue"
            if continuation and continuation.previous and continuation.selection.critic
            else "fresh",
            "optimizer_mode": "continue"
            if continuation
            and continuation.previous
            and (continuation.selection.critic_optimizer or continuation.selection.actor_optimizer)
            else "reset",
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
        if frames != list(range(len(frames))) or not all(math.isfinite(t) for t in times):
            raise ValueError("Local episodes require complete ordered frames and finite timestamps")
        if times[0] != 0 or any(b <= a for a, b in zip(times, times[1:])):
            raise ValueError("Local episodes require a reset clock and increasing timestamps")
    train = meta[meta["split"] == "train"]
    if train.empty:
        raise ValueError("Local fit has no eligible training windows")
    contract = recipe.interaction.environment.describe() if recipe.interaction is not None else None
    source = recipe.data.datasets[0].source
    observed = None
    training_only = set()
    if contract is not None:
        recorded = getattr(dataset, "info", {}).get("provenance", {}).get("interaction_contract")
        expected = lower_model(contract)
        declared = getattr(source, "interaction_contract", None)
        if declared is not None:
            if declared != contract:
                raise ValueError("Local source and policy interaction contracts differ")
            inputs = set(getattr(source, "input_keys", ()))
            observed = {key: value for key, value in contract.observations.items() if key in inputs}
            training_only = inputs - set(contract.observations)
            if not observed or training_only - set(meta.columns):
                raise ValueError("Local training-only inputs require recorded metadata")
            expected["observations"] = {key: expected["observations"][key] for key in observed}
        if recorded != expected:
            raise ValueError("Local episode physical/processor contract differs from the recipe")
    digest = hashlib.sha256()
    digest.update(train[["episode_index", "frame_index", "timestamp", "split"]].to_json().encode())
    for index in range(len(dataset)):
        if meta.iloc[index]["split"] != "train":
            continue
        x, y = dataset[index]
        if y is None:
            raise ValueError("Local fit requires numeric target windows")
        if contract is not None:
            fields = contract.observations if observed is None else observed
            if set(x.keys()) != set(fields) | training_only:
                raise ValueError("Local data includes undeclared actor inputs")
            CompiledPolicy._validate_fields(x, fields, "Local observation")
            for key in training_only:
                value = x[key]
                feature = getattr(dataset, "info", {}).get("features", {}).get(key, {})
                if (
                    not isinstance(value, torch.Tensor)
                    or value.numel() != 1
                    or list(value.shape) != feature.get("shape")
                    or str(value.dtype).removeprefix("torch.") != feature.get("dtype")
                    or value.item() != meta.iloc[index][key]
                ):
                    raise ValueError(f"Local training-only input {key!r} differs from metadata")
            chunk = recipe.policy.action_chunk if recipe.policy is not None else None
            offsets = getattr(source, "delta_timestamps", {})
            for key, field in contract.actions.items():
                value = y.get(key)
                mask = y.get(f"{key}_is_pad")
                if isinstance(value, torch.Tensor) and value.ndim == len(field.shape) + 1:
                    horizon = value.shape[0]
                    times = offsets.get(key)
                    if (
                        times is None
                        or len(times) != horizon
                        or contract.control_period_s is None
                        or any(
                            not math.isclose(t, i * contract.control_period_s, abs_tol=1e-6)
                            for i, t in enumerate(times)
                        )
                        or (chunk is not None and chunk.horizon != horizon)
                        or not isinstance(mask, torch.Tensor)
                        or mask.dtype != torch.bool
                        or tuple(mask.shape) != (horizon,)
                    ):
                        raise ValueError(f"Local target {key!r} requires an aligned masked window")
                    CompiledPolicy._validate_fields(
                        TensorDict({key: value}, batch_size=[horizon]), {key: field}, "Local target"
                    )
                else:
                    if mask is not None:
                        raise ValueError(f"Local target {key!r} has an unexpected padding mask")
                    CompiledPolicy._validate_fields(y, {key: field}, "Local target")
            if (
                set(y.keys())
                - set(contract.actions)
                - {f"{key}_is_pad" for key in contract.actions}
            ):
                raise ValueError("Local data includes undeclared target inputs")
        for side, values in (("x", x), ("y", y)):
            numeric = dict(values.items())
            for value in numeric.values():
                if type(value) is not torch.Tensor or not torch.isfinite(value).all():
                    raise ValueError("Local data must contain finite numeric windows")
            digest.update(side.encode())
            digest.update(_state_hash(numeric).encode())
    return len(train), int(train["episode_index"].nunique()), digest.hexdigest()


@_sample_rng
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
    global_version: str | None = None,
    state_scope: _StateScope | None = None,
    environment_tasks: Mapping[str, EnvironmentDefinition] | None = None,
    environment_sampling: EnvironmentSamplingSpec | None = None,
    sample_scope: SampleScope | None = None,
    sample_view: SampleView | None = None,
    batch_size: int | None = None,
    learning_rate: float | None = None,
    sampler_seed: int | None = None,
    additional_objective: AdditionalObjective | None = None,
    sample_optimizer: SampleOptimizerHistory | None = None,
    sample_view_transform: SampleViewTransform | None = None,
    _dataset_continuation: _DatasetContinuation | None = None,
    _interactive_continuation: _InteractiveCheckpoint | None = None,
) -> LocalFitResult:
    """Fit an approved sample view, private episodes or environment with NexuSession.

    ``local_data`` must exactly match the operator-owned recipe binding. Budgets
    contain exactly one positive integer, ``steps`` or ``epochs``. One frame is
    one eligible window in this first, non-chunked contract; counts are not steps.
    Calls are sequential single-process fits on CPU or one explicitly selected
    available ``cuda:N`` device, independent of any simulator. ``trainable_names``
    and ``state_scope`` must match the operator-approved manifest. An actor-scope
    dataset fit uses a stateless terminal loss stage outside the actor and
    carries the immutable adapter and processor state through unchanged.

    For ordinary supervised sample fits, omit ``local_data`` and pass both the
    trusted ``sample_scope`` and an authorized train ``sample_view``. Positions
    are relative to the installed fixed split. Sample receipts expose
    ``eligible_samples``, ``consumed_samples`` and ``optimizer_steps``; the
    episodic ``train_windows`` and ``episodes`` fields are zero.

    A trusted ``sample_view_transform`` wraps the authorized training rows after
    binding. It must return an indexed dataset of the same size, with each index
    still representing the same row. The transform may edit the input and target
    tensors returned for that row; source and evaluation views are independent.

    For interactive fits, omit ``local_data`` and supply ``budget={"frames": n}``
    and the approved manifest. An optional ``global_version`` must match it.
    The caller owns the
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
        not callable(sample_view_transform) or not samples or interactive
    ):
        raise ValueError("A sample view transform requires a callable and an authorized train view")
    if sample_optimizer is not None and (
        not isinstance(sample_optimizer, SampleOptimizerHistory)
        or not samples
        or interactive
        or _dataset_continuation is not None
    ):
        raise ValueError(
            "Optimizer-only history requires a sample fit without a private checkpoint"
        )
    if _dataset_continuation is not None and interactive:
        raise ValueError("A private dataset checkpoint requires supervised training")
    if (
        any(value is not None for value in (batch_size, learning_rate, sampler_seed))
        and not samples
    ):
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
    if additional_objective is not None and (not callable(additional_objective) or not samples):
        raise ValueError("Additional objective requires a callable and a supported dataset fit")
    if samples:
        if (
            interactive
            or not isinstance(sample_scope, SampleScope)
            or not isinstance(sample_view, SampleView)
            or sample_view.split != "train"
        ):
            raise ValueError("A trusted sample scope and an authorized train view are required")
        sample_scope.authorize(sample_view)
        if local_data is not None or state_scope not in (None, "pipeline"):
            raise ValueError("A sample fit requires a pipeline and cannot also bind episodes")
        if trusted_recipe.interaction is not None or trusted_recipe.policy is not None:
            raise ValueError("Sample views require an ordinary supervised dataset recipe")
        if trusted_recipe.data.loader.episode_sampling is not None:
            raise ValueError("Sample views cannot use episode sampling")
        if (
            trusted_recipe.training.strategy != "auto"
            or trusted_recipe.training.precision != "32-true"
        ):
            raise ValueError("Sample views require single-device, full precision learning")
    if _interactive_continuation is not None and not interactive:
        raise ValueError("An interactive checkpoint requires reinforcement training")
    scope = _resolve_state_scope(interactive, state_scope)
    if not interactive:
        _check_recipe(trusted_recipe)
    if (
        not isinstance(model_manifest, Mapping)
        or type(model_manifest.get("schema_version")) is not int
        or model_manifest["schema_version"] != _SCHEMA_VERSION
    ):
        raise ValueError(
            "Local fit requires manifest schema 3; regenerate from the trusted ordered recipe "
            "and verified base tensors"
        )
    if optimizer_mode != "reset":
        raise ValueError("Only optimizer_mode='reset' is supported")
    devices: int | str = 1
    if device == "cpu":
        accelerator = "cpu"
    elif isinstance(device, str) and re.fullmatch(r"cuda:(0|[1-9][0-9]*)", device):
        index = int(device.split(":")[1])
        if not torch.cuda.is_available() or index >= torch.cuda.device_count():
            raise ValueError("Selected CUDA device is not available")
        accelerator = "gpu"
        devices = f"{index},"  # Lightning interprets an unseparated integer as a device count.
    else:
        raise ValueError("device must be 'cpu' or one explicit 'cuda:N' device")
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("seed must be an unsigned 32-bit integer")
    if interactive:
        if local_data is not None:
            raise ValueError("Interactive local fit cannot consume a dataset")
        return _fit_interactive(
            trusted_recipe,
            initial_tensors,
            model_manifest,
            budget,
            seed,
            trainable_names,
            device,
            global_version,
            environment_tasks,
            environment_sampling,
            _interactive_continuation,
        )
    if environment_tasks is not None or environment_sampling is not None:
        raise ValueError("Only interactive fits can bind environment tasks")
    assert isinstance(trusted_recipe.training, TrainingSpec)
    episode_sampling = trusted_recipe.data.loader.episode_sampling
    if samples:
        scheduler = trusted_recipe.training.scheduler
        factory = scheduler.resolve()
        if (
            not isinstance(factory, type)
            or not issubclass(factory, torch.optim.lr_scheduler.LRScheduler)
            or issubclass(factory, torch.optim.lr_scheduler.ReduceLROnPlateau)
            or scheduler.warmup is not None
        ):
            raise ValueError("Sample fits require an epoch-stepped scheduler without warmup")
    allowed_budgets = (
        ({"steps"}, {"epochs"}, {"steps", "epochs"})
        if samples or episode_sampling is not None
        else ({"steps"}, {"epochs"})
    )
    if not isinstance(budget, Mapping) or set(budget) not in allowed_budgets:
        raise ValueError("budget requires steps or epochs")
    if any(type(amount) is not int or amount <= 0 for amount in budget.values()):
        raise ValueError("Local fit budget must be a positive integer")
    if not samples:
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
    expected = local_fit_manifest(
        trusted_recipe,
        initial_tensors,
        trainable_names=trainable_names,
        global_version=global_version,
        state_scope=scope,
        sample_scope=sample_scope if samples else None,
    )
    state = _approved_base(model_manifest, expected, initial_tensors)
    training = trusted_recipe.training.model_copy(
        deep=True,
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
    scenario = trusted_recipe.model_copy(deep=True, update={"training": training})
    if batch_size is not None:
        scenario.data.loader.batch_size = batch_size
        training.batch_size = batch_size
    if learning_rate is not None:
        training.lr = learning_rate
        training.optimizer.kwargs = {
            **training.optimizer.kwargs,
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
    private_trainable = (
        () if _dataset_continuation is None else _dataset_continuation.local_parameters
    )
    if not set(private_trainable) <= set(trainable):
        raise ValueError("Private episode parameters must be part of the approved trainable scope")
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
            _episode_fit=episode_sampling is not None,
        )
        if samples:
            from nexuml.core.base_layer import PipelineLayer
            from nexuml.core.post_train_layer import PostTrainFitLayer

            for _, _, layer in session.pipeline.iter_layers():
                if (
                    isinstance(layer, PostTrainFitLayer)
                    or getattr(type(layer), "on_fit_end", None) is not PipelineLayer.on_fit_end
                ):
                    raise ValueError("Sample fits cannot use post-training mutation")
        if (
            samples
            and _model_manifest(
                session.pipeline, initial_tensors, trainable_names, global_version, sample_view=True
            )
            != expected
        ):
            raise ValueError("The bound sample source changes the approved model manifest")
        session.pipeline.load_state_dict(pipeline_state, strict=True)
        _apply_trainable_scope(session.pipeline, trainable)
        if samples:
            assert sample_view is not None
            module = session.lightning_module
            assert isinstance(module, NexuLightningModule)
            module.additional_objective = additional_objective
            module.sample_optimizer = sample_optimizer
            if sample_optimizer is not None:
                module.sample_optimizer_step_cap = budget.get("steps")
            module.capture_batch_losses = True
            session.data_module.train_generator = torch.Generator().manual_seed(
                seed if sampler_seed is None else sampler_seed
            )
            session.data_module.train_view_transform = sample_view_transform
            windows, episodes, data_hash = 0, 0, sample_view.sha256
        else:
            windows, episodes, data_hash = _episode_receipt(
                session.data_module.dataset, trusted_recipe
            )
        if episode_sampling is not None:
            session.data_module.setup("fit")
            validation = session.data_module._val_ds
            assert validation is not None
            session.data_module._val_ds = Subset(validation, [])
        implementation = _implementation_hash(session.pipeline)
        consumption = _Consumption(record_lr=samples, record_epochs=episode_sampling is not None)
        getattr(session.trainer, "callbacks").append(consumption)
        if _dataset_continuation is not None:
            _dataset_continuation.bind_implementation(implementation, local_buffers)
            getattr(session.trainer, "callbacks").append(_dataset_continuation)
            if not samples:
                session.data_module.train_generator = torch.Generator().manual_seed(seed)
        if samples or _dataset_continuation is not None:
            _seed_fit_rng(seed, device)
        session.fit()
        if not session.trainer.global_step:
            raise ValueError("Local fit executed no optimizer updates")
        metrics = {
            "optimizer_steps": float(session.trainer.global_step),
            ("consumed_samples" if samples else "consumed_windows"): float(consumption.samples),
        }
        if samples:
            assert sample_view is not None
            metrics["eligible_samples"] = float(len(sample_view.indices))
            hit_steps = session.trainer.global_step == budget.get("steps")
            if not hit_steps and (
                "epochs" not in budget or session.trainer.current_epoch < budget["epochs"]
            ):
                raise ValueError("Local fit did not meet the approved sample budget")
        if samples:
            metrics.update(
                (f"train/{key}", total / consumption.batches)
                for key, total in consumption.loss_totals.items()
            )
        else:
            for key, value in session.trainer.callback_metrics.items():
                if key in ("train/loss", "train/loss/auxiliary", "train/loss/total"):
                    metrics[key] = float(value)
        meta = session.data_module.dataset.meta
        assert meta is not None  # Checked before fitting by _episode_receipt.
        if not samples and episode_sampling is None and (meta["split"] == "val").any():
            for key, value in session.validate()[0].items():
                if key == "val/loss":
                    metrics[key] = float(value)
        fitted = session.pipeline.state_dict()
        private_values = {*local_buffers, *private_trainable}
        _validate_tensors(
            {name: fitted[name] for name in private_values if name in fitted},
            {name: state[name] for name in private_values},
        )
        updated = dict(state)
        updated.update(
            {
                prefix + name: value.detach().cpu().contiguous().clone()
                for name, value in fitted.items()
                if name not in private_values
            }
        )
        fit_receipt = {}
        if episode_sampling is not None:
            schedule = session.data_module.episode_schedule
            if schedule is None:
                raise ValueError("Episode sampling did not bind a training schedule")
            hit_steps = session.trainer.global_step == budget.get("steps")
            if not hit_steps and (
                "epochs" not in budget or session.trainer.current_epoch < budget["epochs"]
            ):
                raise ValueError("Weighted fit did not meet the approved budget")
            fit_receipt = {
                "stop_reason": "step_limit" if hit_steps else "epoch_limit",
                "episode_sampling": {
                    "unit": episode_sampling.unit,
                    "schedule_sha256": _hash([lower_model(episode_sampling), schedule.draws]),
                    "tasks": _weighted_episode_receipt(schedule, consumption.epoch_windows),
                },
            }
        if samples:
            (optimizer,) = session.trainer.optimizers
            (scheduler,) = session.trainer.lr_scheduler_configs
            fit_receipt = {
                "stop_reason": (
                    "step_limit"
                    if session.trainer.global_step == budget.get("steps")
                    else "epoch_limit"
                ),
                "lr_changes": consumption.lr_changes,
                "batch_size": session.data_module.loader_spec.batch_size,
                "shuffle": session.data_module.loader_spec.shuffle_train,
                "optimizer": type(optimizer).__name__,
                "scheduler": type(scheduler.scheduler).__name__,
                "precision": scenario.training.precision,
                "matmul_precision": torch.get_float32_matmul_precision(),
                "sampler_seed": (
                    None
                    if _dataset_continuation is not None
                    and _dataset_continuation.previous is not None
                    else seed
                    if sampler_seed is None
                    else sampler_seed
                ),
                "loss_reduction": "batch_mean",
                "overrides": {
                    key: value
                    for key, value in (("batch_size", batch_size), ("learning_rate", learning_rate))
                    if value is not None
                },
            }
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
            "optimizer_mode": (
                "private_continuation"
                if _dataset_continuation is not None and _dataset_continuation.previous is not None
                else "optimizer_continuation"
                if continued_optimizer
                else "reset"
            ),
            "seed": seed,
            "budget": dict(budget),
            "model_manifest": expected,
            "updated_tensor_sha256": _state_hash(updated),
            "data_hash": data_hash,
            "fit_config_hash": _hash(lower_model(training)),
            "implementation_sha256": implementation,
            **fit_receipt,
        },
    )


def fit_sample_checkpoint(
    *,
    trusted_recipe: ScenarioSpec,
    initial_tensors: Mapping[str, torch.Tensor],
    model_manifest: Mapping[str, Any],
    sample_scope: SampleScope,
    sample_view: SampleView,
    budget: Mapping[str, int],
    seed: int,
    previous: NumericalCheckpoint | None,
    device: str = "cpu",
    batch_size: int | None = None,
    learning_rate: float | None = None,
    sampler_seed: int | None = None,
    additional_objective: AdditionalObjective | None = None,
    additional_objective_id: str | None = None,
    sample_view_transform: SampleViewTransform | None = None,
    sample_view_transform_id: str | None = None,
) -> tuple[LocalFitResult, NumericalCheckpoint]:
    """Fit the assigned base and return a separate local numerical successor.

    Supply a stable ``sample_view_transform_id`` with a transform. It must
    identify the ordered transform and its settings across fits; change the ID
    when the transform's numerical behavior changes.

    Returns:
        Shareable fit result and private sample checkpoint.

    Raises:
        ValueError: If objective or transform identity or the private state is invalid.
        RuntimeError: If no private checkpoint was produced.
    """
    if not isinstance(sample_scope, SampleScope) or not isinstance(sample_view, SampleView):
        raise ValueError("A trusted sample scope and an authorized train view are required")
    sample_scope.authorize(sample_view)
    if (additional_objective is None) != (additional_objective_id is None) or (
        additional_objective_id is not None
        and (not isinstance(additional_objective_id, str) or not additional_objective_id.strip())
    ):
        raise ValueError("A checkpointed additional objective requires a compatibility identity")
    if (sample_view_transform is None) != (sample_view_transform_id is None) or (
        sample_view_transform_id is not None
        and (not isinstance(sample_view_transform_id, str) or not sample_view_transform_id.strip())
    ):
        raise ValueError("A checkpointed sample view transform requires a compatibility identity")
    continuation = _DatasetContinuation(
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
                **(
                    {"sample_view_transform_id": sample_view_transform_id}
                    if sample_view_transform_id is not None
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
        sample_view_transform=sample_view_transform,
        _dataset_continuation=continuation,
    )
    if continuation.successor is None:
        raise RuntimeError("Private sample fit did not produce a boundary checkpoint")
    return result, continuation.successor


def fit_episode_checkpoint(
    *,
    trusted_recipe: ScenarioSpec,
    initial_tensors: Mapping[str, torch.Tensor],
    model_manifest: Mapping[str, Any],
    local_data: DataSpec,
    budget: Mapping[str, int],
    seed: int,
    previous: NumericalCheckpoint | None,
    trainable_names: tuple[str, ...] | None = None,
    private_trainable_names: tuple[str, ...] = (),
    device: str = "cpu",
) -> tuple[LocalFitResult, NumericalCheckpoint]:
    """Fit the authorized episode schedule and checkpoint private learning state.

    The continuation restores only locally owned parameters and learner state.
    Each assignment supplies a fresh schedule and the current external model.

    Returns:
        Fit result with private trainables held at their input values, and a private successor.

    Raises:
        ValueError: If the episode recipe, private selection or predecessor is incompatible.
        RuntimeError: If no private checkpoint was produced.
    """
    _check_recipe(trusted_recipe)
    if trusted_recipe.data.loader.episode_sampling is None:
        raise ValueError("A private episode checkpoint requires an approved episode schedule")
    if not isinstance(model_manifest, Mapping) or not isinstance(
        model_manifest.get("manifest"), dict
    ):
        raise ValueError("A private episode checkpoint requires an approved model manifest")
    if (
        not isinstance(private_trainable_names, tuple)
        or any(type(name) is not str for name in private_trainable_names)
        or len(set(private_trainable_names)) != len(private_trainable_names)
    ):
        raise ValueError("Private episode trainables must be a tuple of unique parameter names")
    recipe = lower_model(trusted_recipe)
    # Sampling choices belong to the current assignment, not to the predecessor.
    del recipe["data"]["loader"]["episode_sampling"]
    continuation = _DatasetContinuation(
        previous,
        _hash(
            {
                "recipe": recipe,
                "model": model_manifest["manifest"],
                "private_trainables": sorted(private_trainable_names),
                "device_type": device.split(":")[0],
            }
        ),
        profile=_EPISODE_FORMAT,
        local_parameters=private_trainable_names,
    )
    result = local_fit(
        trusted_recipe=trusted_recipe,
        initial_tensors=initial_tensors,
        model_manifest=model_manifest,
        local_data=local_data,
        budget=budget,
        seed=seed,
        trainable_names=trainable_names,
        device=device,
        _dataset_continuation=continuation,
    )
    if continuation.successor is None:
        raise RuntimeError("Private episode fit did not produce a boundary checkpoint")
    return result, continuation.successor


@dataclass(frozen=True)
class SampleEvaluation:
    """Scalar results from an independently authorized held-out view."""

    metrics: dict[str, float]
    samples: int
    provenance: dict[str, Any]


def fit_interactive_checkpoint(
    *,
    trusted_recipe: ScenarioSpec,
    initial_tensors: Mapping[str, torch.Tensor],
    model_manifest: Mapping[str, Any],
    budget: Mapping[str, int],
    seed: int,
    selection: InteractiveContinuation,
    previous: NumericalCheckpoint | None,
    global_version: str | None = None,
    trainable_names: tuple[str, ...] | None = None,
    device: str = "cpu",
    environment_tasks: Mapping[str, EnvironmentDefinition] | None = None,
    environment_sampling: EnvironmentSamplingSpec | None = None,
) -> tuple[LocalFitResult, NumericalCheckpoint]:
    """Run fresh collection with an assigned actor and an optional private predecessor.

    Returns:
        The actor update and a separate caller-owned numerical successor.

    Raises:
        ValueError: If the interactive recipe or selected private state is incompatible.
        RuntimeError: If the fit did not produce a private successor.
    """
    if not isinstance(trusted_recipe.training, ReinforcementLearningSpec):
        raise ValueError("A private interactive checkpoint requires reinforcement training")
    if not isinstance(selection, InteractiveContinuation) or (
        previous is not None and not isinstance(previous, NumericalCheckpoint)
    ):
        raise ValueError("Invalid interactive continuation selection or predecessor")
    checkpoint = _InteractiveCheckpoint(selection, previous)
    with _fit_rng(device, seed):
        result = local_fit(
            trusted_recipe=trusted_recipe,
            initial_tensors=initial_tensors,
            model_manifest=model_manifest,
            budget=budget,
            seed=seed,
            global_version=global_version,
            trainable_names=trainable_names,
            device=device,
            environment_tasks=environment_tasks,
            environment_sampling=environment_sampling,
            _interactive_continuation=checkpoint,
        )
    if checkpoint.successor is None:
        raise RuntimeError("Interactive fit did not produce a private numerical checkpoint")
    return result, checkpoint.successor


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
    global_version: str | None = None,
) -> SampleEvaluation:
    """Evaluate an accepted snapshot against an independently authorized view.

    Returns:
        Finite evaluation metrics and view identity.

    Raises:
        ValueError: If authorization, state or numerical checks fail.
    """
    _check_recipe(trusted_recipe)
    if (
        not isinstance(sample_scope, SampleScope)
        or not isinstance(view, SampleView)
        or view.split not in ("val", "test")
    ):
        raise ValueError("A trusted sample scope and an authorized val or test view are required")
    sample_scope.authorize(view)
    if trusted_recipe.interaction is not None or trusted_recipe.policy is not None:
        raise ValueError("Sample views require an ordinary supervised dataset recipe")
    if batch_size is not None and (type(batch_size) is not int or batch_size < 1):
        raise ValueError("Evaluation batch size must be a positive integer")
    with _fit_rng(device, seed), TemporaryDirectory(prefix="nexuml-sample-eval-") as root:
        expected = local_fit_manifest(
            trusted_recipe,
            snapshot,
            trainable_names=trainable_names,
            sample_scope=sample_scope,
            global_version=global_version,
        )
        base = _approved_base(model_manifest, expected, snapshot)
        scenario = trusted_recipe.model_copy(deep=True)
        if batch_size is not None:
            scenario.data.loader.batch_size = batch_size
        accelerator, devices = (
            ("cpu", 1) if device == "cpu" else ("gpu", f"{device.split(':')[1]},")
        )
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
        if (
            _model_manifest(
                session.pipeline, base, trainable_names, global_version, sample_view=True
            )
            != expected
        ):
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
        metrics = {
            key: float(value)
            for key, value in {
                **report,
                **{f"test/{key}": value for key, value in module.evaluation_results.items()},
            }.items()
        }
        if not all(math.isfinite(value) for value in metrics.values()):
            raise ValueError("Snapshot evaluation produced a nonfinite metric")
    return SampleEvaluation(
        metrics,
        len(view.indices),
        {"base": expected["base"], "split": view.split, "view_sha256": view.sha256, "seed": seed},
    )
