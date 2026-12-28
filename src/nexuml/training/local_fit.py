"""Bounded, in-process fits of an operator-owned recipe; no transport or code loading."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterator, Mapping
from contextlib import contextmanager, nullcontext
from copy import deepcopy
from dataclasses import asdict, dataclass, field as dataclass_field, replace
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
from types import MappingProxyType
from typing import Any, Literal

import lightning as L
import numpy as np
import torch
from tensordict import TensorDict
from torch.utils.data import Subset

from nexuml.core.base_layer import PipelineLayer
from nexuml.core.compiler import compile
from nexuml.core.components import BenchmarkEnvironmentDefinition, EnvironmentDefinition
from nexuml.core.factory import normalize_json_value
from nexuml.core.policy import CompiledPolicy
from nexuml.core.serialization import lower_component, lower_model, restore_model_data
from nexuml.core.types import (
    DataSpec,
    EpisodeSamplingSpec,
    EpisodeView,
    PolicyEvaluationSpec,
    ProcessEvaluationSpec,
    RLEvaluationSchedule,
    ReinforcementLearningSpec,
    ScenarioSpec,
    TrainingSpec,
)
from nexuml.data.module import SampleViewTransform
from nexuml.interaction.task_sampling import (
    EnvironmentSamplingSpec,
    SceneTaskPlan,
    SceneTaskSampling,
    allocate_task_quotas,
)
from nexuml.reinforcement.collector import TaskBatchCollector, build_collector
from nexuml.training.lightning import (
    AdditionalObjective,
    NexuLightningModule,
    NexuSession,
    create_data_module_from_spec,
    create_runtime_artifacts,
)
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
_SAMPLE_IDENTITY_TYPES = (int, str, bool)
_StateScope = Literal["pipeline", "actor"]
_FIT_OPERATIONS = RLock()


def _seed_fit_rng(seed: int, device: str) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.random.default_generator.manual_seed(seed)
    if device != "cpu":
        with torch.cuda.device(device):
            torch.cuda.manual_seed(seed)


def _fit_rng(device: str, seed: int):
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("seed must be an unsigned 32-bit integer")
    return _operation_rng(device, seed)


@contextmanager
def _operation_rng(device: str, seed: int | None = None):
    _device_placement(device)
    devices = [] if device == "cpu" else [int(device.split(":")[1])]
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
            if seed is not None:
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
            type(value) not in _SAMPLE_IDENTITY_TYPES for row in values for value in row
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


@dataclass(frozen=True)
class SampleMetadata:
    """Split-relative inventory; label values stay with the owner by default."""

    scope: SampleScope
    count: int
    labels: tuple[int | str | bool, ...] | None = None


@dataclass(frozen=True)
class SampleAssignment:
    """Authorized ordered sample positions and optional training-only row transform."""

    scope: SampleScope
    view: SampleView
    sampler_seed: int | None = None
    transform: SampleViewTransform | None = None
    transform_id: str | None = None


@dataclass(frozen=True)
class EpisodeAssignment:
    """Whole recorded episodes, optionally sampled over the eligible windows."""

    view: EpisodeView | None = None
    sampling: EpisodeSamplingSpec | None = None


@dataclass(frozen=True)
class EnvironmentAssignment:
    """Use the declared environment, optionally with a local task distribution."""

    sampling: EnvironmentSamplingSpec | None = None
    tasks: Mapping[str, EnvironmentDefinition] | None = None


LocalAssignment = SampleAssignment | EpisodeAssignment | EnvironmentAssignment


@dataclass(frozen=True)
class FitBudget:
    """Independent limits on one operation; exact steps cannot be cut short by an epoch cap."""

    steps: int | None = None
    epochs: int | None = None
    transitions: int | None = None
    exact_steps: bool = False

    def __post_init__(self) -> None:
        counts = self.limits()
        if not counts or any(type(amount) is not int or amount <= 0 for amount in counts.values()):
            raise ValueError("Fit budget requires positive integer limits")
        if self.transitions is not None and len(counts) != 1:
            raise ValueError("A transition budget cannot also limit steps or epochs")
        if type(self.exact_steps) is not bool or (self.exact_steps and self.steps is None):
            raise ValueError("An exact step budget requires an optimizer-step count")

    def limits(self) -> dict[str, int]:
        """Return the bounds used by the local trainer."""
        return {
            unit: value
            for unit, value in (
                ("steps", self.steps),
                ("epochs", self.epochs),
                ("frames", self.transitions),
            )
            if value is not None
        }


@dataclass(frozen=True)
class FitOverrides:
    """Deliberate local overrides; omitted settings use the installed scenario."""

    batch_size: int | None = None
    learning_rate: float | None = None

    def __post_init__(self) -> None:
        if self.batch_size is not None and (
            type(self.batch_size) is not int or self.batch_size < 1
        ):
            raise ValueError("Fit batch size must be a positive integer")
        if self.learning_rate is not None and (
            type(self.learning_rate) not in (int, float) or not 0 < self.learning_rate < math.inf
        ):
            raise ValueError("Fit learning rate must be finite and positive")


@dataclass(frozen=True)
class FitHistory:
    """An opt-in private successor and the verified numerical predecessor, if any."""

    previous: NumericalCheckpoint | None = None
    private_trainable_names: tuple[str, ...] = ()
    interactive: InteractiveContinuation | None = None

    @staticmethod
    def for_legacy_dataset(
        *,
        previous: NumericalCheckpoint | None = None,
        private_trainable_names: tuple[str, ...] = (),
    ) -> FitHistory:
        """Preserve the historical checkpoint contract for an approved local dataset fit.

        The caller must authorize the assignment and select the predecessor locally.
        Sample fits use a typed sample assignment with no private trainables. Episode
        fits use an empty assignment over a prebound training view and schedule.
        Worker placement still requires a separately authorized device and opt-in.

        Returns:
            Fit history that reads and writes the selected legacy dataset format.
        """
        return _LegacyDatasetHistory(previous, private_trainable_names)


class _LegacyDatasetHistory(FitHistory):
    """Local opt-in; the checkpoint never selects its own compatibility contract."""


@dataclass(frozen=True)
class NumericalStart:
    """Complete local state and numerical approval; no federation version or history."""

    tensors: Mapping[str, torch.Tensor]
    manifest: Mapping[str, Any]
    trainable_names: tuple[str, ...] | None = None
    state_scope: _StateScope | None = None

    def with_tensors(self, tensors: Mapping[str, torch.Tensor]) -> NumericalStart:
        """Bind different complete tensors to this numerical architecture for strict restore.

        Returns:
            A detached start with the same architecture and a new exact tensor digest.
        """
        _validate_tensors(tensors, self.tensors)
        rebound = {name: tensors[name].detach().cpu().clone() for name in self.tensors}
        return replace(
            self,
            tensors=rebound,
            manifest={**self.manifest, "base": {"tensor_sha256": _state_hash(rebound)}},
        )


@dataclass(frozen=True)
class ProximalObjective:
    """A squared-distance contribution against a separate, detached parameter reference."""

    tensors: Mapping[str, torch.Tensor]
    coefficient: float
    stacked_reduction: bool = False


@dataclass(frozen=True)
class FitPlan:
    """Work counts determined locally; the executable environment plan stays process-local."""

    counts: Mapping[str, int]
    _identity: str = dataclass_field(repr=False)
    _bounds_sha256: str = dataclass_field(repr=False)
    _environment: Any = dataclass_field(default=None, repr=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "counts", MappingProxyType(dict(self.counts)))


@dataclass(frozen=True)
class ScenarioDescription:
    """Numerical start plus the supported operations and ordinary scenario defaults."""

    start: NumericalStart
    assignment_kind: Literal["sample", "episode", "environment"]
    budget_units: tuple[str, ...]
    defaults: Mapping[str, Any]
    state_groups: Mapping[str, tuple[str, ...]]
    source_sha256: str | None
    source_revision: str | None
    operations: tuple[str, ...]
    evaluation_scopes: tuple[str, ...]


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
    with _fit_rng("cpu", 0):
        model = _numeric_model(trusted_recipe, scope)
    return _legacy_version(
        _model_manifest(
            model, initial_tensors, trainable_names, sample_view=sample_scope is not None
        ),
        global_version,
    )


def _numeric_model(scenario: ScenarioSpec, scope: _StateScope, *, restore_policy: bool = False):
    pipeline = compile(scenario, restore_policy=True) if restore_policy else compile(scenario)
    if scope == "pipeline":
        return pipeline
    if isinstance(scenario.training, TrainingSpec):
        _remove_dataset_objective(pipeline, scenario.training)
    return CompiledPolicy.from_pipeline(pipeline)


def _state_groups(scenario: ScenarioSpec, names: tuple[str, ...]) -> dict[str, tuple[str, ...]]:
    groups = {}
    for group, selectors in scenario.state_groups.items():
        if not group.strip() or not selectors or len(set(selectors)) != len(selectors):
            raise ValueError("Named state groups require unique, explicit selectors")
        selected: set[str] = set()
        for selector in selectors:
            matches = {
                name
                for name in names
                if name == selector or (selector.endswith(".*") and name.startswith(selector[:-1]))
            }
            if not matches or selected & matches:
                raise ValueError(f"Unknown or overlapping state selector in group {group!r}")
            selected.update(matches)
        groups[group] = tuple(name for name in names if name in selected)
    return groups


def _episode_source(scenario: ScenarioSpec):
    data = scenario.data
    if data.source is None and len(data.datasets) == 1 and data.datasets[0].split_type == "keep":
        return data.datasets[0].source
    return None


def _sample_metadata(
    scenario: ScenarioSpec,
    split: str,
    label_column: str | None,
    identity_columns: tuple[str, ...] | None,
    require_identity: bool,
) -> SampleMetadata:
    from nexuml.data.creator import NexuDataCreator

    _check_recipe(scenario)
    if split not in ("train", "val", "test") or _assignment_kind(scenario) != "sample":
        raise ValueError("A valid sample split is required")
    if identity_columns is not None and (
        not isinstance(identity_columns, tuple)
        or not identity_columns
        or any(type(name) is not str or not name.strip() for name in identity_columns)
        or len(set(identity_columns)) != len(identity_columns)
    ):
        raise ValueError(
            "Sample identity columns must be a tuple of distinct nonempty column names"
        )
    data = NexuDataCreator().build_dataset(scenario.data, fixed_sample_splits=True)
    meta = data.meta
    if meta is None or "split" not in meta:
        raise ValueError("Sample inventory requires a fixed source split")
    if label_column is not None and label_column not in meta:
        raise ValueError("The requested label column is not available in the sample source")
    rows = meta.loc[meta["split"] == split]
    canonical = ("source_dataset", "source_index")
    available = list(meta)
    columns = identity_columns
    if columns is None:
        columns = tuple(
            name for name in dict.fromkeys((*canonical, *data.label_names)) if name in meta
        )
        if require_identity:
            if any(available.count(name) != 1 for name in canonical):
                columns = ("sample_id",)
            else:
                keys = tuple(rows.loc[:, list(canonical)].itertuples(index=False, name=None))
                if any(
                    type(value) not in _SAMPLE_IDENTITY_TYPES for row in keys for value in row
                ) or len(set(keys)) != len(keys):
                    columns = ("sample_id",)
                elif columns != canonical:
                    optional_labels = columns[len(canonical) :]
                    if any(available.count(name) != 1 for name in optional_labels) or any(
                        type(value) not in _SAMPLE_IDENTITY_TYPES
                        for row in rows.loc[:, list(optional_labels)].itertuples(
                            index=False, name=None
                        )
                        for value in row
                    ):
                        columns = canonical
    if identity_columns is not None or require_identity:
        if any(available.count(name) != 1 for name in columns):
            raise ValueError(
                "The installed source is missing or repeats a requested sample identity column"
            )
    identity = None
    if columns:
        values = tuple(rows.loc[:, list(columns)].itertuples(index=False, name=None))
        identity = SampleScope.metadata_sha256(columns, values)
        if (identity_columns is not None or require_identity) and len(set(values)) != len(values):
            raise ValueError("Sample identities must be unique within the selected split")
    sources = [entry.source for entry in scenario.data.datasets]
    if scenario.data.source is not None:
        sources.append(scenario.data.source)
    revision = _hash(
        [
            [(source.component_name, source.component_version) for source in sources],
            meta["split"].tolist(),
        ]
    )
    labels = None if label_column is None else tuple(rows[label_column])
    return SampleMetadata(SampleScope(revision, split, None, columns, identity), len(rows), labels)


def _assignment_kind(scenario: ScenarioSpec) -> Literal["sample", "episode", "environment"]:
    if isinstance(scenario.training, ReinforcementLearningSpec):
        return "environment"
    if scenario.interaction is not None or scenario.data.loader.episode_sampling is not None:
        return "episode"
    source = _episode_source(scenario)
    from nexuml.core.components import DataSourceDefinition

    if (
        source is not None
        and type(source).bind_episode_view is not DataSourceDefinition.bind_episode_view
    ):
        return "episode"
    return "sample"


def _describe(
    scenario, source_sha256, tensors, trainable_names, state_scope, include_source
) -> ScenarioDescription:
    kind = _assignment_kind(scenario)
    interactive = kind == "environment"
    scope = _resolve_state_scope(interactive, state_scope)
    training = scenario.training
    if isinstance(training, ReinforcementLearningSpec):
        # Scheduled assessment is a distinct operation; keep the declaration intact.
        bounded = _interactive_scenario(scenario)
        _check_interactive_recipe(bounded)
        defaults = {
            "seed": training.seed,
            "precision": training.precision,
            "transitions": training.total_frames,
        }
        units = ("transitions",)
    else:
        _check_recipe(scenario)
        if kind == "sample":
            _check_sample_recipe(scenario)
        defaults = {
            "seed": training.seed,
            "precision": training.precision,
            "batch_size": scenario.data.loader.batch_size or training.batch_size,
            "learning_rate": training.optimizer.kwargs.get("lr", training.lr),
            "shuffle": scenario.data.loader.shuffle_train,
            "steps": training.max_steps,
            "epochs": training.max_epochs,
        }
        units = ("steps", "epochs")
    # Use the scenario's ordinary seeded initializer when choosing a new start.
    with _fit_rng("cpu", training.seed if training.seed is not None else 0):
        model = _numeric_model(scenario, scope, restore_policy=scenario.offline_policy is not None)
        state = model.state_dict()
        initial = state if tensors is None else tensors
        manifest = _model_manifest(model, initial, trainable_names, sample_view=kind == "sample")
        start = NumericalStart(
            _approved_base(manifest, manifest, initial), manifest, trainable_names, scope
        )
    source = _episode_source(scenario) if include_source and kind == "episode" else None
    metadata_revision = getattr(source, "metadata_revision", None)
    return ScenarioDescription(
        start,
        kind,
        units,
        defaults,
        _state_groups(scenario, tuple(state)),
        source_sha256,
        metadata_revision() if metadata_revision is not None else None,
        ("describe", "fit", "evaluate", "export"),
        ("policy",)
        if interactive
        else (("val", "test", "policy") if scenario.interaction is not None else ("val", "test")),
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
    """Clean numerical endpoint and receipt, with any successor kept private by its caller."""

    updated_tensors: dict[str, torch.Tensor]
    metrics: dict[str, float]
    train_windows: int
    episodes: int
    provenance: dict[str, Any]
    history: NumericalCheckpoint | None = dataclass_field(default=None, repr=False)

    @property
    def tensors(self) -> dict[str, torch.Tensor]:
        return self.updated_tensors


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


def _dataset_stop_reason(trainer, budget: Mapping[str, int]) -> str:
    if trainer.global_step == budget.get("steps"):
        return "step_limit"
    if "epochs" in budget and trainer.current_epoch >= budget["epochs"]:
        return "epoch_limit"
    raise ValueError("Local fit did not meet the approved budget")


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


def _interactive_scenario(scenario: ScenarioSpec) -> ScenarioSpec:
    training = scenario.training
    assert isinstance(training, ReinforcementLearningSpec)
    return scenario.model_copy(
        update={
            "training": training.model_copy(update={"evaluation": RLEvaluationSchedule()}),
            "policy_evaluation": PolicyEvaluationSpec(episodes=0),
        }
    )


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


def _legacy_version(manifest, global_version):
    if global_version is not None and (
        not isinstance(global_version, str)
        or not re.fullmatch(r"[A-Za-z0-9._:-]{1,128}", global_version)
    ):
        raise ValueError("Local fit requires a valid global_version")
    if global_version is not None:
        manifest["base"]["global_version"] = global_version
    return manifest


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
    sample_roles = _sample_buffer_roles(pipeline) if sample_view else {}
    if any(sample_roles.get(name) == "evaluation_buffer" for name in persistent_buffers):
        raise ValueError("Sample evaluation buffers cannot appear in saved model state")
    fixed_buffers = persistent_buffers - {
        name for name, role in sample_roles.items() if role == "returned_buffer"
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
            if (
                sample_view
                and runtime.sample_evaluation_buffers
                and (layer.meta_in or layer.meta_out)
            ):
                raise ValueError("Sample evaluation observers cannot share pipeline metadata")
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
            **({"sample_buffer_roles": sample_roles} if sample_roles else {}),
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
                        else sample_roles.get(name, "frozen_buffer")
                    ),
                }
                for name, value in state.items()
            },
        },
    }


def _sample_buffer_roles(pipeline):
    qualified = {}
    evaluation = []
    for _, _, layer in pipeline.iter_layers():
        buffers = dict(layer.named_buffers())
        # Admission uses the framework validator, never a provider's override.
        for name, role in PipelineLayer.declared_sample_buffers(layer).items():
            buffer = buffers[name]
            qualified[id(buffer)] = role
            if role == "evaluation_buffer":
                evaluation.append(buffer)
    buffers = dict(pipeline.named_buffers())
    if any(id(buffer) not in qualified for buffer in buffers.values()):
        raise ValueError("Sample fits require a pipeline without unqualified model buffers")
    if evaluation:
        # Include every registration and compare storage, so neither tied tensors nor views escape.
        storages = Counter(
            (tensor.device, tensor.untyped_storage().data_ptr())
            for _, tensor in (
                *pipeline.named_buffers(remove_duplicate=False),
                *pipeline.named_parameters(remove_duplicate=False),
            )
            if tensor.layout == torch.strided and not tensor.is_meta
        )
        if any(
            storages[buffer.device, buffer.untyped_storage().data_ptr()] != 1
            for buffer in evaluation
        ):
            raise ValueError("Sample evaluation buffers cannot share tensor storage")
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


def _plan_environment(recipe, frames, seed, device, environment_tasks, environment_sampling):
    from nexuml.execution.semantics import preflight_rl_training

    _check_interactive_recipe(recipe)
    training = recipe.training
    assert isinstance(training, ReinforcementLearningSpec) and recipe.interaction is not None
    if type(frames) is not int or frames <= 0 or frames % training.frames_per_batch:
        raise ValueError("Interactive local fit requires whole rollouts")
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
    return effective, segments, planned, scene_sampling, task_provenance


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
    *,
    planned_environment=None,
):
    training = recipe.training
    assert isinstance(training, ReinforcementLearningSpec) and recipe.interaction is not None
    env = recipe.interaction.environment
    frames = budget.get("frames") if isinstance(budget, Mapping) else None
    if frames is None or set(budget) != {"frames"}:
        raise ValueError("Interactive local fit requires a transition budget")
    if planned_environment is None and type(frames) is int and frames > training.total_frames:
        raise ValueError("Interactive local fit exceeds the approved frame budget")
    effective, segments, planned, scene_sampling, task_provenance = (
        _plan_environment(recipe, frames, seed, device, environment_tasks, environment_sampling)
        if planned_environment is None
        else deepcopy(planned_environment)
    )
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
        if continuation is not None or planned_environment is not None:
            actor = CompiledPolicy.from_pipeline(compile(scenario))
            session._runtime = create_runtime_artifacts(scenario, policy=actor)
        module = session.lightning_module
        assert isinstance(module, NexuRLLightningModule)
        expected = _legacy_version(
            _model_manifest(module.policy, initial_tensors, scope), global_version
        )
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
        batches = int(module.batches)
        if (
            int(module.frames) != frames
            or batches != frames // effective.frames_per_batch
            or updates < 1
            or steps < 1
        ):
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
            "rollout_batches": batches,
            "completed_episodes": receipt.episodes,
            "minibatch_updates": updates,
            "optimizer_steps": steps,
            "updated_tensor_sha256": _state_hash(updated),
            "stop_reason": "transition_limit",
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


def _episode_scenario(
    scenario: ScenarioSpec, assignment: EpisodeAssignment, *, split: str
) -> ScenarioSpec:
    source = _episode_source(scenario)
    if source is None:
        raise ValueError("An episode assignment requires one source with whole preserved splits")
    data = scenario.data.model_copy(deep=True)
    if assignment.view is not None:
        view = EpisodeView.model_validate(assignment.view.model_dump())
        if view.split != split:
            raise ValueError(f"Episode assignment requires the {split!r} split")
        data.datasets[0].source = source.bind_episode_view(view)
    if split == "train":
        if assignment.sampling is not None:
            data.loader.episode_sampling = EpisodeSamplingSpec.model_validate(
                assignment.sampling.model_dump()
            )
        elif assignment.view is not None and data.loader.episode_sampling is None:
            data.loader.shuffle_train = False
    elif assignment.sampling is not None:
        raise ValueError("Evaluation cannot sample a training schedule")
    else:
        data.loader.episode_sampling = None
    return scenario.model_copy(update={"data": data})


def _assignment_identity(scenario, assignment, budget, seed, device, overrides):
    if isinstance(assignment, EnvironmentAssignment):
        assert scenario.interaction is not None
        environment = scenario.interaction.environment
        work = [
            lower_model(assignment.sampling) if assignment.sampling is not None else None,
            lower_model(environment.describe()),
            environment.checkpoint_identity(),
            [
                (task, lower_model(definition.describe()), definition.checkpoint_identity())
                for task, definition in (assignment.tasks or {}).items()
            ],
        ]
    elif isinstance(assignment, SampleAssignment):
        work = [
            assignment.view.sha256,
            assignment.scope.identity_sha256,
            assignment.sampler_seed,
            assignment.transform_id,
        ]
    else:
        work = [
            lower_model(assignment.view) if assignment.view is not None else None,
            lower_model(assignment.sampling) if assignment.sampling is not None else None,
        ]
    return _hash(
        [
            lower_model(scenario),
            work,
            asdict(budget),
            seed,
            device,
            asdict(overrides) if overrides is not None else None,
        ]
    )


def _fit_plan_preimage(identity, counts, environment=None):
    if environment is None:
        return [identity, dict(counts)]
    settings, segments, tasks, scene, provenance = environment
    scene_plan = None
    if scene is not None:
        if any(value is not None for value in (scene._counts, scene._active, scene._expected)):
            raise ValueError("Work plan contains previously collected scene state")
        scene_plan = [asdict(scene.plan), scene._width, scene._observation, scene._offset]
    return [
        identity,
        dict(counts),
        lower_model(settings),
        [(name, lower_model(training)) for name, training in segments],
        tasks,
        scene_plan,
        provenance,
    ]


def _fit_plan_bounds(identity, counts, environment=None) -> str:
    return _hash(_fit_plan_preimage(identity, counts, environment))


def _validate_fit_plan(plan, identity):
    if not isinstance(plan, FitPlan) or plan._identity != identity:
        raise ValueError("Work plan does not match the current scenario, assignment or geometry")
    preimage = _fit_plan_preimage(identity, plan.counts, plan._environment)
    if plan._bounds_sha256 != _hash(preimage):
        raise ValueError("Work plan does not match the current scenario, assignment or geometry")
    return preimage


def _environment_plan_bytes(bounds, preimage) -> bytes:
    # Preserve execution order in lowered mappings as well as arrays.
    return json.dumps([1, bounds, preimage], separators=(",", ":"), allow_nan=False).encode()


def _encode_environment_plan(plan: FitPlan) -> bytes:
    if not isinstance(plan, FitPlan) or plan._environment is None:
        raise ValueError("A precomputed environment fit plan is required")
    return _environment_plan_bytes(plan._bounds_sha256, _validate_fit_plan(plan, plan._identity))


def _decode_environment_plan(
    body: bytes,
    *,
    expected_sha256: str,
    scenario: ScenarioSpec,
    assignment: EnvironmentAssignment,
    budget: FitBudget,
    seed: int,
    device: str,
    overrides: FitOverrides | None,
) -> FitPlan:
    if type(body) is not bytes or hashlib.sha256(body).hexdigest() != expected_sha256:
        raise ValueError("Environment fit plan bytes differ from approval")
    try:
        payload = json.loads(body)
    except ValueError:
        raise ValueError("Invalid environment fit plan payload") from None
    if not isinstance(payload, list) or len(payload) != 3:
        raise ValueError("Invalid environment fit plan payload")
    version, bounds, preimage = payload
    if type(version) is not int or version != 1:
        raise ValueError("Unsupported environment fit plan version")
    if not isinstance(preimage, list) or len(preimage) != 7:
        raise ValueError("Invalid environment fit plan payload")
    identity, counts, effective, segments, tasks, scene, provenance = preimage
    if (
        not all(isinstance(value, dict) for value in (counts, effective, provenance))
        or (tasks is not None and not isinstance(tasks, dict))
        or any(
            type(count) is not int or count < 0
            for rows in (counts, tasks or {})
            for count in rows.values()
        )
        or not isinstance(segments, list)
        or any(
            not isinstance(segment, list)
            or len(segment) != 2
            or not isinstance(segment[0], str)
            or not isinstance(segment[1], dict)
            for segment in segments
        )
    ):
        raise ValueError("Invalid environment fit plan payload")
    if not isinstance(assignment, EnvironmentAssignment):
        raise ValueError("An environment assignment is required for an environment fit plan")
    _validate_operation(scenario, assignment, budget, seed, device, overrides)
    expected_identity = _assignment_identity(scenario, assignment, budget, seed, device, overrides)
    if identity != expected_identity or bounds != _hash(preimage):
        raise ValueError("Work plan does not match the current scenario, assignment or geometry")

    def restore_training(data):
        return ReinforcementLearningSpec.model_validate(
            restore_model_data(data, ReinforcementLearningSpec)
        )

    settings = restore_training(effective)
    restored_segments = [(name, restore_training(training)) for name, training in segments]
    sampling = assignment.sampling
    scene_sampling = None
    if scene is not None:
        if not isinstance(scene, list) or len(scene) != 4 or not isinstance(scene[0], dict):
            raise ValueError("Invalid scene data in environment fit plan")
        data, width, observation, offset = scene
        assert scenario.interaction is not None
        contract = scenario.interaction.environment.describe_scene_tasks()
        if (
            contract is None
            or sampling is None
            or assignment.tasks is not None
            or type(width) is not int
            or (width, observation, offset)
            != (settings.collector.num_envs_per_collector, contract.observation, contract.offset)
            or data.keys() != {"choices", "seed", "weights", "slots"}
            or data["choices"] != list(contract.choices)
            or data["seed"] != seed
            or not isinstance(data["weights"], list)
            or (data["slots"] is not None and not isinstance(data["slots"], list))
            or (data["slots"] is None) != (sampling.unit == "reset")
        ):
            raise ValueError("Scene data differs from the installed scene and sampling assignment")
        slots = None if data["slots"] is None else tuple(data["slots"])
        scene_sampling = SceneTaskSampling._from_plan(
            contract,
            width,
            SceneTaskPlan(contract.choices, data["seed"], tuple(data["weights"]), slots),
        )
    elif sampling is not None and assignment.tasks is None:
        raise ValueError("Environment fit plan is missing its scene data")
    environment = settings, restored_segments, tasks, scene_sampling, provenance
    if _environment_plan_bytes(bounds, _fit_plan_preimage(identity, counts, environment)) != body:
        raise ValueError("Environment fit plan is not in its original encoded form")
    return FitPlan(counts, identity, bounds, environment)


def _validate_operation(
    scenario, assignment, budget, seed, device, overrides, *, use_worker_device=False, history=None
):
    if type(use_worker_device) is not bool:
        raise ValueError("use_worker_device must be a boolean")
    legacy_worker = (
        use_worker_device
        and type(history) is _LegacyDatasetHistory
        and type(assignment) in (SampleAssignment, EpisodeAssignment)
    )
    if use_worker_device and not (legacy_worker or isinstance(assignment, EnvironmentAssignment)):
        raise ValueError("Worker device placement requires an environment assignment")
    kind = _assignment_kind(scenario)
    expected = {
        "sample": SampleAssignment,
        "episode": EpisodeAssignment,
        "environment": EnvironmentAssignment,
    }[kind]
    if not isinstance(assignment, expected) or not isinstance(budget, FitBudget):
        raise ValueError(f"The scenario requires a {kind} assignment and a typed budget")
    training = scenario.training
    if legacy_worker and kind == "episode":
        accelerator, devices, strategy, precision = _dataset_placement(device)
    else:
        accelerator, devices = _device_placement(device)
        strategy, precision = training.strategy, training.precision
    requested_accelerators = {"auto", accelerator}
    if accelerator == "gpu":
        requested_accelerators.add("cuda")
    if (not use_worker_device and training.accelerator not in requested_accelerators) or (
        not legacy_worker and training.devices not in (1, "auto", devices)
    ):
        raise ValueError("Selected single learner conflicts with the scenario's explicit placement")
    if strategy != "auto" or precision != "32-true":
        raise ValueError("Assigned fits require single-device, full precision learning")
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("Seed must be an unsigned 32-bit integer")
    if kind == "environment":
        if budget.transitions is None or (overrides is not None and overrides != FitOverrides()):
            raise ValueError(
                "Environment fits require transitions and use installed optimizer settings"
            )
    elif budget.transitions is not None:
        raise ValueError("Dataset fits require steps or epochs")
    if isinstance(assignment, SampleAssignment):
        if assignment.view.split != "train":
            raise ValueError("Sample assignments for fit require the training split")
        assignment.scope.authorize(assignment.view)
    if isinstance(assignment, EnvironmentAssignment) and (
        assignment.sampling is not None and assignment.sampling.planned_lanes is not None
    ):
        raise ValueError("Only the learner may allocate environment lanes")


def _check_exact_budget(budget: FitBudget, windows: int, batch_size: int) -> None:
    if (
        budget.exact_steps
        and budget.epochs is not None
        and budget.steps > math.ceil(windows / batch_size) * budget.epochs
    ):
        raise ValueError("Epoch limit cannot cover the required exact optimizer steps")


def _episode_window_bound(scenario: ScenarioSpec) -> int | None:
    source = _episode_source(scenario)
    lengths_for_split = getattr(source, "episode_lengths", None)
    sampling = scenario.data.loader.episode_sampling
    if lengths_for_split is None:
        return sampling.draws if sampling is not None and sampling.unit == "window" else None
    lengths = lengths_for_split("train").values()
    full_split = sum(lengths)
    if sampling is None:
        return full_split
    bound = sampling.draws * (max(lengths, default=0) if sampling.unit == "episode" else 1)
    return min(full_split, bound) if sampling.replacement == "without" else bound


def _plan_fit(
    scenario, assignment, budget, seed, device, overrides, *, use_worker_device=False, history=None
) -> FitPlan:
    _validate_operation(
        scenario,
        assignment,
        budget,
        seed,
        device,
        overrides,
        use_worker_device=use_worker_device,
        history=history,
    )
    identity = _assignment_identity(scenario, assignment, budget, seed, device, overrides)
    if isinstance(assignment, EnvironmentAssignment):
        bounds = _plan_environment(
            _interactive_scenario(scenario),
            budget.transitions,
            seed,
            device,
            assignment.tasks,
            assignment.sampling,
        )
        settings, _, tasks, scene, _ = bounds
        transitions = settings.total_frames
        counts = {
            "transitions": transitions,
            "rollout_batches": transitions // settings.frames_per_batch,
        }
        if tasks is None and scene is not None and scene.plan.slots is not None:
            width = len(scene.plan.slots)
            tasks = {
                task: scene.plan.slots.count(index) * (transitions // width)
                for index, (task, weight) in enumerate(
                    zip(scene.plan.choices, scene.plan.weights, strict=True)
                )
                if weight > 0
            }
        counts.update(
            {f"planned_transitions/{task}": value for task, value in (tasks or {}).items()}
        )
        return FitPlan(counts, identity, _fit_plan_bounds(identity, counts, bounds), bounds)
    _check_recipe(scenario)
    batch_size = (overrides.batch_size if overrides is not None else None) or (
        scenario.data.loader.batch_size or scenario.training.batch_size
    )
    counts = {f"{unit.removesuffix('s')}_limit": value for unit, value in budget.limits().items()}
    if isinstance(assignment, SampleAssignment):
        _check_sample_fit(scenario, assignment)
        counts["eligible_samples"] = len(assignment.view.indices)
        _check_exact_budget(budget, len(assignment.view.indices), batch_size)
    elif isinstance(assignment, EpisodeAssignment):
        bound = _episode_scenario(scenario, assignment, split="train")
        _check_episode_fit(bound)
        if budget.exact_steps and budget.epochs is not None:
            maximum = _episode_window_bound(bound)
            if maximum is not None:
                _check_exact_budget(budget, maximum, batch_size)
        if assignment.view is not None:
            counts["eligible_episodes"] = len(assignment.view.episodes)
    return FitPlan(counts, identity, _fit_plan_bounds(identity, counts))


def _device_placement(device: str) -> tuple[str, str | int]:
    if device == "cpu":
        return "cpu", 1
    if not isinstance(device, str) or re.fullmatch(r"cuda:(0|[1-9][0-9]*)", device) is None:
        raise ValueError("device must be 'cpu' or one explicit 'cuda:N' device")
    index = int(device.split(":")[1])
    if not torch.cuda.is_available() or index >= torch.cuda.device_count():
        raise ValueError("Selected CUDA device is not available")
    return "gpu", f"{index},"


def _dataset_placement(device: str) -> tuple[str, str | int, str, str]:
    accelerator, devices = _device_placement(device)
    return accelerator, devices, "auto", "32-true"


def _bind_sample_runtime(session: NexuSession, view: SampleView, scope: SampleScope) -> None:
    from nexuml.data.creator import NexuDataCreator

    scenario = session.scenario
    assert isinstance(scenario.training, TrainingSpec)
    data_module = NexuDataCreator().build(
        scenario.data, scenario.training.batch_size, fixed_sample_splits=True
    )
    scope.verify_metadata(data_module.dataset.meta)
    data_module.restrict_to_samples(view.split, view.indices)
    inputs, _ = data_module.dataset[0]
    if scenario.data.input_contracts:
        CompiledPolicy._validate_fields(inputs, scenario.data.input_contracts, "Dataset input")
    for key, shape in scenario.data.input_shapes.items():
        if key not in inputs or tuple(inputs[key].shape) != tuple(shape):
            raise ValueError(f"Dataset input {key!r} does not match the approved shape")
    session._runtime = create_runtime_artifacts(
        scenario, data_module=data_module, pipeline=compile(scenario)
    )


def _proximal_contribution(start, objective, *, legacy_sample=False):
    if objective is None:
        return None, None
    if (
        not isinstance(objective, ProximalObjective)
        or type(objective.coefficient) not in (int, float)
        or not 0 <= objective.coefficient < math.inf
        or type(objective.stacked_reduction) is not bool
    ):
        raise ValueError("Proximal objective requires a finite nonnegative coefficient")
    if not objective.coefficient:
        return None, None
    trainable = {
        name
        for name, row in start.manifest["manifest"]["tensors"].items()
        if row["role"] == "trainable_parameter"
    }
    keys = set(objective.tensors)
    if keys != set(start.tensors) and legacy_sample:
        raise ValueError("A legacy sample proximal reference must match the full approved state")
    if not keys or (keys != set(start.tensors) and not keys <= trainable):
        raise ValueError(
            "A proximal reference must select approved trainable tensors or full state"
        )
    _validate_tensors(objective.tensors, {name: start.tensors[name] for name in keys})
    prefix = "pipeline." if start.manifest["scope"] == "actor" else ""
    reference = {
        name.removeprefix(prefix): objective.tensors[name].detach().cpu().clone()
        for name in trainable & keys
    }
    cached = {}

    def contribution(parameters):
        if not cached:
            cached.update(
                (name, tensor.to(device=parameters[name].device, copy=True))
                for name, tensor in reference.items()
            )
        terms = (
            torch.sum((value - cached[name]) ** 2)
            for name, value in parameters.items()
            if name in cached
        )
        penalty = torch.stack(tuple(terms)).sum() if objective.stacked_reduction else sum(terms)
        return (objective.coefficient / 2.0) * penalty

    identity = (
        f"parameter-proximal-v1:{objective.stacked_reduction}:{float(objective.coefficient).hex()}"
        if legacy_sample
        else _hash([sorted(reference), objective.coefficient, objective.stacked_reduction])
    )
    return contribution, identity


def _legacy_sample_contract(scenario, manifest, assignment, learning_rate, objective_id, device):
    return _hash(
        {
            "recipe": lower_model(scenario),
            "actor": manifest["manifest"],
            "source_revision": assignment.view.source_revision,
            "split": assignment.view.split,
            "source_metadata": assignment.scope.identity_sha256,
            "device_type": device.split(":")[0],
            "learning_rate": learning_rate,
            **({"additional_objective_id": objective_id} if objective_id is not None else {}),
            **(
                {"sample_view_transform_id": assignment.transform_id}
                if assignment.transform_id is not None
                else {}
            ),
        }
    )


def _legacy_episode_contract(scenario, manifest, private_trainables, device):
    recipe = lower_model(scenario)
    # Sampling choices belong to the current assignment, not to the predecessor.
    del recipe["data"]["loader"]["episode_sampling"]
    return _hash(
        {
            "recipe": recipe,
            "model": manifest["manifest"],
            "private_trainables": sorted(private_trainables),
            "device_type": device.split(":")[0],
        }
    )


def _dataset_history(scenario, start, assignment, history, overrides, objective_id, device):
    if history is None:
        return None
    names = history.private_trainable_names
    if history.interactive is not None or (
        not isinstance(names, tuple)
        or any(type(name) is not str for name in names)
        or len(set(names)) != len(names)
    ):
        raise ValueError("Invalid private dataset history selection")
    sample = isinstance(assignment, SampleAssignment)
    if sample and (
        (assignment.transform is None) != (assignment.transform_id is None)
        or (
            assignment.transform_id is not None
            and (
                not isinstance(assignment.transform_id, str) or not assignment.transform_id.strip()
            )
        )
    ):
        raise ValueError("A checkpointed sample view transform requires a compatibility identity")
    if type(history) is _LegacyDatasetHistory:
        if sample:
            return _DatasetContinuation(
                history.previous,
                _legacy_sample_contract(
                    scenario,
                    start.manifest,
                    assignment,
                    overrides.learning_rate,
                    objective_id,
                    device,
                ),
            )
        return _DatasetContinuation(
            history.previous,
            _legacy_episode_contract(scenario, start.manifest, names, device),
            profile=_EPISODE_FORMAT,
            local_parameters=names,
        )
    recipe = lower_model(scenario)
    identity = {
        "recipe": recipe,
        "model": start.manifest["manifest"],
        "private_trainables": names,
        "device_type": device.split(":")[0],
        "overrides": asdict(overrides),
        "objective": objective_id,
    }
    if sample:
        identity.update(
            source_revision=assignment.view.source_revision,
            split=assignment.view.split,
            source_metadata=assignment.scope.identity_sha256,
            transform=assignment.transform_id,
        )
        return _DatasetContinuation(history.previous, _hash(identity), local_parameters=names)
    recipe["data"]["loader"].pop("episode_sampling", None)
    if assignment.view is not None:
        recipe["data"]["datasets"][0]["source"]["params"].pop("episode_view", None)
        identity["source_revision"] = assignment.view.source_revision
    return _DatasetContinuation(
        history.previous, _hash(identity), profile=_EPISODE_FORMAT, local_parameters=names
    )


def _fit_once(
    scenario,
    assignment,
    start,
    budget,
    seed,
    device,
    overrides,
    history,
    objective,
    plan,
    *,
    use_worker_device=False,
):
    if not isinstance(start, NumericalStart) or "global_version" in start.manifest.get("base", {}):
        raise ValueError("A complete numerical start without a federation version is required")
    invalid_history = history is not None and (
        not isinstance(history, FitHistory)
        or (history.previous is not None and not isinstance(history.previous, NumericalCheckpoint))
    )
    legacy_dataset = type(history) is _LegacyDatasetHistory
    if legacy_dataset:
        if invalid_history or history.interactive is not None:
            raise ValueError("Fit history requires a verified numerical predecessor")
        if start.state_scope not in (None, "pipeline"):
            raise ValueError("Legacy dataset history requires the pipeline state scope")
        if type(assignment) is SampleAssignment:
            if history.private_trainable_names != ():
                raise ValueError("Legacy sample history requires no private trainables")
        elif type(assignment) is EpisodeAssignment:
            view = getattr(_episode_source(scenario), "episode_view", None)
            if (
                assignment.view is not None
                or assignment.sampling is not None
                or not isinstance(view, EpisodeView)
                or view.split != "train"
                or scenario.data.loader.episode_sampling is None
                or overrides not in (None, FitOverrides())
                or objective is not None
                or not isinstance(budget, FitBudget)
                or budget.exact_steps
            ):
                raise ValueError(
                    "Legacy episode history requires the admitted prebound "
                    "training view and schedule"
                )
            EpisodeView.model_validate(view.model_dump())
        else:
            raise ValueError("Legacy dataset history requires a typed sample or episode assignment")
    _validate_operation(
        scenario,
        assignment,
        budget,
        seed,
        device,
        overrides,
        use_worker_device=use_worker_device,
        history=history,
    )
    if plan is None:
        plan = _plan_fit(
            scenario,
            assignment,
            budget,
            seed,
            device,
            overrides,
            use_worker_device=use_worker_device,
            history=history,
        )
    else:
        identity = (
            _assignment_identity(scenario, assignment, budget, seed, device, overrides)
            if isinstance(plan, FitPlan)
            else None
        )
        _validate_fit_plan(plan, identity)
    if invalid_history:
        raise ValueError("Fit history requires a verified numerical predecessor")
    overrides = overrides or FitOverrides()
    if isinstance(assignment, EnvironmentAssignment):
        if objective is not None:
            raise ValueError("This environment learner does not support a proximal objective")
        continuation = None
        if history is not None:
            if (
                not isinstance(history.interactive, InteractiveContinuation)
                or history.private_trainable_names
            ):
                raise ValueError("Interactive history requires an explicit learner state selection")
            continuation = _InteractiveCheckpoint(history.interactive, history.previous)
        assert scenario.interaction is not None
        environment = scenario.interaction.environment
        with _fit_rng(device, seed), environment.rollout_scope():
            result = _fit_interactive(
                _interactive_scenario(scenario),
                start.tensors,
                start.manifest,
                budget.limits(),
                seed,
                start.trainable_names,
                device,
                None,
                assignment.tasks,
                assignment.sampling,
                continuation,
                planned_environment=plan._environment,
            )
    else:
        contribution, objective_id = _proximal_contribution(
            start, objective, legacy_sample=legacy_dataset and type(assignment) is SampleAssignment
        )
        if isinstance(assignment, SampleAssignment):
            _check_sample_fit(scenario, assignment)
        else:
            scenario = _episode_scenario(scenario, assignment, split="train")
            _check_episode_fit(scenario)
        continuation = _dataset_history(
            scenario, start, assignment, history, overrides, objective_id, device
        )
        with _fit_rng(device, seed):
            result = _fit_dataset(
                scenario,
                assignment,
                start,
                budget,
                seed,
                device,
                overrides,
                continuation,
                contribution,
                legacy_reporting=legacy_dataset,
            )
    if continuation is not None:
        if continuation.successor is None:
            raise RuntimeError("The session did not capture the requested numerical successor")
        result = replace(result, history=continuation.successor)
    return result


@_sample_rng
def _run_local_fit(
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

    ``local_data`` must exactly match the operator-owned recipe binding. Dataset
    budgets set a positive ``steps`` or ``epochs`` limit. Sample and scheduled
    episode fits can set both and stop at the first limit. One frame is one
    eligible window in the non-chunked contract; window counts are not steps.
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
    if model_manifest.get("base", {}).get("global_version") != global_version:
        raise ValueError(
            "Model manifest or approved base differs from installed physical semantics"
        )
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
    allowed_budgets = (
        ({"steps"}, {"epochs"}, {"steps", "epochs"})
        if samples or episode_sampling is not None
        else ({"steps"}, {"epochs"})
    )
    if not isinstance(budget, Mapping) or set(budget) not in allowed_budgets:
        raise ValueError("budget requires steps or epochs")
    if any(type(amount) is not int or amount <= 0 for amount in budget.values()):
        raise ValueError("Local fit budget must be a positive integer")
    if samples:
        assert sample_view is not None and sample_scope is not None
        assignment = SampleAssignment(
            sample_scope, sample_view, sampler_seed, sample_view_transform
        )
        _check_sample_fit(trusted_recipe, assignment)
    else:
        if not isinstance(local_data, DataSpec) or lower_model(local_data) != lower_model(
            trusted_recipe.data
        ):
            raise ValueError("Local data binding is not authorized by the installed recipe")
        assignment = EpisodeAssignment()
        _check_episode_fit(trusted_recipe)
    return _fit_dataset(
        trusted_recipe,
        assignment,
        NumericalStart(initial_tensors, model_manifest, trainable_names, scope),
        FitBudget(steps=budget.get("steps"), epochs=budget.get("epochs")),
        seed,
        device,
        FitOverrides(batch_size, learning_rate),
        _dataset_continuation,
        additional_objective,
        sample_optimizer=sample_optimizer,
        legacy_reporting=True,
        allow_snapshots=True,
    )


def _check_sample_recipe(scenario: ScenarioSpec) -> None:
    training = scenario.training
    assert isinstance(training, TrainingSpec)
    if scenario.interaction is not None or scenario.policy is not None:
        raise ValueError("Sample views require an ordinary supervised dataset recipe")
    if scenario.data.loader.episode_sampling is not None:
        raise ValueError("Sample views cannot use episode sampling")
    if training.strategy != "auto" or training.precision != "32-true":
        raise ValueError("Sample views require single-device, full precision learning")
    scheduler = training.scheduler
    factory = scheduler.resolve()
    if (
        not isinstance(factory, type)
        or not issubclass(factory, torch.optim.lr_scheduler.LRScheduler)
        or issubclass(factory, torch.optim.lr_scheduler.ReduceLROnPlateau)
        or scheduler.warmup is not None
    ):
        raise ValueError("Sample fits require an epoch-stepped scheduler without warmup")


def _check_sample_fit(scenario: ScenarioSpec, assignment: SampleAssignment) -> None:
    _check_sample_recipe(scenario)
    if assignment.transform is not None and not callable(assignment.transform):
        raise ValueError("A sample view transform requires a callable and an authorized train view")
    sampler_seed = assignment.sampler_seed
    if sampler_seed is not None and (
        type(sampler_seed) is not int or not 0 <= sampler_seed < 2**64
    ):
        raise ValueError("Sampler seed must be an unsigned 64-bit integer")


def _check_episode_fit(scenario: ScenarioSpec) -> None:
    # shortcut: one complete episode source, extend only with tested multi-source accounting.
    if scenario.data.source is not None or len(scenario.data.datasets) != 1:
        raise ValueError("Local fit requires one explicit episode source")
    source = scenario.data.datasets[0]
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


def _fit_dataset(
    trusted_recipe: ScenarioSpec,
    assignment: SampleAssignment | EpisodeAssignment,
    start: NumericalStart,
    fit_budget: FitBudget,
    seed: int,
    device: str,
    overrides: FitOverrides,
    _dataset_continuation: _DatasetContinuation | None,
    additional_objective: AdditionalObjective | None,
    *,
    sample_optimizer: SampleOptimizerHistory | None = None,
    legacy_reporting: bool = False,
    allow_snapshots: bool = False,
) -> LocalFitResult:
    assert isinstance(trusted_recipe.training, TrainingSpec)
    samples = isinstance(assignment, SampleAssignment)
    episode_sampling = trusted_recipe.data.loader.episode_sampling
    budget = fit_budget.limits()
    batch_size, learning_rate = overrides.batch_size, overrides.learning_rate
    sample_view = assignment.view if isinstance(assignment, SampleAssignment) else None
    sample_scope = assignment.scope if isinstance(assignment, SampleAssignment) else None
    sampler_seed = assignment.sampler_seed if isinstance(assignment, SampleAssignment) else None
    sample_view_transform = (
        assignment.transform if isinstance(assignment, SampleAssignment) else None
    )
    initial_tensors, model_manifest, trainable_names = (
        start.tensors,
        start.manifest,
        start.trainable_names,
    )
    scope = _resolve_state_scope(False, start.state_scope)
    global_version = model_manifest.get("base", {}).get("global_version")
    accelerator, devices, strategy, precision = _dataset_placement(device)
    with _fit_rng("cpu", 0):
        model = _numeric_model(
            trusted_recipe,
            scope,
            restore_policy=not legacy_reporting and trusted_recipe.offline_policy is not None,
        )
        expected = _legacy_version(
            _model_manifest(model, initial_tensors, trainable_names, sample_view=samples),
            global_version,
        )
    del model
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
            "strategy": strategy,
            "precision": precision,
        },
    )
    scenario = trusted_recipe.model_copy(deep=True, update={"training": training})
    if not allow_snapshots:
        training.snapshot_every_n_steps = None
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
        name.removeprefix(prefix)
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
        )
        if samples:
            assert sample_view is not None and sample_scope is not None
            _bind_sample_runtime(session, sample_view, sample_scope)
            from nexuml.core.post_train_layer import PostTrainFitLayer

            for _, _, layer in session.pipeline.iter_layers():
                if (
                    isinstance(layer, PostTrainFitLayer)
                    or getattr(type(layer), "on_fit_end", None) is not PipelineLayer.on_fit_end
                ):
                    raise ValueError("Sample fits cannot use post-training mutation")
        elif _dataset_continuation is not None or not legacy_reporting:
            session._runtime = create_runtime_artifacts(
                scenario, data_module=create_data_module_from_spec(scenario)
            )
        if (
            samples
            and _legacy_version(
                _model_manifest(
                    session.pipeline, initial_tensors, trainable_names, sample_view=True
                ),
                global_version,
            )
            != expected
        ):
            raise ValueError("The bound sample source changes the approved model manifest")
        session.pipeline.load_state_dict(pipeline_state, strict=True)
        _apply_trainable_scope(session.pipeline, trainable)
        module = session.lightning_module
        assert isinstance(module, NexuLightningModule)
        module.additional_objective = additional_objective
        if samples:
            assert sample_view is not None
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
        if episode_sampling is not None or not legacy_reporting:
            session.data_module.setup("fit")
            if fit_budget.exact_steps and "epochs" in budget:
                data = session.data_module
                training_view = data._bound_episode_train
                if training_view is None:
                    training_view = data._train_ds
                assert training_view is not None
                batch = data.loader_spec.batch_size
                assert batch is not None
                _check_exact_budget(fit_budget, len(training_view), batch)
            validation = session.data_module._val_ds
            assert validation is not None
            session.data_module._val_ds = Subset(validation, [])
        implementation = _implementation_hash(session.pipeline)
        consumption = _Consumption(record_lr=samples, record_epochs=episode_sampling is not None)
        getattr(session.trainer, "callbacks").append(consumption)
        if _dataset_continuation is not None:
            _dataset_continuation.bind_implementation(implementation, local_buffers)
            if isinstance(assignment, SampleAssignment):
                assignment_id = assignment.view.sha256
                binding_id = assignment_id
            else:
                assignment_id = _hash(
                    [
                        lower_model(assignment.view) if assignment.view is not None else None,
                        lower_model(episode_sampling) if episode_sampling is not None else None,
                    ]
                )
                schedule = session.data_module.episode_schedule
                binding_id = _hash([data_hash, schedule.draws if schedule is not None else None])
            _dataset_continuation.bind_assignment(
                assignment_id, binding_id=binding_id, exact_steps=fit_budget.exact_steps
            )
            getattr(session.trainer, "callbacks").append(_dataset_continuation)
            if not samples:
                session.data_module.train_generator = torch.Generator().manual_seed(seed)
        if samples or _dataset_continuation is not None:
            _seed_fit_rng(seed, device)
        session.fit()
        if not session.trainer.global_step:
            raise ValueError("Local fit executed no optimizer updates")
        if fit_budget.exact_steps and session.trainer.global_step != budget["steps"]:
            raise ValueError("Local fit did not execute the required exact optimizer steps")
        metrics = {
            "optimizer_steps": float(session.trainer.global_step),
            ("consumed_samples" if samples else "consumed_windows"): float(consumption.samples),
        }
        if samples:
            assert sample_view is not None
            metrics["eligible_samples"] = float(len(sample_view.indices))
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
        if (
            legacy_reporting
            and not samples
            and episode_sampling is None
            and (meta["split"] == "val").any()
        ):
            for key, value in session.validate()[0].items():
                if key == "val/loss":
                    metrics[key] = float(value)
        fitted = session.pipeline.state_dict()
        private_values = {*local_buffers, *private_trainable}
        _validate_tensors(
            {name: fitted[name] for name in private_values if name in fitted},
            {name: state[prefix + name] for name in private_values},
        )
        updated = dict(state)
        updated.update(
            {
                prefix + name: value.detach().cpu().contiguous().clone()
                for name, value in fitted.items()
                if name not in private_values
            }
        )
        fit_receipt = {
            "stop_reason": _dataset_stop_reason(session.trainer, budget),
            "batch_size": session.data_module.loader_spec.batch_size,
            "precision": scenario.training.precision,
            "overrides": {
                name: value for name, value in asdict(overrides).items() if value is not None
            },
        }
        if episode_sampling is not None:
            schedule = session.data_module.episode_schedule
            if schedule is None:
                raise ValueError("Episode sampling did not bind a training schedule")
            fit_receipt["episode_sampling"] = {
                "unit": episode_sampling.unit,
                "schedule_sha256": _hash([lower_model(episode_sampling), schedule.draws]),
                "tasks": schedule.summarize_consumption(
                    consumption.epoch_windows,
                    start_window=(
                        _dataset_continuation.initial_window if _dataset_continuation else 0
                    ),
                ),
            }
        if samples:
            (optimizer,) = session.trainer.optimizers
            (scheduler,) = session.trainer.lr_scheduler_configs
            fit_receipt.update(
                lr_changes=consumption.lr_changes,
                shuffle=session.data_module.loader_spec.shuffle_train,
                optimizer=type(optimizer).__name__,
                scheduler=type(scheduler.scheduler).__name__,
                matmul_precision=torch.get_float32_matmul_precision(),
                sampler_seed=(
                    None
                    if _dataset_continuation is not None
                    and _dataset_continuation.resumed_assignment
                    else seed
                    if sampler_seed is None
                    else sampler_seed
                ),
                loss_reduction="batch_mean",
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
            "optimizer_mode": (
                "private_continuation"
                if _dataset_continuation is not None and _dataset_continuation.previous is not None
                else "optimizer_continuation"
                if continued_optimizer
                else "reset"
            ),
            "seed": seed,
            "budget": dict(budget),
            "optimizer_steps": int(metrics["optimizer_steps"]),
            **(
                {
                    "eligible_samples": int(metrics["eligible_samples"]),
                    "consumed_samples": consumption.samples,
                }
                if samples
                else {
                    "eligible_episodes": episodes,
                    "eligible_windows": windows,
                    "consumed_windows": consumption.samples,
                }
            ),
            "model_manifest": expected,
            "updated_tensor_sha256": _state_hash(updated),
            "data_hash": data_hash,
            "fit_config_hash": _hash(lower_model(training)),
            "implementation_sha256": implementation,
            **fit_receipt,
        },
    )


local_fit = _run_local_fit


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
    when the transform's numerical behavior changes. For reproducible
    continuation, keep the wrapper stateless and draw randomness when reading
    rows using the learner's seeded RNGs.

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
        _legacy_sample_contract(
            trusted_recipe,
            model_manifest,
            SampleAssignment(sample_scope, sample_view, transform_id=sample_view_transform_id),
            learning_rate,
            additional_objective_id,
            device,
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
    continuation = _DatasetContinuation(
        previous,
        _legacy_episode_contract(trusted_recipe, model_manifest, private_trainable_names, device),
        profile=_EPISODE_FORMAT,
        local_parameters=private_trainable_names,
    )
    with _fit_rng(device, seed):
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
class SnapshotEvaluation:
    """Scalar results from an independently authorized held-out view."""

    metrics: dict[str, float]
    samples: int
    provenance: dict[str, Any]


SampleEvaluation = SnapshotEvaluation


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
    """
    start = NumericalStart(snapshot, model_manifest, trainable_names, "pipeline")
    return _evaluate_dataset(
        trusted_recipe,
        start,
        SampleAssignment(sample_scope, view),
        seed,
        device,
        batch_size,
        global_version=global_version,
    )


def _evaluate_dataset(
    scenario, snapshot, assignment, seed, device, batch_size, *, global_version=None
):
    _check_recipe(scenario)
    sample = isinstance(assignment, SampleAssignment)
    view = assignment.view
    if view is None or view.split not in ("val", "test"):
        raise ValueError("An authorized val or test view is required")
    if batch_size is not None and (type(batch_size) is not int or batch_size < 1):
        raise ValueError("Evaluation batch size must be a positive integer")
    if sample:
        if not isinstance(assignment.scope, SampleScope) or not isinstance(view, SampleView):
            raise ValueError("A trusted sample scope and view are required")
        assignment.scope.authorize(view)
        if scenario.interaction is not None or scenario.policy is not None:
            raise ValueError("Sample views require an ordinary supervised dataset recipe")
        scenario = scenario.model_copy(deep=True)
    else:
        scenario = _episode_scenario(scenario, assignment, split=view.split)
    if batch_size is not None:
        scenario.data.loader.batch_size = batch_size
    accelerator, devices = _device_placement(device)
    provenance = {"base": snapshot.manifest["base"], "split": view.split, "seed": seed}
    with _fit_rng(device, seed), TemporaryDirectory(prefix="nexuml-snapshot-eval-") as root:
        session = NexuSession(
            scenario,
            accelerator=accelerator,
            devices=devices,
            log_dir=root,
            enable_loggers=False,
            enable_progress_bar=False,
        )
        if sample:
            _bind_sample_runtime(session, view, assignment.scope)
            expected = _legacy_version(
                _model_manifest(
                    session.pipeline, snapshot.tensors, snapshot.trainable_names, sample_view=True
                ),
                global_version,
            )
            session.pipeline.load_state_dict(
                _approved_base(snapshot.manifest, expected, snapshot.tensors), strict=True
            )
            provenance["view_sha256"] = view.sha256
        else:
            model = _restore_snapshot(scenario, snapshot)
            pipeline = model.pipeline if isinstance(model, CompiledPolicy) else model
            session._runtime = create_runtime_artifacts(
                scenario, data_module=create_data_module_from_spec(scenario), pipeline=pipeline
            )
            provenance["episodes"] = len(view.episodes)
        before = _state_hash(session.pipeline.state_dict())
        data_module = session.data_module
        data_module.setup()
        loader = (
            data_module.val_dataloader() if view.split == "val" else data_module.test_dataloader()
        )
        samples = len(loader.dataset)
        if not samples:
            raise ValueError("Dataset evaluation requires nonempty held-out windows")
        (report,) = session.test(dataloaders=loader)
        if _state_hash(session.pipeline.state_dict()) != before:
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
    return SnapshotEvaluation(metrics, samples, provenance)


def _restore_snapshot(scenario, snapshot, *, for_inference=False):
    if not isinstance(snapshot, NumericalStart) or "global_version" in snapshot.manifest.get(
        "base", {}
    ):
        raise ValueError("A complete approved numerical snapshot is required")
    kind = _assignment_kind(scenario)
    scope = _resolve_state_scope(kind == "environment", snapshot.state_scope)
    model = _numeric_model(
        scenario,
        scope,
        restore_policy=for_inference and kind == "episode" and scenario.policy is not None,
    )
    expected = _model_manifest(
        model, snapshot.tensors, snapshot.trainable_names, sample_view=kind == "sample"
    )
    model.load_state_dict(
        _approved_base(snapshot.manifest, expected, snapshot.tensors), strict=True
    )
    return model


def _inference_model(scenario, model):
    from nexuml.evaluation.policy import _assemble_factory_policy

    if isinstance(model, CompiledPolicy) or scenario.policy is None:
        return model
    if scenario.offline_policy is not None:
        return _assemble_factory_policy(scenario, model)
    policy = CompiledPolicy.from_pipeline(model)
    if policy.action_adapter.state_dict() or (
        policy.processor is not None and policy.processor.state_dict()
    ):
        raise ValueError("Offline snapshot does not contain complete policy state")
    return policy


def _evaluate_snapshot(
    scenario,
    snapshot,
    request,
    seed,
    device,
    batch_size,
    scene_task,
    *,
    evaluation=None,
    expected_evaluation_sha256=None,
):
    from nexuml.evaluation.policy import (
        _snapshot_policy_evaluation,
        _validate_evaluation_contract,
        evaluate_policy,
        resolve_policy_evaluation,
    )

    if not isinstance(snapshot, NumericalStart) or "global_version" in snapshot.manifest.get(
        "base", {}
    ):
        raise ValueError("A complete approved numerical snapshot is required")
    provenance = {"base": dict(snapshot.manifest["base"])}
    digest = source = None
    independent = evaluation is not None
    if independent:
        if seed is not None or batch_size is not None:
            raise ValueError("Independent policy evaluation uses its declared sampling and seeds")
        evaluator = evaluation.scenario if isinstance(evaluation, NexuSession) else evaluation
        if not isinstance(evaluator, ScenarioSpec):
            raise ValueError("An authorized policy evaluation session or scenario is required")
        source = evaluation._source_sha256 if isinstance(evaluation, NexuSession) else None
        selected, definition, digest = _snapshot_policy_evaluation(
            evaluator, request, scene_task, source
        )
        if expected_evaluation_sha256 is not None and expected_evaluation_sha256 != digest:
            raise ValueError("Policy evaluation identity differs from the approved selection")
        provenance["evaluation_sha256"] = digest
        rng = _operation_rng(device)
    else:
        if expected_evaluation_sha256 is not None:
            raise ValueError("An evaluation identity requires an independent policy evaluator")
        if isinstance(request, (SampleAssignment, EpisodeAssignment)):
            if scene_task is not None or (
                isinstance(request, SampleAssignment)
                and (request.transform is not None or request.sampler_seed is not None)
            ):
                raise ValueError("Dataset evaluation cannot use training transforms or scene tasks")
            return _evaluate_dataset(scenario, snapshot, request, seed, device, batch_size)
        if not isinstance(request, PolicyEvaluationSpec):
            raise ValueError("Snapshot evaluation requires a sample, episode or policy request")
        if batch_size is not None or request.video.enabled or request.ray is not None:
            raise ValueError("Snapshot policy assessment requires local evaluation without media")
        selected = scenario.model_copy(
            update={
                "policy_evaluation": PolicyEvaluationSpec.model_validate(
                    {**lower_model(request), "seed": seed}
                )
            }
        )
        definition, _, _ = resolve_policy_evaluation(selected)
        provenance["seed"] = seed
        rng = _fit_rng(device, seed)

    with rng:
        model = _restore_snapshot(scenario, snapshot, for_inference=True)
        actor = _inference_model(scenario, model)
        if not isinstance(actor, CompiledPolicy):
            raise ValueError("The installed scenario does not declare a deployable policy")
        spec = selected.policy_evaluation
        assert spec is not None and selected.interaction is not None
        process = spec.process
        if independent:
            _validate_evaluation_contract(
                actor.contract, selected.interaction.environment.describe()
            )
            _validate_evaluation_contract(actor.contract, definition.describe())
            if process is None and isinstance(definition, BenchmarkEnvironmentDefinition):
                # The worker must publish metrics before the native app can exit on close.
                process = ProcessEvaluationSpec(device=device)
        before = _state_hash(actor.state_dict())
        if process is None:
            with definition.rollout_scope():
                metrics = evaluate_policy(actor.to(device), selected, scene_task=scene_task)
        else:
            from nexuml.evaluation._process import ProcessEvaluation

            if process.device != device:
                raise ValueError("Snapshot assessment device conflicts with process placement")
            pending = ProcessEvaluation(
                actor,
                selected,
                owner=None,
                device=device,
                timeout_s=process.timeout_s,
                scene_task=scene_task,
                expected_evaluation_sha256=digest,
                evaluation_source_sha256=source,
            )
            try:
                report = pending.result(wait=True)
                assert report is not None
                metrics = report["metrics"]
                if independent:
                    provenance["evaluation_sha256"] = report["evaluation_sha256"]
            finally:
                pending.close()
        if _state_hash(actor.state_dict()) != before:
            raise ValueError("Snapshot evaluation changed numeric policy state")
    if independent and metrics.get("eval/rl/episodes") != spec.episodes:
        raise ValueError("Independent policy evaluation did not complete its declared episodes")
    scalars = {key: float(value) for key, value in metrics.items()}
    if not all(math.isfinite(value) for value in scalars.values()):
        raise ValueError("Snapshot evaluation produced a nonfinite metric")
    return SnapshotEvaluation(scalars, 0, provenance)


def _export_snapshot(
    scenario, snapshot, output: Path, source_metadata: dict[str, Any] | None
) -> Path:
    from nexuml.core.export import (
        _publish_package_directory,
        export_package,
        load_inference_package,
    )

    if output.exists() or output.is_symlink():
        raise FileExistsError("Snapshot export requires a new destination")
    output.parent.mkdir(parents=True, exist_ok=True)
    with _fit_rng("cpu", 0), TemporaryDirectory(dir=output.parent, prefix=".snapshot-") as staging:
        model = _inference_model(
            scenario, _restore_snapshot(scenario, snapshot, for_inference=True)
        )
        pipeline = model.pipeline if isinstance(model, CompiledPolicy) else model
        config = pipeline.resolved_config
        config.data = DataSpec(
            input_contracts=config.data.input_contracts,
            input_shapes=config.data.input_shapes,
            num_classes=config.data.num_classes,
        )
        config.scenario_parameters = {}
        config.run_dir = None
        package = export_package(model, Path(staging) / "package", source_metadata=source_metadata)
        loaded, _, _ = load_inference_package(package)
        if _state_hash(loaded.state_dict()) != _state_hash(model.state_dict()):
            raise ValueError("Exported snapshot did not reload with exact model state")
        _publish_package_directory(package, output)
    return output
