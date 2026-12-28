"""Typed component definitions and explicit runtime build contexts."""

from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Annotated, Any, ClassVar, Literal, NamedTuple

from pydantic import BaseModel, ConfigDict

if TYPE_CHECKING:
    from pathlib import Path

    from torch import nn

    from nexuml.core import types as specs
    from nexuml.core.policy import CompiledPolicy
    from nexuml.core.types import (
        EpisodeView,
        InteractionContract,
        PolicyEvaluationSpec,
        ReinforcementLearningSpec,
    )
    from nexuml.interaction import task_sampling
    from nexuml.interaction.runtime import EnvironmentRuntime


@dataclass(frozen=True, slots=True)
class _KeyRole:
    domain: Literal["x", "y"]


FeatureKey = Annotated[str, _KeyRole("x")]
"""A feature-tensor key; values and generated schemas remain ordinary strings."""
LabelKey = Annotated[str, _KeyRole("y")]
"""A label-tensor key, also usable inside optional and list annotations."""


class ComponentDefinition(BaseModel, ABC):
    """Immutable semantic configuration for a registered component."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        validate_default=True,
        allow_inf_nan=False,
        arbitrary_types_allowed=False,
    )

    kind: ClassVar[str]
    component_name: ClassVar[str]
    component_version: ClassVar[str] = "1"


@dataclass(frozen=True, slots=True)
class LayerBuildContext:
    """Runtime values supplied by the pipeline compiler to a layer definition."""

    input_sizes: Mapping[str, tuple[int, ...]]
    keys_in: list[str]
    keys_out: list[str]
    label_key: str | list[str] | None = None
    label_in_x: bool = False
    num_classes: int | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)
    shared_storage: Any = None
    shared_outputs: list[str] | str | None = None
    shared_inputs: list[str] | str | None = None
    delay_epochs: int = 0
    update_every_n_epochs: int = 1
    data: "specs.DataSpec | None" = None
    policy_restore_contract: "specs.InteractionContract | None" = None

    def runtime_kwargs(self, **overrides: Any) -> dict[str, Any]:
        values = {
            "input_sizes": dict(self.input_sizes),
            "keys_in": self.keys_in,
            "keys_out": self.keys_out,
            "label_key": self.label_key,
            "label_in_x": self.label_in_x,
            "num_classes": self.num_classes,
            "shared_memory": self.shared_storage,
            "shared_outputs": self.shared_outputs,
            "shared_inputs": self.shared_inputs,
            "delay_epochs": self.delay_epochs,
            "update_every_n_epochs": self.update_every_n_epochs,
        }
        values.update(overrides)
        return values


@dataclass(frozen=True, slots=True)
class EvalBuildContext:
    """Runtime routing values supplied to an evaluation definition."""

    feature_key: str | None = None
    label_key: str | None = None


@dataclass(frozen=True, slots=True)
class ContextInput:
    """One consumed context slot; a default replaces missing, null or empty values."""

    required: bool = False
    default: str | None = None

    def resolve(self, value: str | None, name: str) -> str | None:
        """Resolve a context key without rejecting historically accepted empty strings.

        Returns:
            Explicit key or its declared fallback.

        Raises:
            ValueError: If a required key is absent and has no fallback.
        """
        resolved = (value or self.default) if self.default is not None else value
        if self.required and resolved is None:
            raise ValueError(f"Evaluation requires explicit {name}.")
        return resolved


@dataclass(frozen=True, slots=True)
class EvalContextInputs:
    """Consumed evaluation slots; an omitted slot is unused, not a guessed route."""

    feature_key: ContextInput | None = None
    label_key: ContextInput | None = None

    def resolve(self, context: EvalBuildContext) -> EvalBuildContext:
        """Return runtime keys using the same rules exposed to tooling."""
        return EvalBuildContext(
            **{
                name: rule.resolve(getattr(context, name), name)
                for name in ("feature_key", "label_key")
                if (rule := getattr(self, name)) is not None
            }
        )


class LayerDefinition(ComponentDefinition):
    """Semantic configuration that materializes a pipeline layer."""

    kind = "layer"
    requires_post_train_fit: ClassVar[bool] = False

    def content_identities(self) -> Mapping[str, str] | None:
        """Map path and named path-map parameters to verified content SHA-256 digests.

        Overrides must verify installed content and bind map names to their respective bytes.
        All other parameters and routing remain part of the compatibility identity.

        Returns:
            Verified digests keyed by path parameter, or None for exact identity.
        """
        return None

    @abstractmethod
    def build(self, context: LayerBuildContext) -> Any:
        """Build the mutable pipeline layer runtime."""


class DataSourceDefinition(ComponentDefinition):
    """Semantic configuration that materializes a dataset."""

    kind = "data_source"
    # None is unknown; () declares that the source produces no labels.
    fixed_label_keys: ClassVar[tuple[str, ...] | None] = None

    def bind_episode_view(self, view: "EpisodeView") -> "DataSourceDefinition":
        """Bind whole authorized episodes before opening the source or constructing windows.

        Raises:
            ValueError: If the source cannot provide the requested episode view.
        """
        raise ValueError(f"{self.component_name} does not support whole-episode assignments")

    def numeric_policy_semantics(self) -> dict[str, Any] | None:
        """Describe installed preprocessing and policy semantics, excluding private views.

        Overrides must derive identities from verified installed content.

        Returns:
            JSON-compatible semantics, or None when not declared.
        """
        return None

    @abstractmethod
    def build(self) -> Any:
        """Build the mutable dataset runtime."""


class EvalAlgorithmDefinition(ComponentDefinition):
    """Semantic configuration that materializes an evaluation algorithm."""

    kind = "eval_algorithm"
    # None leaves context consumption unresolved for existing contributed definitions.
    context_inputs: ClassVar[EvalContextInputs | None] = None

    @abstractmethod
    def build(self, context: EvalBuildContext) -> Any:
        """Build the mutable evaluation runtime."""


class LoaderBackendDefinition(ComponentDefinition):
    """Semantic configuration that materializes a loader backend."""

    kind = "loader_backend"

    @abstractmethod
    def build(self) -> Any:
        """Build the loader backend runtime."""


PlaybackViewer = Literal["headless", "viser", "webrtc", "local"]


@dataclass(frozen=True, slots=True)
class EnvironmentBuildContext:
    """Execution-local settings for training, evaluation, or playback."""

    purpose: Literal["train", "eval", "play"]
    seed: int | None = None
    device: str = "cpu"
    worker_rank: int = 0
    num_envs: int = 1
    render_mode: Literal["rgb_array"] | None = None
    viewer: PlaybackViewer | None = None
    spectator_port: int | None = None
    scene_sampling: "task_sampling.SceneTaskSampling | None" = None

    def __post_init__(self) -> None:
        if self.purpose not in ("train", "eval", "play"):
            raise ValueError("environment purpose must be train, eval, or play")
        if self.num_envs < 1 or self.worker_rank < 0:
            raise ValueError("num_envs must be positive and worker_rank nonnegative")
        if self.viewer is not None and (
            self.purpose != "play" or self.viewer not in ("headless", "viser", "webrtc", "local")
        ):
            raise ValueError("An explicit playback viewer requires purpose='play' and a known mode")
        if self.spectator_port is not None and (
            self.purpose not in ("train", "eval")
            or type(self.spectator_port) is not int
            or not 1 <= self.spectator_port <= 64535
        ):
            raise ValueError("Viser requires training or evaluation and a port from 1 to 64535")
        if self.scene_sampling is not None and (
            self.purpose == "play" or self.spectator_port is not None
        ):
            raise ValueError("Scene task sampling requires training or evaluation without a viewer")


class EnvironmentDefinition(ComponentDefinition):
    """Portable environment configuration, never a live simulator or transport."""

    kind = "environment"

    def job_scope(self) -> AbstractContextManager[None]:
        """Return a resource-free whole-job scope unless a provider owns native lifetime."""
        return nullcontext()

    def rollout_scope(self) -> AbstractContextManager[None]:
        """Own collector-local resources without terminating the host worker on close.

        Returns:
            The provider's job scope unless the worker needs a distinct close policy.
        """
        return self.job_scope()

    def checkpoint_identity(self) -> dict:
        """Describe the environment configuration required for continuation.

        Returns:
            Portable component identity, without building execution resources.
        """
        from nexuml.core.serialization import lower_component

        return lower_component(self)

    @abstractmethod
    def describe(self) -> "InteractionContract":
        """Describe tensor I/O without hardware connections or retained resources."""

    def validate_training(
        self,
        training: "ReinforcementLearningSpec",
        *,
        device: str | None = None,
        evaluation: "PolicyEvaluationSpec | None" = None,
    ) -> None:
        """Optionally reject unsupported training settings before runtime allocation."""

    def validate_distributed_training(self, world_size: int) -> None:
        """Require explicit provider support for one simulator per learner rank.

        Raises:
            ValueError: If the provider has not opted in to rank-local DDP.
        """
        raise ValueError("This environment does not support rank-local DDP training")

    def validate_ray_train(self, *, collector_backend: str = "direct") -> None:
        """Optionally reject providers that cannot start on Ray Train's training thread."""

    def validate_training_spectator(self, *, ray_train: bool, collector_backend: str) -> None:
        """Require provider opt-in before opening a live training spectator.

        Raises:
            ValueError: If the provider cannot serve a read-only spectator.
        """
        raise ValueError("This environment does not support a live training spectator")

    def validate_evaluation_spectator(self) -> None:
        """Require provider opt-in for read-only evaluation viewing.

        Raises:
            ValueError: If the provider cannot serve a spectator.
        """
        raise ValueError("This environment does not support a live evaluation spectator")

    def validate_local_fit(self) -> None:
        """Require explicit provider support for bounded simulated online learning.

        Raises:
            ValueError: If the provider does not support interactive local fit.
        """
        raise ValueError("This environment does not support interactive local fit")

    def validate_local_task_sequence(self, tasks: tuple["EnvironmentDefinition", ...]) -> None:
        """Check whether the provider can open each task in one bounded job."""

    def describe_scene_tasks(self) -> "task_sampling.SceneTaskContract | None":
        """Return the choices admitted within an installed scene, if supported."""
        return None

    def validate_playback(self, viewer: PlaybackViewer) -> None:
        """Require provider opt-in before continuous policy interaction.

        Raises:
            ValueError: If the provider has not authorized simulated playback.
        """
        raise ValueError("This environment does not support simulated playback")

    @abstractmethod
    def build(self, context: EnvironmentBuildContext) -> "EnvironmentRuntime":
        """Materialize reset/step/close resources at the execution site."""


class BenchmarkEnvironmentDefinition(EnvironmentDefinition):
    """Evaluation-only environment whose upstream suite owns rollouts and scoring."""

    def evaluation_metric_keys(self) -> frozenset[str] | None:
        """Return the suite's metric keys when the provider declares them."""
        return None

    def build(self, context: EnvironmentBuildContext) -> "EnvironmentRuntime":
        """Reject ordinary training and scalar replay for an upstream suite.

        Raises:
            ValueError: An upstream suite must be run through policy evaluation.
        """
        raise ValueError("An upstream benchmark requires policy evaluation, not environment build")

    @abstractmethod
    def run_benchmark(
        self,
        policy: "CompiledPolicy",
        spec: "PolicyEvaluationSpec",
        *,
        spectator_port: int | None = None,
        artifact_sink: "Callable[[Path, str], None] | None" = None,
    ) -> tuple[dict[str, float], dict[str, Any]]:
        """Return the suite's metrics and report; deliver files before deleting staging."""


class ActionAdapterDefinition(ComponentDefinition):
    """Portable configuration for converting neural outputs into valid actions."""

    kind = "action_adapter"

    @abstractmethod
    def build(self, contract: "InteractionContract") -> "nn.Module":
        """Build the deployable action adapter, independent of any learner."""


class RLAlgorithmBuildContext(NamedTuple):
    """Learner inputs, deliberately excluding live interaction resources."""

    policy: "CompiledPolicy"
    contract: "InteractionContract"


class RLAlgorithmDefinition(ComponentDefinition):
    """Portable configuration for a checkpoint-visible reinforcement learner."""

    kind = "rl_algorithm"
    supports_bounded_local_fit: ClassVar[bool] = False
    requires_single_learner: ClassVar[bool] = False

    def validate_distributed_training(self, frames_per_batch: int, world_size: int) -> None:
        """Require an algorithm that preserves its update semantics under DDP.

        Raises:
            ValueError: If the algorithm has not opted in to rank-local DDP.
        """
        raise ValueError("This algorithm does not support rank-local DDP training")

    @abstractmethod
    def build(self, context: RLAlgorithmBuildContext) -> "nn.Module":
        """Build algorithm-owned checkpointable state, not an environment."""


class ExecutionBackendDefinition(ComponentDefinition):
    """Installation-owned placement settings and execution behavior."""

    kind = "execution_backend"
    label: ClassVar[str] = ""
    dependencies: ClassVar[tuple[str, ...]] = ()
    capabilities: ClassVar[dict[str, bool]] = {}
    presentation: ClassVar[dict[str, list[str]]] = {}

    def preflight(self, scenario: Any, **kwargs: Any) -> dict[str, Any]:
        """Validate a request without allocating workers.

        Returns:
            Backend-specific review information.

        Raises:
            ValueError: If requested resume or exports are unsupported.
        """
        operation = kwargs.get("operation", "train")
        if operation == "evaluate" and not self.capabilities.get("evaluation", False):
            raise ValueError("Evaluation is unsupported by the selected execution backend.")
        if operation == "export" and not self.capabilities.get("artifacts", False):
            raise ValueError("Checkpoint export is unsupported by the selected execution backend.")
        if kwargs.get("trainer_checkpoint") and not self.capabilities.get("resume", False):
            raise ValueError("Trainer checkpoint resume is local-only; the backend owns recovery.")
        if scenario.exports and not self.capabilities.get("artifacts", False):
            raise ValueError("Configured model exports are unsupported by the selected backend.")
        return {}

    def discover(self, **kwargs: Any) -> Any:
        """Return an explicit unknown snapshot when a library has no capacity probe."""
        from nexuml.execution.schemas import ResourceSnapshot

        return ResourceSnapshot(
            backend=self.component_name,
            source=self.component_name,
            diagnostics=["This backend does not expose resource discovery."],
        )

    def inspect(self, reference: Any) -> dict[str, Any]:
        """Refuse native observation that the backend has not implemented.

        Raises:
            NotImplementedError: When no native inspection is available.
        """
        raise NotImplementedError("Native reference inspection is unsupported by this backend.")

    def cancel(self, reference: Any) -> dict[str, Any]:
        """Refuse to confuse submitter termination with native cancellation.

        Raises:
            NotImplementedError: When native cancellation cannot be confirmed.
        """
        raise NotImplementedError("Native cancellation is unsupported by this backend.")

    @abstractmethod
    def run(self, scenario: Any, **kwargs: Any) -> Any:
        """Execute the canonical lifecycle and return its native result.

        Shared dispatch supplies ``review`` from preflight and caller-specific keyword
        options (including an optional observer). Definitions accept these via kwargs.
        """
