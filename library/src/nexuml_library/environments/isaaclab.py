"""Portable native task declarations; simulation exists only inside an owned job."""

from contextlib import AbstractContextManager
from typing import TYPE_CHECKING, ClassVar

import torch
from pydantic import Field, FiniteFloat, model_validator

from nexuml.core.components import EnvironmentBuildContext, EnvironmentDefinition, PlaybackViewer
from nexuml.core.discovery import environment
from nexuml.core.types import (
    FactorySpec,
    InteractionContract,
    PolicyEvaluationSpec,
    ReinforcementLearningSpec,
)
from nexuml.interaction.task_sampling import SceneTaskContract
from .isaaclab_config import (
    IsaacBindings,
    IsaacTaskConfigSpec,
    ViserSpec,
    WebRTCSpec,
    isaac_task_config,
)

if TYPE_CHECKING:
    from nexuml.interaction.runtime import EnvironmentRuntime


@environment("IsaacLabEnvironment", version="2")
class IsaacLabEnvironment(EnvironmentDefinition):
    """Trusted registered task plus explicit portable configuration and I/O meaning."""

    task: str = Field(min_length=1, pattern=r"\S")
    # Source-checkout admission guard; not part of portable recipe parameters.
    revision: ClassVar[str] = "70ab24fec3eabf51222817db0cdb5a4e7133bd7e"
    physics: str | None = "isaacsim_physx"
    presets: tuple[str, ...] = ()
    task_config: IsaacTaskConfigSpec | None = None
    scene_tasks: SceneTaskContract | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    contract: InteractionContract
    bindings: IsaacBindings
    replay_view: (
        tuple[
            tuple[FiniteFloat, FiniteFloat, FiniteFloat],
            tuple[FiniteFloat, FiniteFloat, FiniteFloat],
        ]
        | None
    ) = Field(default=None, exclude_if=lambda value: value is None)
    viewer: ViserSpec | None = None
    webrtc: WebRTCSpec | None = Field(default=None, exclude_if=lambda value: value is None)
    arena_factory: FactorySpec | None = Field(default=None, exclude_if=lambda value: value is None)

    @model_validator(mode="before")
    @classmethod
    def _restore_legacy_revision(cls, data):
        if not isinstance(data, dict) or "revision" not in data:
            return data
        if data["revision"] != cls.revision:
            raise ValueError("Isaac Lab revision in the saved config is not the qualified revision")
        return {key: value for key, value in data.items() if key != "revision"}

    @model_validator(mode="after")
    def _validate_profile(self):
        if (tasks := self.scene_tasks) is not None:
            field = self.contract.observations.get(tasks.observation)
            if (
                self.task_config is None
                or self.arena_factory is not None
                or self.contract.groups
                or (
                    self.bindings.scene_task_observation is None
                    and (
                        self.bindings.processing != "processed"
                        or field is None
                        or field.dtype != "float32"
                        or len(field.shape) != 1
                        or tasks.offset + len(tasks.choices) > field.shape[0]
                    )
                )
            ):
                raise ValueError(
                    "Scene tasks require an installed manager config and one-hot vector"
                )
        if self.arena_factory is not None and (
            ":" in self.task
            or self.physics != "isaacsim_physx"
            or self.presets
            or self.task_config is not None
            or self.viewer is not None
            or self.contract.groups
            or any(field.modality != "vector" for field in self.contract.observations.values())
        ):
            raise ValueError(
                "Arena composition requires a distinct task, explicit state contract/bindings, "
                "and headless PhysX without native preset or task config overrides"
            )
        selections = (*self.presets, *((self.physics,) if self.physics is not None else ()))
        if any(
            not item or not item.replace("_", "").replace("-", "").isalnum() for item in selections
        ):
            raise ValueError(
                "Native physics/presets must be named selections, not override strings"
            )
        if len(set(self.presets)) != len(self.presets):
            raise ValueError("Native presets must be unique and ordered")
        bindings = self.bindings
        if not bindings.groups and any(not path for path in bindings.observations.values()):
            raise ValueError("Single-agent native observation paths must be nonempty")
        if self.contract.num_envs != 1:
            raise ValueError("Environment count belongs to the collector, not the task contract")
        if self.contract.control_period_s is None:
            raise ValueError("Native tasks require an explicit control period")
        if self.contract.groups:
            if tuple(bindings.groups) != tuple(self.contract.groups):
                raise ValueError("Native group bindings must match ordered contract groups")
            if self.contract.critic_observations or bindings.critic_observations:
                raise ValueError(
                    "Privileged critic state has no qualified pre-reset final-state source"
                )
            for name, group in self.contract.groups.items():
                binding = bindings.groups[name]
                if set(binding.observations) != set(group.observations):
                    raise ValueError("Native group observation bindings must match the contract")
                if set(group.actions) != {binding.action}:
                    raise ValueError("Native groups require one explicitly bound action")
                if binding.critic_observations or binding.processing != "processed":
                    raise ValueError("Native grouped raw/privileged processing is unsupported")
            if bindings.processing != "processed":
                raise ValueError("Native grouped raw processing is unsupported")
            return self
        if bindings.groups:
            raise ValueError("Grouped native bindings require a grouped contract")
        if set(bindings.observations) != set(self.contract.observations):
            raise ValueError("Native observation bindings must exactly match the contract")
        if bindings.critic_observations.keys() != self.contract.critic_observations.keys() or any(
            not path for path in bindings.critic_observations.values()
        ):
            raise ValueError("Native critic observation bindings must exactly match the contract")
        if set(self.contract.actions) != {bindings.action}:
            raise ValueError("Native single-agent tasks require one explicitly bound action")
        if bindings.direct_controls is not None:
            physical = self.contract.actions[bindings.action].physical
            if physical is None or physical.control_mode is None:
                raise ValueError(
                    "Procedural direct controls require a typed physical action contract"
                )
        return self

    def checkpoint_identity(self) -> dict:
        """Retain native task meaning while permitting display-only viewer changes.

        Returns:
            Task-defining declaration with spectator settings excluded.

        Raises:
            ValueError: If a declared native task source is unavailable.
        """
        identity = super().checkpoint_identity()
        # Older checkpoints saved this same native source guard as a recipe field.
        identity["params"]["revision"] = self.revision
        identity["params"].pop("viewer", None)
        identity["params"].pop("replay_view", None)
        identity["params"].pop("webrtc", None)
        from hashlib import file_digest
        from importlib.util import find_spec
        from pathlib import Path

        modules = set()
        if ":" in self.task:
            modules.add(self.task.partition(":")[0])
        for factory in (
            self.task_config,
            self.arena_factory,
            self.bindings.action_mapping,
            self.bindings.direct_controls,
            self.bindings.verify_group_controls,
        ):
            if factory is not None:
                modules.add(factory.factory.partition(":")[0])
        for module in sorted(modules):
            spec = find_spec(module)
            if spec is None or spec.origin is None or not Path(spec.origin).is_file():
                raise ValueError(f"Cannot establish checkpoint source identity for {module!r}")
            with Path(spec.origin).open("rb") as stream:
                identity.setdefault("task_sources", {})[module] = file_digest(
                    stream, "sha256"
                ).hexdigest()
        return identity

    def describe(self) -> InteractionContract:
        return self.contract

    def describe_scene_tasks(self) -> SceneTaskContract | None:
        return self.scene_tasks

    def validate_local_fit(self) -> None:
        """Allow local simulation learning without viewer access.

        Raises:
            ValueError: If a viewer has been configured for this recipe.
        """
        if self.viewer is not None:
            raise ValueError("Interactive local fit requires headless simulation")

    def validate_training(
        self,
        training: ReinforcementLearningSpec,
        *,
        device: str | None = None,
        evaluation: PolicyEvaluationSpec | None = None,
    ) -> None:
        collector = training.collector
        ray_gpu = (
            collector.backend == "ray" and collector.ray is not None and collector.ray.num_gpus == 1
        )
        native_process = (
            collector.backend == "process"
            and self.physics == "newton_mjwarp"
            and self.arena_factory is None
            and not self.describe().groups
            and collector.policy_sync_interval_batches == 1
        )
        if not ray_gpu and (
            (collector.backend != "direct" and not native_process)
            or not collector.sync
            or collector.num_collectors != 1
        ):
            raise ValueError(
                "Isaac Lab requires one synchronous direct collector or a supported worker "
                "(single-agent Newton/MJWarp process or GPU Ray); use sync=True, num_collectors=1 "
                "for rank-local collection"
            )
        learner_index = training.single_gpu_index(training.devices)
        if training.strategy not in ("auto", "ddp"):
            raise ValueError("Isaac Lab requires training.strategy='auto' or 'ddp'")
        if ray_gpu:
            if training.accelerator not in ("cpu", "cuda", "gpu"):
                raise ValueError("Isaac Lab Ray collection requires explicit CPU/CUDA learning")
            requested_device = "cpu" if training.accelerator == "cpu" else "cuda"
            if device is not None and torch.device(device).type != requested_device:
                raise ValueError(
                    "Resolved Isaac Ray learner differs from its configured accelerator"
                )
            contract = self.describe()
            if self.viewer is not None and (
                self.viewer.purposes != ("train",)
                or self.viewer.train_rank is None
                or self.viewer.train_rank >= collector.num_collectors
            ):
                raise ValueError("Ray Isaac Viser requires an explicit in-range train_rank")
            if (
                self.physics not in ("isaacsim_physx", "newton_mjwarp")
                or self.arena_factory is not None
                or contract.groups
                or any(field.modality != "vector" for field in contract.observations.values())
            ):
                raise ValueError(
                    "Isaac Lab Ray collection requires single-agent state "
                    "with PhysX or Newton/MJWarp"
                )
        else:
            self._validate_direct_devices(training, device, learner_index)
            if training.frames_per_batch % (
                collector.num_envs_per_collector * collector.num_collectors
            ):
                raise ValueError(
                    "Isaac Lab frames_per_batch must be divisible by environments per collector"
                )
        if (
            evaluation is not None
            and evaluation.episodes
            and not (
                (evaluation.process is not None and evaluation.process.device.startswith("cuda:"))
                or (evaluation.ray is not None and evaluation.ray.num_gpus == 1)
            )
        ):
            raise ValueError(
                "Isaac Lab does not support automatic fit evaluation in-process. "
                "Select an independent GPU evaluator or use fresh-process replay: "
                "nexuml evaluate <policy-package> --device cuda:0 "
                "--override policy_evaluation.episodes=3"
            )

    def validate_distributed_training(self, world_size: int) -> None:
        if self.arena_factory is not None or self.describe().groups:
            raise ValueError("Isaac rank-local DDP does not yet support Arena or grouped tasks")
        if (
            self.viewer is not None
            and "train" in self.viewer.purposes
            and (self.viewer.train_rank is None or self.viewer.train_rank >= world_size)
        ):
            raise ValueError("Distributed Isaac Viser requires an explicit in-range train_rank")

    def validate_ray_train(self, *, collector_backend: str = "direct") -> None:
        if self.physics not in ("newton_mjwarp", "newton_vbd", "ovphysx") or self.arena_factory:
            raise ValueError(
                "Ray Train invokes training off the main thread. Select an explicit Kit-less "
                "Isaac configuration or use torchrun for Kit PhysX/Arena."
            )
        if self.viewer and "train" in self.viewer.purposes and collector_backend != "process":
            raise ValueError("Ray Train Viser requires one synchronous process collector per rank")

    def validate_training_spectator(self, *, ray_train: bool, collector_backend: str) -> None:
        if self.arena_factory is not None:
            raise ValueError("Isaac Arena does not support a training spectator")
        if ray_train and collector_backend != "process":
            raise ValueError("Ray Train Viser requires one synchronous process collector per rank")

    def validate_evaluation_spectator(self) -> None:
        if self.arena_factory is not None:
            raise ValueError("Isaac Arena composition does not support a live evaluation spectator")

    def _validate_direct_devices(
        self, training: ReinforcementLearningSpec, device: str | None, learner_index: int | None
    ) -> None:
        collector = training.collector
        configured_devices = {
            "collector.env_device": collector.env_device,
            "collector.storing_device": collector.storing_device,
        }
        if collector.policy_device != "auto":
            configured_devices["collector.policy_device"] = collector.policy_device
        if device is not None:
            configured_devices["learner device"] = device
        indices = set() if learner_index is None else {learner_index}
        for name, value in configured_devices.items():
            try:
                parsed = torch.device(value)
            except (RuntimeError, TypeError) as error:
                raise ValueError(
                    f"Isaac Lab requires a CUDA device for {name}, got {value!r}"
                ) from error
            if parsed.type != "cuda":
                raise ValueError(f"Isaac Lab requires a CUDA device for {name}, got {value!r}")
            indices.add(parsed.index if parsed.index is not None else 0)
        if (
            learner_index is not None
            and device is not None
            and torch.device(device) != torch.device("cuda", learner_index)
        ):
            raise ValueError("Resolved learner must use the selected CUDA device index")
        if len(indices) == 1:
            return
        if learner_index is None:
            raise ValueError(
                "Isaac split placement requires an explicit learner CUDA device index "
                "(training.devices='N,')"
            )
        if (
            self.physics not in ("isaacsim_physx", "newton_mjwarp")
            or collector.backend != "direct"
            or self.arena_factory is not None
            or self.describe().groups
        ):
            raise ValueError(
                "Isaac split placement requires direct single-agent PhysX or Newton/MJWarp"
            )
        if collector.policy_sync_interval_batches != 1:
            raise ValueError("Isaac split placement requires policy publication after every batch")
        if str(training.precision) != "32-true":
            raise ValueError("Isaac split placement requires training.precision='32-true'")

    def validate_playback(self, viewer: PlaybackViewer) -> None:
        """Validate playback mode without opening a native application.

        Raises:
            ValueError: If the selected viewer is unqualified or not opted in.
        """
        if viewer == "viser":
            if self.viewer is None or "play" not in self.viewer.purposes:
                raise ValueError(
                    "Viser playback requires an explicit ViserSpec with purpose 'play'"
                )
        elif viewer in ("local", "webrtc"):
            if viewer == "webrtc" and self.webrtc is None:
                raise ValueError("Isaac webrtc playback requires explicit private network settings")
            contract = self.describe()
            if (
                self.physics != "isaacsim_physx"
                or self.arena_factory is not None
                or contract.groups
                or any(field.modality != "vector" for field in contract.observations.values())
            ):
                raise ValueError(f"Isaac {viewer} playback requires single-agent PhysX state")
        elif viewer != "headless":
            raise ValueError(f"Isaac {viewer} playback is not qualified")

    def validate_local_task_sequence(self, tasks: tuple[EnvironmentDefinition, ...]) -> None:
        """Require one task for this job; the native app cannot restart between batches.

        Raises:
            ValueError: If collecting the sequence would require another native environment.
        """
        if len(tasks) != 1 or tasks[0] != self:
            raise ValueError("Isaac direct collection requires one task per native job scope")

    def build(self, context: EnvironmentBuildContext) -> "EnvironmentRuntime":
        if self.arena_factory is not None and context.render_mode is not None:
            raise ValueError("Arena composition supports headless state execution only")
        if context.purpose == "play":
            self.validate_playback(context.viewer or "headless")
            if context.render_mode is not None and (
                context.viewer not in (None, "headless")
                or self.physics != "isaacsim_physx"
                or context.num_envs != 1
            ):
                raise ValueError("Isaac playback recording requires headless N=1 Kit PhysX")
        from nexuml_library.environments._isaaclab_runtime import _IsaacLabRuntime

        return _IsaacLabRuntime(self, context)

    def job_scope(self) -> AbstractContextManager[None]:
        """Own native lifetime through checkpoint/export and logger finalization.

        Returns:
            Lazy whole-job scope; entering it alone allocates no simulator.
        """
        from nexuml_library.environments._isaaclab_runtime import isaaclab_process

        return isaaclab_process(self)

    def rollout_scope(self) -> AbstractContextManager[None]:
        """Keep the worker alive to report the outcome after native teardown.

        Returns:
            A native scope whose close returns to the worker.
        """
        from nexuml_library.environments._isaaclab_runtime import isaaclab_process

        return isaaclab_process(self, returning_close=True)


__all__ = [
    "IsaacLabEnvironment",
    "IsaacTaskConfigSpec",
    "IsaacBindings",
    "ViserSpec",
    "isaac_task_config",
]
