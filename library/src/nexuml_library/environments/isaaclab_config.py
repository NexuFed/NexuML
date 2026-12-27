"""Portable native-task customization and private spectator declarations."""

import inspect
from collections.abc import Callable, Mapping
from importlib import import_module
from typing import Annotated, Literal, NamedTuple, Self

from pydantic import ConfigDict, Field, StrictInt, field_validator, model_validator

from nexuml.core.factory import factory_target
from nexuml.core.types import FactorySpec, SpecModel


def _validate_signature(fn: object, kwargs: Mapping[str, object]) -> None:
    if (
        not inspect.isfunction(fn)
        or inspect.iscoroutinefunction(fn)
        or inspect.isgeneratorfunction(fn)
        or inspect.isasyncgenfunction(fn)
    ):
        raise TypeError("Isaac task configuration requires a synchronous function")
    signature = inspect.signature(fn, eval_str=False)
    parameters = list(signature.parameters.values())
    if not parameters or parameters[0].kind not in (
        inspect.Parameter.POSITIONAL_ONLY,
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
    ):
        raise TypeError("Isaac task configuration requires a first positional config argument")
    if signature.return_annotation is inspect.Signature.empty:
        raise TypeError("Isaac task configuration requires a return annotation")
    for index, parameter in enumerate(parameters):
        if index and parameter.kind not in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        ):
            raise TypeError("Isaac task configuration requires declared named arguments")
        if parameter.annotation is inspect.Parameter.empty:
            raise TypeError(
                f"Isaac task configuration argument {parameter.name!r} needs an annotation"
            )
    signature.bind(object(), **kwargs)


class IsaacTaskConfigSpec(FactorySpec):
    """Trusted importable function applied to an execution-local native config.

    Restoration validates portable data only. Function resolution and execution
    belong to the native job, not YAML loading or discovery.
    """

    model_config = ConfigDict(frozen=True, validate_default=True, allow_inf_nan=False)

    @field_validator("args")
    @classmethod
    def _require_empty_args(cls, value: list[object]) -> list[object]:
        if value:
            raise ValueError(
                "Isaac task configuration accepts only named kwargs; args must be empty"
            )
        return value

    @classmethod
    def from_factory(cls, factory: object, *args: object, **kwargs: object) -> Self:
        """Capture a typed top-level function and JSON-safe named arguments.

        Returns:
            Portable customization specification.
        """
        spec = super().from_factory(factory, *args, **kwargs)
        _validate_signature(factory, spec.kwargs)
        return spec

    def build(self, *runtime_args: object, **runtime_kwargs: object) -> object:
        """Apply customization, retaining the input when the function returns None.

        Returns:
            Mutated input config or the function's replacement config.

        Raises:
            TypeError: If execution does not supply exactly one configuration.
        """
        plan = runtime_kwargs.pop("scene_task_plan", None)
        if len(runtime_args) == 1 and not runtime_kwargs:
            cfg = runtime_args[0]
        elif not runtime_args and set(runtime_kwargs) == {"cfg"}:
            cfg = runtime_kwargs["cfg"]
        else:
            raise TypeError("Isaac task customization requires exactly one config")
        fn = self.resolve()
        factory_target(fn, label=type(self).__name__)
        kwargs = self.kwargs if plan is None else {**self.kwargs, "scene_task_plan": plan}
        _validate_signature(fn, kwargs)
        result = fn(cfg, **kwargs)
        return cfg if result is None else result


def isaac_task_config(fn: Callable[..., object], **kwargs: object) -> IsaacTaskConfigSpec:
    """Capture trusted native-config customization without serializing native objects.

    Returns:
        Portable customization specification.
    """
    return IsaacTaskConfigSpec.from_factory(fn, **kwargs)


class IsaacPlaybackOptions(NamedTuple):
    """Trusted native task options applied on an explicit full simulation reset."""

    choices: Mapping[str, tuple[str, ...]]
    configure_reset: Callable[[object, str, str], None]


class IsaacBindings(SpecModel):
    """Map declared observation fields to literal native observation mapping keys.

    Source paths index mappings only; an empty group path selects the whole agent
    tensor. Components are never evaluated as configuration overrides. The action
    names the declared local action field. ``manager_action_term`` can name the
    expected native term. For procedural controls, ``direct_controls`` returns
    the live action description; ``verify_group_controls`` checks each agent.
    """

    model_config = ConfigDict(frozen=True, validate_default=True, allow_inf_nan=False)

    observations: dict[
        Annotated[str, Field(min_length=1)],
        tuple[Annotated[str, Field(min_length=1)], ...],
    ] = Field(default_factory=dict)
    groups: dict[str, "IsaacBindings"] = Field(
        default_factory=dict, exclude_if=lambda value: not value
    )
    critic_observations: dict[str, tuple[Annotated[str, Field(min_length=1)], ...]] = Field(
        default_factory=dict, exclude_if=lambda value: not value
    )
    scene_task_observation: tuple[Annotated[str, Field(min_length=1)], ...] | None = Field(
        default=None, min_length=1, exclude_if=lambda value: value is None
    )
    action: str = Field(default="action", min_length=1)
    manager_action_term: str | None = Field(
        default=None, min_length=1, exclude_if=lambda value: value is None
    )
    direct_controls: FactorySpec | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    action_mapping: FactorySpec | None = Field(default=None, exclude_if=lambda value: value is None)
    verify_group_controls: FactorySpec | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    playback_options: FactorySpec | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    processing: Literal["raw", "processed"] = Field(
        default="processed", exclude_if=lambda value: value == "processed"
    )

    @model_validator(mode="after")
    def _validate_groups(self):
        if self.groups:
            if self.scene_task_observation or any(
                group.scene_task_observation for group in self.groups.values()
            ):
                raise ValueError("Scene task observation requires single-agent bindings")
            if self.observations or any(group.groups for group in self.groups.values()):
                raise ValueError("Grouped native bindings require one flat binding per group")
            if self.playback_options or any(
                group.playback_options for group in self.groups.values()
            ):
                raise ValueError("Native task reset options require single-agent playback")
            if (
                self.direct_controls
                or self.action_mapping
                or any(
                    group.direct_controls or group.action_mapping for group in self.groups.values()
                )
            ):
                raise ValueError(
                    "Procedural control verification requires a single-agent direct task"
                )
        elif self.verify_group_controls:
            raise ValueError("Group control verification belongs to the grouped root binding")
        elif not self.observations:
            raise ValueError("Native bindings require observations or groups")
        if self.manager_action_term and (self.groups or self.direct_controls):
            raise ValueError("A manager action term requires single-agent manager bindings")
        if self.action_mapping and (self.direct_controls or self.manager_action_term):
            raise ValueError("A native mapping verifier owns all bound action terms")
        if any(group.manager_action_term for group in self.groups.values()):
            raise ValueError("A grouped binding cannot select a manager action term")
        return self

    def verify_action_mapping(self, native, field) -> bool:
        """Check custom native controls before any policy action.

        Returns:
            Whether the custom verifier checked the bound action.

        Raises:
            ValueError: If the runtime cannot confirm the declared mapping.
        """
        if self.action_mapping is None and field.mapping_id is None:
            return False
        if (
            self.action_mapping is None
            or field.mapping_id is None
            or self.action_mapping.build(native) != field.mapping_id
        ):
            raise ValueError("Native action mapping differs from the declared contract")
        return True

    def verify_affine_controls(self, native, field) -> bool:
        """Check the same declared Isaac manager controls in replay and Arena.

        Returns:
            Whether the action field declares a physical mapping to check.

        Raises:
            ValueError: If the instantiated action term differs from the contract.
        """
        physical = field.physical
        if physical is None:
            return False

        import torch

        manager = getattr(native, "action_manager", None)
        name = self.manager_action_term
        if name is not None and (manager is None or tuple(manager.active_terms) != (name,)):
            raise ValueError("Native Isaac action terms differ from the declared binding")
        if manager is None or len(manager.active_terms) != 1:
            raise ValueError("Declared physical controls require a verifiable native action term")
        term = manager.get_term(manager.active_terms[0])
        descriptor = term.IO_descriptor
        mdp = import_module("isaaclab.envs.mdp")
        position = isinstance(term.cfg, mdp.JointPositionActionCfg)
        if not (
            (physical.control_mode == "effort" and isinstance(term.cfg, mdp.JointEffortActionCfg))
            or (
                physical.control_mode == "absolute_position"
                and position
                and not term.cfg.use_default_offset
            )
            or (
                physical.control_mode == "relative_position"
                and position
                and term.cfg.use_default_offset
            )
        ):
            raise ValueError("Native physical control mode differs from the declared contract")
        implementation = (
            mdp.JointEffortAction if physical.control_mode == "effort" else mdp.JointPositionAction
        )
        configured = term.cfg.class_type
        if isinstance(configured, str):
            configured = import_module("isaaclab.utils.string").string_to_callable(configured)
        if type(term) is not implementation or configured is not implementation:
            raise ValueError(
                "Native Isaac action implementation/control mode differs from the policy"
            )
        scale, offset = torch.as_tensor(descriptor.scale), torch.as_tensor(descriptor.offset)
        if (
            tuple(descriptor.joint_names) != physical.joints
            or not torch.allclose(scale, scale.new_tensor(physical.scale), rtol=0, atol=1e-6)
            or not torch.allclose(
                offset, offset.new_tensor(physical.offset or (0.0,)), rtol=0, atol=1e-6
            )
            or term.cfg.clip is not None
        ):
            raise ValueError("Native joint order/scale/offset/clipping differs from the policy")
        return True


class WebRTCSpec(SpecModel):
    """Explicit native streaming endpoint on an operator-approved private network."""

    advertise_address: str
    private_network: Literal[True]

    @field_validator("advertise_address")
    @classmethod
    def _validate_address(cls, value: str) -> str:
        from ipaddress import IPv4Address, IPv4Network

        address = IPv4Address(value)
        if not any(
            address in IPv4Network(network)
            for network in (
                "127.0.0.0/8",
                "10.0.0.0/8",
                "172.16.0.0/12",
                "192.168.0.0/16",
                "100.64.0.0/10",
            )
        ):
            raise ValueError("Isaac WebRTC requires a private or loopback IPv4 address")
        return str(address)


class ViserSpec(SpecModel):
    """Inert loopback-only spectator settings, never a simulator control surface."""

    model_config = ConfigDict(frozen=True, validate_default=True, allow_inf_nan=False)

    purposes: tuple[Literal["train", "eval", "play"], ...] = Field(default=("train",), min_length=1)
    train_rank: Annotated[StrictInt, Field(ge=0)] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    bind_address: Literal["127.0.0.1", "localhost"] = "127.0.0.1"
    # Native Viser can retry up to 1000 consecutive ports after a bind failure.
    port: Annotated[StrictInt, Field(ge=1, le=64535)] = 8080
    eye: tuple[float, float, float] = (4.0, -4.0, 3.0)
    lookat: tuple[float, float, float] = (0.0, 0.0, 0.0)
    camera_env_index: Annotated[StrictInt, Field(ge=0)] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    visible_env_indices: tuple[Annotated[StrictInt, Field(ge=0)], ...] | None = None
    max_visible_envs: Annotated[StrictInt, Field(gt=0)] | None = None
    enable_markers: bool = True
    enable_live_plots: bool = True
    live_plots_update_interval: Annotated[StrictInt, Field(gt=0)] = 5
    playback_controls: bool = Field(default=False, exclude_if=lambda value: not value)

    @model_validator(mode="after")
    def _require_playback_purpose(self):
        if self.train_rank is not None and "train" not in self.purposes:
            raise ValueError("Viser train_rank requires an explicit 'train' purpose")
        if self.playback_controls and "play" not in self.purposes:
            raise ValueError("Viser playback controls require an explicit 'play' purpose")
        return self

    @field_validator("purposes", "visible_env_indices")
    @classmethod
    def _require_unique(cls, value: tuple | None) -> tuple | None:
        if value is not None and len(value) != len(set(value)):
            raise ValueError("purposes and visible_env_indices must contain distinct values")
        return value
