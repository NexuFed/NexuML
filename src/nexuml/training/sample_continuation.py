"""Private numeric checkpoint primitives shared by bounded learners."""

from collections import Counter
import copy
from dataclasses import dataclass
import math
import random
from typing import Any

import numpy as np
import lightning as L
import torch

_FORMAT = "sample-state-v3"
_EPISODE_FORMAT = "episode-state-v1"
_EPOCH_POSITION_SCHEDULERS = (
    torch.optim.lr_scheduler.StepLR,
    torch.optim.lr_scheduler.MultiStepLR,
    torch.optim.lr_scheduler.ConstantLR,
)


@dataclass(frozen=True)
class NumericalCheckpoint:
    """Local-only numerical state, distinct from the assigned model."""

    profile: str
    contract_sha256: str
    implementation_sha256: str
    epochs: int
    steps: int
    state: dict[str, Any]
    tensors: dict[str, torch.Tensor]


SampleCheckpoint = NumericalCheckpoint


@dataclass
class SampleOptimizerHistory:
    """Caller-owned optimizer state independent of the assigned model and data seed."""

    state_dict: dict[str, Any] | None = None
    parameter_order: tuple[tuple[str, ...], ...] = ()
    optimizer_type: type[torch.optim.Optimizer] | None = None
    keep_scheduler: bool = False
    scheduler_epoch: int | None = None

    def restore(self, pipeline, optimizer):
        if self.state_dict is None:
            return
        if self.optimizer_type is not type(optimizer) or self.parameter_order != _parameter_order(
            pipeline, optimizer
        ):
            raise ValueError("Sample optimizer type or parameter order changed")
        _validate_optimizer_state(optimizer, self.state_dict, allow_empty=True)
        optimizer.load_state_dict(copy.deepcopy(self.state_dict))

    def capture(self, pipeline, optimizer, *, scheduler):
        state = optimizer.state_dict()
        slots = {
            index: {
                name: value.detach().to(device="cpu", copy=True)
                if isinstance(value, torch.Tensor)
                else copy.deepcopy(value)
                for name, value in values.items()
            }
            for index, values in state["state"].items()
        }
        self.state_dict = {"state": slots, "param_groups": copy.deepcopy(state["param_groups"])}
        self.parameter_order = _parameter_order(pipeline, optimizer)
        self.optimizer_type = type(optimizer)
        if self.keep_scheduler:
            self.scheduler_epoch = scheduler.last_epoch


def restore_epoch_scheduler(scheduler, epoch, *, optimizer_state=None):
    """Restore only the position of a supported installed epoch scheduler.

    Raises:
        ValueError: If the scheduler or saved position is incompatible.
    """
    if type(scheduler) not in _EPOCH_POSITION_SCHEDULERS:
        raise ValueError("This scheduler does not support epoch-position continuation")
    if epoch is None:
        if optimizer_state is not None:
            raise ValueError("Continued scheduler requires its epoch position")
        return
    if type(epoch) is not int or epoch < 0 or optimizer_state is None:
        raise ValueError("Invalid scheduler epoch position")
    groups = scheduler.optimizer.param_groups
    rates = [group["lr"] for group in optimizer_state["param_groups"]]
    state = scheduler.state_dict()
    if not {"last_epoch", "_step_count", "_last_lr"} <= state.keys():
        raise ValueError("Installed scheduler does not expose a compatible epoch position")
    if len(rates) != len(groups) or any(
        type(rate) not in (int, float) or not 0 <= rate < math.inf for rate in rates
    ):
        raise ValueError("Invalid scheduler learning rates")
    for group, rate in zip(groups, rates, strict=True):
        group["lr"] = rate
    state.update(last_epoch=epoch, _step_count=epoch + 1, _last_lr=rates)
    scheduler.load_state_dict(state)


def _pack(value: Any, tensors: dict[str, torch.Tensor]) -> Any:
    if isinstance(value, torch.Tensor):
        tensor = value.detach().to(device="cpu", copy=True).contiguous()
        if (tensor.is_floating_point() or tensor.is_complex()) and not torch.isfinite(tensor).all():
            raise ValueError("Nonfinite private numerical state")
        key = str(len(tensors))
        tensors[key] = tensor
        return ["tensor", key]
    if type(value) in (str, bool, int, type(None)) or (
        type(value) is float and math.isfinite(value)
    ):
        return value
    if isinstance(value, dict) and all(type(key) in (str, int) for key in value):
        tag = "counter" if isinstance(value, Counter) else "dict"
        return [tag, [[key, _pack(item, tensors)] for key, item in value.items()]]
    if type(value) in (list, tuple):
        return [type(value).__name__, [_pack(item, tensors) for item in value]]
    raise ValueError(f"Unsupported private numerical state value: {type(value).__name__}")


def _unpack(value: Any, tensors: dict[str, torch.Tensor]) -> Any:
    if type(value) in (str, bool, int, type(None)) or (
        type(value) is float and math.isfinite(value)
    ):
        return value
    tag, items = value
    if tag == "tensor":
        tensor = tensors.pop(items)
        if (
            type(tensor) is not torch.Tensor
            or tensor.device.type != "cpu"
            or (tensor.is_floating_point() or tensor.is_complex())
            and not torch.isfinite(tensor).all()
        ):
            raise ValueError("Invalid private numerical tensor")
        return tensor.clone()
    if tag in ("dict", "counter"):
        result = {key: _unpack(item, tensors) for key, item in items}
        if len(result) != len(items) or any(type(key) not in (str, int) for key in result):
            raise ValueError("Invalid private numerical state keys")
        return Counter(result) if tag == "counter" else result
    if tag in ("list", "tuple"):
        sequence = [_unpack(item, tensors) for item in items]
        return tuple(sequence) if tag == "tuple" else sequence
    raise ValueError("Invalid private numerical state type")


def _capture_rng(device):
    engine, keys, *position = np.random.get_state(legacy=True)
    if not isinstance(keys, np.ndarray):
        raise ValueError("Private continuation requires a NumPy MT19937 RNG state")
    return {
        "torch_rng": torch.random.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
        "python_rng": random.getstate(),
        "numpy_rng": (engine, torch.from_numpy(keys.astype(np.int64)), *position),
    }


def _restore_rng(state, device):
    torch.random.set_rng_state(state["torch_rng"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(state["cuda_rng"], device)
    random.setstate(state["python_rng"])
    engine, keys, *position = state["numpy_rng"]
    np.random.set_state((engine, keys.numpy().astype(np.uint32), *position))


def _parameter_order(module, optimizer):
    names = {id(value): name for name, value in module.named_parameters()}
    return tuple(
        tuple(names[id(value)] for value in group["params"]) for group in optimizer.param_groups
    )


def _validate_optimizer_state(optimizer, saved, *, allow_empty=False):
    slots = saved["state"]
    parameter_ids = set()
    requires_slots = []
    fresh_groups = optimizer.state_dict()["param_groups"]
    for group, snapshot, fresh in zip(
        optimizer.param_groups, saved["param_groups"], fresh_groups, strict=True
    ):
        if (
            any(type(key) is not int for key in snapshot["params"])
            or snapshot["params"] != fresh["params"]
        ):
            raise ValueError("Invalid private optimizer parameter IDs")
        adam = isinstance(optimizer, (torch.optim.Adam, torch.optim.AdamW))
        momentum = isinstance(optimizer, torch.optim.SGD) and group["momentum"] != 0
        requires_slots.append(adam or momentum)
        expected = {"exp_avg", "exp_avg_sq"} if adam else {"momentum_buffer"} if momentum else set()
        if adam and group["amsgrad"]:
            expected.add("max_exp_avg_sq")
        for key, parameter in zip(snapshot["params"], group["params"], strict=True):
            if key in parameter_ids or type(key) is not int:
                raise ValueError("Invalid private optimizer parameter IDs")
            parameter_ids.add(key)
            if key not in slots or not expected:
                continue
            slot = slots[key]
            if not expected <= slot.keys() or any(
                not isinstance(slot[name], torch.Tensor)
                or slot[name].shape != parameter.shape
                or slot[name].dtype != parameter.dtype
                for name in expected
            ):
                raise ValueError("Incomplete or incompatible private optimizer slot")
            if adam and (
                not isinstance(slot["step"], torch.Tensor)
                or slot["step"].ndim != 0
                or slot["step"].item() < 1
            ):
                raise ValueError("Invalid private Adam step")
    if slots.keys() - parameter_ids or (not allow_empty and all(requires_slots) and not slots):
        raise ValueError("Missing or unknown private optimizer slots")


class _DatasetContinuation(L.Callback):
    def __init__(self, previous, identity, *, profile=_FORMAT, local_parameters=()):
        self.previous = previous
        self.successor = None
        self.identity = identity
        self.profile = profile
        self.label = "sample" if profile == _FORMAT else "episode"
        self.local_parameters = local_parameters
        self.implementation = None
        self.local_buffers = ()
        if previous is not None and (
            type(previous) is not SampleCheckpoint
            or previous.profile != profile
            or previous.contract_sha256 != identity
            or type(previous.epochs) is not int
            or type(previous.steps) is not int
            or not 0 <= previous.epochs <= previous.steps
            or previous.steps == 0
        ):
            raise ValueError(f"Incompatible private {self.label} checkpoint profile or progress")

    def bind_implementation(self, fingerprint, local_buffers):
        if self.previous is not None and self.previous.implementation_sha256 != fingerprint:
            raise ValueError(f"Private {self.label} learner implementation changed")
        self.implementation = fingerprint
        self.local_buffers = local_buffers

    def on_fit_start(self, trainer, pl_module):
        (config,) = trainer.lr_scheduler_configs
        if type(config.scheduler) not in _EPOCH_POSITION_SCHEDULERS:
            raise ValueError(
                f"Private {self.label} checkpoints require StepLR, MultiStepLR or ConstantLR"
            )
        if self.previous is None:
            return
        (optimizer,) = trainer.optimizers
        device = trainer.strategy.root_device
        tensors = dict(self.previous.tensors)
        try:
            state = {key: _unpack(value, tensors) for key, value in self.previous.state.items()}
            if tensors or state["parameter_order"] != _parameter_order(
                pl_module.pipeline, optimizer
            ):
                raise ValueError("Private sample tensors or parameter order differ")
            if tuple(sorted(state["optimizer"]["state"])) != state["optimizer_slot_ids"]:
                raise ValueError("Private sample optimizer slot inventory differs")
            _validate_optimizer_state(optimizer, state["optimizer"])
            installed = config.scheduler.state_dict()
            saved = state["scheduler"]
            if installed.keys() != saved.keys():
                raise ValueError("Private scheduler fields differ from the installed scheduler")
            progress = {name: saved[name] for name in ("last_epoch", "_step_count", "_last_lr")}
            epoch, steps = progress["last_epoch"], progress["_step_count"]
            rates = [group["lr"] for group in state["optimizer"]["param_groups"]]
            if (
                type(epoch) is not int
                or epoch < installed["last_epoch"]
                or type(steps) is not int
                or steps - epoch != installed["_step_count"] - installed["last_epoch"]
                or progress["_last_lr"] != rates
                or any(type(rate) not in (int, float) or not 0 <= rate < math.inf for rate in rates)
            ):
                raise ValueError("Invalid private scheduler progress")
            if any(
                saved[name] != value for name, value in installed.items() if name not in progress
            ):
                raise ValueError("Private scheduler settings differ from the installed scheduler")
            local = state.get("local_buffers", {})
            if set(local) != set(self.local_buffers):
                raise ValueError("Private sample buffer inventory differs")
            buffers = dict(pl_module.pipeline.named_buffers())
            for name, tensor in local.items():
                target = buffers[name]
                if tensor.shape != target.shape or tensor.dtype != target.dtype:
                    raise ValueError("Incompatible private sample buffer")
                target.copy_(tensor)
            private = state.get("local_parameters", {})
            if set(private) != set(self.local_parameters):
                raise ValueError("Private trainable parameter inventory differs")
            parameters = dict(pl_module.pipeline.named_parameters())
            with torch.no_grad():
                for name, tensor in private.items():
                    target = parameters[name]
                    if (
                        tensor.shape != target.shape
                        or tensor.dtype != target.dtype
                        or not torch.isfinite(tensor).all()
                    ):
                        raise ValueError("Incompatible private trainable parameter")
                    target.copy_(tensor)
            optimizer.load_state_dict(state["optimizer"])
            config.scheduler.load_state_dict({**installed, **progress})
            _restore_rng(state, device)
            trainer.datamodule.train_generator.set_state(state["sampler_rng"])
        except (AttributeError, KeyError, ValueError, TypeError, RuntimeError) as error:
            raise ValueError(f"Invalid private {self.label} numerical state") from error

    def on_train_end(self, trainer, pl_module):
        (optimizer,) = trainer.optimizers
        (config,) = trainer.lr_scheduler_configs
        state = {
            "optimizer": optimizer.state_dict(),
            "optimizer_slot_ids": tuple(sorted(optimizer.state_dict()["state"])),
            "parameter_order": _parameter_order(pl_module.pipeline, optimizer),
            "scheduler": config.scheduler.state_dict(),
            "sampler_rng": trainer.datamodule.train_generator.get_state(),
            **_capture_rng(trainer.strategy.root_device),
        }
        if self.local_buffers:
            buffers = dict(pl_module.pipeline.named_buffers())
            state["local_buffers"] = {name: buffers[name] for name in self.local_buffers}
        if self.local_parameters:
            parameters = dict(pl_module.pipeline.named_parameters())
            state["local_parameters"] = {name: parameters[name] for name in self.local_parameters}
        tensors: dict[str, torch.Tensor] = {}
        assert self.implementation is not None
        self.successor = SampleCheckpoint(
            profile=self.profile,
            contract_sha256=self.identity,
            implementation_sha256=self.implementation,
            epochs=(self.previous.epochs if self.previous else 0) + trainer.current_epoch,
            steps=(self.previous.steps if self.previous else 0) + trainer.global_step,
            state={key: _pack(value, tensors) for key, value in state.items()},
            tensors=tensors,
        )
