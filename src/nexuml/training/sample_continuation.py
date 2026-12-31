"""Private numeric checkpoint primitives shared by bounded learners."""

from collections import Counter
from dataclasses import dataclass
import math
import random
import re
from typing import Any

import numpy as np
import lightning as L
import torch

from nexuml.core.base_layer import PipelineLayer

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


def _validate_optimizer_state(optimizer, saved):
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
    if slots.keys() - parameter_ids or (all(requires_slots) and not slots):
        raise ValueError("Missing or unknown private optimizer slots")


class _DatasetContinuation(L.Callback):
    def __init__(
        self, previous, identity, *, profile=_FORMAT, local_parameters=(), optimizer_policy=None
    ):
        self.previous = previous
        self.successor = None
        self.identity = identity
        self.profile = profile
        self.label = "sample" if profile == _FORMAT else "episode"
        self.local_parameters = local_parameters
        self.optimizer_policy = optimizer_policy
        self.implementation = None
        self.local_buffers = ()
        self.initial_window = 0
        self._assignment_id = None
        self._binding_id = None
        self._exact_steps = False
        self._assignment_start = previous.steps if type(previous) is SampleCheckpoint else 0
        self._saved_cursor = None
        self._batches = None
        self._completed_epochs = 0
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

    @property
    def keeps_scheduler(self):
        return self.optimizer_policy == "persistent_with_scheduler"

    def restore_optimizer(self, pipeline, optimizer, state):
        if state["parameter_order"] != _parameter_order(pipeline, optimizer):
            raise ValueError("Private optimizer parameter order differs")
        saved = state["optimizer"]
        if tuple(sorted(saved["state"])) != state["optimizer_slot_ids"]:
            raise ValueError("Private optimizer slot inventory differs")
        _validate_optimizer_state(optimizer, saved)
        optimizer.load_state_dict(saved)

    def optimizer_state(self, pipeline, optimizer):
        if self.previous is None:
            return None
        tensors = dict(self.previous.tensors)
        state = {key: _unpack(value, tensors) for key, value in self.previous.state.items()}
        if tensors or state.keys() != {
            "optimizer",
            "optimizer_slot_ids",
            "parameter_order",
            "scheduler_epoch",
        }:
            raise ValueError("Invalid private optimizer-only checkpoint")
        self.restore_optimizer(pipeline, optimizer, state)
        return state

    def restore_scheduler(self, scheduler, state):
        if not self.keeps_scheduler:
            return
        if type(scheduler) not in _EPOCH_POSITION_SCHEDULERS:
            raise ValueError("This scheduler does not support epoch-position continuation")
        if state is not None:
            epoch = state["scheduler_epoch"]
            if type(epoch) is not int or not 0 <= epoch <= self.previous.steps:
                raise ValueError("Invalid private scheduler epoch")
            rates = [group["lr"] for group in state["optimizer"]["param_groups"]]
            for group, rate in zip(scheduler.optimizer.param_groups, rates, strict=True):
                group["lr"] = rate
            scheduler.load_state_dict(
                {
                    **scheduler.state_dict(),
                    "last_epoch": epoch,
                    "_step_count": epoch + 1,
                    "_last_lr": rates,
                }
            )

    def bind_assignment(self, assignment_id, *, binding_id, exact_steps):
        self._assignment_id = assignment_id
        self._binding_id = binding_id
        self._exact_steps = exact_steps

    @property
    def resumed_assignment(self) -> bool:
        """Whether the bound training sampler restored its previous cursor."""
        return self._batches is not None and self._saved_cursor is not None

    def bind_batch_sampler(self, batches):
        if not batches.batches:
            raise ValueError("Private continuation requires at least one training batch")
        if self._saved_cursor is not None:
            geometry, position, rng = self._saved_cursor
            if geometry != batches.geometry:
                raise ValueError("Private training cursor does not match the bound loader")
            batches.generator.set_state(rng)
            batches.position = position
            self.initial_window = position * batches.batch_size
        capacity = self._epoch_limit * batches.batches - batches.position
        if self._exact_steps and self._epoch_limit >= 0 and self._step_limit > capacity:
            raise ValueError("Epoch limit cannot cover the required exact optimizer steps")
        if self._bounded_epoch_hooks and (
            self.initial_window
            or (
                self._step_limit > 0
                and (self._epoch_limit < 0 or self._step_limit < capacity)
                and self._step_limit % batches.batches
            )
        ):
            raise ValueError("Private continuation with epoch-end hooks requires whole epochs")
        self._batches = batches

    def on_fit_start(self, trainer, pl_module):
        if self.optimizer_policy:
            return
        (config,) = trainer.lr_scheduler_configs
        supported = _EPOCH_POSITION_SCHEDULERS
        if self.profile == _EPISODE_FORMAT and config.interval == "step":
            supported += (torch.optim.lr_scheduler.LinearLR,)
        if type(config.scheduler) not in supported:
            raise ValueError(f"Private {self.label} checkpoints require a supported scheduler")
        if (
            self._assignment_id is None
            or trainer.world_size != 1
            or trainer.accumulate_grad_batches != 1
            or trainer.reload_dataloaders_every_n_epochs
            or type(trainer.limit_train_batches) is not float
            or trainer.limit_train_batches != 1.0
            or trainer.overfit_batches
            or not pl_module.automatic_optimization
            or config.interval not in ("epoch", "step")
            or config.frequency != 1
            or any(
                getattr(type(layer), hook, None) not in (None, getattr(PipelineLayer, hook))
                for _, _, layer in pl_module.pipeline.iter_layers()
                for hook in ("on_fit_start", "on_fit_end")
            )
        ):
            raise ValueError(
                "Private continuation requires one ordinary deterministic dataset loop"
            )
        self._epoch_limit = trainer.max_epochs
        self._step_limit = trainer.max_steps
        self._bounded_epoch_hooks = any(
            getattr(type(layer), "on_train_epoch_end", PipelineLayer.on_train_epoch_end)
            is not PipelineLayer.on_train_epoch_end
            for _, _, layer in pl_module.pipeline.iter_layers()
        )
        trainer.datamodule._dataset_continuation = self
        if self.previous is None:
            return
        (optimizer,) = trainer.optimizers
        device = trainer.strategy.root_device
        tensors = dict(self.previous.tensors)
        try:
            state = {key: _unpack(value, tensors) for key, value in self.previous.state.items()}
            assignment, binding, geometry, start, position = state["batch_cursor"]
            rows, batch_size, sampler = geometry
            if (
                any(
                    type(key) is not str or re.fullmatch(r"[0-9a-f]{64}", key) is None
                    for key in (assignment, binding)
                )
                or type(rows) is not int
                or rows <= 0
                or type(batch_size) is not int
                or batch_size <= 0
                or sampler not in ("SequentialSampler", "RandomSampler")
                or type(start) is not int
                or not 0 <= start < self.previous.steps
                or type(position) is not int
            ):
                raise ValueError("Invalid private training cursor")
            epoch_batches = (rows + batch_size - 1) // batch_size
            completed, expected = divmod(self.previous.steps - start, epoch_batches)
            if position != expected or not completed <= self.previous.epochs <= completed + start:
                raise ValueError("Invalid private training cursor progress")
            torch.Generator().set_state(state["sampler_rng"])
            if assignment == self._assignment_id:
                if binding != self._binding_id:
                    raise ValueError("Private training cursor source or schedule changed")
                self._saved_cursor = (geometry, position, state["sampler_rng"])
                self._assignment_start = start
            if tensors:
                raise ValueError("Private sample tensors differ")
            installed = config.scheduler.state_dict()
            saved = state["scheduler"]
            if installed.keys() != saved.keys():
                raise ValueError("Private scheduler fields differ from the installed scheduler")
            progress = {name: saved[name] for name in ("last_epoch", "_step_count", "_last_lr")}
            position, calls = progress["last_epoch"], progress["_step_count"]
            ticks = self.previous.steps if config.interval == "step" else self.previous.epochs
            rates = [group["lr"] for group in state["optimizer"]["param_groups"]]
            if (
                type(position) is not int
                or position != installed["last_epoch"] + ticks
                or type(calls) is not int
                or calls - position != installed["_step_count"] - installed["last_epoch"]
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
            self.restore_optimizer(pl_module.pipeline, optimizer, state)
            config.scheduler.load_state_dict({**installed, **progress})
            _restore_rng(state, device)
        except (AttributeError, KeyError, ValueError, TypeError, RuntimeError) as error:
            raise ValueError(f"Invalid private {self.label} numerical state") from error

    def on_train_start(self, trainer, pl_module):
        if self.optimizer_policy:
            return
        if self._batches is None:
            raise ValueError("Private continuation requires the bound Torch training loader")
        if self.initial_window:
            # The fetcher recognizes the short first epoch; later epochs keep their full limit.
            trainer.fit_loop.max_batches = self._batches.batches

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if self.optimizer_policy:
            return
        batches = self._batches
        assert batches is not None
        batches.position += 1
        if batches.position == batches.batches:
            batches.position = 0
            self._completed_epochs += 1

    def on_train_end(self, trainer, pl_module):
        (optimizer,) = trainer.optimizers
        (config,) = trainer.lr_scheduler_configs
        saved = optimizer.state_dict()
        state = {
            "optimizer": saved,
            "optimizer_slot_ids": tuple(sorted(saved["state"])),
            "parameter_order": _parameter_order(pl_module.pipeline, optimizer),
        }
        if self.optimizer_policy:
            state["scheduler_epoch"] = config.scheduler.last_epoch if self.keeps_scheduler else None
            self._capture(trainer, state)
            return
        batches = self._batches
        assert batches is not None
        consumed = self._completed_epochs * batches.batches + batches.position
        if trainer.global_step != consumed - self.initial_window // batches.batch_size:
            raise ValueError("Private continuation requires one optimizer step per consumed batch")
        state.update(
            {
                "scheduler": config.scheduler.state_dict(),
                "batch_cursor": (
                    self._assignment_id,
                    self._binding_id,
                    batches.geometry,
                    self._assignment_start,
                    batches.position,
                ),
                "sampler_rng": batches.epoch_rng
                if batches.position
                else batches.generator.get_state(),
                **_capture_rng(trainer.strategy.root_device),
            }
        )
        if self.local_buffers:
            buffers = dict(pl_module.pipeline.named_buffers())
            state["local_buffers"] = {name: buffers[name] for name in self.local_buffers}
        if self.local_parameters:
            parameters = dict(pl_module.pipeline.named_parameters())
            state["local_parameters"] = {name: parameters[name] for name in self.local_parameters}
        self._capture(trainer, state)

    def _capture(self, trainer, state):
        tensors: dict[str, torch.Tensor] = {}
        assert self.implementation is not None
        self.successor = SampleCheckpoint(
            profile=self.profile,
            contract_sha256=self.identity,
            implementation_sha256=self.implementation,
            epochs=(self.previous.epochs if self.previous else 0) + self._completed_epochs,
            steps=(self.previous.steps if self.previous else 0) + trainer.global_step,
            state={key: _pack(value, tensors) for key, value in state.items()},
            tensors=tensors,
        )
