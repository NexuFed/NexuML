"""Private numerical state at a completed interactive fit boundary."""

from contextlib import contextmanager
from dataclasses import dataclass

import lightning as L

from nexuml.training.sample_continuation import (
    NumericalCheckpoint,
    _capture_rng,
    _pack,
    _parameter_order,
    _restore_rng,
    _unpack,
)

_FORMAT = "interactive-state-v1"


@contextmanager
def preserve_learner_rng(device):
    """Keep environment construction and explicitly seeded resets out of learner RNG."""
    state = _capture_rng(device)
    try:
        yield
    finally:
        _restore_rng(state, device)


@dataclass(frozen=True)
class InteractiveContinuation:
    """Select private state carried across fits; fresh collection is always required."""

    critic: bool = True
    critic_optimizer: bool = True
    actor_optimizer: bool = False
    schedulers: bool = True

    def __post_init__(self):
        if any(
            type(value) is not bool
            for value in (self.critic, self.critic_optimizer, self.actor_optimizer, self.schedulers)
        ):
            raise ValueError("Interactive continuation selections must be booleans")


class _InteractiveCheckpoint(L.Callback):
    def __init__(self, selection, previous):
        self.selection = selection
        self.previous = previous
        self.successor = None
        self._resume_rng = None

    def bind(self, module, contract, implementation):
        roles = getattr(module.algorithm, "continuation_roles", None)
        if roles is None:
            raise ValueError(
                "The installed learner does not support private interactive checkpoints"
            )
        self.critic, self.optimizer_roles = roles()
        if self.selection.critic:
            actor = {id(t) for t in (*module.policy.parameters(), *module.policy.buffers())}
            if actor.intersection(
                id(t) for t in (*self.critic.parameters(), *self.critic.buffers())
            ):
                raise ValueError("Private critic state overlaps the assigned actor")
        self.contract = contract
        self.implementation = implementation
        previous = self.previous
        if previous is not None and (
            previous.profile != _FORMAT
            or previous.contract_sha256 != contract
            or previous.implementation_sha256 != implementation
            or type(previous.steps) is not int
            or previous.steps < 1
            or previous.epochs != 0
        ):
            raise ValueError("Incompatible private interactive checkpoint")

    def on_fit_start(self, trainer, pl_module):
        optimizers = dict(zip(self.optimizer_roles, trainer.optimizers, strict=True))
        self.optimizers = {
            role: optimizer
            for role, optimizer in optimizers.items()
            if getattr(self.selection, f"{role}_optimizer")
        }
        self.schedulers = {}
        if self.selection.schedulers:
            roles = {id(optimizer): role for role, optimizer in optimizers.items()}
            for config in trainer.lr_scheduler_configs:
                scheduler = config.scheduler
                self.schedulers[roles[id(scheduler.optimizer)]] = scheduler
        self.order = {
            role: _parameter_order(pl_module, optimizer) for role, optimizer in optimizers.items()
        }
        self.progress = dict.fromkeys(("frames", "batches", "updates"), 0)
        if self.previous is None:
            return

        tensors = dict(self.previous.tensors)
        try:
            state = {key: _unpack(value, tensors) for key, value in self.previous.state.items()}
            if (
                tensors
                or state["parameter_order"] != self.order
                or state["optimizers"].keys() != self.optimizers.keys()
                or state["optimizer_slot_ids"].keys() != self.optimizers.keys()
                or state["schedulers"].keys() != self.schedulers.keys()
                or state["progress"].keys() != self.progress.keys()
                or any(type(n) is not int or n < 1 for n in state["progress"].values())
            ):
                raise ValueError("Private roles, parameter order or progress differ")
            if self.selection.critic:
                self.critic.load_state_dict(state["critic"], strict=True)
            for role, optimizer in self.optimizers.items():
                fresh_lrs = [group["lr"] for group in optimizer.param_groups]
                saved = state["optimizers"][role]
                if tuple(sorted(saved["state"])) != state["optimizer_slot_ids"][role]:
                    raise ValueError("Private interactive optimizer slot inventory differs")
                pl_module.algorithm.validate_continuation_optimizer(optimizer, saved)
                optimizer.load_state_dict(saved)
                if role not in self.schedulers:
                    for group, lr in zip(optimizer.param_groups, fresh_lrs, strict=True):
                        group["lr"] = lr
            for role, scheduler in self.schedulers.items():
                saved, lrs = state["schedulers"][role]
                if not scheduler.state_dict().keys() <= saved.keys():
                    raise ValueError("Incomplete private scheduler state")
                scheduler.load_state_dict(saved)
                for group, lr in zip(scheduler.optimizer.param_groups, lrs, strict=True):
                    group["lr"] = lr
            device = trainer.strategy.root_device
            _restore_rng(state, device)
            self._resume_rng = _capture_rng(device)
            self.progress = state["progress"]
        except (AttributeError, IndexError, KeyError, ValueError, TypeError, RuntimeError) as error:
            raise ValueError("Invalid private interactive numerical state") from error

    def on_train_start(self, trainer, pl_module):
        if self._resume_rng is not None:
            # Collector and loader setup can draw RNG before the first rollout.
            _restore_rng(self._resume_rng, trainer.strategy.root_device)
            self._resume_rng = None

    def on_train_end(self, trainer, pl_module):
        optimizers = {role: opt.state_dict() for role, opt in self.optimizers.items()}
        state = {
            "parameter_order": self.order,
            "optimizers": optimizers,
            "optimizer_slot_ids": {
                role: tuple(sorted(snapshot["state"])) for role, snapshot in optimizers.items()
            },
            "schedulers": {
                role: (
                    scheduler.state_dict(),
                    [group["lr"] for group in scheduler.optimizer.param_groups],
                )
                for role, scheduler in self.schedulers.items()
            },
            "progress": {
                "frames": self.progress["frames"] + int(pl_module.frames),
                "batches": self.progress["batches"] + int(pl_module.batches),
                "updates": self.progress["updates"] + int(pl_module.algorithm.updates),
            },
            **_capture_rng(trainer.strategy.root_device),
        }
        if self.selection.critic:
            state["critic"] = dict(self.critic.state_dict())
        tensors = {}
        self.successor = NumericalCheckpoint(
            profile=_FORMAT,
            contract_sha256=self.contract,
            implementation_sha256=self.implementation,
            epochs=0,
            steps=(self.previous.steps if self.previous else 0) + trainer.global_step,
            state={key: _pack(value, tensors) for key, value in state.items()},
            tensors=tensors,
        )
