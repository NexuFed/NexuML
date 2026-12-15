"""Private fit-boundary state for ordered CPU Adam and AdamW with StepLR."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

import lightning as L
import numpy as np
import torch


_PROFILES = {
    torch.optim.Adam: "ordered-cpu-adam-steplr-v2",
    torch.optim.AdamW: "ordered-cpu-adamw-steplr-v2",
}
_SLOTS = ("step", "exp_avg", "exp_avg_sq")


@dataclass(frozen=True)
class SampleCheckpoint:
    """Local-only numeric state; no shared parameters or executable recipe."""

    profile: str
    contract_sha256: str
    implementation_sha256: str
    epochs: int
    steps: int
    learning_rate: float
    tensors: dict[str, torch.Tensor]
    python_rng: tuple
    numpy_rng: tuple


def _validate_profile(recipe, budget, device):
    loader = recipe.data.loader
    training = recipe.training
    optimizer_type = training.optimizer.resolve()
    if (
        device != "cpu"
        or set(budget) != {"epochs"}
        or loader.shuffle_train
        or loader.num_workers
        or loader.weighted_sampling
        or optimizer_type not in _PROFILES
        or training.scheduler.resolve() is not torch.optim.lr_scheduler.StepLR
        or training.scheduler.warmup is not None
        or set(training.optimizer.kwargs) - {"lr", "betas", "eps", "weight_decay"}
        or set(training.scheduler.kwargs) - {"step_size", "gamma"}
    ):
        raise ValueError(
            "Private continuation requires whole ordered CPU Adam or AdamW epochs with StepLR"
        )
    return _PROFILES[optimizer_type]


class _SampleContinuation(L.Callback):
    def __init__(self, previous, identity, profile):
        self.previous: SampleCheckpoint | None = previous
        self.successor: SampleCheckpoint | None = None
        self.identity = identity
        self.profile = profile
        self.implementation = None
        checkpoint = self.previous
        if checkpoint is not None and (
            type(checkpoint) is not SampleCheckpoint
            or checkpoint.profile != profile
            or checkpoint.contract_sha256 != identity
            or type(checkpoint.epochs) is not int
            or type(checkpoint.steps) is not int
            or not 1 <= checkpoint.epochs <= checkpoint.steps < 2**24
            or type(checkpoint.learning_rate) is not float
            or not math.isfinite(checkpoint.learning_rate)
            or checkpoint.learning_rate < 0
        ):
            raise ValueError("Incompatible private sample checkpoint profile or progress")

    def bind_implementation(self, fingerprint):
        if self.previous is not None and self.previous.implementation_sha256 != fingerprint:
            raise ValueError("Private sample learner implementation changed")
        self.implementation = fingerprint

    def _installed(self, trainer, module):
        (optimizer,) = trainer.optimizers
        (scheduler_config,) = trainer.lr_scheduler_configs
        scheduler = scheduler_config.scheduler
        if (
            _PROFILES.get(type(optimizer)) != self.profile
            or type(scheduler) is not torch.optim.lr_scheduler.StepLR
            or scheduler_config.interval != "epoch"
            or len(optimizer.param_groups) != 1
        ):
            raise ValueError("Installed optimizer or scheduler differs from the private profile")
        trainable = {
            name: parameter
            for name, parameter in module.pipeline.named_parameters()
            if parameter.requires_grad
        }
        if {id(value) for value in optimizer.param_groups[0]["params"]} != {
            id(value) for value in trainable.values()
        } or any(t.dtype != torch.float32 or t.device.type != "cpu" for t in trainable.values()):
            raise ValueError("Private continuation requires the exact CPU float32 parameter scope")
        return optimizer, scheduler, trainable

    def on_train_start(self, trainer, pl_module):
        optimizer, scheduler, parameters = self._installed(trainer, pl_module)
        checkpoint = self.previous
        if checkpoint is None:
            return
        expected = {f"adam/{name}/{slot}" for name in parameters for slot in _SLOTS} | {
            "rng/torch",
            "rng/numpy",
        }
        if checkpoint.tensors.keys() != expected:
            raise ValueError(
                "Private sample checkpoint tensor roles differ from the installed profile"
            )
        for name, parameter in parameters.items():
            state = {}
            for slot in _SLOTS:
                tensor = checkpoint.tensors[f"adam/{name}/{slot}"]
                shape = () if slot == "step" else tuple(parameter.shape)
                if (
                    type(tensor) is not torch.Tensor
                    or tensor.device.type != "cpu"
                    or tensor.dtype != torch.float32
                    or tuple(tensor.shape) != shape
                    or not torch.isfinite(tensor).all()
                    or slot == "step"
                    and tensor.item() != checkpoint.steps
                    or slot == "exp_avg_sq"
                    and torch.any(tensor < 0)
                ):
                    raise ValueError("Invalid private Adam parameter state")
                state[slot] = tensor.clone()
            optimizer.state[parameter] = state
        config = scheduler.state_dict()
        config.update(
            last_epoch=checkpoint.epochs,
            _step_count=checkpoint.epochs + 1,
            _last_lr=[checkpoint.learning_rate],
        )
        scheduler.load_state_dict(config)
        optimizer.param_groups[0]["lr"] = checkpoint.learning_rate
        try:
            torch.random.set_rng_state(checkpoint.tensors["rng/torch"])
            random.setstate(checkpoint.python_rng)
            numpy_rng = checkpoint.tensors["rng/numpy"]
            position, buffered, gaussian = checkpoint.numpy_rng
            if (
                numpy_rng.dtype != torch.int64
                or numpy_rng.shape != (624,)
                or torch.any((numpy_rng < 0) | (numpy_rng > 2**32 - 1))
                or type(position) is not int
                or not 0 <= position <= 624
                or type(buffered) is not int
                or buffered not in (0, 1)
                or not math.isfinite(gaussian)
            ):
                raise ValueError("invalid NumPy RNG keys")
            np.random.set_state(
                ("MT19937", numpy_rng.numpy().astype(np.uint32), *checkpoint.numpy_rng)
            )
        except (ValueError, TypeError, RuntimeError) as error:
            raise ValueError("Invalid private sample RNG state") from error

    def on_train_end(self, trainer, pl_module):
        optimizer, scheduler, parameters = self._installed(trainer, pl_module)
        start = self.previous.steps if self.previous else 0
        steps = start + trainer.global_step
        epochs = scheduler.last_epoch
        if epochs != (self.previous.epochs if self.previous else 0) + trainer.current_epoch:
            raise ValueError("Private scheduler did not finish its authorized epoch boundary")
        if not 0 < steps < 2**24:
            raise ValueError("Private Adam step count exceeds exact FP32 accounting")
        tensors = {}
        for name, parameter in parameters.items():
            state = optimizer.state[parameter]
            if (
                set(state) != set(_SLOTS)
                or state["step"].item() != steps
                or any(not torch.isfinite(tensor).all() for tensor in state.values())
            ):
                raise ValueError("Cannot continue incomplete or nonfinite Adam state")
            for slot, tensor in state.items():
                tensors[f"adam/{name}/{slot}"] = tensor.detach().cpu().contiguous().clone()
        engine, keys, *numpy_rng = np.random.get_state()
        assert engine == "MT19937" and isinstance(keys, np.ndarray)
        tensors["rng/torch"] = torch.random.get_rng_state()
        tensors["rng/numpy"] = torch.tensor(keys.astype(np.int64))
        rate = float(optimizer.param_groups[0]["lr"])
        if not math.isfinite(rate) or rate < 0:
            raise ValueError("Cannot continue a nonfinite learning rate")
        assert self.implementation is not None
        self.successor = SampleCheckpoint(
            profile=self.profile,
            contract_sha256=self.identity,
            implementation_sha256=self.implementation,
            epochs=epochs,
            steps=steps,
            learning_rate=rate,
            tensors=tensors,
            python_rng=random.getstate(),
            numpy_rng=tuple(numpy_rng),
        )
