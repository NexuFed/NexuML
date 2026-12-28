"""Base pipeline layer definitions for NexuML."""

from __future__ import annotations

import logging
from enum import Enum
from typing import ClassVar, Literal, cast

import torch
from tensordict import TensorDict

from nexuml.core.storage import SharedStorage

logger = logging.getLogger("model." + __name__)

# Hooks
# https://lightning.ai/docs/pytorch/stable/common/hooks.html


class LightningMode(Enum):
    """Lightning trainer phase reported to pipeline layers."""

    NONE = "none"
    TRAINING = "training"
    VALIDATING = "validating"
    TESTING = "testing"
    PREDICTING = "predicting"


class PipelineLayer(torch.nn.Module):
    """Base class for all NexuML pipeline layers.

    Subclasses implement ``forward_tensor`` and optionally override lifecycle
    hooks (``on_fit_start``, ``on_fit_end``).  The base ``forward`` method
    routes each ``keys_in`` key through ``forward_tensor`` and writes results
    to the corresponding ``keys_out`` key in the output ``TensorDict``.
    """

    sample_immutable_buffers: ClassVar[tuple[str, ...]] = ()
    sample_mutable_buffers: ClassVar[dict[str, Literal["local", "returned"]]] = {}
    sample_evaluation_buffers: ClassVar[tuple[str, ...]] = ()
    # Positions used only for training reports, never consumed by inference.
    training_output_positions: ClassVar[tuple[int, ...]] = ()

    def declared_sample_buffers(self) -> dict[str, str]:
        """Return sample buffer roles, including runtime-only evaluation observer state.

        Returns:
            Buffer names relative to this layer and their roles.

        Raises:
            ValueError: If a declaration is invalid.
        """
        immutable = set(self.sample_immutable_buffers)
        mutable = self.sample_mutable_buffers
        buffers = dict(self.named_buffers())
        persistent = self.state_dict()
        if immutable & mutable.keys() or not (immutable | mutable.keys()) <= (
            buffers.keys() & persistent.keys()
        ):
            raise ValueError("Sample buffer declarations must name distinct persistent buffers")
        for name, role in mutable.items():
            buffer = buffers[name]
            if (
                role not in ("local", "returned")
                or buffer.requires_grad
                or (role == "returned" and not buffer.is_floating_point())
            ):
                raise ValueError("Invalid sample mutable buffer policy")
        evaluation = self.sample_evaluation_buffers
        if evaluation:
            unguarded_hooks = (
                "forward",
                "__call__",
                "_call_impl",
                "train",
                "check_update",
                "get_label",
                "on_validation_end",
                "on_test_end",
                "state_dict",
                "_save_to_state_dict",
                "_load_from_state_dict",
                *(
                    name
                    for name in dir(self)
                    if name.startswith(("on_fit_", "on_train_", "on_predict_"))
                ),
            )
            if (
                len(evaluation) != len(set(evaluation))
                or set(evaluation) != dict(self.named_buffers(recurse=False)).keys()
                or persistent
                or any(
                    buffer.requires_grad or buffer.layout != torch.strided or buffer.is_meta
                    for buffer in buffers.values()
                )
                or self.keys_out
                or self.shared_memory is not None
                or self.shared_inputs
                or self.shared_outputs
                or next(self.children(), None) is not None
                or next(self.parameters(), None) is not None
                or self._forward_hooks
                or self._forward_pre_hooks
                or self._backward_hooks
                or self._backward_pre_hooks
                or self._state_dict_hooks
                or self._state_dict_pre_hooks
                or self._load_state_dict_pre_hooks
                or self._load_state_dict_post_hooks
                or any(
                    name in vars(self)
                    or getattr(type(self), name, None) is not getattr(PipelineLayer, name, None)
                    for name in unguarded_hooks
                )
            ):
                raise ValueError(
                    "Sample evaluation buffers require an isolated evaluation observer"
                )
        return {
            **dict.fromkeys(immutable, "frozen_buffer"),
            **{name: f"{role}_buffer" for name, role in mutable.items()},
            **dict.fromkeys(evaluation, "evaluation_buffer"),
        }

    def __init__(
        self,
        input_sizes: dict[str, tuple],
        keys_in: list[str] | dict[str, str],
        keys_out: list[str],
        label_key: str | list[str] | None = None,
        label_in_x: bool = False,
        num_classes: int | None = None,
        output_sizes: dict[str, tuple] | None = None,
        shared_memory: SharedStorage | None = None,
        shared_outputs: list[str] | str | None = None,
        shared_inputs: list[str] | str | None = None,
        delay_epochs: int = 0,
        update_every_n_epochs: int = 1,
        **kwargs,
    ):
        super().__init__()

        self.keys_in = keys_in
        self.keys_out = keys_out
        self.label_key = label_key
        self.label_in_x = label_in_x
        self.num_classes = num_classes
        self.input_sizes = input_sizes
        self.output_sizes = output_sizes

        self.delay_epochs = delay_epochs
        self.update_every_n_epochs = update_every_n_epochs

        self.shared_memory = shared_memory
        self.shared_outputs = shared_outputs
        self.shared_inputs = shared_inputs

        self.epoch = 0
        self.fit_mode = False
        self.lightning_mode = LightningMode.NONE

    def merge_td(self, x: TensorDict | torch.Tensor) -> torch.Tensor:
        """Concatenate multiple keys_in tensors along the token (dim=1).

        Returns:
            Concatenated tensor from the TensorDict keys, or *x* unchanged
            when it is already a plain tensor.
        """
        keys = self.keys_in
        if isinstance(keys, dict):
            keys = list(keys.keys())
        if isinstance(x, TensorDict) and len(keys) > 1:
            return torch.cat([cast(torch.Tensor, x[k]) for k in keys], dim=1)
        elif isinstance(x, TensorDict):
            return cast(torch.Tensor, x[keys[0]])
        return x

    def check_update(self) -> bool:
        if self.epoch < self.delay_epochs:
            return False

        # Only update once after delay_epochs
        if self.update_every_n_epochs <= 0:
            return self.epoch == self.delay_epochs

        return (self.epoch - self.delay_epochs) % self.update_every_n_epochs == 0

    def get_label(
        self,
        x: TensorDict | torch.Tensor,
        y: TensorDict | None,
    ) -> torch.Tensor | None:
        if self.label_in_x:
            return x[self.label_key] if isinstance(x, TensorDict) else None  # ty: ignore[invalid-explicit-return]
        else:
            return None if y is None else y[self.label_key]  # ty: ignore[invalid-explicit-return]

    def forward(
        self,
        x: TensorDict | torch.Tensor,
        y: TensorDict | None = None,
    ) -> tuple[TensorDict | torch.Tensor, TensorDict | None]:
        evaluation_observer = bool(self.sample_evaluation_buffers)
        if evaluation_observer and self.lightning_mode not in (
            LightningMode.VALIDATING,
            LightningMode.TESTING,
        ):
            return x, y
        if not self.check_update():
            return x, y

        x_out = x

        keys_in = self.keys_in
        keys_out = self.keys_out
        if isinstance(keys_in, dict):
            keys_in_list: list[str] = list(keys_in.keys())
        else:
            keys_in_list = keys_in

        if not keys_out:
            keys_out = [None] * len(keys_in_list)

        for key_in, key_out in zip(keys_in_list, keys_out):
            x_mod = cast(torch.Tensor, x[key_in]) if isinstance(x, TensorDict) else x
            if evaluation_observer:
                # Do not let observers write through to other layers' outputs or labels.
                x_mod = x_mod.detach().clone()

            if self.label_key is not None:
                y_input = self.get_label(x, y)
                if evaluation_observer and y_input is not None:
                    y_input = y_input.detach().clone()
                x_mod = self.forward_tensor(x_mod, y_input)
            else:
                x_mod = self.forward_tensor(x_mod)

            if evaluation_observer or key_out is None:
                pass
            elif isinstance(x_out, TensorDict):
                x_out[key_out] = x_mod
            else:
                x_out = x_mod

        return x_out, y

    def forward_tensor(self, x: torch.Tensor, y: torch.Tensor | None = None) -> torch.Tensor:
        raise NotImplementedError

    def on_fit_start(self):
        self.fit_mode = True

    def on_fit_end(self):
        self.fit_mode = False

    def on_train_start(self):
        self.lightning_mode = LightningMode.TRAINING

    def on_train_epoch_end(self):
        self.epoch += 1

    def on_train_end(self):
        self.lightning_mode = LightningMode.NONE

    def on_validation_start(self):
        self.lightning_mode = LightningMode.VALIDATING

    def on_validation_end(self):
        self.lightning_mode = LightningMode.NONE

    def on_test_start(self):
        self.lightning_mode = LightningMode.TESTING

    def on_test_end(self):
        self.lightning_mode = LightningMode.NONE

    def on_predict_start(self):
        self.lightning_mode = LightningMode.PREDICTING

    def on_predict_end(self):
        self.lightning_mode = LightningMode.NONE
