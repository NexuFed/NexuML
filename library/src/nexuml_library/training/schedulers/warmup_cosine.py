"""Learning-rate schedulers for NexuML library scenarios."""

from __future__ import annotations

import math

import torch


class WarmupCosineLR(torch.optim.lr_scheduler.LRScheduler):
    """Linear warmup followed by cosine decay to an absolute LR floor.

    Args:
        optimizer: Optimizer whose parameter groups will be scheduled.
        warmup_epochs: Number of initial epochs spent linearly increasing from
            ``min_lr`` to ``base_lr``. Use ``0`` to disable warmup.
        max_epochs: Total scheduler horizon. At ``epoch == max_epochs`` the LR is
            ``min_lr``.
        warmup_steps: Warmup optimizer updates, instead of ``warmup_epochs``.
        max_steps: Total optimizer-update horizon, instead of ``max_epochs``.
        min_lr: Absolute minimum learning rate, not a multiplier.
        last_epoch: Last scheduler epoch, forwarded to PyTorch's scheduler base.
    """

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        warmup_epochs: int | None = None,
        max_epochs: int | None = None,
        min_lr: float | None = None,
        last_epoch: int = -1,
        *,
        warmup_steps: int | None = None,
        max_steps: int | None = None,
    ) -> None:
        if min_lr is None:
            raise ValueError("min_lr is required")
        epochs = warmup_epochs is not None or max_epochs is not None
        steps = warmup_steps is not None or max_steps is not None
        if epochs == steps:
            raise ValueError("Provide either epoch or step horizons, not both")
        if steps:
            if warmup_steps is None or max_steps is None:
                raise ValueError("Both warmup_steps and max_steps are required")
            warmup_epochs, max_epochs = warmup_steps, max_steps
        elif warmup_epochs is None or max_epochs is None:
            raise ValueError("Both warmup_epochs and max_epochs are required")
        unit = "steps" if steps else "epochs"
        self._nexuml_scheduler_interval = "step" if steps else "epoch"
        if type(warmup_epochs) is not int or type(max_epochs) is not int:
            raise ValueError(f"warmup_{unit} and max_{unit} must be integers")
        if max_epochs <= 0:
            raise ValueError(f"max_{unit} must be greater than 0")
        if warmup_epochs < 0:
            raise ValueError(f"warmup_{unit} must be greater than or equal to 0")
        if warmup_epochs >= max_epochs:
            raise ValueError(f"warmup_{unit} must be less than max_{unit}")
        if not math.isfinite(min_lr) or min_lr < 0:
            raise ValueError("min_lr must be finite and greater than or equal to 0")

        base_lrs = [group["lr"] for group in optimizer.param_groups]
        too_low = [base_lr for base_lr in base_lrs if min_lr > base_lr]
        if too_low:
            raise ValueError("min_lr must not exceed any optimizer base learning rate")

        self.warmup_epochs = warmup_epochs
        self.max_epochs = max_epochs
        self.min_lr = min_lr
        super().__init__(optimizer, last_epoch)

    def get_lr(self) -> list[float | torch.Tensor]:
        """Return scheduled learning rates for the current epoch."""
        epoch = max(self.last_epoch, 0)
        return [self._lr_for_epoch(float(base_lr), epoch) for base_lr in self.base_lrs]

    def _lr_for_epoch(self, base_lr: float, epoch: int) -> float:
        if self.warmup_epochs > 0 and epoch < self.warmup_epochs:
            warmup_progress = float(epoch) / float(self.warmup_epochs)
            return self.min_lr + (base_lr - self.min_lr) * warmup_progress

        decay_epochs = self.max_epochs - self.warmup_epochs
        decay_epoch = min(max(epoch - self.warmup_epochs, 0), decay_epochs)
        cosine = 0.5 * (1.0 + math.cos(math.pi * decay_epoch / decay_epochs))
        return self.min_lr + (base_lr - self.min_lr) * cosine
