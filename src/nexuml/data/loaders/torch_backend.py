"""Native PyTorch DataLoader backend."""

from __future__ import annotations

from functools import partial
from itertools import islice
from typing import TYPE_CHECKING

import torch
from lightning.pytorch.utilities.seed import isolate_rng
from tensordict import TensorDict

if TYPE_CHECKING:
    from tensordict.base import CompatibleType
    from tensordict.utils import NestedKey
from torch.utils.data import (
    BatchSampler,
    DataLoader,
    IterableDataset,
    RandomSampler,
    SequentialSampler,
    WeightedRandomSampler,
)

from nexuml.core.types import TrainingSpec


def _collate_tensordict(batch):
    """Collate ``(TensorDict, TensorDict | None)`` pairs into batches.

    Returns:
        Tuple of batched feature and label ``TensorDict``.

    Raises:
        ValueError: If rows mix incompatible supervision fields.
    """
    xs, ys = zip(*batch)
    targets = set(ys[0].keys()) if ys[0] is not None else None
    if any((set(y.keys()) if y is not None else None) != targets for y in ys[1:]):
        raise ValueError(
            "Batch rows must have the same target keys; use explicit validity masks "
            "for missing supervision"
        )
    x_td: dict[NestedKey, CompatibleType] = {
        key: torch.stack([x[key] for x in xs]) for key in xs[0].keys()
    }
    x_out = TensorDict(x_td, batch_size=[len(xs)])

    if ys[0] is not None:
        y_td: dict[NestedKey, CompatibleType] = {
            key: torch.stack([y[key] for y in ys]) for key in ys[0].keys()
        }
        y_out = TensorDict(y_td, batch_size=[len(ys)])
    else:
        y_out = None

    return x_out, y_out


class _ResumableDataLoader(DataLoader):
    """Recreate a seeded epoch and replay only the batches the trainer consumed."""

    def __init__(self, *args, epoch, **kwargs):
        generator = torch.Generator()
        super().__init__(*args, generator=generator, **kwargs)
        self._epoch_generator = generator
        self._seed = torch.initial_seed()
        self._epoch = epoch
        self._consumed = 0
        if isinstance(self.sampler, WeightedRandomSampler):
            self.sampler.generator = generator

    def state_dict(self):
        return {
            "seed": self._seed,
            "epoch": self._epoch,
            "nexuml_consumed_batches": self._consumed,
            "batches": len(self),
        }

    def load_state_dict(self, state_dict):
        if state_dict["batches"] != len(self):
            raise ValueError("Cannot resume after the number of training batches changed")
        self._seed = state_dict["seed"]
        self._epoch = state_dict["epoch"]
        self._consumed = state_dict["nexuml_consumed_batches"]

    def __iter__(self):
        self._epoch_generator.manual_seed((self._seed + self._epoch) % 2**64)
        iterator = super().__iter__()
        if self._consumed:
            # Replaying also restores assignment and random draws in prefetched workers.
            with isolate_rng(include_cuda=False):
                for _ in islice(iterator, self._consumed):
                    pass
        batches = len(self)
        for batch in iterator:
            self._consumed += 1
            if self._consumed == batches:
                self._epoch += 1
                self._consumed = 0
            yield batch


class _CursorBatches(BatchSampler):
    """Replay the sampler's indices from the epoch start without reading skipped rows."""

    def __init__(self, sampler, batch_size, generator):
        super().__init__(sampler, batch_size, drop_last=False)
        self.generator = generator
        self.geometry = (len(sampler), batch_size, type(sampler).__name__)
        self.batches = super().__len__()
        self.position = 0
        self.remaining = self.batches
        self.epoch_rng = None

    def __len__(self):
        return self.remaining

    def __iter__(self):
        self.remaining = self.batches - self.position
        # Save before DataLoader draws its base seed from this same generator.
        self.epoch_rng = self.generator.get_state()
        return islice(super().__iter__(), self.position, None)


class TorchLoaderBackend:
    """Native PyTorch dataloader backend."""

    def create_loader(
        self,
        module,
        dataset,
        *,
        split: str,
        shuffle: bool = False,
        sampler: WeightedRandomSampler | None = None,
    ) -> DataLoader:
        trainer = getattr(module, "trainer", None)
        scenario = getattr(getattr(trainer, "lightning_module", None), "scenario", None)
        training = getattr(scenario, "training", None)
        generator = getattr(module, "train_generator", None) if split == "train" else None
        continuation = getattr(module, "_dataset_continuation", None) if split == "train" else None
        if continuation is not None:
            if (
                generator is None
                or module.loader_spec.num_workers
                or sampler is not None
                or isinstance(dataset, IterableDataset)
            ):
                raise ValueError(
                    "Private continuation requires a seeded, indexed single-process loader"
                )
            indices = (
                RandomSampler(dataset, generator=generator)
                if shuffle
                else SequentialSampler(dataset)
            )
            batches = _CursorBatches(indices, module.loader_spec.batch_size, generator)
            continuation.bind_batch_sampler(batches)
            return DataLoader(
                dataset, batch_sampler=batches, generator=generator, collate_fn=_collate_tensordict
            )

        persistent = module.loader_spec.persistent_workers and module.loader_spec.num_workers > 0
        resumable = (
            split == "train"
            and generator is None
            and trainer is not None
            and trainer.training
            and trainer.world_size == 1
            and isinstance(training, TrainingSpec)
            and training.deterministic
            and training.seed is not None
            and trainer.limit_train_batches == 1.0
            and not trainer.reload_dataloaders_every_n_epochs
            and not persistent
            and not isinstance(dataset, IterableDataset)
        )
        loader = (
            partial(_ResumableDataLoader, epoch=trainer.current_epoch)
            if resumable
            else partial(DataLoader, generator=generator)
        )
        return loader(
            dataset,
            batch_size=module.loader_spec.batch_size,
            shuffle=shuffle if sampler is None else False,
            sampler=sampler,
            num_workers=module.loader_spec.num_workers,
            multiprocessing_context=getattr(dataset, "worker_start_method", None)
            if module.loader_spec.num_workers > 0
            else None,
            collate_fn=_collate_tensordict,
            drop_last=False,
            persistent_workers=persistent,
            prefetch_factor=module.loader_spec.prefetch_factor
            if module.loader_spec.num_workers > 0
            else None,
        )
