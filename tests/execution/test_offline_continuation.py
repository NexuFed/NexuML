"""Focused admission and sampler checks for offline continuation."""

import random

import numpy as np
import pytest
import torch
from torch.utils.data import Dataset, WeightedRandomSampler

from nexuml.core.types import ScenarioSpec
from nexuml.data.loaders.torch_backend import _ResumableDataLoader
from nexuml.training.lightning import _offline_continuation


@pytest.mark.parametrize("field", ["pipeline", "data", "training", "policy"])
def test_same_budget_does_not_bypass_resume_selection_validation(field):
    saved = ScenarioSpec(name="continuation")
    requested = saved.model_copy(deep=True)
    if field == "data":
        requested.data.loader.batch_size = 99
    elif field == "training":
        requested.training.lr *= 2
    else:
        requested = requested.model_copy(update={field: object()})
    with pytest.raises(ValueError, match="Offline resume"):
        _offline_continuation(saved, requested)


class _RandomRows(Dataset):
    def __len__(self):
        return 9

    def __getitem__(self, index):
        return index, random.random(), np.random.random(), torch.rand(()).item()


@pytest.mark.parametrize("workers", [0, 2])
@pytest.mark.parametrize("stop", [2, 3])
def test_weighted_sampler_replays_epoch_without_changing_global_rng(workers, stop):
    def make_loader():
        return _ResumableDataLoader(
            _RandomRows(),
            batch_size=3,
            sampler=WeightedRandomSampler([1, 2, 3] * 3, 9),
            num_workers=workers,
            epoch=0,
        )

    random.seed(17)
    np.random.seed(17)
    torch.manual_seed(17)
    full = make_loader()
    expected = [list(full), list(full)]

    random.seed(17)
    np.random.seed(17)
    torch.manual_seed(17)
    interrupted = make_loader()
    iterator = iter(interrupted)
    actual = [next(iterator) for _ in range(stop)]
    state = interrupted.state_dict()
    rng = (random.getstate(), np.random.get_state(), torch.get_rng_state())

    resumed = make_loader()
    resumed.load_state_dict(state)
    random.setstate(rng[0])
    np.random.set_state(rng[1])
    torch.set_rng_state(rng[2])
    actual.extend(list(resumed))
    if stop < 3:
        actual.extend(list(resumed))
    for left, right in zip(actual, expected[0] + expected[1], strict=True):
        torch.testing.assert_close(left, right, rtol=0, atol=0)
