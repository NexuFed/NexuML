"""Mixed supervision must declare one consistent batch schema."""

from types import SimpleNamespace

import pytest
import torch
from tensordict import TensorDict

from nexuml.core.types import TrainingSpec
from nexuml.data.loaders.torch_backend import (
    TorchLoaderBackend,
    _collate_tensordict,
    _ResumableDataLoader,
)


@pytest.mark.parametrize("labeled_first", [False, True])
def test_collation_does_not_drop_labels_when_some_rows_are_unlabeled(labeled_first):
    features = TensorDict({"observation": torch.ones(3)}, batch_size=[])
    labeled = TensorDict({"action": torch.zeros(1, 2)}, batch_size=[])
    batch = [(features, labeled), (features, None)]
    if not labeled_first:
        batch.reverse()
    with pytest.raises(ValueError, match="explicit validity masks"):
        _collate_tensordict(batch)


def test_collation_preserves_explicit_action_validity_and_valid_zero():
    features = TensorDict({"observation": torch.ones(3)}, batch_size=[])
    samples = [
        TensorDict(
            {
                "action": torch.zeros(1, 2) if valid else torch.full((1, 2), torch.nan),
                "action_is_pad": torch.tensor([not valid]),
            },
            batch_size=[],
        )
        for valid in (False, True)
    ]
    _, targets = _collate_tensordict([(features, target) for target in samples])
    assert targets["action_is_pad"].tolist() == [[True], [False]]
    assert targets["action"][0].isnan().all()
    assert not targets["action"][1].any()


def test_collation_rejects_later_extra_target_keys():
    features = TensorDict({"observation": torch.ones(3)}, batch_size=[])
    first = TensorDict({"action": torch.ones(1, 2)}, batch_size=[])
    later = first.clone().set("action_is_pad", torch.tensor([False]))
    with pytest.raises(ValueError, match="explicit validity masks"):
        _collate_tensordict([(features, first), (features, later)])


def test_explicit_training_generator_owns_bounded_loader_state():
    module = SimpleNamespace(
        trainer=SimpleNamespace(
            lightning_module=SimpleNamespace(
                scenario=SimpleNamespace(training=TrainingSpec(deterministic=True, seed=17))
            ),
            training=True,
            world_size=1,
            limit_train_batches=1.0,
            reload_dataloaders_every_n_epochs=0,
            current_epoch=0,
        ),
        loader_spec=SimpleNamespace(
            batch_size=1, num_workers=0, persistent_workers=False, prefetch_factor=None
        ),
        train_generator=torch.Generator().manual_seed(17),
    )
    backend = TorchLoaderBackend()
    bounded = backend.create_loader(module, [], split="train")
    assert bounded.generator is module.train_generator
    assert not hasattr(bounded, "state_dict")

    module.train_generator = None
    ordinary = backend.create_loader(module, [], split="train")
    assert isinstance(ordinary, _ResumableDataLoader)
    assert ordinary.state_dict()["nexuml_consumed_batches"] == 0
