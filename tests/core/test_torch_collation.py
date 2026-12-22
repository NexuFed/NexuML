"""Mixed supervision must declare one consistent batch schema."""

import pytest
import torch
from tensordict import TensorDict

from nexuml.data.loaders.torch_backend import _collate_tensordict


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
