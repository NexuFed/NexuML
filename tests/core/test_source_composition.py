"""Dataset composition must respect source-owned splits and canonical sample pairs."""

from typing import ClassVar

import pandas as pd
import pytest
import torch
from tensordict import TensorDict

from nexuml.core.components import DataSourceDefinition
from nexuml.core.types import DataSpec, DatasetSpec, TemporalDatasetSpec, TensorFieldContract
from nexuml.data.creator import NexuDataCreator
from nexuml.data.dataset import NexuDataset
from nexuml.data.super_dataset import SuperDataset


class _FrameDataset(NexuDataset):
    def __init__(self):
        super().__init__(
            meta=pd.DataFrame(
                {
                    "frame": [10, 11, 12],
                    "split": ["train", "val", "test"],
                    "trial": [0, 1, 2],
                    "timestamp": [0.0, 0.1, 0.2],
                    "instruction": ["one", "two", "three"],
                    "sensor_time": [0.0, 0.1, 0.15],
                }
            ),
            label_names=[],
        )

    def validate_split_type(self, split_type):
        if split_type != "keep":
            raise ValueError("source requires keep")

    def __getitem__(self, index):
        assert self.meta is not None
        value = torch.tensor(int(self.meta.iloc[index]["frame"]))
        return TensorDict({"state": value}, []), TensorDict({"action": value + 1}, [])


class _FrameSource(DataSourceDefinition):
    component_name: ClassVar[str] = "FrameSource"

    def build(self):
        return _FrameDataset()


@pytest.mark.parametrize("position", [0, 1])
@pytest.mark.parametrize("split_type", ["fit", "all"])
def test_creator_validates_each_source_before_merged_splits(position, split_type):
    sources = [DatasetSpec(source=_FrameSource(), split_type="keep") for _ in range(2)]
    sources[position] = DatasetSpec(source=_FrameSource(), split_type=split_type)
    with pytest.raises(ValueError, match="source requires keep"):
        NexuDataCreator().build_dataset(DataSpec(datasets=sources))


def test_composition_preserves_source_sample_pairs_and_nested_views():
    original = _FrameDataset().take([2, 0])
    combined = SuperDataset({"frames": original}, label_names=[])
    reordered = combined.take([1, 0]).get_split("train")
    x, y = reordered[0]
    torch.testing.assert_close(x["state"], torch.tensor(10))
    torch.testing.assert_close(x["sample_index"], torch.tensor(0))
    assert y is not None
    torch.testing.assert_close(y["action"], torch.tensor(11))


def test_temporal_contracts_follow_rows_of_mixed_sources():
    episodes = TemporalDatasetSpec(
        episode_key="trial",
        features={"state": TensorFieldContract(shape=(), dtype="int64"), "instruction": "text"},
    )
    stream = TemporalDatasetSpec(stream_key="trial", rate_hz=10)
    spec = DataSpec(
        datasets=[
            DatasetSpec(source=_FrameSource(), split_type="keep", temporal=contract)
            for contract in (episodes, None, stream)
        ]
    )
    combined = NexuDataCreator().build_dataset(spec)
    view = combined.get_split("val").take([2, 0, 1])
    assert view.meta is not None
    assert [view.temporal_spec(index) for index in range(len(view))] == [stream, episodes, None]
    assert view.meta["instruction"].tolist() == ["two"] * 3
    assert "instruction" not in view[0][0]


def test_declared_temporal_metadata_must_exist():
    spec = DataSpec(
        datasets=[
            DatasetSpec(
                source=_FrameSource(),
                split_type="keep",
                temporal=TemporalDatasetSpec(episode_key="missing"),
            )
        ]
    )
    with pytest.raises(ValueError, match="columns are missing.*missing"):
        NexuDataCreator().build_dataset(spec)


def test_parent_groups_stay_together_across_sources():
    dataset_spec = DatasetSpec(
        source=_FrameSource(),
        split_type="keep",
        temporal=TemporalDatasetSpec(episode_key="trial", split_group_key="instruction"),
    )
    # Use the same two origins but declare different retained split membership.
    creator = NexuDataCreator()
    first = creator.build_dataset(DataSpec(datasets=[dataset_spec]))
    second = creator.build_dataset(DataSpec(datasets=[dataset_spec]))
    assert first.meta is not None and second.meta is not None
    first.meta["split"] = "train"
    second.meta["split"] = "val"
    combined = SuperDataset({"original": first, "derivative": second}, label_names=[])
    with pytest.raises(ValueError, match="temporal split group"):
        combined.split_meta([0.6, 0.2, 0.2])

    assert combined.meta is not None
    combined.meta["split"] = "all"
    combined.split_meta([0.34, 0.33, 0.33])
    assert set(combined.meta["split"]) == {"train", "val", "test"}
    assert combined.meta.groupby("instruction")["split"].nunique().tolist() == [1, 1, 1]


def test_stale_frame_is_rejected_with_feature_and_count():
    contract = TemporalDatasetSpec(
        episode_key="trial",
        features={"state": TensorFieldContract(shape=(), dtype="int64")},
        feature_timestamp_keys={"state": "sensor_time"},
        max_frame_skew_s=0.01,
    )
    spec = DataSpec(
        datasets=[DatasetSpec(source=_FrameSource(), split_type="keep", temporal=contract)]
    )
    with pytest.raises(ValueError, match="'state' has 1 missing or out-of-sync"):
        NexuDataCreator().build_dataset(spec)


def test_metadata_label_composition_retains_its_existing_labels():
    source = NexuDataset(
        meta=pd.DataFrame({"target": [7.0, 8.0], "split": ["train", "val"]}),
        data=[torch.tensor([1.0]), torch.tensor([2.0])],
        label_names=["target"],
    )
    combined = SuperDataset({"source": source}, label_names=["target"])
    x, y = combined[1]
    torch.testing.assert_close(x["features"], torch.tensor([2.0]))
    assert y is not None
    torch.testing.assert_close(y["target"], torch.tensor(8.0))


def test_frame_pairs_survive_composition_with_a_metadata_target_source():
    frames = _FrameDataset()
    labelled = NexuDataset(
        meta=pd.DataFrame({"action": [7.0], "split": ["train"]}),
        data=[torch.tensor([1.0])],
        label_names=["action"],
    )
    combined = SuperDataset({"frames": frames, "labelled": labelled}, label_names=["action"])
    x, y = combined[0]
    torch.testing.assert_close(x["state"], torch.tensor(10))
    assert y is not None
    torch.testing.assert_close(y["action"], torch.tensor(11))
    _, other_target = combined[3]
    assert other_target is not None
    torch.testing.assert_close(other_target["action"], torch.tensor(7.0))


def test_explicit_metadata_label_merging_is_not_bypassed():
    source = NexuDataset(
        meta=pd.DataFrame({"target": [7.0, 8.0], "split": ["train", "val"]}),
        data=[torch.tensor([1.0]), torch.tensor([2.0])],
        label_names=["target"],
    )
    combined = SuperDataset(
        {"source": source},
        label_names=["target", "merged"],
        merge_labels={"merged": {"columns": ["target"]}},
    )
    _, y = combined[1]
    assert y is not None
    torch.testing.assert_close(y["merged"], torch.tensor(1.0))
    torch.testing.assert_close(y["target"], torch.tensor(8.0))


def test_categorical_metadata_labels_are_merged_before_tensor_conversion():
    source = NexuDataset(
        meta=pd.DataFrame({"target": ["cat", "dog"], "split": ["train", "val"]}),
        data=[torch.tensor([1.0]), torch.tensor([2.0])],
        label_names=["target"],
    )
    combined = SuperDataset(
        {"source": source},
        label_names=["merged"],
        merge_labels={"merged": {"columns": ["target"]}},
    )
    x, y = combined[1]
    torch.testing.assert_close(x["features"], torch.tensor([2.0]))
    assert y is not None and set(y.keys()) == {"merged"}
    torch.testing.assert_close(y["merged"], torch.tensor(1.0))
