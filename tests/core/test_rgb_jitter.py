"""Verify synchronized photometric augmentation through the ordinary compiler."""

import torch
from tensordict import TensorDict

from nexuml.core.compiler import compile
from nexuml.core.types import DataSpec, LayerSpec, PipelineSpec, ScenarioSpec, TrainingSpec
from nexuml_library.layers.utility.rgb_jitter import ConsistentRGBJitter


def test_rgb_jitter_keeps_views_time_and_labels_aligned():
    keys = ["front", "wrist"]
    scenario = ScenarioSpec(
        name="rgb_jitter",
        data=DataSpec(input_shapes={"front": (2, 3, 4, 4), "wrist": (3, 4, 4)}),
        pipeline=PipelineSpec(
            stages={
                "augmentation": [
                    LayerSpec(component=ConsistentRGBJitter(), keys_in=keys, keys_out=keys)
                ]
            }
        ),
        training=TrainingSpec(),
    )
    pipeline = compile(scenario)
    front = torch.full((4, 2, 3, 4, 4), 0.4)
    wrist = torch.full((4, 3, 4, 4), 0.2)
    x = TensorDict({"front": front, "wrist": wrist}, [4])
    y = TensorDict({"action": torch.ones(4, 2)}, [4])
    output, targets = pipeline.train()(x.clone(), y)
    assert targets is y
    assert not torch.equal(output["front"], front)
    assert torch.equal(output["front"][:, 0], output["front"][:, 1])
    torch.testing.assert_close(output["front"][:, 0], 2 * output["wrist"])

    output, _ = pipeline.eval()(x.clone(), y)
    torch.testing.assert_close(output["front"], front)
    torch.testing.assert_close(output["wrist"], wrist)
