"""Synthetic LeRobot ACT episode lease; not evidence of robot control."""

import json

import pytest
import torch

from nexuml.core.compiler import compile
from nexuml.core.serialization import lower_model
from nexuml.core.types import (
    ActionChunkSpec,
    DataSpec,
    DatasetSpec,
    EpisodeSamplingSpec,
    InteractionContract,
    InteractionSpec,
    LayerSpec,
    PipelineSpec,
    PolicySpec,
    ScenarioSpec,
    TensorFieldContract,
    TrainingSpec,
)
from nexuml.training import local_fit, local_fit_manifest
from nexuml_library.action_adapters.adapters import DirectActionAdapter
from nexuml_library.data.lerobot import LeRobotEpisodeView
from nexuml_library.environments.isaaclab import IsaacBindings, IsaacLabEnvironment
from nexuml_library.layers.model.lerobot_act import LeRobotACT
from test_lerobot_data import _source, _write_dataset, forbid_network  # noqa: F401


@pytest.mark.usefixtures("forbid_network")
def test_scoped_act_uses_native_masked_windows_and_repeats(tmp_path):
    root = _write_dataset(tmp_path / "synthetic-video", video=True)
    inputs = ("observation.state", "observation.images.wrist")
    shapes = {inputs[0]: (2,), inputs[1]: (3, 32, 32)}
    contract = InteractionContract(
        observations={
            key: TensorFieldContract(shape=shape, dtype="float32") for key, shape in shapes.items()
        },
        actions={"action": TensorFieldContract(shape=(2,), dtype="float32")},
        action_space="continuous",
        control_period_s=0.1,
    )
    info_path = root / "meta/info.json"
    info = json.loads(info_path.read_text())
    info["provenance"] = {"interaction_contract": lower_model(contract)}
    info_path.write_text(json.dumps(info))
    source = _source(root, input_keys=inputs, delta_timestamps={"action": (0.0, 0.1)})
    view = LeRobotEpisodeView(
        source_revision=source.metadata_revision(), split="train", episodes=(2,)
    )
    source = source.model_copy(update={"episode_view": view})
    scenario = ScenarioSpec(
        name="synthetic-bounded-act",
        data=DataSpec(
            datasets=[DatasetSpec(source=source, split_type="keep")], input_shapes=shapes
        ),
        interaction=InteractionSpec(
            environment=IsaacLabEnvironment(
                task="Synthetic-Chunk",
                contract=contract,
                bindings=IsaacBindings(observations={key: (key,) for key in inputs}),
            )
        ),
        policy=PolicySpec(
            action_adapter=DirectActionAdapter(source_key="action_chunk"),
            action_chunk=ActionChunkSpec(output_key="action_chunk", horizon=2, replan_stride=1),
        ),
        pipeline=PipelineSpec(
            stages={
                "model": [
                    LayerSpec(
                        component=LeRobotACT(
                            dim_model=32,
                            dim_feedforward=64,
                            n_encoder_layers=1,
                            n_vae_encoder_layers=1,
                        ),
                        keys_in=list(inputs),
                        keys_out=["action_chunk", "native_loss"],
                    )
                ]
            }
        ),
        training=TrainingSpec(batch_size=2, lr=1e-4, loss_keys={"native_loss": 1}),
    )
    scenario.data.loader.episode_sampling = EpisodeSamplingSpec(
        unit="window", weights={"test-task-2": 1}, draws=3, seed=17, replacement="without"
    )
    state = compile(scenario).state_dict()
    args = {
        "trusted_recipe": scenario,
        "initial_tensors": state,
        "model_manifest": local_fit_manifest(scenario, state),
        "local_data": scenario.data,
        "budget": {"steps": 2},
        "seed": 7,
    }
    first = local_fit(**args)
    second = local_fit(**args)
    assert first.metrics["optimizer_steps"] == 2
    assert first.metrics["consumed_windows"] == 3
    receipt = first.provenance["episode_sampling"]["tasks"]["test-task-2"]
    assert receipt["eligible_windows"] == receipt["scheduled_draws_per_epoch"] == 3
    assert receipt["completed_draws"] == receipt["consumed_windows"] == 3
    torch.testing.assert_close(first.updated_tensors, second.updated_tensors, rtol=0, atol=0)
