"""LeRobot frame ingestion: real local v3 fixtures, no Hub or simulator access."""

from __future__ import annotations

import json
import os
import pickle
import queue
import socket
import subprocess
import sys
from importlib.util import find_spec
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
import pytest
import torch
from pydantic import ValidationError
from tensordict import TensorDict

from nexuml.core.config import ResolvedConfig
from nexuml.core.serialization import lower_component, restore_component
from nexuml.core.types import (
    DataSpec,
    DatasetSpec,
    LoaderSpec,
    PhysicalTensorContract,
    ScenarioSpec,
    TargetSpec,
    TemporalDatasetSpec,
    TensorFieldContract,
)
from nexuml.data.creator import NexuDataCreator
from nexuml.data.super_dataset import SuperDataset
from nexuml_library.data.lerobot import LeRobotDataSource


@pytest.mark.parametrize(
    "option",
    [("--split", "train"), ("--scenario-file", "recipe.py"), ("--preprocess",)],
)
def test_native_conversion_rejects_rewrites_before_opening_source(option):
    from typer.testing import CliRunner

    from nexuml.cli.main import app

    result = CliRunner().invoke(
        app,
        ["export-dataset", "--from-lerobot", "unavailable", "--backend", "lerobot_lance", *option],
    )
    assert result.exit_code == 1
    assert "no selection or preprocessing options" in " ".join(result.output.split())


def test_conversion_rejects_action_binding_to_same_shaped_field():
    from nexuml.core.types import TemporalDatasetSpec, TensorFieldContract
    from nexuml_library.data.lerobot_export import _validate_export_bindings

    field = TensorFieldContract(dtype="float32", shape=(6,))
    temporal = TemporalDatasetSpec(
        episode_key="episode",
        features={"task": "text", "action": field, "processed_action": field},
    )
    specs = {
        "processed_action": {
            "key": "processed_action",
            "role": "x",
            "shape": [6],
            "dtype": "float32",
        },
        "label__action": {"key": "action", "role": "y", "shape": [6], "dtype": "float32"},
    }
    config = {
        "key_specs": specs,
        "feature_shapes": dict.fromkeys(specs, [6]),
        "x_keys": ["processed_action"],
        "y_keys": ["action"],
        "label_prefix": "label__",
        "extra": {"stored_keys": list(specs)},
    }
    _validate_export_bindings(config, temporal)
    specs["label__action"]["key"] = "processed_action"
    with pytest.raises(ValueError, match="tensor binding.*label__action"):
        _validate_export_bindings(config, temporal)


def _source(path, **overrides):
    return LeRobotDataSource.model_validate(
        {
            "root": str(path),
            "repo_id": "local/tiny",
            "split_episodes": {"train": (2,), "val": (0,), "test": (1,)},
            **overrides,
        }
    )


@pytest.mark.parametrize(
    "overrides",
    [
        {"split_episodes": {}},
        {"split_episodes": {"train": ()}},
        {"split_episodes": {"train": (-1,)}},
        {"split_episodes": {"train": (True,)}},
        {"split_episodes": {"train": (1.0,)}},
        {"split_episodes": {"train": ("1",)}},
        {"split_episodes": {"fit": (0,)}},
        {"split_episodes": {"train": (0, 0)}},
        {"split_episodes": {"train": (0,), "val": (0,)}},
        {"input_keys": ()},
        {"input_keys": ("",)},
        {"input_keys": (" ",)},
        {"input_keys": ("observation.state", "observation.state")},
        {"input_keys": ("action",)},
        {"root": " "},
        {"repo_id": ""},
        {"action_key": ""},
        {"delta_timestamps": {"observation.missing": (0.0,)}},
        {"delta_timestamps": {"action": ()}},
        {"delta_timestamps": {"action": (float("nan"),)}},
        {"delta_timestamps": {"action": (float("inf"),)}},
        {
            "input_keys": ("observation.state", "action_is_pad"),
            "delta_timestamps": {"action": (0.0,)},
        },
    ],
)
def test_invalid_definition(overrides):
    with pytest.raises(ValidationError):
        _source("unused", **overrides)


def test_definition_roundtrip_and_frozen_fields():
    source = _source("unused")
    serialized = lower_component(source)
    assert serialized["type"] == "LeRobotDataset"
    assert serialized["params"]["split_episodes"]["train"] == [2]
    assert restore_component(kind="data_source", value=serialized) == source
    assert LeRobotDataSource.model_validate_json(source.model_dump_json()) == source
    with pytest.raises(ValidationError, match="frozen"):
        source.root = "changed"


def test_discovery_and_definition_do_not_import_optional_backends():
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            """
import importlib.abc
import sys

class NoRobotics(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'lerobot', 'isaaclab', 'isaacsim'}:
            raise AssertionError(f'optional runtime imported: {fullname}')

sys.meta_path.insert(0, NoRobotics())
import nexuml_library.data.lerobot as module
from nexuml.core.discovery import Scanner
scanner = Scanner()
scanner.scan_module(module)
items = scanner.by_kind('data_source')
assert any(item.key == 'LeRobotDataset' for item in items)
source = module.LeRobotDataSource(root='unused', repo_id='local/tiny',
                                 split_episodes={'train': (0,)})
assert source.model_dump()['input_keys'] == ('observation.state',)
assert not any(name.split('.')[0] in {'lerobot', 'isaaclab', 'isaacsim'}
               for name in sys.modules)
""",
        ],
        env={**os.environ, "CPU_VISIBLE_DEVICES": "", "CUDA_VISIBLE_DEVICES": ""},
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def _write_dataset(
    root: Path,
    *,
    video: bool = False,
    image: bool = False,
    auxiliary: bool = False,
    actions: bool = True,
    eligible_frames: tuple[tuple[int, int], ...] | None = None,
    family_prefix: str = "test-revision",
) -> Path:
    dataset_class = pytest.importorskip("lerobot.datasets.lerobot_dataset").LeRobotDataset
    features = {
        "observation.state": {"dtype": "float32", "shape": (2,), "names": ["joint", "gripper"]},
        "policy_revision": {"dtype": "string", "shape": (1,), "names": None},
    }
    if actions:
        features["action"] = {"dtype": "float32", "shape": (2,), "names": ["joint", "gripper"]}
    if eligible_frames is not None:
        features["eligible"] = {"dtype": "bool", "shape": (1,), "names": None}
    kwargs = {}
    if video:
        pytest.importorskip("av")
        config = pytest.importorskip("lerobot.configs").RGBEncoderConfig
        try:
            kwargs["rgb_encoder"] = config(vcodec="h264", crf=0, preset="ultrafast")
        except ValueError as error:
            pytest.skip(f"public CPU H.264 encoder unavailable: {error}")
    if video or image:
        features["observation.images.wrist"] = {
            "dtype": "video" if video else "image",
            "shape": (32, 32, 3),
            "names": ["height", "width", "channels"],
        }
    if auxiliary:
        features["observation.depth"] = {"dtype": "float32", "shape": (2, 2), "names": None}
    dataset = dataset_class.create(
        repo_id="local/tiny",
        root=root,
        fps=10,
        features=features,
        robot_type="test-only",
        use_videos=video,
        video_backend="pyav",
        encoder_threads=1,
        **kwargs,
    )
    try:
        for episode in range(3):
            for frame in range(3):
                values = {
                    "observation.state": np.array([episode, frame], dtype=np.float32),
                    "task": f"test-task-{episode}",
                    "policy_revision": f"{family_prefix}-{episode}",
                }
                if actions:
                    values["action"] = np.array([episode + 10, frame + 20], dtype=np.float32)
                if eligible_frames is not None:
                    values["eligible"] = np.array([(episode, frame) in eligible_frames])
                if video or image:
                    values["observation.images.wrist"] = np.full(
                        (32, 32, 3), episode * 60 + frame * 10, dtype=np.uint8
                    )
                if auxiliary:
                    values["observation.depth"] = np.full(
                        (2, 2), 1.0 + episode / 8 + frame / 32, dtype=np.float32
                    )
                dataset.add_frame(values)
            dataset.save_episode()
    finally:
        dataset.finalize()
    return root


@pytest.fixture
def local_dataset(tmp_path):
    return _write_dataset(tmp_path / "state")


@pytest.fixture
def local_video_dataset(tmp_path):
    return _write_dataset(tmp_path / "video", video=True)


def test_hub_cached_revision_is_pinned_and_restorable(tmp_path, monkeypatch, forbid_network):
    import huggingface_hub

    revision = "a" * 40
    root = _write_dataset(tmp_path / "snapshots" / revision)
    monkeypatch.setattr(
        huggingface_hub, "hf_hub_download", lambda **kwargs: str(root / kwargs["filename"])
    )
    source = LeRobotDataSource.from_hub("local/tiny", split_episodes={"train": (0,)})
    assert source == LeRobotDataSource.from_hub(
        "https://huggingface.co/datasets/local/tiny", split_episodes={"train": (0,)}
    )
    assert source.hub_revision == revision
    restored = restore_component(kind="data_source", value=lower_component(source))
    assert isinstance(restored, LeRobotDataSource)
    assert restored.build().provenance["hub_revision"] == revision


def test_hub_missing_file_requires_permission(tmp_path, monkeypatch, forbid_network):
    import huggingface_hub

    revision = "b" * 40
    root = _write_dataset(tmp_path / "snapshots" / revision)
    parquet = next((root / "data").glob("*/*.parquet"))
    content = parquet.read_bytes()
    parquet.unlink()
    monkeypatch.setattr(
        huggingface_hub, "hf_hub_download", lambda **kwargs: str(root / kwargs["filename"])
    )

    def fetch(**kwargs):
        assert kwargs["revision"] == revision
        assert kwargs["allow_patterns"] == [parquet.relative_to(root).as_posix()]
        parquet.write_bytes(content)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fetch)
    with pytest.raises(FileNotFoundError, match="--fetch-missing"):
        LeRobotDataSource.from_hub("local/tiny", split_episodes={"train": (0,)})
    source = LeRobotDataSource.from_hub(
        "local/tiny", split_episodes={"train": (0,)}, fetch_missing=True
    )
    assert len(source.build()) == 3


def test_collection_stats_use_only_train_and_validate_part_digest(
    local_dataset, forbid_network, monkeypatch
):
    from nexuml.data.collection import _digest
    from nexuml_library.data.lerobot import collection_train_stats

    digest = _digest(local_dataset, initial=True)
    sources = [
        _source(local_dataset, split_episodes={"train": (0,), "test": (2,)}, content_sha256=digest),
        _source(local_dataset, split_episodes={"train": (1,)}, content_sha256=digest),
    ]
    with monkeypatch.context() as patch:
        patch.setattr(LeRobotDataSource, "build", lambda self: pytest.fail("opened frames"))
        stats = collection_train_stats(sources)
    np.testing.assert_allclose(stats["observation.state"]["mean"], [0.5, 1.0])
    np.testing.assert_allclose(stats["action"]["mean"], [10.5, 21.0])
    with pytest.raises(ValueError, match="Overlapping"):
        collection_train_stats([*sources, sources[0]])
    with pytest.raises(ValueError, match="pinned"):
        collection_train_stats([sources[0].model_copy(update={"content_sha256": None})])
    (local_dataset / "extra").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="integrity"):
        collection_train_stats(sources)
    with pytest.raises(ValueError, match="integrity"):
        sources[0].build()


@pytest.mark.parametrize("backend", ["lerobot", "lerobot_lance"])
def test_collection_stats_omit_only_actions_from_parts_without_training_labels(
    tmp_path, forbid_network, backend
):
    from nexuml.data.collection import _digest
    from nexuml_library.data.lerobot import collection_train_stats

    def part(name, eligible_frames):
        root = _write_dataset(tmp_path / name, eligible_frames=eligible_frames)
        if backend == "lerobot_lance":
            convert = pytest.importorskip("lerobot_lancedb.convert").convert
            converted = tmp_path / f"{name}-lance"
            convert(out_dir=converted, root=root)
            root = converted
        return root

    def pinned(root, train):
        return _source(
            root,
            split_episodes={"train": (train,), "val": (1,)},
            content_sha256=_digest(root),
            imitation_eligible_key="eligible",
            delta_timestamps={"action": (0.0,)},
        )

    masked = pinned(part("masked", ((1, 0),)), train=0)
    expert_root = part("expert", ((2, 2),))
    stats = collection_train_stats([masked, pinned(expert_root, train=2)])
    np.testing.assert_array_equal(stats["action"]["count"], [1])
    np.testing.assert_allclose(stats["action"]["mean"], [12, 22])
    np.testing.assert_array_equal(stats["observation.state"]["count"], [6])
    np.testing.assert_allclose(stats["observation.state"]["mean"], [1, 1])

    with pytest.raises(ValueError, match="No imitation-eligible action labels"):
        collection_train_stats([masked, pinned(expert_root, train=0)])
    with pytest.raises(ValueError, match="No imitation-eligible action labels"):
        masked.build().train_stats()
    uncurated = pinned(expert_root, train=2).model_copy(update={"imitation_eligible_key": None})
    with pytest.raises(ValueError, match="mix curated and uncurated"):
        collection_train_stats([masked, uncurated])


@pytest.mark.parametrize("raw_action_key", [None, "observation.depth"])
def test_collection_stats_drop_raw_metadata_for_curated_action_keys(
    tmp_path, forbid_network, raw_action_key
):
    from nexuml.data.collection import _digest
    from nexuml_library.data.lerobot import collection_train_stats

    root = _write_dataset(tmp_path / "recording", auxiliary=True, eligible_frames=((2, 2),))
    digest = _digest(root)
    raw = _source(
        root, split_episodes={"train": (0,)}, content_sha256=digest, action_key=raw_action_key
    )
    curated = _source(
        root,
        split_episodes={"train": (2,)},
        content_sha256=digest,
        imitation_eligible_key="eligible",
        delta_timestamps={"action": (0.0,)},
    )
    stats = collection_train_stats(iter([raw, curated]))
    np.testing.assert_array_equal(stats["action"]["count"], [1])
    np.testing.assert_allclose(stats["action"]["mean"], [12, 22])
    np.testing.assert_allclose(stats["observation.state"]["mean"], [1, 1])
    np.testing.assert_array_equal(stats["observation.depth"]["count"], [6])

    masked = curated.model_copy(update={"split_episodes": {"train": (1,)}})
    with pytest.raises(ValueError, match="No imitation-eligible action labels"):
        collection_train_stats([raw, masked])


def test_observation_only_video_preserves_temporal_masks(tmp_path, forbid_network):
    root = _write_dataset(tmp_path / "video-only", video=True, actions=False)
    key = "observation.images.wrist"
    source = _source(root, input_keys=(key,), action_key=None, delta_timestamps={key: (0.0, 0.1)})
    train = source.build().get_split("train")
    first, first_target = train[0]
    last, last_target = train[2]
    assert first_target is last_target is None
    assert set(first.keys()) == {key, f"{key}_is_pad"}
    assert first[key].shape == (2, 3, 32, 32)
    assert first[f"{key}_is_pad"].tolist() == [False, False]
    assert last[f"{key}_is_pad"].tolist() == [False, True]
    assert not torch.equal(first[key][0], first[key][1])
    assert torch.equal(last[key][0], last[key][1])


@pytest.mark.parametrize("diffusion", [False, True], ids=["act", "diffusion"])
def test_native_chunk_fit_resume_and_export(
    local_video_dataset, tmp_path, forbid_network, diffusion
):
    from lerobot.processor import TransitionKey
    from lightning.pytorch import Callback

    from nexuml.core.export import export_package
    from nexuml.core.types import (
        ActionChunkSpec,
        InteractionContract,
        InteractionSpec,
        LayerSpec,
        PipelineSpec,
        PolicySpec,
        ScenarioSpec,
        TrainingSpec,
    )
    from nexuml.training.lightning import (
        NexuSession,
        create_runtime_artifacts_from_trainer_checkpoint,
    )
    from nexuml_library.action_adapters.adapters import DirectActionAdapter
    from nexuml_library.environments.isaaclab import IsaacBindings, IsaacLabEnvironment
    from nexuml_library.layers.model.lerobot_act import LeRobotACT
    from nexuml_library.layers.model.lerobot_policy import ChunkPolicyRuntime
    from nexuml_library.layers.model.lerobot_diffusion import LeRobotDiffusion

    inputs = ("observation.state", "observation.images.wrist")
    horizon = 4 if diffusion else 2
    source = _source(
        local_video_dataset,
        input_keys=inputs,
        delta_timestamps={"action": tuple(i / 10 for i in range(horizon))},
    )
    shapes = {inputs[0]: (2,), inputs[1]: (3, 32, 32)}
    contract = InteractionContract(
        observations={
            key: TensorFieldContract(shape=shape, dtype="float32") for key, shape in shapes.items()
        },
        actions={"action": TensorFieldContract(shape=(2,), dtype="float32")},
        action_space="continuous",
        control_period_s=0.1,
    )
    scenario = ScenarioSpec(
        name="native_chunk_smoke",
        data=DataSpec(
            datasets=[DatasetSpec(source=source, split_type="keep")],
            input_shapes=shapes,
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
            action_chunk=ActionChunkSpec(
                output_key="action_chunk", horizon=horizon, replan_stride=2
            ),
        ),
        pipeline=PipelineSpec(
            stages={
                "model": [
                    LayerSpec(
                        component=LeRobotDiffusion(down_dims=(16, 32), num_inference_steps=2)
                        if diffusion
                        else LeRobotACT(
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
        training=TrainingSpec(max_epochs=2, batch_size=2, lr=1e-4, loss_keys={"native_loss": 1}),
    )
    settings: dict[str, Any] = dict(
        accelerator=os.environ.get("NEXUML_TEST_ACT_ACCELERATOR", "cpu"),
        devices=1,
        log_dir=tmp_path / "logs",
        enable_loggers=False,
        enable_progress_bar=False,
    )
    session = NexuSession.from_scenario(scenario, **settings)

    class StopAfterFirstEpoch(Callback):
        def on_train_epoch_end(self, trainer, pl_module):
            trainer.should_stop = True

    getattr(session.trainer, "callbacks").append(StopAfterFirstEpoch())
    weight_name = "stages.model.00_LeRobotACT.policy.model.action_head.weight"
    if diffusion:
        weight_name = "stages.model.00_LeRobotDiffusion.policy.diffusion.unet.final_conv.1.weight"
    frozen_name, frozen_parameter = next(
        (name, parameter)
        for name, parameter in session.pipeline.named_parameters()
        if name != weight_name and parameter.requires_grad
    )
    frozen_parameter.requires_grad_(False)
    frozen_initial = frozen_parameter.detach().cpu().clone()
    initial = session.pipeline.state_dict()[weight_name].clone()
    session.fit()
    after_fit = session.pipeline.state_dict()[weight_name].cpu().clone()
    assert not torch.equal(initial, after_fit)
    saved = tmp_path / "chunk.ckpt"
    session.trainer.save_checkpoint(saved)
    resumed = NexuSession.from_trainer_checkpoint(saved, **settings)
    resumed.fit()
    assert resumed.trainer.global_step > session.trainer.global_step
    assert not torch.equal(after_fit, resumed.pipeline.state_dict()[weight_name].cpu())
    continued_frozen = dict(resumed.pipeline.named_parameters())[frozen_name]
    assert not continued_frozen.requires_grad
    torch.testing.assert_close(continued_frozen.detach().cpu(), frozen_initial, rtol=0, atol=0)
    resumed.trainer.save_checkpoint(saved)

    resumed.pipeline.cpu().eval()
    frames = source.build().get_split("test")
    observation, targets = frames[2]
    assert targets is not None and targets["action_is_pad"].tolist() == [False] + [True] * (
        horizon - 1
    )
    x, y = observation.unsqueeze(0), targets.unsqueeze(0)
    with torch.no_grad():
        ((_, _, act),) = resumed.pipeline.iter_layers()
        assert isinstance(act, ChunkPolicyRuntime)
        if diffusion:
            assert act.policy.config.do_mask_loss_for_padding
        observations = {key: x[key].unsqueeze(1) if diffusion else x[key] for key in inputs}
        processed = act.normalizer(
            {
                TransitionKey.OBSERVATION: observations,
                TransitionKey.ACTION: y["action"],
            }
        )
        rng = torch.get_rng_state()
        native_loss, _ = act.policy(
            {
                **processed[TransitionKey.OBSERVATION],
                "action": processed[TransitionKey.ACTION],
                "action_is_pad": y["action_is_pad"],
            }
        )
        torch.set_rng_state(rng)
        expected_loss = resumed.pipeline(x.clone(), y)[0]["native_loss"]
        torch.testing.assert_close(expected_loss, native_loss.expand_as(expected_loss))
        if not diffusion:
            y["action"][0, 1] = -999.0
            torch.testing.assert_close(
                resumed.pipeline(x.clone(), y)[0]["native_loss"], expected_loss
            )
        expected = resumed.pipeline(x.clone(), None)[0]["action_chunk"]
        policy = resumed.runtime.policy
        assert policy is not None
        batch = cast(TensorDict, torch.stack([observation, observation]))
        first, state = policy.step(batch, policy.initialize_state((2,)))
        torch.testing.assert_close(first["action"], expected[0, 0].expand(2, 2))
        keep = state.clone()
        state = policy.reset_state(state, torch.tensor([True, False]))
        second, _ = policy.step(batch, state)
        torch.testing.assert_close(second["action"], expected[0, :2])
        torch.testing.assert_close(keep["cursor"], torch.ones(2, dtype=torch.int64))
    example = tmp_path / "recorded-input.pt"
    torch.save((x.to_dict(), expected), example)
    output = tmp_path / "package"
    export_package(policy, output)
    local_video_dataset.rename(tmp_path / "recording-unavailable")
    from nexuml.core.export import load_package

    rebuilt, _, _ = load_package(output)
    rebuilt.eval()
    with torch.inference_mode():
        torch.testing.assert_close(rebuilt(x.clone())["action"], expected[:, 0])
    restored = create_runtime_artifacts_from_trainer_checkpoint(saved, require_policy=True)
    assert restored.data_module is None and restored.policy is not None
    restored.policy.eval()
    with torch.inference_mode():
        torch.testing.assert_close(restored.policy(x.clone())["action"], expected[:, 0])
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            """
import importlib.abc
import sys
import torch
from tensordict import TensorDict
from nexuml.core.export import load_inference_package

class InferenceOnly(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'isaaclab', 'isaacsim', 'omni'} or (
            sys.argv[4] == 'act' and fullname.split('.')[0] == 'lerobot'
        ):
            raise AssertionError(fullname)

sys.meta_path.insert(0, InferenceOnly())
inputs, expected = torch.load(sys.argv[1], weights_only=True)
policy, _, _ = load_inference_package(sys.argv[2])
observation = TensorDict(inputs, [1])[0]
state = policy.initialize_state()
with torch.inference_mode():
    for action in expected[0, :2]:
        output, state = policy.step(observation, state)
        torch.testing.assert_close(output['action'], action)
    batched = torch.stack([observation] * 3)
    output, state = policy.step(batched, policy.initialize_state(3))
    torch.testing.assert_close(output['action'], expected[0, 0].expand(3, -1))
    reset = policy.reset_state(state, torch.tensor([True, False, True]))
    output, _ = policy.step(batched, reset)
    torch.testing.assert_close(output['action'], expected[0, [0, 1, 0]])
    if sys.argv[3] == 'gpu':
        policy.to('cuda:0').eval()
        output, _ = policy.step(batched.to('cuda:0'), policy.initialize_state(3))
        torch.testing.assert_close(output['action'].cpu(), expected[0, 0].expand(3, -1))
""",
            str(example),
            str(output / "pipeline.package"),
            settings["accelerator"],
            "diffusion" if diffusion else "act",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.fixture
def forbid_network(monkeypatch):
    metadata = pytest.importorskip("lerobot.datasets.dataset_metadata")
    dataset = pytest.importorskip("lerobot.datasets.lerobot_dataset")
    hub = pytest.importorskip("huggingface_hub")
    datasets = pytest.importorskip("datasets")
    requests = pytest.importorskip("requests")

    def forbidden(*args, **kwargs):
        pytest.fail("network, Hub entrypoint or download-capable dataset constructor called")

    for module, names in (
        (metadata, ("snapshot_download", "sync_bucket", "get_safe_version")),
        (hub, ("snapshot_download", "hf_hub_download")),
        (datasets, ("load_dataset",)),
    ):
        for name in names:
            monkeypatch.setattr(module, name, forbidden)
    for name in ("repo_info", "list_repo_refs"):
        monkeypatch.setattr(hub.HfApi, name, forbidden)
    monkeypatch.setattr(dataset.LeRobotDataset, "__init__", forbidden)
    monkeypatch.setattr(requests.Session, "request", forbidden)
    monkeypatch.setattr(socket, "create_connection", forbidden)
    for name in ("connect", "connect_ex"):
        connect = getattr(socket.socket, name)

        def local_ipc(sock, address, connect=connect):
            if sock.family != socket.AF_UNIX:
                forbidden()
            return connect(sock, address)

        monkeypatch.setattr(socket.socket, name, local_ipc)


@pytest.mark.requires_optional("lerobot")
@pytest.mark.usefixtures("forbid_network")
class TestLocalLeRobot:
    def test_masked_transition_keeps_capture_time_and_splits_delta_windows(
        self, tmp_path, local_dataset
    ):
        from nexuml.data.export import export_data_module

        temporal = TemporalDatasetSpec(
            episode_key="episode_index",
            transition_valid_key="continuous",
            rate_hz=10,
            features={
                "observation.state": TensorFieldContract(shape=(2,), dtype="float32"),
                "action": TensorFieldContract(shape=(2,), dtype="float32"),
                "task": "text",
            },
        )
        splits = {"train": (0,)}
        source = _source(local_dataset, split_episodes=splits)
        spec = DatasetSpec(source=source, split_type="keep", temporal=temporal)
        output = tmp_path / "exported"

        def publish(flags):
            module = NexuDataCreator().build(DataSpec(datasets=[spec]))
            rows = module.dataset.meta
            assert rows is not None
            rows["timestamp"] = [0.0, 0.3, 0.4]
            rows["eligible"] = [False, True, False]
            rows["continuous"] = flags
            export_data_module(module, output, backend="lerobot")

        for flags, error in (
            ([0, 1, 0], "boolean transition"),
            ([True, True, False], "not sampled"),
        ):
            with pytest.raises(ValueError, match=error):
                publish(flags)
            assert not output.exists()
        publish([False, True, False])
        view = _source(
            output,
            split_episodes=splits,
            delta_timestamps={"action": (0.0, 0.1, 0.2), "observation.state": (-0.1, 0.0)},
        )
        frames = view.build()
        assert frames.meta["recorded_timestamp"].tolist() == [0.0, 0.3, 0.4]
        assert frames.meta["timestamp"].tolist() == pytest.approx([0.0, 0.1, 0.2])
        assert frames[0][1]["action_is_pad"].tolist() == [False, True, True]
        assert frames[1][0]["observation.state_is_pad"].tolist() == [True, False]
        assert frames[2][0]["observation.state_is_pad"].tolist() == [False, False]
        curated = view.model_copy(update={"imitation_eligible_key": "eligible"}).build()
        assert curated.meta["source_index"].tolist() == [1]

    def test_state_parity_splits_and_nested_views(self, local_dataset):
        dataset = _source(local_dataset).build()
        assert len(dataset) == 9
        assert dataset.data is None
        assert dataset.label_names == []
        assert dataset.num_classes == {}
        assert dataset.info["robot_type"] == "test-only"
        assert "origin" not in dataset.provenance
        assert dataset.provenance["split_episodes"] == {"train": (2,), "val": (0,), "test": (1,)}
        assert dataset.meta["index"].tolist() == list(range(9))
        assert dataset.meta["timestamp"].tolist() == pytest.approx([0, 0.1, 0.2] * 3)
        episode_sets = []
        for split, episode in (("train", 2), ("val", 0), ("test", 1)):
            view = dataset.get_split(split)
            episode_sets.append(set(view.meta["episode_index"]))
            assert len(view) == 3
            assert set(view.meta["task"]) == {f"test-task-{episode}"}
            assert set(view.meta["policy_revision"]) == {f"test-revision-{episode}"}
            for frame in range(3):
                x, y = view[frame]
                assert set(x.keys()) == {"observation.state"}
                assert set(y.keys()) == {"action"}
                torch.testing.assert_close(
                    x["observation.state"], torch.tensor([episode, frame]).float()
                )
                torch.testing.assert_close(
                    y["action"], torch.tensor([episode + 10, frame + 20]).float()
                )
            nested = view.take([2, 0]).take([1])
            torch.testing.assert_close(
                nested[0][0]["observation.state"], view[0][0]["observation.state"]
            )
            assert nested.meta.iloc[0]["source_index"] == episode * 3
        assert all(
            not a & b for index, a in enumerate(episode_sets) for b in episode_sets[index + 1 :]
        )

    def test_filtered_reader_index_is_not_global_index(self, local_dataset):
        dataset = _source(local_dataset, split_episodes={"train": (2,)}).build()
        assert dataset.meta["source_index"].tolist() == [0, 1, 2]
        assert dataset.meta["index"].tolist() == [6, 7, 8]
        torch.testing.assert_close(
            dataset.take([2, 0]).get_split("train")[0][0]["observation.state"],
            torch.tensor([2.0, 2.0]),
        )

    def test_native_temporal_windows_in_filtered_loader(self, local_dataset):
        source = _source(
            local_dataset,
            split_episodes={"train": (2,), "val": (0,)},
            delta_timestamps={"observation.state": (-0.1, 0, 0.1), "action": (0, 0.1)},
        )
        restored = restore_component(kind="data_source", value=lower_component(source))
        assert restored == source
        spec = DataSpec(
            datasets=[DatasetSpec(source=source, split_type="keep")] * 2,
            loader=LoaderSpec(batch_size=3, num_workers=0, shuffle_train=False),
        )
        module = NexuDataCreator().build(spec)
        module.setup()
        x, y = next(iter(module.train_dataloader()))
        torch.testing.assert_close(
            x["observation.state"],
            torch.tensor(
                [
                    [[2.0, 0], [2.0, 0], [2.0, 1]],
                    [[2.0, 0], [2.0, 1], [2.0, 2]],
                    [[2.0, 1], [2.0, 2], [2.0, 2]],
                ]
            ),
        )
        torch.testing.assert_close(
            x["observation.state_is_pad"],
            torch.tensor([[True, False, False], [False, False, False], [False, False, True]]),
        )
        torch.testing.assert_close(
            y["action"],
            torch.tensor(
                [[[12.0, 20], [12.0, 21]], [[12.0, 21], [12.0, 22]], [[12.0, 22], [12.0, 22]]]
            ),
        )
        torch.testing.assert_close(
            y["action_is_pad"], torch.tensor([[False, False], [False, False], [False, True]])
        )

    def test_temporal_offsets_must_match_source_fps(self, local_dataset):
        source = _source(local_dataset, delta_timestamps={"action": (0.05,)})
        with pytest.raises(ValueError, match="multiples"):
            source.build()

    def test_temporal_view_rejects_missing_frame_inside_episode(self, local_dataset):
        parquet = pytest.importorskip("pyarrow.parquet")
        compute = pytest.importorskip("pyarrow.compute")
        path = next(local_dataset.glob("data/*/*.parquet"))
        table = parquet.read_table(path)
        parquet.write_table(table.filter(compute.not_equal(table["index"], 7)), path)
        source = _source(local_dataset, delta_timestamps={"action": (0, 0.1)})
        with pytest.raises(ValueError, match="episode 2 has invalid frame indices"):
            source.build()

    def test_samples_clone_maintained_reader_tensors(self, local_dataset, monkeypatch):
        dataset = _source(local_dataset).build()
        get_item = dataset.reader.get_item
        captured = {}

        def capture(index):
            item = get_item(index)
            captured.update(item)
            return item

        monkeypatch.setattr(dataset.reader, "get_item", capture)
        x, y = dataset[0]
        for key, tensor in (("observation.state", x["observation.state"]), ("action", y["action"])):
            assert tensor.data_ptr() != captured[key].data_ptr()
            torch.testing.assert_close(tensor, captured[key])
            tensor.fill_(-100)
            assert not torch.any(captured[key] == -100)

    def test_declared_provenance_is_retained_not_inferred_as_labels(self, local_dataset):
        path = local_dataset / "meta/info.json"
        info = json.loads(path.read_text())
        info["provenance"] = {"origin": "synthetic-test", "policy_revision": "test-revision"}
        path.write_text(json.dumps(info))
        dataset = _source(local_dataset).build()
        assert dataset.info["provenance"] == info["provenance"]
        assert dataset.meta.iloc[0]["provenance"] == info["provenance"]
        assert dataset.meta.iloc[0]["episode_metadata"]["tasks"] == ["test-task-0"]
        assert dataset.label_names == []

    def test_normalization_uses_only_selected_training_episodes(self, local_dataset):
        source = _source(local_dataset, split_episodes={"train": (0, 2), "val": (1,)})
        dataset = source.build()
        stats = dataset.train_stats()["observation.state"]
        np.testing.assert_array_equal(stats["count"], [6])
        np.testing.assert_allclose(stats["mean"], [1, 1])
        selected = dataset.train_stats(episodes=[2])["observation.state"]
        np.testing.assert_array_equal(selected["count"], [3])
        np.testing.assert_allclose(selected["mean"], [2, 1])
        with pytest.raises(ValueError, match="training split"):
            dataset.train_stats(episodes=[1])
        single = _source(local_dataset).build().get_split("val")
        np.testing.assert_allclose(single.train_stats()["observation.state"]["mean"], [2, 1])
        selected_val_only = _source(local_dataset, split_episodes={"val": (1,)}).build()
        assert selected_val_only.train_stats() == {}

    def test_standard_creator_and_loader(self, local_dataset):
        spec = DataSpec(
            datasets=[
                DatasetSpec(source=_source(local_dataset), split_type="keep", modality="robot")
            ],
            input_shapes={"observation.state": [2]},
            feature_key="observation.state",
            targets=[TargetSpec(type="regression", key="action", num_outputs=2)],
            loader=LoaderSpec(batch_size=2, num_workers=0, shuffle_train=False),
        )
        module = NexuDataCreator().build(spec)
        module.setup()
        x, y = next(iter(module.train_dataloader()))
        torch.testing.assert_close(x["observation.state"], torch.tensor([[2.0, 0.0], [2.0, 1.0]]))
        torch.testing.assert_close(y["action"], torch.tensor([[12.0, 20.0], [12.0, 21.0]]))
        assert module.dataset.meta is not None
        assert set(module.dataset.meta["split"]) == {"train", "val", "test"}

    @pytest.mark.parametrize("fixture_name", ["local_dataset", "local_video_dataset"])
    def test_multisource_keep_preserves_pairs_and_filtered_nested_views(
        self, request, fixture_name, monkeypatch
    ):
        root = request.getfixturevalue(fixture_name)
        source = _source(root, split_episodes={"train": (2,), "val": (1,)})
        spec = DataSpec(
            datasets=[DatasetSpec(source=source, split_type="keep", modality="robot")] * 2,
            loader=LoaderSpec(batch_size=2, num_workers=0, shuffle_train=False),
        )
        module = NexuDataCreator().build(spec)
        module.setup()
        dataset = module.dataset
        assert isinstance(dataset, SuperDataset)
        assert len(dataset) == 12
        assert dataset.modality == "robot"
        assert dataset.label_names == []
        assert dataset.meta is not None
        assert set(dataset.meta["index"]) == set(range(3, 9))
        calls = []
        for name, child in dataset.meta_data_list.items():
            reader = getattr(child, "reader")
            get_item = reader.get_item

            def count_item(index, get_item=get_item, name=name):
                calls.append((name, index))
                return get_item(index)

            monkeypatch.setattr(reader, "get_item", count_item)

        x, y = next(iter(module.train_dataloader()))
        torch.testing.assert_close(x["observation.state"], torch.tensor([[2.0, 0.0], [2.0, 1.0]]))
        torch.testing.assert_close(y["action"], torch.tensor([[12.0, 20.0], [12.0, 21.0]]))
        assert len(calls) == 2  # One maintained reader call per sample, including video decoding.
        calls.clear()
        rows = dataset.get_split("train").take([5, 0, 3]).take([1, 0])
        assert rows.meta is not None
        assert rows.meta["index"].tolist() == [6, 8]
        assert rows.meta["source_index"].tolist() == [3, 5]
        assert rows.meta["source_dataset"].nunique() == 2
        for index, frame in enumerate((0, 2)):
            x, y = rows[index]
            assert y is not None
            torch.testing.assert_close(x["observation.state"], torch.tensor([2.0, float(frame)]))
            torch.testing.assert_close(y["action"], torch.tensor([12.0, float(frame + 20)]))
            sample_index = x["sample_index"]
            assert isinstance(sample_index, torch.Tensor)
            assert sample_index.item() == index
        assert calls == list(
            zip(rows.meta["source_dataset"], rows.meta["source_index"], strict=True)
        )

    @pytest.mark.parametrize("bad_source", [0, 1])
    @pytest.mark.parametrize("split_type", ["fit", "all"])
    def test_multisource_rejects_unsafe_split_before_merge(
        self, local_dataset, bad_source, split_type, monkeypatch
    ):
        datasets = [DatasetSpec(source=_source(local_dataset), split_type="keep") for _ in range(2)]
        datasets[bad_source] = DatasetSpec(source=_source(local_dataset), split_type=split_type)

        def forbidden(*args, **kwargs):
            pytest.fail("unsafe LeRobot split reached multisource merging")

        monkeypatch.setattr("nexuml.data.creator.SuperDataset", forbidden)
        with pytest.raises(ValueError, match="split_type='keep'"):
            NexuDataCreator().build_dataset(DataSpec(datasets=datasets))

    @pytest.mark.parametrize("split_type", ["fit", "all", "train"])
    def test_creator_rejects_overwritten_episode_splits(self, local_dataset, split_type):
        spec = DataSpec(
            datasets=[DatasetSpec(source=_source(local_dataset), split_type=split_type)]
        )
        with pytest.raises(ValueError, match="split_type='keep'"):
            NexuDataCreator().build_dataset(spec)

    def test_creator_source_shortcut_is_unsafe(self, local_dataset):
        with pytest.raises(ValueError, match="split_type='keep'"):
            NexuDataCreator().build_dataset(DataSpec(source=_source(local_dataset)))

    @pytest.mark.parametrize("split_type", ["fit", "all"])
    def test_direct_split_meta_rejects_overwritten_episode_splits(self, local_dataset, split_type):
        dataset = _source(local_dataset).build()
        assert dataset.meta is not None
        dataset.meta["split"] = split_type
        with pytest.raises(ValueError, match="split_type='keep'"):
            dataset.split_meta([0.7, 0.15, 0.15])

    @pytest.mark.parametrize("version", ["v2.1", "v3.1", None])
    def test_unsupported_schema(self, local_dataset, version):
        path = local_dataset / "meta/info.json"
        info = json.loads(path.read_text())
        info["codebase_version"] = version
        path.write_text(json.dumps(info))
        with pytest.raises(ValueError, match="only v3.0"):
            _source(local_dataset).build()

    def test_missing_selected_episode(self, local_dataset):
        with pytest.raises(ValueError, match="episodes.*absent.*99"):
            _source(local_dataset, split_episodes={"train": (99,)}).build()

    @pytest.mark.parametrize(
        "keys", [{"input_keys": ("missing.state",)}, {"action_key": "missing.action"}]
    )
    def test_missing_requested_key(self, local_dataset, keys):
        with pytest.raises(ValueError, match="Requested LeRobot key.*absent"):
            _source(local_dataset, **keys).build()

    def test_missing_shape_information(self, local_dataset):
        path = local_dataset / "meta/info.json"
        info = json.loads(path.read_text())
        del info["features"]["observation.state"]["shape"]
        path.write_text(json.dumps(info))
        with pytest.raises(ValueError, match="shape information"):
            _source(local_dataset).build()

    @pytest.mark.parametrize("dtype", ["string", "language"])
    def test_text_annotations_require_explicit_processing(self, local_dataset, dtype):
        path = local_dataset / "meta/info.json"
        info = json.loads(path.read_text())
        info["features"]["policy_revision"]["dtype"] = dtype
        path.write_text(json.dumps(info))
        with pytest.raises(ValueError, match="must be a tensor feature"):
            _source(local_dataset, input_keys=("policy_revision",)).build()

    @pytest.mark.parametrize(
        "pattern",
        [
            "meta/info.json",
            "meta/stats.json",
            "meta/tasks.parquet",
            "meta/episodes/*/*.parquet",
            "data/*/*.parquet",
        ],
    )
    def test_missing_local_files_never_download(self, local_dataset, pattern):
        for path in local_dataset.glob(pattern):
            path.unlink()
        with pytest.raises(FileNotFoundError, match="local LeRobot"):
            _source(local_dataset).build()

    def test_missing_root_never_downloads(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="never downloads"):
            _source(tmp_path / "missing").build()

    def test_selected_episode_missing_from_existing_data_shard(self, local_dataset):
        parquet = pytest.importorskip("pyarrow.parquet")
        compute = pytest.importorskip("pyarrow.compute")
        path = next(local_dataset.glob("data/*/*.parquet"))
        table = parquet.read_table(path)
        parquet.write_table(table.filter(compute.not_equal(table["episode_index"], 2)), path)
        with pytest.raises(FileNotFoundError, match="incomplete for episodes"):
            _source(local_dataset).build()

    def test_video_build_does_not_decode_frames(self, local_video_dataset, monkeypatch):
        reader_module = pytest.importorskip("lerobot.datasets.dataset_reader")

        def forbidden(*args, **kwargs):
            pytest.fail("build decoded a video or fetched a frame")

        monkeypatch.setattr(reader_module, "decode_video_frames", forbidden)
        monkeypatch.setattr(reader_module.DatasetReader, "get_item", forbidden)
        dataset = _source(
            local_video_dataset, input_keys=("observation.state", "observation.images.wrist")
        ).build()
        assert len(dataset.meta) == 9
        assert "observation.images.wrist" not in dataset.meta

    def test_actual_video_frame_action_timestamp_parity(self, local_video_dataset):
        dataset = _source(
            local_video_dataset, input_keys=("observation.state", "observation.images.wrist")
        ).build()
        for split, episode in (("train", 2), ("val", 0), ("test", 1)):
            view = dataset.get_split(split).take([2, 0])
            assert set(view.meta["episode_index"]) == {episode}
            for index, frame in enumerate((2, 0)):
                row = view.meta.iloc[index]
                direct = dataset.reader.get_item(int(row["source_index"]))
                x, y = view[index]
                torch.testing.assert_close(
                    x["observation.images.wrist"], direct["observation.images.wrist"]
                )
                torch.testing.assert_close(x["observation.state"], direct["observation.state"])
                torch.testing.assert_close(y["action"], direct["action"])
                assert x["observation.images.wrist"].shape == (3, 32, 32)
                assert x["observation.images.wrist"].mean().item() == pytest.approx(
                    (episode * 60 + frame * 10) / 255, abs=2 / 255
                )
                assert row["timestamp"] == pytest.approx(direct["timestamp"].item())
                assert row["timestamp"] == pytest.approx(frame / 10)

    @pytest.mark.parametrize("offsets", [(0.1,), (-0.1, 0.0, 0.1)])
    def test_video_window_keeps_time_axis_and_decodes_episode_edges(
        self, local_video_dataset, offsets
    ):
        key = "observation.images.wrist"
        dataset = _source(
            local_video_dataset,
            split_episodes={"train": (1,)},
            input_keys=(key,),
            delta_timestamps={key: offsets},
        ).build()
        x, y = dataset.take([2, 0]).take([0])[0]
        assert x[key].shape == (len(offsets), 3, 32, 32)
        expected = [max(0, min(2, 2 + round(offset * 10))) for offset in offsets]
        torch.testing.assert_close(
            x[key].mean(dim=(1, 2, 3)),
            torch.tensor([(60 + 10 * frame) / 255 for frame in expected]),
            atol=2 / 255,
            rtol=0,
        )
        assert x[f"{key}_is_pad"].tolist() == [offset > 0 for offset in offsets]
        assert y["action"].shape == (2,)

    def test_converted_lance_video_windows_match_standard_reader(
        self, local_video_dataset, tmp_path
    ):
        lance = pytest.importorskip("lerobot_lancedb")
        lancedb = pytest.importorskip("lancedb")
        convert = pytest.importorskip("lerobot_lancedb.convert").convert
        from nexuml.data.export import LanceBackend

        root = tmp_path / "lance"
        convert(out_dir=root, root=local_video_dataset)
        with pytest.raises(ValueError, match="Editing a LeRobot Lance dataset is unsupported"):
            LanceBackend().initialize(root, 1, {"features": (2,)})
        videos = lancedb.connect(root).open_table("videos")
        native_video = videos.search().select(["file_size"]).with_row_id(True).to_arrow()
        original_video = next(local_video_dataset.glob("videos/*/*/*.mp4")).read_bytes()
        assert native_video.num_rows == 1
        size = native_video["file_size"][0].as_py()
        row_id = native_video["_rowid"][0].as_py()
        blob = pytest.importorskip("lerobot_lancedb.reader").VIDEO_BLOB_COLUMN
        assert videos.fetch_blob_ranges(blob, [(row_id, 0, size)])[0].as_py() == original_video

        key = "observation.images.wrist"
        kwargs = {
            "input_keys": ("observation.state", key),
            "split_episodes": {"val": (0,), "train": (2,)},
            "delta_timestamps": {key: (-0.1, 0.0, 0.1), "action": (0.0, 0.1)},
        }
        source = _source(root, **kwargs)
        converted = source.build()
        standard = _source(local_video_dataset, **kwargs).build()
        canonical = lance.LanceDBDataset(
            root=root,
            episodes=[0, 2],
            delta_timestamps={key: [-0.1, 0.0, 0.1], "action": [0.0, 0.1]},
        )
        assert len(converted) == len(standard) == len(canonical) == 6
        for index in range(len(converted)):
            x, y = converted[index]
            ref_x, ref_y = standard[index]
            torch.testing.assert_close(x, ref_x, rtol=0, atol=2 / 255)
            torch.testing.assert_close(y, ref_y)
            torch.testing.assert_close(x[key], canonical[index][key])
            assert converted.meta.iloc[index]["task"] == standard.meta.iloc[index]["task"]
            assert converted.meta.iloc[index]["timestamp"] == pytest.approx(
                standard.meta.iloc[index]["timestamp"]
            )
        spec = DataSpec(
            datasets=[DatasetSpec(source=source, split_type="keep")] * 2,
            loader=LoaderSpec(batch_size=3, num_workers=1, shuffle_train=False),
        )
        module = NexuDataCreator().build(spec)
        module.setup()
        loader = module.train_dataloader()
        assert loader.multiprocessing_context.get_start_method() == "spawn"
        x, y = next(iter(loader))
        torch.testing.assert_close(x[key][2], converted[5][0][key])
        torch.testing.assert_close(y["action_is_pad"][2], converted[5][1]["action_is_pad"])

    @pytest.mark.parametrize("backend", ["lerobot", "lerobot_lance"])
    def test_native_lerobot_export_orders_raw_episodes_and_reopens(
        self, tmp_path, backend, monkeypatch
    ):
        if backend == "lerobot_lance":
            pytest.importorskip("lerobot_lancedb")
        from nexuml.data.export import export_data_module
        from nexuml.data.exported import ExportedDataset

        qualify_conversion = backend == "lerobot" and find_spec("lerobot_lancedb") is not None
        key = "observation.images.wrist"
        depth = "observation.depth"
        recorded = _write_dataset(tmp_path / "source", video=True, auxiliary=True)
        source = _source(
            recorded,
            input_keys=("observation.state", key, depth),
            split_episodes={"train": (0, 2), "val": (1,)},
        )
        temporal = TemporalDatasetSpec(
            episode_key="episode_index",
            split_group_key="policy_revision",
            embodiment_id="test-arm",
            rate_hz=10,
            features={
                "observation.state": TensorFieldContract(shape=(2,), dtype="float32"),
                key: TensorFieldContract(shape=(3, 32, 32), dtype="float32", modality="video"),
                "action": TensorFieldContract(
                    shape=(2,),
                    dtype="float32",
                    physical=PhysicalTensorContract(
                        units=("rad",),
                        frame="joint",
                        joints=("joint", "gripper"),
                        control_mode="absolute_position",
                        scale=(1.0,),
                    ),
                ),
                depth: TensorFieldContract(shape=(2, 2), dtype="float32", modality="depth"),
                "task": "text",
                "policy_revision": "text",
            },
        )
        spec = DataSpec(
            datasets=[DatasetSpec(source=source, split_type="keep", temporal=temporal)],
            loader=LoaderSpec(batch_size=2, num_workers=0),
        )
        module = NexuDataCreator().build(spec)
        output = tmp_path / "exported"
        if backend == "lerobot":
            config = tmp_path / "recording.yaml"
            ResolvedConfig.from_scenario(ScenarioSpec(name="recording", data=spec)).save(config)
            recipe = tmp_path / "recording.py"
            recipe.write_text(
                "from pathlib import Path\n"
                "from nexuml.core.config import ResolvedConfig\n"
                "def scenario(*, recording: Path):\n"
                "    return ResolvedConfig.load(recording).to_scenario()\n"
            )
            result = subprocess.run(
                [
                    sys.executable,
                    "-I",
                    "-m",
                    "nexuml",
                    "export-dataset",
                    "--scenario-file",
                    str(recipe),
                    "--param",
                    f"recording={config}",
                    "--backend",
                    backend,
                    "--split",
                    "train",
                    "--split",
                    "val",
                    "--output",
                    output.name,
                ],
                cwd=tmp_path,
                env={**os.environ, "HF_HUB_OFFLINE": "1"},
                capture_output=True,
                text=True,
                timeout=60,
            )
            assert result.returncode == 0, result.stdout + result.stderr
            assert f"Finalized dataset: {output}" in result.stdout
            assert "train: 2 episodes" in result.stdout
            assert "val: 1 episode" in result.stdout
        else:
            module.dataset = module.dataset.take(range(len(module.dataset) - 1, -1, -1))
            # Simulate one stalled video encoder; the first RGB frame must survive.
            put = queue.Queue.put
            stalled = False

            def put_frame(q, item, *args, **kwargs):
                nonlocal stalled
                if not stalled and isinstance(item, np.ndarray) and item.ndim == 3:
                    stalled = True
                    raise queue.Full
                return put(q, item, *args, **kwargs)

            with monkeypatch.context() as patch:
                patch.setattr(queue.Queue, "put", put_frame)
                export_data_module(module, output, backend=backend, splits=["train", "val"])
            assert stalled
        from nexuml.data.collection import _part, initialize_collection, resolve_collection

        contract = {
            "recipe_sha256": "test",
            "inputs": {
                "tasks": ["test-task-0", "test-task-1", "test-task-2"],
                "train_seed": 1,
                "test_seed": 100,
                "test_episodes": 1,
            },
        }
        if qualify_conversion:
            from nexuml_library.data.lerobot_export import convert_finalized_lerobot

            converted = tmp_path / "converted"
            original_convert = __import__("lerobot_lancedb.convert", fromlist=["convert"])
            with monkeypatch.context() as patch:

                def fail(**_kwargs):
                    raise RuntimeError("converter failed")

                patch.setattr(original_convert, "convert", fail)
                with pytest.raises(RuntimeError, match="converter failed"):
                    convert_finalized_lerobot(output, converted)
            assert not converted.exists()
            convert_finalized_lerobot(output, converted)
            with pytest.raises(ValueError, match="fresh"):
                convert_finalized_lerobot(output, converted)
            restored_native = ExportedDataset(output)
            restored_lance = ExportedDataset(converted)
            assert restored_native.extra["split_episodes"] == restored_lance.extra["split_episodes"]
            assert (
                restored_lance.extra["source_identity"]["content_sha256"]
                == restored_native.extra["content_sha256"]
            )
            pd.testing.assert_frame_equal(
                pd.read_parquet(output / "metadata.parquet"),
                pd.read_parquet(converted / "metadata.parquet"),
            )
            for index in range(len(restored_native)):
                for expected, actual in zip(
                    restored_native[index], restored_lance[index], strict=True
                ):
                    assert expected.keys() == actual.keys()
                    for field in expected.keys():
                        torch.testing.assert_close(expected[field], actual[field])
            reopened = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    "-c",
                    "from nexuml.data.exported import ExportedDataset; import sys; "
                    "d=ExportedDataset(sys.argv[1]); d[0]; d[len(d)-1]",
                    converted.as_posix(),
                ],
                env={**os.environ, "HF_HUB_OFFLINE": "1"},
                capture_output=True,
                text=True,
                timeout=180,
            )
            assert reopened.returncode == 0, reopened.stderr
            sidecar = output / "metadata.parquet"
            original_sidecar = sidecar.read_bytes()
            sidecar.write_bytes(original_sidecar + b"bad")
            with pytest.raises(ValueError, match="content_sha256"):
                convert_finalized_lerobot(output, tmp_path / "altered")
            sidecar.write_bytes(original_sidecar)
            from typer.testing import CliRunner
            from nexuml.cli.main import app

            rejected = CliRunner().invoke(
                app,
                [
                    "export-dataset",
                    "--from-lerobot",
                    str(output),
                    "--backend",
                    "lerobot_lance",
                    "--split",
                    "train",
                    "--output",
                    str(tmp_path / "rejected"),
                ],
            )
            assert rejected.exit_code != 0
            assert not (tmp_path / "rejected").exists()
        metadata = next(output.glob("meta/episodes/*/*.parquet"))
        original = metadata.read_bytes()
        episodes = pd.read_parquet(metadata)
        offsets = [f"videos/{key}/{end}_timestamp" for end in ("from", "to")]
        episodes.loc[1, offsets] = episodes.loc[0, offsets]
        episodes.to_parquet(metadata, index=False)
        with pytest.raises(ValueError, match="timestamp range"):
            initialize_collection(output, contract, 3)
        metadata.write_bytes(original)
        episodes = pd.read_parquet(metadata)
        episodes[f"stats/{key}/count"] = [[int(length)] for length in episodes["length"]]
        episodes.to_parquet(metadata, index=False)
        with pytest.raises(ValueError, match="episode statistics"):
            initialize_collection(output, contract, 3)
        # Non-streaming LeRobot writers report frame counts in both places.
        stats_file = output / "meta/stats.json"
        original_stats = stats_file.read_bytes()
        stats = json.loads(original_stats)
        stats[key]["count"] = [int(episodes["length"].sum())]
        stats_file.write_text(json.dumps(stats))
        frame_schema = _part(output, contract)[1]
        stats_file.write_bytes(original_stats)
        metadata.write_bytes(original)
        assert _part(output, contract)[1] != frame_schema
        if backend == "lerobot_lance":
            # A different fragment cannot satisfy the manifest's reference.
            fragment = next(output.glob("frames.lance/data/*.lance"))
            orphan = fragment.with_name("unreferenced.lance")
            fragment.rename(orphan)
            with pytest.raises(ValueError, match="payload"):
                initialize_collection(output, contract, 3)
            orphan.rename(fragment)
            episodes = pd.read_parquet(metadata)
            episodes[f"videos/{key}/file_index"] = 999
            episodes.to_parquet(metadata, index=False)
            with pytest.raises(ValueError, match="video payload"):
                initialize_collection(output, contract, 3)
            metadata.write_bytes(original)
        else:
            video = next(output.glob("videos/*/*/*.mp4"))
            original = video.read_bytes()
            video.write_bytes(original[:32])
            with pytest.raises(ValueError, match="video payload"):
                initialize_collection(output, contract, 3)
            video.write_bytes(original)
        version = initialize_collection(output, contract, 3)
        snapshot = resolve_collection(output, version)
        assert snapshot.parts[0].split_episodes == {"train": (0, 1), "val": (2,)}
        if qualify_conversion:
            from nexuml_library.data.lerobot_export import convert_finalized_lerobot

            converted_part = convert_finalized_lerobot(output, tmp_path / "converted-first-part")
            identity = ExportedDataset(converted_part).extra["source_identity"]
            assert identity["collection_version"] == version
            assert identity["part_sha256"] == snapshot.parts[0].digest
            config_file = output / "config.yaml"
            original_config = config_file.read_bytes()
            try:
                config_file.write_bytes(original_config + b"\n# modified after publication\n")
                with pytest.raises(ValueError, match="integrity"):
                    convert_finalized_lerobot(output, tmp_path / "damaged-parent", part=".")
            finally:
                config_file.write_bytes(original_config)
        native = _source(
            output, input_keys=source.input_keys, split_episodes={"train": (0, 1), "val": (2,)}
        ).build()
        assert native.info["splits"] == {"train": "0:2", "val": "2:3"}
        assert native.info["robot_type"] == "test-arm"
        assert native.meta["task"].tolist() == (
            ["test-task-0"] * 3 + ["test-task-2"] * 3 + ["test-task-1"] * 3
        )
        assert (
            native.meta["policy_revision"].tolist()
            == ["test-revision-0"] * 3 + ["test-revision-2"] * 3 + ["test-revision-1"] * 3
        )
        assert native.meta["timestamp"].tolist() == pytest.approx([0.0, 0.1, 0.2] * 3)
        assert native.temporal is not None
        assert native.meta[native.temporal.episode_key].tolist() == [0] * 3 + [1] * 3 + [2] * 3
        assert native.meta["recorded_episode_index"].tolist() == [0] * 3 + [2] * 3 + [1] * 3
        assert native.temporal.features["action"] == temporal.features["action"]
        assert (
            native.meta[native.temporal.split_group_key].tolist()
            == native.meta["policy_revision"].tolist()
        )
        with pytest.raises(ValueError, match="do not match the recorded NexuML splits"):
            _source(output, split_episodes={"train": (2,)}).build()

        restored = ExportedDataset(output)
        assert len(restored.extra["content_sha256"]) == 64
        restored[0]
        reader = restored._backend_reader
        expected, _ = restored[1]
        assert reader is not None and restored._backend_reader is reader
        reopened = pickle.loads(pickle.dumps(restored))
        assert reopened._backend_reader is None
        reopened[0]
        row, _ = reopened[1]
        torch.testing.assert_close(row[key], expected[key])
        original = source.build()
        for split in ("train", "val"):
            for index in range(3):
                x, y = restored.get_split(split)[index]
                ref_x, ref_y = original.get_split(split)[index]
                torch.testing.assert_close(x["observation.state"], ref_x["observation.state"])
                torch.testing.assert_close(x[key], ref_x[key], atol=5 / 255, rtol=0)
                torch.testing.assert_close(x[depth], ref_x[depth], atol=0, rtol=0)
                assert y is not None and ref_y is not None
                torch.testing.assert_close(y["action"], ref_y["action"])

        if qualify_conversion:
            from nexuml.data.collection import append_plan, publish_append, writer_guard
            from nexuml_library.data.lerobot_export import convert_finalized_lerobot

            appended_recording = _write_dataset(
                tmp_path / "new-source", video=True, auxiliary=True, family_prefix="append-family"
            )
            appended_source = source.model_copy(
                update={"root": str(appended_recording), "split_episodes": {"train": (0,)}}
            )
            appended_spec = spec.model_copy(
                update={
                    "datasets": [spec.datasets[0].model_copy(update={"source": appended_source})]
                }
            )
            with writer_guard(output):
                parent, manifest, part = append_plan(output, contract, 1)
                export_data_module(NexuDataCreator().build(appended_spec), part, backend="lerobot")
                latest = publish_append(output, parent, manifest, part, 1)
            current = resolve_collection(output)
            assert current.version == latest and resolve_collection(output, version) == snapshot
            with pytest.raises(
                ValueError, match="Multi-part collection requires --collection-part"
            ):
                convert_finalized_lerobot(output, tmp_path / "ambiguous")
            for selected, selector, index in (
                (output, ".", 0),
                (output, part.name, 1),
                (part, None, 1),
            ):
                target = tmp_path / f"converted-{selector or 'direct'}"
                converted = ExportedDataset(
                    convert_finalized_lerobot(selected, target, part=selector)
                )
                assert converted.extra["source_identity"]["collection_version"] == latest
                assert (
                    converted.extra["source_identity"]["part_sha256"] == current.parts[index].digest
                )
                pd.testing.assert_frame_equal(
                    pd.read_parquet(target / "metadata.parquet"),
                    pd.read_parquet(current.parts[index].root / "metadata.parquet"),
                )

        wrong_rate = temporal.model_copy(update={"rate_hz": 20})
        wrong = spec.model_copy(
            update={"datasets": [spec.datasets[0].model_copy(update={"temporal": wrong_rate})]}
        )
        failed = tmp_path / "failed"
        with pytest.raises(ValueError, match="not sampled at 20 Hz"):
            export_data_module(NexuDataCreator().build(wrong), failed, backend=backend)
        assert not failed.exists()

        video = (
            output / "videos.lance"
            if backend == "lerobot_lance"
            else next(output.glob("videos/*/*/*.mp4"))
        )
        video.rename(tmp_path / "missing-video")
        with pytest.raises(FileNotFoundError, match="Missing local LeRobot"):
            ExportedDataset(output)[0]

    def test_missing_video_never_downloads(self, local_video_dataset):
        for path in local_video_dataset.glob("videos/*/*/*.mp4"):
            path.unlink()
        with pytest.raises(FileNotFoundError, match="never downloads"):
            _source(local_video_dataset).build()

    @pytest.mark.parametrize("select_image", [False, True])
    def test_remote_image_cells_rejected_before_reader_construction(
        self, tmp_path, select_image, monkeypatch
    ):
        root = _write_dataset(tmp_path / "image", image=True)
        arrow = pytest.importorskip("pyarrow")
        parquet = pytest.importorskip("pyarrow.parquet")
        path = next(root.glob("data/*/*.parquet"))
        table = parquet.read_table(path)
        column = table.schema.get_field_index("observation.images.wrist")
        field = table.schema.field(column)
        remote_cells = arrow.array(
            [{"bytes": None, "path": "https://invalid.example/remote.png"}] * len(table),
            type=field.type,
        )
        parquet.write_table(table.set_column(column, field, remote_cells), path)

        def forbidden(*args, **kwargs):
            pytest.fail("image-backed dataset reached metadata/reader construction")

        metadata = pytest.importorskip("lerobot.datasets.dataset_metadata")
        reader = pytest.importorskip("lerobot.datasets.dataset_reader")
        monkeypatch.setattr(metadata.LeRobotDatasetMetadata, "__init__", forbidden)
        monkeypatch.setattr(reader.DatasetReader, "__init__", forbidden)
        keys = (
            ("observation.state", "observation.images.wrist")
            if select_image
            else ("observation.state",)
        )
        with pytest.raises(ValueError, match="Image-backed.*unsupported for offline ingestion"):
            _source(root, input_keys=keys).build()
