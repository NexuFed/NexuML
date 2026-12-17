"""LeRobot frame ingestion: real local v3 fixtures, no Hub or simulator access."""

from __future__ import annotations

import json
import os
import pickle
import socket
import subprocess
import sys
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
import torch
from pydantic import ValidationError
from tensordict import TensorDict

from nexuml.core.config import ResolvedConfig
from nexuml.core.serialization import lower_component, restore_component
from nexuml.core.types import (
    DataSpec,
    DatasetSpec,
    EpisodeSamplingSpec,
    LoaderSpec,
    PhysicalTensorContract,
    ScenarioSpec,
    TargetSpec,
    TemporalDatasetSpec,
    TensorFieldContract,
)
from nexuml.data.creator import NexuDataCreator
from nexuml.data.super_dataset import SuperDataset
from nexuml_library.data.lerobot import LeRobotDataSource, LeRobotEpisodeView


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


@pytest.mark.parametrize("weight", [-1.0, float("inf"), float("nan"), 0.0])
def test_episode_sampling_requires_finite_positive_mass(weight):
    with pytest.raises(ValidationError):
        EpisodeSamplingSpec(
            unit="episode", weights={"task": weight}, draws=1, seed=42, replacement="without"
        )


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
    episode_lengths: tuple[int, ...] = (3, 3, 3),
    first_episode_bias: float = 0.0,
) -> Path:
    dataset_class = pytest.importorskip("lerobot.datasets.lerobot_dataset").LeRobotDataset
    features = {
        "observation.state": {"dtype": "float32", "shape": (2,), "names": ["joint", "gripper"]},
        "action": {"dtype": "float32", "shape": (2,), "names": ["joint", "gripper"]},
        "policy_revision": {"dtype": "string", "shape": (1,), "names": None},
    }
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
        for episode, length in enumerate(episode_lengths):
            bias = first_episode_bias if episode == 0 else 0
            for frame in range(length):
                values = {
                    "observation.state": np.array([episode + bias, frame], dtype=np.float32),
                    "action": np.array([episode + 10 + bias, frame + 20], dtype=np.float32),
                    "task": f"test-task-{episode}",
                    "policy_revision": f"test-revision-{episode}",
                }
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


@pytest.mark.parametrize("lora", [False, True])
def test_native_act_fit_resume_and_export(local_video_dataset, tmp_path, forbid_network, lora):
    from lerobot.processor import TransitionKey
    from lightning.pytorch import Callback

    from nexuml.core.export import export_package
    from nexuml.core.serialization import lower_model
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
    from nexuml.training import local_fit, local_fit_manifest
    from nexuml.training.lightning import (
        NexuSession,
        create_runtime_artifacts_from_trainer_checkpoint,
    )
    from nexuml_library.action_adapters.adapters import DirectActionAdapter
    from nexuml_library.environments.isaaclab import IsaacBindings, IsaacLabEnvironment
    from nexuml_library.layers.model.lerobot_act import (
        ACTActionHeadLoRA,
        LeRobotACT,
        _LeRobotACTRuntime,
    )

    inputs = ("observation.state", "observation.images.wrist")
    source = _source(
        local_video_dataset, input_keys=inputs, delta_timestamps={"action": (0.0, 0.1)}
    )
    normalization = None
    if lora:
        source = source.model_copy(update={"split_episodes": {"train": (0, 2), "test": (1,)}})
        training_stats = source.build().train_stats()
        normalization = {
            f"{key}.{statistic}": tuple(training_stats[key][statistic].flatten().tolist())
            for key in (*inputs, "action")
            for statistic in ("mean", "std")
        }
    shapes = {inputs[0]: (2,), inputs[1]: (3, 32, 32)}
    contract = InteractionContract(
        observations={
            key: TensorFieldContract(shape=shape, dtype="float32") for key, shape in shapes.items()
        },
        actions={"action": TensorFieldContract(shape=(2,), dtype="float32")},
        action_space="continuous",
        control_period_s=0.1,
    )
    info_path = local_video_dataset / "meta" / "info.json"
    info = json.loads(info_path.read_text())
    info["provenance"] = {"interaction_contract": lower_model(contract)}
    info_path.write_text(json.dumps(info))
    scenario = ScenarioSpec(
        name="native_act_smoke",
        data=DataSpec(
            datasets=[DatasetSpec(source=source, split_type="keep")],
            input_shapes=shapes,
        ),
        interaction=InteractionSpec(
            environment=IsaacLabEnvironment(
                task="Synthetic-ACT",
                contract=contract,
                bindings=IsaacBindings(observations={key: (key,) for key in inputs}),
            )
        ),
        policy=PolicySpec(
            action_adapter=DirectActionAdapter(source_key="action_chunk"),
            action_chunk=ActionChunkSpec(output_key="action_chunk", horizon=2, replan_stride=2),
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
                            action_head_lora=ACTActionHeadLoRA(rank=1, alpha=2.0) if lora else None,
                            normalization_stats=normalization,
                        ),
                        keys_in=list(inputs),
                        keys_out=["action_chunk", "act_loss"],
                    )
                ]
            }
        ),
        training=TrainingSpec(max_epochs=2, batch_size=2, lr=1e-4, loss_keys={"act_loss": 1}),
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
    head = "stages.model.00_LeRobotACT.policy.model.action_head"
    weight_name = f"{head}.lora_b.weight" if lora else f"{head}.weight"
    if lora:
        assert {
            name for name, value in session.pipeline.named_parameters() if value.requires_grad
        } == {
            f"{head}.lora_a.weight",
            weight_name,
        }
        projection = session.pipeline.state_dict()[f"{head}.weight"].clone()
    initial = session.pipeline.state_dict()[weight_name].clone()
    session.fit()
    after_fit = session.pipeline.state_dict()[weight_name].cpu().clone()
    assert not torch.equal(initial, after_fit)
    if lora:
        torch.testing.assert_close(
            session.pipeline.state_dict()[f"{head}.weight"].cpu(), projection.cpu(), rtol=0, atol=0
        )
    saved = tmp_path / "act.ckpt"
    session.trainer.save_checkpoint(saved)
    resumed = NexuSession.from_trainer_checkpoint(saved, **settings)
    resumed.fit()
    assert resumed.trainer.global_step > session.trainer.global_step
    assert not torch.equal(after_fit, resumed.pipeline.state_dict()[weight_name].cpu())
    resumed.trainer.save_checkpoint(saved)

    resumed.pipeline.cpu().eval()
    frames = source.build().get_split("test")
    observation, targets = frames[2]
    assert targets is not None and targets["action_is_pad"].tolist() == [False, True]
    x, y = observation.unsqueeze(0), targets.unsqueeze(0)
    with torch.no_grad():
        ((_, _, act),) = resumed.pipeline.iter_layers()
        assert isinstance(act, _LeRobotACTRuntime)
        processed = act.normalizer(
            {
                TransitionKey.OBSERVATION: {key: x[key] for key in inputs},
                TransitionKey.ACTION: y["action"],
            }
        )
        native_loss, _ = act.policy(
            {
                **processed[TransitionKey.OBSERVATION],
                "action": processed[TransitionKey.ACTION],
                "action_is_pad": y["action_is_pad"],
            }
        )
        expected_loss = resumed.pipeline(x.clone(), y)[0]["act_loss"]
        torch.testing.assert_close(expected_loss, native_loss.expand_as(expected_loss))
        y["action"][0, 1] = -999.0
        torch.testing.assert_close(resumed.pipeline(x.clone(), y)[0]["act_loss"], expected_loss)
        expected = resumed.pipeline(x.clone(), None)[0]["action_chunk"]
        policy = resumed.runtime.policy
        assert policy is not None
        batch = cast(TensorDict, torch.stack([observation, observation]))
        first, state = policy.step(batch, policy.initialize_state((2,)))
        torch.testing.assert_close(first["action"], expected[0, 0].expand(2, 2))
        keep = state.clone()
        state = policy.reset_state(state, torch.tensor([True, False]))
        second, _ = policy.step(batch, state)
        torch.testing.assert_close(second["action"], expected[0])
        torch.testing.assert_close(keep["cursor"], torch.ones(2, dtype=torch.int64))

    view = LeRobotEpisodeView(
        source_revision=source.metadata_revision(), split="train", episodes=(2,)
    )
    weighted = scenario.model_copy(deep=True)
    weighted.data.datasets[0].source = source.model_copy(update={"episode_view": view})
    weighted.data.loader.episode_sampling = EpisodeSamplingSpec(
        unit="window", weights={"test-task-2": 1.0}, draws=2, seed=7, replacement="without"
    )
    initial_tensors = {
        name: tensor.detach().cpu().clone()
        for name, tensor in session.pipeline.state_dict().items()
    }
    trainable = (f"{head}.lora_a.weight", weight_name) if lora else (weight_name,)
    manifest = local_fit_manifest(weighted, initial_tensors, trainable_names=trainable)
    if lora:
        other = weighted.model_copy(deep=True)
        other_view = view.model_copy(update={"episodes": (0,)})
        other.data.datasets[0].source = source.model_copy(update={"episode_view": other_view})
        other.data.loader.episode_sampling = EpisodeSamplingSpec(
            unit="window", weights={"test-task-0": 1.0}, draws=2, seed=7, replacement="without"
        )
        assert local_fit_manifest(other, initial_tensors, trainable_names=trainable) == manifest
        incompatible = weighted.model_copy(deep=True)
        layer = incompatible.pipeline.stages["model"][0]
        incompatible.pipeline.stages["model"][0] = layer.model_copy(
            update={
                "component": layer.component.model_copy(
                    update={"action_head_lora": ACTActionHeadLoRA(rank=1, alpha=3.0)}
                )
            }
        )
        with pytest.raises(ValueError, match="approved base differs"):
            local_fit(
                trusted_recipe=incompatible,
                initial_tensors=initial_tensors,
                model_manifest=manifest,
                local_data=incompatible.data,
                trainable_names=trainable,
                budget={"steps": 1},
                seed=7,
            )
    stats = next(name for name in initial_tensors if ".train_stat_" in name)
    with pytest.raises(ValueError, match="installed immutable model buffers"):
        local_fit_manifest(
            weighted,
            {**initial_tensors, stats: initial_tensors[stats] + 1},
            trainable_names=trainable,
        )
    update = local_fit(
        trusted_recipe=weighted,
        initial_tensors=initial_tensors,
        model_manifest=manifest,
        local_data=weighted.data,
        trainable_names=trainable,
        budget={"steps": 1},
        seed=7,
    )
    assert update.metrics["optimizer_steps"] == 1
    assert update.metrics["consumed_windows"] == 2
    assert set(update.updated_tensors) == set(initial_tensors)
    for name in initial_tensors:
        assert torch.equal(update.updated_tensors[name], initial_tensors[name]) == (
            name not in trainable
        )
    independent = NexuSession.from_scenario(scenario, **settings)
    independent.pipeline.load_state_dict(update.updated_tensors, strict=True)
    independent_policy = independent.runtime.policy
    assert independent_policy is not None
    with torch.inference_mode():
        independently_predicted = independent_policy.eval()(x.clone())["action"]
    assert torch.isfinite(independently_predicted).all()

    example = tmp_path / "recorded-input.pt"
    torch.save((x.to_dict(), expected), example)
    output = tmp_path / "package"
    export_package(policy, output)
    local_video_dataset.rename(tmp_path / "recording-unavailable")
    restored = create_runtime_artifacts_from_trainer_checkpoint(saved, require_policy=True)
    assert restored.data_module is None and restored.policy is not None
    restored.policy.eval()
    with torch.inference_mode():
        torch.testing.assert_close(restored.policy(x.clone())["action"], expected[:, 0])
    from nexuml.evaluation.policy import load_offline_policy

    reconstructed = load_offline_policy(scenario, update.updated_tensors)
    with torch.inference_mode():
        torch.testing.assert_close(
            reconstructed.eval()(x.clone())["action"], independently_predicted
        )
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
        if fullname.split('.')[0] in {'isaaclab', 'isaacsim', 'omni', 'lerobot'}:
            raise AssertionError(fullname)

sys.meta_path.insert(0, InferenceOnly())
inputs, expected = torch.load(sys.argv[1], weights_only=True)
policy, _, _ = load_inference_package(sys.argv[2])
observation = TensorDict(inputs, [1])[0]
state = policy.initialize_state()
with torch.inference_mode():
    for action in expected[0]:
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
    def test_versioned_view_opens_only_authorized_episodes_and_preserves_window_edges(
        self, tmp_path, monkeypatch
    ):
        from nexuml_library.data import lerobot

        dataset = _write_dataset(tmp_path / "unequal", episode_lengths=(2, 3, 5))
        source = _source(
            dataset,
            split_episodes={"train": (1, 2), "val": (0,)},
            delta_timestamps={"action": (0, 0.1)},
        )
        view = LeRobotEpisodeView(
            source_revision=source.metadata_revision(), split="train", episodes=(1, 2)
        )
        reader = lerobot._open_frame_reader
        opened = []

        def observe(metadata, root, episodes, timestamps):
            opened.append(tuple(episodes))
            return reader(metadata, root, episodes, timestamps)

        monkeypatch.setattr(lerobot, "_open_frame_reader", observe)
        with pytest.raises(ValidationError, match="authorized source split"):
            _source(
                dataset,
                episode_view=LeRobotEpisodeView(
                    source_revision=view.source_revision, split="train", episodes=(0,)
                ),
            )
        stale = source.model_copy(
            update={"episode_view": view.model_copy(update={"source_revision": "e" * 64})}
        )
        with pytest.raises(ValueError, match="authorized view revision"):
            stale.build()
        with pytest.raises(ValueError, match="authorized view revision"):
            stale.episode_tasks("train")
        selected = source.model_copy(update={"episode_view": view})
        assert selected.episode_tasks("train") == {1: "test-task-1", 2: "test-task-2"}
        assert selected.episode_tasks("val") == {}
        assert source.episode_tasks("val") == {0: "test-task-0"}
        assert opened == []
        selected = restore_component(kind="data_source", value=lower_component(selected))
        assert isinstance(selected, LeRobotDataSource)
        local = selected.build()
        assert opened == [(1, 2)]
        assert local.provenance["episode_view"] == view.model_dump()
        assert local.meta is not None
        assert local.meta.groupby("episode_index").size().to_dict() == {1: 3, 2: 5}
        assert local.meta["split"].unique().tolist() == ["train"]
        assert set(local.meta["task"]) == {"test-task-1", "test-task-2"}
        _, end = local[2]
        assert end["action_is_pad"].tolist() == [False, True]
        assert end["action"][:, 0].tolist() == [11.0, 11.0]
        _, start = local[3]
        assert start["action_is_pad"].tolist() == [False, False]
        assert start["action"][:, 0].tolist() == [12.0, 12.0]

    def test_view_stats_and_train_windows_ignore_held_out_values(self, tmp_path):
        def selected(label, held_out_bias):
            root = _write_dataset(
                tmp_path / label, episode_lengths=(2, 3, 5), first_episode_bias=held_out_bias
            )
            source = _source(root, split_episodes={"train": (1, 2), "val": (0,)})
            view = LeRobotEpisodeView(
                source_revision=source.metadata_revision(), split="train", episodes=(2,)
            )
            return source.model_copy(update={"episode_view": view}).build()

        left, right = selected("baseline", 0), selected("held-out-change", 100)
        assert left.provenance["episode_view"] != right.provenance["episode_view"]
        first, second = left.train_stats(), right.train_stats()
        assert first["observation.state"]["mean"][0] == 2.0
        for feature in first:
            for stat in first[feature]:
                np.testing.assert_array_equal(first[feature][stat], second[feature][stat])
        assert len(left) == len(right) == 5
        for index in range(len(left)):
            for before, after in zip(left[index], right[index], strict=True):
                torch.testing.assert_close(before, after, rtol=0, atol=0)

    def test_episode_and_window_quotas_drive_the_training_loader(self, tmp_path):
        root = _write_dataset(tmp_path / "sampling", episode_lengths=(2, 3, 5))
        source = _source(root, split_episodes={"train": (1, 2), "val": (0,)})
        view = LeRobotEpisodeView(
            source_revision=source.metadata_revision(), split="train", episodes=(1, 2)
        )
        selected = source.model_copy(update={"episode_view": view})

        def visits(unit, replacement, shortfall="error", weights=None, draws=3):
            sampling = EpisodeSamplingSpec(
                unit=unit,
                weights=weights or {"test-task-2": 1.0, "test-task-1": 1.0, "test-task-0": 0.0},
                draws=draws,
                seed=11,
                replacement=replacement,
                shortfall=shortfall,
            )
            module = NexuDataCreator().build(
                DataSpec(
                    datasets=[DatasetSpec(source=selected, split_type="keep")],
                    loader=LoaderSpec(batch_size=4, episode_sampling=sampling),
                )
            )
            module.setup()
            return torch.cat([x["observation.state"] for x, _ in module.train_dataloader()])

        episodes = visits("episode", "with")
        window_rows = visits("window", "without")
        assert episodes[:, 0].long().bincount().tolist() == [0, 6, 5]
        assert window_rows[:, 0].long().bincount().tolist() == [0, 2, 1]
        assert episodes[episodes[:, 0] == 1, 1].tolist() == [0, 1, 2, 0, 1, 2]
        assert len(set(map(tuple, window_rows.tolist()))) == 3
        torch.testing.assert_close(episodes, visits("episode", "with"))
        with pytest.raises(ValueError, match="without replacement"):
            visits("episode", "without")
        assert visits("episode", "without", "allow")[:, 0].long().bincount().tolist() == [0, 3, 5]
        with pytest.raises(ValueError, match="No eligible window"):
            visits("window", "with", weights={"test-task-1": 1.0, "test-task-0": 0.001})
        tied = visits(
            "window", "without", weights={"test-task-2": 0.1, "test-task-1": 0.3}, draws=2
        )
        assert tied[:, 0].tolist() == [1, 1]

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

    @pytest.mark.parametrize(("column", "offset"), [("frame_index", 1), ("timestamp", 0.1)])
    def test_curated_windows_require_complete_raw_episodes(self, local_dataset, column, offset):
        parquet = pytest.importorskip("pyarrow.parquet")
        compute = pytest.importorskip("pyarrow.compute")
        path = next(local_dataset.glob("data/*/*.parquet"))
        table = parquet.read_table(path)
        field = table.schema.field(column)
        shifted = compute.add(table[column], offset).cast(field.type)
        parquet.write_table(
            table.set_column(table.schema.get_field_index(column), field, shifted), path
        )
        source = _source(
            local_dataset,
            delta_timestamps={"action": (0.0, 0.1)},
            imitation_eligible_key="eligible",
        )
        with pytest.raises(ValueError, match="must be complete before curation"):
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
    def test_native_lerobot_export_orders_raw_episodes_and_reopens(self, tmp_path, backend):
        if backend == "lerobot_lance":
            pytest.importorskip("lerobot_lancedb")
        from nexuml.data.export import export_data_module
        from nexuml.data.exported import ExportedDataset

        key = "observation.images.wrist"
        depth = "observation.depth"
        recorded = _write_dataset(tmp_path / "source", video=True, auxiliary=True)
        source = _source(recorded, input_keys=("observation.state", key, depth))
        temporal = TemporalDatasetSpec(
            episode_key="episode_index",
            split_group_key="policy_revision",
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
            result = subprocess.run(
                [
                    sys.executable,
                    "-I",
                    "-m",
                    "nexuml",
                    "export-dataset",
                    "--config",
                    str(config),
                    "--backend",
                    backend,
                    "--split",
                    "train",
                    "--split",
                    "val",
                    "--output",
                    str(output),
                ],
                env={**os.environ, "HF_HUB_OFFLINE": "1"},
                capture_output=True,
                text=True,
                timeout=60,
            )
            assert result.returncode == 0, result.stdout + result.stderr
        else:
            module.dataset = module.dataset.take(range(len(module.dataset) - 1, -1, -1))
            export_data_module(module, output, backend=backend, splits=["train", "val"])
        native = _source(
            output, input_keys=source.input_keys, split_episodes={"train": (0,), "val": (1,)}
        ).build()
        assert native.info["splits"] == {"train": "0:1", "val": "1:2"}
        assert native.meta["task"].tolist() == ["test-task-2"] * 3 + ["test-task-0"] * 3
        assert (
            native.meta["policy_revision"].tolist()
            == ["test-revision-2"] * 3 + ["test-revision-0"] * 3
        )
        assert native.meta["timestamp"].tolist() == pytest.approx([0.0, 0.1, 0.2] * 2)
        assert native.temporal is not None
        assert native.meta[native.temporal.episode_key].tolist() == [0] * 3 + [1] * 3
        assert native.meta["recorded_episode_index"].tolist() == [2] * 3 + [0] * 3
        assert native.temporal.features["action"] == temporal.features["action"]
        assert (
            native.meta[native.temporal.split_group_key].tolist()
            == native.meta["policy_revision"].tolist()
        )
        with pytest.raises(ValueError, match="do not match the recorded NexuML splits"):
            _source(output, split_episodes={"train": (1,)}).build()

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
