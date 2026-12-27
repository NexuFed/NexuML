"""Tests for nexuml.core.export and data/export/runner."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from hashlib import file_digest
from pathlib import Path
from typing import Any

import pytest
import torch
from tensordict import TensorDict

from nexuml import NnModuleLayer, nn_module
from nexuml.core.compiler import compile
from nexuml.core.export import (
    _discover_pipeline_module_packages,
    export_onnx,
    export_package,
    export_safetensors,
    infer,
    load_package,
    load_weights,
)
from nexuml.core.types import (
    CheckpointLoadSpec,
    LayerSpec,
    PipelineSpec,
    ScenarioSpec,
    TensorFieldContract,
    TrainingSpec,
)
from nexuml.data.export.runner import export_data_module
from nexuml.training.lightning import create_data_module_from_spec
from nexuml_library.layers.model.linear_encoder import LinearEncoder
from nexuml_library.scenarios.data.synthetic import synthetic_vector_data


def _make_simple_scenario() -> ScenarioSpec:
    return ScenarioSpec(
        name="test_export",
        pipeline=PipelineSpec(
            stages={
                "encode": [
                    LayerSpec(
                        component=LinearEncoder(hidden_dims=[8], output_dim=4),
                        keys_in=["features"],
                        keys_out=["latent"],
                    ),
                ],
                "decode": [
                    LayerSpec(
                        component=LinearEncoder(hidden_dims=[8], output_dim=16),
                        keys_in=["latent"],
                        keys_out=["reconstructed"],
                    ),
                ],
            }
        ),
        training=TrainingSpec(max_epochs=1, batch_size=4, loss_keys={"reconstruction_loss": 1.0}),
        data=synthetic_vector_data(feature_shape=(16,), num_samples=32),
    )


@pytest.fixture
def compiled_pipeline(tmp_path):
    scenario = _make_simple_scenario()
    return compile(scenario)


def test_export_package_and_reload(compiled_pipeline, tmp_path):
    export_dir = tmp_path / "exported"
    export_package(compiled_pipeline, export_dir)
    assert (export_dir / "pipeline.package").exists()

    loaded, config, metadata = load_package(export_dir)
    assert loaded is not None
    assert metadata.get("schema_version") == 2


def test_load_package_remaps_unavailable_cuda_storage(compiled_pipeline, tmp_path, monkeypatch):
    # Simulate tensors outside module parameters/buffers retaining the training device.
    monkeypatch.setattr("torch.package.package_exporter.location_tag", lambda _: "cuda:999")
    export_package(compiled_pipeline, tmp_path)
    loaded, _, _ = load_package(tmp_path / "pipeline.package")
    assert next(loaded.parameters()).device.type == "cpu"
    torch.testing.assert_close(loaded.state_dict(), compiled_pipeline.state_dict())


def test_strict_checkpoint_load_checks_only_selected_tensors(compiled_pipeline, tmp_path):
    pipeline = compiled_pipeline
    before = {key: value.clone() for key, value in pipeline.state_dict().items()}
    updated = {key: value + 1 for key, value in before.items() if key.startswith("stages.encode.")}
    path = tmp_path / "source.pt"
    torch.save(updated, path)
    selection = CheckpointLoadSpec(
        include=["stages.encode.*"], allow_missing=False, allow_shape_mismatch=False
    )
    report = load_weights(pipeline, path, checkpoint=selection, freeze_loaded=True)
    assert set(report.matched) == updated.keys()
    assert not report.missing
    torch.testing.assert_close(pipeline.state_dict(), {**before, **updated})
    for key, value in pipeline.named_parameters():
        assert value.requires_grad == (key not in updated)

    for changed, message in (
        ({"stages.encode.unknown": torch.zeros(1)}, "unexpected"),
        ({next(iter(updated)): next(iter(updated.values())).double()}, "Dtype mismatch"),
    ):
        torch.save({**updated, **changed}, path)
        with pytest.raises(ValueError, match=message):
            load_weights(pipeline, path, checkpoint=selection)
        torch.testing.assert_close(pipeline.state_dict(), {**before, **updated})

    with pytest.raises(ValueError, match="selects no target tensors"):
        load_weights(
            pipeline, path, include=["*unknown*"], allow_missing=False, allow_shape_mismatch=False
        )


def test_strict_checkpoint_load_rejects_partial_tied_parameter(compiled_pipeline, tmp_path):
    pipeline = compiled_pipeline
    tied = torch.nn.Parameter(torch.zeros(1))
    pipeline.register_parameter("shared_a", tied)
    pipeline.register_parameter("shared_b", tied)
    path = tmp_path / "tied.pt"
    torch.save({"shared_a": torch.ones(1)}, path)
    with pytest.raises(ValueError, match="conflicts for tied tensors"):
        load_weights(
            pipeline, path, include=["shared_a"], allow_missing=False, allow_shape_mismatch=False
        )
    torch.testing.assert_close(tied, torch.zeros(1))


def test_parent_inventory_counts_identity_and_distinguishes_buffers(compiled_pipeline, tmp_path):
    from nexuml.core.serialization import lower_model

    pipeline = compiled_pipeline
    stage = pipeline.stages["encode"]
    tied = torch.nn.Parameter(torch.ones(3))
    stage.register_parameter("shared_a", tied)
    stage.register_parameter("shared_b", tied)
    stage.register_buffer("running", torch.zeros(2))
    path = tmp_path / "parent.ckpt"
    torch.save(
        {
            "pytorch-lightning_version": "test",
            "state_dict": {f"pipeline.{k}": v + 1 for k, v in pipeline.state_dict().items()},
            "optimizer_states": [],
            "loops": {},
            "global_step": 1,
            "epoch": 0,
            "hyper_parameters": {"scenario": lower_model(pipeline.resolved_config)},
        },
        path,
    )
    selection = CheckpointLoadSpec(
        include=["stages.encode.*"],
        allow_missing=False,
        allow_shape_mismatch=False,
        freeze_loaded=True,
        require_trainer_checkpoint=True,
    )
    before = {name: tensor.clone() for name, tensor in pipeline.state_dict().items()}
    with pytest.raises(ValueError, match="exclude selects no target tensors"):
        load_weights(pipeline, path, checkpoint=selection, exclude=["stages.unknown.*"])
    torch.testing.assert_close(pipeline.state_dict(), before)
    report = load_weights(pipeline, path, checkpoint=selection)
    inventory = report.stage_inventory
    assert inventory is not None
    tensors = inventory["stages"]["encode"]["tensors"]
    assert tensors["stages.encode.running"] == {
        "kind": "buffer",
        "shape": [2],
        "dtype": "torch.float32",
        "state": "selected",
    }
    assert all(
        item["state"] == "retained" for item in inventory["stages"]["decode"]["tensors"].values()
    )
    assert ["stages.encode.shared_a", "stages.encode.shared_b"] in inventory["alias_groups"]
    assert tensors["stages.encode.shared_a"]["trainable"] is False
    counts = inventory["parameter_elements"]
    assert counts["total"] == sum(p.numel() for p in pipeline.parameters())
    assert counts["frozen"] == sum(p.numel() for p in pipeline.parameters() if not p.requires_grad)
    assert counts["trainable"] + counts["frozen"] == counts["total"]
    assert "stage_inventory" not in report.to_dict()


@pytest.mark.parametrize("both_selected", [False, True])
def test_strict_checkpoint_rejects_distinct_shared_storage(
    compiled_pipeline, tmp_path, both_selected
):
    pipeline = compiled_pipeline
    stage = pipeline.stages["encode"]
    first = torch.nn.Parameter(torch.ones(3))
    second = torch.nn.Parameter(first.detach())
    stage.register_parameter("shared_a", first)
    stage.register_parameter("shared_b", second)
    before = {name: tensor.clone() for name, tensor in pipeline.state_dict().items()}
    path = tmp_path / "source.pt"
    source = {"stages.encode.shared_a": torch.full((3,), 2.0)}
    if both_selected:
        source["stages.encode.shared_b"] = torch.full((3,), 3.0)
    torch.save(source, path)
    with pytest.raises(ValueError, match="distinct tensors sharing storage"):
        load_weights(
            pipeline,
            path,
            include=list(source),
            allow_missing=False,
            allow_shape_mismatch=False,
        )
    torch.testing.assert_close(pipeline.state_dict(), before)


def test_parent_initialization_and_child_resume_use_separate_optimizer_state(tmp_path):
    from nexuml.training.lightning import NexuSession
    from nexuml_library.scenarios.asd.synthetic_linear_ae import (
        synthetic_linear_ae_reconstruction,
    )

    parent = synthetic_linear_ae_reconstruction(
        feature_shape=(8,), num_samples=32, hidden_dims=[4], batch_size=4, max_epochs=2
    )
    assert isinstance(parent.training, TrainingSpec)
    parent.training.seed = 17
    parent.training.max_steps = 1
    parent.data.input_contracts = {"features": TensorFieldContract(shape=(8,), dtype="float32")}
    settings: dict[str, Any] = dict(
        accelerator="cpu", devices=1, enable_loggers=False, enable_progress_bar=False
    )
    trained = NexuSession(parent, log_dir=tmp_path / "parent", **settings).fit()
    parent_path = tmp_path / "parent.ckpt"
    trained.trainer.save_checkpoint(parent_path)
    with parent_path.open("rb") as stream:
        digest = file_digest(stream, "sha256").hexdigest()

    child = parent.model_copy(deep=True)
    child.name = "child"
    assert isinstance(child.training, TrainingSpec)
    child.training.seed = 73
    child.training.max_steps = 2
    initial = NexuSession(child, log_dir=tmp_path / "child", **settings)
    initial_state = initial.pipeline.state_dict()
    child.checkpoint = CheckpointLoadSpec(
        source=str(parent_path),
        include=["stages.Encoder.*"],
        allow_missing=False,
        allow_shape_mismatch=False,
        freeze_loaded=True,
        require_trainer_checkpoint=True,
    )
    incompatible = child.model_copy(deep=True)
    incompatible.data.input_contracts["features"] = TensorFieldContract(
        shape=(8,), dtype="float32", rate_hz=25
    )
    rejected = compile(incompatible)
    before_attempt = {key: value.clone() for key, value in rejected.state_dict().items()}
    with pytest.raises(ValueError, match="different 'features' contract"):
        load_weights(rejected, parent_path, checkpoint=child.checkpoint)
    torch.testing.assert_close(rejected.state_dict(), before_attempt)
    child_session = NexuSession(child, log_dir=tmp_path / "child", **settings)
    inventory = child_session.lightning_module.hparams["runtime_metadata"]["stage_inventory"]
    assert inventory["stages"]["Encoder"]["parameter_elements"]["frozen"] > 0
    parent_state = trained.pipeline.state_dict()
    torch.testing.assert_close(
        child_session.pipeline.state_dict(),
        {
            key: parent_state[key] if key.startswith("stages.Encoder.") else value
            for key, value in initial_state.items()
        },
    )
    child_session.fit()
    assert child_session.trainer.global_step == 2
    child_path = tmp_path / "child.ckpt"
    child_session.trainer.save_checkpoint(child_path)
    with parent_path.open("rb") as stream:
        assert file_digest(stream, "sha256").hexdigest() == digest
    parent_path.unlink()
    extended = child.model_copy(deep=True)
    assert isinstance(extended.training, TrainingSpec)
    extended.training.max_steps = 3
    resumed = NexuSession.from_trainer_checkpoint(
        child_path, scenario=extended, log_dir=tmp_path / "child", **settings
    ).fit()
    assert resumed.trainer.global_step == 3
    assert resumed.lightning_module.hparams["runtime_metadata"]["parent_checkpoint"] == {
        "source": str(parent_path),
        "sha256": digest,
        "global_step": 1,
        "scenario": parent.name,
        "training_mode": "offline",
    }
    assert resumed.lightning_module.hparams["runtime_metadata"]["stage_inventory"] == inventory


def test_export_safetensors(compiled_pipeline, tmp_path):
    path = tmp_path / "model.safetensors"
    export_safetensors(compiled_pipeline, path)
    assert path.exists()
    manifest = path.with_suffix(".json")
    data = json.loads(manifest.read_text())
    data["parent_checkpoint"] = {"source": "unverified.ckpt"}
    manifest.write_text(json.dumps(data))
    report = load_weights(compiled_pipeline, path)
    assert report.matched and report.parent_checkpoint is None


@pytest.mark.requires_optional("onnxscript")
def test_export_onnx(compiled_pipeline, tmp_path):
    path = tmp_path / "model.onnx"
    export_onnx(
        compiled_pipeline,
        path,
        input_key="features",
        output_key="reconstructed",
    )
    assert path.exists()


@pytest.mark.requires_optional("onnxscript")
def test_export_onnx_uses_dataset_source_shape(monkeypatch, tmp_path):
    scenario = _make_simple_scenario()
    scenario = scenario.model_copy(
        update={"data": scenario.data.model_copy(update={"input_shapes": {}})}
    )
    pipeline = compile(scenario)
    captured = {}

    def capture_input(_wrapper, args, _path, **_kwargs):
        captured["shape"] = tuple(args[0].shape)

    monkeypatch.setattr(torch.onnx, "export", capture_input)
    export_onnx(pipeline, tmp_path / "model.onnx")

    assert captured["shape"] == (1, 16)


def test_infer(compiled_pipeline):
    x = TensorDict({"features": torch.randn(1, 16)}, batch_size=[1])
    x_out = infer(compiled_pipeline, x)
    assert "reconstructed" in x_out.keys()


def test_export_data_module_numpy(tmp_path):
    scenario = _make_simple_scenario()
    data_module = create_data_module_from_spec(scenario)
    export_dir = export_data_module(
        data_module,
        tmp_path / "exported_data",
        backend="numpy",
        splits=["train"],
    )
    assert (export_dir / "config.yaml").exists()


@pytest.mark.parametrize("backend", ["lance", "lerobot", "lerobot_lance"])
def test_local_backends_reject_remote_destination_before_loading_data(backend, monkeypatch):
    module = create_data_module_from_spec(_make_simple_scenario())

    def forbidden(*_args):
        pytest.fail("A local-only export cannot open the data module for an S3 destination")

    monkeypatch.setattr(module, "setup", forbidden)
    with pytest.raises(ValueError, match="S3 dataset export currently supports.*webdataset"):
        export_data_module(module, "s3://unused/recording", backend=backend)


def test_export_data_module_lance_roundtrip(tmp_path):
    lancedb = pytest.importorskip("lancedb")
    from nexuml.data.exported import ExportedDataset

    data_module = create_data_module_from_spec(_make_simple_scenario())
    expected_x, expected_y = _expected_first_train_sample(data_module)

    def transform(x, y):
        x["observation.state"] = x["features"].reshape(-1, 2, 8)
        x["observation%2Estate"] = x["features"][:, 0] > 0
        x["observation.valid"] = x["features"][:, :2] > 0
        return x, y

    out = tmp_path / "exported"
    batches = iter((False, True))

    def malformed(x, y):
        x, y = transform(x, y)
        if next(batches):
            x["observation.state"] = x["observation.state"][:, :1]
        return x, y

    with pytest.raises(ValueError, match="shape changed"):
        export_data_module(data_module, out, backend="lance", splits=["train"], transform=malformed)
    assert not out.exists()
    assert not list(tmp_path.iterdir())

    export_data_module(data_module, out, backend="lance", splits=["train"], transform=transform)
    native = lancedb.connect(out).open_table("samples")
    assert data_module._train_ds is not None
    assert native.count_rows() == len(data_module._train_ds)
    restored = ExportedDataset(out)
    x, y = restored.get_split("train").take([2, 0])[1]
    torch.testing.assert_close(x["features"], expected_x["features"])
    torch.testing.assert_close(x["observation.state"], expected_x["features"].reshape(2, 8))
    torch.testing.assert_close(x["observation%2Estate"], expected_x["features"][0] > 0)
    torch.testing.assert_close(x["observation.valid"], expected_x["features"][:2] > 0)
    torch.testing.assert_close(y, expected_y)

    with pytest.raises(FileExistsError, match="destination is not empty"):
        export_data_module(data_module, out, backend="lance", splits=["train"])


def _expected_first_train_sample(data_module):
    data_module.setup()
    return data_module._train_ds[0]


def _assert_exported_labels_match(
    sample: dict[str, torch.Tensor],
    expected_y: TensorDict | None,
    label_prefix: str = "label__",
) -> None:
    """Assert every expected label is present in the exported sample under the prefixed key.

    Derives the exported label key from ``expected_y`` rather than hardcoding a
    specific target name, so the roundtrip assertion stays valid if the synthetic
    dataset's label set changes.
    """
    if expected_y is None:
        return
    for label_key in expected_y.keys():
        exported_key = f"{label_prefix}{label_key}"
        assert exported_key in sample, f"missing exported label key {exported_key!r}"
        expected = expected_y[label_key]
        assert isinstance(expected, torch.Tensor)
        assert torch.equal(sample[exported_key], expected)


def test_export_data_module_numpy_mmap_roundtrip(tmp_path):
    from nexuml.data.export.numpy_mmap import NumpyMmapBackend

    scenario = _make_simple_scenario()
    data_module = create_data_module_from_spec(scenario)
    expected_x, expected_y = _expected_first_train_sample(data_module)

    export_dir = export_data_module(
        data_module,
        tmp_path / "exported_data",
        backend="numpy_mmap",
        splits=["train"],
    )

    sample = NumpyMmapBackend.load_sample(export_dir, 0)
    assert torch.equal(sample["features"], expected_x["features"])
    _assert_exported_labels_match(sample, expected_y)


def test_export_data_module_torch_roundtrip(tmp_path):
    from nexuml.data.export.torch_files import TorchBackend

    scenario = _make_simple_scenario()
    data_module = create_data_module_from_spec(scenario)
    expected_x, expected_y = _expected_first_train_sample(data_module)

    export_dir = export_data_module(
        data_module,
        tmp_path / "exported_data",
        backend="torch",
        splits=["train"],
    )

    sample = TorchBackend.load_sample(export_dir, 0)
    assert torch.equal(sample["features"], expected_x["features"])
    _assert_exported_labels_match(sample, expected_y)


def test_export_data_module_tensordict_memmap_roundtrip(tmp_path):
    from nexuml.data.export.tensordict_memmap import TensorDictMemmapBackend

    scenario = _make_simple_scenario()
    data_module = create_data_module_from_spec(scenario)
    expected_x, expected_y = _expected_first_train_sample(data_module)

    export_dir = export_data_module(
        data_module,
        tmp_path / "exported_data",
        backend="tensordict_memmap",
        splits=["train"],
    )

    sample = TensorDictMemmapBackend.load_sample(export_dir, 0)
    assert torch.equal(sample["features"], expected_x["features"])
    _assert_exported_labels_match(sample, expected_y)


def test_export_data_module_webdataset_roundtrip(tmp_path):
    from nexuml.data.export.webdataset import WebDatasetBackend

    scenario = _make_simple_scenario()
    data_module = create_data_module_from_spec(scenario)
    expected_x, expected_y = _expected_first_train_sample(data_module)

    export_dir = export_data_module(
        data_module,
        tmp_path / "exported_data",
        backend="webdataset",
        splits=["train"],
    )

    sample = WebDatasetBackend.load_sample(export_dir, 0)
    # The label key is stored losslessly (npy encoding); the "features" key goes
    # through lossy audio (wav) encoding since the dataset's default modality is
    # "audio", so only shape/finiteness is asserted for it.
    assert sample["features"].numel() == expected_x["features"].numel()
    assert torch.isfinite(sample["features"]).all()
    _assert_exported_labels_match(sample, expected_y)


# ---------------------------------------------------------------------------
# Clean-environment subprocess helpers
# ---------------------------------------------------------------------------


def _repo_pythonpath_roots() -> set[str]:
    workspace = Path(__file__).resolve().parents[2]
    return {
        str((workspace / "src").resolve()),
        str((workspace / "library" / "src").resolve()),
    }


def _clean_pythonpath() -> str:
    roots = _repo_pythonpath_roots()
    paths = [
        p
        for p in os.environ.get("PYTHONPATH", "").split(os.pathsep)
        if p and Path(p).resolve() not in roots
    ]
    return os.pathsep.join(paths)


def _run_in_clean_subprocess(script_code: str, cwd: Path, env_extra: dict | None = None):
    """Run a Python script in a subprocess without the NexuML repo on PYTHONPATH."""
    env = os.environ.copy()
    env["PYTHONPATH"] = _clean_pythonpath()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    if env_extra:
        env.update(env_extra)
    script_path = cwd / "_clean_load.py"
    script_path.write_text(script_code)
    return subprocess.run(
        [sys.executable, str(script_path)],
        capture_output=True,
        text=True,
        env=env,
        cwd=str(cwd),
    )


def _diagnose_package(package_path: Path) -> str:
    """Return the package file structure for debugging load failures."""
    from torch.package.package_importer import PackageImporter

    importer = PackageImporter(str(package_path))
    return str(importer.file_structure())


# ---------------------------------------------------------------------------
# Self-contained package policy tests
# ---------------------------------------------------------------------------


def test_export_package_external_dependency_manifest(compiled_pipeline, tmp_path):
    export_dir = tmp_path / "exported"
    export_package(compiled_pipeline, export_dir)

    assert (export_dir / "pipeline.package").exists()
    assert (export_dir / "requirements.txt").exists()

    metadata = json.loads((export_dir / "metadata.json").read_text())
    deps = metadata.get("external_dependencies", [])
    assert deps, "expected at least one external dependency entry"
    dists = {d["distribution"] for d in deps}
    assert "torch" in dists
    assert "nexuml" not in dists
    assert "nexuml_library" not in dists

    requirements = (export_dir / "requirements.txt").read_text()
    assert "torch" in requirements
    assert "nexuml" not in requirements
    assert "nexuml_library" not in requirements


def test_export_package_checkpoint_metadata_and_sidecar(compiled_pipeline, tmp_path):
    checkpoint_path = tmp_path / "fake.ckpt"
    torch.save(
        {
            "epoch": 5,
            "global_step": 42,
            "state_dict": {},
            "optimizer_states": [{}],
            "lr_schedulers": [{}],
            "callbacks": {
                "ModelCheckpoint": {
                    "best_model_path": str(tmp_path / "best.ckpt"),
                    "best_model_score": 0.123,
                    "monitor": "val/loss",
                    "mode": "min",
                }
            },
            "hyper_parameters": {"scenario": {"name": "test_export"}},
        },
        checkpoint_path,
    )

    export_dir = tmp_path / "exported"
    export_package(compiled_pipeline, export_dir, checkpoint_path=checkpoint_path)

    assert (export_dir / "lightning.ckpt").exists()
    metadata = json.loads((export_dir / "metadata.json").read_text())
    checkpoint_meta = metadata.get("checkpoint", {})
    assert checkpoint_meta.get("epoch") == 5
    assert checkpoint_meta.get("global_step") == 42
    assert checkpoint_meta.get("best_model_score") == 0.123
    assert checkpoint_meta.get("monitor") == "val/loss"


def test_custom_layer_package_export_and_clean_load(tmp_path):
    """A layer defined outside nexuml/nexuml_library must be packaged and loadable."""
    pkg_dir = tmp_path / "custom_test_pkg"
    pkg_dir.mkdir()
    (pkg_dir / "__init__.py").write_text("")
    (pkg_dir / "layers.py").write_text(
        "import torch\n"
        "from nexuml.core.base_layer import PipelineLayer\n"
        "from nexuml.core.components import LayerBuildContext, LayerDefinition\n"
        "from nexuml.core.discovery import layer\n\n"
        "@layer('CustomLinear')\n"
        "class CustomLinear(LayerDefinition):\n"
        "    def build(self, context: LayerBuildContext):\n"
        "        return _CustomLinearRuntime(**context.runtime_kwargs())\n\n"
        "class _CustomLinearRuntime(PipelineLayer):\n"
        "    def __init__(self, **kwargs):\n"
        "        super().__init__(**kwargs)\n"
        "        self.linear = torch.nn.Linear(16, 4)\n"
        "    def forward_tensor(self, x, y=None):\n"
        "        return self.linear(x)\n"
    )

    sys.path.insert(0, str(tmp_path))
    try:
        from custom_test_pkg.layers import CustomLinear  # ty: ignore[import-not-found]

        scenario = ScenarioSpec(
            name="test_custom_layer",
            pipeline=PipelineSpec(
                stages={
                    "encode": [
                        LayerSpec(
                            component=CustomLinear(),
                            keys_in=["features"],
                            keys_out=["latent"],
                        ),
                    ]
                }
            ),
            training=TrainingSpec(max_epochs=1, batch_size=4, loss_keys={"latent_sum": 1.0}),
            data=synthetic_vector_data(feature_shape=(16,), num_samples=32),
        )
        pipeline = compile(scenario)

        export_dir = tmp_path / "exported"
        export_package(pipeline, export_dir, include_modules=["custom_test_pkg.**"])

        assert (export_dir / "pipeline.package").exists()
        assert (export_dir / "requirements.txt").exists()

        script = f'''
import torch
from tensordict import TensorDict
from torch.package.package_importer import PackageImporter
pkg = PackageImporter("{export_dir / "pipeline.package"}")
payload = pkg.load_pickle("nexuml_export", "artifact.pkl")
pipeline = payload["pipeline"]
assert isinstance(pipeline, torch.nn.Module)
assert any(p.requires_grad for p in pipeline.parameters())
x = TensorDict({{"features": torch.randn(2, 16)}}, batch_size=[2])
x_out, _ = pipeline(x, None)
loss = x_out["latent"].sum()
opt = pipeline.create_optimizer()
opt.zero_grad()
loss.backward()
opt.step()
print("CUSTOM_OK")
'''
        result = _run_in_clean_subprocess(script, export_dir)
        if result.returncode != 0:
            raise AssertionError(
                f"Clean load failed:\n{result.stderr}\n"
                f"Package structure:\n{_diagnose_package(export_dir / 'pipeline.package')}"
            )
        assert "CUSTOM_OK" in result.stdout
    finally:
        sys.path.remove(str(tmp_path))


def test_export_bundles_a_config_only_environment(tmp_path, monkeypatch):
    from nexuml.core.policy import CompiledPolicy
    from nexuml_library.scenarios.reinforcement.isaaclab import isaac_cartpole_ppo

    (tmp_path / "external_arm.py").write_text(
        "from nexuml.core.discovery import environment\n"
        "from nexuml_library.environments.isaaclab import IsaacBindings, IsaacLabEnvironment\n\n"
        "@environment('ExportTestArm')\n"
        "class Arm(IsaacLabEnvironment):\n"
        "    bindings: IsaacBindings = IsaacBindings(observations={'observation': ('policy',)})\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    from external_arm import Arm  # ty: ignore[import-not-found]

    scenario = isaac_cartpole_ppo()
    environment = scenario.interaction.environment
    scenario.interaction.environment = Arm(task=environment.task, contract=environment.contract)
    policy = CompiledPolicy.from_pipeline(compile(scenario))
    output = tmp_path / "exported"
    export_package(policy, output)
    result = _run_in_clean_subprocess(
        "from torch.package import PackageImporter\n"
        "p = PackageImporter('pipeline.package').load_pickle('nexuml_export', 'policy.pkl')\n"
        "env = p.pipeline.resolved_config.interaction.environment\n"
        "assert type(env).__name__ == 'Arm'\n"
        "assert env.bindings.observations == {'observation': ('policy',)}\n",
        output,
    )
    assert result.returncode == 0, result.stderr


def test_direct_custom_module_package_export_and_clean_load(tmp_path):
    pkg_dir = tmp_path / "direct_test_pkg"
    pkg_dir.mkdir()
    (pkg_dir / "__init__.py").write_text("")
    (pkg_dir / "layers.py").write_text(
        "import torch\n\n"
        "class CustomScale(torch.nn.Module):\n"
        "    def __init__(self, factor: float):\n"
        "        super().__init__()\n"
        "        self.weight = torch.nn.Parameter(torch.tensor(factor))\n"
        "    def forward(self, x):\n"
        "        return x * self.weight\n"
    )

    sys.path.insert(0, str(tmp_path))
    try:
        from direct_test_pkg.layers import CustomScale  # ty: ignore[import-not-found]

        scenario = ScenarioSpec(
            name="test_direct_custom_module",
            pipeline=PipelineSpec(
                stages={
                    "model": [
                        LayerSpec(
                            component=nn_module(torch.nn.Linear, 4, 4),
                            keys_in=["features"],
                            keys_out=["hidden"],
                        ),
                        LayerSpec(
                            component=nn_module(CustomScale, factor=3.0),
                            keys_in=["hidden"],
                            keys_out=["scaled"],
                        ),
                    ]
                }
            ),
            training=TrainingSpec(max_epochs=1, batch_size=2),
            data=synthetic_vector_data(feature_shape=(4,), num_samples=8),
        )
        pipeline = compile(scenario)
        assert _discover_pipeline_module_packages(pipeline) == {"direct_test_pkg"}

        export_dir = tmp_path / "exported_direct"
        export_package(pipeline, export_dir)
        loaded, config, _metadata = load_package(export_dir)
        assert list(loaded.state_dict()) == list(pipeline.state_dict())
        component = config.pipeline.stages["model"][1].component
        assert isinstance(component, NnModuleLayer)
        assert component.factory == "direct_test_pkg.layers:CustomScale"

        script = f'''
import torch
from tensordict import TensorDict
from torch.package.package_importer import PackageImporter
pkg = PackageImporter("{export_dir / "pipeline.package"}")
payload = pkg.load_pickle("nexuml_export", "artifact.pkl")
pipeline = payload["pipeline"]
x = TensorDict({{"features": torch.ones(2, 4)}}, batch_size=[2])
x_out, _ = pipeline(x, None)
assert x_out["scaled"].shape == (2, 4)
assert torch.isfinite(x_out["scaled"]).all()
print("DIRECT_CUSTOM_OK")
'''
        result = _run_in_clean_subprocess(script, export_dir)
        if result.returncode != 0:
            raise AssertionError(
                f"Direct custom clean load failed:\n{result.stderr}\n"
                f"Package structure:\n{_diagnose_package(export_dir / 'pipeline.package')}"
            )
        assert "DIRECT_CUSTOM_OK" in result.stdout
    finally:
        sys.path.remove(str(tmp_path))


def test_explicit_include_modules_package_dynamic_import(tmp_path):
    """Explicit include patterns package modules hidden behind dynamic imports."""
    custom_dir = tmp_path / "custom_dynamic_pkg"
    helper_dir = tmp_path / "dynamic_helper"
    custom_dir.mkdir()
    helper_dir.mkdir()
    (custom_dir / "__init__.py").write_text("")
    (helper_dir / "__init__.py").write_text("")
    (helper_dir / "ops.py").write_text("def scale(x):\n    return x * 3.0\n")
    (custom_dir / "layers.py").write_text(
        "import torch\n"
        "from nexuml.core.base_layer import PipelineLayer\n"
        "from nexuml.core.components import LayerBuildContext, LayerDefinition\n"
        "from nexuml.core.discovery import layer\n\n"
        "@layer('DynamicImportLayer')\n"
        "class DynamicImportLayer(LayerDefinition):\n"
        "    def build(self, context: LayerBuildContext):\n"
        "        return _DynamicImportLayerRuntime(**context.runtime_kwargs())\n\n"
        "class _DynamicImportLayerRuntime(PipelineLayer):\n"
        "    def __init__(self, **kwargs):\n"
        "        super().__init__(**kwargs)\n"
        "        self.linear = torch.nn.Linear(16, 4)\n"
        "    def forward_tensor(self, x, y=None):\n"
        "        from dynamic_helper import ops\n"
        "        return ops.scale(self.linear(x))\n"
    )

    sys.path.insert(0, str(tmp_path))
    try:
        from custom_dynamic_pkg.layers import DynamicImportLayer  # ty: ignore[import-not-found]

        scenario = ScenarioSpec(
            name="test_dynamic_include",
            pipeline=PipelineSpec(
                stages={
                    "encode": [
                        LayerSpec(
                            component=DynamicImportLayer(),
                            keys_in=["features"],
                            keys_out=["latent"],
                        ),
                    ]
                }
            ),
            training=TrainingSpec(max_epochs=1, batch_size=4, loss_keys={"latent_sum": 1.0}),
            data=synthetic_vector_data(feature_shape=(16,), num_samples=32),
        )
        pipeline = compile(scenario)
        export_dir = tmp_path / "exported_dynamic"

        export_package(
            pipeline,
            export_dir,
            include_modules=["dynamic_helper.**"],
        )

        script = f'''
import torch
from tensordict import TensorDict
from torch.package.package_importer import PackageImporter
pkg = PackageImporter("{export_dir / "pipeline.package"}")
payload = pkg.load_pickle("nexuml_export", "artifact.pkl")
pipeline = payload["pipeline"]
x = TensorDict({{"features": torch.ones(2, 16)}}, batch_size=[2])
x_out, _ = pipeline(x, None)
assert "latent" in x_out.keys()
assert torch.isfinite(x_out["latent"]).all()
print("DYNAMIC_OK")
'''
        result = _run_in_clean_subprocess(script, export_dir)
        if result.returncode != 0:
            raise AssertionError(
                f"Dynamic clean load failed:\n{result.stderr}\n"
                f"Package structure:\n{_diagnose_package(export_dir / 'pipeline.package')}"
            )
        assert "DYNAMIC_OK" in result.stdout
    finally:
        sys.path.remove(str(tmp_path))


@pytest.fixture(scope="session")
def cifar_resnet_export_dir(tmp_path_factory):
    from nexuml.training.lightning import NexuSession
    from nexuml_library.scenarios.vision.cifar_resnet import cifar_resnet

    try:
        scenario = cifar_resnet(download=False, max_epochs=0)
    except Exception as exc:
        pytest.skip(f"CIFAR data not available: {exc}")

    try:
        session = NexuSession.from_scenario(scenario)
        session.setup()
    except Exception as exc:
        pytest.skip(f"CIFAR data not available: {exc}")

    export_dir = tmp_path_factory.mktemp("cifar_resnet_export")
    export_package(
        session.pipeline,
        export_dir,
        lightning_module=session.lightning_module,
        trainer=session.trainer,
    )
    return export_dir


@pytest.mark.slow
def test_cifar_resnet_package_export_and_clean_load(cifar_resnet_export_dir):
    assert (cifar_resnet_export_dir / "pipeline.package").exists()
    assert (cifar_resnet_export_dir / "requirements.txt").exists()

    metadata = json.loads((cifar_resnet_export_dir / "metadata.json").read_text())
    deps = metadata.get("external_dependencies", [])
    dists = {d["distribution"] for d in deps}
    assert "torch" in dists
    assert "torchvision" in dists
    assert "nexuml" not in dists
    assert "nexuml_library" not in dists

    script = f'''
import torch
from tensordict import TensorDict
from torch.package.package_importer import PackageImporter
pkg = PackageImporter("{cifar_resnet_export_dir / "pipeline.package"}")
payload = pkg.load_pickle("nexuml_export", "artifact.pkl")
for key in ("pipeline", "resolved_config", "metadata", "training_state"):
    assert key in payload, key
pipeline = payload["pipeline"]
assert isinstance(pipeline, torch.nn.Module)
assert any(p.requires_grad for p in pipeline.parameters())
x = TensorDict({{"features": torch.randn(2, 3, 32, 32)}}, batch_size=[2])
y = TensorDict({{"class_labels": torch.randint(0, 10, (2,))}}, batch_size=[2])
x_out, _ = pipeline(x, y)
assert "classification_loss" in x_out.keys()
loss = x_out["classification_loss"].mean()
assert loss.dim() == 0
opt = pipeline.create_optimizer()
opt.zero_grad()
loss.backward()
opt.step()
print("CIFAR_OK")
'''
    result = _run_in_clean_subprocess(script, cifar_resnet_export_dir)
    if result.returncode != 0:
        raise AssertionError(
            f"Clean CIFAR load failed:\n{result.stderr}\n"
            f"Package structure:\n{_diagnose_package(cifar_resnet_export_dir / 'pipeline.package')}"
        )
    assert "CIFAR_OK" in result.stdout


def test_export_data_module_tensor_shards_roundtrip(
    tmp_path,
):
    from nexuml.data.export.tensor_shards import (
        TensorShardsBackend,
    )

    scenario = _make_simple_scenario()
    data_module = create_data_module_from_spec(scenario)
    expected_x, expected_y = _expected_first_train_sample(data_module)

    export_dir = export_data_module(
        data_module,
        tmp_path / "exported_data",
        backend="tensor_shards",
        splits=["train"],
        samples_per_shard=8,
    )

    sample = TensorShardsBackend.load_sample(
        export_dir,
        0,
    )

    assert torch.equal(
        sample["features"],
        expected_x["features"],
    )
    _assert_exported_labels_match(
        sample,
        expected_y,
    )


def test_tensor_shards_zero_pad_partial_shard(
    tmp_path,
):
    from nexuml.data.export.tensor_shards import (
        TensorShardsBackend,
    )

    scenario = _make_simple_scenario()
    data_module = create_data_module_from_spec(scenario)

    export_dir = export_data_module(
        data_module,
        tmp_path / "exported_data",
        backend="tensor_shards",
        splits=["train"],
        samples_per_shard=8,
    )

    manifest = TensorShardsBackend.load_manifest(export_dir)
    last_entry = manifest["shards"][-1]
    shard = TensorShardsBackend.load_shard(
        export_dir,
        last_entry,
    )

    valid_count = int(shard["num_samples"])
    capacity = int(shard["capacity"])

    assert capacity == 8
    assert valid_count <= capacity
    assert int(shard["num_padding_samples"]) == (capacity - valid_count)

    assert shard["valid_mask"][:valid_count].all()
    assert not shard["valid_mask"][valid_count:].any()

    assert torch.equal(
        shard["indices"][valid_count:],
        torch.full(
            (capacity - valid_count,),
            -1,
            dtype=torch.long,
        ),
    )

    for tensor in shard["features"].values():
        assert tensor.shape[0] == capacity
        assert torch.count_nonzero(tensor[valid_count:]) == 0


def test_tensor_shards_do_not_mix_splits(
    tmp_path,
):
    from nexuml.data.export.tensor_shards import (
        TensorShardsBackend,
    )

    scenario = _make_simple_scenario()
    data_module = create_data_module_from_spec(scenario)

    export_dir = export_data_module(
        data_module,
        tmp_path / "exported_data",
        backend="tensor_shards",
        splits=["train", "val", "test"],
        samples_per_shard=8,
    )

    manifest = TensorShardsBackend.load_manifest(export_dir)

    seen_indices: set[int] = set()

    for entry in manifest["shards"]:
        split = entry["split"]

        assert f"data/shards/{split}/" in entry["path"]

        shard = TensorShardsBackend.load_shard(
            export_dir,
            entry,
        )

        assert shard["split"] == split

        valid_indices = shard["indices"][shard["valid_mask"]].tolist()

        for index in valid_indices:
            assert index not in seen_indices
            seen_indices.add(index)

    assert len(seen_indices) == manifest["num_samples"]


def test_tensor_shards_window_loader(tmp_path):
    from nexuml.core.types import LoaderSpec
    from nexuml.data.exported import ExportedDataset
    from nexuml.data.loaders.definitions import TensorShardsLoader
    from nexuml.data.module import NexuDataModule

    scenario = _make_simple_scenario()
    raw_data_module = create_data_module_from_spec(scenario)

    export_dir = export_data_module(
        raw_data_module,
        tmp_path / "exported_data",
        backend="tensor_shards",
        splits=["train", "val", "test"],
        samples_per_shard=8,
    )

    dataset = ExportedDataset(export_dir)

    data_module = NexuDataModule(
        dataset=dataset,
        loader_spec=LoaderSpec(
            backend=TensorShardsLoader(
                shards_per_window=2,
                prefetch_windows=1,
                prefetch_workers=1,
                shuffle_shards=False,
                shuffle_samples=False,
            ),
            batch_size=5,
            num_workers=0,
        ),
        split_by_column=True,
    )
    data_module.setup("fit")

    x_batch, y_batch = next(iter(data_module.train_dataloader()))

    assert x_batch.batch_size == torch.Size([5])
    assert "features" in x_batch.keys()
    assert "sample_index" in x_batch.keys()

    assert torch.equal(
        x_batch["sample_index"],
        torch.arange(5),
    )

    if y_batch is not None:
        assert y_batch.batch_size == torch.Size([5])
