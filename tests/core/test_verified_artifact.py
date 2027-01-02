from hashlib import sha256
from io import BytesIO
from pathlib import Path

import pytest
import torch
from torch.package import PackageExporter

from nexuml.core import export
from nexuml.core.artifact_input import bind_verified_artifact, open_verified_artifact
from nexuml.core.serialization import lower_model
from nexuml.core.types import InteractionContract, ScenarioSpec, TensorFieldContract


def reader(blob, parts=None):
    ordered = parts if parts is not None else (blob[:7], blob[7:])
    return open_verified_artifact(
        tuple(BytesIO(part) for part in ordered),
        sha256=sha256(blob).hexdigest(),
        total_bytes=len(blob),
        part_count=2,
    )


def test_verified_reader_seek_binding_and_authorized_path(tmp_path):
    blob = b"verified fixture text"
    with reader(blob) as artifact, bind_verified_artifact(artifact) as reference:
        assert artifact.read(11) == blob[:11]
        assert artifact.seek(-4, 2) == len(blob) - 4
        assert artifact.read() == blob[-4:]
        assert export.resolve_verified_artifact(reference) is artifact
    with pytest.raises(ValueError, match="not bound"):
        export.resolve_verified_artifact(reference)
    original = tmp_path / "fixture.txt"
    original.write_bytes(blob)
    with open_verified_artifact(
        (original,), sha256=sha256(blob).hexdigest(), total_bytes=len(blob), part_count=1
    ) as artifact:
        assert artifact.read() == blob
    assert original.read_bytes() == blob


@pytest.mark.parametrize(
    "parts",
    [
        (b"left",),
        (b"right", b"left"),
        (b"left", b"wrong"),
        (b"left", b"right + extra"),
    ],
)
def test_invalid_parts_are_rejected_before_decode(parts):
    with pytest.raises(ValueError, match="part count|SHA-256|byte count"):
        export.load_inference_package(reader(b"leftright", parts))


def test_verified_trainer_metadata_and_original_tensor_names():
    raw = {
        "hyper_parameters": {"scenario": lower_model(ScenarioSpec(name="fixture"))},
        "state_dict": {"pipeline.model.archive_state_mean": torch.zeros(6)},
        "pytorch-lightning_version": "fixture",
        "loops": {},
        "optimizer_states": [],
        "epoch": 0,
        "global_step": 3,
    }
    blob = BytesIO()
    torch.save(raw, blob)
    with reader(blob.getvalue()) as artifact:
        trainer = export.load_verified_trainer_checkpoint(artifact)
        assert trainer.scenario.name == "fixture"
        assert trainer.sha256 == artifact.sha256 and trainer.global_step == 3
        assert trainer.state_dict.keys() == raw["state_dict"].keys()
        weights, _, provenance = export._load_artifact(artifact, record_parent=True)
        assert list(weights) == ["model.archive_state_mean"]
        assert provenance["parent_checkpoint"]["sha256"] == artifact.sha256
    raw.pop("loops")
    incomplete = BytesIO()
    torch.save(raw, incomplete)
    with reader(incomplete.getvalue()) as artifact:
        with pytest.raises(ValueError, match="complete trainer checkpoint"):
            export.load_verified_trainer_checkpoint(artifact)


def test_verified_package_uses_existing_policy_restoration():
    contract = InteractionContract(
        observations={"input": TensorFieldContract(shape=(1,), dtype="float32")},
        actions={"action": TensorFieldContract(shape=(1,), dtype="float32")},
        action_space="continuous",
    ).model_dump(mode="json")
    actor = torch.nn.Identity()
    actor.pipeline = torch.nn.Identity()
    actor.action_adapter = torch.nn.Identity()
    actor.contract = contract
    metadata = {
        "artifact_kind": "policy",
        "interaction_contract": contract,
        "interaction_contract_hash": export._policy_contract_hash(contract),
    }
    source = BytesIO()
    with PackageExporter(source) as packager:
        packager.extern("**")
        packager.save_pickle(
            export.PACKAGE_PICKLE_PACKAGE,
            export.PACKAGE_PICKLE_NAME,
            {
                "policy": actor,
                "pipeline": actor.pipeline,
                "resolved_config": lower_model(ScenarioSpec(name="fixture")),
                "metadata": metadata,
            },
        )
    with reader(source.getvalue()) as artifact:
        restored, config, metadata = export.load_inference_package(artifact)
        assert config.name == "fixture" and restored.contract.actions["action"].shape == (1,)
        assert metadata["verified_source_sha256"] == artifact.sha256


def test_inference_package_preserves_existing_path_dispatch(monkeypatch):
    path = Path(__file__)
    pipeline = torch.nn.Identity()

    def load(candidate):
        assert candidate == path
        return {
            "pipeline": pipeline,
            "resolved_config": lower_model(ScenarioSpec(name="path-fixture")),
        }

    monkeypatch.setattr(export, "_load_packaged_payload", load)
    assert export.load_inference_package(path)[0] is pipeline
