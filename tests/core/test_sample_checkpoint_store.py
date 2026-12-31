"""Verify the private checkpoint writer's optional serialized byte allowance."""

from dataclasses import replace

import pytest
import torch

from nexuml.training import NumericalCheckpoint, NumericalCheckpointStore
from nexuml.training import sample_checkpoint_store


@pytest.fixture
def checkpoint():
    return NumericalCheckpoint(
        profile="test-private-checkpoint",
        contract_sha256="a" * 64,
        implementation_sha256="b" * 64,
        epochs=1,
        steps=2,
        state={"cursor": [1, 2]},
        tensors={
            "optimizer/moment": torch.tensor([1.5, 2.5]),
            "rng": torch.tensor([1, 2, 3], dtype=torch.uint8),
        },
    )


def _record_bytes(store, version):
    root = store.root / "staged" / version
    return (root / "state.safetensors").read_bytes(), (root / "checkpoint.json").read_bytes()


def test_exact_stage_allowance_preserves_checkpoint_bytes(checkpoint, tmp_path):
    unbounded = NumericalCheckpointStore(tmp_path / "unbounded")
    bounded = NumericalCheckpointStore(tmp_path / "bounded")
    version = unbounded.stage(checkpoint, expected_previous=None)
    expected_bytes = _record_bytes(unbounded, version)
    allowance = sum(map(len, expected_bytes))

    for _ in range(2):
        assert (
            bounded.stage(checkpoint, expected_previous=None, max_write_bytes=allowance) == version
        )
        bounded.check_selected(None)
        bounded.check_staged(version, expected_previous=None)
        assert bounded.staged_size(version, expected_previous=None) == allowance
        assert _record_bytes(bounded, version) == expected_bytes
        staged = bounded.read_staged(version, expected_previous=None)
        assert staged.state == checkpoint.state
        torch.testing.assert_close(staged.tensors, checkpoint.tensors, rtol=0, atol=0)

    for _ in range(2):
        bounded.promote(version, expected_previous=None)
        bounded.check_selected(version)
        restored = bounded.load(version)
        assert restored.state == checkpoint.state
        torch.testing.assert_close(restored.tensors, checkpoint.tensors, rtol=0, atol=0)


def test_stage_limit_rejects_before_opening_a_candidate(checkpoint, tmp_path, monkeypatch):
    store = NumericalCheckpointStore(tmp_path / "store")
    previous = store.stage(checkpoint, expected_previous=None)
    store.promote(previous, expected_previous=None)
    successor = replace(checkpoint, steps=3)
    version = store.stage(successor, expected_previous=previous)
    blob, metadata = _record_bytes(store, version)
    selected = store.root / "committed" / previous
    current = (store.root / "current").read_bytes()
    committed = {path.name: path.read_bytes() for path in selected.iterdir()}

    def forbid_staging(*args, **kwargs):
        pytest.fail("a rejected candidate must not create even a temporary staging directory")

    def forbid_serialization(*args, **kwargs):
        pytest.fail("raw tensor bytes exceed the allowance before serialization")

    monkeypatch.setattr(sample_checkpoint_store, "TemporaryDirectory", forbid_staging)
    tensor_payload = sum(
        tensor.numel() * tensor.element_size() for tensor in successor.tensors.values()
    )
    with monkeypatch.context() as patch:
        patch.setattr(sample_checkpoint_store, "save", forbid_serialization)
        for allowance in (tensor_payload - 1, 0):
            with pytest.raises(ValueError, match="stage byte allowance"):
                store.stage(successor, expected_previous=previous, max_write_bytes=allowance)

    for allowance in (len(blob), tensor_payload + len(metadata), len(blob) + len(metadata) - 1):
        with pytest.raises(ValueError, match="stage byte allowance"):
            store.stage(successor, expected_previous=previous, max_write_bytes=allowance)

    with pytest.raises(ValueError, match="predecessor changed"):
        store.stage(successor, expected_previous=None, max_write_bytes=len(blob) + len(metadata))

    assert list((store.root / "staged").iterdir()) == [store.root / "staged" / version]
    assert _record_bytes(store, version) == (blob, metadata)
    assert (store.root / "current").read_bytes() == current
    assert {path.name: path.read_bytes() for path in selected.iterdir()} == committed
    store.check_selected(previous)


@pytest.mark.parametrize("allowance", [-1, True, 1.5, "12"])
def test_stage_rejects_invalid_allowance(checkpoint, tmp_path, allowance):
    store = NumericalCheckpointStore(tmp_path / "store")
    with pytest.raises(ValueError, match="non-negative integer"):
        store.stage(checkpoint, expected_previous=None, max_write_bytes=allowance)
    store.check_selected(None)
    assert not list((store.root / "staged").iterdir())


def test_serialization_allowance_rejects_before_encoding_metadata(
    checkpoint, tmp_path, monkeypatch
):
    store = NumericalCheckpointStore(tmp_path / "store")
    candidate = replace(checkpoint, state={"cursor": ["x" * 4096]})

    def forbid(*args, **kwargs):
        pytest.fail("over-budget checkpoint reached the serializer")

    monkeypatch.setattr(sample_checkpoint_store, "save", forbid)
    monkeypatch.setattr(sample_checkpoint_store, "_checkpoint_metadata", forbid)
    with pytest.raises(MemoryError, match="serialization allowance"):
        store.stage(candidate, expected_previous=None, max_serialization_bytes=4096)
    store.check_selected(None)
    assert not list((store.root / "staged").iterdir())
