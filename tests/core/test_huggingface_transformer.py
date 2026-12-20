"""Verify the public transformer layer with real local model weights."""

import pytest
import torch
from tensordict import TensorDict

from nexuml.core.components import LayerBuildContext
from nexuml_library.layers.model.huggingface_transformer import HuggingFaceTransformer


def test_named_inputs_match_native_model_without_fetch(tmp_path):
    transformers = pytest.importorskip("transformers")
    native = transformers.BertModel(
        transformers.BertConfig(
            vocab_size=16,
            hidden_size=8,
            num_attention_heads=2,
            intermediate_size=12,
            num_hidden_layers=1,
        )
    ).eval()
    native.save_pretrained(tmp_path)
    runtime = (
        HuggingFaceTransformer(model_name=str(tmp_path), frozen=True)
        .build(
            LayerBuildContext(
                keys_in=["input_ids", "attention_mask"],
                keys_out=["embedding"],
                input_sizes={"input_ids": (3,), "attention_mask": (3,)},
            )
        )
        .train()
    )
    batch = TensorDict(
        {"input_ids": torch.tensor([[2, 1, 0]]), "attention_mask": torch.tensor([[1, 1, 0]])},
        [1],
    )
    result, _ = runtime(batch)
    expected = native(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])
    torch.testing.assert_close(result["embedding"], expected.last_hidden_state)
    assert not any(parameter.requires_grad for parameter in runtime.parameters())
