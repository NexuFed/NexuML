"""Load a Transformers backbone from a local path or the Hub cache."""

import re
from typing import Any

from tensordict import TensorDict
from torch import nn

from nexuml.core.base_layer import PipelineLayer
from nexuml.core.components import LayerBuildContext, LayerDefinition
from nexuml.core.discovery import layer


def load_transformer(
    model_name: str,
    pretrained: bool = True,
    autocls: str | None = None,
    *,
    local_files_only: bool = True,
    **kwargs: Any,
) -> nn.Module:
    """Load a native Transformers model without changing its forward contract.

    Returns:
        The requested backbone.

    Raises:
        ValueError: If remote-code permission or revision settings are invalid.
    """
    import transformers

    trust = kwargs.setdefault("trust_remote_code", False)
    if type(trust) is not bool:
        raise ValueError("trust_remote_code must be a boolean")
    if trust:
        kwargs.setdefault("code_revision", kwargs.get("revision"))
        if not all(
            isinstance(value := kwargs.get(key), str) and re.fullmatch(r"[a-fA-F0-9]{40}", value)
            for key in ("revision", "code_revision")
        ):
            raise ValueError("Remote model code requires pinned model and code revisions")

    cls = getattr(transformers, autocls or "AutoModel")
    if pretrained:
        return cls.from_pretrained(model_name, local_files_only=local_files_only, **kwargs)
    config = transformers.AutoConfig.from_pretrained(
        model_name, local_files_only=local_files_only, **kwargs
    )
    return cls.from_config(config)


@layer("HuggingFaceTransformer")
class HuggingFaceTransformer(LayerDefinition):
    """Route named pipeline tensors to a native Transformers backbone."""

    model_name: str
    revision: str | None = None
    autocls: str | None = None
    pretrained: bool = True
    frozen: bool = False
    fetch_missing: bool = False
    output: str = "last_hidden_state"

    def build(self, context: LayerBuildContext) -> PipelineLayer:
        if not context.keys_in or len(context.keys_out) != 1:
            raise ValueError("Specify named Transformer inputs and one output tensor")
        model = load_transformer(
            self.model_name,
            self.pretrained,
            self.autocls,
            revision=self.revision,
            local_files_only=not self.fetch_missing,
        )
        return _TransformerRuntime(
            model=model, output=self.output, frozen=self.frozen, **context.runtime_kwargs()
        )


class _TransformerRuntime(PipelineLayer):
    def __init__(self, *, model: nn.Module, output: str, frozen: bool, **kwargs):
        super().__init__(**kwargs)
        self.model = model
        self.output = output
        self.frozen = frozen
        if frozen:
            self.model.requires_grad_(False).eval()

    def train(self, mode: bool = True):
        super().train(mode)
        if self.frozen:
            self.model.eval()
        return self

    def forward(self, x, y=None):
        assert isinstance(x, TensorDict)
        output = self.model(**{key: x[key] for key in self.keys_in})
        x[self.keys_out[0]] = getattr(output, self.output)
        return x, y
