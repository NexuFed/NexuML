"""Run the exported ACT action graph without importing LeRobot."""

from io import BytesIO

import torch
from tensordict import TensorDict
from torch.export.passes import move_to_device_pass

from nexuml.core.base_layer import PipelineLayer


class _ACTInferenceRuntime(PipelineLayer):
    def __init__(self, program: bytes, **kwargs):
        super().__init__(**kwargs)
        self.program = program
        # The exported graph contains device literals as well as weights.
        self._placement = torch.nn.Parameter(torch.empty(0), requires_grad=False)
        self._graph: torch.fx.GraphModule | None = None
        self._graph_device: torch.device | None = None

    @torch.no_grad()
    def forward(self, x, y=None):
        if y is not None or not isinstance(x, TensorDict) or x.ndim != 1:
            raise ValueError("Exported ACT requires batched observations without training targets")
        device = self._placement.device
        graph = self._graph
        if graph is None or self._graph_device != device:
            program = torch.export.load(BytesIO(self.program))
            graph = move_to_device_pass(program, device).module()
            # Keep the exported graph out of nn.Module.train()/to() recursion.
            object.__setattr__(self, "_graph", graph)
            self._graph_device = device
        x[self.keys_out[0]] = graph({key: x[key] for key in self.keys_in})
        return x, None


def _restore_act_inference(importer, resource: str, input_sizes, keys_in, keys_out):
    return _ACTInferenceRuntime(
        importer.load_binary(resource, "action.pt2"),
        input_sizes=input_sizes,
        keys_in=keys_in,
        keys_out=keys_out,
    )
