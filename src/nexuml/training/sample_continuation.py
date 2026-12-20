"""Private numeric checkpoint primitives shared by bounded learners."""

from collections import Counter
from dataclasses import dataclass
import math
import random
from typing import Any

import numpy as np
import torch


@dataclass(frozen=True)
class NumericalCheckpoint:
    """Local-only numerical state, distinct from the assigned model."""

    profile: str
    contract_sha256: str
    implementation_sha256: str
    epochs: int
    steps: int
    state: dict[str, Any]
    tensors: dict[str, torch.Tensor]


def _pack(value: Any, tensors: dict[str, torch.Tensor]) -> Any:
    if isinstance(value, torch.Tensor):
        tensor = value.detach().to(device="cpu", copy=True).contiguous()
        if (tensor.is_floating_point() or tensor.is_complex()) and not torch.isfinite(tensor).all():
            raise ValueError("Nonfinite private numerical state")
        key = str(len(tensors))
        tensors[key] = tensor
        return ["tensor", key]
    if type(value) in (str, bool, int, type(None)) or (
        type(value) is float and math.isfinite(value)
    ):
        return value
    if isinstance(value, dict) and all(type(key) in (str, int) for key in value):
        tag = "counter" if isinstance(value, Counter) else "dict"
        return [tag, [[key, _pack(item, tensors)] for key, item in value.items()]]
    if type(value) in (list, tuple):
        return [type(value).__name__, [_pack(item, tensors) for item in value]]
    raise ValueError(f"Unsupported private numerical state value: {type(value).__name__}")


def _unpack(value: Any, tensors: dict[str, torch.Tensor]) -> Any:
    if type(value) in (str, bool, int, type(None)) or (
        type(value) is float and math.isfinite(value)
    ):
        return value
    tag, items = value
    if tag == "tensor":
        tensor = tensors.pop(items)
        if (
            type(tensor) is not torch.Tensor
            or tensor.device.type != "cpu"
            or (tensor.is_floating_point() or tensor.is_complex())
            and not torch.isfinite(tensor).all()
        ):
            raise ValueError("Invalid private numerical tensor")
        return tensor.clone()
    if tag in ("dict", "counter"):
        result = {key: _unpack(item, tensors) for key, item in items}
        if len(result) != len(items) or any(type(key) not in (str, int) for key in result):
            raise ValueError("Invalid private numerical state keys")
        return Counter(result) if tag == "counter" else result
    if tag in ("list", "tuple"):
        sequence = [_unpack(item, tensors) for item in items]
        return tuple(sequence) if tag == "tuple" else sequence
    raise ValueError("Invalid private numerical state type")


def _capture_rng(device):
    engine, keys, *position = np.random.get_state()
    return {
        "torch_rng": torch.random.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
        "python_rng": random.getstate(),
        "numpy_rng": (engine, torch.from_numpy(keys.astype(np.int64)), *position),
    }


def _restore_rng(state, device):
    torch.random.set_rng_state(state["torch_rng"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(state["cuda_rng"], device)
    random.setstate(state["python_rng"])
    engine, keys, *position = state["numpy_rng"]
    np.random.set_state((engine, keys.numpy().astype(np.uint32), *position))


def _parameter_order(module, optimizer):
    names = {id(value): name for name, value in module.named_parameters()}
    return tuple(
        tuple(names[id(value)] for value in group["params"]) for group in optimizer.param_groups
    )
