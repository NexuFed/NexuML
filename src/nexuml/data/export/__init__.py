"""Dataset export backends for NexuML."""

from typing import TYPE_CHECKING

from nexuml.data.export.backend import (
    ExportBackend,
    ExportConfig,
    get_export_backend,
    get_export_backend_name,
    list_export_backends,
    register_export_backend,
)
from nexuml.data.export.lance import LanceBackend
from nexuml.data.export.numpy_files import NumpyBackend
from nexuml.data.export.numpy_mmap import NumpyMmapBackend
from nexuml.data.export.runner import BatchTransform, export_data_module
from nexuml.data.export.tensor_shards import TensorShardsBackend
from nexuml.data.export.tensordict_memmap import TensorDictMemmapBackend
from nexuml.data.export.torch_files import TorchBackend
from nexuml.data.export.webdataset import WebDatasetBackend

if TYPE_CHECKING:
    from nexuml.data.export.lerobot import LeRobotBackend

__all__ = [
    "BatchTransform",
    "ExportBackend",
    "ExportConfig",
    "LanceBackend",
    "LeRobotBackend",
    "NumpyBackend",
    "NumpyMmapBackend",
    "TensorDictMemmapBackend",
    "TorchBackend",
    "WebDatasetBackend",
    "TensorShardsBackend",
    "export_data_module",
    "get_export_backend",
    "get_export_backend_name",
    "list_export_backends",
    "register_export_backend",
]


def __getattr__(name):
    if name == "LeRobotBackend":
        from nexuml.data.export.lerobot import LeRobotBackend

        return LeRobotBackend
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
