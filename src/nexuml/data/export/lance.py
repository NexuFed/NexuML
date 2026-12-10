"""Local Lance storage for ordinary NexuML tensor exports."""

from __future__ import annotations

from importlib import import_module
from pathlib import Path
from typing import Any
from urllib.parse import unquote

import numpy as np
import torch

from nexuml.data.export.backend import ExportBackend, register_export_backend

_TABLE = "samples"


def _connect(root: Path):
    try:
        lancedb = import_module("lancedb")
    except ImportError as exc:
        raise ImportError("Lance dataset storage requires nexuml-library[robot-data]") from exc
    return lancedb.connect(root)


@register_export_backend("lance")
class LanceBackend(ExportBackend):
    """Write scalar columns and fixed-shape tensor columns using native Lance."""

    stage_local_output = True

    def initialize(
        self,
        export_dir: Path,
        num_samples: int,
        feature_shapes: dict[str, tuple[int, ...]],
        dtype: Any | None = None,
    ) -> None:
        if (export_dir / "frames.lance").exists():
            raise ValueError("Editing a LeRobot Lance dataset is unsupported; convert a new copy")
        self.database = _connect(export_dir)
        self.table = None
        self.shapes = feature_shapes
        self.dtype = None if dtype is None else np.dtype(dtype)
        self.expected = num_samples
        self.written = 0

    def save_sample(self, index: int, features: dict[str, torch.Tensor]) -> None:
        self.save_batch(index, {key: value.unsqueeze(0) for key, value in features.items()})

    def save_batch(self, start_index: int, features: dict[str, torch.Tensor]) -> None:
        """Append a contiguous, schema-compatible batch of tensor rows.

        Raises:
            ValueError: If indices, keys, shapes, or storage dtypes disagree.
        """
        import pyarrow as pa

        if start_index != self.written or features.keys() != self.shapes.keys():
            raise ValueError("Lance export requires contiguous batches with unchanged keys")
        columns = {}
        for key in self.shapes:
            tensor = features[key]
            if tuple(tensor.shape[1:]) != self.shapes[key]:
                raise ValueError(f"Lance export shape changed for {key!r}")
            try:
                values = np.asarray(tensor.detach().cpu().contiguous().numpy(), dtype=self.dtype)
                column = (
                    pa.array(values)
                    if values.ndim == 1
                    else pa.FixedShapeTensorArray.from_numpy_ndarray(values)
                )
            except (TypeError, ValueError, NotImplementedError) as exc:
                raise ValueError(f"Unsupported Lance tensor for {key!r}: {tensor.dtype}") from exc
            # Lance reserves dots in top-level field names; escape percent first.
            columns[key.replace("%", "%25").replace(".", "%2E")] = column
        batch = pa.table(columns)
        if self.written + len(batch) > self.expected:
            raise ValueError("Lance export received more rows than expected")
        if self.table is None:
            self.table = self.database.create_table(_TABLE, batch)
        else:
            if batch.schema != self.table.schema:
                raise ValueError("Lance export feature dtypes changed between batches")
            self.table.add(batch)
        self.written += len(batch)

    def finalize(self) -> dict[str, Any]:
        """Check that the complete table has been written.

        Returns:
            The native dataset directory relative to the export root.

        Raises:
            ValueError: If fewer rows were supplied than declared.
        """
        if self.written != self.expected:
            raise ValueError(f"Lance export wrote {self.written} of {self.expected} expected rows")
        metadata: dict[str, Any] = {"lance_table": f"{_TABLE}.lance"}
        if self.dtype is not None:
            metadata["key_specs"] = {key: {"dtype": self.dtype.name} for key in self.shapes}
        return metadata

    @staticmethod
    def load_sample(export_dir: Path, index: int) -> dict[str, torch.Tensor]:
        """Return one row using the stored Arrow shapes and dtypes.

        Returns:
            Feature tensors keyed by their original names.

        Raises:
            IndexError: If the requested row is outside the table.
        """
        table = _connect(export_dir).open_table(_TABLE)
        import pyarrow as pa

        if index < 0:
            raise IndexError(index)
        row = table.take_offsets([index]).to_arrow()
        if row.num_rows != 1:
            raise IndexError(index)
        sample = {}
        for key, column in zip(row.column_names, row.columns, strict=True):
            values = column.chunk(0)
            if isinstance(values, pa.FixedShapeTensorArray):
                array = values.storage[0].values.to_numpy(zero_copy_only=False, writable=True)
                tensor = torch.from_numpy(array.reshape(values.type.shape))
            else:
                array = values.to_numpy(zero_copy_only=False, writable=True)
                tensor = torch.from_numpy(array)[0]
            sample[unquote(key)] = tensor
        return sample
