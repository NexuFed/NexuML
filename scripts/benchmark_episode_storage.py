"""Compare local dataset writes and loader throughput on matched synthetic data."""

import json
import os
from pathlib import Path
from time import perf_counter
from typing import Literal

import h5py
import numpy as np
import psutil
import torch

from nexuml.core.types import (
    DataSpec,
    DatasetSpec,
    LoaderSpec,
    TemporalDatasetSpec,
    TensorFieldContract,
)
from nexuml.data.creator import NexuDataCreator
from nexuml.data.export import export_data_module
from nexuml.data.exported import ExportedDataset
from nexuml.data.module import NexuDataModule
from nexuml_library.data.hdf5 import HDF5EpisodeSource
from nexuml_library.data.lerobot import LeRobotDataSource
from nexuml_library.scenarios.data.synthetic import synthetic_vector_data


def _recording(path: Path) -> DataSpec:
    episodes = tuple(f"demo_{index}" for index in range(16))
    clock = np.arange(32) / 20
    random = np.random.default_rng(42)
    with h5py.File(path, "x") as file:
        for episode in episodes:
            group = file.create_group(f"data/{episode}")
            group["state"] = random.normal(size=(len(clock), 6)).astype(np.float32)
            group["action"] = random.normal(size=(len(clock), 6)).astype(np.float32)
            for name in ("front", "wrist"):
                group[name] = random.integers(0, 256, (len(clock), 3, 64, 64), dtype=np.uint8)
    features: dict[str, TensorFieldContract | Literal["text"]] = {
        "observation.state": TensorFieldContract(shape=(6,), dtype="float32"),
        "action": TensorFieldContract(shape=(6,), dtype="float32"),
        "task": "text",
        **{
            f"observation.images.{name}": TensorFieldContract(
                shape=(3, 64, 64), dtype="uint8", modality="video"
            )
            for name in ("front", "wrist")
        },
    }
    source = HDF5EpisodeSource(
        root=str(path),
        split_episodes={"train": episodes},
        tensor_paths={key: key.rsplit(".", 1)[-1] for key in features if key != "task"},
        temporal=TemporalDatasetSpec(episode_key="episode", rate_hz=20, features=features),
        task="Synthetic storage benchmark",
    )
    return DataSpec(datasets=[DatasetSpec(source=source, split_type="keep")])


def _timed_reads(dataset, *, workers: int, warmup: int, device: torch.device) -> dict:
    module = NexuDataModule(
        dataset=dataset,
        loader_spec=LoaderSpec(batch_size=32, num_workers=workers, shuffle_train=False),
        split_by_column=True,
    )
    module.setup()
    loader = module.train_dataloader()
    owner = psutil.Process()
    peak_rss = 0
    wait = 0.0
    elapsed = 0.0
    frames = 0
    iterator = iter(loader)
    for batch in range(len(loader)):
        start = perf_counter()
        x, y = next(iterator)
        waited = perf_counter() - start
        torch_values = [
            value.to(device)
            for batch_td in (x, y)
            if batch_td is not None
            for value in batch_td.values()
        ]
        for value in torch_values:
            value.float().square().mean()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        if batch >= warmup:
            wait += waited
            elapsed += perf_counter() - start
            frames += x.batch_size[0]
            memory = 0
            for process in [owner, *owner.children(recursive=True)]:
                try:
                    memory += process.memory_info().rss
                except psutil.NoSuchProcess:
                    continue
            peak_rss = max(peak_rss, memory)
    return {
        "frames": frames,
        "workers": workers,
        "frames_per_s": round(frames / elapsed, 1),
        "loader_wait_fraction": round(wait / elapsed, 3),
        "peak_rss_mib": round(peak_rss / 2**20, 1),
    }


def _benchmark(root: Path) -> dict:
    root.mkdir(exist_ok=True, parents=True)
    torch.manual_seed(42)
    ordinary = synthetic_vector_data(feature_shape=(256,), num_samples=4096)
    episodes = _recording(root / "source.hdf5")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    report = {"device": str(device), "torch": torch.__version__, "results": {}}
    for backend, spec in (
        ("numpy_mmap", ordinary),
        ("lance", ordinary),
        ("lerobot", episodes),
        ("lerobot_lance", episodes),
    ):
        target = root / backend
        module = NexuDataCreator().build(spec, default_batch_size=32)
        start = perf_counter()
        export_data_module(module, target, backend=backend, splits=("train",))
        wrote_in = perf_counter() - start
        bytes_written = sum(path.stat().st_size for path in target.rglob("*") if path.is_file())
        dataset = ExportedDataset(target)
        results = {
            "write_s": round(wrote_in, 3),
            "bytes": bytes_written,
            "frames": [_timed_reads(dataset, workers=n, warmup=2, device=device) for n in (0, 1)],
        }
        if backend.startswith("lerobot"):
            cameras = ("observation.images.front", "observation.images.wrist")
            source = LeRobotDataSource(
                root=str(target),
                repo_id="local/recording",
                split_episodes={"train": tuple(dataset.extra["split_episodes"]["train"])},
                input_keys=("observation.state", *cameras),
                delta_timestamps={key: (-0.05, 0.0, 0.05) for key in (*cameras, "action")},
            )
            temporal = source.build()
            results["windows"] = [
                _timed_reads(temporal, workers=n, warmup=2, device=device) for n in (0, 1)
            ]
        report["results"][backend] = results
    return report


if __name__ == "__main__":
    output = Path(os.environ["NEXUML_STORAGE_BENCH_ROOT"])
    result = _benchmark(output)
    with (output / "report.json").open("x") as report_file:
        json.dump(result, report_file, indent=2)
