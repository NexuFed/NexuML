"""Unified dataset and datamodule creation flow."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from nexuml.core.types import AutoBatchSizeSpec, DatasetSpec, DataSpec, LoaderSpec
from nexuml.data.dataset import NexuDataset
from nexuml.data.module import NexuDataModule
from nexuml.data.super_dataset import SuperDataset

logger = logging.getLogger("lightning.pytorch")


class NexuDataCreator:
    """Build datasets and datamodules from a ``DataSpec``."""

    def build_dataset(self, spec: DataSpec, *, fixed_sample_splits: bool = False) -> NexuDataset:
        dataset_specs = list(spec.datasets)
        if spec.source is not None:
            dataset_specs.insert(0, DatasetSpec(source=spec.source))
        if not dataset_specs:
            raise ValueError("DataSpec requires source or at least one DatasetSpec")

        source_datasets: dict[str, NexuDataset] = {}
        seen_types: dict[str, int] = {}
        all_label_names: list[str] = []

        for ds_spec in dataset_specs:
            if fixed_sample_splits and ds_spec.max_samples is not None:
                raise ValueError("A sample view requires a fixed source without random truncation")
            dataset = ds_spec.source.build()
            source_name = ds_spec.source.component_name
            if not isinstance(dataset, NexuDataset):
                raise TypeError(
                    f"Data source '{source_name}' must build a NexuDataset, "
                    f"got {type(dataset).__name__}"
                )

            prepared = self._prepare_dataset(dataset, ds_spec)
            if fixed_sample_splits:
                meta = prepared.meta
                if (
                    meta is None
                    or "split" not in meta
                    or not meta["split"].isin(("train", "val", "test")).all()
                    or prepared.temporal is not None
                    or "episode_index" in meta
                ):
                    raise ValueError("A sample view requires fixed non-episodic splits")
            unique_source_name = self._make_source_name(source_name, seen_types)
            setattr(prepared, "source_type", source_name)
            source_datasets[unique_source_name] = prepared

            # Collect label names from all datasets
            for label in prepared.label_names:
                if label not in all_label_names:
                    all_label_names.append(label)

        if len(source_datasets) == 1:
            merged_dataset = next(iter(source_datasets.values()))
            if spec.merge_labels:
                # Single dataset with merge_labels: wrap in SuperDataset
                merged_dataset = SuperDataset(
                    meta_data_list=source_datasets,
                    label_names=all_label_names,
                    merge_labels=spec.merge_labels,
                )
                for label_name in spec.merge_labels:
                    if label_name not in all_label_names:
                        all_label_names.append(label_name)
                merged_dataset.label_names = all_label_names
                merged_dataset._update_num_classes()
        else:
            merged_dataset = SuperDataset(
                meta_data_list=source_datasets,
                label_names=all_label_names,
                merge_labels=spec.merge_labels,
            )
            if spec.merge_labels:
                for label_name in spec.merge_labels:
                    if label_name not in all_label_names:
                        all_label_names.append(label_name)
                merged_dataset.label_names = all_label_names
                merged_dataset._update_num_classes()

        if len(merged_dataset) == 0:
            dataset_summaries = []
            for ds_spec in dataset_specs:
                params = ds_spec.source.model_dump()
                root = params.get("data_root") or params.get("root") or params.get("data_dir")
                machine_type = params.get("machine_type")
                summary = ds_spec.source.component_name
                if root is not None:
                    summary += f"(root={root})"
                meta_dir = params.get("meta_dir")
                if meta_dir is not None:
                    summary += f"[meta_dir={meta_dir}]"
                if machine_type is not None:
                    summary += f"[machine_type={machine_type}]"
                dataset_summaries.append(summary)
            details = ", ".join(dataset_summaries)
            recovery = ""
            if any(item.source.model_dump().get("download") is False for item in dataset_specs):
                recovery = (
                    " Enable dataset download if supported or set NEXUML_DATA_ROOT/data_root."
                )
            raise ValueError(
                "No samples found while building the dataset. "
                f"Check the configured data roots and filters: {details}.{recovery}"
            )

        merged_dataset.split_meta([spec.train_split, spec.val_split, spec.test_split])
        return merged_dataset

    def build(
        self,
        spec: DataSpec,
        default_batch_size: int | AutoBatchSizeSpec = 64,
        *,
        fixed_sample_splits: bool = False,
    ) -> NexuDataModule:
        dataset = self.build_dataset(spec, fixed_sample_splits=fixed_sample_splits)
        loader_spec = self._resolve_loader_spec(spec.loader, default_batch_size)

        return NexuDataModule(
            dataset=dataset,
            loader_spec=loader_spec,
            train_split=spec.train_split,
            val_split=spec.val_split,
            test_split=spec.test_split,
            split_by_column=getattr(dataset, "meta", None) is not None,
        )

    def _prepare_dataset(self, dataset: NexuDataset, ds_spec: DatasetSpec) -> NexuDataset:
        dataset.validate_split_type(ds_spec.split_type)
        meta = getattr(dataset, "meta", None)
        contract = ds_spec.temporal or dataset.temporal
        if contract is not None:
            required_columns = {
                key
                for key in (
                    contract.timestamp_key,
                    contract.episode_key,
                    contract.stream_key,
                    contract.split_group_key,
                )
                if key is not None
            }
            required_columns.update(
                name for name, feature in contract.features.items() if feature == "text"
            )
            required_columns.update(contract.feature_timestamp_keys.values())
            available_columns = set(meta.columns) if meta is not None else set()
            if missing := sorted(required_columns - available_columns):
                raise ValueError(f"Temporal dataset metadata columns are missing: {missing}")
            assert meta is not None
            timestamp = pd.to_numeric(meta[contract.timestamp_key], errors="coerce").to_numpy(
                dtype=float, na_value=np.nan
            )
            if not np.isfinite(timestamp).all():
                raise ValueError(
                    f"Nonfinite or missing temporal timestamp: {contract.timestamp_key}"
                )
            for feature, column in contract.feature_timestamp_keys.items():
                feature_time = pd.to_numeric(meta[column], errors="coerce").to_numpy(
                    dtype=float, na_value=np.nan
                )
                aligned = np.abs(timestamp - feature_time) <= contract.max_frame_skew_s
                if not aligned.all():
                    raise ValueError(
                        f"Temporal feature {feature!r} has {int((~aligned).sum())} "
                        f"missing or out-of-sync rows (skew limit {contract.max_frame_skew_s:g} s)"
                    )
            if dataset.temporal is not None and dataset.temporal != contract:
                raise ValueError("Configured temporal dataset schema disagrees with the source")
            dataset.temporal = contract
            meta[contract.timestamp_key] = timestamp
        if (
            meta is not None
            and ds_spec.max_samples is not None
            and len(dataset) > ds_spec.max_samples
        ):
            if dataset._split_groups() is not None:
                raise ValueError(
                    "max_samples would truncate temporal groups; select complete groups instead"
                )
            sample_idx = meta.sample(n=ds_spec.max_samples).index.tolist()
            dataset = dataset.take(sample_idx)
            meta = getattr(dataset, "meta", None)
            logger.info(
                "[%s] Sampled to %d rows", ds_spec.source.component_name, ds_spec.max_samples
            )

        if meta is not None:
            if ds_spec.split_type != "keep" or "split" not in meta.columns:
                meta["split"] = ds_spec.split_type

            meta["split"] = meta["split"].apply(
                lambda split_name: "val" if "val" in str(split_name) else split_name
            )
            meta["modality"] = ds_spec.modality

        dataset.modality = ds_spec.modality
        return dataset

    def _resolve_loader_spec(
        self,
        loader_spec: LoaderSpec,
        default_batch_size: int | AutoBatchSizeSpec,
    ) -> LoaderSpec:
        batch_size = loader_spec.batch_size or default_batch_size
        if isinstance(batch_size, AutoBatchSizeSpec):
            batch_size = batch_size.min

        return loader_spec.model_copy(update={"batch_size": batch_size})

    @staticmethod
    def _make_source_name(type_key: str, seen_types: dict[str, int]) -> str:
        occurrence = seen_types.get(type_key, 0)
        seen_types[type_key] = occurrence + 1
        return type_key if occurrence == 0 else f"{type_key}#{occurrence}"
