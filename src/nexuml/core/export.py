"""Export, reload, and selective checkpoint loading for trained pipelines."""

from __future__ import annotations

import ast
import copy
import fnmatch
import hashlib
import importlib
import importlib.metadata
import json
import logging
import math
import pkgutil
import sys
from dataclasses import dataclass, field, is_dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, cast

import torch
from pydantic import BaseModel
from safetensors.torch import load_file as load_safetensors_file
from safetensors.torch import save_file as save_safetensors_file
from tensordict import TensorDict
from torch.package.package_exporter import PackageExporter
from torch.package.package_importer import PackageImporter

from nexuml.core.compiler import compile as compile_pipeline
from nexuml.core.compiler import compile_context_from_data, compile_context_from_interaction
from nexuml.core.compiler import compile_pipeline as compile_spec
from nexuml.core.artifact_input import VerifiedArtifact, resolve_verified_artifact
from nexuml.core.config import ResolvedConfig
from nexuml.core.pipeline import CompiledPipeline
from nexuml.core.policy import CompiledPolicy
from nexuml.core.serialization import lower_component, lower_model, restore_model_data
from nexuml.core.types import (
    CheckpointLoadSpec,
    InteractionContract,
    ReinforcementLearningSpec,
    ScenarioSpec,
)

logger = logging.getLogger(__name__)

PACKAGE_FILENAME = "pipeline.package"
PACKAGE_PICKLE_PACKAGE = "nexuml_export"
PACKAGE_PICKLE_NAME = "artifact.pkl"
LEGACY_PACKAGE_PICKLE_PACKAGE = "model"
LEGACY_PACKAGE_PICKLE_NAME = "pipeline.pkl"
REQUIREMENTS_FILENAME = "requirements.txt"
CHECKPOINT_SIDECAR = "lightning.ckpt"

# Modules that are expected to live in the target runtime environment.
_RUNTIME_EXTERN_PATTERNS = [
    # stdlib fragments that torch.package may otherwise try to intern
    "builtins",
    "collections",
    "copy",
    "datetime",
    "fnmatch",
    "importlib",
    "inspect",
    "io",
    "json",
    "logging",
    "pathlib",
    "sys",
    "typing",
    "typing_extensions",
    # heavy third-party runtime dependencies
    "torch.**",
    "torchaudio.**",
    "torchvision.**",
    "tensordict.**",
    "timm.**",
    "numpy.**",
    "librosa.**",
    "torchmetrics.**",
    "torchrl.**",
    "gymnasium.**",
    "lightning.**",
    "pydantic.**",
    "ruamel.**",
    "safetensors.**",
    "pandas.**",
    "yaml.**",
    "soundfile.**",
    "PIL.**",
    "tqdm.**",
    "sklearn.**",
    "scipy.**",
    "matplotlib.**",
    "umap.**",
    "transformers.**",
    "tokenizers.**",
    "huggingface_hub.**",
    "datasets.**",
    "lerobot.**",
    "diffusers.**",
    "nvidia.**",
    "onnxscript.**",
    "optuna.**",
    "mlflow.**",
    "dagshub.**",
    "dvclive.**",
    "typer.**",
    "rich.**",
    "ray.**",
    "pyarrow.**",
    "kubernetes.**",
    "psutil.**",
    # Source scanning follows lazy execution/CLI imports, not only inference calls.
    "lightning_utilities.**",
    "tensorboard.**",
    "uvicorn.**",
    "websockets.**",
    "fastapi.**",
    "starlette.**",
    "imageio.**",
    "imageio_ffmpeg.**",
]

# Top-level names covered by the extern policy.
_RUNTIME_TOP_LEVELS = {pat.rstrip(".*") for pat in _RUNTIME_EXTERN_PATTERNS if "**" in pat} | {
    pat for pat in _RUNTIME_EXTERN_PATTERNS if "**" not in pat
}

# Override module -> distribution name mapping for packages whose PyPI name
# differs from the import name.
_MODULE_DISTRIBUTION_OVERRIDES: dict[str, str] = {
    "PIL": "Pillow",
    "sklearn": "scikit-learn",
    "umap": "umap-learn",
    "yaml": "PyYAML",
    "ruamel": "ruamel.yaml",
}

_STDLIB_MODULES = sys.stdlib_module_names


@dataclass
class LoadReport:
    """Selective load result for package/state reuse."""

    matched: list[str] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)
    unexpected: list[str] = field(default_factory=list)
    excluded: list[str] = field(default_factory=list)
    shape_mismatched: list[str] = field(default_factory=list)
    parent_checkpoint: dict[str, str | int] | None = None
    stage_inventory: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, list[str]]:
        return {
            "matched": self.matched,
            "missing": self.missing,
            "unexpected": self.unexpected,
            "excluded": self.excluded,
            "shape_mismatched": self.shape_mismatched,
        }


@dataclass
class TrainingReload:
    """Reloaded package prepared for current-codebase training."""

    pipeline: CompiledPipeline
    lightning_module: Any
    scenario: ScenarioSpec
    metadata: dict[str, Any]
    report: LoadReport
    policy: CompiledPolicy | None = None


def _config_hash(config: ResolvedConfig) -> str:
    yaml_str = config.to_yaml()
    return hashlib.sha256(yaml_str.encode()).hexdigest()[:16]


def _policy_contract_hash(contract: dict) -> str:
    return hashlib.sha256(
        json.dumps(contract, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _make_json_safe(value: Any) -> Any:
    """Recursively convert common non-JSON types into plain JSON-safe values.

    Returns:
        A JSON-serializable representation of *value*.
    """
    # Lightning callback sentinels are provenance, not finite metric measurements.
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, (str, int, float, bool, type(None))):
        return value
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, torch.Tensor):
        return _make_json_safe(value.detach().cpu().tolist())
    if isinstance(value, Path):
        return str(value)
    # Pydantic v2 models
    if hasattr(value, "model_dump"):
        return _make_json_safe(value.model_dump(mode="json"))
    # dataclasses
    if is_dataclass(value) and not isinstance(value, type):
        from dataclasses import asdict

        return _make_json_safe(asdict(value))
    if isinstance(value, dict):
        return {str(k): _make_json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_make_json_safe(v) for v in value]
    if isinstance(value, set):
        return sorted(str(v) for v in value)
    return str(value)


def _artifact_metadata(
    pipeline: CompiledPipeline,
    metadata: dict[str, Any] | None = None,
    training_state: dict[str, Any] | None = None,
) -> dict[str, Any]:
    x_keys, y_keys = _infer_io_keys(pipeline.resolved_config)
    meta = {
        "schema_version": 2,
        "config_hash": _config_hash(pipeline.resolved_config),
        "exported_at": datetime.now(timezone.utc).isoformat(),
        "loss_keys": pipeline.loss_keys,
        "metric_keys": pipeline.metric_keys,
        "x_keys": x_keys,
        "y_keys": y_keys,
        "input_sizes": {k: list(v) for k, v in pipeline.input_sizes.items()},
        "optimizer_spec": _flatten_optimizer_spec(pipeline._optimizer_spec),
        "optimizer_spec_raw": pipeline._optimizer_spec,
        "scheduler_spec": pipeline._scheduler_spec,
        "training_state_available": bool(training_state),
    }
    if metadata:
        meta.update(metadata)
    return _make_json_safe(meta)


def _package_payload(
    pipeline: CompiledPipeline,
    metadata: dict[str, Any],
    training_state: dict[str, Any] | None = None,
    policy: CompiledPolicy | None = None,
) -> dict[str, Any]:
    packaged_policy = copy.deepcopy(policy).cpu().eval() if policy is not None else None
    packaged_pipeline = (
        packaged_policy.pipeline
        if packaged_policy is not None
        else copy.deepcopy(pipeline).cpu().eval()
    )
    return {
        "pipeline": packaged_pipeline,
        **({"policy": packaged_policy} if packaged_policy is not None else {}),
        "resolved_config": lower_model(pipeline.resolved_config),
        "metadata": _make_json_safe(metadata),
        "state_dict": {k: v.detach().cpu() for k, v in pipeline.state_dict().items()},
        "training_state": training_state or {},
    }


def _is_stdlib_module(module_name: str) -> bool:
    top = module_name.split(".")[0]
    return top in _STDLIB_MODULES


def _is_runtime_module(module_name: str) -> bool:
    top = module_name.split(".")[0]
    if top in _RUNTIME_TOP_LEVELS:
        return True
    if top in _STDLIB_MODULES:
        return True
    for pat in _RUNTIME_EXTERN_PATTERNS:
        if fnmatch.fnmatch(module_name, pat) or fnmatch.fnmatch(top, pat):
            return True
    return False


def _config_models(value):
    if isinstance(value, BaseModel):
        yield value
        for field_name in type(value).model_fields:
            yield from _config_models(getattr(value, field_name))
    elif isinstance(value, (dict, list, tuple)):
        for item in value.values() if isinstance(value, dict) else value:
            yield from _config_models(item)


def _discover_pipeline_module_packages(pipeline: CompiledPipeline | CompiledPolicy) -> set[str]:
    """Find source packages for concrete layers and the configuration pickled with them.

    Returns:
        Set of top-level package names that are not NexuML-owned or runtime deps.
    """
    packages: set[str] = set()
    config = (
        pipeline.pipeline if isinstance(pipeline, CompiledPolicy) else pipeline
    ).resolved_config
    for obj in (*pipeline.modules(), *_config_models(config)):
        top = type(obj).__module__.split(".")[0]
        if top in ("nexuml", "nexuml_library") or _is_runtime_module(top):
            continue
        packages.add(top)
    return packages


def _apply_package_policy(
    exporter: PackageExporter,
    pipeline: CompiledPipeline | CompiledPolicy,
    include_modules: list[str] | None = None,
) -> set[str]:
    """Apply the export packaging policy and return the set of externed modules.

    Order: externalize runtime deps, intern NexuML + library + discovered custom
    modules, then apply explicit includes. Deny known dev/test modules so they
    cannot be silently packaged.

    Returns:
        Set of discovered custom top-level package names.
    """
    # 1. Runtime / third-party modules stay external.
    for pattern in _RUNTIME_EXTERN_PATTERNS:
        exporter.extern(pattern)

    # 2. NexuML-owned and built-in library source modules are hermetic.
    exporter.intern("nexuml.**")
    exporter.intern("nexuml_library.**")

    # Test/dev sources cannot be interned, even when a config references one.
    exporter.deny("tests.**")
    exporter.deny("test_*.**")

    # 3. Include concrete layers and external definitions stored in the config.
    custom_packages = _discover_pipeline_module_packages(pipeline)
    for package in sorted(custom_packages):
        exporter.intern(f"{package}.**")

    # 4. Explicit user-provided include patterns for dynamic custom code.
    for pattern in include_modules or []:
        explicit_package = pattern.removesuffix(".**").removesuffix(".*")
        if explicit_package in custom_packages:
            continue
        if not _save_explicit_source_modules(exporter, pattern):
            exporter.intern(pattern)

    return custom_packages


def _save_explicit_source_modules(exporter: PackageExporter, pattern: str) -> bool:
    """Force-save source modules for an explicit include pattern.

    ``PackageExporter.intern()`` only affects modules discovered through pickle
    globals/source imports. Dynamic imports can stay invisible, so explicit
    includes also save importable ``.py`` modules under the requested package.

    Returns:
        True when at least one source file was saved.
    """
    package_name = pattern.removesuffix(".**").removesuffix(".*")
    if not package_name or any(ch in package_name for ch in "*?[]"):
        return False
    try:
        package = importlib.import_module(package_name)
    except Exception as exc:
        logger.warning("Could not import explicit include package %s: %s", package_name, exc)
        return False

    modules = [package]
    if hasattr(package, "__path__"):
        for info in pkgutil.walk_packages(package.__path__, prefix=f"{package.__name__}."):
            try:
                modules.append(importlib.import_module(info.name))
            except Exception as exc:
                logger.warning("Could not import explicit include module %s: %s", info.name, exc)

    saved = False
    for module in modules:
        source = getattr(module, "__file__", None)
        if source and source.endswith(".py"):
            exporter.save_source_file(module.__name__, source, dependencies=False)
            saved = True
    return saved


def _validate_package_policy(
    exporter: PackageExporter,
    custom_packages: set[str],
) -> None:
    """Ensure no NexuML-owned module leaked external and custom sources were interned.

    Raises:
        RuntimeError: If a NexuML-owned module is externalized or a custom
            source package could not be interned.
    """
    externed = set(exporter.externed_modules())
    interned = set(exporter.interned_modules())

    leaked = sorted(
        m for m in externed if m.startswith("nexuml.") or m.startswith("nexuml_library.")
    )
    if leaked:
        raise RuntimeError(
            f"NexuML-owned modules were externalized by torch.package: {leaked}. "
            "This usually means a non-source module was referenced; "
            "ensure all runtime dependencies are listed in the extern policy."
        )

    for package in sorted(custom_packages):
        package_interned = any(m == package or m.startswith(f"{package}.") for m in interned)
        package_externed = any(m == package or m.startswith(f"{package}.") for m in externed)
        if not package_interned and package_externed:
            raise RuntimeError(
                f"Custom source package '{package}' could not be interned. "
                "It may be a non-source (extension/bytecode) module or may not "
                "be importable from the filesystem. Add an explicit include "
                "pattern to export_package(include_modules=...) if the module "
                "is loaded dynamically."
            )


def _normalize_module_name(module_name: str) -> str:
    """Map a referenced module to its top-level import name.

    Returns:
        The top-level import name of *module_name*.
    """
    return module_name.split(".")[0]


def _resolve_distribution(module_name: str) -> tuple[str, str | None]:
    """Return (distribution_name, version) for an external module.

    Returns:
        Tuple of distribution name and installed version (or None if unknown).
    """
    top = _normalize_module_name(module_name)
    dist = _MODULE_DISTRIBUTION_OVERRIDES.get(top, top)
    try:
        version = importlib.metadata.version(dist)
    except Exception:
        version = None
    return dist, version


def _collect_external_dependencies(
    exporter: PackageExporter,
    *,
    inference_only: bool = False,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Collect external source dependencies, or inferred actor installation needs.

    Policy inference excludes dormant settings dispatch and type-only imports;
    archive externs and supervised requirements retain the full source contract.

    Returns:
        Tuple of (structured dependency entries, requirements.txt lines).
    """
    externed = sorted(set(exporter.externed_modules()))
    if inference_only:
        required = _policy_requirement_modules(exporter)
        externed = [module for module in externed if module in required]
    entries: list[dict[str, Any]] = []
    lines: list[str] = []
    seen: set[str] = set()

    for module_name in externed:
        if _is_stdlib_module(module_name):
            continue
        top = _normalize_module_name(module_name)
        if top in ("nexuml", "nexuml_library"):
            continue
        dist, version = _resolve_distribution(module_name)
        if dist in seen:
            continue
        seen.add(dist)
        entries.append(
            {
                "module": top,
                "distribution": dist,
                "version": version,
                "specifier": f"{dist}=={version}" if version else dist,
                "reason": "extern",
            }
        )
        lines.append(f"{dist}=={version}" if version else dist)

    return entries, lines


def _policy_requirement_modules(exporter: PackageExporter) -> set[str]:
    """Find policy requirements without dormant settings-dispatch dependencies.

    The archive still contains complete source and its declared externs. Only
    installation requirements omit dispatch methods that actor inference never
    calls; other source imports, including custom actor imports, remain intact.

    Returns:
        Modules reachable through the policy's inference dependency boundary.
    """

    class SettingsImports(ast.NodeTransformer):
        """Keep imports executed when portable settings are loaded."""

        def __init__(self, deferred_dispatch: bool):
            self.deferred_dispatch = deferred_dispatch

        def visit_FunctionDef(self, node):
            return ast.Pass() if self.deferred_dispatch else self.generic_visit(node)

        visit_AsyncFunctionDef = visit_FunctionDef

        def visit_If(self, node):
            if (isinstance(node.test, ast.Name) and node.test.id == "TYPE_CHECKING") or (
                isinstance(node.test, ast.Attribute)
                and isinstance(node.test.value, ast.Name)
                and node.test.value.id == "typing"
                and node.test.attr == "TYPE_CHECKING"
            ):
                return node.orelse or ast.Pass()
            return self.generic_visit(node)

    graph = exporter.dependency_graph
    settings_modules = {
        "nexuml.execution",
        "nexuml.execution.definitions",
        "nexuml.data.loaders.definitions",
    }
    # Custom imports may invoke settings' lazy exports eagerly while loading an actor.
    custom_dispatch = any(
        not attrs.get("is_pickle")
        and module.split(".")[0] not in {"nexuml", "nexuml_library"}
        and any(dependency in settings_modules for dependency in graph.successors(module))
        for module, attrs in graph.nodes.items()
    )
    pending = [
        module
        for module, attrs in graph.nodes.items()
        if attrs.get("is_pickle") or not list(graph.predecessors(module))
    ]
    required: set[str] = set()
    while pending:
        module = pending.pop()
        if module in required:
            continue
        required.add(module)
        dependencies = list(graph.successors(module))
        settings = module in settings_modules and not custom_dispatch
        if settings or module == "nexuml.core.factory":
            attrs = graph.nodes[module]
            source = ast.unparse(SettingsImports(settings).visit(ast.parse(attrs["source"])))
            # Use Torch's resolver so relative imports and imported submodules agree.
            dependencies = exporter._get_dependencies(source, module, attrs["is_package"])
        pending.extend(dependencies)
    return required


def _load_checkpoint_metadata(
    checkpoint_path: Path, *, raw: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Load and normalize Lightning checkpoint provenance for package metadata.

    Returns:
        JSON-safe dictionary of checkpoint-derived metadata.
    """
    checkpoint_path = Path(checkpoint_path)
    if raw is None:
        raw = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if not isinstance(raw, dict):
        return {"source": str(checkpoint_path)}

    callbacks = raw.get("callbacks") or {}
    model_checkpoint_state: dict[str, Any] | None = None
    for key, value in callbacks.items():
        if "ModelCheckpoint" in key and isinstance(value, dict):
            model_checkpoint_state = value
            break

    checkpoint_meta: dict[str, Any] = {
        "source": str(checkpoint_path),
        "epoch": raw.get("epoch"),
        "global_step": raw.get("global_step"),
        "hyper_parameters": _make_json_safe(raw.get("hyper_parameters") or {}),
        "callbacks": _make_json_safe(callbacks),
        "loops": _make_json_safe(raw.get("loops") or {}),
        "optimizer_states_count": len(raw.get("optimizer_states", []) or []),
        "scheduler_states_count": len(raw.get("lr_schedulers", []) or []),
    }

    if isinstance(model_checkpoint_state, dict):
        checkpoint_meta["best_model_path"] = model_checkpoint_state.get("best_model_path")
        checkpoint_meta["best_model_score"] = _make_json_safe(
            model_checkpoint_state.get("best_model_score")
        )
        checkpoint_meta["monitor"] = model_checkpoint_state.get("monitor")
        checkpoint_meta["mode"] = model_checkpoint_state.get("mode")

    logged_metrics = raw.get("logged_metrics") or {}
    if logged_metrics:
        checkpoint_meta["validation_metrics"] = _make_json_safe(
            {k: v for k, v in logged_metrics.items() if k.startswith("val/")}
        )

    checkpoint_meta["nexuml_eval"] = _make_json_safe(raw.get("nexuml_eval") or {})
    checkpoint_meta["nexuml_post_train"] = _make_json_safe(raw.get("nexuml_post_train") or {})

    return checkpoint_meta


def _training_state_from_checkpoint(checkpoint: dict[str, Any]) -> dict[str, Any]:
    return {
        "epoch": checkpoint.get("epoch"),
        "global_step": checkpoint.get("global_step"),
        "optimizers": checkpoint.get("optimizer_states", []),
        "schedulers": checkpoint.get("lr_schedulers", []),
        "callbacks": checkpoint.get("callbacks", {}),
        "loops": checkpoint.get("loops", {}),
    }


def _extern_runtime_dependencies(exporter: PackageExporter) -> None:
    """Legacy helper: keep runtime modules external.

    Prefer :func:`_apply_package_policy` for full policy handling.
    """
    for pattern in _RUNTIME_EXTERN_PATTERNS:
        exporter.extern(pattern)


def export_package(
    pipeline: CompiledPipeline | CompiledPolicy,
    path: Path,
    metadata: dict[str, Any] | None = None,
    lightning_module: Any | None = None,
    trainer: Any | None = None,
    checkpoint_path: str | Path | None = None,
    include_modules: list[str] | None = None,
    source_metadata: dict[str, Any] | None = None,
) -> Path:
    """Export a pipeline or complete deployable policy as a package directory.

    Args:
        pipeline: Compiled pipeline to export.
        path: Destination directory.
        metadata: Optional provenance metadata merged into the artifact.
        lightning_module: Optional Lightning module for checkpoint sidecars.
        trainer: Optional Lightning trainer for training-state sidecars.
        checkpoint_path: Optional source Lightning checkpoint to preserve.
        include_modules: Optional glob patterns for additional source modules to
            intern (useful for dynamic imports invisible to torch.package).
        source_metadata: Optional metadata describing the export source (e.g.
            CLI checkpoint path). Merged into *metadata*.

    Returns:
        Path to the created export directory.

    Raises:
        ValueError: If RL export supplies only a neural pipeline, not its complete policy.
            Also raised if a policy's source physical-frame counter is invalid.
    """
    policy = pipeline if isinstance(pipeline, CompiledPolicy) else None
    pipeline = policy.pipeline if policy is not None else cast(CompiledPipeline, pipeline)
    config = pipeline.resolved_config
    fitted_scenario = getattr(lightning_module, "scenario", None)
    if not (
        getattr(config, "save_model_artifacts", True)
        and getattr(fitted_scenario, "save_model_artifacts", True)
    ):
        raise ValueError("Save-free scenarios do not export models")
    if isinstance(config.training, ReinforcementLearningSpec) and policy is None:
        raise ValueError("RL export requires the complete CompiledPolicy; use result.policy")
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)

    metadata = {**(metadata or {}), **(source_metadata or {})}
    if policy is not None:
        assert config.interaction is not None and config.policy is not None
        contract = policy.contract.model_dump(mode="json")
        metadata.update(
            {
                "artifact_kind": "policy",
                "interaction_contract": contract,
                "interaction_contract_hash": _policy_contract_hash(contract),
                "environment": lower_component(config.interaction.environment),
                "action_adapter": lower_component(config.policy.action_adapter)
                if config.policy.action_adapter is not None
                else None,
                "pipeline_state_prefix": "pipeline.",
                "x_keys": list(policy.contract.groups or policy.contract.observations),
                "y_keys": [],
                "action_keys": list(policy.contract.groups or policy.contract.actions),
            }
        )
        if isinstance(config.training, ReinforcementLearningSpec):
            metadata["training_mode"] = config.training.mode
            metadata["algorithm"] = lower_component(config.training.algorithm)

    # Gather training state from the live trainer when available.
    training_state: dict[str, Any] = {}
    if trainer is not None and policy is None:
        optimizers = trainer.optimizers if hasattr(trainer, "optimizers") else []
        lr_schedulers = (
            trainer.lr_scheduler_configs if hasattr(trainer, "lr_scheduler_configs") else []
        )
        training_state = {
            "trainer": {
                "current_epoch": int(getattr(trainer, "current_epoch", 0)),
                "global_step": int(getattr(trainer, "global_step", 0)),
            },
            "optimizers": [opt.state_dict() for opt in optimizers],
            "schedulers": [
                cfg.scheduler.state_dict() if hasattr(cfg, "scheduler") else {}
                for cfg in lr_schedulers
            ],
        }

    checkpoint_raw: dict[str, Any] | None = None
    if checkpoint_path is not None:
        checkpoint_path = Path(checkpoint_path)
        checkpoint_raw = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        if isinstance(checkpoint_raw, dict):
            if policy is None:
                metadata["checkpoint"] = _load_checkpoint_metadata(
                    checkpoint_path, raw=checkpoint_raw
                )
                training_state = _training_state_from_checkpoint(checkpoint_raw)
            else:
                # The policy adapter may have deliberately removed training data and callbacks.
                metadata["checkpoint"] = {
                    "source": str(checkpoint_path),
                    "epoch": checkpoint_raw.get("epoch"),
                    "global_step": checkpoint_raw.get("global_step"),
                }
        # Preserve the original checkpoint as a sidecar.
        import shutil

        if policy is None:
            shutil.copy2(checkpoint_path, path / CHECKPOINT_SIDECAR)

    if policy is not None:
        from nexuml.tracking.logger import mlflow_run_id

        if isinstance(checkpoint_raw, dict):
            owner_config = checkpoint_raw.get("hyper_parameters", {}).get("scenario") or {}
            handoff = owner_config.get("policy_handoff")
        else:
            owner_config = getattr(lightning_module, "scenario", None) or config
            declared = getattr(owner_config, "policy_handoff", None)
            handoff = declared.model_dump(mode="json") if declared is not None else None
        if handoff:
            metadata["policy_handoff"] = handoff
        owner_trainer = trainer or getattr(lightning_module, "_trainer", None)
        run_id = (
            checkpoint_raw.get("nexuml_mlflow_run_id")
            if isinstance(checkpoint_raw, dict)
            else mlflow_run_id(getattr(owner_trainer, "loggers", None))
        )
        if isinstance(run_id, str) and run_id:
            metadata["source_mlflow_run_id"] = run_id
        frames = None
        if isinstance(config.training, ReinforcementLearningSpec):
            hparams = {}
            if checkpoint_path is not None:
                if isinstance(checkpoint_raw, dict):
                    frames = checkpoint_raw.get("state_dict", {}).get("frames")
                    hparams = checkpoint_raw.get("hyper_parameters") or {}
            else:
                owner = lightning_module
                if owner is None and trainer is not None:
                    owner = getattr(trainer, "lightning_module", None)
                if owner is not None and getattr(owner, "policy", None) is policy:
                    frames = getattr(owner, "frames", None)
                    hparams = getattr(owner, "hparams", {})
                    if (hparams.get("runtime_metadata") or {}).get("parent_checkpoint"):
                        metadata["global_step"] = owner.global_step
            if (hparams.get("runtime_metadata") or {}).get("parent_checkpoint"):
                provenance = metadata["checkpoint"] if checkpoint_path is not None else metadata
                provenance["hyper_parameters"] = {
                    key: hparams[key] for key in ("scenario", "runtime_metadata")
                }
            if isinstance(frames, torch.Tensor):
                if frames.ndim != 0:
                    raise ValueError("Source physical training frames must be a scalar counter")
                frames = frames.item()
            if frames is not None and (type(frames) is not int or frames < 0):
                raise ValueError("Source physical training frames must be a nonnegative integer")
        metadata["training_frames"] = frames
        if checkpoint_path is not None:
            with checkpoint_path.open("rb") as source:
                metadata.setdefault("checkpoint", {"source": str(checkpoint_path)})["sha256"] = (
                    hashlib.file_digest(source, "sha256").hexdigest()
                )

    meta = _artifact_metadata(pipeline, metadata=metadata, training_state=training_state)

    torch.save(
        {k: v.detach().cpu() for k, v in pipeline.state_dict().items()}, path / "state_dict.pt"
    )
    pipeline.resolved_config.save(path / "resolved_config.yaml")
    if policy is not None:
        torch.save(policy.action_adapter.state_dict(), path / "action_adapter_state.pt")
        meta["policy_files_sha256"] = {}
        for filename in ("state_dict.pt", "action_adapter_state.pt"):
            with (path / filename).open("rb") as source:
                meta["policy_files_sha256"][filename] = hashlib.file_digest(
                    source, "sha256"
                ).hexdigest()
    if training_state:
        torch.save(training_state, path / "training_state.pt")

    package_path = path / PACKAGE_FILENAME
    # Save the legacy pipeline entry first so torch.package resolves the full
    # dependency graph; we then read the actual externed modules and write the
    # primary payload with the dependency manifest included.
    with PackageExporter(str(package_path)) as exporter:
        custom_packages = _apply_package_policy(
            exporter, policy if policy is not None else pipeline, include_modules=include_modules
        )

        payload = _package_payload(pipeline, meta, training_state=training_state, policy=policy)
        exporter.save_pickle(
            LEGACY_PACKAGE_PICKLE_PACKAGE,
            LEGACY_PACKAGE_PICKLE_NAME,
            payload["pipeline"],
        )
        if policy is not None:
            exporter.save_pickle("nexuml_export", "policy.pkl", payload["policy"])

        external_deps, requirements_lines = _collect_external_dependencies(exporter)
        meta["external_dependencies"] = external_deps
        if policy is not None:
            # Preserve the archive's complete source manifest, not its dormant install needs.
            _, requirements_lines = _collect_external_dependencies(exporter, inference_only=True)

        payload["metadata"] = _make_json_safe(meta)
        exporter.save_pickle(PACKAGE_PICKLE_PACKAGE, PACKAGE_PICKLE_NAME, payload)

        _validate_package_policy(exporter, custom_packages)

    if requirements_lines:
        (path / REQUIREMENTS_FILENAME).write_text("\n".join(requirements_lines) + "\n")
    else:
        (path / REQUIREMENTS_FILENAME).write_text("")
    (path / "metadata.json").write_text(json.dumps(meta, indent=2, default=str))

    # Generate or preserve a Lightning checkpoint sidecar.
    sidecar_path = path / CHECKPOINT_SIDECAR
    if policy is None and not sidecar_path.exists():
        if checkpoint_path is not None:
            # Already copied above.
            pass
        elif trainer is not None and getattr(trainer, "model", None) is not None:
            trainer.save_checkpoint(str(sidecar_path))
        elif lightning_module is not None:
            torch.save(
                {
                    "state_dict": lightning_module.state_dict(),
                    "epoch": 0,
                    "global_step": 0,
                    "hyper_parameters": _make_json_safe(
                        getattr(lightning_module, "hparams", {}) or {}
                    ),
                },
                sidecar_path,
            )

    logger.info("Exported pipeline to %s", path)
    return path


def _load_packaged_payload(package_path: Path | VerifiedArtifact) -> dict[str, Any]:
    if isinstance(package_path, VerifiedArtifact):
        package_path.seek(0)
        importer = PackageImporter(package_path)
    else:
        importer = PackageImporter(str(package_path))
    try:
        return importer.load_pickle(PACKAGE_PICKLE_PACKAGE, PACKAGE_PICKLE_NAME, map_location="cpu")
    except Exception:
        # Legacy fallback used by older NexuFL adapters.
        legacy_pipeline = importer.load_pickle(
            LEGACY_PACKAGE_PICKLE_PACKAGE,
            LEGACY_PACKAGE_PICKLE_NAME,
            map_location="cpu",
        )
        resolved_config = _normalize_config(getattr(legacy_pipeline, "resolved_config", None))
        if resolved_config is not None:
            x_keys, y_keys = _infer_io_keys(resolved_config)
        else:
            x_keys, y_keys = [], []
        return {
            "pipeline": legacy_pipeline,
            "resolved_config": resolved_config,
            "metadata": {
                "loss_keys": dict(getattr(legacy_pipeline, "loss_keys", {})),
                "x_keys": x_keys,
                "y_keys": y_keys,
                "input_sizes": {
                    key: list(value)
                    for key, value in dict(getattr(legacy_pipeline, "input_sizes", {})).items()
                },
                "optimizer_spec": _flatten_optimizer_spec(
                    dict(getattr(legacy_pipeline, "_optimizer_spec", {}))
                ),
            },
            "state_dict": {k: v.detach().cpu() for k, v in legacy_pipeline.state_dict().items()},
            "training_state": {},
        }


def _infer_io_keys(config: ResolvedConfig) -> tuple[list[str], list[str]]:
    x_keys = list(compile_context_from_data(config.data).input_sizes)

    y_candidates: list[str] = []
    y_candidates.extend([target.key for target in config.data.targets])
    if config.data.merge_labels:
        y_candidates.extend(config.data.merge_labels.keys())

    for stage_layers in config.pipeline.stages.values():
        for layer_spec in stage_layers:
            if isinstance(layer_spec.label_key, str):
                y_candidates.append(layer_spec.label_key)
            elif layer_spec.label_key:
                y_candidates.extend(layer_spec.label_key)

    y_keys = list(dict.fromkeys(y_candidates))
    if not y_keys:
        # NexuFL TrainerV1 adapters expect at least one target key.
        y_keys = ["target"]
    return x_keys, y_keys


def _flatten_optimizer_spec(optimizer_spec: dict[str, Any]) -> dict[str, Any]:
    if not optimizer_spec:
        return {"type": "adam", "lr": 1e-3}

    target = str(optimizer_spec.get("factory") or optimizer_spec.get("type", "adam"))
    opt_type = target.rsplit(":", 1)[-1].rsplit(".", 1)[-1].lower()
    params = dict(optimizer_spec.get("kwargs") or optimizer_spec.get("params", {}))
    flattened = {"type": opt_type}

    if "lr" in params:
        flattened["lr"] = params["lr"]
    if "weight_decay" in params:
        flattened["weight_decay"] = params["weight_decay"]
    if "momentum" in params:
        flattened["momentum"] = params["momentum"]

    return flattened


def _normalize_config(config: Any) -> ResolvedConfig | None:
    if config is None:
        return None
    if isinstance(config, ResolvedConfig):
        return config
    if hasattr(config, "model_dump"):
        return ResolvedConfig.model_validate(config)
    if isinstance(config, dict):
        return ResolvedConfig.model_validate(restore_model_data(config, ResolvedConfig))
    raise TypeError(f"Unsupported packaged config type: {type(config)!r}")


@dataclass(frozen=True)
class VerifiedTrainerCheckpoint:
    """Scenario and original tensor names from one verified, strictly decoded trainer archive."""

    scenario: ScenarioSpec
    state_dict: dict[str, torch.Tensor]
    global_step: int
    sha256: str


def _trainer_config(raw, source) -> ResolvedConfig:
    hyper_parameters = raw.get("hyper_parameters") if isinstance(raw, dict) else None
    if (
        not isinstance(raw, dict)
        or "pytorch-lightning_version" not in raw
        or not isinstance(raw.get("state_dict"), dict)
        or not isinstance(raw.get("optimizer_states"), list)
        or not isinstance(raw.get("loops"), dict)
        or type(raw.get("global_step")) is not int
        or raw["global_step"] < 0
        or type(raw.get("epoch")) is not int
        or raw["epoch"] < 0
        or not isinstance(hyper_parameters, dict)
        or not isinstance(hyper_parameters.get("scenario"), dict)
    ):
        raise ValueError(f"Phase initialization needs a complete trainer checkpoint: {source}")
    config = _normalize_config(hyper_parameters["scenario"])
    assert config is not None
    return config


def load_verified_trainer_checkpoint(source: VerifiedArtifact) -> VerifiedTrainerCheckpoint:
    """Decode the pinned bytes once, without resuming or retaining optimizer state.

    Returns:
        The scenario, original tensor names, training step, and digest.

    Raises:
        TypeError: If the input is not a verified artifact.
    """
    if not isinstance(source, VerifiedArtifact):
        raise TypeError("Trainer stream requires a verified artifact")
    source.seek(0)
    raw = torch.load(source, map_location="cpu", weights_only=True)
    config = _trainer_config(raw, f"sha256:{source.sha256}")
    return VerifiedTrainerCheckpoint(
        config.to_scenario(), raw["state_dict"], raw["global_step"], source.sha256
    )


def _trainer_tensors(inner):
    if any(key.startswith("policy.pipeline.") for key in inner):
        return {
            key.removeprefix("policy.pipeline."): value
            for key, value in inner.items()
            if key.startswith("policy.pipeline.")
        }
    return {key.removeprefix("pipeline."): value for key, value in inner.items()}


def _load_artifact(
    source: Path | VerifiedArtifact, *, record_parent: bool = False
) -> tuple[dict[str, torch.Tensor], ResolvedConfig | None, dict[str, Any]]:
    if isinstance(source, VerifiedArtifact):
        if not record_parent:
            raise ValueError("Verified trainer stream requires strict parent loading")
        parent = load_verified_trainer_checkpoint(source)
        config = ResolvedConfig.from_scenario(parent.scenario)
        return (
            _trainer_tensors(parent.state_dict),
            config,
            {
                "parent_checkpoint": {
                    "source": f"sha256:{parent.sha256}",
                    "sha256": parent.sha256,
                    "global_step": parent.global_step,
                    "scenario": config.name,
                    "training_mode": getattr(config.training, "mode", "offline"),
                }
            },
        )
    source = Path(source)
    if source.is_dir():
        package_path = source / PACKAGE_FILENAME
        if package_path.exists():
            payload = _load_packaged_payload(package_path)
            config = _normalize_config(payload.get("resolved_config"))
            metadata = dict(payload.get("metadata", {}))
            return payload["state_dict"], config, metadata
        config = ResolvedConfig.load(source / "resolved_config.yaml")
        metadata = json.loads((source / "metadata.json").read_text())
        state_dict = _load_state_file(source / "state_dict.pt", metadata)
        return state_dict, config, metadata

    if source.suffix == ".safetensors":
        state_dict = load_safetensors_file(str(source))
        manifest_path = source.with_suffix(".json")
        metadata = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
        config = None
        return state_dict, config, metadata

    if source.suffix == ".package":
        payload = _load_packaged_payload(source)
        config = _normalize_config(payload.get("resolved_config"))
        metadata = dict(payload.get("metadata", {}))
        return payload["state_dict"], config, metadata

    metadata = {}
    config = None
    digest = None
    with source.open("rb") as stream:
        if record_parent:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
            stream.seek(0)
        raw = torch.load(stream, map_location="cpu", weights_only=True)
    if digest is not None:
        config = _trainer_config(raw, source)
        metadata["parent_checkpoint"] = {
            "source": str(source.resolve()),
            "sha256": digest,
            "global_step": raw["global_step"],
            "scenario": config.name,
            "training_mode": getattr(config.training, "mode", "offline"),
        }
    # Lightning .ckpt files wrap model weights: {"state_dict": {...}, "epoch": N, ...}
    # The pipeline is stored as self.pipeline, so keys carry a "pipeline." prefix.
    # Strip it so the keys match the exported-package convention.
    if isinstance(raw, dict) and "state_dict" in raw and "epoch" in raw:
        return _trainer_tensors(raw["state_dict"]), config, metadata
    return raw, None, {}


def _load_state_file(path: Path, metadata: dict):
    with path.open("rb") as stream:
        if metadata.get("artifact_kind") == "policy":
            expected = metadata.get("policy_files_sha256", {}).get(path.name)
            if expected != hashlib.file_digest(stream, "sha256").hexdigest():
                raise ValueError(f"Policy artifact integrity check failed for {path.name}")
            stream.seek(0)
        return torch.load(stream, map_location="cpu", weights_only=True)


def _load_policy_contract(metadata: dict) -> InteractionContract:
    contract = metadata.get("interaction_contract")
    if not isinstance(contract, dict) or metadata.get("interaction_contract_hash") != (
        _policy_contract_hash(contract)
    ):
        raise ValueError("Policy artifact integrity check failed for the interaction contract")
    return InteractionContract.model_validate(contract)


def _matches_any(name: str, patterns: list[str]) -> bool:
    return any(fnmatch.fnmatch(name, pattern) for pattern in patterns)


def _stage_inventory(pipeline: CompiledPipeline, selected: set[str]) -> dict[str, Any]:
    """Describe registered stage tensors; aliases mean identical Python objects.

    Returns:
        Stage tensors, identity-based alias groups, and unique parameter counts.
    """
    stages: dict[str, Any] = {}
    aliases: dict[int, list[str]] = {}
    unique_parameters: dict[int, torch.Tensor] = {}
    for stage_name, stage in pipeline.stages.items():
        tensors: dict[str, Any] = {}
        parameters: dict[int, torch.Tensor] = {}
        for kind, entries in (
            ("parameter", stage.named_parameters(remove_duplicate=False)),
            ("buffer", stage.named_buffers(remove_duplicate=False)),
        ):
            for name, tensor in entries:
                full_name = f"stages.{stage_name}.{name}"
                tensors[full_name] = {
                    "kind": kind,
                    "shape": list(tensor.shape),
                    "dtype": str(tensor.dtype),
                    "state": "selected" if full_name in selected else "retained",
                }
                aliases.setdefault(id(tensor), []).append(full_name)
                if kind == "parameter":
                    tensors[full_name]["trainable"] = tensor.requires_grad
                    parameters[id(tensor)] = tensor
                    unique_parameters[id(tensor)] = tensor
        stages[stage_name] = {
            "tensors": tensors,
            "parameter_elements": _parameter_counts(parameters),
        }
    return {
        "stages": stages,
        "alias_groups": [names for names in aliases.values() if len(names) > 1],
        "parameter_elements": _parameter_counts(unique_parameters),
        "alias_identity": "python_object",
    }


def _parameter_counts(parameters: dict[int, torch.Tensor]) -> dict[str, int]:
    trainable = sum(param.numel() for param in parameters.values() if param.requires_grad)
    frozen = sum(param.numel() for param in parameters.values() if not param.requires_grad)
    return {"total": trainable + frozen, "trainable": trainable, "frozen": frozen}


def _matching_checkpoint_layers(source_layers, target_layers) -> bool:
    if len(source_layers) != len(target_layers):
        return False
    for source, target in zip(source_layers, target_layers, strict=True):
        old, new = lower_model(source), lower_model(target)
        locators = source.component.checkpoint_locator_fields()
        if (
            type(source.component) is type(target.component)
            and locators == target.component.checkpoint_locator_fields()
        ):
            for locator in locators:
                old["component"]["params"].pop(locator, None)
                new["component"]["params"].pop(locator, None)
        if old != new:
            return False
    return True


def load_weights(
    pipeline: CompiledPipeline,
    source: str | Path,
    checkpoint: CheckpointLoadSpec | None = None,
    *,
    include: list[str] | None = None,
    exclude: list[str] | None = None,
    allow_missing: bool | None = None,
    allow_shape_mismatch: bool | None = None,
    freeze_loaded: bool | None = None,
) -> LoadReport:
    """Selectively load weights into an already-compiled pipeline.

    With selectors and both permissive flags disabled, every selected tensor
    must match before any state is loaded. State outside the selection is retained.

    Returns:
        LoadReport summarising matched, missing, and excluded keys.

    Raises:
        ValueError: On shape mismatch or unexpected missing keys when not allowed.
    """
    checkpoint = checkpoint or CheckpointLoadSpec()
    include = include if include is not None else list(checkpoint.include)
    exclude = exclude if exclude is not None else list(checkpoint.exclude)
    allow_missing = checkpoint.allow_missing if allow_missing is None else allow_missing
    allow_shape_mismatch = (
        checkpoint.allow_shape_mismatch if allow_shape_mismatch is None else allow_shape_mismatch
    )
    freeze_loaded = checkpoint.freeze_loaded if freeze_loaded is None else freeze_loaded

    strict_selection = bool(include or exclude) and not allow_missing and not allow_shape_mismatch
    if not isinstance(source, VerifiedArtifact):
        source = resolve_verified_artifact(source) or Path(source)
    if (
        isinstance(source, VerifiedArtifact)
        and checkpoint.source_sha256 is not None
        and source.sha256 != checkpoint.source_sha256
    ):
        raise ValueError("Trainer checkpoint SHA-256 differs from the selected parent")
    if checkpoint.source_sha256 is not None and not checkpoint.require_trainer_checkpoint:
        raise ValueError("A source SHA-256 requires a strict trainer checkpoint")
    if checkpoint.require_trainer_checkpoint and (
        not strict_selection
        or (isinstance(source, Path) and (source.suffix != ".ckpt" or not source.is_file()))
    ):
        raise ValueError(
            "Phase initialization needs a trainer .ckpt file and strict include/exclude selectors"
        )
    state_dict, source_config, metadata = _load_artifact(
        source, record_parent=checkpoint.require_trainer_checkpoint
    )
    if (
        checkpoint.source_sha256 is not None
        and metadata["parent_checkpoint"]["sha256"] != checkpoint.source_sha256
    ):
        raise ValueError("Trainer checkpoint SHA-256 differs from the selected parent")
    target_state = pipeline.state_dict(keep_vars=strict_selection)
    filtered_state: dict[str, torch.Tensor] = {}
    report = LoadReport(
        parent_checkpoint=metadata["parent_checkpoint"]
        if checkpoint.require_trainer_checkpoint
        else None
    )
    for key, value in state_dict.items():
        if include and not _matches_any(key, include):
            report.excluded.append(key)
            continue
        if exclude and _matches_any(key, exclude):
            report.excluded.append(key)
            continue
        if key not in target_state:
            report.unexpected.append(key)
            continue
        if strict_selection and target_state[key].dtype != value.dtype:
            raise ValueError(
                f"Dtype mismatch for {key}: {value.dtype} vs {target_state[key].dtype}"
            )
        if tuple(target_state[key].shape) != tuple(value.shape):
            report.shape_mismatched.append(key)
            if allow_shape_mismatch:
                continue
            raise ValueError(
                f"Shape mismatch for {key}: source={tuple(value.shape)} "
                f"target={tuple(target_state[key].shape)}"
            )
        filtered_state[key] = value
        report.matched.append(key)

    required = list(target_state)
    if strict_selection:
        required = [
            key
            for key in required
            if (not include or _matches_any(key, include)) and not _matches_any(key, exclude)
        ]
        if report.unexpected:
            raise ValueError(f"Invalid strict checkpoint selection: unexpected {report.unexpected}")
        unmatched = [
            pattern
            for pattern in include
            if not any(fnmatch.fnmatch(key, pattern) for key in required)
        ]
        if unmatched:
            raise ValueError(f"Checkpoint include selects no target tensors: {unmatched}")
        if checkpoint.require_trainer_checkpoint:
            unmatched = [
                pattern
                for pattern in exclude
                if not any(fnmatch.fnmatch(key, pattern) for key in target_state)
            ]
            if unmatched:
                raise ValueError(f"Checkpoint exclude selects no target tensors: {unmatched}")
        if not required:
            raise ValueError("Strict checkpoint selection excludes every target tensor")
        aliases: dict[int, str] = {}
        for key, tensor in target_state.items():
            earlier = aliases.setdefault(id(tensor), key)
            if earlier == key:
                continue
            new, old = filtered_state.get(key), filtered_state.get(earlier)
            if (new is None) != (old is None) or (
                new is not None and old is not None and not torch.equal(new, old)
            ):
                raise ValueError(
                    f"Checkpoint selection conflicts for tied tensors {earlier} and {key}"
                )
        storage_groups: dict[tuple[torch.device, int], list[tuple[str, torch.Tensor]]] = {}
        registered = dict(pipeline.named_buffers(remove_duplicate=False))
        registered.update(target_state)
        for key, tensor in registered.items():
            if tensor.layout != torch.strided or tensor.device.type == "meta":
                continue
            storage = tensor.untyped_storage()
            if storage.nbytes() and storage.data_ptr():
                storage_groups.setdefault((tensor.device, storage.data_ptr()), []).append(
                    (key, tensor)
                )
        for group in storage_groups.values():
            if len({id(tensor) for _, tensor in group}) > 1 and any(
                name in filtered_state for name, _ in group
            ):
                raise ValueError(
                    f"Checkpoint selection touches distinct tensors sharing storage: "
                    f"{[name for name, _ in group]}"
                )
    report.missing = [key for key in required if key not in filtered_state]
    if report.missing and not allow_missing:
        raise ValueError(f"Missing keys after selective load: {report.missing}")

    if checkpoint.require_trainer_checkpoint:
        assert source_config is not None
        target_config = pipeline.resolved_config
        stages = {name.split(".")[1] for name in required if name.startswith("stages.")}
        for stage in sorted(stages):
            source_layers = source_config.pipeline.stages.get(stage, ())
            target_layers = target_config.pipeline.stages[stage]
            if not _matching_checkpoint_layers(source_layers, target_layers):
                raise ValueError(
                    f"Parent checkpoint stage {stage!r} has different layer definitions"
                )
            for layer in target_layers:
                inputs = (
                    layer.keys_in.values() if isinstance(layer.keys_in, dict) else layer.keys_in
                )
                for key in inputs:
                    if source_config.data.input_contracts.get(
                        key
                    ) != target_config.data.input_contracts.get(key):
                        raise ValueError(
                            f"Parent checkpoint stage {stage!r} has a different {key!r} contract"
                        )

    pipeline.load_state_dict(filtered_state, strict=False)

    if freeze_loaded:
        matched_prefixes = tuple(report.matched)
        for name, param in pipeline.named_parameters():
            if name in matched_prefixes:
                param.requires_grad_(False)

    if checkpoint.require_trainer_checkpoint:
        report.stage_inventory = _stage_inventory(pipeline, set(report.matched))

    return report


def load_package(
    path: Path,
) -> tuple[CompiledPipeline | CompiledPolicy, ResolvedConfig, dict[str, Any]]:
    """Reload an exported pipeline into the current codebase.

    Returns:
        Tuple of ``(pipeline, resolved_config, metadata)``.

    Raises:
        ValueError: If no scenario config is found in the artifact.
    """
    state_dict, config, metadata = _load_artifact(Path(path))
    if config is None:
        raise ValueError(f"Cannot reconstruct pipeline from {path}: no scenario config found.")
    current_hash = _config_hash(config)
    saved_hash = metadata.get("config_hash", "")
    if current_hash != saved_hash:
        logger.warning(
            "Config hash mismatch during load: saved=%s current=%s",
            saved_hash,
            current_hash,
        )

    scenario = config.to_scenario()
    policy = None
    if metadata.get("artifact_kind") == "policy":
        assert scenario.policy is not None
        contract = _load_policy_contract(metadata)
        pipeline = (
            compile_spec(
                scenario.pipeline,
                context=compile_context_from_interaction(contract),
                resolved_config=config,
            )
            if isinstance(scenario.training, ReinforcementLearningSpec)
            else compile_pipeline(scenario, restore_policy=True)
        )
        policy = CompiledPolicy.from_pipeline(pipeline, contract)
        adapter_state = Path(path) / "action_adapter_state.pt"
        if Path(path).is_dir() and adapter_state.exists():
            policy.action_adapter.load_state_dict(_load_state_file(adapter_state, metadata))
        else:
            package_path = Path(path) / PACKAGE_FILENAME if Path(path).is_dir() else Path(path)
            packaged_policy = _load_packaged_payload(package_path)["policy"]
            policy.action_adapter.load_state_dict(packaged_policy.action_adapter.state_dict())
    else:
        pipeline = compile_pipeline(scenario)
    pipeline.load_state_dict(state_dict, strict=False)
    return policy if policy is not None else pipeline, config, metadata


def _restore_packaged_policy(model, metadata) -> CompiledPolicy:
    if (
        metadata.get("artifact_kind") != "policy"
        or not callable(model)
        or any(
            getattr(model, name, None) is None
            for name in ("pipeline", "action_adapter", "contract")
        )
        or not callable(getattr(model, "parameters", None))
    ):
        raise ValueError("Expected a complete exported policy package")
    policy = cast(CompiledPolicy, model)
    # torch.package isolates model classes; restore portable contract metadata.
    policy.contract = _load_policy_contract(metadata)
    return policy


def load_inference_package(
    path: Path | VerifiedArtifact,
) -> tuple[CompiledPipeline | CompiledPolicy, ResolvedConfig, dict[str, Any]]:
    """Load the packaged pipeline object directly from the torch.package artifact.

    If private components are absent from the local registry, a complete policy
    retains its archived config for inspection. Pass a scenario explicitly for
    operations requiring a live environment.

    Returns:
        Tuple of ``(pipeline, resolved_config, metadata)``.

    Raises:
        FileNotFoundError: If no package artifact exists at *path*.
        UnknownComponentError: If a component is unavailable and there is no archived policy config.
    """
    if isinstance(path, VerifiedArtifact):
        payload = _load_packaged_payload(path)
    else:
        path = Path(path)
        package_path = path / PACKAGE_FILENAME if path.is_dir() else path
        if not package_path.exists():
            raise FileNotFoundError(f"No package artifact found at {package_path}")
        payload = _load_packaged_payload(package_path)
    metadata = dict(payload.get("metadata", {}))
    if isinstance(path, VerifiedArtifact):
        pipeline = _restore_packaged_policy(payload.get("policy"), metadata)
        metadata["verified_source_sha256"] = path.sha256
    else:
        pipeline = payload.get("policy", payload["pipeline"])
    from nexuml.core.registry import UnknownComponentError

    try:
        config = _normalize_config(payload["resolved_config"])
    except UnknownComponentError:
        if "policy" not in payload or not callable(
            getattr(pipeline.pipeline.resolved_config, "to_scenario", None)
        ):
            raise
        # A materialized policy already carries its typed scenario and private
        # definitions in the archive's namespace.
        config = pipeline.pipeline.resolved_config
    if "policy" in payload:
        pipeline.pipeline.resolved_config = config
    else:
        pipeline.resolved_config = config
    if not isinstance(path, VerifiedArtifact) and "policy" in payload:
        pipeline.contract = _load_policy_contract(metadata)
    assert config is not None, "Config must not be None for inference package"
    return pipeline, config, metadata


def load_package_for_training(
    path: Path,
    scenario: ScenarioSpec | None = None,
    checkpoint: CheckpointLoadSpec | None = None,
) -> TrainingReload:
    """Reload a package into the current codebase for resume or fine-tuning.

    Returns:
        TrainingReload with pipeline, lightning module, scenario, and load report.

    Raises:
        ValueError: If no scenario is provided and the artifact has no packaged config.
    """
    state_dict, config, metadata = _load_artifact(Path(path))
    scenario = scenario or (config.to_scenario() if config is not None else None)
    if scenario is None:
        raise ValueError("A scenario must be provided when the artifact has no packaged config.")

    if isinstance(scenario.training, ReinforcementLearningSpec) or (
        scenario.interaction is not None and scenario.policy is not None
    ):
        from nexuml.training.lightning import create_runtime_artifacts

        runtime = create_runtime_artifacts(scenario, apply_selective_checkpoint=False)
        report = load_weights(runtime.pipeline, path, checkpoint=checkpoint)
        if metadata.get("artifact_kind") == "policy":
            loaded, _, _ = load_package(path)
            assert isinstance(loaded, CompiledPolicy) and runtime.policy is not None
            runtime.policy.action_adapter.load_state_dict(loaded.action_adapter.state_dict())
        assert runtime.lightning_module.scenario is not None
        return TrainingReload(
            runtime.pipeline,
            runtime.lightning_module,
            runtime.lightning_module.scenario,
            metadata,
            report,
            runtime.policy,
        )

    pipeline = compile_pipeline(scenario)
    report = load_weights(
        pipeline,
        path,
        checkpoint=checkpoint,
    )

    from nexuml.training.lightning import NexuLightningModule

    lightning_module = NexuLightningModule(pipeline)
    return TrainingReload(
        pipeline=pipeline,
        lightning_module=lightning_module,
        scenario=scenario,
        metadata=metadata,
        report=report,
    )


def export_safetensors(
    pipeline: CompiledPipeline,
    path: Path,
    include: list[str] | None = None,
    exclude: list[str] | None = None,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Export pipeline weights as SafeTensors plus a JSON manifest.

    Returns:
        Path to the created ``.safetensors`` file.

    Raises:
        ValueError: If the scenario disables model artifacts.
    """
    if not getattr(pipeline.resolved_config, "save_model_artifacts", True):
        raise ValueError("Save-free scenarios do not export models")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    include = include or []
    exclude = exclude or []

    state_dict: dict[str, torch.Tensor] = {}
    for key, value in pipeline.state_dict().items():
        if include and not _matches_any(key, include):
            continue
        if exclude and _matches_any(key, exclude):
            continue
        state_dict[key] = value.detach().cpu()

    save_safetensors_file(state_dict, str(path))
    manifest = _artifact_metadata(pipeline, metadata=metadata)
    manifest["included_keys"] = sorted(state_dict.keys())
    manifest["format"] = "safetensors"
    path.with_suffix(".json").write_text(json.dumps(manifest, indent=2, default=str))
    return path


class _OnnxWrapper(torch.nn.Module):
    def __init__(self, pipeline: CompiledPipeline, input_key: str, output_key: str):
        super().__init__()
        self.pipeline = copy.deepcopy(pipeline).cpu().eval()
        self.input_key = input_key
        self.output_key = output_key

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        td = TensorDict({self.input_key: x}, batch_size=[x.shape[0]])
        x_out, _ = self.pipeline(td, None)
        return x_out[self.output_key]


def export_onnx(
    pipeline: CompiledPipeline,
    path: Path,
    input_key: str | None = None,
    output_key: str = "reconstructed",
    opset_version: int = 18,
) -> Path:
    """Export an inference-only ONNX graph for single-input pipelines.

    Returns:
        Path to the created ``.onnx`` file.

    Raises:
        ImportError: If the ``onnxscript`` package is not installed.
        ValueError: If the scenario disables model artifacts.
    """
    if not getattr(pipeline.resolved_config, "save_model_artifacts", True):
        raise ValueError("Save-free scenarios do not export models")
    try:
        import onnxscript  # noqa: F401
    except ImportError as exc:
        raise ImportError("ONNX export requires the 'onnxscript' package.") from exc

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    config = pipeline.resolved_config
    input_key = input_key or config.data.feature_key
    source = config.data.source
    if source is None and config.data.datasets:
        source = config.data.datasets[0].source
    source_shape = getattr(source, "feature_shape", (128,))
    context = compile_context_from_data(config.data)
    input_shape = context.input_sizes.get(input_key, tuple(source_shape))
    leaf = context.input_metadata.get(input_key)
    dummy = (
        torch.zeros(1, *input_shape, dtype=getattr(torch, leaf["dtype"]))
        if leaf is not None
        else torch.randn(1, *input_shape)
    )
    wrapper = _OnnxWrapper(pipeline, input_key=input_key, output_key=output_key)
    torch.onnx.export(
        wrapper,
        (dummy,),
        str(path),
        input_names=[input_key],
        output_names=[output_key],
        opset_version=opset_version,
        dynamic_axes={input_key: {0: "batch"}, output_key: {0: "batch"}},
    )
    return path


def infer(
    pipeline: CompiledPipeline | CompiledPolicy,
    x: TensorDict,
    y: TensorDict | None = None,
) -> TensorDict:
    """Run inference on a pipeline (eval mode, no grad).

    Returns:
        Output TensorDict from the pipeline.
    """
    pipeline.eval()
    with torch.no_grad():
        if isinstance(pipeline, CompiledPolicy) or hasattr(pipeline, "action_adapter"):
            return pipeline(x)
        x_out, _ = pipeline(x, y)
    return x_out
