"""Build configured Lightning callbacks."""

from __future__ import annotations

import logging
from typing import Any

from lightning.pytorch.callbacks import Callback, Checkpoint

from nexuml.core.log_paths import resolve_logs_root_str
from nexuml.core.types import CallbackSpec

logger = logging.getLogger(__name__)


def build_callbacks(
    callback_specs: list[CallbackSpec], *, save_model_artifacts: bool = True,
) -> list[Callback]:
    """Instantiate Lightning callbacks from portable factory specs.

    Returns:
        List of instantiated Lightning callback objects.

    Raises:
        TypeError: A required factory cannot construct a Callback.
        ValueError: A required callback declaration is invalid.
    """
    callbacks: list[Callback] = []
    for spec in callback_specs:
        if not save_model_artifacts:
            factory = spec.resolve()
            if isinstance(factory, type) and issubclass(factory, Checkpoint):
                raise ValueError("Save-free training cannot use checkpoint callbacks")
        try:
            callback = spec.build(**_resolve_callback_path_params(spec.kwargs))
            if not isinstance(callback, Callback):
                raise TypeError(f"Expected Callback, got {type(callback).__name__}")
        except (TypeError, ValueError) as exc:
            if spec.required:
                raise
            logger.warning("Could not build callback %r: %s", spec.factory, exc)
            continue
        if not save_model_artifacts and isinstance(callback, Checkpoint):
            raise ValueError("Save-free training cannot use checkpoint callbacks")
        callbacks.append(callback)
    return callbacks


def _resolve_callback_path_params(params: dict[str, Any]) -> dict[str, Any]:
    """Resolve relative callback output directories under NEXUML_LOGS_ROOT.

    Returns:
        Copy of *params* with relative ``dirpath``/``filepath`` values resolved
        to absolute paths under ``NEXUML_LOGS_ROOT``.
    """
    resolved = dict(params)
    for key in ("dirpath", "filepath"):
        value = resolved.get(key)
        if isinstance(value, str):
            resolved[key] = resolve_logs_root_str(value)
    return resolved
