"""Maintained task registration and explicit reference customization, loaded lazily."""

from __future__ import annotations

from typing import Any


def configure_state_reference(cfg: Any) -> None:
    """Retain the maintained manager references' explicitly selected state distribution."""
    cfg.observations.policy.enable_corruption = False
    cfg.observations.policy.history_length = 0


def register_native_task(task: str, entry_point: str, config: str) -> None:
    """Register an explicitly selected task through native Gym.

    Raises:
        ValueError: If an existing registration replaced a maintained task.
    """
    import gymnasium as gym

    registered = gym.registry.get(task)
    if registered is None:
        gym.register(
            id=task,
            entry_point=entry_point,
            disable_env_checker=True,
            kwargs={"env_cfg_entry_point": config},
        )
    elif (
        registered.entry_point != entry_point
        or registered.kwargs.get("env_cfg_entry_point") != config
    ):
        raise ValueError(f"The native task registration has been replaced: {task}")
