"""Maintained task registration and explicit reference customization, loaded lazily."""

from __future__ import annotations

from typing import Any


def configure_state_reference(cfg: Any) -> None:
    """Retain the maintained manager references' explicitly selected state distribution."""
    cfg.observations.policy.enable_corruption = False
    cfg.observations.policy.history_length = 0


def register_reference_tasks() -> None:
    """Register maintained tasks through native Gym, not a parallel simulator registry.

    Raises:
        ValueError: If an existing registration replaced a maintained task.
    """
    import gymnasium as gym

    manager = "isaaclab.envs:ManagerBasedRLEnv"
    for task, entry, config in (
        (
            "NexuML-Cartpole-Categorical",
            "nexuml_library.environments._isaaclab_categorical:make_categorical_cartpole_environment",
            "nexuml_library.environments._isaaclab_categorical:make_categorical_cartpole_config",
        ),
        (
            "NexuML-Cartpole-Sensors",
            manager,
            "isaaclab_tasks.core.cartpole.cartpole_manager_camera_env_cfg:CartpoleCameraEnvCfg",
        ),
    ):
        registered = gym.registry.get(task)
        if registered is None:
            gym.register(
                id=task,
                entry_point=entry,
                disable_env_checker=True,
                kwargs={"env_cfg_entry_point": config},
            )
        elif (
            registered.entry_point != entry
            or registered.kwargs.get("env_cfg_entry_point") != config
        ):
            raise ValueError(f"The maintained task registration has been replaced: {task}")
