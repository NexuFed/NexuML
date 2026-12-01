"""Native configuration and registration for the custom Cartpole example."""

from typing import Any


def cart_out_of_bounds(env, bounds, asset_cfg):
    """Capture a track exit before same-step reset.

    Returns:
        The native termination signal, unchanged.
    """
    from isaaclab.envs.mdp import joint_pos_out_of_manual_limit

    failed = joint_pos_out_of_manual_limit(env, bounds=bounds, asset_cfg=asset_cfg)
    outcomes = env.extras.setdefault("task_outcomes", {})
    outcomes.setdefault("task_counts", {})["cart_out_of_bounds"] = failed
    return failed


def configure_custom_cartpole(cfg: Any, *, episode_length_s: float, env_spacing: float) -> None:
    """Set the horizon and spacing and report the task's track exit.

    Raises:
        ValueError: If horizon or spacing is nonpositive.
    """
    if episode_length_s <= 0 or env_spacing <= 0:
        raise ValueError("Custom Cartpole horizon and environment spacing must be positive")
    cfg.observations.policy.enable_corruption = False
    cfg.observations.policy.history_length = 0
    cfg.episode_length_s = episode_length_s
    cfg.scene.env_spacing = env_spacing
    cfg.terminations.cart_out_of_bounds.func = cart_out_of_bounds


def make_custom_cartpole_config() -> Any:
    """Build the native configuration when Isaac Lab resolves the Gym registration.

    Returns:
        The native manager-based Cartpole configuration.
    """
    from isaaclab_tasks.core.cartpole.cartpole_manager_env_cfg import CartpoleEnvCfg

    cfg = CartpoleEnvCfg()
    configure_custom_cartpole(cfg, episode_length_s=3.0, env_spacing=2.0)
    return cfg


try:
    import gymnasium as gym
except ModuleNotFoundError as error:
    if error.name != "gymnasium":
        raise
else:
    task = "NexuML-Custom-Cartpole"
    entry_point = "isaaclab.envs:ManagerBasedRLEnv"
    config = f"{__name__}:make_custom_cartpole_config"
    registered = gym.registry.get(task)
    if registered is None:
        gym.register(
            id=task,
            entry_point=entry_point,
            kwargs={"env_cfg_entry_point": config},
            disable_env_checker=True,
        )
    elif (
        registered.entry_point != entry_point
        or registered.kwargs.get("env_cfg_entry_point") != config
    ):
        raise ValueError(f"The native task registration was replaced: {task}")
