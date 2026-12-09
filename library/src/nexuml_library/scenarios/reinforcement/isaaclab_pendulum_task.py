"""Physical controls of the native two-agent Isaac Pendulum task."""

from nexuml.core.types import PhysicalTensorContract

_CONTROLS = {
    "cart": ("slider_to_cart", 100.0, "N"),
    "pendulum": ("pole_to_pendulum", 50.0, "Nm"),
}


def pendulum_controls(agent: str) -> PhysicalTensorContract:
    """Declare one agent's effort mapping.

    Returns:
        The physical action contract for the selected agent.
    """
    joint, scale, unit = _CONTROLS[agent]
    return PhysicalTensorContract(
        units=(unit,),
        frame="joint",
        joints=(joint,),
        control_mode="effort",
        scale=(scale,),
        offset=(0.0,),
    )


def verify_controls(env, agent, field) -> None:
    """Read the native joint order and qualify the implemented control mapping.

    Raises:
        ValueError: If the actual implementation differs from the declared task.
    """
    from isaaclab_tasks.core.pendulum.pendulum_marl_env import PendulumMARLEnv

    cfg = env.cfg
    expected = pendulum_controls(agent)
    if (
        type(env) is not PendulumMARLEnv
        or cfg.cart_dof_name != _CONTROLS["cart"][0]
        or cfg.pole_dof_name != "cart_to_pole"
        or cfg.pendulum_dof_name != _CONTROLS["pendulum"][0]
        or cfg.cart_action_scale != _CONTROLS["cart"][1]
        or cfg.pendulum_action_scale != _CONTROLS["pendulum"][1]
        or env.robot.find_joints(expected.joints[0])[1] != list(expected.joints)
        or field.physical != expected
        or field.mapping_id is not None
    ):
        raise ValueError("Native Pendulum control implementation/mapping differs from the policy")
