"""Native control identity for Isaac Lab's Shadow Hand handover task."""

from importlib import import_module

from nexuml.core.types import TensorFieldContract

CONTROL_MAPPING = "isaac.shadow-handover.normalized-joint-tendon-limits.v1"


def verify_controls(env, agent: str, action: TensorFieldContract) -> None:
    """Verify the qualified non-affine joint and tendon mapping.

    Raises:
        ValueError: If the action contract or native limit decoding differs.
    """
    implementation = import_module("isaaclab_tasks.core.handover.handover_env").HandoverEnv
    config = import_module("isaaclab_tasks.core.handover.handover_env_cfg")

    cfg = env.cfg
    if (
        agent not in ("right_hand", "left_hand")
        or action.mapping_id != CONTROL_MAPPING
        or action.physical is not None
        or type(env) is not implementation
        or cfg.act_moving_average != 1.0
        or tuple(cfg.actuated_joint_names) != tuple(config.JOINT_NAMES)
        or tuple(cfg.actuated_tendon_names) != tuple(config.TENDON_NAMES)
        or cfg.actuated_tendon_position_limits != config.TENDON_POSITION_LIMITS
    ):
        raise ValueError("Native Handover joint/tendon/target-EMA mapping mismatch")
