"""Policy bindings for the stock Isaac CartPole and Franka Reach tasks."""

from nexuml.core.types import (
    FactorySpec,
    InteractionContract,
    PhysicalTensorContract,
    TensorFieldContract,
)
from nexuml_library.environments.isaaclab import IsaacLabEnvironment
from nexuml_library.environments.isaaclab_config import IsaacBindings


_CART_EFFORT = PhysicalTensorContract(
    units=("N",),
    frame="joint",
    joints=("slider_to_cart",),
    control_mode="effort",
    scale=(100.0,),
    offset=(0.0,),
)
_ARM_POSITION = PhysicalTensorContract(
    units=("rad",),
    frame="joint",
    joints=tuple(f"panda_joint{i}" for i in range(1, 8)),
    control_mode="relative_position",
    scale=(0.5,),
    offset=(0.0, -0.569, 0.0, -2.810, 0.0, 3.037, 0.741),
)


def describe_direct_cartpole_controls(env) -> PhysicalTensorContract:
    """Verify the upstream direct CartPole's procedural action mapping.

    Returns:
        The qualified native cart effort controls.

    Raises:
        ValueError: If the actual joint or effort scale differs.
    """
    if (
        env.cfg.cart_dof_name != "slider_to_cart"
        or env.cfg.pole_dof_name != "cart_to_pole"
        or env.cfg.action_scale != 100.0
        or env.action_scale != 100.0
        or env.cartpole.find_joints("slider_to_cart")[1] != ["slider_to_cart"]
    ):
        raise ValueError("Native direct Cartpole control mapping differs from the policy")
    return _CART_EFFORT


def reference_environment(
    task="Isaac-Cartpole", *, physics="isaacsim_physx", **options
) -> IsaacLabEnvironment:
    """Declare one of the stock state references without importing the simulator.

    Returns:
        The selected native environment and explicit policy interface.
    """
    observation_width, period, physical, term, view, obs_description, mapping = {
        "Isaac-Cartpole": (
            4,
            1 / 60,
            _CART_EFFORT,
            "joint_effort",
            ((4.0, -6.0, 3.0), (0.0, 0.0, 1.5)),
            "Pinned Cartpole state-only policy observations.",
            "Joint order: slider_to_cart; continuous joint effort = 100 * action N.",
        ),
        "Isaac-Cartpole-Direct": (
            4,
            1 / 60,
            _CART_EFFORT,
            None,
            None,
            "Relative cart/pole positions followed by relative cart/pole velocities.",
            "Joint order: slider_to_cart; continuous joint effort = 100 * action N.",
        ),
        "Isaac-Reach-Franka": (
            32,
            1 / 30,
            _ARM_POSITION,
            "arm_action",
            ((1.6, -1.6, 1.3), (0.0, 0.0, 0.45)),
            "Pinned Franka Reach state-only policy observations.",
            "Joint order: panda_joint1, panda_joint2, panda_joint3, panda_joint4, "
            "panda_joint5, panda_joint6, panda_joint7; joint-position targets = "
            "pinned default joint pose + 0.5 * action rad (default-pose offsets).",
        ),
    }[task]
    return IsaacLabEnvironment(
        task=task,
        physics=physics,
        contract=InteractionContract(
            observations={
                "observation": TensorFieldContract(
                    shape=(observation_width,),
                    dtype="float32",
                    modality="vector",
                    description=obs_description,
                )
            },
            actions={
                "action": TensorFieldContract(
                    shape=(len(physical.joints),),
                    dtype="float32",
                    low=-1,
                    high=1,
                    rate_hz=1 / period,
                    physical=physical,
                    description=(
                        f"task={task}; physics={physics}; "
                        f"normalized dimensionless [-1, 1] controls; period={period} s. {mapping}"
                    ),
                ),
            },
            action_space="continuous",
            control_period_s=period,
        ),
        bindings=IsaacBindings(
            observations={"observation": ("policy",)},
            manager_action_term=term,
            direct_controls=(
                FactorySpec.from_factory(describe_direct_cartpole_controls)
                if term is None
                else None
            ),
        ),
        replay_view=view,
        **options,
    )
