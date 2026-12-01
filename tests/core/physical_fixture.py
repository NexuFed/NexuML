"""Synthetic physical reference shared by CPU-only tests."""

from nexuml.core.types import (
    InteractionContract,
    PhysicalSystemContract,
    PhysicalTensorContract,
    PolicySpec,
    TensorFieldContract,
)
from nexuml_library.action_adapters.adapters import GaussianActionAdapter
from nexuml_library.environments.isaaclab import IsaacBindings, IsaacLabEnvironment
from nexuml_library.reinforcement.algorithms.ppo import PPO
from nexuml_library.reinforcement.isaaclab import isaac_ppo
from nexuml_library.reinforcement.policies import continuous_policy_mlp


def physical_contract():
    joints = tuple(f"joint_{i}" for i in range(5))
    return InteractionContract(
        observations={
            "observation": TensorFieldContract(
                shape=(15,),
                dtype="float32",
                physical=PhysicalTensorContract(
                    units=("rad",) * 5 + ("rad/s",) * 5 + ("rad",) * 5,
                    frame="robot_joint",
                    joints=joints * 3,
                    sensor_id="simulation:joint-state-and-task-goal",
                ),
            )
        },
        actions={
            "action": TensorFieldContract(
                shape=(5,),
                dtype="float32",
                low=-1,
                high=1,
                rate_hz=30,
                physical=PhysicalTensorContract(
                    units=("rad",),
                    frame="robot_joint",
                    joints=joints,
                    control_mode="absolute_position",
                    scale=(0.5,),
                    offset=(0.0,),
                ),
            )
        },
        action_space="continuous",
        control_period_s=1 / 30,
        physical=PhysicalSystemContract(
            embodiment_id="simulation:synthetic-arm",
            asset_id="sha256:synthetic",
            asset_source="synthetic",
            calibration_id="synthetic",
        ),
    )


def physical_environment():
    return IsaacLabEnvironment(
        task="Synthetic-Arm",
        contract=physical_contract(),
        bindings=IsaacBindings(observations={"observation": ("policy",)}),
    )


def physical_ppo(total_frames=256, frames_per_batch=128, num_envs=8):
    environment = physical_environment()
    return isaac_ppo(
        "synthetic-arm-ppo",
        environment,
        total_frames,
        frames_per_batch,
        num_envs,
        pipeline=continuous_policy_mlp(
            action_dim=environment.describe().actions["action"].shape[0]
        ),
        policy=PolicySpec(action_adapter=GaussianActionAdapter()),
        algorithm=PPO(),
    )
