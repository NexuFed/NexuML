"""MuJoCo CartPole through Gymnasium's stock continuous-control task."""

from nexuml.core.discovery import scenario
from nexuml.core.types import (
    InteractionSpec,
    LoggingSpec,
    PolicySpec,
    ReinforcementLearningSpec,
    ScenarioSpec,
    TensorBoardSpec,
)
from nexuml_library.action_adapters.adapters import GaussianActionAdapter
from nexuml_library.environments.gymnasium import GymnasiumEnvironment
from nexuml_library.reinforcement.algorithms.ppo import PPO
from nexuml_library.reinforcement.policies import continuous_policy_mlp


@scenario("mujoco-cartpole-ppo")
def mujoco_cartpole_ppo(total_frames=50_000, frames_per_batch=1_024) -> ScenarioSpec:
    """Train on four native state values and one continuous cart motor command.

    Returns:
        The stock MuJoCo CartPole PPO scenario.
    """
    return ScenarioSpec(
        name="mujoco-cartpole-ppo",
        pipeline=continuous_policy_mlp(action_dim=1),
        interaction=InteractionSpec(
            environment=GymnasiumEnvironment(env_name="InvertedPendulum-v5"),
        ),
        policy=PolicySpec(action_adapter=GaussianActionAdapter()),
        logging=LoggingSpec(tensorboard=TensorBoardSpec()),
        training=ReinforcementLearningSpec(
            algorithm=PPO(),
            total_frames=total_frames,
            frames_per_batch=frames_per_batch,
            accelerator="cpu",
            devices=1,
            seed=0,
        ),
    )
