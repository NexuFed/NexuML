"""Continuous/discrete CPU reference scenarios with overrideable frame budgets."""

from nexuml.core.discovery import scenario
from nexuml.core.types import (
    InteractionSpec,
    LoggingSpec,
    PolicySpec,
    ReinforcementLearningSpec,
    ScenarioSpec,
    TensorBoardSpec,
)
from nexuml_library.action_adapters.adapters import GaussianActionAdapter, CategoricalActionAdapter
from nexuml_library.environments.gymnasium import GymnasiumEnvironment
from nexuml_library.reinforcement.algorithms.ppo import PPO
from nexuml_library.reinforcement.algorithms.sac import SAC
from nexuml_library.reinforcement.algorithms.td3 import TD3
from nexuml_library.reinforcement.policies import continuous_policy_mlp, discrete_policy_mlp


@scenario("pendulum-sac")
def pendulum_sac(total_frames=50_000, frames_per_batch=64) -> ScenarioSpec:
    """Train a stochastic actor with one entropy and twin-Q update per frame.

    Returns:
        The direct Pendulum SAC scenario.
    """
    spec = pendulum_ppo(total_frames, frames_per_batch)
    spec.name = "pendulum-sac"
    spec.training.algorithm = SAC(updates_per_batch=frames_per_batch)
    return spec


@scenario("pendulum-td3")
def pendulum_td3(total_frames=50_000, frames_per_batch=64) -> ScenarioSpec:
    """Train the bounded Pendulum actor with one critic update per collected frame.

    Returns:
        The direct Pendulum TD3 scenario.
    """
    spec = pendulum_ppo(total_frames, frames_per_batch)
    spec.name = "pendulum-td3"
    spec.training.algorithm = TD3(updates_per_batch=frames_per_batch)
    return spec


@scenario("pendulum-ppo")
def pendulum_ppo(total_frames=50_000, frames_per_batch=1_024) -> ScenarioSpec:
    """Reference bounded continuous control.

    Returns:
        A finite-frame Pendulum PPO scenario.
    """
    return ScenarioSpec(
        name="pendulum-ppo",
        pipeline=continuous_policy_mlp(),
        interaction=InteractionSpec(environment=GymnasiumEnvironment(env_name="Pendulum-v1")),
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


@scenario("cartpole-ppo")
def cartpole_ppo(total_frames=50_000, frames_per_batch=1_024) -> ScenarioSpec:
    """Reference categorical control.

    Returns:
        A finite-frame CartPole PPO scenario.
    """
    return ScenarioSpec(
        name="cartpole-ppo",
        pipeline=discrete_policy_mlp(),
        interaction=InteractionSpec(environment=GymnasiumEnvironment(env_name="CartPole-v1")),
        policy=PolicySpec(action_adapter=CategoricalActionAdapter()),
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
