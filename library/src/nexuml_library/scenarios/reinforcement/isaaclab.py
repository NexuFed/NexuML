"""State-only Isaac PPO references with one direct native GPU batch."""

from nexuml.core.discovery import scenario
from nexuml.core.types import (
    CollectorSpec,
    InteractionSpec,
    LayerSpec,
    LoggingSpec,
    PipelineSpec,
    PolicySpec,
    RLEvaluationSpec,
    ReinforcementLearningSpec,
    ScenarioSpec,
    TensorBoardSpec,
)
from nexuml_library.action_adapters.adapters import GaussianActionAdapter
from nexuml_library.environments.isaaclab import IsaacLabEnvironment, isaac_task_config
from nexuml_library.environments._isaaclab_tasks import configure_state_reference
from nexuml_library.reinforcement.algorithms.ppo import PPO
from nexuml_library.reinforcement.policies import PolicyHead, continuous_policy_mlp


def isaac_ppo(
    name, definition: IsaacLabEnvironment, total_frames, frames_per_batch, num_envs
) -> ScenarioSpec:
    """Build the state-only PPO recipe for a declared Isaac environment.

    Returns:
        The scenario with a direct GPU collector sized for the requested native batch.
    """
    return ScenarioSpec(
        name=name,
        pipeline=continuous_policy_mlp(action_dim=definition.describe().actions["action"].shape[0]),
        interaction=InteractionSpec(environment=definition),
        policy=PolicySpec(action_adapter=GaussianActionAdapter()),
        logging=LoggingSpec(tensorboard=TensorBoardSpec()),
        training=ReinforcementLearningSpec(
            algorithm=PPO(),
            total_frames=total_frames,
            frames_per_batch=frames_per_batch,
            accelerator="gpu",
            devices=1,
            seed=0,
            collector=CollectorSpec(
                backend="direct",
                num_collectors=1,
                num_envs_per_collector=num_envs,
                sync=True,
                env_device="cuda:0",
                storing_device="cuda:0",
            ),
            evaluation=RLEvaluationSpec(episodes=0, at_start=False, every_n_frames=None),
        ),
    )


@scenario("isaac-cartpole-ppo")
def isaac_cartpole_ppo(total_frames=50_000, frames_per_batch=1_024, num_envs=32) -> ScenarioSpec:
    """Configure continuous cart effort, not categorical Gymnasium CartPole.

    Returns:
        A finite-frame Isaac Cartpole PPO scenario.
    """
    return isaac_ppo(
        "isaac-cartpole-ppo",
        IsaacLabEnvironment(
            task="Isaac-Cartpole", task_config=isaac_task_config(configure_state_reference)
        ),
        total_frames,
        frames_per_batch,
        num_envs,
    )


@scenario("isaac-cartpole-learning-ppo")
def isaac_cartpole_learning_ppo(
    total_frames=2_097_152, frames_per_batch=8_192, num_envs=512
) -> ScenarioSpec:
    """Configure state-only Cartpole learning, retaining native rewards and resets.

    Returns:
        Vectorized Newton PPO with explicit Cartpole-specific learning settings.
    """
    spec = isaac_cartpole_ppo(total_frames, frames_per_batch, num_envs)
    spec.name = "isaac-cartpole-learning-ppo"
    spec.interaction.environment = spec.interaction.environment.model_copy(
        update={"physics": "newton_mjwarp"}
    )
    spec.pipeline = continuous_policy_mlp(hidden_dims=(32, 32))
    spec.training.algorithm = PPO(
        actor_lr=1e-3,
        critic_lr=1e-3,
        entropy_coef=0.005,
        update_epochs=5,
        minibatch_size=frames_per_batch // 4,
        critic=PipelineSpec(
            stages={
                "value": [
                    LayerSpec(
                        component=PolicyHead(hidden_dims=(32, 32)),
                        keys_in=["observation"],
                        keys_out=["state_value"],
                    )
                ]
            }
        ),
    )
    return spec


@scenario("isaac-franka-reach-ppo")
def isaac_franka_reach_ppo(
    total_frames=50_000, frames_per_batch=1_024, num_envs=32
) -> ScenarioSpec:
    """Configure normalized seven-joint position offsets around the default pose.

    Returns:
        A finite-frame Isaac Franka Reach PPO scenario.
    """
    return isaac_ppo(
        "isaac-franka-reach-ppo",
        IsaacLabEnvironment(
            task="Isaac-Reach-Franka", task_config=isaac_task_config(configure_state_reference)
        ),
        total_frames,
        frames_per_batch,
        num_envs,
    )
