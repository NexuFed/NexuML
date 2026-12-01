"""State-only Isaac PPO references with one direct native GPU batch."""

from nexuml.core.discovery import scenario
from nexuml.core.types import LayerSpec, PipelineSpec, PolicySpec, ScenarioSpec
from nexuml_library.action_adapters.adapters import GaussianActionAdapter
from nexuml_library.environments.isaaclab import IsaacLabEnvironment, isaac_task_config
from nexuml_library.environments._isaaclab_tasks import configure_state_reference
from nexuml_library.reinforcement.algorithms.ppo import PPO
from nexuml_library.reinforcement.isaaclab import isaac_ppo
from nexuml_library.reinforcement.policies import PolicyHead, continuous_policy_mlp


@scenario("isaac-cartpole-ppo")
def isaac_cartpole_ppo(total_frames=50_000, frames_per_batch=1_024, num_envs=32) -> ScenarioSpec:
    """Configure continuous cart effort, not categorical Gymnasium CartPole.

    Returns:
        A finite-frame Isaac Cartpole PPO scenario.
    """
    return isaac_ppo(
        "isaac-cartpole-ppo",
        IsaacLabEnvironment(
            task="Isaac-Cartpole",
            task_config=isaac_task_config(configure_state_reference),
            replay_view=((4.0, -6.0, 3.0), (0.0, 0.0, 1.5)),
        ),
        total_frames,
        frames_per_batch,
        num_envs,
        pipeline=continuous_policy_mlp(action_dim=1),
        policy=PolicySpec(action_adapter=GaussianActionAdapter()),
        algorithm=PPO(),
    )


@scenario("isaac-cartpole-learning-ppo")
def isaac_cartpole_learning_ppo(
    total_frames=2_097_152, frames_per_batch=8_192, num_envs=512
) -> ScenarioSpec:
    """Configure state-only Cartpole learning, retaining native rewards and resets.

    Returns:
        Vectorized Newton PPO with explicit Cartpole-specific learning settings.
    """
    return isaac_ppo(
        "isaac-cartpole-learning-ppo",
        IsaacLabEnvironment(
            task="Isaac-Cartpole",
            physics="newton_mjwarp",
            task_config=isaac_task_config(configure_state_reference),
            replay_view=((4.0, -6.0, 3.0), (0.0, 0.0, 1.5)),
        ),
        total_frames,
        frames_per_batch,
        num_envs,
        pipeline=continuous_policy_mlp(action_dim=1, hidden_dims=(32, 32)),
        policy=PolicySpec(action_adapter=GaussianActionAdapter()),
        algorithm=PPO(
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
        ),
    )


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
            task="Isaac-Reach-Franka",
            task_config=isaac_task_config(configure_state_reference),
            replay_view=((1.6, -1.6, 1.3), (0.0, 0.0, 0.45)),
        ),
        total_frames,
        frames_per_batch,
        num_envs,
        pipeline=continuous_policy_mlp(action_dim=7),
        policy=PolicySpec(action_adapter=GaussianActionAdapter()),
        algorithm=PPO(),
    )
