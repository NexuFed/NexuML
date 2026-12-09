"""The learning reference is explicit and does not alter the sensor smoke recipe."""

from nexuml.core.config import ResolvedConfig
from nexuml.core.scenario_registry import get_scenario_registry
from nexuml_library.scenarios.reinforcement.isaaclab import (
    isaac_cartpole_learning_ppo,
    isaac_cartpole_ppo,
)
from nexuml_library.scenarios.reinforcement.isaaclab_sensors import isaac_mixed_cartpole_ppo


def test_learning_recipe_keeps_native_task_and_declares_learning_budget():
    spec = isaac_cartpole_learning_ppo()
    environment = spec.interaction.environment
    training = spec.training
    assert environment.task == "Isaac-Cartpole"
    assert environment.physics == "newton_mjwarp"
    assert environment.task_config == isaac_cartpole_ppo().interaction.environment.task_config
    assert environment.describe().observations["observation"].shape == (4,)
    assert training.collector.num_envs_per_collector == 512
    assert training.frames_per_batch == 8192
    assert training.total_frames == 2097152
    assert training.seed == 0
    assert spec.policy_evaluation.episodes == 0
    algorithm = training.algorithm
    assert algorithm.actor_lr == algorithm.critic_lr == 0.001
    assert algorithm.update_epochs == 5
    assert algorithm.minibatch_size == 2048
    assert algorithm.entropy_coef == 0.005
    assert spec.pipeline.stages["policy"][0].component.hidden_dims == (32, 32)
    assert algorithm.critic.stages["value"][0].component.hidden_dims == (32, 32)
    restored = ResolvedConfig.from_yaml(ResolvedConfig.from_scenario(spec).to_yaml()).to_scenario()
    assert restored == spec


def test_learning_configuration_does_not_change_existing_recipes():
    state = isaac_cartpole_ppo()
    sensor = isaac_mixed_cartpole_ppo()
    isaac_cartpole_learning_ppo()
    assert state.training.total_frames == 50000
    assert state.training.algorithm.actor_lr == 0.0003
    assert sensor.training.total_frames == 256
    assert sensor.training.frames_per_batch == 64
    assert sensor.interaction.environment.task.endswith(":NexuML-Cartpole-Sensors")


def test_named_learning_recipe_is_headless_and_leaves_export_path_to_the_launch():
    spec = get_scenario_registry().get("isaac-cartpole-learning-ppo")()
    assert spec == isaac_cartpole_learning_ppo()
    assert spec.interaction is not None
    assert getattr(spec.interaction.environment, "viewer") is None
    assert not spec.exports
