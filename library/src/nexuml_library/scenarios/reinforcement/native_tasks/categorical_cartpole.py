"""Register the categorical CartPole in a native worker."""

from nexuml_library.environments._isaaclab_tasks import register_native_task

_IMPLEMENTATION = "nexuml_library.scenarios.reinforcement.isaaclab_categorical_task"
register_native_task(
    "NexuML-Cartpole-Categorical",
    f"{_IMPLEMENTATION}:make_categorical_cartpole_environment",
    f"{_IMPLEMENTATION}:make_categorical_cartpole_config",
)
