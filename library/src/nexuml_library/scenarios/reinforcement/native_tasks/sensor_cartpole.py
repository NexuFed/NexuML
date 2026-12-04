"""Register the camera CartPole in a native worker."""

from nexuml_library.environments._isaaclab_tasks import register_native_task

register_native_task(
    "NexuML-Cartpole-Sensors",
    "isaaclab.envs:ManagerBasedRLEnv",
    "isaaclab_tasks.core.cartpole.cartpole_manager_camera_env_cfg:CartpoleCameraEnvCfg",
)
