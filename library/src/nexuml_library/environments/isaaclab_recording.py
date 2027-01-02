"""Attach native HDF5 recording to an Isaac Lab manager task configuration."""

from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def rotate_episode_recording(env: Any, output: Path, *, first: bool) -> None:
    """Direct the existing native HDF5 handler to an unpublished per-attempt file."""
    handler = env.recorder_manager._dataset_file_handler
    staging = output / "dataset.incomplete.hdf5"
    if first:
        handler.close()
        (output / "dataset.hdf5").rename(staging)
        handler.open(str(staging), mode="r+")
    else:
        output.mkdir()
        handler.create(str(staging), env_name=getattr(env.cfg, "env_name", None))


def close_episode_recording(env: Any) -> None:
    """Flush and close the current recorder file without destroying its scene."""
    manager = env.recorder_manager
    manager.export_episodes()
    manager._dataset_file_handler.close()


def configure_episode_recording(
    cfg: Any,
    *,
    output: str,
    observations: dict[str, tuple[str, ...]],
    channels_last: tuple[str, ...] = (),
    privileged: tuple[str, ...] = (),
    max_steps: int = 1024,
) -> None:
    """Record pre-action observations and native transitions in a new local directory.

    The native recorder owns reset handling, episode success and HDF5 writes.
    Privileged keys are written under frames/privileged, outside policy observations.
    A rollout must supply its own total episode or step budget.

    Raises:
        ValueError: If the task or recording configuration cannot be mapped.
    """
    import torch

    from isaaclab.envs import ManagerBasedRLEnvCfg
    from isaaclab.envs.mdp.recorders.recorders_cfg import (
        PostStepProcessedActionsRecorderCfg,
        PostStepStatesRecorderCfg,
        PreStepActionsRecorderCfg,
    )
    from isaaclab.managers.recorder_manager import (
        RecorderManagerBaseCfg,
        RecorderTerm,
        RecorderTermCfg,
    )
    from isaaclab.utils import configclass

    if not isinstance(cfg, ManagerBasedRLEnvCfg):
        raise ValueError("Native episode recording requires a manager-based RL task")
    if cfg.recorders is not None and type(cfg.recorders) is not RecorderManagerBaseCfg:
        raise ValueError("Native task already declares recorder terms")
    if not observations or any(
        not key or "/" in key or not path for key, path in observations.items()
    ):
        raise ValueError("Record named observation tensors with nonempty native paths")
    if not set(channels_last) <= observations.keys() or max_steps < 1:
        raise ValueError("Recording requires mapped camera keys and a positive per-episode limit")
    if not set(privileged) <= observations.keys():
        raise ValueError("Privileged recording keys must have native observation paths")

    class ObservationsAndOutcomes(RecorderTerm):
        def record_pre_step(self):
            # Importing the environment class while configuring loads USD before Kit.
            env = cast("ManagerBasedRLEnv", self._env)
            step = env.episode_length_buf
            if (step >= max_steps).any():
                raise ValueError(f"Native recording exceeded {max_steps} steps without a reset")
            starting = (step == 0).nonzero(as_tuple=False).flatten()
            if starting.numel():
                # First action, rather than reset, avoids publishing initial-state-only episodes.
                def select_state(value):
                    if isinstance(value, dict):
                        return {key: select_state(child) for key, child in value.items()}
                    return value[starting]

                initial = select_state(env.scene.get_state(is_relative=True))
                env.recorder_manager.add_to_episodes("initial_state", initial, starting.tolist())
            fields = {}
            private = {}
            for key, path in observations.items():
                value: Any = env.obs_buf
                for part in path:
                    if not isinstance(value, dict) or part not in value:
                        raise ValueError(
                            f"Native recorder observation {key!r} has no path {path!r}"
                        )
                    value = value[part]
                if not isinstance(value, torch.Tensor):
                    raise ValueError(f"Native recorder observation {key!r} must be a tensor")
                target = private if key in privileged else fields
                target[key] = value.movedim(-1, -3) if key in channels_last else value
            frames = {
                "observations": fields,
                "timestamp": step.double() * env.step_dt,
            }
            if private:
                frames["privileged"] = private
            return "frames", frames

        def record_post_step(self):
            env = cast("ManagerBasedRLEnv", self._env)
            return "transitions", {
                "reward": env.reward_buf,
                "terminated": env.reset_terminated,
                "truncated": env.reset_time_outs,
            }

    @configclass
    class EpisodeRecorderCfg(RecorderManagerBaseCfg):
        frames = RecorderTermCfg(class_type=ObservationsAndOutcomes)
        state = PostStepStatesRecorderCfg()
        actions = PreStepActionsRecorderCfg()
        processed = PostStepProcessedActionsRecorderCfg()

    directory = Path(output).expanduser().resolve()
    directory.mkdir(parents=True, exist_ok=False)
    cfg.recorders = EpisodeRecorderCfg(dataset_export_dir_path=str(directory), export_in_close=True)
