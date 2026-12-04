"""Re-render missing RGB from native Isaac Lab HDF5 scene snapshots."""

from __future__ import annotations

import json
import math
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, cast

import numpy as np
import torch

from nexuml.core.components import EnvironmentBuildContext
from nexuml_library.data.hdf5 import _h5py, _local_dataset, _local_link

if TYPE_CHECKING:
    from nexuml_library.environments.isaaclab import IsaacLabEnvironment


def rerender_episode_rgb(
    environment: IsaacLabEnvironment,
    source: Path,
    output: Path,
    *,
    camera_keys: tuple[str, ...],
    seed: int,
    device: str,
    max_steps: int = 1024,
) -> None:
    """Write a new v1 recording with missing pre-action RGB frames filled in.

    Supply the matching native scene, action contract, and calibrated raw camera
    bindings. The original recording remains the authority for actions and time.

    Raises:
        FileExistsError: If the output already exists.
        ValueError: If the recording and the native task cannot be matched.
    """
    from nexuml_library.environments._isaaclab_runtime import _IsaacLabRuntime

    if not camera_keys or len(set(camera_keys)) != len(camera_keys) or max_steps < 1:
        raise ValueError("Select distinct camera keys and a positive replay step limit")
    for key in camera_keys:
        field = environment.contract.observations.get(key)
        if (
            not key
            or "/" in key
            or field is None
            or field.modality != "rgb"
            or field.sensor is None
            or field.sensor.raw_layout != "HWC"
            or field.sensor.raw_dtype != "uint8"
        ):
            raise ValueError(f"Replay requires a calibrated raw HWC RGB observation: {key!r}")

    source = source.expanduser().resolve()
    output = output.expanduser().absolute()
    if output.exists():
        raise FileExistsError(output)
    h5 = _h5py()
    with TemporaryDirectory(dir=output.parent) as directory:
        staged = Path(directory) / output.name
        shutil.copyfile(source, staged)
        with h5.File(staged, "r+") as recording:
            if recording.attrs.get("format_version") != 1:
                raise ValueError("Camera replay requires Isaac Lab HDF5 format version 1")
            episodes = _local_link(recording, "data", h5)
            settings = json.loads(episodes.attrs.get("env_args", "{}"))
            native_task = environment.task.split(":")[-1]
            if not len(episodes) or settings.get("env_name") not in (None, "", native_task):
                raise ValueError("Recorded task does not match the replay environment")
            with environment.job_scope(), torch.inference_mode():
                runtime = cast(
                    _IsaacLabRuntime,
                    environment.build(EnvironmentBuildContext("eval", seed=seed, device=device)),
                )
                try:
                    from isaaclab.envs import ManagerBasedRLEnv

                    env = runtime.native
                    if not isinstance(env, ManagerBasedRLEnv) or env.recorder_manager.active_terms:
                        raise ValueError("Use a manager-based replay task without active recorders")
                    sim = settings.get("sim_args", {})
                    for key, actual in (("dt", env.physics_dt), ("decimation", env.cfg.decimation)):
                        if key in sim and not math.isclose(sim[key], actual, rel_tol=1e-6):
                            raise ValueError(f"Recorded {key} differs from the replay environment")
                    runtime.reset(seed=seed)
                    scene = env.scene.get_state(is_relative=True)
                    for name in episodes:
                        episode = _local_link(episodes, name, h5)
                        actions = _local_dataset(episode, "actions", h5)
                        count = actions.shape[0] if actions.ndim == 2 else 0
                        if (
                            actions.shape != (count, env.action_manager.total_action_dim)
                            or actions.dtype.kind != "f"
                            or not 1 <= count <= max_steps
                            or episode.attrs.get("num_samples", count) != count
                            or not np.isfinite(actions[:]).all()
                        ):
                            raise ValueError(f"Invalid native actions or frame count for {name!r}")
                        frames = (
                            _local_link(episode, "frames", h5)
                            if "frames" in episode
                            else episode.create_group("frames")
                        )
                        if "timestamp" in frames:
                            clock = _local_dataset(episode, "frames/timestamp", h5)[:]
                            if clock.shape != (count,) or not np.allclose(
                                clock - clock[0], np.arange(count) * env.step_dt, rtol=0, atol=1e-6
                            ):
                                raise ValueError(
                                    f"Recorded clock for {name!r} differs from replay rate"
                                )
                        elif not {"dt", "decimation"} <= sim.keys():
                            raise ValueError(f"No recorded control period for {name!r}")
                        cameras = (
                            _local_link(frames, "observations", h5)
                            if "observations" in frames
                            else frames.create_group("observations")
                        )
                        if any(key in cameras for key in camera_keys):
                            raise ValueError(f"Replay would overwrite recorded RGB in {name!r}")
                        for index in range(count):
                            initial = index == 0
                            path = "initial_state" if initial else "states"
                            state = _scene_snapshot(
                                episode,
                                path,
                                scene,
                                0 if initial else index - 1,
                                1 if initial else count,
                                h5,
                            )
                            observations, _ = env.reset_to(
                                state, seed=int(episode.attrs.get("seed", seed)), is_relative=True
                            )
                            raw = runtime._state(observations)
                            for key in camera_keys:
                                frame = raw[key][0].movedim(-1, 0).cpu().numpy()
                                if index == 0:
                                    cameras.create_dataset(
                                        key,
                                        shape=(count, *frame.shape),
                                        dtype=frame.dtype,
                                        chunks=(1, *frame.shape),
                                        compression="gzip",
                                    )
                                cameras[key][index] = frame
                finally:
                    runtime.close()
            recording.attrs.setdefault("parent_recording", str(source))
        output.hardlink_to(staged)


def _scene_snapshot(episode, path, template, index, length, h5):
    if isinstance(template, dict):
        if not template:
            return {}
        group = _local_link(episode, path, h5)
        if {key for key, value in template.items() if not isinstance(value, dict) or value} != set(
            group
        ):
            raise ValueError(f"Recorded scene entities differ from replay at {path!r}")
        return {
            key: _scene_snapshot(episode, f"{path}/{key}", value, index, length, h5)
            for key, value in template.items()
        }
    dataset = _local_dataset(episode, path, h5)
    if dataset.shape != (length, *template.shape[1:]) or dataset.dtype.name != str(
        template.dtype
    ).removeprefix("torch."):
        raise ValueError(f"Recorded scene samples are misaligned at {path!r}")
    sample = dataset[index : index + 1]
    if not np.isfinite(sample).all():
        raise ValueError(f"Recorded scene values are not finite at {path!r}")
    return torch.as_tensor(sample, dtype=template.dtype, device=template.device)
