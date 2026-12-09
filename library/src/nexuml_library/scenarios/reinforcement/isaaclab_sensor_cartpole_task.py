"""CartPole's native sensor geometry, labels and observation bindings."""

from typing import Any, TypedDict

from nexuml_library.environments._isaaclab_sensors import (
    _geometry_digest,
    _validate_resolution,
    camera_frame,
)


class _CameraGeometry(TypedDict):
    position: tuple[float, ...]
    rotation_xyzw: tuple[float, ...]
    convention: str
    focal_length: float
    horizontal_aperture: float
    clipping_range: tuple[float, ...]


_GEOMETRY: _CameraGeometry = {
    "position": (-5.0, 0.0, 2.0),
    "rotation_xyzw": (0.0, 0.0, 0.0, 1.0),
    "convention": "world",
    "focal_length": 24.0,
    "horizontal_aperture": 20.955,
    "clipping_range": (0.1, 100.0),
}
LABELS = ((0, "BACKGROUND"), (1, "UNLABELLED"), (2, "cartpole"))
LABEL_SET = "cartpole-class-v1"


def camera_geometry_identity(width: int, height: int) -> str:
    """Identify the chosen camera projection and pose at this resolution.

    Returns:
        The canonical camera calibration digest.
    """
    return _geometry_digest(width=width, height=height, **_GEOMETRY)


def configure_sensor_cartpole(cfg: Any, *, modalities: list[str], width: int, height: int) -> None:
    """Configure the stock camera task's four-step sensor episode.

    Raises:
        ValueError: If modalities, dimensions or the explicitly selected renderer differ.
    """
    _validate_resolution(width, height)
    if (
        not isinstance(modalities, list)
        or not modalities
        or any(name not in ("rgb", "depth", "segmentation") for name in modalities)
        or len(set(modalities)) != len(modalities)
    ):
        raise ValueError("Camera modalities must be unique rgb, depth or segmentation names")
    camera = cfg.scene.tiled_camera
    if camera.renderer_cfg.renderer_type != "newton_warp":
        raise ValueError("Sensor Cartpole requires explicit renderer_type='newton_warp'")

    from isaaclab.managers import ObservationGroupCfg, ObservationTermCfg
    from isaaclab.utils import configclass

    camera.width, camera.height = width, height
    camera.data_types = [
        "semantic_segmentation" if name == "segmentation" else name for name in modalities
    ]
    camera.update_period = cfg.sim.dt * cfg.decimation
    camera.renderer_cfg.colorize_semantic_segmentation = False
    camera.renderer_cfg.depth_clipping_behavior = "zero"
    camera.spawn.focal_length = _GEOMETRY["focal_length"]
    camera.spawn.horizontal_aperture = _GEOMETRY["horizontal_aperture"]
    camera.spawn.clipping_range = _GEOMETRY["clipping_range"]
    camera.offset.pos = _GEOMETRY["position"]
    camera.offset.rot = _GEOMETRY["rotation_xyzw"]
    camera.offset.convention = _GEOMETRY["convention"]
    cfg.scene.robot.spawn.semantic_tags = [("class", LABELS[2][1])]

    state_group = cfg.observations.critic
    state_group.enable_corruption = False
    state_group.history_length = 0

    @configclass
    class RawFrames(ObservationGroupCfg):
        """Selected raw terms only; portable processing owns all frame history."""

        rgb = (
            ObservationTermCfg(func=camera_frame, params={"data_type": "rgb"})
            if "rgb" in modalities
            else None
        )
        depth = (
            ObservationTermCfg(func=camera_frame, params={"data_type": "depth"})
            if "depth" in modalities
            else None
        )
        segmentation = (
            ObservationTermCfg(func=camera_frame, params={"data_type": "semantic_segmentation"})
            if "segmentation" in modalities
            else None
        )
        concatenate_terms = False
        enable_corruption = False
        history_length = 0

    @configclass
    class NewObservations:
        """Expose explicit reference state separately from raw camera terms."""

        policy = state_group
        images = RawFrames()

    cfg.observations = NewObservations()
    cfg.episode_length_s = 4 * cfg.sim.dt * cfg.decimation
