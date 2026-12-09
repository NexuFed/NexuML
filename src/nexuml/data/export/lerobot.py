"""Compatibility imports for saved LeRobot writer definitions and existing callers."""

from nexuml.data.export.backend import get_export_backend

LeRobotBackend = get_export_backend("lerobot")
LeRobotLanceBackend = get_export_backend("lerobot_lance")
open_lerobot_export = LeRobotBackend.open_reader

__all__ = ["LeRobotBackend", "LeRobotLanceBackend", "open_lerobot_export"]
