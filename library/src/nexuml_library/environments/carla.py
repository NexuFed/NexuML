"""Own a dedicated CARLA connection, synchronous ticks, camera frames and actors."""

from importlib import import_module
from queue import Empty, Queue
from time import monotonic
from typing import Any

import numpy as np


class CarlaConnection:
    """Keep the native client out of the portable policy's import path."""

    def __init__(self, host: str, port: int, timeout_s: float, control_period_s: float):
        try:
            self.carla = import_module("carla")
        except ImportError as error:
            raise ImportError(
                "CARLA requires a matching simulator server and CARLA Python client built for "
                "your Python version; neither is installed by nexuml[reinforcement]"
            ) from error
        self.timeout_s = timeout_s
        self.actors = []
        self.world: Any = None
        self.original_settings = None
        self.closed, self.ready = False, False
        self.frames = Queue()
        try:
            client = self.carla.Client(host, port)
            client.set_timeout(timeout_s)
            self.world = client.get_world()
            settings = self.world.get_settings()
            if settings.synchronous_mode or settings.no_rendering_mode:
                raise ValueError("CARLA needs an idle asynchronous server with rendering enabled")
            self.original_settings = self.world.get_settings()
            settings.synchronous_mode = True
            settings.fixed_delta_seconds = control_period_s
            settings.substepping = True
            settings.max_substep_delta_time = 0.01
            settings.max_substeps = 10
            self.world.apply_settings(settings)
            self._frame = self.world.get_snapshot().frame
            self.map = self.world.get_map()
        except BaseException:
            self.close()
            raise

    def _destroy_actors(self):
        error = None
        for actor in reversed(self.actors):
            try:
                try:
                    if hasattr(actor, "stop"):
                        actor.stop()
                finally:
                    if not actor.destroy():
                        raise RuntimeError("CARLA actor destruction failed")
            except Exception as failure:
                error = error or failure
        self.actors.clear()
        if error is not None:
            raise error

    def _clear_scene(self):
        self._snapshot_at(self._frame)
        self._destroy_actors()
        self.frames = Queue()

    def _snapshot_at(self, frame):
        snapshot = self.world.get_snapshot()
        if snapshot.frame != frame:
            raise RuntimeError("CARLA world frame advanced outside the owned tick")
        return snapshot

    def _advance_camera(self):
        frame = self.world.tick(self.timeout_s)
        if frame != self._frame + 1:
            raise RuntimeError("CARLA world did not advance by exactly one owned tick")
        self._frame = frame
        deadline = monotonic() + self.timeout_s
        while True:
            remaining = deadline - monotonic()
            if remaining <= 0:
                raise TimeoutError(f"CARLA camera timed out waiting for frame {frame}")
            try:
                image = self.frames.get(timeout=remaining)
            except Empty as error:
                raise TimeoutError(f"CARLA camera timed out waiting for frame {frame}") from error
            if image.frame == frame:
                break
            if image.frame > frame:
                raise RuntimeError(
                    "CARLA camera/world frames diverged; another client may be ticking"
                )
        rgb = np.frombuffer(image.raw_data, dtype=np.uint8).reshape(image.height, image.width, 4)
        rgb = rgb[:, :, 2::-1].transpose(2, 0, 1).copy()
        return rgb, self._snapshot_at(frame)

    def close(self):
        if self.closed:
            return
        self.closed, self.ready = True, False
        try:
            self._destroy_actors()
        finally:
            if self.original_settings is not None:
                self.world.apply_settings(self.original_settings)
