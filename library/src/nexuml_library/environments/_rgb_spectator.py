"""Loopback-only view of native RGB frames, with no simulator callbacks."""

import socket
from time import monotonic

import numpy as np


class RgbSpectator:
    def __init__(self, port: int):
        try:
            import viser
        except ImportError as error:
            raise ImportError(
                "Training Viser requires nexuml-library[mujoco] or nexuml[robotics]"
            ) from error

        with socket.socket() as test:
            test.bind(("127.0.0.1", port))
        server = viser.ViserServer(host="127.0.0.1", port=port, verbose=False)
        if server.get_port() != port:
            server.stop()
            raise RuntimeError(f"Viser did not bind the requested loopback port {port}")
        self._server = server
        self._last_frame = None
        print(f"Viser host: {socket.gethostname()} (127.0.0.1:{port})", flush=True)

    def publish(self, render) -> None:
        now = monotonic()
        if self._last_frame is not None and (
            now - self._last_frame < 1 / 15 or not self._server.get_clients()
        ):
            return
        rgb = render()
        if not isinstance(rgb, np.ndarray) or rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError("Training Viser requires native RGB-array frames")
        self._server.scene.set_background_image(rgb, format="jpeg", jpeg_quality=75)
        self._last_frame = now

    def close(self) -> None:
        self._server.stop()
