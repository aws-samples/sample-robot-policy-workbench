"""A model behind a policy server, as the LeRobot stack's loop sees a policy (``infer(frames, task)``, design §5.9).
ROS-free, so it is tested without the robot's middleware; ``controllers/policy_server.py`` runs it."""
from __future__ import annotations

import os
import time

import numpy as np

from .openpi_wire import Client


def log(msg: str) -> None:
    print(f"[controller {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def server_url(doc: dict) -> str:
    """``server.url``, else the run parameter ``server.url_env`` names, else (a model whose ``server.image`` the fleet
    runs for the run) the runner's POLICY_SERVER_URL."""
    srv = doc.get("server") or {}
    url = os.environ.get(srv["url_env"], "") if srv.get("url_env") else ""
    url = url or str(srv.get("url") or "") or (os.environ.get("POLICY_SERVER_URL", "") if srv.get("image") else "")
    if not url.startswith(("ws://", "wss://")):
        raise ValueError(f"policy server URL {url!r}: ws:// or wss:// expected (server.url or the run parameter "
                         f"{srv.get('url_env')})")
    return url


class RemotePolicy:
    def __init__(self, model) -> None:
        doc = model.doc
        iface, inf = doc["interface"], doc.get("inference") or {}
        self.cameras: dict[str, str] = dict(iface["cameras"])
        self.state, self.action = dict(iface.get("state") or {}), dict(iface.get("action") or {})
        self.image_size = iface.get("image_size")
        self.prompt, self.prompt_key = iface.get("prompt", "task"), iface.get("prompt_key", "prompt")
        self.steps = int(inf.get("action_steps") or 10)
        self.step_s = float(inf.get("step_s") or 1 / 30)
        self.history = 1
        self.units = None
        t0 = time.time()
        url = server_url(doc)
        self.client = Client(url, api_key=os.environ.get("POLICY_SERVER_KEY") or None)
        log(f"policy server {url} for model {model.name}: connected in {time.time() - t0:.1f}s, "
            f"metadata {str(self.client.metadata)[:200]}")

    def bind(self, units) -> None:
        """The robot's joint units (rad <-> motor), from the stack's I/O."""
        self.units = units

    def _resize(self, img: np.ndarray) -> np.ndarray:
        """Nearest-neighbour resize to ``image_size`` (width, height): the CPU image carries no OpenCV."""
        if not self.image_size:
            return img
        w, h = (int(v) for v in self.image_size)
        ys = (np.arange(h) * img.shape[0] / h).astype(int)
        xs = (np.arange(w) * img.shape[1] / w).astype(int)
        return img[ys][:, xs]

    def observation(self, state_motor: np.ndarray, images: dict[str, np.ndarray], task: str) -> dict:
        state = state_motor if self.state.get("units", "motor") == "motor" else self.units.to_rad(state_motor)
        obs = {self.state.get("key", "observation/state"): np.asarray(state, dtype=np.float32)}
        for cam, key in self.cameras.items():
            obs[key] = np.ascontiguousarray(self._resize(images[cam]).astype(np.uint8))
        obs[self.prompt_key] = task
        return obs

    def infer(self, frames, task: str) -> np.ndarray:
        state_motor, images = frames[-1]
        reply = self.client.infer(self.observation(state_motor, images, task))
        actions = np.asarray(reply[self.action.get("key", "actions")], dtype=np.float64)
        if actions.ndim == 1:
            actions = actions[None]
        dim = int(self.action.get("dim") or actions.shape[1])
        actions = actions[: self.steps, :dim]        # servers pad actions (openpi: to its model's width)
        if self.action.get("units", "motor") == "rad":
            actions = np.stack([self.units.to_motor(a) for a in actions])
        return actions

