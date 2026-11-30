"""The control stack's policies, as strands-robots ``Policy`` objects.

``Robot.run(policy)`` calls ``policy.act(obs, instruction=...)`` once per control step and writes the ``Action`` it
returns (radians, or ``None`` to hold). Two kinds are built here from what a model package or a dataset names:

- ``ChunkPolicy``: a model that answers one observation with a chunk of actions (LeRobot SmolVLA, ACT, Diffusion
  Policy in this process; any model behind a policy server). It infers when its queue is empty and plays the chunk
  one action per step; it asks for camera frames only on the steps that infer (or every step when the model reads an
  observation history).
- ``RecordedPolicy``: a dataset episode's recorded actions, played open loop (the replay check).

The models keep their own units (the robot's motor units); the conversion to radians is done here, once.
"""
from __future__ import annotations

import time
from collections import deque
from typing import Any

import numpy as np

from strands_robots import Observation, Policy
from strands_robots.policy.requirements import Requirements


class ChunkPolicy(Policy):
    """A chunk model: ``model.infer(frames, task) -> (steps, joints)`` in motor units, with ``cameras``, ``steps``,
    ``step_s``, ``prompt`` and ``history`` (``LeRobotPolicy``, ``RemotePolicy``)."""

    units = "rad"

    def __init__(self, model: Any, units: Any, joints: int, delay_s: float = 0.0) -> None:
        self.model, self.conv, self.joints = model, units, joints
        self.delay_s = float(delay_s)           # extra wall time before each inference (run parameter POLICY_DELAY_S)
        self.cameras = list(model.cameras)
        self.history = int(getattr(model, "history", 1))
        self.step_s = float(model.step_s)
        self.hz = 1.0 / self.step_s
        self.queue: deque[np.ndarray] = deque()
        self.frames: deque[tuple[np.ndarray, dict[str, np.ndarray]]] = deque(maxlen=max(self.history, 1))
        self.trace: list[dict[str, Any]] = []

    def requirements(self) -> Requirements:
        return Requirements(images={c: None for c in self.cameras}, state_dim=self.joints)

    def needs_observation(self, *, instruction: str | None = None) -> bool:
        return self.history > 1 or not self.queue

    def reset(self) -> None:
        self.queue.clear()
        self.frames.clear()

    def act(self, obs: Observation, *, instruction: str | None = None) -> np.ndarray | None:
        if obs.images:
            self.frames.append((np.asarray(self.conv.to_motor(obs.joints.positions), dtype=float),
                                {c: obs.images[c] for c in self.cameras if c in obs.images}))
        if not self.queue:
            if len(self.frames) < self.history or not self.frames or len(self.frames[-1][1]) < len(self.cameras):
                return None                                    # frames still arriving: hold this step
            t0 = obs.t
            if self.delay_s:
                time.sleep(self.delay_s)
            chunk = np.asarray(self.model.infer(list(self.frames), instruction or ""), dtype=float)
            self.trace.append({"chunk": len(self.trace) + 1, "sim_t": round(float(t0), 3), "steps": int(len(chunk)),
                               "first_action": [round(float(v), 2) for v in chunk[0]],
                               "last_action": [round(float(v), 2) for v in chunk[-1]]})
            self.queue.extend(np.asarray(self.conv.to_rad(chunk), dtype=float))
        return self.queue.popleft()


class RecordedPolicy(Policy):
    """A dataset episode's actions, one per step, then a hold: ``finished(t)`` says when it and the hold are over."""

    units = "rad"

    def __init__(self, actions_rad: np.ndarray, fps: float, hold_s: float) -> None:
        self.actions, self.hz, self.hold_s = np.asarray(actions_rad, dtype=float), float(fps), float(hold_s)
        self.i = 0
        self.t_end: float | None = None

    def needs_observation(self, *, instruction: str | None = None) -> bool:
        return False

    def reset(self) -> None:
        self.i = 0
        self.t_end = None

    def act(self, obs: Observation, *, instruction: str | None = None) -> np.ndarray | None:
        if self.i < len(self.actions):
            a = self.actions[self.i]
            self.i += 1
            return a
        if self.t_end is None:
            self.t_end = obs.t + self.hold_s
        return None                                            # the last target is kept

    def finished(self, t: float) -> bool:
        return self.t_end is not None and t >= self.t_end


def stop_condition(policy):
    """``Robot.run`` needs a bound besides the stop event (which only ends it early): a recorded episode ends when its
    actions do; any other policy runs until the runner ends the episode."""
    if isinstance(policy, RecordedPolicy):
        return lambda obs: policy.finished(obs.t)
    return lambda obs: False
