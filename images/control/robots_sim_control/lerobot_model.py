"""A LeRobot checkpoint as a chunk model (SmolVLA, ACT, Diffusion Policy; design §5.9): the policy runner's and the
MuJoCo engine's. ``infer(frames, task)`` answers one observation with a chunk of actions in the robot's motor units.
Needs PyTorch and LeRobot (the control image's /opt/vla, the mujoco image's); no ROS.
"""
from __future__ import annotations

import os
import time

import numpy as np


def log(msg: str) -> None:
    print(f"[policy] {msg}", flush=True)


class LeRobotPolicy:
    """A LeRobot policy checkpoint of any type the stack lists (SmolVLA, ACT, Diffusion Policy; design §5.9): the
    class comes from the checkpoint's ``config.json`` type, the pre- and post-processors from the checkpoint."""

    def __init__(self, model) -> None:
        import torch
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.factory import get_policy_class, make_pre_post_processors

        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        if self.device == "cpu":
            log("WARNING: no GPU visible to the control container; the policy runs on the CPU (slow)")
        path = str(model.weights_dir)
        t0 = time.time()
        cfg = PreTrainedConfig.from_pretrained(path)
        if hasattr(cfg, "pretrained_backbone_weights"):
            # ACT builds its ResNet from torchvision's ImageNet file before loading the checkpoint over it; the container
            # is offline and the checkpoint has every weight, so build it empty
            cfg.pretrained_backbone_weights = None
        self.type = cfg.type
        self.policy = get_policy_class(cfg.type).from_pretrained(path, config=cfg).to(self.device).eval()
        over = {"device_processor": {"device": self.device}}
        self.pre, self.post = make_pre_post_processors(self.policy.config, pretrained_path=path,
                                                       preprocessor_overrides=over, postprocessor_overrides=over)
        iface, inf = model.doc["interface"], model.doc.get("inference") or {}
        self.cameras: dict[str, str] = dict(iface["cameras"])          # robot camera -> model input
        self.steps = int(inf.get("action_steps") or self.policy.config.n_action_steps)
        # the run's inference settings (params ACTION_STEPS, INSTRUCTION): at most the predicted chunk's length
        if os.environ.get("ACTION_STEPS"):
            chunk = int(getattr(self.policy.config, "chunk_size", 0) or getattr(self.policy.config, "n_action_steps", 0)
                        or self.steps)
            self.steps = max(1, min(int(os.environ["ACTION_STEPS"]), chunk))
        self.step_s = float(inf.get("step_s") or 1 / 60)
        self.prompt = os.environ.get("INSTRUCTION") or iface.get("prompt", "task")
        # an observation history (Diffusion Policy: n_obs_steps = 2, one frame apart): the stack observes that many
        # consecutive frames while the arm holds, oldest first
        idx = getattr(self.policy.config, "observation_delta_indices", None)
        self.history = len(idx) if idx else 1
        mem = torch.cuda.memory_allocated() / 1e9 if self.device == "cuda" else 0.0
        src = model.doc.get("source") or {}
        origin = (f"{src.get('hub')}@{str(src.get('revision') or '')[:10]}" if src.get("hub")
                  else f"trained in robots-sim, training job {src.get('training')}")
        log(f"{cfg.type} model {model.name} ({origin}) loaded on {self.device} in {time.time() - t0:.1f}s ({mem:.2f} GB)"
            f"{f'; {self.history} observation frames' if self.history > 1 else ''}; {self.steps} actions per chunk"
            f"{f'; instruction {self.prompt!r}' if self.prompt != 'task' else ''}")

    def infer(self, frames: list[tuple[np.ndarray, dict[str, np.ndarray]]], task: str) -> np.ndarray:
        """One action chunk (steps x joints, motor units). ``frames``: (state in motor units, HxWx3 uint8 RGB per robot
        camera), oldest first; ``self.history`` of them (one for a single-frame policy)."""
        torch = self.torch

        def one(state_motor, images):
            o = {"observation.state": torch.from_numpy(state_motor.astype(np.float32))}
            for cam, key in self.cameras.items():
                o[key] = torch.from_numpy(images[cam]).permute(2, 0, 1).float().div_(255.0)     # CHW in [0, 1]
            return o

        per = [one(s, im) for s, im in frames[-self.history:]]
        if self.history > 1:
            # (1, n_obs, ...): with a history axis LeRobot's add-batch step leaves the tensors alone (as eval_openloop.py)
            obs = {k: torch.stack([p[k] for p in per])[None].contiguous() for k in per[0]}
        else:
            obs = {k: v[None].contiguous() for k, v in per[0].items()}
        obs["task"] = task
        with torch.inference_mode():
            batch = self.pre(obs)
            self.policy.reset()                       # a fresh chunk from this observation (no queued actions)
            chunk = self.policy.predict_action_chunk(batch)[:, : self.steps]
            chunk = torch.stack([self.post(chunk[:, i]) for i in range(chunk.shape[1])], dim=1)
        return chunk[0].float().cpu().numpy()
