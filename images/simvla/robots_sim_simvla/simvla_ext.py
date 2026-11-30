"""robots-sim's additions to SimVLA (github.com/LUOyk1999/SimVLA, vendored unchanged at /opt/simvla; design §5.10):
an action space for an arm's joint targets and a domain handler for LeRobot v3 datasets. Both are registered into
SimVLA's registries at import, so its own training script and model classes run unchanged.

- action space ``robots_sim_joint<D>``: state and action are the robot's D joint positions (motor units), z-scored
  per dimension with the training set's statistics (SimVLA's recipe); MSE on the flow-matching velocity.
- dataset ``lerobot_v3``: meta ``{"dataset_name": "lerobot_v3", "root": <dataset>, "datalist": [episode indices],
  "cameras": [video keys], "image_size": 384}``. Each sample is one frame t of an episode: the cameras' frames at t,
  the state at t, and the actions t .. t+H-1 (the chunk the policy executes from that observation), the instruction.
"""
from __future__ import annotations

import os
import random
import sys
from typing import Iterable

import numpy as np

SIMVLA_DIR = os.environ.get("SIMVLA_DIR", "/opt/simvla")
if SIMVLA_DIR not in sys.path:
    sys.path.insert(0, SIMVLA_DIR)

import torch  # noqa: E402
from PIL import Image  # noqa: E402

from datasets import domain_config  # noqa: E402  (SimVLA's package, not Hugging Face datasets)
from datasets.domain_handler import registry  # noqa: E402
from datasets.domain_handler.base import DomainHandler  # noqa: E402
from models.action_hub import ACTION_REGISTRY, LiberoJointActionSpace  # noqa: E402

from .lerobot_reader import LeRobotV3  # noqa: E402

DATASET_NAME = "lerobot_v3"


def joint_space(dim: int) -> str:
    """Register (once) and name the action space of a D-joint arm."""
    name = f"robots_sim_joint{dim}"
    if name not in ACTION_REGISTRY:
        ACTION_REGISTRY[name] = type(f"RobotsSimJoint{dim}ActionSpace", (LiberoJointActionSpace,),
                                     {"dim_action": dim, "dim_proprio": dim, "gripper_idx": (dim - 1,)})
    return name


class LeRobotV3Handler(DomainHandler):
    dataset_name = DATASET_NAME

    def __init__(self, meta: dict, num_views: int = 3) -> None:
        super().__init__(meta, num_views)
        self.ds = LeRobotV3(meta["root"])
        self.cameras = list(meta.get("cameras") or self.ds.camera_keys)[:num_views]
        self.size = int(meta.get("image_size", 384))

    def iter_episode(self, traj_idx: int, *, num_actions: int, training: bool, image_aug=None,
                     action_mode=None, lang_aug_map=None, **_kw) -> Iterable[dict]:
        ep_index = int(self.meta["datalist"][traj_idx])
        ep = self.ds.episode(ep_index)
        frames = {k: self.ds.frames(ep_index, k, self.size) for k in self.cameras}
        state, action, n = ep["state"], ep["action"], ep["length"]
        mask = torch.zeros(self.num_views, dtype=torch.bool)
        mask[: len(self.cameras)] = True
        idxs = list(range(n))
        if training:
            random.shuffle(idxs)
        for t in idxs:
            # [H+1, D]: row 0 is a placeholder (SimVLA takes the targets from rows 1..H), then actions t .. t+H-1,
            # the last action repeated past the episode's end
            rows = [min(t + i, n - 1) for i in range(num_actions)]
            traj = np.concatenate([state[t:t + 1], action[rows]], 0)
            imgs = [image_aug(Image.fromarray(frames[k][t])) for k in self.cameras]
            while len(imgs) < self.num_views:
                imgs.append(torch.zeros_like(imgs[0]))
            yield {"language_instruction": ep["task"], "image_input": torch.stack(imgs, 0), "image_mask": mask,
                   "proprio": torch.tensor(state[t], dtype=torch.float32),
                   "abs_trajectory": torch.tensor(traj, dtype=torch.float32)}


registry._REGISTRY[DATASET_NAME] = LeRobotV3Handler
domain_config.DATA_WEIGHTS[DATASET_NAME] = 1.0
domain_config.DATA_DOMAIN_ID[DATASET_NAME] = 0
