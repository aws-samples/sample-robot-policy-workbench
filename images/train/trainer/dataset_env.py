#!/usr/bin/env python3
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0
"""Print shell exports a registry argv may reference, derived from the dataset (eval'd by train_policy.sh):
  CAMERA_KEYS         image features in meta/info.json order, quoted and comma-joined for a draccus list:
                      --policy.obs_cam_keys=[${CAMERA_KEYS}]  ->  ["observation.images.top","observation.images.wrist"]
  ACTION_CHANNEL_IDS  "[0,...,D-1]" for the dataset's action width: --policy.used_action_channel_ids=${ACTION_CHANNEL_IDS}
  ACTION_DIM / STATE_DIM  widths of action / observation.state (FastWAM: --policy.action_dim=${ACTION_DIM} --policy.proprio_dim=${STATE_DIM})
"""
import json
import os
import shlex
import sys


def init_image_keys(path: str | None) -> list[str]:
    """The image inputs of the checkpoint a job fine-tunes instead of the recipe's base (robots-sim initFrom)."""
    if not path or not os.path.exists(f"{path}/config.json"):
        return []
    with open(f"{path}/config.json") as f:
        feats = json.load(f).get("input_features") or {}
    return [k for k, v in feats.items() if (v or {}).get("type") == "VISUAL"]


def rename_map(cams: list[str], targets: list[str] | None = None) -> dict[str, str]:
    """The dataset's cameras onto the policy's image inputs: a base checkpoint's numbered slots
    (smolvla_base: observation.images.camera1..3), or an init checkpoint's own keys (a camera it already has keeps
    its name, the others take its remaining inputs in order)."""
    if not targets:
        return {c: f"observation.images.camera{i + 1}" for i, c in enumerate(cams)}
    free = [t for t in targets if t not in cams]
    out = {}
    for c in cams:
        if c in targets:
            continue
        if free:
            out[c] = free.pop(0)
    return out


def exports(root: str) -> str:
    with open(f"{root}/meta/info.json") as f:
        feats = json.load(f)["features"]
    cams = [k for k, v in feats.items() if v.get("dtype") in ("video", "image")]
    camera_keys = ",".join('"' + c + '"' for c in cams)
    action_dim = int(feats["action"]["shape"][0]); state_dim = int((feats.get("observation.state") or {}).get("shape", [action_dim])[0])
    ids = "[" + ",".join(str(i) for i in range(action_dim)) + "]"
    # robots-sim: the dataset's cameras, in info.json order, onto a base checkpoint's numbered slots (smolvla_base:
    # observation.images.camera1..3) for --rename_map=${CAMERA_RENAME_MAP}; the map is saved in the checkpoint's
    # preprocessor, so the fine-tuned model takes the dataset's own camera keys at inference
    # (with INIT_POLICY_PATH: onto that checkpoint's own image inputs instead)
    rename = json.dumps(rename_map(cams, init_image_keys(os.environ.get("INIT_POLICY_PATH"))), separators=(",", ":"))
    return (f"export CAMERA_KEYS={shlex.quote(camera_keys)}\nexport ACTION_CHANNEL_IDS={shlex.quote(ids)}\n"
            f"export ACTION_DIM={action_dim}\nexport STATE_DIM={state_dim}\nexport CAMERA_RENAME_MAP={shlex.quote(rename)}")


if __name__ == "__main__":
    print(exports(sys.argv[1]))
