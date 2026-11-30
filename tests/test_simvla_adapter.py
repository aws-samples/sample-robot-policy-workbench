"""SimVLA's robots-sim adapter (design §5.10): the LeRobot v3 reader against datasets the converter writes, the
held-out split, norm statistics, and the server's observation keys. SimVLA itself (torch) is exercised by the image's
build-time self-test (images/simvla/robots_sim_simvla/selftest.py)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "images" / "simvla"), str(ROOT / "images" / "dataset"), str(ROOT / "contracts"),
                str(ROOT / "api"), str(ROOT / "tests")]

pytest.importorskip("av")

from robots_sim_simvla.lerobot_reader import LeRobotV3, norm_stats  # noqa: E402
from robots_sim_simvla.sagemaker_train import split  # noqa: E402


def frame_no(img: np.ndarray) -> int:
    """The camera frame index the dataset tests draw into each frame (test_dataset.jpeg)."""
    a = img.astype(np.float32).mean(2) / 255.0
    return sum(1 << b for b in range(8) if a[0:16, b * 8 + 2:b * 8 + 6].mean() > 0.5)


@pytest.mark.parametrize("vcodec", ["h264", "libsvtav1"])
def test_reader_returns_each_episodes_rows_and_frames(tmp_path, vcodec):
    from test_dataset import convert, make_source

    src = make_source(tmp_path, {"r1": [{"success": True}, {"success": False}]})
    out = tmp_path / "ds"
    convert(src, out, vcodec=vcodec)
    ds = LeRobotV3(out)
    assert [int(e["episode_index"]) for e in ds.episodes] == [0, 1] and ds.fps == 30
    assert ds.camera_keys == ["observation.images.front", "observation.images.wrist"]
    ep = ds.episode(1)
    assert ep["state"].shape == (ep["length"], 6) and ep["action"].shape == (ep["length"], 6)
    assert ep["task"] == "Grab orange and place into plate"
    for key in ds.camera_keys:
        fr = ds.frames(1, key)
        assert fr.shape == (ep["length"], 48, 64, 3)
        # the episode's span starts where its rows do (camera frame 30 is its first, as LeRobot reads it)
        assert [frame_no(fr[i]) for i in (0, 45, 90)] == [30, 75, 120]
    assert ds.frames(0, ds.camera_keys[0], size=32).shape[1:] == (32, 32, 3)
    st = norm_stats(ds, [0, 1])["norm_stats"]
    allstate = np.concatenate([ds.episode(i)["state"] for i in (0, 1)])
    assert np.allclose(st["state"]["mean"], allstate.mean(0), atol=1e-5) and len(st["actions"]["q99"]) == 6


def test_split_matches_the_platform():
    from robots_sim_api.trainings import heldout_ids

    for n in (2, 10, 60, 300):
        train, held = split(n, {})
        assert held == heldout_ids(n) and sorted(train + held) == list(range(n))
    assert split(300, {"episodes": "[0, 1, 2]", "heldout": "280 281"}) == ([0, 1, 2], [280, 281])


def test_server_reads_the_stacks_keys():
    """The server takes what the policy-server stack sends for a SimVLA model package."""
    from robots_sim_simvla.serve import make_infer

    class P:
        cameras = ["observation.images.front", "observation.images.wrist"]

        def predict(self, images, state, prompt):
            assert set(images) == {"front", "wrist"} and prompt == "Lift"
            return np.tile(state, (30, 1))

    out = make_infer(P())({"observation/state": np.arange(6, dtype=np.float32), "prompt": "Lift",
                           "observation/images/front": np.zeros((4, 4, 3), np.uint8),
                           "observation/images/wrist": np.zeros((4, 4, 3), np.uint8)})
    assert out["actions"].shape == (30, 6)
