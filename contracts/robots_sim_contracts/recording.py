"""The file a MuJoCo engine episode is recorded in (``mujoco_episode.npz``, design §5.8 and §5.13): written by the
engine's recorder, read by the dataset converter. Plain NumPy arrays, no pickled objects:

    t            (n,)    simulated seconds of each frame (the dataset's rate)
    state_rad    (n, j)  measured joint positions, radians
    action_rad   (n, j)  the joint targets the policy commanded, radians
    cameras      (c,)    camera names
    jpeg_<cam>, jpeg_<cam>_sizes   one JPEG per frame: the bytes end to end, and each frame's length

NumPy is imported when a file is written or read, so this package stays importable without it.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

FILE = "mujoco_episode.npz"


def save(path: Path, t: list[float], state_rad: list[Any], action_rad: list[Any], images: dict[str, list[bytes]]) -> Path:
    import numpy as np

    arrays = {"t": np.asarray(t, dtype=np.float64), "state_rad": np.asarray(state_rad, dtype=np.float64),
              "action_rad": np.asarray(action_rad, dtype=np.float64),
              "cameras": np.asarray(list(images), dtype=np.str_)}
    for c, frames in images.items():
        arrays[f"jpeg_{c}_sizes"] = np.asarray([len(b) for b in frames], dtype=np.int64)
        arrays[f"jpeg_{c}"] = np.frombuffer(b"".join(frames), dtype=np.uint8)
    np.savez(path, **arrays)
    return Path(path)


def load(path: Path) -> dict[str, Any]:
    """``t``, ``state_rad``, ``action_rad`` and ``images`` (camera name -> one JPEG per frame)."""
    import numpy as np

    with np.load(path, allow_pickle=False) as z:
        out: dict[str, Any] = {k: z[k] for k in ("t", "state_rad", "action_rad")}
        images = {}
        for c in [str(x) for x in z["cameras"]]:
            data, sizes = z[f"jpeg_{c}"].tobytes(), z[f"jpeg_{c}_sizes"]
            offs = np.concatenate([[0], np.cumsum(sizes)])
            images[c] = [data[int(offs[i]):int(offs[i + 1])] for i in range(len(sizes))]
        out["images"] = images
    return out
