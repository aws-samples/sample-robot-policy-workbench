"""Behaviour cloning without images: a ridge regression from the joint state and the time into the episode to the
next joint target, fitted on a LeRobot v3 dataset's frames. Small on purpose: the folder is the point, not the model."""
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq


def features(state: np.ndarray, t: np.ndarray) -> np.ndarray:
    return np.hstack([state, t[:, None], (t ** 2)[:, None], np.ones((len(t), 1))])


def train(dataset: Path, out: Path, params: dict) -> dict:
    table = pq.read_table(sorted((Path(dataset) / "data").rglob("*.parquet")))
    state = np.stack(table.column("observation.state").to_numpy(zero_copy_only=False)).astype(float)
    action = np.stack(table.column("action").to_numpy(zero_copy_only=False)).astype(float)
    t = table.column("timestamp").to_numpy().astype(float)
    x = features(state, t)
    lam = float(params.get("ridge", 1e-3))
    w = np.linalg.solve(x.T @ x + lam * np.eye(x.shape[1]), x.T @ action)
    err = float(np.abs(x @ w - action).mean())
    info = json.loads((Path(dataset) / "meta" / "info.json").read_text())
    np.savez(out / "weights.npz", w=w)
    (out / "bc.json").write_text(json.dumps({"fps": info["fps"], "names": info["features"]["action"]["names"]}))
    return {"frames": int(len(t)), "train_mae": round(err, 3), "hold_mae": round(float(np.abs(state - action).mean()), 3)}
