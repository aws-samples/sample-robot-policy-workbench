"""Build-time check of the SimVLA adapter (run by images/simvla/Dockerfile, CPU only): a tiny LeRobot v3 dataset goes
through SimVLA's own dataloader with the robots-sim handler, one training step runs, the model is saved as the job
publishes it and reloaded by ``SimVLAPolicy``, and a chunk comes out with the dataset's action width. SimVLA's reader
skips an episode whose handler raises (and loops), so a handler fault would otherwise show only as a stalled job.
"""
from __future__ import annotations

import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

T, DIM, FPS, CAMS = 24, 6, 30, ("observation.images.front", "observation.images.wrist")


def make_dataset(root: Path, episodes: int = 2) -> None:
    """The layout robots-sim's LeRobotV3Writer produces: data parquet, per-camera mp4 spans, episodes and info."""
    import av
    import pyarrow as pa
    import pyarrow.parquet as pq

    (root / "meta" / "episodes" / "chunk-000").mkdir(parents=True)
    (root / "data" / "chunk-000").mkdir(parents=True)
    rng = np.random.default_rng(0)
    rows, eps = [], []
    for key in CAMS:
        d = root / "videos" / key / "chunk-000"
        d.mkdir(parents=True)
        with av.open(str(d / "file-000.mp4"), "w") as c:
            s = c.add_stream("libx264", rate=FPS)
            s.width = s.height = 64
            s.pix_fmt = "yuv420p"
            for i in range(T * episodes):
                img = np.full((64, 64, 3), (i * 7) % 255, np.uint8)
                for p in s.encode(av.VideoFrame.from_ndarray(img, format="rgb24")):
                    c.mux(p)
            for p in s.encode():
                c.mux(p)
    for e in range(episodes):
        state = rng.normal(size=(T, DIM)).astype(np.float32)
        for t in range(T):
            rows.append({"observation.state": state[t].tolist(), "action": (state[t] + 0.1).tolist(),
                         "episode_index": e, "frame_index": t})
        ep = {"episode_index": e, "tasks": ["Lift the red cube"], "length": T}
        for key in CAMS:
            ep.update({f"videos/{key}/chunk_index": 0, f"videos/{key}/file_index": 0,
                       f"videos/{key}/from_timestamp": e * T / FPS, f"videos/{key}/to_timestamp": (e + 1) * T / FPS})
        eps.append(ep)
    pq.write_table(pa.Table.from_pylist(rows), root / "data" / "chunk-000" / "file-000.parquet")
    pq.write_table(pa.Table.from_pylist(eps), root / "meta" / "episodes" / "chunk-000" / "file-000.parquet")
    feats = {"observation.state": {"dtype": "float32", "shape": [DIM]}, "action": {"dtype": "float32", "shape": [DIM]},
             **{k: {"dtype": "video", "shape": [64, 64, 3]} for k in CAMS}}
    (root / "meta" / "info.json").write_text(json.dumps({"fps": FPS, "features": feats}))


def main() -> int:
    import os

    import torch

    from . import simvla_ext
    from .infer import SimVLAPolicy
    from .lerobot_reader import LeRobotV3, norm_stats

    tmp = Path(tempfile.mkdtemp())
    try:
        make_dataset(tmp / "ds")
        ds = LeRobotV3(tmp / "ds")
        assert ds.frames(1, CAMS[0], 32).shape == (T, 32, 32, 3)
        space, chunk = simvla_ext.joint_space(DIM), 8
        meta = {"dataset_name": simvla_ext.DATASET_NAME, "root": str(tmp / "ds"), "datalist": [0, 1],
                "cameras": list(CAMS), "image_size": 384}
        (tmp / "meta.json").write_text(json.dumps(meta))
        (tmp / "norm.json").write_text(json.dumps(norm_stats(ds, [0, 1])))

        from datasets.dataset_smolvlm import SmolVLMDataReader
        from models.configuration_smolvlm_vla import SmolVLMVLAConfig
        from models.modeling_smolvlm_vla import SmolVLMVLA

        reader = SmolVLMDataReader(str(tmp / "meta.json"), num_actions=chunk, training=False, action_mode=space)
        samples = [s for _, s in zip(range(3), iter(reader))]
        assert len(samples) == 3, "the handler yielded no samples"
        s = samples[0]
        assert s["action"].shape == (chunk, DIM) and s["proprio"].shape == (DIM,) and s["image_input"].shape[0] == 3
        cfg = SmolVLMVLAConfig(smolvlm_model_path=os.environ["SMOLVLM_PATH"], action_mode=space, num_actions=chunk,
                               image_size=384)
        model = SmolVLMVLA(cfg)
        model.action_space = __import__("models.action_hub", fromlist=["build_action_space"]).build_action_space(
            space, norm_stats_path=str(tmp / "norm.json"))
        batch = {k: torch.stack([x[k] for x in samples[:2]]) for k in ("image_input", "image_mask", "proprio", "action")}
        from models.processing_smolvlm_vla import SmolVLMVLAProcessor

        lang = SmolVLMVLAProcessor.from_pretrained(os.environ["SMOLVLM_PATH"]).encode_language(["Lift the red cube"] * 2)
        loss = sum(model(**lang, **batch).values())          # as train_smolvlm.py's loop does
        loss.backward()
        print(f"[selftest] one step: loss {float(loss):.4f}", flush=True)
        pub = tmp / "pub"
        model.save_pretrained(str(pub / "pretrained_model"), safe_serialization=True)
        shutil.copy(tmp / "norm.json", pub / "norm_stats.json")
        (pub / "robots_sim.json").write_text(json.dumps({"dim": DIM, "cameras": list(CAMS), "num_views": 3,
                                                         "chunk": chunk, "image_size": 384}))
        policy = SimVLAPolicy(pub, device="cpu", denoise_steps=2)
        a = policy.predict({"front": np.zeros((64, 64, 3), np.uint8), "wrist": np.zeros((64, 64, 3), np.uint8)},
                           np.zeros(DIM, np.float32), "Lift the red cube")
        assert a.shape == (chunk, DIM), a.shape
        print(f"[selftest] OK: {len(samples)} samples, chunk {a.shape}", flush=True)
        return 0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
