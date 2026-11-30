"""SimVLA policy server (design §5.9): a published SimVLA model behind openpi's WebSocket protocol, run as the fleet's
policy-server task for a run whose model needs one (the runner starts it, the ``policy_server`` control stack calls it).

    python3 -m robots_sim_simvla.serve [--model-dir DIR | MODEL_PREFIX=s3-prefix] [--port 8000]

Without ``--model-dir`` the model is downloaded from ``s3://$DATA_BUCKET/$MODEL_PREFIX/`` (the training job's
published directory). Observation keys: ``observation/state`` (joints, the dataset's units), ``observation/images/
<camera>`` (uint8 HxWx3 RGB per robot camera), ``prompt``. Reply: ``actions`` (chunk x joints, the dataset's units).
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np

STATE_KEY, PROMPT_KEY, IMAGE_PREFIX = "observation/state", "prompt", "observation/images/"


def fetch(bucket: str, prefix: str, dest: Path) -> Path:
    """Download the published model directory (pretrained_model/, norm_stats.json, robots_sim.json)."""
    import boto3

    s3 = boto3.client("s3")
    prefix = prefix.strip("/") + "/"
    n = 0
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix):
        for o in page.get("Contents") or []:
            rel = o["Key"][len(prefix):]
            if not rel or rel.endswith("/"):
                continue
            out = dest / rel
            out.parent.mkdir(parents=True, exist_ok=True)
            s3.download_file(bucket, o["Key"], str(out))
            n += 1
    if not (dest / "robots_sim.json").exists():
        raise FileNotFoundError(f"s3://{bucket}/{prefix}: no robots_sim.json among {n} files (not a SimVLA model)")
    return dest


def make_infer(policy):
    def infer(obs: dict) -> dict:
        images = {k[len(IMAGE_PREFIX):]: np.asarray(v) for k, v in obs.items() if str(k).startswith(IMAGE_PREFIX)}
        t0 = time.time()
        actions = policy.predict(images, np.asarray(obs[STATE_KEY], dtype=np.float32), str(obs.get(PROMPT_KEY) or ""))
        return {"actions": np.asarray(actions, dtype=np.float32), "infer_ms": round((time.time() - t0) * 1e3, 1)}

    return infer


def main(argv: list[str] | None = None) -> int:  # pragma: no cover - needs the GPU image
    from .infer import SimVLAPolicy
    from .openpi_wire import serve

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model-dir", type=Path)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=int(os.environ.get("POLICY_SERVER_PORT", "8000")))
    a = ap.parse_args(argv)
    d = a.model_dir
    if d is None:
        d = fetch(os.environ["DATA_BUCKET"], os.environ["MODEL_PREFIX"], Path("/tmp/model"))
    t0 = time.time()
    policy = SimVLAPolicy(d)
    meta = {"model": os.environ.get("MODEL", d.name), "policy_type": "simvla", "cameras": policy.cameras,
            "chunk": policy.meta.get("chunk"), "keys": {"state": STATE_KEY, "images": IMAGE_PREFIX + "<camera>",
                                                       "prompt": PROMPT_KEY, "actions": "actions"}}
    print(f"[simvla-serve] {meta['model']} loaded on {policy.device} in {time.time() - t0:.1f}s; "
          f"ws://{a.host}:{a.port}", flush=True)
    serve(make_infer(policy), host=a.host, port=a.port, metadata=meta)
    return 0


if __name__ == "__main__":
    sys.exit(main())
