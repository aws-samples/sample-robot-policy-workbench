"""Render-probe job driver (dev tool): run every variant of ``variants.json`` as its own fauna_render_probe.py process, a few at a
time, and upload each variant's folder to S3 as soon as it ends, then ``summary.json``.

Started by infrastructure/scripts/render_probe.py as a SageMaker job on the RL image, with ``ContainerEntrypoint`` pointing here
in the job's ``code`` input channel (no image rebuild). Hyperparameters: ``out_s3`` (required), ``parallel`` (2), ``steps`` (300),
``checkpoint`` (a file of the fauna-lab checkout, default Fauna's walk policy), ``timeout_s`` (900 per variant), ``hold_s`` (0:
seconds to stay alive at the end, for a remote shell).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
FAUNA = Path(os.environ.get("FAUNA_LAB_PATH", "/opt/fauna-lab"))
LAB = Path(os.environ.get("ISAACLAB_PATH", "/workspace/isaaclab"))
WORK = Path("/opt/ml/rl_work/probe")
HP_FILE = Path("/opt/ml/input/config/hyperparameters.json")
SUMMARY_KEYS = ("verdict", "moved_m", "fabric_body_moved_m", "fabric_mesh_moved_m", "usd_body_moved_m", "visible", "centroid_px",
                "expected_px", "track_err_px", "partitions", "wall_s", "setup_s")


def hyperparameters() -> dict:
    hp = json.loads(HP_FILE.read_text()) if HP_FILE.is_file() else {}
    return {k: (v.strip('"') if isinstance(v, str) else v) for k, v in hp.items()}


def variant_config(v: dict, base_cfg: dict, out: Path, steps: int) -> dict:
    """The fauna-lab config of one variant: the play config with the variant's device and Fabric choice; for the Kit capture,
    fauna-lab's own recorder switched on (its frames come from the probe)."""
    cfg = json.loads(json.dumps(base_cfg))
    inf = cfg.setdefault("inference", {})
    inf["device"] = v.get("device", "cuda:0")
    if "disable_fabric" in v:
        inf["disable_fabric"] = bool(v["disable_fabric"])
    vid = {**(cfg.get("inference_video") or {}), "enabled": v.get("capture", "kit") == "kit"}
    if vid["enabled"]:
        vid.update(length=steps * 8 + 50, interval=0, folder=str(out / "kit_clip"), name_prefix="walk")
    cfg["inference_video"] = vid
    return cfg


def command(v: dict, cfg_path: Path, out: Path, checkpoint: Path, steps: int) -> list[str]:
    return [str(LAB / "isaaclab.sh"), "-p", str(HERE / "fauna_render_probe.py"), "--config", str(cfg_path), "--load-model",
            str(checkpoint), "--out", str(out), "--headless", "--capture", v.get("capture", "kit"), "--steps", str(steps),
            *[str(a) for a in v.get("args", [])]]


def upload_dir(s3, local: Path, url: str) -> None:
    bucket, _, prefix = url.removeprefix("s3://").partition("/")
    for f in sorted(local.rglob("*")):
        if f.is_file():
            s3.upload_file(str(f), bucket, f"{prefix.rstrip('/')}/{f.relative_to(local)}")


def main() -> int:
    import boto3
    import yaml

    hp = hyperparameters()
    out_s3 = str(hp["out_s3"]).rstrip("/")
    parallel = int(hp.get("parallel") or 2)
    steps = int(hp.get("steps") or 300)
    timeout = int(hp.get("timeout_s") or 900)
    checkpoint = (FAUNA / str(hp.get("checkpoint") or "assets/checkpoints/walk/model.pt")).resolve()
    variants = json.loads((HERE / "variants.json").read_text())
    s3 = boto3.client("s3")
    WORK.mkdir(parents=True, exist_ok=True)
    base_cfg = yaml.safe_load((FAUNA / "configs" / "walk.yaml").read_text())
    print(f"[matrix] {len(variants)} variants, {parallel} at a time, {steps} steps, checkpoint {checkpoint}", flush=True)
    subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv"], check=False)
    summary: dict = {"started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "steps": steps, "variants": {}}
    lock = threading.Lock()

    def write_summary() -> None:
        with lock:
            body = json.dumps(summary, indent=1, default=str)
        bucket, _, prefix = out_s3.removeprefix("s3://").partition("/")
        s3.put_object(Bucket=bucket, Key=f"{prefix}/summary.json", Body=body.encode(), ContentType="application/json")

    def run_one(v: dict) -> None:
        vid = v["id"]
        out = WORK / vid
        out.mkdir(parents=True, exist_ok=True)
        cfg_path = out / "config.yaml"
        cfg_path.write_text(yaml.safe_dump(variant_config(v, base_cfg, out, steps), sort_keys=False))
        cmd = command(v, cfg_path, out, checkpoint, steps)
        env = {**os.environ, **{k: str(x) for k, x in (v.get("env") or {}).items()}}
        t0 = time.time()
        print(f"[matrix] start {vid}: {' '.join(cmd[2:])} env {v.get('env') or {}}", flush=True)
        with (out / "run.log").open("w") as logf:
            try:
                rc = subprocess.run(cmd, stdout=logf, stderr=subprocess.STDOUT, cwd=str(FAUNA), env=env, timeout=timeout).returncode
            except subprocess.TimeoutExpired:
                rc = "timeout"
        res = {}
        if (out / "result.json").is_file():
            res = json.loads((out / "result.json").read_text())
        tail = [ln for ln in (out / "run.log").read_text(errors="replace").splitlines()
                if ln.startswith("[probe]") or "Error" in ln or "error" in ln.lower()[:40] or "experience" in ln.lower()][-40:]
        entry = {"rc": rc, "seconds": round(time.time() - t0, 1), **{k: res.get(k) for k in SUMMARY_KEYS},
                 "spec": {k: v.get(k) for k in ("capture", "device", "disable_fabric", "args", "env")}, "log": tail}
        with lock:
            summary["variants"][vid] = entry
        try:
            upload_dir(s3, out, f"{out_s3}/{vid}")
        except Exception as e:  # noqa: BLE001
            entry["upload_error"] = repr(e)[:300]
        write_summary()
        print(f"[matrix] done {vid} rc={rc} in {entry['seconds']}s: {json.dumps({k: entry[k] for k in SUMMARY_KEYS[:9]})}",
              flush=True)

    write_summary()
    with ThreadPoolExecutor(max_workers=parallel) as pool:
        list(pool.map(run_one, variants))
    summary["ended"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    write_summary()
    print("[matrix] summary", flush=True)
    for vid, e in summary["variants"].items():
        print(f"[matrix] {vid:16s} rc={e['rc']!s:8s} {e.get('verdict')!s:22s} moved={e.get('moved_m')} "
              f"fabric={e.get('fabric_body_moved_m')}/{e.get('fabric_mesh_moved_m')} usd={e.get('usd_body_moved_m')} "
              f"visible={e.get('visible')} centroid={e.get('centroid_px')}/{e.get('expected_px')} err={e.get('track_err_px')}",
              flush=True)
    hold = int(hp.get("hold_s") or 0)
    if hold > 0:
        print(f"[matrix] holding {hold}s for a remote shell", flush=True)
        time.sleep(hold)
    return 0


if __name__ == "__main__":
    sys.exit(main())
