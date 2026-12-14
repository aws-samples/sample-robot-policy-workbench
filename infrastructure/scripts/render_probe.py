#!/usr/bin/env python3
"""Run the render probe (dev tool, dev/demo-video-recording.md): a matrix of capture variants of the Sprout demo clip in one
SageMaker job on the deployed RL image, each checked frame by frame (physics, Fabric, USD, segmentation of the rendered frame).

Built on the dev bench (dev_job.py): the probe scripts and the variant list go to S3 as the job's ``code`` channel and the job's
entry point is overridden to run them, so changing the probe needs no image rebuild.

    export AWS_PROFILE=<profile> ROBOTS_SIM_REGION=<home region>   # or the profile's default region
    python infrastructure/scripts/render_probe.py --wait                       # the default matrix
    python infrastructure/scripts/render_probe.py --only base-gpu,viz-gpu --wait
    python infrastructure/scripts/render_probe.py --variants my.json --instance-type ml.g7e.4xlarge --wait --fetch /tmp/probe
    python infrastructure/scripts/render_probe.py --show <run-id> [--fetch DIR]  # a run's summary (and its files)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
TRAINER = REPO / "images" / "rl" / "trainer"
sys.path.insert(0, str(Path(__file__).resolve().parent))
import dev_job  # noqa: E402  (the dev bench: a job on the deployed image, code from S3)
PROBE_FILES = ("fauna_render_probe.py", "fauna_render_probe_matrix.py", "fauna_render_check.py")

SPECTATOR = "--/rtx/scenePartitioning/showAllPartitionsByDefault=true"
NO_FABRIC_XFORMS = "--/rtx/hydra/readTransformsFromFabricInRenderDelegate=false"

DEFAULT_VARIANTS = [
    {"id": "base-cpu", "capture": "kit", "device": "cpu"},
    {"id": "base-gpu", "capture": "kit", "device": "cuda:0"},
    {"id": "viz-gpu", "capture": "kit", "device": "cuda:0", "args": ["--viz", "kit", "--video"]},
    {"id": "viz-cpu", "capture": "kit", "device": "cpu", "args": ["--viz", "kit", "--video"]},
    {"id": "spect-gpu", "capture": "kit", "device": "cuda:0", "args": [f"--kit_args={SPECTATOR}"]},
    {"id": "nopart-gpu", "capture": "kit", "device": "cuda:0", "env": {"ISAAC_LAB_ENABLE_ISAAC_RTX_PER_ENV_SCENE_PARTITION": "0"}},
    {"id": "nofabxf-gpu", "capture": "kit", "device": "cuda:0", "args": [f"--kit_args={NO_FABRIC_XFORMS}"]},
    {"id": "nofabxf-cpu", "capture": "kit", "device": "cpu", "args": [f"--kit_args={NO_FABRIC_XFORMS}"]},
    {"id": "flush-gpu", "capture": "kit", "device": "cuda:0", "args": ["--viz", "kit", "--video", "--flush", "--rtx-sensors"]},
    {"id": "usd-cpu", "capture": "kit", "device": "cpu", "disable_fabric": True},
    {"id": "sensor-gpu", "capture": "sensor", "device": "cuda:0"},
    {"id": "sensor-cpu", "capture": "sensor", "device": "cpu"},
    {"id": "newton-gpu", "capture": "newton_gl", "device": "cuda:0"},
    # the configuration the demo clip uses (fauna_video.py): the renderer's camera moved with the USD camera, on the GPU
    {"id": "rcam-gpu", "capture": "kit", "device": "cuda:0", "args": ["--renderer-camera"]},
]


def pick_variants(args) -> list[dict]:
    variants = json.loads(Path(args.variants).read_text()) if args.variants else DEFAULT_VARIANTS
    if args.only:
        want = [x for x in args.only.split(",") if x]
        known = {v["id"] for v in variants}
        missing = [x for x in want if x not in known]
        if missing:
            sys.exit(f"unknown variant(s) {missing}; known: {sorted(known)}")
        variants = [v for v in variants if v["id"] in want]
    return variants


def print_summary(s: dict) -> None:
    print(f"started {s.get('started')} ended {s.get('ended')} steps {s.get('steps')}")
    print(f"{'variant':16s} {'rc':8s} {'verdict':22s} {'phys m':>7s} {'fab body':>8s} {'fab mesh':>8s} {'usd':>6s} {'visible':>7s} "
          f"{'centroid/expected px':>20s} {'err px':>7s}  partitions")
    for vid, e in (s.get("variants") or {}).items():
        ce = f"{e.get('centroid_px')}/{e.get('expected_px')}"
        print(f"{vid:16s} {e.get('rc')!s:8s} {e.get('verdict')!s:22s} {e.get('moved_m')!s:>7s} {e.get('fabric_body_moved_m')!s:>8s} "
              f"{e.get('fabric_mesh_moved_m')!s:>8s} {e.get('usd_body_moved_m')!s:>6s} {e.get('visible')!s:>7s} {ce:>20s} "
              f"{e.get('track_err_px')!s:>7s}  {e.get('partitions')}")


def read_summary(bucket: str, run: str) -> dict | None:
    return dev_job.read_json(bucket, f"{dev_job.PREFIX}/{run}/out/summary.json")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--variants", help="a JSON list of variants (default: the built-in matrix)")
    ap.add_argument("--only", help="comma-separated variant ids")
    ap.add_argument("--instance-type", default="ml.g5.4xlarge")
    ap.add_argument("--parallel", type=int, default=2)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--checkpoint", default="assets/checkpoints/walk/model.pt", help="a file of the fauna-lab checkout")
    ap.add_argument("--timeout-s", type=int, default=900, help="per variant")
    ap.add_argument("--hold-s", type=int, default=0)
    ap.add_argument("--image", help="RL image URI (default: the deployed one)")
    ap.add_argument("--wait", action="store_true")
    ap.add_argument("--fetch", help="download the results to this directory when done")
    ap.add_argument("--show", help="print the summary of an earlier run id")
    ap.add_argument("--remote-debug", action="store_true", help="a shell in the container: dev_job.py shell <job>")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    _, _, ssm = dev_job.clients()
    bucket = dev_job.training_config(ssm)["bucket"]
    if args.show:
        s = read_summary(bucket, args.show)
        if s is None:
            sys.exit(f"no summary for {args.show}")
        print_summary(s)
        if args.fetch:
            dev_job.fetch(bucket, args.show, Path(args.fetch))
        return 0

    variants = pick_variants(args)
    hp = {"parallel": args.parallel, "steps": args.steps, "checkpoint": args.checkpoint, "timeout_s": args.timeout_s,
          "hold_s": args.hold_s}
    n_rounds = -(-len(variants) // max(1, args.parallel))
    files = {f: TRAINER / f for f in PROBE_FILES} | {"variants.json": json.dumps(variants, indent=1).encode()}
    info = dev_job.start(entry="fauna_render_probe_matrix.py", files=files, hp=hp, instance=args.instance_type,
                         max_s=min(6 * 3600, 900 + n_rounds * args.timeout_s + args.hold_s), image=args.image,
                         remote_debug=args.remote_debug, kind="probe", dry_run=args.dry_run)
    print(f"{len(variants)} variants {[v['id'] for v in variants]}")
    if args.dry_run:
        print(json.dumps(info["spec"], indent=1))
        return 0
    if not args.wait:
        print(f"later: python {Path(__file__).name} --show {info['run']}")
        return 0
    seen = [0]

    def progress(d):
        done = len((read_summary(bucket, info["run"]) or {}).get("variants") or {})
        if done != seen[0]:
            seen[0] = done
            print(f"{time.strftime('%H:%M:%S')} {d['TrainingJobStatus']} {d.get('SecondaryStatus')}: "
                  f"{done}/{len(variants)} variants done", flush=True)

    d = dev_job.wait(info["job"], on_poll=progress)
    s = read_summary(bucket, info["run"])
    if s:
        print_summary(s)
    if args.fetch:
        dev_job.fetch(bucket, info["run"], Path(args.fetch))
    return 0 if d["TrainingJobStatus"] == "Completed" else 1

if __name__ == "__main__":
    sys.exit(main())
