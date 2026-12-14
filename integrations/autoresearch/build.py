#!/usr/bin/env python3
"""Build robots-sim's domain extension for sample-aws-autoresearch (docs/autoresearch-integration-plan.md §5.2).

    python3 integrations/autoresearch/build.py --profile <profile> --region <region> [--out build/autoresearch-extension]

Reads the RobotsSimPlatform stack's outputs (user pool, app client, API and web URLs) and writes
``<out>/robots-sim/``: ``extension.json`` (the manifest, from extension.template.json), ``client/`` (wheels of
robots-sim-contracts and robots-sim-client: the ``rs`` command) and ``skill/`` (SKILL.md). Install it into an
autoresearch deployment with ``./scripts/deploy.sh -c extensions=<out>/robots-sim`` there.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def stack_outputs(profile: str | None, region: str, stack: str) -> dict[str, str]:
    import boto3

    cfn = boto3.Session(profile_name=profile, region_name=region).client("cloudformation")
    return {o["OutputKey"]: o["OutputValue"] for o in cfn.describe_stacks(StackName=stack)["Stacks"][0]["Outputs"]}


def manifest(outputs: dict[str, str], region: str) -> dict:
    text = (HERE / "extension.template.json").read_text()
    for k, v in {"__USER_POOL_ID__": outputs["UserPoolId"], "__CLIENT_ID__": outputs["UserPoolClientId"],
                 "__API_URL__": outputs["ApiUrl"].rstrip("/"), "__WEB_URL__": outputs.get("WebAppUrl", ""),
                 "__REGION__": region}.items():
        text = text.replace(k, v)
    doc = json.loads(text)
    missing = [k for k in ("__USER_POOL_ID__", "__CLIENT_ID__", "__API_URL__", "__REGION__") if k in text]
    if missing:
        raise SystemExit(f"unresolved placeholders {missing}")
    return doc


def build(out: Path, doc: dict) -> Path:
    dest = out / doc["name"]
    if dest.exists():
        shutil.rmtree(dest)
    (dest / "client").mkdir(parents=True)
    for pkg in ("contracts", "client"):
        subprocess.run([sys.executable, "-m", "pip", "wheel", "--quiet", "--no-deps", "-w", str(dest / "client"),
                        str(ROOT / pkg)], check=True)
    shutil.copytree(HERE / "skill", dest / "skill")
    (dest / "extension.json").write_text(json.dumps(doc, indent=2) + "\n")
    return dest


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--profile")
    ap.add_argument("--region", default=os.environ.get("ROBOTS_SIM_REGION"))
    ap.add_argument("--stack", default="RobotsSimPlatform")
    ap.add_argument("--out", default=str(ROOT / "build" / "autoresearch-extension"))
    a = ap.parse_args()
    dest = build(Path(a.out), manifest(stack_outputs(a.profile, a.region, a.stack), a.region))
    wheels = sorted(p.name for p in (dest / "client").glob("*.whl"))
    print(f"wrote {dest}: extension.json, skill/, client/ {wheels}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
