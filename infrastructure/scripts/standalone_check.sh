#!/usr/bin/env bash
# Run the standalone recipe end to end on an arm64 Docker host in this account: the robots-sim-images-arm64 CodeBuild
# project (Graviton, Docker) stands in for an edge device. It pulls robots-sim/control-cpu and robots-sim/bridge
# (<tag>-arm64), starts a kinematic stand-in robot + the robot-side bridge, a standalone control stack, and drives
# waypoint episodes with robots_sim_control.episodes (standalone_check_run.sh; design §3.8, docs/standalone.md).
#
#   infrastructure/scripts/standalone_check.sh [--tag latest-arm64] [--episodes 2] [--world kinematic|mujoco]
set -euo pipefail
REGION=${ROBOTS_SIM_REGION:-$(aws configure get region 2>/dev/null)}   # not AWS_REGION: shells often export a different default region
[ -n "$REGION" ] || { echo "no region: set ROBOTS_SIM_REGION or the profile's region" >&2; exit 2; }
TAG=latest-arm64; EPISODES=2; WORLD=kinematic
while [ $# -gt 0 ]; do
  case "$1" in
    --tag) TAG=$2; shift 2 ;;
    --episodes) EPISODES=$2; shift 2 ;;
    --world) WORLD=$2; shift 2 ;;
    *) echo "usage: standalone_check.sh [--tag <image tag>] [--episodes N] [--world kinematic|mujoco]" >&2; exit 2 ;;
  esac
done
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
BUCKET=$(aws cloudformation describe-stacks --region "$REGION" --stack-name RobotsSimPlatform \
  --query "Stacks[0].Outputs[?starts_with(OutputKey,'DataBucket')].OutputValue | [0]" --output text)
TMP=$(mktemp -d); trap 'rm -rf "$TMP"' EXIT
# the check's own source: the run script, its buildspec, and the packages it needs (no large assets)
python3 - "$ROOT" "$TMP/check.zip" <<'PY'
import sys, zipfile
from pathlib import Path
root, out = Path(sys.argv[1]), sys.argv[2]
keep = ["infrastructure/scripts/standalone_check_run.sh", "infrastructure/scripts/standalone_check.buildspec.yml"]
for d in ("packages/robots/rover", "packages/scenes/warehouse_demo", "packages/tasks/waypoint_nav",
          "packages/controllers/nav2_waypoints"):
    keep += [p.relative_to(root).as_posix() for p in (root / d).rglob("*")
             if p.is_file() and "fetched" not in p.parts and "__pycache__" not in p.parts]
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
    for rel in keep:
        z.write(root / rel, rel)
print(f"{len(keep)} files", file=sys.stderr)
PY
aws s3 cp --region "$REGION" --only-show-errors "$TMP/check.zip" "s3://$BUCKET/builds/standalone-check.zip"
BUILD=$(aws codebuild start-build --region "$REGION" --project-name robots-sim-images-arm64 \
  --source-type-override S3 --source-location-override "$BUCKET/builds/standalone-check.zip" \
  --buildspec-override infrastructure/scripts/standalone_check.buildspec.yml \
  --environment-variables-override "name=TAG,value=$TAG,type=PLAINTEXT" "name=EPISODES,value=$EPISODES,type=PLAINTEXT" \
    "name=WORLD,value=$WORLD,type=PLAINTEXT" \
  --query build.id --output text)
echo "standalone check $BUILD started"
[ -n "${NO_WAIT:-}" ] && exit 0
while :; do
  read -r STATUS PHASE < <(aws codebuild batch-get-builds --region "$REGION" --ids "$BUILD" \
    --query 'builds[0].[buildStatus,currentPhase]' --output text)
  [ "$STATUS" != IN_PROGRESS ] && break
  sleep 20
done
read -r GROUP STREAM < <(aws codebuild batch-get-builds --region "$REGION" --ids "$BUILD" \
  --query 'builds[0].logs.[groupName,streamName]' --output text)
aws logs get-log-events --region "$REGION" --log-group-name "$GROUP" --log-stream-name "$STREAM" --limit 60 \
  --query 'events[].message' --output text | tr '\t' '\n' | grep -v '^\s*$' | tail -40
echo "standalone check $STATUS"
[ "$STATUS" = SUCCEEDED ]
