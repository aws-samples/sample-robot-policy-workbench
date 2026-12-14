#!/usr/bin/env bash
# Build robots-sim/{sim,control,control-cpu,control-mujoco,runner,dataset,bridge} in-account (CodeBuild) and push them to ECR; plus
# the arm64 control-cpu and bridge (<tag>-arm64, native CodeBuild ARM project robots-sim-images-arm64).
#
#   infrastructure/scripts/build_images.sh            # build all six + the two arm64 images, wait, report
#   IMAGES="control-cpu@arm64 bridge@arm64" infrastructure/scripts/build_images.sh   # <name>@arm64: the arm64 build
#   IMAGES="control control-cpu runner" infrastructure/scripts/build_images.sh   # control-<t>: images/control --target <t>
#   IMAGES=control-mujoco infrastructure/scripts/build_images.sh   # the MuJoCo engine (CPU PyTorch + LeRobot, OSMesa)
#   IMAGES=dataset infrastructure/scripts/build_images.sh       # the LeRobot converter only
#   IMAGES=train infrastructure/scripts/build_images.sh         # the training image (RobotsSimTraining stack, ~13 GB)
#   IMAGES=rl infrastructure/scripts/build_images.sh            # the Isaac Lab RL image (RobotsSimTraining stack, design §5.11)
#   IMAGES=simvla infrastructure/scripts/build_images.sh        # SimVLA trainer + policy server (RobotsSimTraining; FROM train)
#   NO_WAIT=1 infrastructure/scripts/build_images.sh  # start and return
#   infrastructure/scripts/build_images.sh --region <region>   # or ROBOTS_SIM_REGION=<region>; default: the profile's region
#
# Zips what the Dockerfiles copy (contracts/, images/) plus a SOURCE_HASH file, uploads it to
# s3://<data bucket>/builds/source.zip and starts the `robots-sim-images` project created by the RobotsSimFleet
# stack. Every image is tagged :latest and :<source hash>. The bucket is read from the platform stack's outputs.
# "train" in IMAGES starts the `robots-sim-train-image` project of the RobotsSimTraining stack instead, which also
# publishes the image's digest to SSM /robots-sim/training/image (training jobs pin it).
set -euo pipefail
REGION=${ROBOTS_SIM_REGION:-$(aws configure get region 2>/dev/null)}   # not AWS_REGION: shells often export a different default region
[ -n "$REGION" ] || { echo "no region: set ROBOTS_SIM_REGION or the profile's region" >&2; exit 2; }
while [ $# -gt 0 ]; do
  case "$1" in
    --region) [ $# -ge 2 ] || { echo "--region needs a value" >&2; exit 2; }; REGION=$2; shift 2 ;;
    --region=*) REGION=${1#--region=}; shift ;;
    *) echo "unknown argument: $1 (usage: build_images.sh [--region <region>])" >&2; exit 2 ;;
  esac
done
PLATFORM_STACK=${PLATFORM_STACK:-RobotsSimPlatform}
PROJECT=${PROJECT:-robots-sim-images}
ROOT=$(cd "$(dirname "$0")/../.." && pwd)

BUCKET=$(aws cloudformation describe-stacks --region "$REGION" --stack-name "$PLATFORM_STACK" \
  --query "Stacks[0].Outputs[?starts_with(OutputKey,'DataBucket')].OutputValue | [0]" --output text)
if [ -z "$BUCKET" ] || [ "$BUCKET" = None ]; then
  echo "could not read the data bucket from stack $PLATFORM_STACK ($REGION)" >&2; exit 1
fi

TMP=$(mktemp -d); trap 'rm -rf "$TMP"' EXIT
HASH=$(python3 - "$ROOT" "$TMP/source.zip" <<'PY'
import hashlib, sys, zipfile
from pathlib import Path
root, out = Path(sys.argv[1]), sys.argv[2]
skip = {"__pycache__", ".pytest_cache", ".mypy_cache"}
files = sorted(p for d in ("contracts", "images") for p in (root / d).rglob("*")
               if p.is_file() and not skip & set(p.parts) and p.suffix != ".pyc")
h = hashlib.sha256()
for p in files:
    rel = p.relative_to(root).as_posix()
    h.update(rel.encode() + b"\0" + p.read_bytes() + b"\0")
digest = h.hexdigest()[:12]
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
    for p in files:
        info = zipfile.ZipInfo.from_file(p, p.relative_to(root).as_posix())
        with open(p, "rb") as f:
            z.writestr(info, f.read())          # keeps the file mode (entrypoint.sh stays executable)
    z.writestr("SOURCE_HASH", digest + "\n")
print(digest)
PY
)
echo "source $HASH -> s3://$BUCKET/builds/source.zip"
aws s3 cp --region "$REGION" --only-show-errors "$TMP/source.zip" "s3://$BUCKET/builds/source.zip"

FLEET_IMAGES=""; ARM_IMAGES=""; TRAIN=0; RL=0; SIMVLA=0
for img in ${IMAGES:-sim control control-cpu control-mujoco runner dataset bridge control-cpu@arm64 bridge@arm64}; do
  case "$img" in
    train) TRAIN=1 ;;
    rl) RL=1 ;;
    simvla) SIMVLA=1 ;;
    *@arm64) ARM_IMAGES="$ARM_IMAGES ${img%@arm64}" ;;
    *) FLEET_IMAGES="$FLEET_IMAGES $img" ;;
  esac
done
BUILDS=()
if [ -n "${FLEET_IMAGES// /}" ]; then
  OVERRIDES=()
  [ -n "${IMAGES:-}" ] && OVERRIDES=(--environment-variables-override "name=IMAGES,value=${FLEET_IMAGES# },type=PLAINTEXT")
  BUILDS+=("$(aws codebuild start-build --region "$REGION" --project-name "$PROJECT" ${OVERRIDES[@]+"${OVERRIDES[@]}"} \
    --query build.id --output text)")
fi
if [ -n "${ARM_IMAGES// /}" ]; then
  BUILDS+=("$(aws codebuild start-build --region "$REGION" --project-name "${ARM_PROJECT:-robots-sim-images-arm64}" \
    --environment-variables-override "name=IMAGES,value=${ARM_IMAGES# },type=PLAINTEXT" --query build.id --output text)")
fi
if [ "$TRAIN" = 1 ]; then
  BUILDS+=("$(aws codebuild start-build --region "$REGION" --project-name "${TRAIN_PROJECT:-robots-sim-train-image}" \
    --query build.id --output text)")
fi
if [ "$RL" = 1 ]; then
  BUILDS+=("$(aws codebuild start-build --region "$REGION" --project-name "${RL_PROJECT:-robots-sim-rl-image}" \
    --query build.id --output text)")
fi
if [ "$SIMVLA" = 1 ]; then
  BUILDS+=("$(aws codebuild start-build --region "$REGION" --project-name "${SIMVLA_PROJECT:-robots-sim-simvla-image}" \
    --query build.id --output text)")
fi
for b in "${BUILDS[@]}"; do echo "build $b started (logs: CloudWatch, project ${b%%:*})"; done
[ -n "${NO_WAIT:-}" ] && exit 0

RC=0
for BUILD_ID in "${BUILDS[@]}"; do
  LAST=""
  while :; do
    read -r STATUS PHASE < <(aws codebuild batch-get-builds --region "$REGION" --ids "$BUILD_ID" \
      --query 'builds[0].[buildStatus,currentPhase]' --output text)
    [ "$PHASE" != "$LAST" ] && echo "$(date +%H:%M:%S) ${BUILD_ID%%:*} $PHASE" && LAST=$PHASE
    [ "$STATUS" != IN_PROGRESS ] && break
    sleep 20
  done
  echo "build $BUILD_ID $STATUS (source $HASH)"
  [ "$STATUS" = SUCCEEDED ] || RC=1
done
exit $RC
