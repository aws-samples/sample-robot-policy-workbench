#!/usr/bin/env bash
# Development helper: ship the working tree to a GPU dev box through the scratch bucket, then run a script there.
# External package assets (fetched/) are not shipped: devbox_up.sh fetches them on the box (pinned URL + SHA-256).
#   push_code.sh <instance-id> <bucket> <script> [timeout_s]    (code goes to s3://<bucket>/dev/code.tgz)
set -euo pipefail
IID=$1; B=$2; SCRIPT=$3; TIMEOUT=${4:-900}
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
COPYFILE_DISABLE=1 tar -C "$ROOT" --no-xattrs -czf /tmp/robots-sim-code.tgz --exclude='.git' --exclude='__pycache__' \
  --exclude='node_modules' --exclude='cdk.out' --exclude='.venv' --exclude='dist' --exclude='fetched' \
  contracts images packages scripts infrastructure/compose 2>/dev/null
aws s3 cp /tmp/robots-sim-code.tgz "s3://$B/dev/code.tgz" --region "${ROBOTS_SIM_REGION:-$(aws configure get region)}" --only-show-errors
exec "$(dirname "$0")/ssm_run.sh" "$IID" "$SCRIPT" "$TIMEOUT"
