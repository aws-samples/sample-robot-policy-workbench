#!/usr/bin/env bash
# Run a shell script on an EC2 instance over SSM and print its output (no SSH, no inbound ports).
#   ssm_run.sh <instance-id> <script-file|-> [timeout_s]
# The script runs as root under bash. Output is truncated by SSM at 24 kB; write long logs to files.
set -euo pipefail
IID=$1; SRC=${2:--}; TIMEOUT=${3:-600}
REGION=${ROBOTS_SIM_REGION:-$(aws configure get region 2>/dev/null)}   # not AWS_REGION: shells often export a different default region
[ -n "$REGION" ] || { echo "no region: set ROBOTS_SIM_REGION or the profile's region" >&2; exit 2; }
BODY=$(if [ "$SRC" = - ]; then cat; else cat "$SRC"; fi)
PARAMS=$(python3 -c 'import json,sys; print(json.dumps({"commands":["#!/bin/bash", "cat > /tmp/ssm_cmd.sh <<'"'"'__SSM_EOF__'"'"'", sys.stdin.read(), "__SSM_EOF__", "bash /tmp/ssm_cmd.sh"], "executionTimeout":[sys.argv[1]]}))' "$TIMEOUT" <<<"$BODY")
CID=$(aws ssm send-command --region "$REGION" --instance-ids "$IID" --document-name AWS-RunShellScript \
  --timeout-seconds 60 --parameters "$PARAMS" --query Command.CommandId --output text)
while :; do
  sleep 3
  ST=$(aws ssm get-command-invocation --region "$REGION" --command-id "$CID" --instance-id "$IID" --query Status --output text 2>/dev/null || echo Pending)
  case $ST in Pending|InProgress|Delayed) continue;; esac
  break
done
aws ssm get-command-invocation --region "$REGION" --command-id "$CID" --instance-id "$IID" \
  --query '[StandardOutputContent,StandardErrorContent]' --output text
echo "[ssm status: $ST]"
[ "$ST" = Success ]
