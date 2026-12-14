#!/usr/bin/env bash
# On a GPU dev box (pinned NVIDIA driver, Docker + NVIDIA toolkit): fetch the working tree from S3, build the three
# images, and run one T2 stack in the background. Logs: /var/log/robots-sim/{sim,bridge,control,runner}.log
#   CODE_S3=s3://<bucket>/dev/code.tgz ROBOT=rover CONTROLLER=nav2_waypoints EPISODES=1 bash devbox_up.sh [build|up|down]
set -euo pipefail
ACTION=${1:-all}
ROOT=/opt/robots-sim-src
COMPOSE_VERSION=v2.40.3
export AWS_REGION=${AWS_REGION:-$(aws configure get region 2>/dev/null)}
[ -n "$AWS_REGION" ] || { echo "no region: set AWS_REGION or the profile's region" >&2; exit 2; }

if ! docker compose version >/dev/null 2>&1; then
  mkdir -p /usr/local/lib/docker/cli-plugins
  curl -fsSL -o /usr/local/lib/docker/cli-plugins/docker-compose \
    "https://github.com/docker/compose/releases/download/$COMPOSE_VERSION/docker-compose-linux-x86_64"
  chmod +x /usr/local/lib/docker/cli-plugins/docker-compose
fi
rm -rf "$ROOT" && mkdir -p "$ROOT" && aws s3 cp "$CODE_S3" /tmp/code.tgz --only-show-errors && tar xzf /tmp/code.tgz -C "$ROOT" 2>/dev/null
cd "$ROOT"
if [ "$ACTION" = all ] || [ "$ACTION" = build ]; then
  for img in runner control sim; do
    docker build -q -t robots-sim/$img:dev -f images/$img/Dockerfile . > /tmp/build-$img.log 2>&1 || { tail -40 /tmp/build-$img.log; exit 1; }
    echo "built robots-sim/$img:dev"
  done
fi
# external package assets (assets.yaml): downloaded on the box, not shipped with the code
docker run --rm -u "$(id -u)" -v "$ROOT:/src" -v /var/robots-sim/assets:/cache -e HOME=/tmp -w /src --entrypoint python3 \
  robots-sim/runner:dev -c 'import sys, pathlib; sys.path[:0] = ["contracts", "scripts"]; import fetch_assets as f; f.CACHE = pathlib.Path("/cache"); f.fetch_all(pathlib.Path("packages"))'
C="docker compose -p robots-sim -f infrastructure/compose/docker-compose.yml"
if [ "$ACTION" = down ] || [ "$ACTION" = all ] || [ "$ACTION" = up ]; then $C down -t 30 >/dev/null 2>&1 || true; fi
if [ "$ACTION" = all ] || [ "$ACTION" = up ]; then
  rm -rf /tmp/robots-sim && mkdir -p /tmp/robots-sim/trace /tmp/robots-sim/artifacts && chmod 777 /tmp/robots-sim/*
  mkdir -p /var/robots-sim/cache/{main,computecache,kit} && chown -R 1234:1234 /var/robots-sim/cache
  $C up -d
  mkdir -p /var/log/robots-sim
  for s in sim bridge control runner; do nohup $C logs -f --no-log-prefix $s > /var/log/robots-sim/$s.log 2>&1 & done
  echo "stack up"
fi
