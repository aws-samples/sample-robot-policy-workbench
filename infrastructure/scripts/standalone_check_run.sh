#!/usr/bin/env bash
# The standalone recipe of docs/standalone.md, end to end on one Docker host (design §3.8). Run by
# standalone_check.sh on the arm64 CodeBuild project (a stand-in edge device), or by hand on any Docker host:
#
#   REGISTRY=<account>.dkr.ecr.<region>.amazonaws.com TAG=latest-arm64 PACKAGES=./packages \
#     bash infrastructure/scripts/standalone_check_run.sh
#
#   "robot"    the kinematic stand-in driver (robots_sim_control.kinematic_robot: wall-clock stamps, no /clock, like
#              a real robot) and the robot-side bridge (robots-sim/bridge) in ONE network namespace, as on a robot's
#              computer; DDS stays on that loopback
#   "control"  robots-sim/control-cpu, standalone: its own DDS domain, BRIDGE_CONNECT=tcp/robot:7447, USE_SIM_TIME=0,
#              packages mounted, no AWS (recordings stay on its disk)
#   driver     robots_sim_control.episodes: EPISODES waypoint episodes, each scored by the fleet's scorer on the stand-in
#              world's ground truth (--events); then the robot's true path is checked against every waypoint
#   WORLD      kinematic (default) or mujoco: the GPU-free practice world (rigid-body physics on the scene's obstacles)
set -euo pipefail
: "${REGISTRY:?}" "${PACKAGES:?}"
TAG=${TAG:-latest-arm64}
CTL=$REGISTRY/robots-sim/control-cpu:$TAG
BRIDGE=$REGISTRY/robots-sim/bridge:$TAG
ROBOT=${ROBOT:-rover} SCENE=${SCENE:-warehouse_demo} TASK=${TASK:-waypoint_nav} SEED=${SEED:-7} EPISODES=${EPISODES:-2}
WORLD=${WORLD:-kinematic}
PK=$(cd "$PACKAGES" && pwd)
OUT=${OUT:-$PWD/standalone-out}
mkdir -p "$OUT" && chmod 777 "$OUT"
PW=$(openssl rand -hex 16); TOKEN=$(openssl rand -hex 16)
NET=robots-sim-standalone

cleanup() {
  for c in control robot-bridge robot; do docker logs "$c" > "$OUT/$c.log" 2>&1 || true; done
  docker rm -f control robot-bridge robot >/dev/null 2>&1 || true
  docker network rm "$NET" >/dev/null 2>&1 || true
}
trap cleanup EXIT
docker pull -q "$CTL" && docker pull -q "$BRIDGE"
docker network create "$NET" >/dev/null

# the robot's computer: its driver ...
docker run -d --name robot --network "$NET" -v "$PK:/packages:ro" -v "$OUT:/out" -e PACKAGES_DIR=/packages \
  -e ROS_DOMAIN_ID=0 "$CTL" /opt/venv/bin/python -m robots_sim_control.kinematic_robot --robot "$ROBOT" --scene "$SCENE" \
  --task "$TASK" --seed "$SEED" --world "$WORLD" --trace /out/robot_trace.jsonl --events /out/events.jsonl >/dev/null
# ... and the robot side of the bridge next to it (same network namespace: the driver's loopback DDS)
docker run -d --name robot-bridge --init --network container:robot -v "$PK:/packages:ro" -e PACKAGES_DIR=/packages \
  -e ROBOT="$ROBOT" -e ROS_DOMAIN_ID=0 -e BRIDGE_PASSWORD="$PW" "$BRIDGE" >/dev/null
# the control stack, standalone: a different host as far as it knows (its own namespace, its own DDS domain)
docker run -d --name control --init --network "$NET" -v "$PK:/packages:ro" -v "$OUT:/out" \
  -e PACKAGES_DIR=/packages -e FETCH_PACKAGES=0 -e ROBOT="$ROBOT" -e SCENE="$SCENE" -e CONTROLLER=nav2_waypoints \
  -e ROS_DOMAIN_ID=1 -e USE_SIM_TIME=0 -e BRIDGE_CONNECT=tcp/robot:7447 -e BRIDGE_USER=robots-sim \
  -e BRIDGE_PASSWORD="$PW" -e CONTROL_TOKEN="$TOKEN" -e CONTROL_BIND=0.0.0.0 "$CTL" >/dev/null

docker exec control python3 -m robots_sim_control.episodes --packages /packages --task "$TASK" --scene "$SCENE" \
  --seed "$SEED" --count "$EPISODES" --print-instances > "$OUT/instances.json"
set +e
docker exec -e CONTROL_TOKEN="$TOKEN" control python3 -m robots_sim_control.episodes --url http://127.0.0.1:8082 \
  --packages /packages --task "$TASK" --scene "$SCENE" --seed "$SEED" --count "$EPISODES" --timeout-scale 2 \
  --events /out/events.jsonl --out /out/summary.json
RC=$?
set -e
cat "$OUT/summary.json" 2>/dev/null | head -c 4000; echo

# the robot's true path through every episode's waypoints (the trace is 1 Hz: a generous tolerance)
python3 - "$OUT" "$WORLD" <<'EOF'
import json, math, sys
out = sys.argv[1]
inst = json.load(open(f"{out}/instances.json"))
trace = [json.loads(l) for l in open(f"{out}/robot_trace.jsonl")]
summary = json.load(open(f"{out}/summary.json"))
ok = summary["done"] == len(summary["episodes"])
for i in inst:
    for w in i["waypoints"]:
        d = min(math.hypot(p["x"] - w["x"], p["y"] - w["y"]) for p in trace)
        good = d <= max(1.0, 2 * float(i["success_spec"]["waypoint_tolerance_m"]))
        ok &= good
        print(f"{'OK  ' if good else 'MISS'} episode {i['index'] + 1} waypoint {w['name']:16} closest {d:.2f} m")
print(f"world: {sys.argv[2]}; claims: {[e.get('claim') for e in summary['episodes']]}; verdicts: "
      f"{[(e.get('verdict') or {}).get('success') for e in summary['episodes']]}; walls hit: {trace[-1]['blocked']}")
print("STANDALONE CHECK PASSED" if ok else "STANDALONE CHECK FAILED")
sys.exit(0 if ok else 1)
EOF
CHECK=$?
[ "$RC" = 0 ] && [ "$CHECK" = 0 ]
