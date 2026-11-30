#!/usr/bin/env bash
# Control container entrypoint: source ROS, fetch the run's packages (robot, scene, control stack, model) into this
# container's own disk unless they are mounted (FETCH_PACKAGES=0, or no DATA_BUCKET), then hand over to the supervisor
# (PID 1 via exec, so SIGTERM reaches it).
#
# Standalone (design §3.8; docs/standalone.md): the same image on an edge device or a laptop.
#   DDS_PROFILE=loopback (default)  the stack's own DDS graph stays inside this container/host; the robot is reached
#                                   through the bridge (BRIDGE_CONNECT)
#   DDS_PROFILE=lan                 CycloneDDS defaults: join a robot's DDS graph on the LAN directly (no bridge)
#   USE_SIM_TIME=0                  a real robot: its own wall-clock stamps, no /clock
# Any other command runs instead of the supervisor, e.g. `python3 -m robots_sim_control.episodes ...` or
# `python3 -m robots_sim_control.kinematic_robot ...`.
set -eo pipefail
source /opt/ros/jazzy/setup.bash
export HOME=${HOME:-/tmp}
case "${DDS_PROFILE:-loopback}" in
  loopback) ;;
  lan) unset CYCLONEDDS_URI ;;
  *) echo "DDS_PROFILE must be loopback or lan" >&2; exit 2 ;;
esac
if [[ $# -gt 0 ]]; then
  exec "$@"
fi
if [[ -n "${DATA_BUCKET:-}" && "${FETCH_PACKAGES:-1}" == "1" ]]; then
  /opt/venv/bin/python -m robots_sim_contracts.fetch
fi
exec /opt/venv/bin/python -m robots_sim_control.supervisor
