#!/usr/bin/env bash
# robots-sim/bridge entrypoint: the DDS profile, the robot package (mounted, or fetched from S3 with DATA_BUCKET), then
# the bridge itself (exec: SIGTERM reaches it; run the container with --init).
#   DDS_PROFILE=loopback (default)  the robot's driver runs on this host (docker run --network host)
#   DDS_PROFILE=lan                 CycloneDDS defaults: the driver is elsewhere on the LAN (discovery range SUBNET)
set -eo pipefail
case "${DDS_PROFILE:-loopback}" in
  loopback) ;;
  lan) unset CYCLONEDDS_URI ;;
  *) echo "DDS_PROFILE must be loopback or lan" >&2; exit 2 ;;
esac
: "${ROBOT:?set ROBOT to the robot package name (its contract.yaml is the allow-list)}"
if [[ -n "${DATA_BUCKET:-}" && "${FETCH_PACKAGES:-1}" == "1" ]]; then
  FETCH_KINDS=robots python3 -m robots_sim_contracts.fetch
fi
exec python3 -m robots_sim_contracts.bridge "$@"
