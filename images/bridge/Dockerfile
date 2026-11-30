# robots-sim/bridge: the robot side of the plane-1 bridge (design §3.8) for a robot of your own: next to its ROS 2
# driver (a real robot's companion computer, or any host on its LAN), so a control stack elsewhere reaches exactly
# the robot's contract over one Zenoh TCP link. Small, no ROS install: zenoh-bridge-ros2dds (CycloneDDS inside) and
# the launcher that writes its allow-list from the robot package's contract.yaml (docs/standalone.md).
# amd64 and arm64 (Jetson, Raspberry Pi, Graviton). Build context: the repository root.
FROM public.ecr.aws/docker/library/ubuntu:24.04
ARG TARGETARCH
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
      python3 python3-yaml python3-boto3 curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*
COPY images/common/install_zenoh_bridge.sh /tmp/install_zenoh_bridge.sh
RUN bash /tmp/install_zenoh_bridge.sh "${TARGETARCH:-amd64}" && rm /tmp/install_zenoh_bridge.sh
COPY images/common/cyclonedds-loopback.xml /etc/robots-sim/cyclonedds-loopback.xml
COPY contracts/robots_sim_contracts /opt/robots-sim/contracts/robots_sim_contracts
COPY images/bridge/entrypoint.sh /opt/robots-sim/bridge/entrypoint.sh
RUN useradd --create-home --uid 1000 robot 2>/dev/null || true; mkdir -p /var/lib/robots-sim/packages \
    && chown -R 1000:1000 /var/lib/robots-sim
# BRIDGE_SIDE=robot, listening on 7447 by default; ROBOT names the package (mounted at PACKAGES_DIR or fetched)
ENV PYTHONPATH=/opt/robots-sim/contracts PYTHONUNBUFFERED=1 ROS_DISTRO=jazzy \
    CYCLONEDDS_URI=file:///etc/robots-sim/cyclonedds-loopback.xml \
    PACKAGES_DIR=/var/lib/robots-sim/packages BRIDGE_SIDE=robot BRIDGE_LISTEN=tcp/0.0.0.0:7447 \
    BRIDGE_USER=robots-sim BRIDGE_WORK_DIR=/tmp/robots-sim-bridge
USER 1000
EXPOSE 7447
ENTRYPOINT ["/bin/bash", "/opt/robots-sim/bridge/entrypoint.sh"]
