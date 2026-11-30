# robots-sim/runner: episode lifecycle, plane-2 client (ROS 2 Simulation Interfaces), ground-truth scorer, reporter.
# Also the task's init container (`python3 -m robots_sim_runner.fetch`: packages from S3 into the shared volume) and
# its robot-side plane-1 bridge (RUNNER_MODULE=robots_sim_contracts.bridge, design §3.8).
# Build context: the repository root.
FROM public.ecr.aws/docker/library/ros:jazzy-ros-base-noble
ARG TARGETARCH

RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
      ros-jazzy-simulation-interfaces ros-jazzy-rmw-cyclonedds-cpp python3-boto3 python3-yaml curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*
COPY images/common/install_zenoh_bridge.sh /tmp/install_zenoh_bridge.sh
RUN bash /tmp/install_zenoh_bridge.sh "${TARGETARCH:-amd64}" && rm /tmp/install_zenoh_bridge.sh

COPY images/common/cyclonedds-loopback.xml /etc/robots-sim/cyclonedds-loopback.xml
COPY contracts/robots_sim_contracts /opt/robots-sim/contracts/robots_sim_contracts
COPY images/runner/robots_sim_runner /opt/robots-sim/runner/robots_sim_runner

ENV RMW_IMPLEMENTATION=rmw_cyclonedds_cpp \
    CYCLONEDDS_URI=file:///etc/robots-sim/cyclonedds-loopback.xml \
    PYTHONPATH=/opt/robots-sim/contracts:/opt/robots-sim/runner \
    PYTHONUNBUFFERED=1 \
    PACKAGES_DIR=/packages TRACE_DIR=/trace ARTIFACTS_DIR=/tmp/robots-sim/artifacts
WORKDIR /opt/robots-sim/runner
ENTRYPOINT ["/bin/bash", "-c", "source /opt/ros/jazzy/setup.bash && exec python3 -m \"${RUNNER_MODULE:-robots_sim_runner.lifecycle}\""]
