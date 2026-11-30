# robots-sim/sim: NVIDIA Isaac Sim 6.2.0 (pinned; tested driver 595.58.03) + the robots-sim sim app.
# No controller code and no robot models: robots, scenes and tasks come from the packages volume at run time.
# Build context: the repository root. Building/running this image accepts the NVIDIA Omniverse License Agreement
# (https://docs.isaacsim.omniverse.nvidia.com/latest/common/NVIDIA_Omniverse_License_Agreement.html).
ARG ISAAC_SIM_IMAGE=nvcr.io/nvidia/isaac-sim:6.2.0
FROM ${ISAAC_SIM_IMAGE}

# the director camera's encoder (a static ffmpeg inside the wheel; no apt)
RUN /isaac-sim/python.sh -m pip install --no-cache-dir imageio-ffmpeg==0.6.0

COPY images/common/cyclonedds-loopback.xml /etc/robots-sim/cyclonedds-loopback.xml
COPY contracts/robots_sim_contracts /opt/robots-sim/contracts/robots_sim_contracts
COPY images/sim/sim_app /opt/robots-sim/sim_app

ENV ACCEPT_EULA=Y \
    PRIVACY_CONSENT=N \
    NVIDIA_DRIVER_CAPABILITIES=all \
    RMW_IMPLEMENTATION=rmw_cyclonedds_cpp \
    CYCLONEDDS_URI=file:///etc/robots-sim/cyclonedds-loopback.xml \
    PYTHONPATH=/opt/robots-sim/contracts \
    PYTHONUNBUFFERED=1 \
    PACKAGES_DIR=/packages TRACE_DIR=/trace
WORKDIR /isaac-sim
ENTRYPOINT ["/isaac-sim/python.sh", "/opt/robots-sim/sim_app/bringup.py"]
