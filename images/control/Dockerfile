# robots-sim/control: what runs on a robot's companion computer. ROS 2 Jazzy, Nav2, robot_state_publisher, the
# control stacks (scripted Nav2 baseline, Strands agent on Bedrock, SmolVLA on the GPU), recording (MP4 via ffmpeg,
# MCAP via rosbag2), the control side of the plane-1 bridge (zenoh-bridge-ros2dds, design §3.8). No Isaac Sim, no
# ground-truth code. Robot specifics: the run's packages, fetched from S3 at start (or mounted at PACKAGES_DIR).
# Shares nothing with the simulation side but the bridge's Zenoh link and the runner's HTTP calls.
# Build context: the repository root. Two images (design §3.8, control host families):
#   robots-sim/control         default target (gpu): everything, PyTorch + LeRobot + the SmolVLM2 backbone (≈8.6 GB)
#   robots-sim/control-cpu     --target cpu: no VLA environment (runtime: vla stacks are refused), for Fargate
#   robots-sim/control-mujoco  --target mujoco: the MuJoCo engine (ENGINE=mujoco, Fargate): CPU PyTorch + LeRobot with
#                              strands-robots and MuJoCo in one environment, OSMesa for rendering without a GPU

# ---- builder: the KVS WebRTC GStreamer element (live view), on the same base as the runtime stages
FROM public.ecr.aws/docker/library/ros:jazzy-ros-base-noble AS kvs
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
      build-essential cmake git m4 pkg-config ca-certificates libssl-dev libcurl4-openssl-dev \
      libgstreamer1.0-dev libgstreamer-plugins-base1.0-dev gstreamer1.0-tools \
    && rm -rf /var/lib/apt/lists/*
COPY images/control/kvs/build_kvsplugin.sh /tmp/build_kvsplugin.sh
RUN bash /tmp/build_kvsplugin.sh > /tmp/kvs_build.log 2>&1 || { tail -n 80 /tmp/kvs_build.log; exit 1; }; tail -n 5 /tmp/kvs_build.log

# ---- base: everything but the VLA environment and the code
FROM public.ecr.aws/docker/library/ros:jazzy-ros-base-noble AS base

# heavy, rarely-changing layers first
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
      ros-jazzy-navigation2 ros-jazzy-nav2-bringup ros-jazzy-nav2-simple-commander ros-jazzy-robot-state-publisher \
      ros-jazzy-rmw-cyclonedds-cpp ros-jazzy-rosbag2-storage-mcap ffmpeg python3-venv python3-yaml python3-numpy curl \
    && rm -rf /var/lib/apt/lists/*
# live view: GStreamer (jpegdec, x264enc, h264parse, opusenc) + PyGObject for the KVS WebRTC publisher
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
      gstreamer1.0-tools gstreamer1.0-plugins-base gstreamer1.0-plugins-good gstreamer1.0-plugins-bad \
      gstreamer1.0-plugins-ugly python3-gi gir1.2-gstreamer-1.0 libcurl4t64 \
    && rm -rf /var/lib/apt/lists/*
COPY --from=kvs /opt/kvs /opt/kvs
# the agent's Python deps in a venv that still sees the ROS system packages (rclpy, nav2_simple_commander); MuJoCo for
# the GPU-free practice world (kinematic_robot --world mujoco); msgpack and websockets for the policy-server stack
RUN python3 -m venv --system-site-packages /opt/venv \
    && /opt/venv/bin/pip install --no-cache-dir strands-agents==1.64.0 strands-robots==0.6.0 boto3==1.40.0 mujoco==4.0.1 \
       msgpack==1.1.0 websockets==15.0.1
# the policy runtime (controller.yaml runtime: policy): strands-robots 0.6 (Robot.run, Policy) for the arm policy runner,
# without the agent's packages; msgpack and websockets for a model behind a policy server
RUN python3 -m venv --system-site-packages /opt/policy \
    && /opt/policy/bin/pip install --no-cache-dir strands-robots==0.6.0 boto3==1.40.0 msgpack==1.1.0 websockets==15.0.1
ARG TARGETARCH
COPY images/common/install_zenoh_bridge.sh /tmp/install_zenoh_bridge.sh
RUN bash /tmp/install_zenoh_bridge.sh "${TARGETARCH:-amd64}" && rm /tmp/install_zenoh_bridge.sh
RUN useradd --create-home --uid 1000 robot || true
RUN mkdir -p /var/lib/robots-sim/packages /var/lib/robots-sim/artifacts && chown -R 1000:1000 /var/lib/robots-sim

# PACKAGES_DIR / ARTIFACTS_DIR: this container's own disk (the run's packages are fetched into it at start)
ENV RMW_IMPLEMENTATION=rmw_cyclonedds_cpp \
    CYCLONEDDS_URI=file:///etc/robots-sim/cyclonedds-loopback.xml \
    PYTHONPATH=/opt/robots-sim/contracts:/opt/robots-sim/control \
    PYTHONUNBUFFERED=1 ROS_DISTRO=jazzy \
    PACKAGES_DIR=/var/lib/robots-sim/packages ARTIFACTS_DIR=/var/lib/robots-sim/artifacts \
    CONTROLLER_PYTHON=/opt/venv/bin/python POLICY_PYTHON=/opt/policy/bin/python VLA_PYTHON=/opt/vla/bin/python
WORKDIR /opt/robots-sim/control
HEALTHCHECK NONE
ENTRYPOINT ["/bin/bash", "/opt/robots-sim/control/entrypoint.sh"]

# ---- cpu: robots-sim/control-cpu (Fargate)
FROM base AS cpu
COPY images/common/cyclonedds-loopback.xml /etc/robots-sim/cyclonedds-loopback.xml
COPY contracts/robots_sim_contracts /opt/robots-sim/contracts/robots_sim_contracts
COPY images/control/config /opt/robots-sim/control/config
COPY images/control/robots_sim_control /opt/robots-sim/control/robots_sim_control
COPY images/control/entrypoint.sh /opt/robots-sim/control/entrypoint.sh
USER 1000

# ---- mujoco: robots-sim/control-mujoco (the MuJoCo engine of a run, design §5.13; Fargate, no GPU)
# One environment for the episode loop and the model: strands-robots + MuJoCo (the world), PyTorch CPU wheels + LeRobot
# with the gpu target's pins (a model infers here as it does on the GPU host, on the CPU), the SmolVLM2 backbone at its
# pinned revision. OSMesa renders the robot's cameras without a GPU (MUJOCO_GL=osmesa).
FROM base AS mujoco
USER root
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
      libosmesa6 libgl1 \
    && rm -rf /var/lib/apt/lists/*
RUN python3 -m venv --system-site-packages /opt/vla \
    && /opt/vla/bin/pip install --no-cache-dir torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cpu \
    && /opt/vla/bin/pip install --no-cache-dir "lerobot[smolvla]==0.6.1" transformers==5.5.4 huggingface_hub==1.26.0 \
       accelerate==1.14.0 num2words==0.5.14 safetensors==0.8.0 diffusers==0.39.0 msgpack==1.1.0 websockets==15.0.1 \
       strands-robots==0.6.0 mujoco==4.0.1 boto3==1.40.0
COPY images/control/fetch_models.py /tmp/fetch_models.py
RUN HF_HOME=/opt/models/hf /opt/vla/bin/python /tmp/fetch_models.py && chmod -R a+rX /opt/models
# PyAV: the rollout video of every episode (mujoco_record.VideoTap)
RUN /opt/vla/bin/pip install --no-cache-dir av==15.1.0
ENV HF_HOME=/opt/models/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 \
    MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa
COPY images/common/cyclonedds-loopback.xml /etc/robots-sim/cyclonedds-loopback.xml
COPY contracts/robots_sim_contracts /opt/robots-sim/contracts/robots_sim_contracts
COPY images/control/config /opt/robots-sim/control/config
COPY images/control/robots_sim_control /opt/robots-sim/control/robots_sim_control
COPY images/control/entrypoint.sh /opt/robots-sim/control/entrypoint.sh
USER 1000
# the arm's MJCF (strands-robots' registry model, cloned into the robot user's cache), so a run does not fetch it
RUN /opt/vla/bin/python -c "from strands_robots.description import Description; print(Description.load('so101').model_path)"

# ---- gpu (default): robots-sim/control
FROM base AS gpu
# VLA control stacks (controller.yaml runtime: vla): PyTorch (CUDA 12.6 wheels; the T4's sm_75 is supported) and
# LeRobot in their own venv, so their pins never meet the agent's; the model weights at pinned revisions. diffusers
# (the trainer's pin) for Diffusion Policy checkpoints.
# LeRobot 0.6.1 = the trainer's (images/train, design §5.10), so a model trained here loads with the version it was
# trained with; transformers / huggingface_hub / accelerate as in the trainer's requirements.lock. Verified offline:
# the four reference models load and infer with it (their chunks within 0.4 motor units of LeRobot 0.4.4's).
RUN python3 -m venv --system-site-packages /opt/vla \
    && /opt/vla/bin/pip install --no-cache-dir torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu126 \
    && /opt/vla/bin/pip install --no-cache-dir "lerobot[smolvla]==0.6.1" transformers==5.5.4 huggingface_hub==1.26.0 \
       accelerate==1.14.0 num2words==0.5.14 safetensors==0.8.0 diffusers==0.39.0 msgpack==1.1.0 websockets==15.0.1 \
       strands-robots==0.6.0 boto3==1.40.0
COPY images/control/fetch_models.py /tmp/fetch_models.py
RUN HF_HOME=/opt/models/hf /opt/vla/bin/python /tmp/fetch_models.py && chmod -R a+rX /opt/models
# the MuJoCo engine on a GPU host (robots-sim-mujoco-gpu): MuJoCo in the VLA environment; the cameras render on the GPU
# with EGL (libglvnd; the NVIDIA runtime adds the driver's EGL with the graphics capability), OSMesa as the fallback
# (after the heavy layers, so they stay cached)
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends libosmesa6 libgl1 libegl1 \
    && rm -rf /var/lib/apt/lists/* && /opt/vla/bin/pip install --no-cache-dir mujoco==4.0.1 av==15.1.0
ENV HF_HOME=/opt/models/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
COPY images/common/cyclonedds-loopback.xml /etc/robots-sim/cyclonedds-loopback.xml
COPY contracts/robots_sim_contracts /opt/robots-sim/contracts/robots_sim_contracts
COPY images/control/config /opt/robots-sim/control/config
COPY images/control/robots_sim_control /opt/robots-sim/control/robots_sim_control
COPY images/control/entrypoint.sh /opt/robots-sim/control/entrypoint.sh
USER 1000
# the arm's MJCF (strands-robots' registry model, cloned into the robot user's cache), so a run does not fetch it
RUN /opt/vla/bin/python -c "from strands_robots.description import Description; print(Description.load('so101').model_path)"
