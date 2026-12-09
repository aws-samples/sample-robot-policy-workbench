# robots-sim/rl: Isaac Lab 3.0.0 on Isaac Sim 6.2.0 for RL training in SageMaker training jobs (design §5.11).
# Build context: the repository root. Two steps, run by the CodeBuild project robots-sim-rl-image (training_stack.py):
#   1. Isaac Lab's own docker/Dockerfile.base at a pinned commit is built as BASE_IMAGE (Isaac Sim image + the Isaac Lab
#      venv at /opt/isaaclab-venv, Isaac Lab at /workspace/isaaclab);
#   2. this file adds the SageMaker entry point on top.
# Building/running this image accepts the NVIDIA Omniverse License Agreement.
# checkov:skip=CKV_DOCKER_2: a SageMaker training container is a batch job; there is no health endpoint
# checkov:skip=CKV_DOCKER_3: the SageMaker training runtime mounts /opt/ml for root; the job writes there
ARG BASE_IMAGE=isaaclab-base:local
# A static ffmpeg (x264, SVT-AV1, freetype for drawtext) instead of Ubuntu's package: no apt in this image.
# archive.ubuntu.com answered CodeBuild at a few kB/s (a 75 MB install ran 20+ minutes) and the region's EC2 mirror
# answered 503; a build should not depend on either.
# FFMPEG_IMAGE: the build mirrors the pinned image into our ECR repository (Docker Hub rate-limits CodeBuild with 429)
ARG FFMPEG_IMAGE=mwader/static-ffmpeg:9.0.2-1@sha256:f5d100184884eb3e82b0eb14bb5ebf98da99826ac824989720297fb9ef21c822
FROM ${FFMPEG_IMAGE} AS ffmpeg
FROM ${BASE_IMAGE}

USER root
ENV ACCEPT_EULA=Y OMNI_KIT_ACCEPT_EULA=YES PRIVACY_CONSENT=N PYTHONUNBUFFERED=1 NVIDIA_DRIVER_CAPABILITIES=all \
    IMAGEIO_FFMPEG_EXE=/usr/local/bin/ffmpeg
# ffmpeg: the expert recorder writes LeRobot v3 datasets (AV1) with robots-sim's own writer
# (images/dataset/robots_sim_dataset); training clips and the progression reel with captions (design §5.11)
COPY --from=ffmpeg /ffmpeg /ffprobe /usr/local/bin/
# boto3: the job uploads its bundle itself (rl_job.py: upload_dir). pyarrow, pillow, mcap: the dataset writer. moviepy:
# Isaac Lab's "video" extra (<2), its video recorder. The reel's caption font: any TrueType font of the image (matplotlib's
# DejaVu Sans when present), linked to /opt/robots-sim/font.ttf; without one the reel has no captions
RUN uv pip install --python /opt/isaaclab-venv/bin/python "boto3>=1.35,<2" "pyarrow>=17" "pillow>=10" \
    "mcap==1.6.0" "mcap-ros2-support==0.6.0" "moviepy>=1.0.3,<2.0.0.dev0" \
 && mkdir -p /opt/robots-sim \
 && f=$( (find / -xdev -name DejaVuSans.ttf 2>/dev/null; find / -xdev -name '*.ttf' 2>/dev/null) | head -1) \
 && if [ -n "$f" ]; then ln -sf "$f" /opt/robots-sim/font.ttf; echo "caption font: $f"; else echo "no TrueType font"; fi \
 && ffmpeg -hide_banner -encoders | grep -E "libsvtav1|libx264" && ffmpeg -hide_banner -filters | grep -w drawtext
# robots-sim's own Isaac Lab tasks (design §5.11): registered through the isaaclab.tasks entry point
COPY images/rl/rl_envs /opt/robots-sim/rl_envs
RUN uv pip install --python /opt/isaaclab-venv/bin/python --no-deps -e /opt/robots-sim/rl_envs
# Fauna Robotics' fauna-lab (Apache-2.0) at a pinned commit: the Sprout humanoid's trainers (HIM PPO, FIM PPO), its deploy
# bundle exporter and validator, and its robot model (Git LFS files, checked against their pointers). Same Isaac Lab commit
# and rsl-rl-lib as this image, so only the packages Isaac Lab's venv lacks are installed, at fauna-lab's locked versions
# (as fauna-lab's own Dockerfile does). onnxruntime: contracts fauna_runtime.py scores the exported graph.
ARG FAUNA_LAB_COMMIT=c2457d89cd9d1e49202ee09243384074c3183354
ENV FAUNA_LAB_PATH=/opt/fauna-lab FAUNA_LAB_COMMIT=${FAUNA_LAB_COMMIT}
COPY images/rl/fetch_fauna_lab.py /tmp/fetch_fauna_lab.py
RUN set -o pipefail \
 && /opt/isaaclab-venv/bin/python /tmp/fetch_fauna_lab.py ${FAUNA_LAB_COMMIT} /opt/fauna-lab && rm /tmp/fetch_fauna_lab.py \
 && cd /opt/fauna-lab \
 && uv export --frozen --extra train --no-emit-project --no-emit-workspace --no-hashes \
      | /opt/isaaclab-venv/bin/python docker/locked_requirements.py > /tmp/locked.txt \
 && uv pip install --python /opt/isaaclab-venv/bin/python --no-deps -r /tmp/locked.txt \
 && uv pip install --python /opt/isaaclab-venv/bin/python --no-deps ./packages/sprout-motor-params . \
 && uv pip install --python /opt/isaaclab-venv/bin/python "onnxruntime>=1.18" \
 && rm /tmp/locked.txt \
 && test "$(stat -c %s assets/robots/sprout/robot_legs_only.usd)" -gt 100000 \
 && /opt/isaaclab-venv/bin/python -c "import fauna_lab.deploy, sprout_motor_params, onnxruntime, rsl_rl; print('fauna-lab ok')"
COPY images/rl/trainer/ /opt/ml/code/
# shared with the robots-sim API and the tests: the metrics parser (rsl_rl log -> [metrics] lines), the bundle writer and
# the robot-package values the tasks build robots from (rl_robot.py); on every Isaac Lab process's path (a .pth file),
# because the tasks import them inside Isaac Lab's own train.py and play.py
COPY contracts/robots_sim_contracts /opt/ml/code/robots_sim_contracts
COPY images/dataset/robots_sim_dataset /opt/ml/code/robots_sim_dataset
RUN chmod +x /opt/ml/code/*.sh \
 && /opt/isaaclab-venv/bin/python -c "import site; open(site.getsitepackages()[0] + '/robots_sim_code.pth', 'w').write('/opt/ml/code\nimport robots_sim_yaml_patch\n')" \
 && /opt/isaaclab-venv/bin/python -c "import robots_sim_contracts.rl_robot, moviepy.editor, yaml, robots_sim_yaml_patch; \
import numpy; print(yaml.dump({'a': numpy.arange(3)}))" \
 && /opt/isaaclab-venv/bin/python -c "import robots_sim_contracts.fauna_runtime, robots_sim_contracts.fauna_recipes"
WORKDIR /workspace/isaaclab
# SageMaker invokes `docker run <image> train`; the argument is ignored.
ENTRYPOINT ["/opt/ml/code/rl_entrypoint.sh"]
