# robots-sim/dataset: converter job from episode MCAP bags + ground-truth traces to LeRobot v3 datasets (design §5.8).
# CPU only (ECS on Fargate). Build context: the repository root.
FROM public.ecr.aws/docker/library/python:3.12-slim-bookworm

# ffmpeg: AV1 (libsvtav1, LeRobot's default codec) and H.264 encoders, ffprobe for the frame-count check
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*

COPY images/dataset/requirements.txt /opt/robots-sim/dataset/requirements.txt
RUN pip install --no-cache-dir -r /opt/robots-sim/dataset/requirements.txt

COPY contracts/robots_sim_contracts /opt/robots-sim/contracts/robots_sim_contracts
COPY images/dataset/robots_sim_dataset /opt/robots-sim/dataset/robots_sim_dataset

RUN useradd --create-home --uid 1000 converter
USER converter
ENV PYTHONPATH=/opt/robots-sim/contracts:/opt/robots-sim/dataset \
    PYTHONUNBUFFERED=1 \
    TMPDIR=/tmp
WORKDIR /opt/robots-sim/dataset
ENTRYPOINT ["python", "-m", "robots_sim_dataset.job"]
