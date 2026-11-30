# robots-sim/train: the LeRobot 0.6.1 training image for SageMaker training jobs (design §5.10). Build context: the
# repository root. The trainer is vendored from aws-samples/sample-lerobot-policy-finetuning-on-sagemaker (MIT-0;
# images/train/README.md lists the robots-sim changes).
# Base: SageMaker PyTorch DLC, torch 2.8.0+cu129 / Python 3.12, pinned by digest (the tag is informational only):
#   pytorch-training:2.8.0-gpu-py312-cu129-ubuntu22.04-sagemaker. The DLC registry region follows the build region
#   (DLC_REGION); the build checks first that the digest is published there.
# checkov:skip=CKV_DOCKER_2: a SageMaker training container is a batch job, not a service; there is no health endpoint
# checkov:skip=CKV_DOCKER_3: the SageMaker training runtime starts the container as root and mounts /opt/ml for it
ARG DLC_REGION=eu-west-2
FROM 763104351884.dkr.ecr.${DLC_REGION}.amazonaws.com/pytorch-training@sha256:2d26d620845e569b448904e9a6f82daf2513d6900a77825ad7db170ba28760e9

# ffmpeg: the optional in-job downscale and PyAV's runtime libraries
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/ml/code
# constraints.txt: the pins pip must not move; requirements.lock: the full freeze of the validated build. The build
# fails if pip resolves anything else (LOCK_MODE=enforce). torchcodec is resolved, then removed (PyAV decodes).
COPY images/train/trainer/sagemaker/constraints.txt images/train/trainer/sagemaker/requirements.lock /opt/ml/code/
ARG LOCK_MODE=enforce
RUN set -e; \
    if [ "$LOCK_MODE" = "enforce" ]; then C="-c /opt/ml/code/constraints.txt -c /opt/ml/code/requirements.lock"; \
    else C="-c /opt/ml/code/constraints.txt"; fi; \
    pip install --no-cache-dir $C "lerobot[training,diffusion,smolvla,pi,xvla,peft]==0.6.1" pyarrow "dm-tree>=0.1.8,<1.0.0" "timm>=1.0.0,<1.1.0"; \
    pip freeze --all | grep -Ev '^(-e |#)|( @ )' > /opt/ml/code/requirements.lock.built; \
    if [ "$LOCK_MODE" = "enforce" ]; then \
      grep -v '^#' /opt/ml/code/requirements.lock > /tmp/lock.expected; \
      diff -u /tmp/lock.expected /opt/ml/code/requirements.lock.built \
        || { echo "FATAL: pip freeze differs from requirements.lock (diff above); rebuild with LOCK_MODE=generate"; exit 1; }; \
    fi; \
    pip uninstall -y torchcodec; \
    pip check || echo "NOTE: pip check reported conflicts inherited from the DLC base (listed above)"
COPY images/train/trainer/sagemaker/image_asserts.py /opt/ml/code/image_asserts.py
RUN python /opt/ml/code/image_asserts.py
ENV VIDEO_BACKEND=pyav

# ACT builds its ResNet18 backbone from torchvision's ImageNet weights: staged here so no job reaches out for them
ENV TORCH_HOME=/opt/ml/code/torchcache
RUN mkdir -p ${TORCH_HOME}/hub/checkpoints \
    && curl -fL --retry 3 -o ${TORCH_HOME}/hub/checkpoints/resnet18-f37072fd.pth https://download.pytorch.org/models/resnet18-f37072fd.pth \
    && echo "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec  ${TORCH_HOME}/hub/checkpoints/resnet18-f37072fd.pth" \
       | sha256sum -c -  # pragma: allowlist secret

COPY images/train/trainer/*.py images/train/trainer/*.sh /opt/ml/code/
# the log parser metrics_tap.py uses (shared with the robots-sim API: one definition of a metrics point)
COPY contracts/robots_sim_contracts/training_metrics.py /opt/ml/code/training_metrics.py
COPY contracts/robots_sim_contracts/solution_user_agent.py /opt/ml/code/solution_user_agent.py
COPY images/train/trainer/policies/ /opt/ml/code/policies/
COPY images/train/trainer/sagemaker/train_entrypoint.sh /opt/ml/code/train_entrypoint.sh
RUN chmod +x /opt/ml/code/*.sh

ENV PYTHONUNBUFFERED=1 TQDM_DISABLE=1
# SageMaker invokes `docker run <image> train`; the argument is ignored. The hub staging job overrides the entrypoint.
ENTRYPOINT ["/opt/ml/code/train_entrypoint.sh"]
