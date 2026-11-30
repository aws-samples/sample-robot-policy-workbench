# robots-sim/simvla: SimVLA (github.com/LUOyk1999/SimVLA, Apache-2.0, pinned commit) with robots-sim's LeRobot v3
# adapter (design §5.9, §5.10). One image, two uses:
#   SageMaker training job   ENTRYPOINT: robots_sim_simvla.sagemaker_train (fine-tune on a robots-sim dataset)
#   fleet policy-server task command: python3 -m robots_sim_simvla.serve (openpi WebSocket protocol, GPU)
# Built on the robots-sim/train image (the SageMaker PyTorch DLC with LeRobot's pins: torch 2.8 cu129,
# transformers 5.5.4, accelerate, av, timm, einops, scipy, pyarrow), so the CUDA stack is the one already in use.
# SimVLA attends with PyTorch SDPA: no flash-attn build. The SmolVLM-500M-Instruct backbone is baked in at a pinned
# revision; training and serving run offline.
ARG BASE_IMAGE
FROM ${BASE_IMAGE}

ARG SIMVLA_COMMIT=32700d0ad8991996e123e4b685abe370ce6e9aab
ARG SMOLVLM_REVISION=753c1752602b5e739af7a7fa6947a635051897a3
# SimVLA's model module imports its own HTTP server's libraries at load time (fastapi, uvicorn, json_numpy, cv2)
RUN pip install --no-cache-dir mmengine==0.10.7 fastapi==0.121.2 uvicorn==0.38.0 json-numpy==2.1.1 \
      opencv-python-headless==4.12.0.88 num2words==0.5.14 msgpack==1.1.0 tensorboard==2.20.0 \
 && python3 -c "import cv2, mmengine, fastapi, uvicorn, json_numpy, websockets, msgpack, av, timm, einops, scipy, tensorboard"
RUN git clone -q https://github.com/LUOyk1999/SimVLA /opt/simvla && git -C /opt/simvla checkout -q ${SIMVLA_COMMIT} \
 && test "$(git -C /opt/simvla rev-parse HEAD)" = "${SIMVLA_COMMIT}" && rm -rf /opt/simvla/.git /opt/simvla/evaluation/libero/LIBERO
RUN python3 -c "from huggingface_hub import snapshot_download; \
snapshot_download('HuggingFaceTB/SmolVLM-500M-Instruct', revision='${SMOLVLM_REVISION}', local_dir='/opt/models/SmolVLM-500M-Instruct')" \
 && du -sh /opt/models/SmolVLM-500M-Instruct
COPY images/control/robots_sim_control/openpi_wire.py /opt/robots-sim/robots_sim_simvla/openpi_wire.py
COPY images/simvla/robots_sim_simvla /opt/robots-sim/robots_sim_simvla
COPY contracts/robots_sim_contracts/solution_user_agent.py /opt/robots-sim/robots_sim_simvla/solution_user_agent.py
ENV PYTHONPATH=/opt/robots-sim:/opt/simvla SIMVLA_DIR=/opt/simvla SMOLVLM_PATH=/opt/models/SmolVLM-500M-Instruct \
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 TF_CPP_MIN_LOG_LEVEL=3
RUN python3 -c "import robots_sim_simvla.simvla_ext as e; print(e.joint_space(6))" \
 && python3 -m robots_sim_simvla.selftest
WORKDIR /opt/simvla
ENTRYPOINT ["python3", "-m", "robots_sim_simvla.sagemaker_train"]
