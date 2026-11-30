#!/usr/bin/env bash
# SageMaker entry point: run the job driver with the Isaac Lab venv's Python (the driver only starts subprocesses).
set -uo pipefail
exec /opt/isaaclab-venv/bin/python /opt/ml/code/rl_job.py
