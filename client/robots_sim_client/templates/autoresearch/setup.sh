#!/usr/bin/env bash
# One-time set-up of the machine that runs the experiments (an autoresearch worker): the rs client and the laptop tier.
# ROBOTS_SIM_CLIENT is where to install rs from (a path to robots-sim's client/ folder or a git URL with
# "#subdirectory=client"); the worker also needs AWS credentials for the account robots-sim is deployed in.
set -euo pipefail
pip install --quiet "${ROBOTS_SIM_CLIENT:?set ROBOTS_SIM_CLIENT to robots-sim's client folder or git URL}" \
  strands-robots==0.6.0 mujoco==4.0.1
rs --help > /dev/null && echo "rs installed"
