"""The RL image build points Isaac Lab's Dockerfile.base at the in-region Ubuntu mirror (images/rl/apt_regional_mirror.py)."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

_spec = importlib.util.spec_from_file_location(
    "apt_regional_mirror", Path(__file__).resolve().parents[1] / "images/rl/apt_regional_mirror.py")
mirror = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mirror)

# the shape of Isaac Lab v3.0.0's docker/Dockerfile.base: a shell-less stage first, USER root before apt
BASE = """ARG ISAACSIM_BASE_IMAGE_ARG
FROM ghcr.io/astral-sh/uv:0.12.9 AS uv

FROM ${ISAACSIM_BASE_IMAGE_ARG}:6.2.0 AS base
SHELL ["/bin/bash", "-c"]
USER root

RUN apt-get update && \\
    apt-get install -y --no-install-recommends \\
    cmake
"""


def test_the_mirror_run_goes_just_before_the_first_apt_run_and_only_once():
    out = mirror.patch(BASE, "eu-west-2")
    lines = out.splitlines()
    i = lines.index(mirror.MARK)
    assert lines[i - 2] == "USER root" and lines[i + 2].startswith("RUN apt-get update")
    assert "http://eu-west-2.ec2.archive.ubuntu.com" in lines[i + 1] and "security.ubuntu.com" in lines[i + 1]
    assert mirror.patch(out, "eu-west-2") == out                       # a second patch changes nothing


def test_a_dockerfile_without_apt_is_left_alone_and_a_bad_region_is_refused():
    assert mirror.patch("FROM x\nRUN true\n", "eu-west-2") == "FROM x\nRUN true\n"
    with pytest.raises(ValueError):
        mirror.patch(BASE, "eu-west-2; rm -rf /")
