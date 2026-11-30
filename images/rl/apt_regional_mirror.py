#!/usr/bin/env python3
"""Point a Dockerfile's Ubuntu apt sources at the in-region EC2 mirror.

Inserts, just before the RUN instruction that first calls apt-get, a RUN that rewrites archive.ubuntu.com and security.ubuntu.com to
http://<region>.ec2.archive.ubuntu.com (which also serves the -security pocket) in /etc/apt/sources.list and
/etc/apt/sources.list.d/*.sources. Used on Isaac Lab's upstream docker/Dockerfile.base in the RL image build: the main
Ubuntu mirrors are slower from CodeBuild and were unreachable for a while (connection timeouts on port 80).

    apt_regional_mirror.py <Dockerfile> <region>
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

MARK = "# robots-sim: in-region apt mirror"


def patch(text: str, region: str) -> str:
    if MARK in text:
        return text
    if not re.fullmatch(r"[a-z]{2}(-[a-z]+)+-\d", region):
        raise ValueError(f"not an AWS region: {region!r}")
    mirror = f"http://{region}.ec2.archive.ubuntu.com"
    run = (f"{MARK}\nRUN for f in /etc/apt/sources.list /etc/apt/sources.list.d/*.sources; do "
           f"[ -f \"$f\" ] && sed -i -e 's|http://archive.ubuntu.com|{mirror}|g' "
           f"-e 's|http://security.ubuntu.com|{mirror}|g' \"$f\"; done; true")
    lines = text.splitlines()
    apt = next((i for i, line in enumerate(lines) if "apt-get" in line), None)
    if apt is None:
        return text                                   # nothing installs from apt
    # just before the RUN instruction that first calls apt-get: in its stage (not an earlier, shell-less one) and
    # after the USER that lets it write /etc/apt
    starts = [i for i in range(apt + 1) if lines[i].lstrip().upper().startswith("RUN ")]
    if not starts:
        raise ValueError("apt-get outside a RUN instruction")
    i = starts[-1]
    return "\n".join(lines[:i] + [run] + lines[i:]) + "\n"


def main() -> int:
    path, region = Path(sys.argv[1]), sys.argv[2]
    path.write_text(patch(path.read_text(), region))
    print(f"{path}: apt sources -> {region}.ec2.archive.ubuntu.com")
    return 0


if __name__ == "__main__":
    sys.exit(main())
