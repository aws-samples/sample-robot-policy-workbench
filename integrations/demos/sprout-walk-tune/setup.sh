#!/usr/bin/env bash
# One-time set-up on the researcher (local mode): nothing to install. The robots-sim domain extension installs its
# client (rs) and signs it in as this project's own robots-sim user; this checks it works.
set -euo pipefail
command -v rs >/dev/null || { echo "rs not found: is the robots-sim domain extension enabled for this project?"; exit 1; }
rs get /v1/me
