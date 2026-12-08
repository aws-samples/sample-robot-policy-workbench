#!/usr/bin/env bash
# READ-ONLY. Score candidate.yaml against the baseline model on robots-sim (rs experiment run): trains the candidate's block
# (reusing an identical one that already succeeded), reads the evaluation of its training job and the baseline's, and writes
# metrics.json here. A command of the researcher's shell is ended at BASH_MAX_TIMEOUT_MS (the robots-sim extension sets
# 4 h): a training waits at most half of it minus a margin, then this exits with 76 (not finished): run it again, nothing is
# repeated or paid twice. Other exit codes: 0 scored, 1 the candidate failed (no score), 2 the project is wrong, 3 the
# budget is spent, 75 an infrastructure failure after retries (not a score: run again later).
set -uo pipefail
cd "$(dirname "$0")"
limit_min=$(( ${BASH_MAX_TIMEOUT_MS:-1800000} / 60000 ))
wait_min=$(( (limit_min - 10) / 2 ))
(( wait_min < 5 )) && wait_min=5
rs experiment run . --out metrics.json --poll 60 --train-wait "$wait_min" --eval-wait "$wait_min"
