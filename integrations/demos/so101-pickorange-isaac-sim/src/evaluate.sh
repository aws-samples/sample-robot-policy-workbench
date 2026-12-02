#!/usr/bin/env bash
# READ-ONLY. Score candidate.yaml against the baseline on robots-sim (rs experiment run): mixes and trains first when
# candidate.yaml has a training block, then runs the candidate (the baseline's score is kept after the first time) on
# the same seeded episodes in Isaac Sim and writes metrics.json here.
#
# A command of the researcher's shell is ended at BASH_MAX_TIMEOUT_MS (a deployment setting; the robots-sim extension
# sets 4 h). The training (1-3 h) and the evaluation (1-2 h on Isaac Sim) each wait at most half of that limit minus a
# margin; if one is not finished by then this exits with 76 (not finished): run it again, nothing is repeated or paid
# twice. Other exit codes: 0 scored, 1 the candidate failed (no score), 2 the project is wrong, 3 a budget would be
# exceeded, 75 an infrastructure failure after retries (not a score: run again later).
set -uo pipefail
cd "$(dirname "$0")"
limit_min=$(( ${BASH_MAX_TIMEOUT_MS:-1800000} / 60000 ))
wait_min=$(( (limit_min - 10) / 2 ))
(( wait_min < 5 )) && wait_min=5
rs experiment run . --out metrics.json --poll 60 --train-wait "$wait_min" --eval-wait "$wait_min"
