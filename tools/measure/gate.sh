#!/bin/bash
# Generic CPU-parallel SPRT gate vs the frozen 3252 pair (A). B = 3252 pair
# plus the given option overrides. Past gates ran only 2 workers (one per GPU
# group); the engine is CPU-only, so run GATE_WORKERS (default 16) pairs in
# parallel. More workers barely help: the engines are memory-bound.
#   gate.sh <name> <nodes|tMS> [--option-b K=V ...]
#   nodes: fixed nodes per move; tMS (e.g. t1000): byoyomi of MS ms per move.
#   MAX_PAIRS (default 400) caps the SPRT; SEED (default 1) picks the opening
#   sequence — use a fresh SEED for an INDEPENDENT batch to pool with an
#   existing gate (re-running the same seed replays the same games).
name=$1; limit=$2; shift 2
if [[ $limit == t* ]]; then budget="--byoyomi-ms ${limit#t}"; else budget="--nodes $limit"; fi
cd /workspace/JHBR5
export PYTHONPATH=build
BEST=/workspace/runs/selfplay/nets/best
/venv/main/bin/python tools/sprt_match.py \
  --engine-a build/jhbr5 --engine-b build/jhbr5 \
  --option-a ValueNet=$BEST/value.nn --option-a PolicyNet=$BEST/policy.nn \
  --option-b ValueNet=$BEST/value.nn --option-b PolicyNet=$BEST/policy.nn "$@" \
  --option Threads=4 --openings build-strength/openings-512.txt \
  $budget --elo0 0 --elo1 10 --round-pairs 48 --max-pairs ${MAX_PAIRS:-400} \
  --output /workspace/runs/diag/$name -- --gpu-devices none --workers ${GATE_WORKERS:-16} \
  > /workspace/runs/diag/$name.log 2>&1
echo "exit=$?" >> /workspace/runs/diag/$name.log
