#!/usr/bin/env bash
# Single-GPU, sequential reproduction: runs exactly the commands the cluster workers ran (scripts/make_tasks.py),
# in dependency-safe order. Expect roughly 1.5 GPU-days on one RTX 2080 Ti. (The published numbers were produced by
# 4 parallel workers via scripts/worker.py; this sequential runner uses the same commands but was not run end-to-end.)
# usage: bash scripts/run_all.sh [WORK_DIR]
set -euo pipefail
export WORK="${1:-$PWD/work}"
source "$(dirname "$0")/env.sh"
bash scripts/prepare_data.sh
python scripts/make_tasks.py "$WORK/tasks.tsv"
while IFS=$'\t' read -r name deps cmd; do
  echo "=== $name"; bash -c "$cmd"
done < "$WORK/tasks.tsv"
python scripts/aggregate.py results
