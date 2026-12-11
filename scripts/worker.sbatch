#!/usr/bin/env bash
# Template for one GPU worker on a cluster with node-local scratch. Edit HUB (host with the canonical work dir) and ROOT
# (same absolute path on hub and nodes, containing venv/, repo/, work/). Submit one job per GPU:
#   sbatch -t 20:00:00 --gres=gpu:1 -c 4 --mem=16G -o /dev/null scripts/worker.sbatch $ROOT/work/tasks.tsv
# The job log is streamed to $ROOT/logs/worker_<jobid>.log on the hub.
set -u
HUB=HUB_HOST
ROOT=/path/to/root
exec > >(ssh $HUB "mkdir -p $ROOT/logs; cat >> $ROOT/logs/worker_${SLURM_JOB_ID}.log") 2>&1
mkdir -p $ROOT/repo/scripts $ROOT/work
rsync -a $HUB:$ROOT/repo/scripts/worker.py $ROOT/repo/scripts/worker.py
python3 $ROOT/repo/scripts/worker.py $HUB $ROOT "$1"
