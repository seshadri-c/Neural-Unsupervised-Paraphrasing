#!/usr/bin/env bash
# Evaluate a released checkpoint on the test set. usage: scripts/evaluate_checkpoint.sh DATASET SEED CKPT.pt SPM.model
set -euo pipefail; source "$(dirname "$0")/env.sh"
d="$1"; s="$2"; ck="$3"; spm="$4"
mkdir -p "$WORK/runs/${d}_s${s}" "$WORK/spm"; cp "$ck" "$WORK/runs/${d}_s${s}/best.pt"; cp "$spm" "$WORK/spm/${d}.model"
[ -f "$DATA/$d/test_pairs.jsonl" ] || python -m nup.data --dataset "$d" --root "$DATA"
python -m nup.evaluate_model --dataset "$d" --data_root "$DATA" --work "$WORK" --seed "$s" --out "results/reeval_${d}_s${s}.json"
