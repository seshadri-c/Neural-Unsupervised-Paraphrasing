#!/usr/bin/env bash
# Download datasets from the HF hub and write leakage-filtered splits (CPU only).
set -euo pipefail; source "$(dirname "$0")/env.sh"
for d in msrp paws qqp; do $PY -m nup.data --dataset $d --root "$DATA"; done
for d in msrp paws; do :; done; $PY -m nup.audit_legacy --prepare --root "$DATA" --work "$WORK"
