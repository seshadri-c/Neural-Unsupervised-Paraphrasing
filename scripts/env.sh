# Source me. WORK = big-file dir (data, pseudo pairs, tokenizers, runs); PY = venv python.
export REPO="${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
export WORK="${WORK:-$REPO/work}"
export PY="${PY:-python}"
export DATA="$WORK/data"
export HF_HOME="${HF_HOME:-$WORK/hf_cache}"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$REPO"
mkdir -p "$WORK" "$DATA" "$REPO/results"
