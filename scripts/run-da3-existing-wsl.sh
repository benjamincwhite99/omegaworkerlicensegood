#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 2 ]]; then
  echo "usage: $0 VGGT_ENVELOPE OUTPUT_DIR" >&2
  exit 2
fi
TARGET="${OMEGA_RUNTIME_TARGET:-/home/ben/omegaworkerlicensegood-runtime}"
CACHE="${OMEGA_MODEL_CACHE:-/home/ben/.cache/huggingface/hub}"
PROJECT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CHECKPOINT="${CACHE}/models--depth-anything--DA3-BASE/snapshots/f4a6c9b3c95e41c82048423d3493a81ec3fa810e"
export PYTHONPATH="${PROJECT}/runtime_guard:${PROJECT}/src:${TARGET}/depth-anything-3/src"
export OMEGA_NETWORK_DISABLED=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export OMEGA_STAGE_NAME=da3-existing
exec "${TARGET}/venv/bin/python" "${PROJECT}/workers/da3_infer_vggt.py" \
  --envelope "$1" \
  --output-dir "$2" \
  --checkpoint-dir "${CHECKPOINT}"
