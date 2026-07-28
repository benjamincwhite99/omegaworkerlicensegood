#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 3 ]]; then
  echo "usage: $0 FRAMES_DIR MASKS_DIR OUTPUT_DIR" >&2
  exit 2
fi
TARGET="${OMEGA_RUNTIME_TARGET:-/home/ben/omegaworkerlicensegood-runtime}"
CACHE="${OMEGA_MODEL_CACHE:-/home/ben/.cache/huggingface/hub}"
PROJECT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CHECKPOINT="${CACHE}/models--facebook--map-anything-apache/snapshots/00f9c245bbcb60522d1ed7f9e9d88462c6e3f38a"
DINO_CHECKPOINT="${CACHE}/omegaworker-direct/7764ea0f912e53c92e82eb78a2a1631e92725fc8/dinov2_vitg14_pretrain.pth"
export PYTHONPATH="${PROJECT}/runtime_guard:${PROJECT}/src:${TARGET}/map-anything"
export OMEGA_NETWORK_DISABLED=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export OMEGA_STAGE_NAME=map-existing
exec "${TARGET}/venv/bin/python" "${PROJECT}/workers/mapanything_infer.py" \
  --frames-dir "$1" \
  --masks-dir "$2" \
  --output-dir "$3" \
  --mapanything-root "${TARGET}/map-anything" \
  --checkpoint-dir "${CHECKPOINT}" \
  --dinov2-source "${TARGET}/dinov2" \
  --dinov2-checkpoint "${DINO_CHECKPOINT}"
