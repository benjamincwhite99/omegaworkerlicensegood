#!/usr/bin/env bash
set -euo pipefail

TARGET="${OMEGA_RUNTIME_TARGET:-/home/ben/omegaworkerlicensegood-runtime}"
CACHE="${OMEGA_MODEL_CACHE:-/home/ben/.cache/huggingface/hub}"
PROJECT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="${PROJECT}/runtime_guard:${PROJECT}/src"
export OMEGA_NETWORK_DISABLED=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
"${TARGET}/venv/bin/python" -m omegaworker fetch-models \
  --cache-dir "${CACHE}" \
  --offline \
  --lock
