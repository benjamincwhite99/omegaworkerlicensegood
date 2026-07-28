#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 2 ]]; then
  echo "usage: $0 VIDEO OUTPUT_DIR" >&2
  exit 2
fi
TARGET="${OMEGA_RUNTIME_TARGET:-/home/ben/omegaworkerlicensegood-runtime}"
CACHE="${OMEGA_MODEL_CACHE:-/home/ben/.cache/huggingface/hub}"
PROJECT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="${PROJECT}/runtime_guard:${PROJECT}/src"
exec "${TARGET}/venv/bin/python" -m omegaworker run \
  --video "$1" \
  --output-dir "$2" \
  --runtime-root "${TARGET}" \
  --model-cache "${CACHE}"
