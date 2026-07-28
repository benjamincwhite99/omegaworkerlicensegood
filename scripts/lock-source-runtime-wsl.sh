#!/usr/bin/env bash
set -euo pipefail

TARGET="${OMEGA_RUNTIME_TARGET:-/home/ben/omegaworkerlicensegood-runtime}"
PROJECT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="${PROJECT}/src"
"${TARGET}/venv/bin/python" "${PROJECT}/scripts/generate-source-runtime-lock.py" \
  --runtime-root "${TARGET}" \
  --output "${PROJECT}/licenses/source-runtime.lock.json"
