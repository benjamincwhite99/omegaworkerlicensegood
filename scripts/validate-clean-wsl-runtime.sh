#!/usr/bin/env bash
set -euo pipefail

TARGET="${OMEGA_RUNTIME_TARGET:-/home/ben/omegaworkerlicensegood-runtime}"
PROJECT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
case "${TARGET}" in
  /home/ben/omegaworkerlicensegood-runtime*) ;;
  *) echo "refusing target outside approved runtime prefix: ${TARGET}" >&2; exit 2 ;;
esac

"${TARGET}/venv/bin/python" -m pip freeze > "${TARGET}/python-freeze.txt"
if grep -i -E '^(nvdiffrast|dreamsim|dust3r|mast3r|pi3x?|pycolmap)==' "${TARGET}/python-freeze.txt"; then
  echo "forbidden distribution installed" >&2
  exit 4
fi

export PYTHONPATH="${PROJECT}/runtime_guard:${PROJECT}/src:${TARGET}/reconviagen:${TARGET}/reconviagen/wheels/vggt:${TARGET}/map-anything:${TARGET}/depth-anything-3/src"
export OMEGA_NETWORK_DISABLED=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export ATTN_BACKEND=sdpa
"${TARGET}/venv/bin/python" - <<'PY'
import json
import os
from pathlib import Path
import sys

import cv2
import depth_anything_3
import mapanything
import open3d
import spconv
import torch
import trellis.pipelines

forbidden = {"nvdiffrast", "dust3r", "mast3r", "dsine", "dreamsim", "pi3", "pi3x", "pycolmap"}
loaded = sorted(name for name in sys.modules if name.split(".", 1)[0].lower() in forbidden)
if loaded:
    raise RuntimeError(f"forbidden modules loaded: {loaded}")
trace = {
    "schema_version": 1,
    "kind": "clean-gpu-import-smoke-trace",
    "torch": torch.__version__,
    "cuda_available": torch.cuda.is_available(),
    "forbidden_loaded": loaded,
    "module_count": len(sys.modules),
}
project = Path(os.environ["PYTHONPATH"].split(":")[1]).parent
(project / "licenses" / "import-smoke-trace.json").write_text(json.dumps(trace, indent=2) + "\n")

print(f"torch={torch.__version__} cuda={torch.cuda.is_available()}")
print(f"opencv={cv2.__version__}")
print("core-imports-ok")
PY
"${TARGET}/venv/bin/python" -m omegaworker audit-licenses \
  --runtime-root "${TARGET}" \
  --sbom "${PROJECT}/licenses/sbom.cdx.json"
"${TARGET}/venv/bin/python" -m omegaworker --help >/dev/null
