#!/usr/bin/env bash
set -euo pipefail

TARGET="${OMEGA_RUNTIME_TARGET:-/home/ben/omegaworkerlicensegood-runtime}"
PROJECT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
case "${TARGET}" in
  /home/ben/omegaworkerlicensegood-runtime*) ;;
  *) echo "refusing target outside /home/ben/omegaworkerlicensegood-runtime*: ${TARGET}" >&2; exit 2 ;;
esac
[[ -d "${TARGET}/reconviagen" ]]
[[ -d "${TARGET}/map-anything" ]]
[[ -d "${TARGET}/dinov2" ]]
[[ "$(git -C "${TARGET}/depth-anything-3" rev-parse HEAD)" == "3d835ec1a5802d64a8b8b15f817a1ab54809bfe4" ]]
if [[ -e "${TARGET}/venv" ]]; then
  echo "refusing to overwrite existing clean virtual environment" >&2
  exit 2
fi

python3 -m venv "${TARGET}/venv"
"${TARGET}/venv/bin/python" -m pip install --upgrade pip==26.1.1 setuptools==80.9.0 wheel==0.45.1
"${TARGET}/venv/bin/python" -m pip install --extra-index-url https://download.pytorch.org/whl/cu132 \
  torch==2.12.1+cu132 torchvision==0.27.1+cu132
"${TARGET}/venv/bin/python" -m pip install -r "${PROJECT}/requirements/runtime-direct.lock.txt"
# MapAnything imports UniCeption's inference primitives. Install the exact wheel
# without its broad optional dependency set (xformers, download clients, and
# training/visualization tools are neither needed nor approved here).
"${TARGET}/venv/bin/python" -m pip install --no-deps \
  uniception==0.1.7 jaxtyping==0.3.11 wadler-lindig==0.1.7
# DA3 is executed directly from its immutable, sanitized source checkout. Keeping
# it out of site-packages also prevents build tooling from resolving undeclared
# dependencies at install time.
PYTHONPATH="${TARGET}/depth-anything-3/src" \
  "${TARGET}/venv/bin/python" -c 'import depth_anything_3'
"${TARGET}/venv/bin/python" -m pip freeze > "${TARGET}/python-freeze.txt"
if grep -i -E '^(nvdiffrast|dreamsim|dust3r|mast3r|pi3x?|pycolmap)==' "${TARGET}/python-freeze.txt"; then
  echo "forbidden distribution installed" >&2
  exit 4
fi
echo "clean runtime ready at ${TARGET}"
