#!/usr/bin/env bash
set -euo pipefail

TARGET="${OMEGA_RUNTIME_TARGET:-/home/ben/omegaworkerlicensegood-runtime}"
RECON_SOURCE="${OMEGA_RECON_SOURCE:-/home/ben/reconviagen}"
MAP_SOURCE="${OMEGA_MAP_SOURCE:-/home/ben/map-anything}"
DINO_SOURCE="${OMEGA_DINO_SOURCE:-/home/ben/dinov2-license-source}"
PROJECT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PREPARE_ONLY=0
if [[ "${1:-}" == "--prepare-only" ]]; then
  PREPARE_ONLY=1
fi

case "${TARGET}" in
  /home/ben/omegaworkerlicensegood-runtime*) ;;
  *) echo "refusing target outside /home/ben/omegaworkerlicensegood-runtime*: ${TARGET}" >&2; exit 2 ;;
esac
if [[ -e "${TARGET}" ]]; then
  echo "refusing to overwrite existing runtime: ${TARGET}" >&2
  exit 2
fi
[[ "$(git -C "${RECON_SOURCE}" rev-parse HEAD)" == "f6720923260927333e22761fa722144d214733d9" ]]
[[ "$(git -C "${MAP_SOURCE}" rev-parse HEAD)" == "c845b8f4f6cde0c20aecd87573656c3f69f5b2b0" ]]

mkdir -p "${TARGET}/reconviagen" "${TARGET}/map-anything" "${TARGET}/dinov2" \
  "${TARGET}/LICENSES"
git -C "${RECON_SOURCE}" archive f6720923260927333e22761fa722144d214733d9 \
  LICENSE trellis wheels/vggt | tar -x -C "${TARGET}/reconviagen"
cp "${PROJECT}/licenses/upstream/RECONVIAGEN-MIT.txt" \
  "${PROJECT}/licenses/upstream/TRELLIS-MIT.txt" \
  "${PROJECT}/licenses/upstream/APACHE-2.0.txt" \
  "${PROJECT}/licenses/upstream/FLEXICUBES-NOTICE.txt" \
  "${TARGET}/LICENSES/"
rm -rf "${TARGET}/reconviagen/trellis/renderers"
rm -f "${TARGET}/reconviagen/trellis/utils/postprocessing_utils.py"
git -C "${TARGET}/reconviagen" init -q
git -C "${TARGET}/reconviagen" apply "${PROJECT}/patches/reconviagen-commercial-direct.patch"
git -C "${TARGET}/reconviagen" apply "${PROJECT}/patches/reconviagen-remove-renderer-init.patch"
git -C "${TARGET}/reconviagen" apply "${PROJECT}/patches/reconviagen-birefnet-dtype.patch"
cp "${PROJECT}/runtime_overrides/trellis_sdpa_fallback.py" \
  "${TARGET}/reconviagen/trellis/modules/sparse/attention/sdpa_fallback.py"
git -C "${TARGET}/reconviagen" apply "${PROJECT}/patches/trellis-torch-sdpa.patch"

git -C "${MAP_SOURCE}" archive c845b8f4f6cde0c20aecd87573656c3f69f5b2b0 mapanything LICENSE | tar -x -C "${TARGET}/map-anything"
rm -rf "${TARGET}/map-anything/mapanything/models/external"
rm -f "${TARGET}/map-anything/mapanything/utils/colmap_export.py"

[[ "$(git -C "${DINO_SOURCE}" rev-parse HEAD)" == "7764ea0f912e53c92e82eb78a2a1631e92725fc8" ]]
git -C "${DINO_SOURCE}" archive 7764ea0f912e53c92e82eb78a2a1631e92725fc8 \
  hubconf.py LICENSE MODEL_CARD.md dinov2 | tar -x -C "${TARGET}/dinov2"
rm -rf "${TARGET}/dinov2/dinov2/data" "${TARGET}/dinov2/dinov2/eval" \
  "${TARGET}/dinov2/dinov2/train" "${TARGET}/dinov2/dinov2/run" \
  "${TARGET}/dinov2/dinov2/configs"

git clone -q --no-checkout https://github.com/ByteDance-Seed/depth-anything-3.git "${TARGET}/depth-anything-3"
git -C "${TARGET}/depth-anything-3" fetch -q --depth 1 origin 3d835ec1a5802d64a8b8b15f817a1ab54809bfe4
git -C "${TARGET}/depth-anything-3" checkout -q --detach 3d835ec1a5802d64a8b8b15f817a1ab54809bfe4
git -C "${TARGET}/depth-anything-3" apply "${PROJECT}/patches/da3-lazy-export.patch"
git -C "${TARGET}/depth-anything-3" apply "${PROJECT}/patches/da3-numpy-umeyama.patch"
rm -f "${TARGET}/depth-anything-3/src/depth_anything_3/utils/export/colmap.py"
sed -i '/from \.colmap import export_to_colmap/d' "${TARGET}/depth-anything-3/src/depth_anything_3/utils/export/__init__.py"

if grep -R -n -E '^[[:space:]]*(from|import)[[:space:]]+(nvdiffrast|dreamsim|dust3r|mast3r|pi3x?|pycolmap)' "${TARGET}"; then
  echo "forbidden runtime import remains after sanitization" >&2
  exit 3
fi

echo "prepared sanitized source runtime at ${TARGET}"
echo "run scripts/install-clean-wsl-runtime.sh to create the dedicated environment"
