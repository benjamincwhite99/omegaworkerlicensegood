# Architecture

## Production graph

`video -> 144 candidate frames -> BiRefNet masks -> deterministic 48-frame
quality selection -> audited object crops -> commercial VGGT envelope -> clean and
masked ReconViaGen carrier candidates -> VGGT/photometric/DA3/MapAnything
consensus -> screened-Poisson depth-10/depth-11 detail selection -> screened
graph fit -> odd/even donor validation -> evidence-supported tapered elliptical
local attachment -> exact-500K feature-preserving export -> clay renders and
manifest`

The graph accepts one ordinary phone video. HQ geometry, reference cameras,
registration tools, and research-only models are not accepted by any production
command.

## Omega detail v2 conditioning

The licensed detail profile does not add a checkpoint, package, or external
reconstruction backend. It first scores 144 evenly decoded frames using the
approved BiRefNet foreground, masked sharpness, exposure, clipping, temporal
coverage, and appearance diversity. The selected 48 frames are then cropped to
the square padded object region (15% padding); every crop transform and hash is
retained in the run. This raises effective object resolution for the existing
fixed-resolution inference stages without changing the customer capture
contract.

The carrier is selected from two complementary 12-view orbit sets and seeds
0/1/2. A depth-10 and depth-11 screened-Poisson surface are independently
probed against a fixed carrier before the non-regressing detail candidate is
chosen. `verify-run` requires their lineage, transforms, crop evidence,
pre-export report, import trace, hashes, topology, and silhouette gates; it
does not treat these fields as advisory.

The remaining 12 `validation_only` views are excluded from consensus evidence
and fitting. They remain in the persisted envelope for final silhouette and
donor validation, so they cannot manufacture the surface they evaluate.

## Runtime layout

`--runtime-root` must be a dedicated clean directory containing these pinned
source trees:

- `reconviagen/`: commit `f6720923260927333e22761fa722144d214733d9`, reduced
  to the direct mesh-generation path and patched to avoid eager renderer and
  refinement imports.
- `map-anything/`: commit `c845b8f4f6cde0c20aecd87573656c3f69f5b2b0`.
- `depth-anything-3/`: the source revision recorded in the runtime SBOM.
- `dinov2/`: Apache-2.0 inference source pinned to the revision in
  `licenses/runtime.lock.json`; only the locked ViT-g/14 entrypoint is exposed
  to MapAnything.

The owner-authored VGGT adapters are vendored under
`src/omegaworker/vggt_runtime` from `colmap-trellis` commit
`c8fa2e0b454a2c99d76b9563b592789fa60fdd76`. The approved VGGT library source
is supplied by the sanitized ReconViaGen `wheels/vggt` subtree.

The Python environment must not contain forbidden distributions. Every model
stage runs with Hugging Face and Transformers offline flags plus the socket
network guard in `runtime_guard/sitecustomize.py`.

## Immutable runs

Output directories must not exist before a run. Every successful run contains
`run-manifest.json`, final native geometry, printable STL, X/Y/Z clay renders,
stage logs, masks, cameras, and depth evidence. `verify-run` rehashes every
declared artifact, validates the configuration digest, rejects paths outside the
run directory, proves stage import traces are present and clean, and enforces
the topology contract.
