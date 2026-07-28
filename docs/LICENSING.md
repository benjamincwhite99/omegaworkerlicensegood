# Commercial licensing boundary

The allowlist is authoritative. A repository-level MIT or Apache license does
not automatically cover bundled subprojects or model weights.

## Approved route

- Stable-X commercial VGGT components: owner-approved, immutable revisions.
- ReconViaGen direct core: MIT, pinned commit.
- TRELLIS direct mesh decoder: MIT.
- Modified FlexiCubes files: Apache-2.0 notices retained by upstream.
- DA3-BASE only: Apache-2.0.
- MapAnything Apache checkpoint only: Apache-2.0 and verified checkpoint hash.
- BiRefNet: MIT, pinned revision.
- DINOv2 ViT-g/14 inference source and weights: Apache-2.0, pinned source and
  direct checkpoint hash. This is a required MapAnything encoder dependency.
- UniCeption, jaxtyping, and wadler-lindig: pinned and recorded with their
  respective BSD-3-Clause, MIT, and Apache-2.0 terms.

## Forbidden route

The runtime rejects `nvdiffrast`, DreamSim, DSINE, DUSt3R, MASt3R, Pi3/Pi3X,
registration bindings, the default noncommercial MapAnything checkpoint, and
DA3 Giant/Large/Nested variants. A package being installed elsewhere on the
host does not contaminate the new worker, but it may not appear in the dedicated
production environment or process import trace.

## Evidence

- `licenses/models.lock.json`: exact model IDs, revisions, license selection,
  and the MapAnything checkpoint hash.
- `licenses/components.json`: approved direct code and native components.
- `licenses/python-runtime.lock.json`: exact 155-distribution allowlist, SPDX
  selection, obligations, and hashes of packaged license/notice files.
- `licenses/system-wsl-inventory.json`: read-only host inspection and known
  contaminated legacy environments.
- `licenses/sbom.cdx.json`: generated CycloneDX inventory.
- `licenses/import-smoke-trace.json`: clean GPU process import evidence.

`plyfile` is GPL-3.0-only and NVIDIA CUDA wheels include proprietary/EULA
terms. They are approved here only for private hosted execution where customers
receive STL outputs and never receive the worker, container, packages, or model
files. Any distribution of the runtime or container requires a fresh legal and
redistribution review.

This is a technical compliance record, not a legal opinion. Material changes to
delivery model, model IDs, training data, or upstream licenses require review.
