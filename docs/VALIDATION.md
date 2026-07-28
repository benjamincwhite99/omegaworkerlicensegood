# Validation and release gate

## Automated checks

```bash
ruff check src tests workers
pytest -q
omegaworker audit-licenses --repository-only
bash scripts/validate-clean-wsl-runtime.sh
```

The clean GPU smoke trace and strict environment audit pass. A complete
inference run must additionally capture a full import trace with none of the
forbidden modules before release.

## Phoenix parity

- Exactly 500,000 triangles and 249,838 vertices.
- One component, watertight, winding-consistent, MeshFix unused.
- Selection silhouette IoU >= 0.869375.
- Held-out silhouette IoU >= 0.864585.
- Symmetric HQ error <= 1.119553%.
- Candidate-to-HQ p95 <= 2.512367%.
- HQ-to-candidate p95 <= 3.966183%.
- Blind X/Y/Z clay inspection: no added grain, striping, blockiness, missing
  supports, or visible shape regression.

The immutable HQ assets may be introduced only after the production STL and
manifest have been frozen. Phoenix plus two other ordinary phone videos must
pass before the worker can be marked production-ready.

## Current evidence (2026-07-28)

`omega-detail-v2-phoenix-20260728-r10` completed and `verify-run` accepted its
schema-v2 manifest. It achieved selection median IoU `0.882790` and held-out
median IoU `0.879342`, above the locally enforced thresholds. Its final mesh is
an exact 500,000-triangle, one-component, watertight, winding-consistent STL,
with MeshFix unused. This replaces the earlier diagnostic result below as the
current Phoenix worker evidence. Full artifact paths, hashes, rejected attempts,
and remaining limits are recorded in
[the r10 run record](RUN-RESULTS-2026-07-28.md).

The worker remains pre-production: blind clay review, frozen HQ distance
comparison, and two additional ordinary phone-video passes remain required for
promotion.

## Superseded diagnostic evidence (2026-07-27)

The fresh, production-blind Phoenix diagnostic completed masks, VGGT,
ReconViaGen/TRELLIS proposals, photometric depth, DA3-BASE, MapAnything-Apache,
consensus construction, alignment, and surface fitting. Eleven captured process
traces contain no forbidden imports. Disjoint validation reduced 195,968 donor
faces in 320 proposed patches to 6,135 faces in 36 supported patches.

The best generalized consensus alignment measured selection median IoU
`0.847821` and held-out median IoU `0.840845`, below the required `0.869375` and
`0.864585`. Its diagnostic surface distances were symmetric mean `1.702680%`,
source-to-carrier p95 `8.120457%`, and carrier-to-source p95 `3.426788%`; these
are not an HQ comparison and do not satisfy the Phoenix HQ gates. A complete
passing run has therefore not been claimed.

Only Phoenix and one additional distinct ordinary phone-orbit video were found
in the system-wide inventory. The required third input is unavailable. Release
status remains pre-production until Phoenix and two additional videos pass,
including blind clay review and deterministic reruns.
