# Omega detail v2 Phoenix run record — 2026-07-28

## Scope and result

This is the first complete, verified local execution of the licensed
`omega-detail-v2` worker on the Phoenix ordinary-phone video. It is a worker
acceptance result, not a production release declaration: two additional ordinary
phone videos and blind X/Y/Z clay review are still required.

- Repository and branch: `omegaworkerlicensegood`, `codex/omega-detail-v2`.
- Input: `IMG_1901.MOV`, SHA-256
  `fd4d9184c85462a20b36c1d4f1294cd50f183a0ac06531cfd95be41d104bff45`.
- Run directory: `artifacts/omega-detail-v2-phoenix-20260728-r10`.
- Profile and manifest: `omega-detail-v2`, schema v2.
- Recorded video-to-STL stage time: 1,478.23 seconds (24 minutes 38 seconds).
- Final STL: `final/model_500k_printable.stl`, SHA-256
  `11be5e0351b678af3adb884e748a3ef2a8554ad2cd3180503ecd0528ed053b4b`.

`omegaworker verify-run artifacts/omega-detail-v2-phoenix-20260728-r10`
completed successfully. The full repository test suite passed: 48 tests.

## What worked

- The unmodified `omegaworker run` interface completed from one ordinary phone
  video while offline and using only approved locked models and runtimes.
- 144 candidate frames were masked with approved BiRefNet and deterministically
  reduced to 48. The v2 manifest retains frame-selection and 15%-padded crop
  transform evidence.
- The six carrier candidates, dual depth probes, screened detail fitting,
  feature-preserving reduction, and final export completed reproducibly.
- The final mesh was exported from a 1,603,744-triangle detailed mesh to exactly
  500,000 triangles. It has one component, is watertight, has consistent
  winding, and did not use MeshFix or midpoint subdivision to manufacture
  detail.
- Final silhouette gates passed:

  | Metric | Required | r10 |
  | --- | ---: | ---: |
  | Selection median IoU | >= 0.869375 | 0.882790 |
  | Held-out median IoU | >= 0.864585 | 0.879342 |

- The verifier rehashed all declared artifacts and enforced source/model locks,
  clean import traces, required v2 evidence, topology, and silhouette gates.
- The donor attachment stage correctly skipped local attachment because the
  selection split contained no depth-supported donor evidence. No generic or
  unsupported donor geometry was added.

## What did not work, and how it was handled

The prior complete attempts produced STLs but were rejected by the enforced
silhouette gate. They remain diagnostic evidence only and are not promoted.

| Run | Selection median IoU | Held-out median IoU | Outcome |
| --- | ---: | ---: | --- |
| r7 | 0.868431 | 0.864289 | Rejected: both below gate. |
| r8 | 0.867627 | 0.866049 | Rejected: selection below gate. |
| r9 | 0.863212 | 0.864568 | Rejected: both below gate. |
| r10 | 0.882790 | 0.879342 | Accepted by `verify-run`. |

The correction was not a threshold change. Carrier selection was repaired to
exclude candidates that did not meet the selection silhouette minimum before
ranking the surviving candidates by validation residual, silhouette p10, and
seed. This selected a carrier that satisfied both validation splits. The
thresholds remain unchanged.

## Still not established

- No blind human clay review was performed for this run; the automated gates do
  not prove absence of all visible grain, striping, blockiness, missing thin
  structures, or softened relief.
- The frozen HQ distance comparison is not claimed here. The current r10
  `verify-run` scope enforces the locally available geometry, silhouette,
  artifact, source-lock, model-lock, and import-trace evidence.
- Production promotion remains blocked on Phoenix plus two additional ordinary
  phone videos passing the documented gate set and blind clay review.

## Reproduction command

Run from the repository root with the dedicated approved runtime and cached
models (paths are host-specific):

```bash
PYTHONPATH=src /home/ben/omegaworkerlicensegood-runtime/venv/bin/python \
  -m omegaworker run \
  --video /path/to/IMG_1901.MOV \
  --output-dir artifacts/new-run-id \
  --runtime-root /home/ben/omegaworkerlicensegood-runtime \
  --model-cache /home/ben/.cache/huggingface/hub

PYTHONPATH=src /home/ben/omegaworkerlicensegood-runtime/venv/bin/python \
  -m omegaworker verify-run artifacts/new-run-id
```
