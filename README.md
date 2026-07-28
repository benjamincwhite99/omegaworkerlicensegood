# Omega Worker License Good

Private, hosted commercial worker for converting one ordinary phone orbit video
into a validated 500,000-triangle STL. It preserves the Omega v1 geometry path
while failing closed on code, weights, and runtime packages that are not in the
commercial allowlist.

## Status

The dedicated WSL GPU runtime is assembled and passes the strict 155-package
allowlist, CUDA import smoke trace, checkpoint hash lock, and repository tests.
The first complete `omega-detail-v2` Phoenix run passed its enforced local
silhouette, topology, artifact-hash, source/model-lock, and import-trace gates.
Phoenix plus two additional phone-video acceptance runs and blind clay review
still must pass before deployment, so this repository remains
**pre-production**. The existing system-wide geometry and ReconViaGen environments are
deliberately rejected because they contain `nvdiffrast`; the latter also
contains `dreamsim`.

## Commands

```bash
python -m venv .venv-licensegood
source .venv-licensegood/bin/activate
pip install -e '.[geometry,ml,dev]'

omegaworker audit-licenses --repository-only --sbom artifacts/sbom.cdx.json
omegaworker fetch-models --cache-dir /srv/omegaworker/models --lock
omegaworker run --video /data/input.mov --output-dir /data/runs/job-id \
  --runtime-root /srv/omegaworker/runtime --model-cache /srv/omegaworker/models
omegaworker verify-run /data/runs/job-id
```

On the production WSL host, prepare the minimal source runtime and then its
dedicated environment:

```bash
bash scripts/bootstrap-clean-wsl-runtime.sh --prepare-only
bash scripts/install-clean-wsl-runtime.sh
bash scripts/lock-cached-models-wsl.sh
bash scripts/validate-clean-wsl-runtime.sh
```

`run` refuses a nonempty output directory, a contaminated runtime, floating
model revisions, changed hashes, undeclared packages, and any network-enabled
inference stage.

See [architecture](docs/ARCHITECTURE.md), [licensing](docs/LICENSING.md), and
[validation](docs/VALIDATION.md). See the [r10 Phoenix run record](docs/RUN-RESULTS-2026-07-28.md)
for what passed, what was rejected, and remaining promotion work.
