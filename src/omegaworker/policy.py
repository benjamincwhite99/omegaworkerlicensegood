"""Fail-closed component, model, and run provenance policy."""

from __future__ import annotations

import ast
from hashlib import sha256
import importlib.metadata
import json
from pathlib import Path
import sys
from typing import Any
from urllib.request import urlopen


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_LOCK_PATH = PROJECT_ROOT / "licenses" / "models.lock.json"
COMPONENTS_PATH = PROJECT_ROOT / "licenses" / "components.json"
PYTHON_LOCK_PATH = PROJECT_ROOT / "licenses" / "python-runtime.lock.json"
SOURCE_RUNTIME_LOCK_PATH = PROJECT_ROOT / "licenses" / "source-runtime.lock.json"
FORBIDDEN_MODULES = frozenset(
    {
        "nvdiffrast",
        "dust3r",
        "mast3r",
        "dsine",
        "dreamsim",
        "pi3",
        "pi3x",
        "pycolmap",
    }
)
FORBIDDEN_DISTRIBUTIONS = frozenset(
    {"nvdiffrast", "dreamsim", "dust3r", "mast3r", "pi3", "pi3x", "pycolmap"}
)
SELECTION_IOU_MINIMUM = 0.869375
HELD_OUT_IOU_MINIMUM = 0.864585


def sha256_file(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().lower()


def sha256_tree(path: Path) -> tuple[str, list[dict[str, Any]]]:
    rows: list[dict[str, Any]] = []
    digest = sha256()
    for child in sorted(item for item in path.rglob("*") if item.is_file()):
        relative = child.relative_to(path).as_posix()
        value = sha256_file(child)
        rows.append({"path": relative, "sha256": value, "bytes": child.stat().st_size})
        digest.update(relative.encode("utf-8"))
        digest.update(bytes.fromhex(value))
    return digest.hexdigest(), rows


def sha256_source_tree(path: Path) -> tuple[str, list[dict[str, Any]]]:
    """Hash deployable source while excluding mutable VCS and bytecode state."""

    rows: list[dict[str, Any]] = []
    digest = sha256()
    for child in sorted(item for item in path.rglob("*") if item.is_file()):
        relative = child.relative_to(path)
        if ".git" in relative.parts or "__pycache__" in relative.parts or child.suffix == ".pyc":
            continue
        name = relative.as_posix()
        value = sha256_file(child)
        rows.append({"path": name, "sha256": value, "bytes": child.stat().st_size})
        digest.update(name.encode("utf-8"))
        digest.update(bytes.fromhex(value))
    return digest.hexdigest(), rows


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def license_lock_digest() -> str:
    digest = sha256()
    for path in (COMPONENTS_PATH, MODEL_LOCK_PATH, PYTHON_LOCK_PATH, SOURCE_RUNTIME_LOCK_PATH):
        digest.update(path.name.encode("utf-8"))
        digest.update(path.read_bytes())
    return digest.hexdigest()


def canonical_json_sha256(value: object) -> str:
    """Hash JSON data independently of whitespace and dictionary insertion order."""

    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return sha256(encoded).hexdigest()


def _root_name(name: str) -> str:
    return name.split(".", 1)[0].lower()


def _scan_imports() -> list[dict[str, object]]:
    findings: list[dict[str, object]] = []
    for folder in (PROJECT_ROOT / "src", PROJECT_ROOT / "workers"):
        for path in sorted(folder.rglob("*.py")):
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                names: list[str] = []
                if isinstance(node, ast.Import):
                    names = [alias.name for alias in node.names]
                elif isinstance(node, ast.ImportFrom) and node.module:
                    names = [node.module]
                for name in names:
                    if _root_name(name) in FORBIDDEN_MODULES:
                        findings.append(
                            {
                                "path": path.relative_to(PROJECT_ROOT).as_posix(),
                                "line": int(node.lineno),
                                "module": name,
                            }
                        )
    return findings


def _installed_distributions() -> dict[str, str]:
    result: dict[str, str] = {}
    for distribution in importlib.metadata.distributions():
        name = str(distribution.metadata.get("Name") or "").lower()
        if name:
            result[name] = distribution.version
    return result


def audit_environment(
    *, strict_environment: bool = True, runtime_root: Path | None = None
) -> dict[str, Any]:
    components = _load_json(COMPONENTS_PATH)
    models = _load_json(MODEL_LOCK_PATH)
    source_findings = _scan_imports()
    installed = _installed_distributions()
    approved_python = {
        str(item["name"]).lower(): str(item["version"])
        for item in _load_json(PYTHON_LOCK_PATH)["packages"]
    }
    installed_forbidden = sorted(FORBIDDEN_DISTRIBUTIONS.intersection(installed))
    loaded_forbidden = sorted(
        name for name in FORBIDDEN_MODULES if name in sys.modules
    )
    failures: list[str] = []
    if source_findings:
        failures.append("forbidden runtime import exists in repository source")
    if loaded_forbidden:
        failures.append("forbidden runtime module is already loaded")
    if strict_environment and installed_forbidden:
        failures.append("forbidden distribution is installed in the production environment")
    if strict_environment:
        undeclared = sorted(set(installed) - set(approved_python))
        missing = sorted(set(approved_python) - set(installed))
        changed = sorted(
            name for name in set(installed).intersection(approved_python)
            if installed[name] != approved_python[name]
        )
        if undeclared:
            failures.append("undeclared distributions installed: " + ", ".join(undeclared))
        if missing:
            failures.append("approved distributions missing: " + ", ".join(missing))
        if changed:
            failures.append("distribution version drift: " + ", ".join(changed))
    else:
        undeclared, missing, changed = [], [], []
    if runtime_root is not None:
        resolved = runtime_root.resolve()
        if not resolved.is_dir():
            failures.append(f"runtime root does not exist: {resolved}")
            changed_sources: list[str] = []
        else:
            changed_sources = []
            for source in _load_json(SOURCE_RUNTIME_LOCK_PATH)["sources"]:
                source_path = resolved / source["name"]
                if not source_path.is_dir():
                    changed_sources.append(source["name"])
                    continue
                actual, _ = sha256_source_tree(source_path)
                if actual != source["tree_sha256"]:
                    changed_sources.append(source["name"])
            if changed_sources:
                failures.append("sanitized source runtime changed: " + ", ".join(changed_sources))
    else:
        changed_sources = []
    for model in models["models"]:
        if not model.get("revision") or len(str(model["revision"])) != 40:
            failures.append(f"model does not have an immutable revision: {model['id']}")
        if model.get("commercial_status") != "approved":
            failures.append(f"model is not approved: {model['id']}")
        if not model.get("spdx") or not model.get("copyright_notice"):
            failures.append(f"model license metadata is incomplete: {model['id']}")
        if not model.get("obligations"):
            failures.append(f"model obligations are absent: {model['id']}")
        if not model.get("tree_sha256") and not model.get("artifact_sha256"):
            failures.append(f"model artifact hash is absent: {model['id']}")
    report = {
        "schema_version": 1,
        "status": "failed" if failures else "succeeded",
        "license_lock_sha256": license_lock_digest(),
        "component_count": len(components["components"]),
        "model_count": len(models["models"]),
        "source_import_findings": source_findings,
        "installed_forbidden": installed_forbidden,
        "loaded_forbidden": loaded_forbidden,
        "undeclared_distributions": undeclared,
        "missing_distributions": missing,
        "changed_distributions": changed,
        "changed_source_trees": changed_sources,
        "strict_environment": strict_environment,
        "failures": failures,
    }
    if failures:
        raise RuntimeError(json.dumps(report, indent=2))
    return report


def fetch_models(cache_dir: Path, *, offline: bool, write_lock: bool) -> dict[str, Any]:
    from huggingface_hub import snapshot_download

    cache = cache_dir.resolve()
    cache.mkdir(parents=True, exist_ok=True)
    rows = []
    for model in _load_json(MODEL_LOCK_PATH)["models"]:
        if model.get("provider", "huggingface") == "direct":
            direct_root = cache / "omegaworker-direct" / model["revision"]
            direct_root.mkdir(parents=True, exist_ok=True)
            artifact = direct_root / model["filename"]
            if not artifact.is_file():
                if offline:
                    raise FileNotFoundError(
                        f"approved direct artifact is absent in offline mode: {artifact}"
                    )
                with urlopen(model["url"]) as response, artifact.open("wb") as handle:
                    for chunk in iter(lambda: response.read(4 * 1024 * 1024), b""):
                        handle.write(chunk)
            actual = sha256_file(artifact)
            expected = str(model["artifact_sha256"]).lower()
            if actual != expected:
                raise RuntimeError(
                    f"direct model artifact mismatch for {model['id']}: "
                    f"expected {expected}, actual {actual}"
                )
            rows.append(
                {
                    "id": model["id"],
                    "revision": model["revision"],
                    "provider": "direct",
                    "artifact": str(artifact.resolve()),
                    "artifact_sha256": actual,
                }
            )
            continue
        snapshot = Path(
            snapshot_download(
                repo_id=model["id"],
                revision=model["revision"],
                cache_dir=str(cache),
                local_files_only=offline,
            )
        ).resolve()
        tree_hash, files = sha256_tree(snapshot)
        if tree_hash != str(model.get("tree_sha256", "")).lower():
            raise RuntimeError(
                f"model tree mismatch for {model['id']}: expected {model.get('tree_sha256')}, actual {tree_hash}"
            )
        expected = model.get("required_file_sha256", {})
        actual_by_name = {row["path"]: row["sha256"] for row in files}
        mismatches = {
            name: {"expected": value, "actual": actual_by_name.get(name)}
            for name, value in expected.items()
            if actual_by_name.get(name) != value.lower()
        }
        if mismatches:
            raise RuntimeError(f"model artifact mismatch for {model['id']}: {mismatches}")
        rows.append(
            {
                "id": model["id"],
                "revision": model["revision"],
                "provider": "huggingface",
                "snapshot": str(snapshot),
                "tree_sha256": tree_hash,
                "files": files if write_lock else len(files),
            }
        )
    result = {
        "schema_version": 1,
        "status": "succeeded",
        "offline": offline,
        "license_lock_sha256": license_lock_digest(),
        "models": rows,
    }
    if write_lock:
        path = cache / "omegaworker-model-artifacts.lock.json"
        path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        result["artifact_lock"] = str(path)
    return result


def generate_sbom(output: Path) -> Path:
    components = _load_json(COMPONENTS_PATH)["components"]
    models = _load_json(MODEL_LOCK_PATH)["models"]
    python_packages = _load_json(PYTHON_LOCK_PATH)["packages"]
    source_runtime = _load_json(SOURCE_RUNTIME_LOCK_PATH)["sources"]
    repository_files = [
        path
        for folder in (
            PROJECT_ROOT / "patches",
            PROJECT_ROOT / "runtime_overrides",
            PROJECT_ROOT / "src" / "omegaworker" / "vggt_runtime",
        )
        for path in sorted(folder.rglob("*"))
        if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pyc"
    ]
    payload = {
        "bomFormat": "CycloneDX",
        "specVersion": "1.5",
        "version": 1,
        "metadata": {"component": {"type": "application", "name": "omegaworkerlicensegood"}},
        "components": [
            {
                "type": item["type"],
                "name": item["name"],
                "version": item["version"],
                "licenses": [{"license": {"id": item["spdx"]}}],
                "properties": [
                    {"name": "omegaworker:source", "value": item["source"]},
                ],
            }
            for item in components
        ]
        + [
            {
                "type": "library",
                "name": item["name"],
                "version": item["version"],
                "licenses": [{"license": {"id": item["spdx"]}}],
                "hashes": [
                    {"alg": "SHA-256", "content": item["installed_record_sha256"]}
                ],
                "properties": [
                    {"name": "omegaworker:obligations", "value": ",".join(item["obligations"])},
                    {"name": "omegaworker:licenseFileHashes", "value": json.dumps(item["license_files"], sort_keys=True)},
                ],
            }
            for item in python_packages
        ]
        + [
            {
                "type": "machine-learning-model",
                "name": item["id"],
                "version": item["revision"],
                "licenses": [{"license": {"id": item["spdx"]}}],
                "hashes": [
                    {
                        "alg": "SHA-256",
                        "content": item.get("tree_sha256") or item["artifact_sha256"],
                    }
                ],
            }
            for item in models
        ]
        + [
            {
                "type": "file",
                "name": f"sanitized-runtime/{item['name']}",
                "version": item["tree_sha256"],
                "hashes": [{"alg": "SHA-256", "content": item["tree_sha256"]}],
                "properties": [
                    {"name": "omegaworker:fileCount", "value": str(len(item["files"]))}
                ],
            }
            for item in source_runtime
        ]
        + [
            {
                "type": "file",
                "name": path.relative_to(PROJECT_ROOT).as_posix(),
                "hashes": [{"alg": "SHA-256", "content": sha256_file(path)}],
            }
            for path in repository_files
        ],
    }
    output = output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return output


def verify_run(run_dir: Path) -> dict[str, Any]:
    root = run_dir.resolve()
    manifest_path = root / "run-manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(manifest_path)
    manifest = _load_json(manifest_path)
    failures: list[str] = []
    if manifest.get("status") != "succeeded":
        failures.append("run manifest is not successful")
    if manifest.get("license_lock_sha256") != license_lock_digest():
        failures.append("license lock digest differs from this worker")
    configuration = manifest.get("configuration")
    if not isinstance(configuration, dict):
        failures.append("configuration is absent from the manifest")
    elif manifest.get("configuration_sha256") != canonical_json_sha256(configuration):
        failures.append("configuration hash mismatch")
    artifacts = manifest.get("artifacts", [])
    if not isinstance(artifacts, list) or not artifacts:
        failures.append("artifact inventory is absent or empty")
        artifacts = []
    artifact_names: set[str] = set()
    trace_count = 0
    for artifact in artifacts:
        name = str(artifact.get("path", ""))
        artifact_names.add(name)
        relative = Path(name)
        path = (root / relative).resolve()
        if relative.is_absolute() or root not in path.parents:
            failures.append(f"artifact escapes run directory: {name}")
            continue
        if not path.is_file():
            failures.append(f"missing artifact: {name}")
        elif sha256_file(path) != str(artifact["sha256"]).lower():
            failures.append(f"artifact hash mismatch: {name}")
        if name.startswith("import-traces/") and name.endswith(".json") and path.is_file():
            trace_count += 1
            trace = _load_json(path)
            loaded = {
                _root_name(str(module))
                for module in trace.get("modules", [])
            }
            forbidden = sorted(
                set(map(str, trace.get("forbidden_loaded", [])))
                | (loaded & FORBIDDEN_MODULES)
            )
            if forbidden:
                failures.append(f"forbidden imports in {name}: {', '.join(forbidden)}")
    required_evidence = {
        "final STL": lambda name: name.startswith("final/") and name.endswith(".stl"),
        "final native mesh": lambda name: name.startswith("final/") and name.endswith(".ply"),
        "clay renders": lambda name: name.startswith("clay-renders/") and name.endswith(".png"),
        "masks": lambda name: name.startswith("masks/") and name.endswith(".png"),
        "camera evidence": lambda name: name.endswith("/cameras.json"),
        "depth evidence": lambda name: name.startswith(("vggt-envelope/", "da3/", "map-anything/"))
        and name.endswith((".npy", ".npz")),
        "silhouette metrics": lambda name: name == "metrics/silhouette.json",
    }
    for label, predicate in required_evidence.items():
        if not any(predicate(name) for name in artifact_names):
            failures.append(f"required {label} artifact is absent")
    if trace_count == 0:
        failures.append("no stage import trace was captured")
    geometry = manifest.get("geometry", {})
    if int(geometry.get("triangles", -1)) != 500_000:
        failures.append("final mesh does not have exactly 500000 triangles")
    if int(geometry.get("components", -1)) != 1:
        failures.append("final mesh is not one component")
    if not geometry.get("watertight") or not geometry.get("winding_consistent"):
        failures.append("final mesh failed topology gates")
    if geometry.get("meshfix_used"):
        failures.append("MeshFix was used")
    silhouette = manifest.get("silhouette", {})
    for key in ("selection_iou_median", "held_out_iou_median"):
        if not isinstance(silhouette.get(key), (int, float)):
            failures.append(f"silhouette metric is absent: {key}")
    if isinstance(silhouette.get("selection_iou_median"), (int, float)) and float(
        silhouette["selection_iou_median"]
    ) < SELECTION_IOU_MINIMUM:
        failures.append("selection silhouette gate failed")
    if isinstance(silhouette.get("held_out_iou_median"), (int, float)) and float(
        silhouette["held_out_iou_median"]
    ) < HELD_OUT_IOU_MINIMUM:
        failures.append("held-out silhouette gate failed")
    if manifest.get("schema_version", 1) >= 2:
        configuration = manifest.get("configuration", {})
        if configuration.get("quality_profile") != "omega-detail-v2":
            failures.append("quality profile is absent or not omega-detail-v2")
        v2_evidence = {
            "quality frame-selection manifest": lambda name: name == "quality-frame-selection.json",
            "crop transform manifest": lambda name: name == "crop-manifest.json",
            "selected crop frames": lambda name: name.startswith("object-crops/") and name.endswith(".png"),
            "carrier candidate evidence": lambda name: name.startswith("carrier-candidates/") and name.endswith(".ply"),
            "dual-depth detail evidence": lambda name: name.startswith("detail-probes/") and name.endswith(".json"),
            "pre-export report": lambda name: name.startswith("final/") and name.endswith(".json"),
        }
        for label, predicate in v2_evidence.items():
            if not any(predicate(name) for name in artifact_names):
                failures.append(f"required {label} artifact is absent")
    if failures:
        raise RuntimeError("run verification failed: " + "; ".join(failures))
    # Echo the validated manifest version.  Returning the old verifier response
    # schema here made a successfully verified detail-v2 run look like a v1 run
    # to automation even though the manifest itself was correctly schema v2.
    return {
        "schema_version": int(manifest.get("schema_version", 1)),
        "status": "succeeded",
        "run_dir": str(root),
    }
