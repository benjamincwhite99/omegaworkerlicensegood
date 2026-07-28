from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from omegaworker import policy
from omegaworker.cli import DEFAULT_MODEL_CACHE, DEFAULT_RUNTIME_ROOT, build_parser


def _valid_manifest(tmp_path: Path) -> dict[str, object]:
    names = [
        "final/model.ply",
        "final/model.stl",
        "clay-renders/x.png",
        "masks/f_000001.png",
        "vggt-envelope/predictions/cameras.json",
        "da3/depth.npy",
        "metrics/silhouette.json",
        "import-traces/export-1.json",
    ]
    artifacts = []
    for name in names:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if name.startswith("import-traces/"):
            path.write_text(json.dumps({"forbidden_loaded": [], "modules": ["json"]}), encoding="utf-8")
        else:
            path.write_bytes(b"evidence")
        artifacts.append({"path": name, "sha256": policy.sha256_file(path)})
    configuration = {"frame_count": 48, "seed": 0, "target_triangles": 500000}
    return {
        "status": "succeeded",
        "license_lock_sha256": policy.license_lock_digest(),
        "configuration": configuration,
        "configuration_sha256": policy.canonical_json_sha256(configuration),
        "artifacts": artifacts,
        "geometry": {
            "triangles": 500000,
            "components": 1,
            "watertight": True,
            "winding_consistent": True,
            "meshfix_used": False,
        },
        "silhouette": {"selection_iou_median": 0.9, "held_out_iou_median": 0.9},
    }


def test_repository_has_no_forbidden_runtime_imports() -> None:
    report = policy.audit_environment(strict_environment=False)
    assert report["status"] == "succeeded"
    assert report["source_import_findings"] == []


def test_stable_cli_interfaces_have_production_defaults(tmp_path: Path) -> None:
    parser = build_parser()
    run = parser.parse_args(["run", "--video", "input.mov", "--output-dir", str(tmp_path)])
    assert run.runtime_root == DEFAULT_RUNTIME_ROOT
    assert run.model_cache == DEFAULT_MODEL_CACHE
    fetch = parser.parse_args(["fetch-models", "--lock"])
    assert fetch.cache_dir == DEFAULT_MODEL_CACHE
    assert fetch.lock is True


def test_every_model_is_immutable_and_approved() -> None:
    payload = json.loads(policy.MODEL_LOCK_PATH.read_text(encoding="utf-8"))
    assert payload["models"]
    for model in payload["models"]:
        assert len(model["revision"]) == 40
        int(model["revision"], 16)
        assert model["commercial_status"] == "approved"
        assert model["spdx"]
        assert model["copyright_notice"]
        assert model["obligations"]
        assert model.get("tree_sha256") or model.get("artifact_sha256")


def test_sbom_covers_models_sanitized_sources_and_vendored_files(tmp_path: Path) -> None:
    output = policy.generate_sbom(tmp_path / "sbom.json")
    payload = json.loads(output.read_text(encoding="utf-8"))
    by_name = {item["name"]: item for item in payload["components"]}
    assert by_name["facebook/map-anything-apache"]["hashes"]
    assert by_name["sanitized-runtime/reconviagen"]["hashes"]
    assert by_name["patches/trellis-torch-sdpa.patch"]["hashes"]


def test_verify_run_fails_on_changed_artifact(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    manifest = _valid_manifest(tmp_path)
    (tmp_path / "run-manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (tmp_path / "final" / "model.stl").write_bytes(b"changed")
    with pytest.raises(RuntimeError, match="artifact hash mismatch"):
        policy.verify_run(tmp_path)


def test_verify_run_rejects_forbidden_import_trace(tmp_path: Path) -> None:
    manifest = _valid_manifest(tmp_path)
    trace = tmp_path / "import-traces" / "export-1.json"
    trace.write_text(json.dumps({"forbidden_loaded": [], "modules": ["nvdiffrast.torch"]}), encoding="utf-8")
    for artifact in manifest["artifacts"]:
        if artifact["path"] == "import-traces/export-1.json":
            artifact["sha256"] = policy.sha256_file(trace)
    (tmp_path / "run-manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(RuntimeError, match="forbidden imports"):
        policy.verify_run(tmp_path)


def test_verify_run_rejects_artifact_path_escape(tmp_path: Path) -> None:
    manifest = _valid_manifest(tmp_path)
    manifest["artifacts"].append({"path": "../outside", "sha256": "0" * 64})
    (tmp_path / "run-manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(RuntimeError, match="artifact escapes run directory"):
        policy.verify_run(tmp_path)


def test_verify_run_enforces_silhouette_gate(tmp_path: Path) -> None:
    manifest = _valid_manifest(tmp_path)
    manifest["silhouette"] = {"selection_iou_median": 0.86, "held_out_iou_median": 0.9}
    (tmp_path / "run-manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(RuntimeError, match="selection silhouette gate failed"):
        policy.verify_run(tmp_path)


def test_verify_run_enforces_detail_profile_identity(tmp_path: Path) -> None:
    manifest = _valid_manifest(tmp_path)
    manifest["schema_version"] = 2
    (tmp_path / "run-manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(RuntimeError, match="quality profile is absent"):
        policy.verify_run(tmp_path)


def test_verify_run_reports_the_validated_manifest_schema(tmp_path: Path) -> None:
    manifest = _valid_manifest(tmp_path)
    manifest["schema_version"] = 2
    manifest["configuration"]["quality_profile"] = "omega-detail-v2"
    manifest["configuration_sha256"] = policy.canonical_json_sha256(manifest["configuration"])
    for relative in (
        "quality-frame-selection.json",
        "crop-manifest.json",
        "object-crops/f_000001.png",
        "carrier-candidates/proposal_a-seed0.ply",
        "detail-probes/depth-10.json",
        "final/pre-export-report.json",
    ):
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"v2 evidence")
        manifest["artifacts"].append({"path": relative, "sha256": policy.sha256_file(path)})
    (tmp_path / "run-manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    assert policy.verify_run(tmp_path)["schema_version"] == 2


def test_model_lock_rejects_noncommercial_variants() -> None:
    payload = policy.MODEL_LOCK_PATH.read_text(encoding="utf-8").lower()
    assert '"id":"facebook/map-anything"' not in payload
    assert '"id":"depth-anything/da3-large' not in payload


def test_strict_audit_rejects_undeclared_distribution(monkeypatch: pytest.MonkeyPatch) -> None:
    approved = {
        item["name"].lower(): item["version"]
        for item in json.loads(policy.PYTHON_LOCK_PATH.read_text(encoding="utf-8"))["packages"]
    }
    monkeypatch.setattr(policy, "_installed_distributions", lambda: {**approved, "rogue-package": "1.0"})
    with pytest.raises(RuntimeError, match="undeclared distributions installed: rogue-package"):
        policy.audit_environment(strict_environment=True)


def test_network_guard_blocks_runtime_connections() -> None:
    environment = os.environ.copy()
    environment["OMEGA_NETWORK_DISABLED"] = "1"
    environment["PYTHONPATH"] = str(policy.PROJECT_ROOT / "runtime_guard")
    process = subprocess.run(
        [sys.executable, "-c", "import socket; socket.create_connection(('127.0.0.1', 9))"],
        env=environment,
        capture_output=True,
        text=True,
    )
    assert process.returncode != 0
    assert "network disabled by Omega runtime policy" in process.stderr


def test_runtime_guard_blocks_forbidden_import() -> None:
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(policy.PROJECT_ROOT / "runtime_guard")
    process = subprocess.run(
        [sys.executable, "-c", "import nvdiffrast"],
        env=environment,
        capture_output=True,
        text=True,
    )
    assert process.returncode != 0
    assert "module blocked by Omega runtime policy: nvdiffrast" in process.stderr


def test_fetch_rejects_changed_checkpoint_tree(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    huggingface_hub = pytest.importorskip("huggingface_hub")
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    (snapshot / "model.safetensors").write_bytes(b"changed")
    model_lock = tmp_path / "models.lock.json"
    model_lock.write_text(
        json.dumps(
            {
                "models": [
                    {
                        "id": "approved/model",
                        "revision": "a" * 40,
                        "tree_sha256": "0" * 64,
                        "required_file_sha256": {},
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(policy, "MODEL_LOCK_PATH", model_lock)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda **_: str(snapshot))
    with pytest.raises(RuntimeError, match="model tree mismatch"):
        policy.fetch_models(tmp_path / "cache", offline=True, write_lock=False)


def test_fetch_rejects_changed_direct_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    revision = "b" * 40
    direct = tmp_path / "cache" / "omegaworker-direct" / revision
    direct.mkdir(parents=True)
    (direct / "weights.pth").write_bytes(b"changed")
    model_lock = tmp_path / "models.lock.json"
    model_lock.write_text(
        json.dumps(
            {
                "models": [
                    {
                        "id": "approved/direct-model",
                        "revision": revision,
                        "provider": "direct",
                        "filename": "weights.pth",
                        "url": "https://invalid.example/weights.pth",
                        "artifact_sha256": "0" * 64,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(policy, "MODEL_LOCK_PATH", model_lock)
    with pytest.raises(RuntimeError, match="direct model artifact mismatch"):
        policy.fetch_models(tmp_path / "cache", offline=True, write_lock=False)


def test_strict_audit_rejects_changed_sanitized_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "source"
    source.mkdir()
    (source / "module.py").write_text("value = 1\n", encoding="utf-8")
    tree_hash, files = policy.sha256_source_tree(source)
    lock = tmp_path / "source-runtime.lock.json"
    lock.write_text(
        json.dumps({"sources": [{"name": "source", "tree_sha256": tree_hash, "files": files}]}),
        encoding="utf-8",
    )
    approved = {
        item["name"].lower(): item["version"]
        for item in json.loads(policy.PYTHON_LOCK_PATH.read_text(encoding="utf-8"))["packages"]
    }
    monkeypatch.setattr(policy, "SOURCE_RUNTIME_LOCK_PATH", lock)
    monkeypatch.setattr(policy, "_installed_distributions", lambda: approved)
    (source / "module.py").write_text("value = 2\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="sanitized source runtime changed: source"):
        policy.audit_environment(strict_environment=True, runtime_root=tmp_path)
