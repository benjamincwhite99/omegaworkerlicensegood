"""Fail-closed orchestration for the commercial Omega production graph."""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from huggingface_hub import snapshot_download

from .policy import (
    SELECTION_IOU_MINIMUM,
    PROJECT_ROOT,
    audit_environment,
    canonical_json_sha256,
    license_lock_digest,
    sha256_file,
)
from .quality import (
    QUALITY_CANDIDATE_FRAMES,
    QUALITY_PROFILE,
    QUALITY_SELECTED_FRAMES,
    build_object_crops,
    select_quality_frames,
    split_detail_views,
)
from .video import extract_frames, production_blind_exclusions


@dataclass(frozen=True)
class PipelineConfig:
    video: Path
    output_dir: Path
    runtime_root: Path
    model_cache: Path
    frame_count: int = 48
    seed: int = 0
    target_triangles: int = 500_000


def _snapshot(cache: Path, model_id: str, revision: str) -> Path:
    return Path(
        snapshot_download(
            repo_id=model_id,
            revision=revision,
            cache_dir=str(cache),
            local_files_only=True,
        )
    ).resolve()


def _run_stage(name: str, command: list[str], root: Path, logs: Path, env: dict[str, str]) -> dict[str, object]:
    started = time.monotonic()
    log_path = logs / f"{name}.log"
    with log_path.open("w", encoding="utf-8") as handle:
        stage_env = env.copy()
        stage_env["OMEGA_STAGE_NAME"] = name
        process = subprocess.run(command, cwd=root, env=stage_env, stdout=handle, stderr=subprocess.STDOUT)
    if process.returncode:
        raise RuntimeError(f"stage {name} failed with exit code {process.returncode}; see {log_path}")
    return {"status": "succeeded", "seconds": time.monotonic() - started, "log": str(log_path)}


def _worker(name: str) -> str:
    return str(PROJECT_ROOT / "workers" / name)


def _artifact(root: Path, path: Path) -> dict[str, object]:
    return {"path": path.resolve().relative_to(root.resolve()).as_posix(), "sha256": sha256_file(path), "bytes": path.stat().st_size}


def run_pipeline(config: PipelineConfig) -> dict[str, object]:
    video = config.video.resolve()
    output = config.output_dir.resolve()
    runtime = config.runtime_root.resolve()
    cache = config.model_cache.resolve()
    if not video.is_file():
        raise FileNotFoundError(video)
    if output.exists():
        raise FileExistsError(f"immutable run output already exists: {output}")
    if config.frame_count != QUALITY_SELECTED_FRAMES or config.seed != 0 or config.target_triangles != 500_000:
        raise ValueError("production policy requires 48 frames, seed 0, and 500000 triangles")
    required = [
        runtime / "reconviagen",
        runtime / "map-anything",
        runtime / "depth-anything-3",
        runtime / "dinov2",
    ]
    missing = [str(path) for path in required if not path.is_dir()]
    if missing:
        raise FileNotFoundError(f"clean runtime is incomplete: {missing}")
    audit_environment(strict_environment=True, runtime_root=runtime)

    revisions = {
        "birefnet": ("ZhengPeng7/BiRefNet", "e2bf8e4460fc8fa32bba5ea4d94b3233d367b0e4"),
        "vggt": ("facebook/VGGT-1B-Commercial", "ebb29a532abe92960eeb6903a5530f16990ef4ab"),
        "object_vggt": ("Stable-X/vggt-object-v0-1", "aac569c280b52ccda1c84a81cd0e27e947bc2cf5"),
        "trellis": ("Stable-X/trellis-vggt-v0-2", "647659a5ad5fbf67e22793e7b5e2cee4b30c5d13"),
        "da3": ("depth-anything/DA3-BASE", "f4a6c9b3c95e41c82048423d3493a81ec3fa810e"),
        "map": ("facebook/map-anything-apache", "00f9c245bbcb60522d1ed7f9e9d88462c6e3f38a"),
    }
    snapshots = {key: _snapshot(cache, *value) for key, value in revisions.items()}
    artifact_lock_path = cache / "omegaworker-model-artifacts.lock.json"
    if not artifact_lock_path.is_file():
        raise RuntimeError("model artifact lock is missing; run `omegaworker fetch-models --lock` first")
    artifact_lock = json.loads(artifact_lock_path.read_text(encoding="utf-8"))
    if artifact_lock.get("license_lock_sha256") != license_lock_digest():
        raise RuntimeError("model artifact lock was created for a different license allowlist")
    locked_models = {(row["id"], row["revision"]): row for row in artifact_lock.get("models", [])}
    missing_model_locks = [
        model_id for model_id, revision in revisions.values()
        if (model_id, revision) not in locked_models
    ]
    if missing_model_locks:
        raise RuntimeError(f"approved checkpoint artifacts are absent from the model lock: {missing_model_locks}")
    dinov2_key = (
        "facebookresearch/dinov2:dinov2_vitg14",
        "7764ea0f912e53c92e82eb78a2a1631e92725fc8",
    )
    if dinov2_key not in locked_models:
        raise RuntimeError("approved DINOv2 artifact is absent from the model lock")
    dinov2_checkpoint = Path(str(locked_models[dinov2_key]["artifact"])).resolve()
    output.mkdir(parents=True)
    logs = output / "logs"
    logs.mkdir()
    import_traces = output / "import-traces"
    import_traces.mkdir()
    candidate_frames, candidate_masks = output / "candidate-frames", output / "candidate-masks"
    frames, masks = output / "frames", output / "masks"
    crop_frames, crop_masks = output / "object-crops", output / "object-crop-masks"
    configuration = {
        "frame_count": config.frame_count,
        "quality_profile": QUALITY_PROFILE,
        "candidate_frame_count": QUALITY_CANDIDATE_FRAMES,
        "seed": config.seed,
        "target_triangles": config.target_triangles,
        "maximum_displacement": 0.012,
        "smoothness_weight": 5,
        "magnitude_weight": 0.05,
    }
    report: dict[str, object] = {
        "schema_version": 2,
        "status": "running",
        "video": str(video),
        "video_sha256": sha256_file(video),
        "configuration": configuration,
        "configuration_sha256": canonical_json_sha256(configuration),
        "license_lock_sha256": license_lock_digest(),
        "model_artifact_lock_sha256": sha256_file(artifact_lock_path),
        "models": {
            key: {
                "id": revisions[key][0],
                "revision": revisions[key][1],
                "snapshot": str(value),
                "tree_sha256": locked_models[revisions[key]]["tree_sha256"],
            }
            for key, value in snapshots.items()
        },
        "stages": {},
    }
    report["models"]["dinov2"] = {
        "id": dinov2_key[0],
        "revision": dinov2_key[1],
        "artifact": str(dinov2_checkpoint),
        "artifact_sha256": locked_models[dinov2_key]["artifact_sha256"],
    }
    env = os.environ.copy()
    env.update({
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "OMEGA_NETWORK_DISABLED": "1",
        "OMEGA_IMPORT_TRACE_DIR": str(import_traces),
        "ATTN_BACKEND": "sdpa",
        "PYTHONPATH": os.pathsep.join([str(PROJECT_ROOT / "runtime_guard"), str(PROJECT_ROOT / "src"), str(PROJECT_ROOT / "workers"), str(runtime / "reconviagen"), str(runtime / "reconviagen" / "wheels" / "vggt"), str(runtime / "map-anything"), str(runtime / "depth-anything-3" / "src")]),
        "OMEGA_VGGT_MODEL_PATH": str(snapshots["vggt"]),
        "OMEGA_VGGT_OBJECT_MODEL_PATH": str(snapshots["object_vggt"]),
        "OMEGA_BIREFNET_MODEL_PATH": str(snapshots["birefnet"]),
    })
    try:
        report["stages"]["candidate_frames"] = extract_frames(
            video, candidate_frames, QUALITY_CANDIDATE_FRAMES
        )
        report["stages"]["masks"] = _run_stage(
            "masks",
            [sys.executable, _worker("generate_birefnet_masks.py"), "--frames-dir", str(candidate_frames), "--output-dir", str(candidate_masks), "--checkpoint-dir", str(snapshots["birefnet"])],
            PROJECT_ROOT,
            logs,
            env,
        )
        report["stages"]["frame_selection"] = select_quality_frames(
            candidate_frames, candidate_masks, frames, masks, count=config.frame_count
        )
        report["stages"]["object_crops"] = build_object_crops(
            frames, masks, crop_frames, crop_masks, padding_fraction=0.15
        )
        envelope = output / "vggt-envelope"
        report["stages"]["vggt"] = _run_stage("vggt", [sys.executable, _worker("run_vggt_envelope.py"), "--frames-dir", str(crop_frames), "--masks-dir", str(crop_masks), "--output-dir", str(envelope), "--max-frames", "48"], PROJECT_ROOT, logs, env)
        selection = production_blind_exclusions(crop_masks, envelope)
        report["stages"]["outlier_rejection"] = selection
        exclusions = sum((["--exclude-frame", name] for name in selection["excluded_frames"]), [])
        camera_payload = json.loads((envelope / "predictions" / "cameras.json").read_text(encoding="utf-8"))
        view_splits = split_detail_views(list(camera_payload["frame_names"]))
        report["stages"]["detail_view_splits"] = view_splits
        base_recon = ["--camera-json", str(envelope / "predictions" / "cameras.json"), "--images-dir", str(envelope / "input_images"), "--pipeline-dir", str(snapshots["trellis"]), "--views", "12"] + exclusions
        candidates_dir = output / "carrier-candidates"
        candidates_dir.mkdir()
        candidate_rows: list[dict[str, object]] = []
        for set_name in ("proposal_a", "proposal_b"):
            for seed in (0, 1, 2):
                candidate_id = f"{set_name}-seed{seed}"
                raw = candidates_dir / f"{candidate_id}.ply"
                largest = candidates_dir / f"{candidate_id}-largest.ply"
                report["stages"][f"carrier_{candidate_id}"] = _run_stage(
                    f"carrier-{candidate_id}",
                    [sys.executable, _worker("run_reconviagen_vggt_selected.py"), *base_recon, "--seed", str(seed), *sum((["--selected-frame", name] for name in view_splits[set_name]), []), "--output", str(raw)],
                    PROJECT_ROOT, logs, env,
                )
                try:
                    report["stages"][f"carrier_{candidate_id}_largest"] = _run_stage(
                        f"carrier-{candidate_id}-largest",
                        [sys.executable, _worker("select_largest_mesh_component.py"), "--input", str(raw), "--output", str(largest)],
                        PROJECT_ROOT, logs, env,
                    )
                except RuntimeError as error:
                    # A non-manifold proposal is an expected candidate-level
                    # rejection, not a reason to discard the other independent
                    # view-set/seed candidates.
                    report["stages"][f"carrier_{candidate_id}_largest"] = {
                        "status": "rejected",
                        "reason": str(error),
                    }
                    continue
                candidate_rows.append({"id": candidate_id, "seed": seed, "view_set": set_name, "raw": raw, "largest": largest})
        donor_raw, donor_largest = output / "donor-proposal.ply", output / "donor-largest.ply"
        report["stages"]["donor_proposal"] = _run_stage(
            "donor-proposal",
            [sys.executable, _worker("run_reconviagen_vggt_selected.py"), *base_recon, "--seed", "0", *sum((["--selected-frame", name] for name in view_splits["proposal_a"]), []), "--masks-dir", str(crop_masks), "--output", str(donor_raw)],
            PROJECT_ROOT, logs, env,
        )
        report["stages"]["donor_largest"] = _run_stage("donor-largest", [sys.executable, _worker("select_largest_mesh_component.py"), "--input", str(donor_raw), "--output", str(donor_largest)], PROJECT_ROOT, logs, env)
        photometric, da3, map_dir = output / "photometric", output / "da3", output / "map-anything"
        report["stages"]["photometric"] = _run_stage("photometric", [sys.executable, _worker("photometric_depth_refine.py"), "--envelope", str(envelope), "--masks-dir", str(crop_masks), "--output-dir", str(photometric)], PROJECT_ROOT, logs, env)
        report["stages"]["da3"] = _run_stage("da3", [sys.executable, _worker("da3_infer_vggt.py"), "--envelope", str(envelope), "--output-dir", str(da3), "--checkpoint-dir", str(snapshots["da3"])], PROJECT_ROOT, logs, env)
        report["stages"]["map_anything"] = _run_stage("map-anything", [sys.executable, _worker("mapanything_infer.py"), "--frames-dir", str(envelope / "input_images"), "--masks-dir", str(crop_masks), "--output-dir", str(map_dir), "--mapanything-root", str(runtime / "map-anything"), "--checkpoint-dir", str(snapshots["map"]), "--dinov2-source", str(runtime / "dinov2"), "--dinov2-checkpoint", str(dinov2_checkpoint)], PROJECT_ROOT, logs, env)
        consensus_candidates: list[dict[str, object]] = []
        consensus_evidence = (
            view_splits["proposal_a"]
            + view_splits["proposal_b"]
            + view_splits["selection_evidence"]
        )
        for poisson_depth in (10, 11):
            candidate_surface = output / f"consensus-surface-d{poisson_depth}.ply"
            stage_name = f"consensus-d{poisson_depth}"
            report["stages"][stage_name] = _run_stage(stage_name, [sys.executable, _worker("build_model_consensus_surface.py"), "--envelope", str(envelope), "--masks-dir", str(crop_masks), "--photometric-dir", str(photometric), "--da3-dir", str(da3), "--mapanything-dir", str(map_dir), "--output", str(candidate_surface), "--stride", "2", "--agreement-fraction", "0.004", "--poisson-depth", str(poisson_depth), *sum((["--include-frame", name] for name in consensus_evidence), [])], PROJECT_ROOT, logs, env)
            consensus_candidates.append({"poisson_depth": poisson_depth, "surface": candidate_surface})
        # Score reconstruction detail at one fixed carrier before carrier choice;
        # this prevents a different pose fit from disguising unsupported grain.
        baseline_carrier = next(row for row in candidate_rows if row["id"] == "proposal_a-seed0")
        detail_probe_dir = output / "detail-probes"
        detail_probe_dir.mkdir()
        for row in consensus_candidates:
            probe = detail_probe_dir / f"d{row['poisson_depth']}.ply"
            report["stages"][f"detail_probe_d{row['poisson_depth']}"] = _run_stage(
                f"detail-probe-d{row['poisson_depth']}",
                [sys.executable, _worker("align_consensus_to_carrier_silhouettes.py"), "--source", str(row["surface"]), "--carrier", str(baseline_carrier["largest"]), "--vggt-envelope", str(envelope), "--masks-dir", str(crop_masks), "--output", str(probe)],
                PROJECT_ROOT, logs, env,
            )
            row["probe"] = json.loads(probe.with_suffix(".json").read_text(encoding="utf-8"))
        d11 = next(row for row in consensus_candidates if row["poisson_depth"] == 11)
        d11_p10 = float(d11["probe"]["silhouettes"]["selection"]["p10"])
        detail_eligible = [
            row for row in consensus_candidates
            if float(row["probe"]["silhouettes"]["selection"]["p10"]) >= d11_p10 - 0.005
        ]
        if not detail_eligible:
            raise RuntimeError("all Poisson detail candidates regressed the depth-11 silhouette")
        selected_detail = min(
            detail_eligible,
            key=lambda row: (
                float(row["probe"]["surface_distance"]["symmetric_mean_fraction_diagonal"]),
                -float(row["probe"]["silhouettes"]["selection"]["p10"]),
                -int(row["poisson_depth"]),
            ),
        )
        consensus_raw = Path(selected_detail["surface"])
        report["stages"]["detail_surface_selection"] = {
            "baseline_depth_11_selection_p10": d11_p10,
            "minimum_allowed_selection_p10": d11_p10 - 0.005,
            "selected_poisson_depth": selected_detail["poisson_depth"],
            "candidates": [
                {"poisson_depth": row["poisson_depth"], "surface_distance": row["probe"]["surface_distance"], "silhouettes": row["probe"]["silhouettes"]}
                for row in consensus_candidates
            ],
        }
        alignments_dir = output / "carrier-alignments"
        alignments_dir.mkdir()
        for row in candidate_rows:
            aligned = alignments_dir / f"{row['id']}-consensus.ply"
            report["stages"][f"align_{row['id']}"] = _run_stage(
                f"align-{row['id']}",
                [sys.executable, _worker("align_consensus_to_carrier_silhouettes.py"), "--source", str(consensus_raw), "--carrier", str(row["largest"]), "--vggt-envelope", str(envelope), "--masks-dir", str(crop_masks), "--output", str(aligned)],
                PROJECT_ROOT, logs, env,
            )
            alignment_report = json.loads(aligned.with_suffix(".json").read_text(encoding="utf-8"))
            row["aligned_consensus"] = aligned
            row["alignment_report"] = alignment_report
        baseline = next(row for row in candidate_rows if row["id"] == "proposal_a-seed0")
        baseline_iou = float(baseline["alignment_report"]["silhouettes"]["selection"]["median"])
        # A carrier that cannot meet the promotion selection-silhouette gate is
        # not a surviving candidate.  Only then rank survivors by validation
        # depth residual, silhouette p10, and seed lineage.
        eligible = [
            row for row in candidate_rows
            if float(row["alignment_report"]["silhouettes"]["selection"]["median"])
            >= SELECTION_IOU_MINIMUM
        ]
        if not eligible:
            raise RuntimeError("no carrier candidate met the selection silhouette promotion gate")
        chosen = min(
            eligible,
            key=lambda row: (
                float(row["alignment_report"]["surface_distance"]["symmetric_mean_fraction_diagonal"]),
                -float(row["alignment_report"]["silhouettes"]["selection"]["p10"]),
                str(row["id"]),
            ),
        )
        clean = Path(chosen["largest"])
        consensus = Path(chosen["aligned_consensus"])
        consensus_transform = consensus.with_suffix(".json")
        report["stages"]["carrier_selection"] = {
            "baseline_selection_iou": baseline_iou,
            "minimum_allowed_selection_iou": baseline_iou - 0.005,
            "selected": str(chosen["id"]),
            "candidates": [
                {
                    "id": str(row["id"]), "seed": row["seed"], "view_set": row["view_set"],
                    "selection_iou": row["alignment_report"]["silhouettes"]["selection"],
                    "held_out_iou": row["alignment_report"]["silhouettes"]["held_out"],
                    "surface_distance": row["alignment_report"]["surface_distance"],
                }
                for row in candidate_rows
            ],
        }
        donor = output / "donor-aligned.ply"
        report["stages"]["align_donor"] = _run_stage("align-donor", [sys.executable, _worker("align_mesh_to_carrier.py"), "--source", str(donor_largest), "--carrier", str(clean), "--output", str(donor)], PROJECT_ROOT, logs, env)
        fitted = output / "carrier-fitted.ply"
        report["stages"]["fit"] = _run_stage("fit", [sys.executable, _worker("fit_clean_topology_to_surface.py"), "--carrier", str(clean), "--target-surface", str(consensus), "--output", str(fitted), "--maximum-displacement", "0.012", "--smoothness-weight", "5", "--magnitude-weight", "0.05", "--minimum-carrier-triangles", "1000000"], PROJECT_ROOT, logs, env)
        selected_dir, validated_dir = output / "donor-selected", output / "donor-validated"
        attached = output / "attached"
        donor_attached = False
        export_source = fitted
        try:
            report["stages"]["select_donor"] = _run_stage("select-donor", [sys.executable, _worker("select_depth_supported_donor_patches.py"), "--carrier", str(fitted), "--donor", str(donor), "--vggt-envelope", str(envelope), "--masks-dir", str(crop_masks), "--world-to-mesh-transform", str(consensus_transform), "--output-dir", str(selected_dir), "--frame-offset", "0"], PROJECT_ROOT, logs, env)
            report["stages"]["validate_donor"] = _run_stage("validate-donor", [sys.executable, _worker("validate_depth_supported_donor_patches.py"), "--donor", str(donor), "--donor-patches", str(selected_dir / "depth_donor_patches.npz"), "--vggt-envelope", str(envelope), "--masks-dir", str(crop_masks), "--world-to-mesh-transform", str(consensus_transform), "--output-dir", str(validated_dir), "--frame-offset", "1"], PROJECT_ROOT, logs, env)
            report["stages"]["attach"] = _run_stage("attach", [sys.executable, _worker("attach_supported_tubes.py"), "--carrier", str(fitted), "--donor-patches", str(validated_dir / "validated_depth_donor_patches.npz"), "--output-dir", str(attached), "--radius-spacing-multiplier", "1.2", "--anchor-overlap-radius-multiplier", "5", "--patch-geometry", "tapered_elliptical", "--anchor-mode", "pca_endpoints", "--anchor-target", "surface", "--tube-component-policy", "attached_only"], PROJECT_ROOT, logs, env)
            export_source = attached / "carrier_local_tubes_native.ply"
            donor_attached = True
        except RuntimeError as error:
            # _run_stage deliberately summarizes child-process failures in its
            # exception.  Keep the only permitted donor fallback narrow by
            # inspecting that stage's captured stderr for the audited,
            # evidence-based rejection reason.
            failure_reason = str(error)
            select_log = logs / "select-donor.log"
            if select_log.exists():
                failure_reason = f"{failure_reason}\n{select_log.read_text(encoding='utf-8', errors='replace')}"
            if "too few depth-supported donor faces" not in failure_reason:
                raise
            report["stages"]["select_donor"] = {
                "status": "skipped",
                "reason": next(
                    line for line in failure_reason.splitlines()
                    if "too few depth-supported donor faces" in line
                ),
            }
            report["stages"]["validate_donor"] = {"status": "skipped", "reason": "no selection-stage donor evidence"}
            report["stages"]["attach"] = {"status": "skipped", "reason": "no independently depth-supported donor patches"}
        final_dir = output / "final"
        final_dir.mkdir()
        final_native, final_stl = final_dir / "model_500k_native.ply", final_dir / "model_500k_printable.stl"
        report["stages"]["export"] = _run_stage("export", [sys.executable, _worker("export_printable_native.py"), "--input", str(export_source), "--native-output", str(final_native), "--output", str(final_stl), "--target-triangles", "500000"], PROJECT_ROOT, logs, env)
        metrics_dir = output / "metrics"
        metrics_dir.mkdir()
        silhouette_path = metrics_dir / "silhouette.json"
        report["stages"]["silhouette_metrics"] = _run_stage("silhouette-metrics", [sys.executable, _worker("compare_silhouette_candidates.py"), "--mesh", f"final={final_native}", "--vggt-envelope", str(envelope), "--masks-dir", str(crop_masks), "--world-to-mesh-transform", str(consensus_transform), "--output", str(silhouette_path)], PROJECT_ROOT, logs, env)
        renders = output / "clay-renders"
        report["stages"]["renders"] = _run_stage("renders", [sys.executable, _worker("render_clay_orthographic.py"), "--mesh", str(final_native), "--output-dir", str(renders), "--name", "final", "--views", "x", "y", "z"], PROJECT_ROOT, logs, env)
        export_report = json.loads(final_stl.with_suffix(".json").read_text(encoding="utf-8"))
        geometry = dict(export_report["final_reload"])
        geometry["meshfix_used"] = bool(export_report["repair"]["meshfix_used"])
        reproducibility_roots = [
            candidate_frames, candidate_masks, frames, masks, crop_frames, crop_masks,
            envelope, photometric, da3, map_dir, candidates_dir, alignments_dir,
            renders, import_traces, metrics_dir, detail_probe_dir
        ]
        if donor_attached:
            reproducibility_roots.append(attached)
        reproducibility_files = sorted(
            path
            for root in reproducibility_roots
            for path in root.rglob("*")
            if path.is_file()
        )
        intermediate_files = [
            donor_raw, donor_largest, clean, donor, consensus_raw,
            *(Path(row["surface"]) for row in consensus_candidates),
            consensus_raw.with_suffix(".npz"), consensus_raw.with_suffix(".json"),
            consensus, consensus_transform, fitted,
            final_stl.with_suffix(".json"),
            output / "quality-frame-selection.json",
            output / "crop-manifest.json",
        ]
        if donor_attached:
            intermediate_files.extend([
                selected_dir / "depth_donor_patches.npz",
                validated_dir / "validated_depth_donor_patches.npz",
            ])
        artifacts = [_artifact(output, final_native), _artifact(output, final_stl)] + [
            _artifact(output, path) for path in intermediate_files
        ] + [
            _artifact(output, path) for path in reproducibility_files
        ]
        silhouette_report = json.loads(silhouette_path.read_text(encoding="utf-8"))
        final_silhouette = silhouette_report["candidates"][0]
        silhouette = {
            "selection_iou_median": final_silhouette["odd_iou_median"],
            "selection_iou_p10": final_silhouette["odd_iou_p10"],
            "held_out_iou_median": final_silhouette["even_iou_median"],
            "held_out_iou_p10": final_silhouette["even_iou_p10"],
        }
        manifest = {**report, "status": "succeeded", "artifacts": artifacts, "geometry": geometry, "silhouette": silhouette}
        (output / "run-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        return manifest
    except Exception as error:
        report["status"] = "failed"
        report["error"] = f"{type(error).__name__}: {error}"
        (output / "run-manifest.partial.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        raise
