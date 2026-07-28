"""Choose a proper consensus-to-carrier transform on disjoint VGGT silhouettes.

Geometry supplies 24 proper (non-reflected) ICP candidates. Input-video masks
choose the orientation on alternating views; the other half are reported only
after selection. Rendering uses Open3D and has no differentiable-renderer
dependency.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image

from omegaworker.persisted_vggt import PersistedVggtRun
from omegaworker.vggt_warp import warp_mask_to_model_grid

from align_mesh_to_carrier import (
    initial_similarity,
    mesh_metrics,
    proper_axis_permutations,
    surface_distances,
)
from calibrate_scale_from_silhouettes import mask_iou, scaled_camera


def file_hash(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def render_iou_rows(mesh, transform: np.ndarray, frames, *, render_size: int):
    import open3d as o3d

    inverse = np.linalg.inv(transform)
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    world_vertices = (
        np.c_[vertices, np.ones(len(vertices), dtype=np.float64)] @ inverse.T
    )[:, :3]
    legacy = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(world_vertices),
        o3d.utility.Vector3iVector(np.asarray(mesh.faces, dtype=np.int32)),
    )
    if len(legacy.triangles) > 60_000:
        legacy = legacy.simplify_quadric_decimation(60_000)
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(legacy))
    rows = []
    for index, frame, target in frames:
        camera = scaled_camera(frame.camera, render_size)
        if target.shape != (render_size, render_size):
            target = np.asarray(
                Image.fromarray(target).resize(
                    (render_size, render_size), Image.Resampling.NEAREST
                ),
                dtype=bool,
            )
        rays = o3d.t.geometry.RaycastingScene.create_rays_pinhole(
            o3d.core.Tensor(camera.intrinsic.astype(np.float64)),
            o3d.core.Tensor(camera.world_to_camera.astype(np.float64)),
            camera.width,
            camera.height,
        )
        rendered = np.isfinite(scene.cast_rays(rays)["t_hit"].numpy())
        rows.append(
            {
                "frame_name": frame.frame_name,
                "split": "selection" if index % 2 == 0 else "held_out",
                "iou": mask_iou(rendered, target),
            }
        )
    return rows


def summarize(rows, split: str) -> dict[str, float]:
    values = [float(row["iou"]) for row in rows if row["split"] == split]
    return {
        "median": float(np.median(values)),
        "p10": float(np.quantile(values, 0.1)),
    }


def adjustment_matrix(
    center: np.ndarray, scales: np.ndarray, rotation_radians: np.ndarray, translation: np.ndarray
) -> np.ndarray:
    from scipy.spatial.transform import Rotation

    linear = Rotation.from_rotvec(rotation_radians).as_matrix() @ np.diag(scales)
    result = np.eye(4, dtype=np.float64)
    result[:3, :3] = linear
    result[:3, 3] = center + translation - linear @ center
    return result


def refinement_mesh(mesh, maximum_faces: int = 60_000):
    import open3d as o3d
    import trimesh

    legacy = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(np.asarray(mesh.vertices, dtype=np.float64)),
        o3d.utility.Vector3iVector(np.asarray(mesh.faces, dtype=np.int32)),
    )
    if len(legacy.triangles) > maximum_faces:
        legacy = legacy.simplify_quadric_decimation(maximum_faces)
    return trimesh.Trimesh(
        np.asarray(legacy.vertices), np.asarray(legacy.triangles), process=False
    )


def refine_on_selection_silhouettes(
    carrier,
    initial_world_to_mesh: np.ndarray,
    center: np.ndarray,
    selection_frames,
) -> tuple[np.ndarray, dict[str, object]]:
    proxy = refinement_mesh(carrier)
    frames = selection_frames[::2]
    parameters = np.zeros(9, dtype=np.float64)
    parameters[:3] = 0.9
    scale_bounds = (0.7, 1.15)
    rotation_bound = np.deg2rad(15.0)
    translation_bound = 0.06

    def matrix_for(values: np.ndarray) -> np.ndarray:
        adjustment = adjustment_matrix(
            center, values[:3], values[3:6], values[6:9]
        )
        return initial_world_to_mesh @ np.linalg.inv(adjustment)

    def score(values: np.ndarray) -> tuple[float, float]:
        rows = render_iou_rows(proxy, matrix_for(values), frames, render_size=64)
        summary = summarize(rows, "selection")
        return summary["median"], summary["p10"]

    best_score = score(parameters)
    history = [{"round": 0, "score": list(best_score), "parameters": parameters.tolist()}]
    scale_steps = (0.08, 0.04, 0.02, 0.01)
    rotation_steps = np.deg2rad((8.0, 4.0, 2.0, 1.0))
    translation_steps = (0.025, 0.0125, 0.00625, 0.003125)
    for round_index, (scale_step, rotation_step, translation_step) in enumerate(
        zip(scale_steps, rotation_steps, translation_steps, strict=True), start=1
    ):
        steps = np.array(
            [scale_step] * 3 + [rotation_step] * 3 + [translation_step] * 3
        )
        for _cycle in range(4):
            improved = False
            for index, step in enumerate(steps):
                for direction in (-1.0, 1.0):
                    candidate = parameters.copy()
                    candidate[index] += direction * step
                    if index < 3:
                        candidate[index] = np.clip(candidate[index], *scale_bounds)
                    elif index < 6:
                        candidate[index] = np.clip(
                            candidate[index], -rotation_bound, rotation_bound
                        )
                    else:
                        candidate[index] = np.clip(
                            candidate[index], -translation_bound, translation_bound
                        )
                    candidate_score = score(candidate)
                    if candidate_score > best_score:
                        parameters, best_score = candidate, candidate_score
                        improved = True
            history.append(
                {
                    "round": round_index,
                    "score": list(best_score),
                    "parameters": parameters.tolist(),
                }
            )
            if not improved:
                break
    frames = selection_frames

    def fine_score(values: np.ndarray) -> tuple[float, float]:
        # The promotion gate renders at 256px.  Optimize the selection-only
        # transform at that same raster resolution so quantization cannot
        # cause a near-threshold final export to regress after a 128px fit.
        rows = render_iou_rows(proxy, matrix_for(values), frames, render_size=256)
        summary = summarize(rows, "selection")
        return summary["median"], summary["p10"]

    best_score = fine_score(parameters)
    history.append(
        {"phase": "fine", "round": 0, "score": list(best_score), "parameters": parameters.tolist()}
    )
    for round_index, (scale_step, rotation_step, translation_step) in enumerate(
        zip(
            (0.02, 0.01, 0.005, 0.0025),
            np.deg2rad((2.0, 1.0, 0.5, 0.25)),
            (0.00625, 0.003125, 0.0015625, 0.00078125),
            strict=True,
        ),
        start=1,
    ):
        steps = np.array(
            [scale_step] * 3 + [rotation_step] * 3 + [translation_step] * 3
        )
        for _cycle in range(3):
            improved = False
            for index, step in enumerate(steps):
                for direction in (-1.0, 1.0):
                    candidate = parameters.copy()
                    candidate[index] += direction * step
                    if index < 3:
                        candidate[index] = np.clip(candidate[index], *scale_bounds)
                    elif index < 6:
                        candidate[index] = np.clip(
                            candidate[index], -rotation_bound, rotation_bound
                        )
                    else:
                        candidate[index] = np.clip(
                            candidate[index], -translation_bound, translation_bound
                        )
                    candidate_score = fine_score(candidate)
                    if candidate_score > best_score:
                        parameters, best_score = candidate, candidate_score
                        improved = True
            history.append(
                {
                    "phase": "fine",
                    "round": round_index,
                    "score": list(best_score),
                    "parameters": parameters.tolist(),
                }
            )
            if not improved:
                break
    return matrix_for(parameters), {
        "proxy_faces": int(len(proxy.faces)),
        "optimization_views": len(frames),
        "scales": parameters[:3].tolist(),
        "rotation_vector_radians": parameters[3:6].tolist(),
        "translation": parameters[6:9].tolist(),
        "selection_score_256": list(best_score),
        "history": history,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--carrier", type=Path, required=True)
    parser.add_argument("--vggt-envelope", type=Path, required=True)
    parser.add_argument("--masks-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--search-samples", type=int, default=3_000)
    parser.add_argument("--final-samples", type=int, default=30_000)
    parser.add_argument("--evaluation-samples", type=int, default=100_000)
    parser.add_argument("--search-iterations", type=int, default=30)
    parser.add_argument("--final-iterations", type=int, default=100)
    parser.add_argument("--render-size", type=int, default=128)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if args.render_size < 64 or min(args.search_samples, args.final_samples) < 500:
        raise ValueError("invalid alignment settings")

    import trimesh

    started = time.monotonic()
    source_path = args.source.resolve()
    carrier_path = args.carrier.resolve()
    source = trimesh.load(source_path, force="mesh", process=True)
    carrier = trimesh.load(carrier_path, force="mesh", process=True)
    if not carrier.is_watertight or not carrier.is_winding_consistent:
        raise RuntimeError("carrier failed topology gate")
    run = PersistedVggtRun.load(args.vggt_envelope.resolve())
    frames = []
    for index, frame in enumerate(run.frames):
        with Image.open(args.masks_dir.resolve() / frame.frame_name) as image:
            source_mask = np.asarray(image.convert("L")) > 127
        target = warp_mask_to_model_grid(
            source_mask, frame.square_pad_coords, run.model_height, run.model_width
        )
        target = np.asarray(
            Image.fromarray(target).resize(
                (args.render_size, args.render_size), Image.Resampling.NEAREST
            ),
            dtype=bool,
        )
        frames.append((index, frame, target))

    np.random.seed(71)
    source_search, _ = trimesh.sample.sample_surface(source, args.search_samples)
    carrier_search, _ = trimesh.sample.sample_surface(carrier, args.search_samples)
    candidates = []
    selection_frames = [row for row in frames if row[0] % 2 == 0]
    for axis_index, axis_map in enumerate(proper_axis_permutations()):
        initial = initial_similarity(source_search, carrier_search, axis_map)
        matrix, _, cost = trimesh.registration.icp(
            source_search,
            carrier_search,
            initial=initial,
            threshold=1e-8,
            max_iterations=args.search_iterations,
            scale=False,
            reflection=False,
        )
        determinant = float(np.linalg.det(matrix[:3, :3]))
        if determinant <= 0:
            continue
        rows = render_iou_rows(
            carrier, matrix, selection_frames, render_size=args.render_size
        )
        score = summarize(rows, "selection")
        candidates.append(
            {
                "axis_index": axis_index,
                "geometry_cost_per_point": float(cost / len(source_search)),
                "determinant": determinant,
                "selection_iou_median": score["median"],
                "selection_iou_p10": score["p10"],
                "matrix": matrix,
            }
        )
    if not candidates:
        raise RuntimeError("all alignment candidates reflected the proposal")
    best = max(
        candidates,
        key=lambda row: (
            row["selection_iou_median"],
            row["selection_iou_p10"],
            -row["geometry_cost_per_point"],
        ),
    )

    np.random.seed(72)
    source_final, _ = trimesh.sample.sample_surface(source, args.final_samples)
    carrier_final, _ = trimesh.sample.sample_surface(carrier, args.final_samples)
    final_matrix, _, final_cost = trimesh.registration.icp(
        source_final,
        carrier_final,
        initial=best["matrix"],
        threshold=1e-9,
        max_iterations=args.final_iterations,
        scale=False,
        reflection=False,
    )
    if np.linalg.det(final_matrix[:3, :3]) <= 0:
        raise RuntimeError("final alignment unexpectedly reflected the proposal")
    final_matrix, refinement = refine_on_selection_silhouettes(
        carrier,
        final_matrix,
        np.asarray(source.centroid, dtype=np.float64),
        selection_frames,
    )
    final_rows = render_iou_rows(carrier, final_matrix, frames, render_size=args.render_size)
    aligned = source.copy()
    aligned.apply_transform(final_matrix)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    aligned.export(args.output)
    reloaded = trimesh.load(args.output, force="mesh", process=True)
    np.random.seed(73)
    aligned_points, _ = trimesh.sample.sample_surface(reloaded, args.evaluation_samples)
    carrier_points, _ = trimesh.sample.sample_surface(carrier, args.evaluation_samples)
    report = {
        "schema_version": 1,
        "stage": "silhouette_selected_consensus_to_carrier_alignment",
        "status": "succeeded",
        "inputs": {
            "source": str(source_path),
            "source_sha256": file_hash(source_path),
            "carrier": str(carrier_path),
            "carrier_sha256": file_hash(carrier_path),
        },
        "settings": {
            "orientation_candidates": len(candidates),
            "selection_split": "zero-based even frame indices",
            "held_out_split": "zero-based odd frame indices",
            "reflection_allowed": False,
            "render_size": args.render_size,
        },
        "search": {
            "selected_axis_index": best["axis_index"],
            "candidates": [
                {key: value for key, value in row.items() if key != "matrix"}
                for row in candidates
            ],
        },
        "alignment": {
            "matrix": final_matrix.tolist(),
            "determinant": float(np.linalg.det(final_matrix[:3, :3])),
            "final_cost_per_point": float(final_cost / len(source_final)),
            "silhouette_refinement": refinement,
        },
        "silhouettes": {
            "selection": summarize(final_rows, "selection"),
            "held_out": summarize(final_rows, "held_out"),
            "frames": final_rows,
        },
        "surface_distance": surface_distances(aligned_points, carrier_points),
        "source": mesh_metrics(source),
        "carrier": mesh_metrics(carrier),
        "aligned": mesh_metrics(reloaded),
        "elapsed_seconds": time.monotonic() - started,
    }
    args.output.with_suffix(".json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
