"""Select donor faces supported by disjoint persisted-VGGT depth views.

The worker ray-casts an aligned donor through persisted VGGT cameras and
compares the visible donor surface to the original predicted depth at each
foreground pixel. Evidence is accumulated in object-space cells so tiny donor
triangles can receive repeat-view support. COLMAP and Pi3X are not inputs.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

from omegaworker.persisted_vggt import PersistedVggtRun
from omegaworker.vggt_warp import warp_mask_to_model_grid

try:
    from workers.donor_patch_components import (
        selected_face_components,
        supported_face_mask,
    )
except ImportError:  # Direct ``python workers/...`` execution.
    from donor_patch_components import selected_face_components, supported_face_mask


def file_hash(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest().upper()


def camera_depth(points: np.ndarray, world_to_camera: np.ndarray) -> np.ndarray:
    """Return OpenCV forward depth for world-space points."""

    points = np.asarray(points, dtype=np.float64)
    transform = np.asarray(world_to_camera, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or transform.shape != (4, 4):
        raise ValueError("points must be Nx3 and world_to_camera must be 4x4")
    return points @ transform[:3, :3].T[:, 2] + transform[:3, 3][2]


def relative_depth_residual(rendered: np.ndarray, observed: np.ndarray) -> np.ndarray:
    rendered = np.asarray(rendered, dtype=np.float64)
    observed = np.asarray(observed, dtype=np.float64)
    if rendered.shape != observed.shape:
        raise ValueError("rendered and observed depth must align")
    return np.abs(rendered - observed) / np.maximum(np.abs(observed), 1e-8)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--carrier", type=Path, required=True)
    parser.add_argument("--donor", type=Path, required=True)
    parser.add_argument("--vggt-envelope", type=Path, required=True)
    parser.add_argument("--masks-dir", type=Path, required=True)
    parser.add_argument("--world-to-mesh-transform", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--frame-stride", type=int, default=2)
    parser.add_argument("--frame-offset", type=int, default=0)
    parser.add_argument("--confidence-threshold", type=float, default=3.0)
    parser.add_argument("--support-relative-depth", type=float, default=0.025)
    parser.add_argument("--contradiction-relative-depth", type=float, default=0.08)
    parser.add_argument("--minimum-support-views", type=int, default=2)
    parser.add_argument("--maximum-contradiction-views", type=int, default=2)
    parser.add_argument("--minimum-support-ratio", type=float, default=0.5)
    parser.add_argument("--evidence-cell-fraction", type=float, default=0.012)
    parser.add_argument("--minimum-gap-fraction", type=float, default=0.002)
    parser.add_argument("--maximum-gap-fraction", type=float, default=0.035)
    parser.add_argument("--minimum-patch-faces", type=int, default=20)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(f"immutable output already exists: {args.output_dir}")
    if (
        args.frame_stride < 2
        or not 0 <= args.frame_offset < args.frame_stride
        or args.confidence_threshold < 0
        or not 0 < args.support_relative_depth < args.contradiction_relative_depth
        or args.evidence_cell_fraction <= 0
        or args.minimum_gap_fraction < 0
        or args.maximum_gap_fraction <= args.minimum_gap_fraction
        or args.minimum_patch_faces < 1
    ):
        raise ValueError("invalid depth-supported donor settings")

    import open3d as o3d
    import trimesh

    carrier_path = args.carrier.resolve()
    donor_path = args.donor.resolve()
    carrier = trimesh.load(carrier_path, force="mesh", process=True)
    donor = trimesh.load(donor_path, force="mesh", process=True)
    if not carrier.is_watertight or not donor.is_watertight:
        raise RuntimeError("carrier and donor must be watertight")
    run = PersistedVggtRun.load(args.vggt_envelope.resolve())
    masks_dir = args.masks_dir.resolve()
    transform_path = args.world_to_mesh_transform.resolve()
    transform_report = json.loads(transform_path.read_text(encoding="utf-8"))
    world_to_mesh = np.asarray(transform_report["alignment"]["matrix"], dtype=np.float64)
    if world_to_mesh.shape != (4, 4) or not np.all(np.isfinite(world_to_mesh)):
        raise ValueError("world-to-mesh transform must be a finite 4x4 matrix")
    mesh_to_world = np.linalg.inv(world_to_mesh)

    donor_vertices = np.asarray(donor.vertices, dtype=np.float64)
    donor_world_vertices = (
        np.c_[donor_vertices, np.ones(len(donor_vertices), dtype=np.float64)]
        @ mesh_to_world.T
    )[:, :3]
    legacy = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(donor_world_vertices),
        o3d.utility.Vector3iVector(np.asarray(donor.faces)),
    )
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(legacy))

    centers = np.asarray(donor.triangles_center, dtype=np.float64)
    normals = np.asarray(donor.face_normals, dtype=np.float64)
    low, high = np.quantile(np.asarray(carrier.vertices), (0.01, 0.99), axis=0)
    diagonal = float(np.linalg.norm(high - low))
    cell_size = diagonal * args.evidence_cell_fraction
    _, face_cells = np.unique(
        np.floor((centers - centers.min(axis=0)) / cell_size).astype(np.int64),
        axis=0,
        return_inverse=True,
    )
    cell_count = int(face_cells.max()) + 1
    cell_support = np.zeros(cell_count, dtype=np.int32)
    cell_contradiction = np.zeros(cell_count, dtype=np.int32)
    face_support = np.zeros(len(donor.faces), dtype=np.int32)
    face_contradiction = np.zeros_like(face_support)
    frame_rows = []

    for frame in run.frames[args.frame_offset :: args.frame_stride]:
        camera = frame.camera
        rays = o3d.t.geometry.RaycastingScene.create_rays_pinhole(
            o3d.core.Tensor(camera.intrinsic.astype(np.float64)),
            o3d.core.Tensor(camera.world_to_camera.astype(np.float64)),
            camera.width,
            camera.height,
        )
        hits = scene.cast_rays(rays)
        hit_distance = hits["t_hit"].numpy()
        primitive = hits["primitive_ids"].numpy().astype(np.int64)
        ray_values = rays.numpy()
        hit_points = ray_values[..., :3] + hit_distance[..., None] * ray_values[..., 3:]
        finite_hits = np.isfinite(hit_points).all(axis=-1)
        rendered_depth = np.full(hit_distance.shape, np.nan, dtype=np.float64)
        rendered_depth[finite_hits] = camera_depth(
            hit_points[finite_hits], camera.world_to_camera
        )

        observed_depth = np.asarray(np.load(frame.depth_path), dtype=np.float64)
        confidence = np.asarray(np.load(frame.confidence_path), dtype=np.float64)
        with Image.open(masks_dir / frame.frame_name) as image:
            source_mask = np.asarray(image.convert("L")) > 127
        target = warp_mask_to_model_grid(
            source_mask, frame.square_pad_coords, run.model_height, run.model_width
        )
        visible = np.isfinite(hit_distance) & (primitive < len(donor.faces))
        valid = (
            visible
            & target
            & np.isfinite(observed_depth)
            & (observed_depth > 0)
            & (confidence >= args.confidence_threshold)
            & np.isfinite(rendered_depth)
            & (rendered_depth > 0)
        )
        residual = np.full(hit_distance.shape, np.inf, dtype=np.float64)
        residual[valid] = relative_depth_residual(rendered_depth[valid], observed_depth[valid])
        support_pixels = valid & (residual <= args.support_relative_depth)
        contradiction_pixels = valid & (residual >= args.contradiction_relative_depth)
        supported_faces = np.unique(primitive[support_pixels])
        contradicted_faces = np.unique(primitive[contradiction_pixels])
        face_support[supported_faces] += 1
        face_contradiction[contradicted_faces] += 1
        cell_support[np.unique(face_cells[supported_faces])] += 1
        cell_contradiction[np.unique(face_cells[contradicted_faces])] += 1
        frame_rows.append(
            {
                "frame_name": frame.frame_name,
                "valid_pixels": int(valid.sum()),
                "support_pixels": int(support_pixels.sum()),
                "contradiction_pixels": int(contradiction_pixels.sum()),
                "relative_residual_p50": float(np.median(residual[valid])) if valid.any() else None,
            }
        )

    selected_cells = supported_face_mask(
        cell_support,
        cell_contradiction,
        minimum_support_views=args.minimum_support_views,
        maximum_contradiction_views=args.maximum_contradiction_views,
        minimum_support_ratio=args.minimum_support_ratio,
    )
    selected = selected_cells[face_cells]
    distances = cKDTree(np.asarray(carrier.vertices)).query(centers, workers=-1)[0]
    selected &= distances >= diagonal * args.minimum_gap_fraction
    selected &= distances <= diagonal * args.maximum_gap_fraction
    labels = selected_face_components(np.asarray(donor.face_adjacency), selected)
    sizes = np.bincount(labels[selected]) if selected.any() else np.empty(0, dtype=int)
    retained = np.flatnonzero(sizes >= args.minimum_patch_faces)
    selected &= np.isin(labels, retained)
    if int(selected.sum()) < args.minimum_patch_faces:
        raise RuntimeError(f"too few depth-supported donor faces: {int(selected.sum())}")

    unique_labels = np.unique(labels[selected])
    compact = {int(label): index for index, label in enumerate(unique_labels)}
    patch_id = np.asarray([compact[int(label)] for label in labels[selected]], dtype=np.int32)
    selected_support = cell_support[face_cells[selected]]
    selected_contradiction = cell_contradiction[face_cells[selected]]
    evidence = selected_support / np.maximum(selected_support + selected_contradiction, 1)

    args.output_dir.mkdir(parents=True)
    output_path = args.output_dir / "depth_donor_patches.npz"
    np.savez_compressed(
        output_path,
        points=centers[selected].astype(np.float32),
        normals=normals[selected].astype(np.float32),
        donor_face_index=np.flatnonzero(selected).astype(np.int32),
        patch_id=patch_id,
        depth_support=evidence.astype(np.float32),
        mapanything_soft_support=evidence.astype(np.float32),
        support_views=selected_support,
        contradiction_views=selected_contradiction,
        distance_to_base=distances[selected].astype(np.float32),
    )
    patch_rows = []
    for current in np.unique(patch_id):
        chosen = patch_id == current
        patch_rows.append(
            {
                "patch_id": int(current),
                "faces": int(chosen.sum()),
                "support_views_p50": float(np.median(selected_support[chosen])),
                "contradiction_views_max": int(selected_contradiction[chosen].max()),
                "gap_fraction_p50": float(np.median(distances[selected][chosen]) / diagonal),
                "bounds_low": centers[selected][chosen].min(axis=0).tolist(),
                "bounds_high": centers[selected][chosen].max(axis=0).tolist(),
            }
        )
    patch_rows.sort(key=lambda row: -row["faces"])
    report = {
        "schema_version": 1,
        "stage": "select_disjoint_vggt_depth_supported_donor_patches",
        "status": "succeeded",
        "colmap_used": False,
        "pi3x_used": False,
        "inputs": {
            "carrier": str(carrier_path),
            "carrier_sha256": file_hash(carrier_path),
            "donor": str(donor_path),
            "donor_sha256": file_hash(donor_path),
            "vggt_envelope": str(run.envelope_dir),
            "masks_dir": str(masks_dir),
            "world_to_mesh_transform": str(transform_path),
            "world_to_mesh_transform_sha256": file_hash(transform_path),
        },
        "settings": {
            key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()
        },
        "selection": {
            "views": len(frame_rows),
            "split": f"frame_index modulo {args.frame_stride} equals {args.frame_offset}",
            "donor_faces": int(len(donor.faces)),
            "selected_faces": int(selected.sum()),
            "patches": len(patch_rows),
            "carrier_diagonal": diagonal,
            "evidence_cells": cell_count,
            "evidence_cell_size": cell_size,
        },
        "frames": frame_rows,
        "patches": patch_rows,
        "output": str(output_path.resolve()),
        "output_sha256": file_hash(output_path),
    }
    (args.output_dir / "report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
