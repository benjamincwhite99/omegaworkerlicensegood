"""Validate selected donor faces on a disjoint persisted-VGGT depth split."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from PIL import Image

from omegaworker.persisted_vggt import PersistedVggtRun
from omegaworker.vggt_warp import warp_mask_to_model_grid

try:
    from workers.select_depth_supported_donor_patches import (
        camera_depth,
        relative_depth_residual,
    )
except ImportError:  # Direct ``python workers/...`` execution.
    from select_depth_supported_donor_patches import camera_depth, relative_depth_residual


def file_hash(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest().upper()


def accepted_patch_mask(
    patch_ids: np.ndarray,
    support_views: np.ndarray,
    contradiction_views: np.ndarray,
    *,
    minimum_patch_points: int,
    minimum_support_views: int,
    maximum_contradiction_views: int,
    minimum_supported_fraction: float,
) -> tuple[np.ndarray, list[dict[str, object]]]:
    patch_ids = np.asarray(patch_ids, dtype=np.int64)
    support_views = np.asarray(support_views, dtype=np.int64)
    contradiction_views = np.asarray(contradiction_views, dtype=np.int64)
    if not (patch_ids.shape == support_views.shape == contradiction_views.shape):
        raise ValueError("patch and evidence vectors must align")
    if (
        minimum_patch_points < 1
        or minimum_support_views < 1
        or maximum_contradiction_views < 0
        or not 0 <= minimum_supported_fraction <= 1
    ):
        raise ValueError("invalid validation thresholds")
    keep = np.zeros(len(patch_ids), dtype=bool)
    rows = []
    for patch_id in np.unique(patch_ids):
        chosen = patch_ids == patch_id
        supported = (
            (support_views[chosen] >= minimum_support_views)
            & (contradiction_views[chosen] <= maximum_contradiction_views)
        )
        supported_fraction = float(supported.mean())
        accepted = int(chosen.sum()) >= minimum_patch_points and (
            supported_fraction >= minimum_supported_fraction
        )
        if accepted:
            keep |= chosen
        rows.append(
            {
                "patch_id": int(patch_id),
                "points": int(chosen.sum()),
                "support_views_p50": float(np.median(support_views[chosen])),
                "support_views_p10": float(np.quantile(support_views[chosen], 0.1)),
                "contradiction_views_p95": float(
                    np.quantile(contradiction_views[chosen], 0.95)
                ),
                "supported_fraction": supported_fraction,
                "accepted": accepted,
            }
        )
    rows.sort(key=lambda row: (not row["accepted"], -row["points"]))
    return keep, rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--donor", type=Path, required=True)
    parser.add_argument("--donor-patches", type=Path, required=True)
    parser.add_argument("--vggt-envelope", type=Path, required=True)
    parser.add_argument("--masks-dir", type=Path, required=True)
    parser.add_argument("--world-to-mesh-transform", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--frame-stride", type=int, default=2)
    parser.add_argument("--frame-offset", type=int, default=1)
    parser.add_argument("--confidence-threshold", type=float, default=3.0)
    parser.add_argument("--support-relative-depth", type=float, default=0.025)
    parser.add_argument("--contradiction-relative-depth", type=float, default=0.08)
    parser.add_argument("--minimum-patch-points", type=int, default=20)
    parser.add_argument("--minimum-support-views", type=int, default=2)
    parser.add_argument("--maximum-contradiction-views", type=int, default=2)
    parser.add_argument("--minimum-supported-fraction", type=float, default=0.5)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(f"immutable output already exists: {args.output_dir}")
    if (
        args.frame_stride < 2
        or not 0 <= args.frame_offset < args.frame_stride
        or args.confidence_threshold < 0
        or not 0 < args.support_relative_depth < args.contradiction_relative_depth
    ):
        raise ValueError("invalid validation settings")

    import open3d as o3d
    import trimesh

    donor_path = args.donor.resolve()
    patches_path = args.donor_patches.resolve()
    donor = trimesh.load(donor_path, force="mesh", process=True)
    if not donor.is_watertight:
        raise RuntimeError("donor must be watertight")
    with np.load(patches_path) as payload:
        source = {key: np.asarray(payload[key]) for key in payload.files}
    required = {"points", "patch_id", "donor_face_index"}
    if not required.issubset(source):
        raise ValueError(f"donor patch archive lacks {sorted(required - set(source))}")
    face_indices = np.asarray(source["donor_face_index"], dtype=np.int64)
    if np.any((face_indices < 0) | (face_indices >= len(donor.faces))):
        raise ValueError("donor face indices are out of range")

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
    selected_lookup = np.full(len(donor.faces), -1, dtype=np.int64)
    selected_lookup[face_indices] = np.arange(len(face_indices))
    support = np.zeros(len(face_indices), dtype=np.int32)
    contradiction = np.zeros_like(support)
    run = PersistedVggtRun.load(args.vggt_envelope.resolve())
    masks_dir = args.masks_dir.resolve()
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
        selected_pixel = np.zeros(primitive.shape, dtype=bool)
        selected_pixel[visible] = selected_lookup[primitive[visible]] >= 0
        valid = (
            visible
            & selected_pixel
            & target
            & np.isfinite(observed_depth)
            & (observed_depth > 0)
            & (confidence >= args.confidence_threshold)
            & np.isfinite(rendered_depth)
            & (rendered_depth > 0)
        )
        residual = np.full(hit_distance.shape, np.inf, dtype=np.float64)
        residual[valid] = relative_depth_residual(rendered_depth[valid], observed_depth[valid])
        support_faces = np.unique(primitive[valid & (residual <= args.support_relative_depth)])
        contradiction_faces = np.unique(
            primitive[valid & (residual >= args.contradiction_relative_depth)]
        )
        support[selected_lookup[support_faces]] += 1
        contradiction[selected_lookup[contradiction_faces]] += 1
        frame_rows.append(
            {
                "frame_name": frame.frame_name,
                "selected_valid_pixels": int(valid.sum()),
                "support_pixels": int((valid & (residual <= args.support_relative_depth)).sum()),
                "contradiction_pixels": int(
                    (valid & (residual >= args.contradiction_relative_depth)).sum()
                ),
            }
        )

    keep, patch_rows = accepted_patch_mask(
        source["patch_id"],
        support,
        contradiction,
        minimum_patch_points=args.minimum_patch_points,
        minimum_support_views=args.minimum_support_views,
        maximum_contradiction_views=args.maximum_contradiction_views,
        minimum_supported_fraction=args.minimum_supported_fraction,
    )
    if int(keep.sum()) < args.minimum_patch_points:
        raise RuntimeError(f"too few disjoint-depth-validated donor faces: {int(keep.sum())}")
    args.output_dir.mkdir(parents=True)
    output_path = args.output_dir / "validated_depth_donor_patches.npz"
    np.savez_compressed(
        output_path,
        **{key: value[keep] for key, value in source.items()},
        validation_support_views=support[keep],
        validation_contradiction_views=contradiction[keep],
    )
    report = {
        "schema_version": 1,
        "stage": "validate_disjoint_vggt_depth_supported_donor_patches",
        "status": "succeeded",
        "colmap_used": False,
        "pi3x_used": False,
        "inputs": {
            "donor": str(donor_path),
            "donor_sha256": file_hash(donor_path),
            "donor_patches": str(patches_path),
            "donor_patches_sha256": file_hash(patches_path),
            "world_to_mesh_transform": str(transform_path),
            "world_to_mesh_transform_sha256": file_hash(transform_path),
        },
        "settings": {
            key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()
        },
        "validation": {
            "views": len(frame_rows),
            "split": f"frame_index modulo {args.frame_stride} equals {args.frame_offset}",
            "input_faces": int(len(face_indices)),
            "accepted_faces": int(keep.sum()),
            "input_patches": int(len(np.unique(source["patch_id"]))),
            "accepted_patches": int(sum(bool(row["accepted"]) for row in patch_rows)),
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
