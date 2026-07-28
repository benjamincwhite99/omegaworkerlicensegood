"""Build a smooth target surface where VGGT, photometric, DA3, and MapAnything agree."""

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


def camera_center(world_to_camera: np.ndarray) -> np.ndarray:
    rotation = world_to_camera[:3, :3]
    translation = world_to_camera[:3, 3]
    return -rotation.T @ translation


def align_similarity(
    source: np.ndarray, target: np.ndarray
) -> tuple[np.ndarray, float, np.ndarray]:
    source_mean = source.mean(axis=0)
    target_mean = target.mean(axis=0)
    centered_source = source - source_mean
    centered_target = target - target_mean
    left, singular, right = np.linalg.svd(centered_source.T @ centered_target)
    rotation = left @ right
    if np.linalg.det(rotation) < 0:
        left[:, -1] *= -1
        rotation = left @ right
    scale = float(singular.sum() / np.sum(centered_source**2))
    translation = target_mean - scale * source_mean @ rotation
    return rotation, scale, translation


def file_hash(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def unproject(depth: np.ndarray, confidence: np.ndarray, intrinsic: np.ndarray, world_to_camera: np.ndarray, mask: np.ndarray | None, stride: int) -> np.ndarray:
    height, width = depth.shape
    yy, xx = np.mgrid[0:height:stride, 0:width:stride]
    z = depth[::stride, ::stride]
    valid = np.isfinite(z) & (z > 0) & np.isfinite(confidence[::stride, ::stride]) & (confidence[::stride, ::stride] > 0.35)
    if mask is not None:
        valid &= mask[::stride, ::stride]
    x = (xx - intrinsic[0, 2]) * z / intrinsic[0, 0]
    y = (yy - intrinsic[1, 2]) * z / intrinsic[1, 1]
    camera = np.stack((x, y, z), axis=-1)[valid]
    rotation, translation = world_to_camera[:3, :3], world_to_camera[:3, 3]
    return (camera - translation) @ rotation


def load_observation_points(directory: Path, names: list[str], *, stride: int) -> tuple[np.ndarray, list[np.ndarray]]:
    points, cameras = [], []
    for name in names:
        path = directory / f"{Path(name).stem}.npz"
        if not path.is_file():
            raise FileNotFoundError(path)
        with np.load(path) as payload:
            depth = np.asarray(payload["depth"], dtype=np.float64)
            confidence = np.asarray(payload["confidence"], dtype=np.float64)
            intrinsic = np.asarray(payload["intrinsic"], dtype=np.float64)
            world_to_camera = np.asarray(payload["world_to_camera"], dtype=np.float64)
            mask = np.asarray(payload["mask"], dtype=bool) if "mask" in payload else None
        points.append(unproject(depth, confidence, intrinsic, world_to_camera, mask, stride))
        cameras.append(world_to_camera)
    return np.concatenate(points), cameras


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--envelope", type=Path, required=True)
    parser.add_argument("--masks-dir", type=Path, required=True)
    parser.add_argument("--photometric-dir", type=Path, required=True)
    parser.add_argument("--da3-dir", type=Path, required=True)
    parser.add_argument("--mapanything-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stride", type=int, default=8)
    parser.add_argument("--agreement-fraction", type=float, default=0.012)
    parser.add_argument("--poisson-depth", type=int, default=10)
    parser.add_argument("--include-frame", action="append", default=[])
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if args.stride < 2 or not 0 < args.agreement_fraction < 0.1:
        raise ValueError("invalid consensus settings")
    run = PersistedVggtRun.load(args.envelope)
    requested = set(args.include_frame)
    known = {frame.frame_name for frame in run.frames}
    unknown = requested - known
    if unknown:
        raise ValueError(f"unknown consensus frames: {sorted(unknown)}")
    frames = [frame for frame in run.frames if not requested or frame.frame_name in requested]
    if len(frames) < 4:
        raise ValueError("consensus requires at least four included frames")
    names = [frame.frame_name for frame in frames]

    vggt_points = []
    for frame in frames:
        depth = np.load(frame.depth_path)
        confidence = np.load(frame.confidence_path)
        with Image.open(args.masks_dir.resolve() / frame.frame_name) as image:
            source_mask = np.asarray(image.convert("L")) > 127
        foreground = warp_mask_to_model_grid(
            source_mask,
            frame.square_pad_coords,
            run.model_height,
            run.model_width,
        )
        vggt_points.append(
            unproject(
                depth,
                confidence,
                frame.camera.intrinsic,
                frame.camera.world_to_camera,
                foreground,
                args.stride,
            )
        )
    vggt = np.concatenate(vggt_points)
    photometric, _ = load_observation_points(args.photometric_dir.resolve(), names, stride=args.stride)
    da3, _ = load_observation_points(args.da3_dir.resolve(), names, stride=args.stride)
    map_points, map_cameras = load_observation_points(args.mapanything_dir.resolve(), names, stride=args.stride)
    source_centers = np.stack([camera_center(value) for value in map_cameras])
    target_centers = np.stack([camera_center(frame.camera.world_to_camera) for frame in frames])
    rotation, scale, translation = align_similarity(source_centers, target_centers)
    map_points = scale * map_points @ rotation + translation

    low, high = np.quantile(vggt, (0.01, 0.99), axis=0)
    diagonal = float(np.linalg.norm(high - low))
    radius = diagonal * args.agreement_fraction
    sources = [photometric, da3, map_points]
    neighbors, support = [], np.zeros(len(vggt), dtype=np.int16)
    for source in sources:
        distance, index = cKDTree(source).query(vggt, workers=-1)
        accepted = distance <= radius
        support += accepted
        paired = np.full_like(vggt, np.nan)
        paired[accepted] = source[index[accepted]]
        neighbors.append(paired)
    # Photometric refinement is derived from VGGT and therefore cannot alone
    # count as independent confirmation.  Keep only points also confirmed by
    # DA3 or MapAnything, with two total supporting sources.
    independent = np.isfinite(neighbors[1]).all(axis=1) | np.isfinite(neighbors[2]).all(axis=1)
    accepted = (support >= 2) & independent
    if int(accepted.sum()) < 5_000:
        raise RuntimeError(f"model consensus retained too few points: {int(accepted.sum())}")
    stack = np.stack([vggt, *neighbors])
    with np.errstate(invalid="ignore"):
        consensus = np.nanmedian(stack[:, accepted], axis=0)

    import open3d as o3d

    cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(consensus))
    cloud = cloud.voxel_down_sample(max(diagonal / 768.0, 1e-6))
    cloud.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=diagonal / 80.0, max_nn=48))
    cloud.orient_normals_consistent_tangent_plane(30)
    mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(cloud, depth=args.poisson_depth, scale=1.05, linear_fit=False)
    density = np.asarray(densities)
    mesh.remove_vertices_by_mask(density < np.quantile(density, 0.01))
    bounds = cloud.get_axis_aligned_bounding_box()
    bounds = bounds.scale(1.03, bounds.get_center())
    mesh = mesh.crop(bounds)
    mesh.compute_vertex_normals()
    clusters, triangles, _ = mesh.cluster_connected_triangles()
    labels, counts = np.asarray(clusters), np.asarray(triangles)
    if len(counts) > 1:
        mesh.remove_triangles_by_mask(labels != int(np.argmax(counts)))
        mesh.remove_unreferenced_vertices()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if not o3d.io.write_triangle_mesh(str(args.output), mesh):
        raise RuntimeError("failed to write consensus surface")
    points_path = args.output.with_suffix(".npz")
    np.savez_compressed(points_path, points=consensus.astype(np.float32), source_support=support[accepted])
    report = {
        "schema_version": 1,
        "stage": "vggt_photometric_da3_mapanything_consensus_surface",
        "status": "succeeded",
        "inputs": {"vggt":len(vggt),"photometric":len(photometric),"da3":len(da3),"mapanything":len(map_points)},
        "alignment": {"mapanything_scale":scale,"camera_center_error_p95":float(np.quantile(np.linalg.norm(scale * source_centers @ rotation + translation - target_centers, axis=1), 0.95))},
        "settings": {"stride":args.stride,"agreement_fraction":args.agreement_fraction,"agreement_radius":radius,"minimum_models":2,"independent_model_confirmation":True,"poisson_depth":args.poisson_depth,"included_frames":names,"global_taubin_smoothing":False},
        "retained_points": int(len(consensus)),
        "mesh_vertices": int(len(mesh.vertices)),
        "mesh_triangles": int(len(mesh.triangles)),
        "output": str(args.output.resolve()),
        "output_sha256": file_hash(args.output),
        "points": str(points_path.resolve()),
        "points_sha256": file_hash(points_path),
    }
    args.output.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
