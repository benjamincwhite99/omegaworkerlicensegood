"""Render matched CPU orthographic clay views with Open3D ray casting."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image


VIEW_AXES = {
    "x": (
        np.array([-1.0, 0.0, 0.0]),
        np.array([0.0, 1.0, 0.0]),
        np.array([0.0, 0.0, 1.0]),
    ),
    "y": (
        np.array([0.0, -1.0, 0.0]),
        np.array([-1.0, 0.0, 0.0]),
        np.array([0.0, 0.0, 1.0]),
    ),
    "z": (
        np.array([0.0, 0.0, -1.0]),
        np.array([1.0, 0.0, 0.0]),
        np.array([0.0, 1.0, 0.0]),
    ),
}


def load_mesh(path: Path, trimesh):
    if path.suffix.lower() != ".npz":
        return trimesh.load(path, force="mesh", process=True)
    payload = np.load(path)
    return trimesh.Trimesh(
        vertices=np.asarray(payload["vertices"]),
        faces=np.asarray(payload["faces"]),
        process=True,
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mesh", type=Path, required=True)
    parser.add_argument("--reference-bounds-mesh", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--views", nargs="+", choices=VIEW_AXES, default=["x", "z"])
    parser.add_argument("--size", type=int, default=768)
    parser.add_argument("--margin", type=float, default=0.08)
    args = parser.parse_args()
    if args.size < 128 or not 0 <= args.margin <= 0.5:
        raise ValueError("invalid render settings")

    import open3d as o3d
    import trimesh

    mesh = load_mesh(args.mesh, trimesh)
    bounds_mesh = load_mesh(args.reference_bounds_mesh or args.mesh, trimesh)
    legacy = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(np.asarray(mesh.vertices)),
        o3d.utility.Vector3iVector(np.asarray(mesh.faces)),
    )
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(legacy))
    bounds = np.asarray(bounds_mesh.bounds, dtype=np.float64)
    center = bounds.mean(axis=0)
    corners = np.array(
        [
            [x, y, z]
            for x in bounds[:, 0]
            for y in bounds[:, 1]
            for z in bounds[:, 2]
        ]
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)

    for view in args.views:
        direction, horizontal, vertical = VIEW_AXES[view]
        relative = corners - center
        half_width = np.max(np.abs(relative @ horizontal)) * (1.0 + args.margin)
        half_height = np.max(np.abs(relative @ vertical)) * (1.0 + args.margin)
        half_extent = max(half_width, half_height, 1e-6)
        coordinates = np.linspace(-half_extent, half_extent, args.size)
        xx, yy = np.meshgrid(coordinates, coordinates[::-1])
        distance = np.linalg.norm(bounds[1] - bounds[0])
        origins = (
            center
            - direction * distance
            + xx[..., None] * horizontal
            + yy[..., None] * vertical
        )
        directions = np.broadcast_to(direction, origins.shape)
        rays = np.concatenate((origins, directions), axis=-1).astype(np.float32)
        hits = scene.cast_rays(o3d.core.Tensor(rays))
        depth = hits["t_hit"].numpy()
        normals = hits["primitive_normals"].numpy()
        mask = np.isfinite(depth)
        light = -direction + 0.45 * horizontal + 0.7 * vertical
        light /= np.linalg.norm(light)
        diffuse = np.clip(np.abs(normals @ light), 0.0, 1.0)
        facing = np.clip(np.abs(normals @ direction), 0.0, 1.0)
        shade = 0.35 + 0.5 * diffuse + 0.15 * facing
        image = np.full((args.size, args.size, 3), 245.0, dtype=np.float32)
        clay = np.stack((shade * 214, shade * 205, shade * 190), axis=-1)
        image[mask] = clay[mask]
        Image.fromarray(np.clip(image, 0, 255).astype(np.uint8)).save(
            args.output_dir / f"{args.name}_{view}.png"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
