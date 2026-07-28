"""Compare several watertight meshes on fixed disjoint VGGT silhouettes."""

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

try:
    from workers.calibrate_scale_from_silhouettes import mask_iou, scaled_camera
except ImportError:
    from calibrate_scale_from_silhouettes import mask_iou, scaled_camera


def file_hash(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest().upper()


def parse_named_path(value: str) -> tuple[str, Path]:
    name, separator, path = value.partition("=")
    if not separator or not name or not path:
        raise argparse.ArgumentTypeError("mesh must use NAME=PATH")
    return name, Path(path)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mesh", action="append", type=parse_named_path, required=True)
    parser.add_argument("--vggt-envelope", type=Path, required=True)
    parser.add_argument("--masks-dir", type=Path, required=True)
    parser.add_argument("--world-to-mesh-transform", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--render-size", type=int, default=256)
    parser.add_argument("--maximum-faces", type=int, default=60000)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"immutable output already exists: {args.output}")
    names = [name for name, _ in args.mesh]
    if len(names) != len(set(names)):
        raise ValueError("mesh names must be unique")

    import open3d as o3d
    import trimesh

    started = time.monotonic()
    run = PersistedVggtRun.load(args.vggt_envelope.resolve())
    masks_dir = args.masks_dir.resolve()
    transform_path = args.world_to_mesh_transform.resolve()
    transform_report = json.loads(transform_path.read_text(encoding="utf-8"))
    world_to_mesh = np.asarray(transform_report["alignment"]["matrix"], dtype=np.float64)
    if world_to_mesh.shape != (4, 4) or not np.all(np.isfinite(world_to_mesh)):
        raise ValueError("world-to-mesh transform must be a finite 4x4 matrix")
    mesh_to_world = np.linalg.inv(world_to_mesh)
    frame_data = []
    for index, frame in enumerate(run.frames):
        with Image.open(masks_dir / frame.frame_name) as image:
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
        frame_data.append(
            (
                frame.frame_name,
                "odd" if index % 2 == 0 else "even",
                scaled_camera(frame.camera, args.render_size),
                target,
            )
        )

    candidates = []
    rows = []
    for name, source_path in args.mesh:
        source = source_path.resolve()
        mesh = trimesh.load(source, force="mesh", process=True)
        if not mesh.is_watertight or not mesh.is_winding_consistent:
            raise RuntimeError(f"candidate {name} failed topology gate")
        vertices = np.asarray(mesh.vertices, dtype=np.float64)
        world_vertices = (
            np.c_[vertices, np.ones(len(vertices), dtype=np.float64)] @ mesh_to_world.T
        )[:, :3]
        legacy = o3d.geometry.TriangleMesh(
            o3d.utility.Vector3dVector(world_vertices),
            o3d.utility.Vector3iVector(np.asarray(mesh.faces)),
        )
        if len(mesh.faces) > args.maximum_faces:
            legacy = legacy.simplify_quadric_decimation(args.maximum_faces)
        tensor = o3d.t.geometry.TriangleMesh.from_legacy(legacy)
        scene = o3d.t.geometry.RaycastingScene()
        scene.add_triangles(tensor)
        values = {"odd": [], "even": []}
        for frame_name, split, camera, target in frame_data:
            rays = o3d.t.geometry.RaycastingScene.create_rays_pinhole(
                o3d.core.Tensor(camera.intrinsic.astype(np.float64)),
                o3d.core.Tensor(camera.world_to_camera.astype(np.float64)),
                camera.width,
                camera.height,
            )
            rendered = np.isfinite(scene.cast_rays(rays)["t_hit"].numpy())
            value = mask_iou(rendered, target)
            values[split].append(value)
            rows.append(
                {"candidate": name, "frame_name": frame_name, "split": split, "iou": value}
            )
        candidates.append(
            {
                "name": name,
                "path": str(source),
                "sha256": file_hash(source),
                "raster_faces": int(len(legacy.triangles)),
                "odd_iou_median": float(np.median(values["odd"])),
                "odd_iou_p10": float(np.quantile(values["odd"], 0.1)),
                "even_iou_median": float(np.median(values["even"])),
                "even_iou_p10": float(np.quantile(values["even"], 0.1)),
            }
        )

    report = {
        "schema_version": 1,
        "stage": "fixed_disjoint_silhouette_candidate_comparison",
        "status": "succeeded",
        "colmap_used": False,
        "pi3x_used": False,
        "settings": {
            "render_size": args.render_size,
            "maximum_faces": args.maximum_faces,
            "odd_split": "zero-based even frame indices",
            "even_split": "zero-based odd frame indices",
            "world_to_mesh_transform": str(transform_path),
            "world_to_mesh_transform_sha256": file_hash(transform_path),
        },
        "candidates": candidates,
        "frames": rows,
        "elapsed_seconds": time.monotonic() - started,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"candidates": candidates, "elapsed_seconds": report["elapsed_seconds"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
