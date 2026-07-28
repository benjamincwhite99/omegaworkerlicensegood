"""Retessellate, validate, and normalize a VGGT-native mesh without COLMAP."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import time


def file_hash(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest().upper()


def metrics(mesh) -> dict[str, object]:
    return {
        "vertices": int(len(mesh.vertices)),
        "triangles": int(len(mesh.faces)),
        "watertight": bool(mesh.is_watertight),
        "winding_consistent": bool(mesh.is_winding_consistent),
        "components": int(mesh.body_count),
        "area": float(mesh.area),
        "volume": float(mesh.volume),
        "extents": [float(value) for value in mesh.extents],
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--native-output", type=Path, required=True)
    parser.add_argument("--target-triangles", type=int, default=500_000)
    parser.add_argument("--target-max-extent", type=float, default=1.0)
    args = parser.parse_args()
    if args.target_triangles < 10_000 or args.target_max_extent <= 0:
        raise ValueError("invalid export target")

    import open3d as o3d
    import trimesh

    started = time.monotonic()
    source = args.input.resolve()
    mesh = trimesh.load(source, force="mesh", process=True)
    before = metrics(mesh)
    if not mesh.is_watertight or not mesh.is_winding_consistent:
        raise RuntimeError("native input must be watertight and winding-consistent")
    legacy = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(mesh.vertices),
        o3d.utility.Vector3iVector(mesh.faces),
    )
    if len(legacy.triangles) < args.target_triangles:
        raise RuntimeError(
            "detail profile requires an already detailed input mesh; "
            f"{len(legacy.triangles)} triangles is below {args.target_triangles}"
        )
    if len(legacy.triangles) > args.target_triangles:
        reduced = legacy.simplify_quadric_decimation(args.target_triangles)
        legacy = reduced
    mesh = trimesh.Trimesh(
        vertices=legacy.vertices,
        faces=legacy.triangles,
        process=True,
    )
    trimesh.repair.fill_holes(mesh)
    if not mesh.is_watertight or mesh.body_count != 1:
        raise RuntimeError("retessellation would require prohibited topology repair")
    meshfix_used = False
    trimesh.repair.fix_normals(mesh)
    native = metrics(mesh)
    if not mesh.is_watertight or not mesh.is_winding_consistent:
        raise RuntimeError("native retessellated mesh failed topology gate")
    if len(mesh.faces) != args.target_triangles:
        raise RuntimeError(
            "native retessellation missed exact triangle target: "
            f"{len(mesh.faces)} != {args.target_triangles}"
        )

    native_output = args.native_output.resolve()
    native_output.parent.mkdir(parents=True, exist_ok=True)
    mesh.export(native_output)
    normalized = mesh.copy()
    scale = args.target_max_extent / float(max(normalized.extents))
    normalized.apply_scale(scale)
    low, high = normalized.bounds
    normalized.apply_translation((-(low[0] + high[0]) / 2, -(low[1] + high[1]) / 2, -low[2]))
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    normalized.export(temporary, file_type="stl")
    temporary.replace(output)
    reloaded = trimesh.load(output, force="mesh", process=True)
    final = metrics(reloaded)
    if not reloaded.is_watertight or not reloaded.is_winding_consistent:
        output.unlink(missing_ok=True)
        raise RuntimeError("normalized STL failed reload topology gate")
    report = {
        "schema_version": 1,
        "stage": "export_printable_vggt_native",
        "status": "succeeded",
        "colmap_used": False,
        "input": str(source),
        "input_sha256": file_hash(source),
        "native_output": str(native_output),
        "native_output_sha256": file_hash(native_output),
        "output": str(output),
        "output_sha256": file_hash(output),
        "settings": {
            "target_triangles": args.target_triangles,
            "target_max_extent": args.target_max_extent,
        },
        "retessellation": {"midpoint_subdivision_iterations": 0, "detail_generated_by_export": False},
        "repair": {"meshfix_used": meshfix_used},
        "normalization_scale": scale,
        "before": before,
        "native": native,
        "final_reload": final,
        "elapsed_seconds": time.monotonic() - started,
    }
    output.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
