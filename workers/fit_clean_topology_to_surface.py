"""Fit a clean watertight topology to a measured surface with smooth 3D motion.

The carrier contributes every output vertex and face.  The target contributes
only closest-surface constraints.  A screened graph-Laplacian solve turns
those constraints into a globally smooth vector displacement field.  This
stage is production-blind and does not accept camera or COLMAP inputs.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


def file_hash(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest().upper()


def solve_screened_vectors(
    targets: np.ndarray,
    edges: np.ndarray,
    confidence: np.ndarray,
    *,
    data_weight: float,
    smoothness_weight: float,
    magnitude_weight: float,
    relative_tolerance: float = 1e-7,
    maximum_iterations: int = 1000,
) -> tuple[np.ndarray, list[int]]:
    """Solve one shared screened graph system for three displacement axes."""
    from scipy import sparse
    from scipy.sparse.linalg import cg

    targets = np.asarray(targets, dtype=np.float64)
    edges = np.asarray(edges, dtype=np.int64)
    confidence = np.asarray(confidence, dtype=np.float64)
    if targets.ndim != 2 or targets.shape[1] != 3:
        raise ValueError("targets must have shape (n, 3)")
    if confidence.shape != (len(targets),):
        raise ValueError("confidence must have shape (n,)")
    if edges.ndim != 2 or edges.shape[1] != 2:
        raise ValueError("edges must have shape (m, 2)")
    if (
        data_weight <= 0
        or smoothness_weight < 0
        or magnitude_weight <= 0
        or relative_tolerance <= 0
        or maximum_iterations < 1
        or np.any(confidence < 0)
        or not np.all(np.isfinite(targets))
        or not np.all(np.isfinite(confidence))
    ):
        raise ValueError("invalid screened-vector settings")

    count = len(targets)
    row = np.concatenate((edges[:, 0], edges[:, 1]))
    col = np.concatenate((edges[:, 1], edges[:, 0]))
    adjacency = sparse.coo_matrix(
        (np.ones(len(row), dtype=np.float64), (row, col)),
        shape=(count, count),
    ).tocsr()
    degree = np.asarray(adjacency.sum(axis=1)).ravel()
    mean_degree = max(float(degree.mean()), 1.0)
    laplacian = sparse.diags(degree) - adjacency
    system = (
        sparse.diags(data_weight * confidence + magnitude_weight)
        + (smoothness_weight / mean_degree) * laplacian
    )
    solved = np.empty_like(targets)
    iteration_counts: list[int] = []
    for axis in range(3):
        iterations = 0

        def count_iteration(_solution: np.ndarray) -> None:
            nonlocal iterations
            iterations += 1

        rhs = data_weight * confidence * targets[:, axis]
        solution, info = cg(
            system,
            rhs,
            rtol=relative_tolerance,
            atol=0.0,
            maxiter=maximum_iterations,
            callback=count_iteration,
        )
        if info != 0 or not np.all(np.isfinite(solution)):
            raise RuntimeError(
                f"screened vector solve failed: axis={axis}, cg_info={info}"
            )
        solved[:, axis] = solution
        iteration_counts.append(iterations)
    return solved, iteration_counts


def clip_vector_lengths(vectors: np.ndarray, maximum: float) -> np.ndarray:
    vectors = np.asarray(vectors, dtype=np.float64)
    lengths = np.linalg.norm(vectors, axis=1)
    scale = np.minimum(1.0, maximum / np.maximum(lengths, 1e-12))
    return vectors * scale[:, None]


def mesh_metrics(mesh) -> dict[str, object]:
    return {
        "vertices": int(len(mesh.vertices)),
        "triangles": int(len(mesh.faces)),
        "components": int(mesh.body_count),
        "watertight": bool(mesh.is_watertight),
        "winding_consistent": bool(mesh.is_winding_consistent),
        "area": float(mesh.area),
        "volume": float(mesh.volume),
        "extents": [float(value) for value in mesh.extents],
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--carrier", type=Path, required=True)
    parser.add_argument("--target-surface", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--maximum-match-distance", type=float, default=0.02)
    parser.add_argument("--minimum-normal-dot", type=float, default=0.35)
    parser.add_argument("--maximum-displacement", type=float, default=0.008)
    parser.add_argument("--data-weight", type=float, default=1.0)
    parser.add_argument("--smoothness-weight", type=float, default=100.0)
    parser.add_argument("--magnitude-weight", type=float, default=0.25)
    parser.add_argument("--relative-tolerance", type=float, default=1e-7)
    parser.add_argument("--maximum-iterations", type=int, default=1000)
    parser.add_argument("--minimum-carrier-triangles", type=int, default=1_000_000)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"immutable output already exists: {args.output}")
    if (
        args.maximum_match_distance <= 0
        or args.maximum_displacement <= 0
        or args.minimum_carrier_triangles < 10_000
        or not 0 <= args.minimum_normal_dot <= 1
    ):
        raise ValueError("invalid mapping settings")

    import open3d as o3d
    import trimesh

    carrier_path = args.carrier.resolve()
    target_path = args.target_surface.resolve()
    carrier = trimesh.load(carrier_path, force="mesh", process=True)
    target = trimesh.load(target_path, force="mesh", process=True)
    subdivision_iterations = 0
    if len(carrier.faces) < args.minimum_carrier_triangles:
        legacy_carrier = o3d.geometry.TriangleMesh(
            o3d.utility.Vector3dVector(np.asarray(carrier.vertices)),
            o3d.utility.Vector3iVector(np.asarray(carrier.faces)),
        )
        while len(legacy_carrier.triangles) < args.minimum_carrier_triangles:
            legacy_carrier = legacy_carrier.subdivide_midpoint(number_of_iterations=1)
            subdivision_iterations += 1
        carrier = trimesh.Trimesh(
            np.asarray(legacy_carrier.vertices), np.asarray(legacy_carrier.triangles), process=True
        )
    before = mesh_metrics(carrier)
    if not carrier.is_watertight or not carrier.is_winding_consistent:
        raise RuntimeError("carrier failed topology gate")

    target_legacy = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(np.asarray(target.vertices)),
        o3d.utility.Vector3iVector(np.asarray(target.faces)),
    )
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(target_legacy))
    vertices = np.asarray(carrier.vertices, dtype=np.float64)
    closest_result = scene.compute_closest_points(
        o3d.core.Tensor(vertices.astype(np.float32))
    )
    closest = closest_result["points"].numpy().astype(np.float64)
    primitive_ids = closest_result["primitive_ids"].numpy().astype(np.int64)

    triangles = np.asarray(target.triangles, dtype=np.float64)
    target_normals = np.cross(
        triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
    )
    normal_lengths = np.linalg.norm(target_normals, axis=1)
    target_normals = np.divide(
        target_normals,
        normal_lengths[:, None],
        out=np.zeros_like(target_normals),
        where=normal_lengths[:, None] > 1e-12,
    )
    carrier_normals = np.asarray(carrier.vertex_normals, dtype=np.float64)
    raw = closest - vertices
    distance = np.linalg.norm(raw, axis=1)
    normal_dot = np.abs(
        np.einsum("ij,ij->i", carrier_normals, target_normals[primitive_ids])
    )
    supported = (
        np.isfinite(distance)
        & (distance <= args.maximum_match_distance)
        & (normal_dot >= args.minimum_normal_dot)
    )
    supported_count = int(supported.sum())
    if supported_count < 1_000:
        raise RuntimeError(
            "target surface is not aligned to the carrier or has insufficient "
            f"support: {supported_count} matched vertices"
        )
    confidence = np.zeros(len(vertices), dtype=np.float64)
    distance_taper = np.clip(
        1.0 - distance / args.maximum_match_distance, 0.0, 1.0
    )
    confidence[supported] = (
        distance_taper[supported]
        * (normal_dot[supported] - args.minimum_normal_dot)
        / max(1.0 - args.minimum_normal_dot, 1e-12)
    )
    targets = np.zeros_like(raw)
    targets[supported] = clip_vector_lengths(
        raw[supported], args.maximum_displacement
    )
    displacement, cg_iterations = solve_screened_vectors(
        targets,
        np.asarray(carrier.edges_unique),
        confidence,
        data_weight=args.data_weight,
        smoothness_weight=args.smoothness_weight,
        magnitude_weight=args.magnitude_weight,
        relative_tolerance=args.relative_tolerance,
        maximum_iterations=args.maximum_iterations,
    )
    displacement = clip_vector_lengths(displacement, args.maximum_displacement)
    carrier.vertices = vertices + displacement
    after = mesh_metrics(carrier)
    if not carrier.is_watertight or not carrier.is_winding_consistent:
        raise RuntimeError("screened vector fit unexpectedly broke topology")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    carrier.export(temporary, file_type=args.output.suffix.lstrip(".").lower())
    temporary.replace(args.output)
    reloaded = trimesh.load(args.output, force="mesh", process=True)
    final = mesh_metrics(reloaded)
    if not reloaded.is_watertight or not reloaded.is_winding_consistent:
        args.output.unlink(missing_ok=True)
        raise RuntimeError("reloaded screened vector result failed topology gate")

    supported_lengths = np.linalg.norm(displacement[supported], axis=1)
    report = {
        "schema_version": 1,
        "stage": "screened_vector_fit_clean_topology_to_surface",
        "status": "succeeded",
        "colmap_used": False,
        "pi3x_used": False,
        "inputs": {
            "carrier": str(carrier_path),
            "carrier_sha256": file_hash(carrier_path),
            "target_surface": str(target_path),
            "target_surface_sha256": file_hash(target_path),
        },
        "settings": vars(args)
        | {
            "carrier": str(args.carrier),
            "target_surface": str(args.target_surface),
            "output": str(args.output),
        },
        "mapping": {
            "carrier_subdivision_iterations": subdivision_iterations,
            "supported_vertex_fraction": float(supported.mean()),
            "confidence_mean_supported": float(confidence[supported].mean()),
            "match_distance_p50": float(np.median(distance[supported])),
            "match_distance_p95": float(np.quantile(distance[supported], 0.95)),
            "raw_target_length_p95": float(
                np.quantile(np.linalg.norm(targets[supported], axis=1), 0.95)
            ),
            "displacement_length_p50": float(np.median(supported_lengths)),
            "displacement_length_p95": float(
                np.quantile(supported_lengths, 0.95)
            ),
            "displacement_length_max": float(supported_lengths.max()),
            "cg_iterations": cg_iterations,
        },
        "before": before,
        "after": after,
        "final_reload": final,
        "artifacts": {"output": str(args.output.resolve())},
    }
    args.output.with_suffix(".json").write_text(
        json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
