"""Align an independent mesh proposal to a trusted carrier without cameras.

The alignment is production-blind and uses only surface geometry. It searches
the 24 proper signed axis permutations, derives scale from robust PCA extents,
then runs scale-locked rigid ICP. It never permits a reflected result.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
import itertools
import json
from pathlib import Path
import time

import numpy as np
from scipy.spatial import cKDTree


def file_hash(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest().upper()


def proper_axis_permutations() -> list[np.ndarray]:
    matrices = []
    for permutation in itertools.permutations(range(3)):
        base = np.eye(3)[:, permutation]
        for signs in itertools.product((-1.0, 1.0), repeat=3):
            candidate = base @ np.diag(signs)
            if np.linalg.det(candidate) > 0.5:
                matrices.append(candidate)
    return matrices


def principal_basis(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    points = np.asarray(points, dtype=np.float64)
    center = np.median(points, axis=0)
    centered = points - center
    _, vectors = np.linalg.eigh(centered.T @ centered / len(centered))
    basis = vectors[:, ::-1]
    if np.linalg.det(basis) < 0:
        basis[:, -1] *= -1
    return center, basis


def initial_similarity(
    source: np.ndarray, target: np.ndarray, axis_map: np.ndarray
) -> np.ndarray:
    source_center, source_basis = principal_basis(source)
    target_center, target_basis = principal_basis(target)
    source_radius = np.median(np.linalg.norm(source - source_center, axis=1))
    target_radius = np.median(np.linalg.norm(target - target_center, axis=1))
    scale = target_radius / max(source_radius, 1e-12)
    rotation = target_basis @ axis_map.T @ source_basis.T
    transform = np.eye(4)
    transform[:3, :3] = scale * rotation
    transform[:3, 3] = target_center - scale * rotation @ source_center
    return transform


def transform_points(points: np.ndarray, transform: np.ndarray) -> np.ndarray:
    return points @ transform[:3, :3].T + transform[:3, 3]


def surface_distances(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    a_to_b = cKDTree(b).query(a, workers=-1)[0]
    b_to_a = cKDTree(a).query(b, workers=-1)[0]
    diagonal = float(np.linalg.norm(np.ptp(b, axis=0)))
    return {
        "source_to_carrier_p50_fraction_diagonal": float(np.median(a_to_b) / diagonal),
        "source_to_carrier_p95_fraction_diagonal": float(np.quantile(a_to_b, 0.95) / diagonal),
        "carrier_to_source_p50_fraction_diagonal": float(np.median(b_to_a) / diagonal),
        "carrier_to_source_p95_fraction_diagonal": float(np.quantile(b_to_a, 0.95) / diagonal),
        "symmetric_mean_fraction_diagonal": float((a_to_b.mean() + b_to_a.mean()) / (2 * diagonal)),
    }


def mesh_metrics(mesh) -> dict[str, object]:
    return {
        "vertices": int(len(mesh.vertices)),
        "triangles": int(len(mesh.faces)),
        "components": int(mesh.body_count),
        "watertight": bool(mesh.is_watertight),
        "winding_consistent": bool(mesh.is_winding_consistent),
        "extents": [float(value) for value in mesh.extents],
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--carrier", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--search-samples", type=int, default=3000)
    parser.add_argument("--final-samples", type=int, default=30000)
    parser.add_argument("--evaluation-samples", type=int, default=100000)
    parser.add_argument("--search-iterations", type=int, default=30)
    parser.add_argument("--final-iterations", type=int, default=100)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"immutable output already exists: {args.output}")
    if min(args.search_samples, args.final_samples, args.evaluation_samples) < 500:
        raise ValueError("alignment sample counts are too small")

    import trimesh

    started = time.monotonic()
    np.random.seed(71)
    source_path, carrier_path = args.source.resolve(), args.carrier.resolve()
    source = trimesh.load(source_path, force="mesh", process=True)
    carrier = trimesh.load(carrier_path, force="mesh", process=True)
    source_search, _ = trimesh.sample.sample_surface(source, args.search_samples)
    carrier_search, _ = trimesh.sample.sample_surface(carrier, args.search_samples)

    candidates = []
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
        candidates.append(
            {
                "axis_index": axis_index,
                "cost": float(cost / len(source_search)),
                "determinant": determinant,
                "matrix": matrix,
            }
        )
    valid = [item for item in candidates if item["determinant"] > 0]
    if not valid:
        raise RuntimeError("all alignment candidates reflected the proposal")
    best = min(valid, key=lambda item: item["cost"])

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
    determinant = float(np.linalg.det(final_matrix[:3, :3]))
    if determinant <= 0:
        raise RuntimeError("final alignment unexpectedly reflected the proposal")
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
        "stage": "geometry_only_proposal_to_carrier_alignment",
        "status": "succeeded",
        "colmap_used": False,
        "inputs": {
            "source": str(source_path),
            "source_sha256": file_hash(source_path),
            "carrier": str(carrier_path),
            "carrier_sha256": file_hash(carrier_path),
        },
        "settings": vars(args)
        | {
            "source": str(source_path),
            "carrier": str(carrier_path),
            "output": str(args.output.resolve()),
            "orientation_candidates": len(candidates),
            "reflection_allowed": False,
        },
        "search": {
            "best_axis_index": best["axis_index"],
            "best_cost_per_point": best["cost"],
            "candidate_costs": [
                {key: value for key, value in item.items() if key != "matrix"}
                for item in candidates
            ],
        },
        "alignment": {
            "matrix": final_matrix.tolist(),
            "determinant": determinant,
            "final_cost_per_point": float(final_cost / len(source_final)),
        },
        "surface_distance": surface_distances(aligned_points, carrier_points),
        "source": mesh_metrics(source),
        "carrier": mesh_metrics(carrier),
        "aligned": mesh_metrics(reloaded),
        "elapsed_seconds": time.monotonic() - started,
    }
    args.output.with_suffix(".json").write_text(
        json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
