"""Attach thin, independently supported donor regions to a trusted carrier.

Each selected region becomes a small watertight implicit tube joined to its
nearest carrier vertex.  The final manifold union changes topology locally;
it never reconstructs or voxelizes the full carrier.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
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


def patch_shape_metrics(points: np.ndarray) -> tuple[float, float]:
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < 3:
        raise ValueError("patch points must be Nx3 with at least three rows")
    centered = points - points.mean(axis=0)
    eigenvalues = np.linalg.eigvalsh(centered.T @ centered / len(points))[::-1]
    elongation = float(eigenvalues[0] / max(eigenvalues[1], 1e-12))
    flatness = float(eigenvalues[1] / max(eigenvalues[2], 1e-12))
    return elongation, flatness


def select_patch_ids(
    patch_ids: np.ndarray,
    points: np.ndarray,
    soft_support: np.ndarray,
    distance_to_base: np.ndarray,
    *,
    minimum_points: int,
    minimum_elongation: float,
    minimum_soft_support: float,
    maximum_gap: float,
) -> tuple[list[int], list[dict[str, object]]]:
    rows = []
    selected_ids = []
    for patch_id in np.unique(patch_ids):
        chosen = patch_ids == patch_id
        elongation, flatness = patch_shape_metrics(points[chosen])
        soft_median = float(np.median(soft_support[chosen]))
        gap_median = float(np.median(distance_to_base[chosen]))
        accepted = (
            int(chosen.sum()) >= minimum_points
            and elongation >= minimum_elongation
            and soft_median >= minimum_soft_support
            and gap_median <= maximum_gap
        )
        if accepted:
            selected_ids.append(int(patch_id))
        rows.append(
            {
                "patch_id": int(patch_id),
                "points": int(chosen.sum()),
                "elongation": elongation,
                "flatness": flatness,
                "soft_support_median": soft_median,
                "gap_median": gap_median,
                "selected": accepted,
            }
        )
    rows.sort(key=lambda row: (not row["selected"], -row["soft_support_median"]))
    return selected_ids, rows


def line_samples(start: np.ndarray, stop: np.ndarray, spacing: float) -> np.ndarray:
    distance = float(np.linalg.norm(stop - start))
    count = max(2, int(np.ceil(distance / spacing)) + 1)
    return np.linspace(start, stop, count)


def principal_segment_samples(
    points: np.ndarray,
    spacing: float,
    *,
    endpoint_quantile: float = 0.05,
) -> np.ndarray:
    """Fit a robust straight centerline to an elongated sparse track patch."""

    points = np.asarray(points, dtype=np.float64)
    if (
        points.ndim != 2
        or points.shape[1] != 3
        or len(points) < 3
        or spacing <= 0
        or not 0 <= endpoint_quantile < 0.5
    ):
        raise ValueError("invalid principal-segment inputs")
    origin = np.median(points, axis=0)
    centered = points - origin
    _, vectors = np.linalg.eigh(centered.T @ centered / len(points))
    axis = vectors[:, -1]
    projection = centered @ axis
    low, high = np.quantile(
        projection, (endpoint_quantile, 1.0 - endpoint_quantile)
    )
    return line_samples(origin + low * axis, origin + high * axis, spacing)


def principal_axis(points: np.ndarray) -> np.ndarray:
    """Return a deterministic principal direction for an elongated patch."""

    centered = np.asarray(points, dtype=np.float64) - np.mean(points, axis=0)
    _, vectors = np.linalg.eigh(centered.T @ centered / len(centered))
    axis = vectors[:, -1]
    # Eigenvectors are sign-ambiguous; fixing the dominant coordinate makes the
    # audited profile reproducible across otherwise identical numerical runs.
    if axis[int(np.argmax(np.abs(axis)))] < 0:
        axis = -axis
    return axis


def tapered_elliptical_profile(
    patch_points: np.ndarray,
    centerline: np.ndarray,
    base_radius: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Estimate a tapered elliptical sweep directly from donor-point support.

    The long direction follows the PCA centerline.  For every centerline sample
    we retain robust transverse evidence from its nearest donor points, bounded
    around the sampling-derived radius so sparse outliers cannot create a horn.
    """

    if base_radius <= 0 or len(centerline) < 2:
        raise ValueError("tapered profile needs a positive radius and centerline")
    axis = principal_axis(centerline)
    # Construct a stable orthonormal plane perpendicular to the sweep axis.
    helper = np.array([1.0, 0.0, 0.0])
    if abs(float(helper @ axis)) > 0.9:
        helper = np.array([0.0, 1.0, 0.0])
    first = helper - axis * float(helper @ axis)
    first /= np.linalg.norm(first)
    second = np.cross(axis, first)
    transverse_basis = np.column_stack((first, second))

    nearest = cKDTree(centerline).query(patch_points, workers=-1)[1]
    radii = np.empty((len(centerline), 2), dtype=np.float64)
    fallback = np.array([base_radius, base_radius], dtype=np.float64)
    for index, sample in enumerate(centerline):
        offsets = patch_points[nearest == index] - sample
        if len(offsets) < 2:
            radii[index] = fallback
            continue
        transverse = np.abs(offsets @ transverse_basis)
        # Median absolute evidence is deliberately conservative; the multiplier
        # captures the observed band while the bounds reject unsupported bulges.
        observed = 1.75 * np.median(transverse, axis=0)
        radii[index] = np.clip(observed, base_radius * 0.45, base_radius * 1.5)
    return radii, transverse_basis, axis


def overlap_anchor(
    donor_anchor: np.ndarray,
    carrier_anchor: np.ndarray,
    overlap: float,
) -> np.ndarray:
    """Move the bridge endpoint past the surface anchor toward carrier interior."""

    donor_anchor = np.asarray(donor_anchor, dtype=np.float64)
    carrier_anchor = np.asarray(carrier_anchor, dtype=np.float64)
    direction = carrier_anchor - donor_anchor
    distance = float(np.linalg.norm(direction))
    if overlap <= 0 or distance <= 1e-12:
        return carrier_anchor.copy()
    return carrier_anchor + direction * (overlap / distance)


def closest_surface_points(mesh, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return exact closest triangle points using Open3D's raycasting scene."""

    import open3d as o3d

    legacy = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(np.asarray(mesh.vertices, dtype=np.float64)),
        o3d.utility.Vector3iVector(np.asarray(mesh.faces, dtype=np.int32)),
    )
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(legacy))
    query = o3d.core.Tensor(np.asarray(points, dtype=np.float32))
    closest = scene.compute_closest_points(query)["points"].numpy().astype(np.float64)
    distances = np.linalg.norm(np.asarray(points, dtype=np.float64) - closest, axis=1)
    return closest, distances


def select_anchor_indices(
    points: np.ndarray,
    distances: np.ndarray,
    mode: str,
) -> list[int]:
    """Select one nearest anchor or both endpoints of the principal centerline."""

    points = np.asarray(points, dtype=np.float64)
    distances = np.asarray(distances, dtype=np.float64)
    if mode == "nearest":
        return [int(np.argmin(distances))]
    if mode != "pca_endpoints":
        raise ValueError(f"unsupported anchor mode: {mode}")
    centered = points - points.mean(axis=0)
    _, vectors = np.linalg.eigh(centered.T @ centered / len(points))
    projection = centered @ vectors[:, -1]
    return sorted({int(np.argmin(projection)), int(np.argmax(projection))})


def implicit_tube_mesh(points: np.ndarray, radius: float, voxel_size: float):
    """Return a watertight marching-cubes union of equal-radius point balls."""

    from skimage.measure import marching_cubes
    import trimesh

    points = np.asarray(points, dtype=np.float64)
    if radius <= 0 or voxel_size <= 0 or voxel_size >= radius:
        raise ValueError("tube voxel size must be positive and smaller than radius")
    padding = radius + 2.5 * voxel_size
    low = points.min(axis=0) - padding
    high = points.max(axis=0) + padding
    dimensions = np.ceil((high - low) / voxel_size).astype(np.int64) + 1
    if int(np.prod(dimensions)) > 12_000_000:
        raise RuntimeError(f"local tube grid is unexpectedly large: {dimensions.tolist()}")
    indices = np.indices(tuple(dimensions), dtype=np.float32)
    grid_points = np.moveaxis(indices, 0, -1).reshape(-1, 3) * voxel_size + low
    distances = cKDTree(points).query(grid_points, workers=-1)[0]
    occupancy = (distances <= radius).reshape(tuple(dimensions))
    if not occupancy.any():
        raise RuntimeError("implicit tube occupancy is empty")
    vertices, faces, _, _ = marching_cubes(
        occupancy.astype(np.uint8),
        level=0.5,
        spacing=(voxel_size, voxel_size, voxel_size),
        allow_degenerate=False,
    )
    vertices += low
    mesh = trimesh.Trimesh(vertices, faces, process=True)
    trimesh.repair.fix_normals(mesh)
    if not mesh.is_watertight or not mesh.is_winding_consistent:
        raise RuntimeError("local implicit tube failed topology gate")
    return mesh, dimensions


def tapered_elliptical_sweep_mesh(
    centerline: np.ndarray,
    radii: np.ndarray,
    transverse_basis: np.ndarray,
    axis: np.ndarray,
    voxel_size: float,
):
    """Create a watertight local implicit union of tapered elliptical sections."""

    from skimage.measure import marching_cubes
    import trimesh

    centerline = np.asarray(centerline, dtype=np.float64)
    radii = np.asarray(radii, dtype=np.float64)
    if radii.shape != (len(centerline), 2) or np.any(radii <= 0):
        raise ValueError("elliptical sweep radii must be Nx2 positive values")
    axial_radius = max(float(np.median(np.linalg.norm(np.diff(centerline, axis=0), axis=1))), voxel_size) * 1.1
    maximum_radius = float(np.max(radii))
    padding = maximum_radius + axial_radius + 2.5 * voxel_size
    low = centerline.min(axis=0) - padding
    high = centerline.max(axis=0) + padding
    dimensions = np.ceil((high - low) / voxel_size).astype(np.int64) + 1
    if int(np.prod(dimensions)) > 12_000_000:
        raise RuntimeError(f"local elliptical sweep grid is unexpectedly large: {dimensions.tolist()}")
    indices = np.indices(tuple(dimensions), dtype=np.float32)
    grid_points = np.moveaxis(indices, 0, -1).reshape(-1, 3) * voxel_size + low
    _, nearest = cKDTree(centerline).query(grid_points, workers=-1)
    offset = grid_points - centerline[nearest]
    longitudinal = offset @ axis
    cross = offset @ transverse_basis
    local_radii = radii[nearest]
    field = (
        (longitudinal / axial_radius) ** 2
        + (cross[:, 0] / local_radii[:, 0]) ** 2
        + (cross[:, 1] / local_radii[:, 1]) ** 2
    )
    occupancy = (field <= 1.0).reshape(tuple(dimensions))
    if not occupancy.any():
        raise RuntimeError("local elliptical sweep occupancy is empty")
    vertices, faces, _, _ = marching_cubes(
        occupancy.astype(np.uint8), level=0.5,
        spacing=(voxel_size, voxel_size, voxel_size), allow_degenerate=False,
    )
    vertices += low
    mesh = trimesh.Trimesh(vertices, faces, process=True)
    trimesh.repair.fix_normals(mesh)
    if not mesh.is_watertight or not mesh.is_winding_consistent:
        raise RuntimeError("local elliptical sweep failed topology gate")
    return mesh, dimensions


def mesh_metrics(mesh) -> dict[str, object]:
    return {
        "vertices": int(len(mesh.vertices)),
        "triangles": int(len(mesh.faces)),
        "components": int(mesh.body_count),
        "watertight": bool(mesh.is_watertight),
        "winding_consistent": bool(mesh.is_winding_consistent),
        "area": float(mesh.area),
        "volume": float(mesh.volume),
        "extents": mesh.extents.tolist(),
    }


def passes_final_topology_gate(mesh) -> bool:
    return bool(
        mesh.is_watertight
        and mesh.is_winding_consistent
        and mesh.body_count == 1
    )


def materially_changes_mesh(before, after) -> bool:
    volume_tolerance = max(abs(float(before.volume)) * 1e-9, 1e-12)
    area_tolerance = max(abs(float(before.area)) * 1e-9, 1e-12)
    return bool(
        abs(float(after.volume) - float(before.volume)) > volume_tolerance
        or abs(float(after.area) - float(before.area)) > area_tolerance
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--carrier", type=Path, required=True)
    parser.add_argument("--donor-patches", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--minimum-points", type=int, default=30)
    parser.add_argument("--minimum-elongation", type=float, default=3.0)
    parser.add_argument("--minimum-soft-support", type=float, default=0.70)
    parser.add_argument("--maximum-gap-fraction", type=float, default=0.031)
    parser.add_argument("--radius-spacing-multiplier", type=float, default=1.25)
    parser.add_argument("--minimum-radius-fraction", type=float, default=0.0015)
    parser.add_argument("--maximum-radius-fraction", type=float, default=0.004)
    parser.add_argument("--voxels-per-radius", type=float, default=2.5)
    parser.add_argument(
        "--patch-geometry",
        choices=("points", "pca_segment", "tapered_elliptical"),
        default="points",
        help="union raw point balls or one robust principal-axis segment",
    )
    parser.add_argument("--anchor-overlap-radius-multiplier", type=float, default=0.0)
    parser.add_argument(
        "--anchor-target",
        choices=("vertex", "surface"),
        default="vertex",
        help="attach to the nearest vertex or exact nearest carrier surface",
    )
    parser.add_argument(
        "--anchor-mode",
        choices=("nearest", "pca_endpoints"),
        default="nearest",
        help="use one closest bridge or bridge both principal-axis endpoints",
    )
    parser.add_argument(
        "--tube-component-policy",
        choices=("all", "attached_only"),
        default="all",
        help="union every tube body together or retain only manifold-attached bodies",
    )
    parser.add_argument("--patch-id", type=int, action="append")
    parser.add_argument("--selection-only", action="store_true")
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(f"immutable output already exists: {args.output_dir}")
    if (
        args.minimum_points < 3
        or args.voxels_per_radius <= 1
        or args.anchor_overlap_radius_multiplier < 0
    ):
        raise ValueError("invalid local attachment settings")

    import trimesh

    started = time.monotonic()
    carrier_path = args.carrier.resolve()
    carrier = trimesh.load(carrier_path, force="mesh", process=True)
    if not carrier.is_watertight or not carrier.is_winding_consistent:
        raise RuntimeError("carrier failed topology gate")
    carrier_vertices = np.asarray(carrier.vertices, dtype=np.float64)
    low, high = np.quantile(carrier_vertices, (0.01, 0.99), axis=0)
    diagonal = float(np.linalg.norm(high - low))

    with np.load(args.donor_patches.resolve()) as payload:
        points = np.asarray(payload["points"], dtype=np.float64)
        patch_ids = np.asarray(payload["patch_id"], dtype=np.int32)
        soft = np.asarray(payload["mapanything_soft_support"], dtype=np.float64)
        distance_to_base = np.asarray(payload["distance_to_base"], dtype=np.float64)

    maximum_gap = diagonal * args.maximum_gap_fraction
    selected_ids, patch_rows = select_patch_ids(
        patch_ids,
        points,
        soft,
        distance_to_base,
        minimum_points=args.minimum_points,
        minimum_elongation=args.minimum_elongation,
        minimum_soft_support=args.minimum_soft_support,
        maximum_gap=maximum_gap,
    )
    if args.patch_id:
        requested = set(args.patch_id)
        selected_ids = [patch_id for patch_id in selected_ids if patch_id in requested]
    if not selected_ids:
        raise RuntimeError("no supported thin patches passed the attachment gates")
    if args.selection_only:
        args.output_dir.mkdir(parents=True)
        report = {
            "schema_version": 1,
            "stage": "select_supported_local_tubes",
            "status": "succeeded",
            "colmap_used": False,
            "pi3x_used": False,
            "selection": {
                "base_diagonal": diagonal,
                "selected_patch_ids": selected_ids,
                "selected_patch_count": len(selected_ids),
                "all_patches": patch_rows,
            },
        }
        (args.output_dir / "selection_report.json").write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8"
        )
        print(json.dumps(report["selection"], indent=2))
        return 0

    carrier_tree = cKDTree(carrier_vertices)
    local_meshes = []
    local_radii = []
    attachment_rows = []
    for patch_id in selected_ids:
        chosen = patch_ids == patch_id
        patch_points = points[chosen]
        neighbor_distances = cKDTree(patch_points).query(patch_points, k=2, workers=-1)[0][:, 1]
        spacing = float(np.median(neighbor_distances[neighbor_distances > 0]))
        radius = float(
            np.clip(
                spacing * args.radius_spacing_multiplier,
                diagonal * args.minimum_radius_fraction,
                diagonal * args.maximum_radius_fraction,
            )
        )
        geometry_points = patch_points
        profile = None
        if args.patch_geometry in ("pca_segment", "tapered_elliptical"):
            geometry_points = principal_segment_samples(
                patch_points, radius * 0.55
            )
        if args.patch_geometry == "tapered_elliptical":
            profile = tapered_elliptical_profile(patch_points, geometry_points, radius)
        if args.anchor_target == "surface":
            carrier_anchors, donor_to_carrier = closest_surface_points(
                carrier, geometry_points
            )
        else:
            donor_to_carrier, carrier_indices = carrier_tree.query(
                geometry_points, workers=-1
            )
            carrier_anchors = carrier_vertices[carrier_indices]
        anchor_indices = select_anchor_indices(
            geometry_points,
            donor_to_carrier,
            args.anchor_mode,
        )
        bridges = []
        anchor_rows = []
        for anchor_index in anchor_indices:
            anchor_donor = geometry_points[anchor_index]
            anchor_carrier = carrier_anchors[anchor_index]
            bridge_stop = overlap_anchor(
                anchor_donor,
                anchor_carrier,
                radius * args.anchor_overlap_radius_multiplier,
            )
            bridges.append(line_samples(anchor_donor, bridge_stop, radius * 0.55))
            anchor_rows.append(
                {
                    "patch_point_index": anchor_index,
                    "gap": float(donor_to_carrier[anchor_index]),
                    "donor": anchor_donor.tolist(),
                    "carrier": anchor_carrier.tolist(),
                    "bridge_stop": bridge_stop.tolist(),
                }
            )
        tube_points = np.concatenate((geometry_points, *bridges))
        if profile is None:
            tube, dimensions = implicit_tube_mesh(
                tube_points, radius, radius / args.voxels_per_radius
            )
        else:
            radii, transverse_basis, axis = profile
            bridge_radii = np.repeat(radii[anchor_indices], [len(bridge) for bridge in bridges], axis=0)
            tube, dimensions = tapered_elliptical_sweep_mesh(
                tube_points,
                np.concatenate((radii, bridge_radii)),
                transverse_basis,
                axis,
                radius / args.voxels_per_radius,
            )
        local_meshes.append(tube)
        local_radii.append(radius)
        attachment_rows.append(
            {
                "patch_id": patch_id,
                "points": int(len(patch_points)),
                "geometry_points": int(len(geometry_points)),
                "patch_geometry": args.patch_geometry,
                "spacing": spacing,
                "radius": radius,
                "profile_radii": None if profile is None else profile[0].tolist(),
                "anchor_gap": float(min(row["gap"] for row in anchor_rows)),
                "anchor_target": args.anchor_target,
                "anchor_mode": args.anchor_mode,
                "anchors": anchor_rows,
                "anchor_overlap": radius * args.anchor_overlap_radius_multiplier,
                "grid_dimensions": dimensions.tolist(),
                "tube": mesh_metrics(tube),
            }
        )

    component_rows = []
    if args.tube_component_policy == "attached_only":
        union = carrier
        components = []
        for local_mesh, local_radius in zip(local_meshes, local_radii, strict=True):
            components.extend(
                (component, local_radius)
                for component in local_mesh.split(only_watertight=True)
            )
        components.sort(key=lambda item: len(item[0].faces), reverse=True)
        for component_index, (component, component_radius) in enumerate(components):
            bridge_gap = None
            try:
                component_vertices = np.asarray(component.vertices, dtype=np.float64)
                surface_anchors, surface_distances = closest_surface_points(
                    carrier, component_vertices
                )
                bridge_index = int(np.argmin(surface_distances))
                bridge_gap = float(surface_distances[bridge_index])
                bridge_start = component_vertices[bridge_index]
                bridge_stop = overlap_anchor(
                    bridge_start,
                    surface_anchors[bridge_index],
                    component_radius * args.anchor_overlap_radius_multiplier,
                )
                bridge_points = line_samples(
                    bridge_start, bridge_stop, component_radius * 0.55
                )
                bridge_mesh, _ = implicit_tube_mesh(
                    bridge_points,
                    component_radius,
                    component_radius / args.voxels_per_radius,
                )
                attached_component = trimesh.boolean.union(
                    [component, bridge_mesh], engine="manifold", check_volume=True
                )
                if isinstance(attached_component, list):
                    attached_component = trimesh.util.concatenate(attached_component)
                trial = trimesh.boolean.union(
                    [union, attached_component], engine="manifold", check_volume=True
                )
                if isinstance(trial, list):
                    trial = trimesh.util.concatenate(trial)
                trial = trimesh.Trimesh(trial.vertices, trial.faces, process=True)
                trimesh.repair.fix_normals(trial)
                accepted = passes_final_topology_gate(trial) and materially_changes_mesh(
                    union, trial
                )
                error = None
            except Exception as exc:  # Manifold rejects invalid local contacts.
                trial = None
                accepted = False
                error = f"{type(exc).__name__}: {exc}"
            component_rows.append(
                {
                    "component_index": component_index,
                    "triangles": int(len(component.faces)),
                    "radius": component_radius,
                    "bridge_gap": bridge_gap,
                    "accepted": accepted,
                    "error": error,
                }
            )
            if accepted:
                union = trial
        if not any(row["accepted"] for row in component_rows):
            raise RuntimeError(
                "no tube components formed a material manifold attachment: "
                f"{component_rows}"
            )
    else:
        combined_tubes = trimesh.boolean.union(
            local_meshes, engine="manifold", check_volume=True
        )
        if isinstance(combined_tubes, list):
            combined_tubes = trimesh.util.concatenate(combined_tubes)
        union = trimesh.boolean.union(
            [carrier, combined_tubes], engine="manifold", check_volume=True
        )
        if isinstance(union, list):
            union = trimesh.util.concatenate(union)
        union = trimesh.Trimesh(union.vertices, union.faces, process=True)
        trimesh.repair.fix_normals(union)
    if not passes_final_topology_gate(union):
        raise RuntimeError(
            f"local tube union failed final topology gate: {mesh_metrics(union)}"
        )

    args.output_dir.mkdir(parents=True)
    output_path = args.output_dir / "carrier_local_tubes_native.ply"
    union.export(output_path)
    report = {
        "schema_version": 1,
        "stage": "attach_supported_local_tubes",
        "status": "succeeded",
        "colmap_used": False,
        "inputs": {
            "carrier": str(carrier_path),
            "carrier_sha256": file_hash(carrier_path),
            "donor_patches": str(args.donor_patches.resolve()),
            "donor_patches_sha256": file_hash(args.donor_patches.resolve()),
        },
        "settings": {
            "minimum_points": args.minimum_points,
            "minimum_elongation": args.minimum_elongation,
            "minimum_soft_support": args.minimum_soft_support,
            "maximum_gap_fraction": args.maximum_gap_fraction,
            "radius_spacing_multiplier": args.radius_spacing_multiplier,
            "minimum_radius_fraction": args.minimum_radius_fraction,
            "maximum_radius_fraction": args.maximum_radius_fraction,
            "voxels_per_radius": args.voxels_per_radius,
            "patch_geometry": args.patch_geometry,
            "anchor_overlap_radius_multiplier": args.anchor_overlap_radius_multiplier,
            "anchor_target": args.anchor_target,
            "anchor_mode": args.anchor_mode,
            "tube_component_policy": args.tube_component_policy,
            "explicit_patch_ids": args.patch_id,
        },
        "selection": {
            "base_diagonal": diagonal,
            "selected_patch_ids": selected_ids,
            "selected_patch_count": len(selected_ids),
            "all_patches": patch_rows,
        },
        "attachments": attachment_rows,
        "component_unions": component_rows,
        "before": mesh_metrics(carrier),
        "after": mesh_metrics(union),
        "artifacts": {"native_mesh": str(output_path.resolve())},
        "elapsed_seconds": time.monotonic() - started,
    }
    (args.output_dir / "report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "status": "succeeded",
                "selected_patch_ids": selected_ids,
                "before": report["before"],
                "after": report["after"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
