from __future__ import annotations

import numpy as np

from workers.attach_supported_tubes import (
    closest_surface_points,
    line_samples,
    overlap_anchor,
    materially_changes_mesh,
    patch_shape_metrics,
    passes_final_topology_gate,
    principal_segment_samples,
    tapered_elliptical_profile,
    select_anchor_indices,
    select_patch_ids,
)


def test_patch_shape_metrics_detects_elongation() -> None:
    x = np.linspace(0.0, 1.0, 20)
    points = np.column_stack((x, 0.01 * np.sin(x), 0.01 * np.cos(x)))
    elongation, _ = patch_shape_metrics(points)
    assert elongation > 100


def test_select_patch_ids_applies_independent_gates() -> None:
    patch_ids = np.repeat([1, 2], 4)
    first = np.column_stack((np.arange(4), np.zeros(4), np.zeros(4)))
    second = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]])
    selected, _ = select_patch_ids(
        patch_ids,
        np.vstack((first, second)),
        np.array([0.9] * 4 + [0.2] * 4),
        np.full(8, 0.01),
        minimum_points=4,
        minimum_elongation=2,
        minimum_soft_support=0.7,
        maximum_gap=0.02,
    )
    assert selected == [1]


def test_line_samples_includes_both_anchors() -> None:
    values = line_samples(np.zeros(3), np.array([1.0, 0.0, 0.0]), 0.3)
    np.testing.assert_allclose(values[0], np.zeros(3))
    np.testing.assert_allclose(values[-1], [1.0, 0.0, 0.0])
    assert len(values) == 5


def test_principal_segment_samples_rejects_off_axis_scatter() -> None:
    points = np.array(
        [
            [-2.0, 0.2, 0.0],
            [-1.0, -0.1, 0.0],
            [0.0, 0.1, 0.0],
            [1.0, -0.2, 0.0],
            [2.0, 0.0, 0.0],
        ]
    )

    segment = principal_segment_samples(points, 0.25, endpoint_quantile=0.0)

    assert len(segment) > len(points)
    assert np.ptp(segment[:, 0]) > 3.9
    assert np.linalg.matrix_rank(segment - segment[0], tol=1e-10) == 1
    assert np.ptp(segment[:, 1]) < np.ptp(points[:, 1])


def test_tapered_elliptical_profile_is_bounded_by_evidence() -> None:
    points = np.array([[x, 0.04 * (1 + x), 0.01] for x in np.linspace(0.0, 1.0, 21)])
    centerline = np.column_stack((np.linspace(0.0, 1.0, 11), np.zeros(11), np.zeros(11)))
    radii, basis, axis = tapered_elliptical_profile(points, centerline, 0.05)
    assert radii.shape == (11, 2)
    assert np.all(radii >= 0.05 * 0.45)
    assert np.all(radii <= 0.05 * 1.5)
    np.testing.assert_allclose(basis.T @ axis, [0.0, 0.0], atol=1e-10)


def test_overlap_anchor_extends_past_surface_toward_carrier() -> None:
    result = overlap_anchor(
        np.array([0.0, 0.0, 0.0]),
        np.array([1.0, 0.0, 0.0]),
        0.25,
    )
    np.testing.assert_allclose(result, [1.25, 0.0, 0.0])


def test_overlap_anchor_preserves_coincident_anchor() -> None:
    anchor = np.array([1.0, 2.0, 3.0])
    np.testing.assert_allclose(overlap_anchor(anchor, anchor, 0.25), anchor)


def test_closest_surface_points_targets_triangle_interior() -> None:
    import trimesh

    mesh = trimesh.Trimesh(
        vertices=[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        faces=[[0, 1, 2]],
        process=False,
    )
    closest, distances = closest_surface_points(mesh, [[0.25, 0.25, 1.0]])
    np.testing.assert_allclose(closest, [[0.25, 0.25, 0.0]], atol=1e-6)
    np.testing.assert_allclose(distances, [1.0], atol=1e-6)


def test_select_anchor_indices_uses_principal_axis_endpoints() -> None:
    points = np.array(
        [[-2.0, -2.0, 0.0], [-1.0, -1.0, 0.0], [0.0, 0.0, 0.0], [2.0, 2.0, 0.0]]
    )
    assert select_anchor_indices(points, np.ones(4), "pca_endpoints") == [0, 3]


def test_select_anchor_indices_nearest_uses_distance() -> None:
    points = np.eye(3)
    assert select_anchor_indices(points, [2.0, 0.5, 1.0], "nearest") == [1]


def test_final_topology_helpers_reject_disconnected_and_detect_change() -> None:
    import trimesh

    first = trimesh.creation.box(extents=[1.0, 1.0, 1.0])
    second = trimesh.creation.box(extents=[1.0, 1.0, 1.0])
    second.apply_translation([2.0, 0.0, 0.0])
    disconnected = trimesh.util.concatenate([first, second])
    assert passes_final_topology_gate(first)
    assert not passes_final_topology_gate(disconnected)
    assert not materially_changes_mesh(first, first.copy())
    assert materially_changes_mesh(first, disconnected)
