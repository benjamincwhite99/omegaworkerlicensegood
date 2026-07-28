from __future__ import annotations

import numpy as np

from workers.align_mesh_to_carrier import (
    initial_similarity,
    proper_axis_permutations,
    transform_points,
)


def test_proper_axis_permutations_are_24_rotations() -> None:
    matrices = proper_axis_permutations()
    assert len(matrices) == 24
    assert all(np.linalg.det(matrix) > 0.5 for matrix in matrices)
    assert len({tuple(matrix.ravel()) for matrix in matrices}) == 24


def test_initial_similarity_recovers_axis_aligned_scale_and_translation() -> None:
    source = np.array(
        [[-2.0, -1.0, -0.5], [2.0, -1.0, -0.5], [-2.0, 1.0, 0.5], [2.0, 1.0, 0.5]]
    )
    target = 3.0 * source + np.array([4.0, -2.0, 7.0])
    transform = initial_similarity(source, target, np.eye(3))
    np.testing.assert_allclose(transform_points(source, transform), target, atol=1e-10)
