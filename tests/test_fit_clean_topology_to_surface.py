import numpy as np

from workers.fit_clean_topology_to_surface import (
    clip_vector_lengths,
    solve_screened_vectors,
)


def test_clip_vector_lengths_respects_cap() -> None:
    vectors = np.array([[3.0, 4.0, 0.0], [0.1, 0.0, 0.0]])
    clipped = clip_vector_lengths(vectors, 1.0)
    assert np.allclose(clipped[0], [0.6, 0.8, 0.0])
    assert np.allclose(clipped[1], vectors[1])


def test_screened_vector_solve_is_smooth_and_finite() -> None:
    targets = np.zeros((4, 3), dtype=np.float64)
    targets[0] = [1.0, 0.0, 0.0]
    confidence = np.array([1.0, 0.0, 0.0, 0.0])
    edges = np.array([[0, 1], [1, 2], [2, 3]], dtype=np.int64)
    solved, iterations = solve_screened_vectors(
        targets,
        edges,
        confidence,
        data_weight=1.0,
        smoothness_weight=2.0,
        magnitude_weight=0.1,
    )
    assert np.all(np.isfinite(solved))
    assert len(iterations) == 3
    assert solved[0, 0] > solved[-1, 0] > 0
    assert np.allclose(solved[:, 1:], 0.0)
