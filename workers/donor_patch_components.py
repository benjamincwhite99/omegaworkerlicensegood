"""Small graph helpers used by the production donor-patch selector."""

from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components


def supported_face_mask(
    support_views: np.ndarray,
    contradiction_views: np.ndarray,
    *,
    minimum_support_views: int,
    maximum_contradiction_views: int,
    minimum_support_ratio: float = 0.5,
) -> np.ndarray:
    support_views = np.asarray(support_views, dtype=np.int64)
    contradiction_views = np.asarray(contradiction_views, dtype=np.int64)
    if support_views.shape != contradiction_views.shape:
        raise ValueError("support and contradiction vectors must align")
    if (
        minimum_support_views < 1
        or maximum_contradiction_views < 0
        or not 0 < minimum_support_ratio <= 1
    ):
        raise ValueError("invalid view thresholds")
    ratio = support_views / np.maximum(support_views + contradiction_views, 1)
    return (
        (support_views >= minimum_support_views)
        & (contradiction_views <= maximum_contradiction_views)
        & (ratio >= minimum_support_ratio)
    )


def selected_face_components(face_adjacency: np.ndarray, selected: np.ndarray) -> np.ndarray:
    """Return compact component ids for selected faces and -1 otherwise."""

    selected = np.asarray(selected, dtype=bool)
    mapping = np.full(len(selected), -1, dtype=np.int64)
    mapping[selected] = np.arange(int(selected.sum()))
    adjacency = np.asarray(face_adjacency, dtype=np.int64)
    keep = selected[adjacency[:, 0]] & selected[adjacency[:, 1]]
    rows = mapping[adjacency[keep, 0]]
    cols = mapping[adjacency[keep, 1]]
    count = int(selected.sum())
    graph = sparse.coo_matrix(
        (np.ones(len(rows) * 2), (np.r_[rows, cols], np.r_[cols, rows])),
        shape=(count, count),
    ).tocsr()
    _, labels = connected_components(graph, directed=False)
    result = np.full(len(selected), -1, dtype=np.int32)
    result[selected] = labels.astype(np.int32)
    return result
