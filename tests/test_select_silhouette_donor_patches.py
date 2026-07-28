from __future__ import annotations

import numpy as np

from workers.donor_patch_components import (
    selected_face_components,
    supported_face_mask,
)


def test_supported_face_mask_requires_repeat_uncontradicted_support() -> None:
    result = supported_face_mask(
        np.array([2, 1, 3, 2]),
        np.array([0, 0, 2, 2]),
        minimum_support_views=2,
        maximum_contradiction_views=1,
        minimum_support_ratio=0.5,
    )
    np.testing.assert_array_equal(result, [True, False, False, False])


def test_selected_face_components_ignores_unselected_bridge() -> None:
    labels = selected_face_components(
        np.array([[0, 1], [1, 2], [2, 3]]),
        np.array([True, True, False, True]),
    )
    assert labels[0] == labels[1]
    assert labels[2] == -1
    assert labels[3] != labels[0]
