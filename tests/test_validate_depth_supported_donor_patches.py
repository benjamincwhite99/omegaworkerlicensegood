from __future__ import annotations

import numpy as np
import pytest

from workers.validate_depth_supported_donor_patches import accepted_patch_mask


def test_accepted_patch_mask_applies_fraction_and_size_gates() -> None:
    patch = np.asarray([1, 1, 1, 1, 2, 2])
    support = np.asarray([3, 2, 0, 2, 4, 4])
    contradiction = np.asarray([0, 1, 0, 3, 0, 0])

    keep, rows = accepted_patch_mask(
        patch,
        support,
        contradiction,
        minimum_patch_points=3,
        minimum_support_views=2,
        maximum_contradiction_views=2,
        minimum_supported_fraction=0.5,
    )

    np.testing.assert_array_equal(keep, [True, True, True, True, False, False])
    assert rows[0]["patch_id"] == 1
    assert rows[0]["supported_fraction"] == pytest.approx(0.5)
    assert rows[0]["accepted"] is True


def test_accepted_patch_mask_rejects_bad_shapes() -> None:
    with pytest.raises(ValueError):
        accepted_patch_mask(
            np.ones(2),
            np.ones(3),
            np.ones(2),
            minimum_patch_points=1,
            minimum_support_views=1,
            maximum_contradiction_views=0,
            minimum_supported_fraction=0.5,
        )
