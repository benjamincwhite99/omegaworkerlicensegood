from __future__ import annotations

import numpy as np
import pytest

from workers.select_depth_supported_donor_patches import camera_depth, relative_depth_residual


def test_camera_depth_uses_opencv_forward_axis() -> None:
    transform = np.eye(4)
    transform[:3, 3] = [2.0, -4.0, 1.5]
    points = np.asarray([[1.0, 2.0, 3.0], [-2.0, 0.0, 0.5]])

    np.testing.assert_allclose(camera_depth(points, transform), [4.5, 2.0])


def test_camera_depth_rejects_bad_shapes() -> None:
    with pytest.raises(ValueError):
        camera_depth(np.ones((2, 4)), np.eye(4))


def test_relative_depth_residual_is_scale_normalized() -> None:
    rendered = np.asarray([1.02, 1.8, 4.0])
    observed = np.asarray([1.0, 2.0, 5.0])

    np.testing.assert_allclose(relative_depth_residual(rendered, observed), [0.02, 0.1, 0.2])


def test_relative_depth_residual_rejects_misalignment() -> None:
    with pytest.raises(ValueError):
        relative_depth_residual(np.ones(2), np.ones(3))
