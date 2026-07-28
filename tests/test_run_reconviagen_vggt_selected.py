from __future__ import annotations

import numpy as np
from PIL import Image

from workers.run_reconviagen_vggt_selected import (
    apply_foreground_mask,
    camera_centers,
    farthest_point_indices,
)


def test_camera_centers_invert_world_to_camera_translation() -> None:
    extrinsics = np.zeros((2, 3, 4), dtype=np.float64)
    extrinsics[:, :3, :3] = np.eye(3)
    extrinsics[0, :, 3] = [-1.0, -2.0, -3.0]
    extrinsics[1, :, 3] = [4.0, 5.0, 6.0]
    np.testing.assert_allclose(camera_centers(extrinsics), [[1, 2, 3], [-4, -5, -6]])


def test_farthest_point_indices_are_unique_and_sorted() -> None:
    points = np.arange(10, dtype=np.float64)[:, None]
    points = np.pad(points, ((0, 0), (0, 2)))
    selected = farthest_point_indices(points, 4)
    assert selected == sorted(selected)
    assert len(set(selected)) == 4
    assert {0, 9}.issubset(selected)


def test_apply_foreground_mask_sets_binary_alpha() -> None:
    image = Image.new("RGB", (2, 1), (10, 20, 30))
    mask = Image.fromarray(np.array([[0, 200]], dtype=np.uint8))
    result = np.asarray(apply_foreground_mask(image, mask))
    np.testing.assert_array_equal(result[..., 3], [[0, 255]])
    np.testing.assert_array_equal(result[..., :3], [[[10, 20, 30], [10, 20, 30]]])
