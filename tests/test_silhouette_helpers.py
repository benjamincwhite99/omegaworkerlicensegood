from __future__ import annotations

import numpy as np

from omegaworker.contracts import Camera
from workers.calibrate_scale_from_silhouettes import mask_iou, scaled_camera


def test_mask_iou_and_camera_scaling() -> None:
    assert mask_iou([[True, False]], [[True, True]]) == 0.5
    camera = Camera("f.png", 100, 50, np.array([[80.0, 0, 50], [0, 40.0, 25], [0, 0, 1]]), np.eye(4)).validated()
    scaled = scaled_camera(camera, 200)
    assert (scaled.width, scaled.height) == (200, 200)
    np.testing.assert_allclose(scaled.intrinsic, [[160, 0, 100], [0, 160, 100], [0, 0, 1]])
