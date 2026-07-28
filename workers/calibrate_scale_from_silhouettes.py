"""Small shared silhouette helpers for the licensed Omega workers.

This module deliberately contains no calibration backend or model dependency;
it only rescales persisted VGGT camera intrinsics for deterministic raster
validation.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np


def mask_iou(left: np.ndarray, right: np.ndarray) -> float:
    """Return foreground IoU, treating two empty masks as an invalid score."""

    left = np.asarray(left, dtype=bool)
    right = np.asarray(right, dtype=bool)
    union = int(np.count_nonzero(left | right))
    if union == 0:
        return 0.0
    return float(np.count_nonzero(left & right) / union)


def scaled_camera(camera, size: int):
    """Scale a persisted camera from its working grid to a square raster."""

    if size <= 0:
        raise ValueError("render size must be positive")
    scale_x = size / camera.width
    scale_y = size / camera.height
    intrinsic = np.asarray(camera.intrinsic, dtype=np.float64).copy()
    intrinsic[0] *= scale_x
    intrinsic[1] *= scale_y
    return replace(camera, width=size, height=size, intrinsic=intrinsic).validated()
