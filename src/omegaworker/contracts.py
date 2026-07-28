"""Small, explicit contracts shared by the model adapters and geometry core."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class Camera:
    """OpenCV camera: right/down/forward and world-to-camera extrinsic."""

    frame_name: str
    width: int
    height: int
    intrinsic: np.ndarray
    world_to_camera: np.ndarray

    def validated(self) -> "Camera":
        k = np.asarray(self.intrinsic, dtype=np.float64)
        ext = np.asarray(self.world_to_camera, dtype=np.float64)
        if ext.shape == (3, 4):
            ext = np.vstack((ext, [0.0, 0.0, 0.0, 1.0]))
        if not self.frame_name:
            raise ValueError("frame_name is required")
        if self.width <= 0 or self.height <= 0:
            raise ValueError("camera dimensions must be positive")
        if k.shape != (3, 3) or ext.shape != (4, 4):
            raise ValueError("camera requires a 3x3 K and 3x4 or 4x4 extrinsic")
        if not np.isfinite(k).all() or not np.isfinite(ext).all():
            raise ValueError("camera contains non-finite values")
        if k[0, 0] <= 0 or k[1, 1] <= 0:
            raise ValueError("camera focal lengths must be positive")
        rotation = ext[:3, :3]
        if not np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-5):
            raise ValueError("camera rotation must be orthonormal")
        object.__setattr__(self, "intrinsic", k)
        object.__setattr__(self, "world_to_camera", ext)
        return self

    @property
    def rotation_world_to_camera(self) -> np.ndarray:
        return self.validated().world_to_camera[:3, :3]

    def project(self, points_world: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        camera = self.validated()
        points = np.asarray(points_world, dtype=np.float64).reshape(-1, 3)
        rotation = camera.world_to_camera[:3, :3]
        translation = camera.world_to_camera[:3, 3]
        points_camera = points @ rotation.T + translation
        depth = points_camera[:, 2]
        homogeneous = points_camera @ camera.intrinsic.T
        with np.errstate(divide="ignore", invalid="ignore"):
            uv = homogeneous[:, :2] / homogeneous[:, 2:3]
        valid = (depth > 1e-8) & np.isfinite(uv).all(axis=1)
        return uv, depth, valid

    def unproject(self, uv: np.ndarray, depth: np.ndarray) -> np.ndarray:
        camera = self.validated()
        uv = np.asarray(uv, dtype=np.float64).reshape(-1, 2)
        depth = np.asarray(depth, dtype=np.float64).reshape(-1)
        if len(uv) != len(depth):
            raise ValueError("uv and depth must have the same length")
        pixels = np.c_[uv, np.ones(len(uv))]
        camera_points = (pixels @ np.linalg.inv(camera.intrinsic).T) * depth[:, None]
        rotation = camera.world_to_camera[:3, :3]
        translation = camera.world_to_camera[:3, 3]
        return (camera_points - translation) @ rotation

    def to_dict(self) -> dict[str, Any]:
        camera = self.validated()
        return {
            "frame_name": camera.frame_name,
            "width": camera.width,
            "height": camera.height,
            "intrinsic": camera.intrinsic.tolist(),
            "world_to_camera": camera.world_to_camera.tolist(),
        }


@dataclass(frozen=True)
class NormalObservation:
    """Raw float normal prediction in the exact camera/image pixel grid."""

    frame_name: str
    normals_camera: np.ndarray
    confidence: np.ndarray
    valid_mask: np.ndarray
    producer: str

    def validated(self) -> "NormalObservation":
        normals = np.asarray(self.normals_camera, dtype=np.float64)
        confidence = np.asarray(self.confidence, dtype=np.float64)
        valid = np.asarray(self.valid_mask, dtype=bool)
        if normals.ndim != 3 or normals.shape[-1] != 3:
            raise ValueError("normals_camera must have shape HxWx3")
        if confidence.shape != normals.shape[:2] or valid.shape != normals.shape[:2]:
            raise ValueError("normal, confidence, and mask grids must align")
        if not np.isfinite(confidence).all() or np.any((confidence < 0) | (confidence > 1)):
            raise ValueError("confidence must be finite and in [0, 1]")
        lengths = np.linalg.norm(normals, axis=-1)
        if np.any(valid & (~np.isfinite(normals).all(axis=-1) | (lengths < 1e-8))):
            raise ValueError("valid normal pixels must contain finite non-zero vectors")
        if not self.frame_name or not self.producer:
            raise ValueError("frame_name and producer are required")
        object.__setattr__(self, "normals_camera", normals)
        object.__setattr__(self, "confidence", confidence)
        object.__setattr__(self, "valid_mask", valid)
        return self
