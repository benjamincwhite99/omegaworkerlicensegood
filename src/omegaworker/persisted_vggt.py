"""Import and validate a persisted VGGT envelope without rerunning inference."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from typing import Any

import numpy as np

from .contracts import Camera


SCHEMA_VERSION = 1


def model_intrinsic_to_original(
    intrinsic: np.ndarray,
    square_pad_coords: np.ndarray,
    model_height: int,
    model_width: int,
    target_size: int = 1024,
) -> np.ndarray:
    """Undo VGGT scale/pad/model-resize to recover original-pixel intrinsics."""

    x1, y1, x2, y2, width, height = np.asarray(square_pad_coords, dtype=np.float64)
    scale_x = (x2 - x1) / width
    scale_y = (y2 - y1) / height
    if min(scale_x, scale_y, model_height, model_width) <= 0:
        raise ValueError("invalid VGGT scale/pad metadata")
    canvas = np.asarray(intrinsic, dtype=np.float64).copy()
    canvas[0] *= target_size / model_width
    canvas[1] *= target_size / model_height
    original = np.eye(3, dtype=np.float64)
    original[0, 0] = canvas[0, 0] / scale_x
    original[1, 1] = canvas[1, 1] / scale_y
    original[0, 2] = (canvas[0, 2] - x1) / scale_x
    original[1, 2] = (canvas[1, 2] - y1) / scale_y
    return original


def sha256_file(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    digest = sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest().upper()


def _array_summary(path: Path) -> dict[str, Any]:
    value = np.load(path, mmap_mode="r")
    finite = np.isfinite(value)
    finite_values = np.asarray(value[finite], dtype=np.float64)
    return {
        "shape": list(value.shape),
        "dtype": str(value.dtype),
        "finite_fraction": float(finite.mean()),
        "positive_fraction": float((finite & (value > 0)).mean()),
        "p50": float(np.median(finite_values)) if len(finite_values) else None,
        "p95": float(np.quantile(finite_values, 0.95)) if len(finite_values) else None,
    }


@dataclass(frozen=True)
class PersistedVggtFrame:
    frame_name: str
    image_path: Path
    depth_path: Path
    confidence_path: Path
    camera: Camera
    square_pad_coords: np.ndarray


@dataclass(frozen=True)
class PersistedVggtRun:
    envelope_dir: Path
    mesh_path: Path
    cameras_path: Path
    frames: tuple[PersistedVggtFrame, ...]
    model_height: int
    model_width: int

    @classmethod
    def load(cls, envelope_dir: str | Path) -> "PersistedVggtRun":
        root = Path(envelope_dir).resolve()
        cameras_path = root / "predictions" / "cameras.json"
        mesh_path = root / "native_vggt.ply"
        if not cameras_path.is_file() or not mesh_path.is_file():
            raise FileNotFoundError(
                f"VGGT envelope must contain native_vggt.ply and predictions/cameras.json: {root}"
            )
        payload = json.loads(cameras_path.read_text(encoding="utf-8"))
        names = payload.get("frame_names", [])
        image_size = payload.get("image_size", [])
        extrinsics = payload.get("extrinsics", [])
        intrinsics = payload.get("intrinsics", [])
        pad_coords = payload.get("square_pad_coords", [])
        if len(image_size) != 2:
            raise ValueError("VGGT cameras.json requires image_size [height, width]")
        count = len(names)
        if count == 0 or not all(len(values) == count for values in (extrinsics, intrinsics, pad_coords)):
            raise ValueError("VGGT camera arrays do not align")
        height, width = (int(image_size[0]), int(image_size[1]))
        frames = []
        for index, name in enumerate(names):
            image_path = root / "input_images" / name
            stem = Path(name).stem
            depth_path = root / "predictions" / "depth" / f"{stem}.npy"
            confidence_path = root / "predictions" / "confidence" / f"{stem}.npy"
            missing = [path for path in (image_path, depth_path, confidence_path) if not path.is_file()]
            if missing:
                raise FileNotFoundError(f"missing persisted VGGT frame artifacts: {missing}")
            depth = np.load(depth_path, mmap_mode="r")
            confidence = np.load(confidence_path, mmap_mode="r")
            if depth.shape != (height, width) or confidence.shape != (height, width):
                raise ValueError(f"VGGT grid mismatch for {name}: {depth.shape}, {confidence.shape}")
            camera = Camera(
                frame_name=name,
                width=width,
                height=height,
                intrinsic=np.asarray(intrinsics[index], dtype=np.float64),
                world_to_camera=np.asarray(extrinsics[index], dtype=np.float64),
            ).validated()
            frames.append(
                PersistedVggtFrame(
                    frame_name=name,
                    image_path=image_path,
                    depth_path=depth_path,
                    confidence_path=confidence_path,
                    camera=camera,
                    square_pad_coords=np.asarray(pad_coords[index], dtype=np.float64),
                )
            )
        return cls(root, mesh_path, cameras_path, tuple(frames), height, width)

    def manifest(self, source_video: str | Path | None = None) -> dict[str, Any]:
        source = Path(source_video).resolve() if source_video is not None else None
        if source is not None and not source.is_file():
            raise FileNotFoundError(source)
        frames = []
        for frame in self.frames:
            frames.append(
                {
                    "frame_name": frame.frame_name,
                    "image_path": str(frame.image_path),
                    "image_sha256": sha256_file(frame.image_path),
                    "depth_path": str(frame.depth_path),
                    "depth": _array_summary(frame.depth_path),
                    "confidence_path": str(frame.confidence_path),
                    "confidence": _array_summary(frame.confidence_path),
                    "camera": frame.camera.to_dict(),
                    "square_pad_coords": frame.square_pad_coords.tolist(),
                }
            )
        result: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "kind": "persisted_vggt_input",
            "coordinate_frame": "VGGT_NATIVE",
            "normal_convention": "OPENCV_CAMERA_RIGHT_DOWN_FORWARD",
            "envelope_dir": str(self.envelope_dir),
            "mesh_path": str(self.mesh_path),
            "mesh_sha256": sha256_file(self.mesh_path),
            "cameras_path": str(self.cameras_path),
            "cameras_sha256": sha256_file(self.cameras_path),
            "model_grid": [self.model_height, self.model_width],
            "frame_count": len(self.frames),
            "frames": frames,
        }
        if source is not None:
            result["source_video"] = {
                "path": str(source),
                "bytes": source.stat().st_size,
                "sha256": sha256_file(source),
            }
        return result

    def write_manifest(self, output: str | Path, source_video: str | Path | None = None) -> Path:
        output = Path(output).resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        temporary = output.with_suffix(output.suffix + ".tmp")
        temporary.write_text(
            json.dumps(self.manifest(source_video), indent=2) + "\n", encoding="utf-8"
        )
        temporary.replace(output)
        return output
