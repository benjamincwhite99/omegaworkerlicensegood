"""Deterministic capture conditioning for the Omega detail profile.

This module intentionally uses only OpenCV, NumPy, and Pillow, which are
already part of the license-locked worker runtime.  It never imports a model
or accesses the network.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import shutil

import numpy as np
from PIL import Image

from .policy import sha256_file


QUALITY_PROFILE = "omega-detail-v2"
QUALITY_CANDIDATE_FRAMES = 144
QUALITY_SELECTED_FRAMES = 48


@dataclass(frozen=True)
class CropTransform:
    """Original-pixel to square crop transform, recorded for every view."""

    frame_name: str
    original_width: int
    original_height: int
    left: int
    top: int
    size: int

    def as_dict(self) -> dict[str, int | str]:
        return {
            "frame_name": self.frame_name,
            "original_width": self.original_width,
            "original_height": self.original_height,
            "left": self.left,
            "top": self.top,
            "size": self.size,
        }


def split_detail_views(frame_names: list[str]) -> dict[str, list[str]]:
    """Return disjoint conditioning, selection, and validation view sets.

    The selected sequence has already been temporally spread.  Taking residues
    modulo four keeps all four sets distributed around the same orbit while
    making the proposal inputs and validation-only views explicit in the run
    manifest.
    """
    if len(frame_names) != QUALITY_SELECTED_FRAMES:
        raise ValueError(f"detail profile requires {QUALITY_SELECTED_FRAMES} selected frames")
    names = list(frame_names)
    return {
        "proposal_a": names[0::4],
        "selection_evidence": names[1::4],
        "proposal_b": names[2::4],
        "validation_only": names[3::4],
    }


def _clean_mask(mask: np.ndarray) -> np.ndarray:
    """Keep the principal object and remove one-frame segmentation specks."""
    import cv2

    value = np.asarray(mask, dtype=np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(value, 8)
    if count <= 1:
        return value.astype(bool)
    principal = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    result = (labels == principal).astype(np.uint8)
    kernel = np.ones((3, 3), dtype=np.uint8)
    result = cv2.morphologyEx(result, cv2.MORPH_CLOSE, kernel)
    return result.astype(bool)


def _frame_score(image_path: Path, mask_path: Path) -> dict[str, float | np.ndarray]:
    import cv2

    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f"could not read candidate frame: {image_path}")
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    with Image.open(mask_path) as handle:
        mask = _clean_mask(np.asarray(handle.convert("L")) >= 127)
    if not mask.any():
        raise RuntimeError(f"candidate mask is empty after cleanup: {mask_path}")
    values = gray[mask]
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F)[mask].var())
    clipped = float(((values <= 4) | (values >= 251)).mean())
    exposure = float(np.exp(-abs(float(values.mean()) - 128.0) / 64.0))
    area = float(mask.mean())
    # A tiny masked thumbnail is a deterministic appearance descriptor.
    thumb = cv2.resize(np.where(mask, gray, 0), (16, 16), interpolation=cv2.INTER_AREA)
    descriptor = thumb.astype(np.float32).reshape(-1)
    descriptor /= max(float(np.linalg.norm(descriptor)), 1e-12)
    return {
        "sharpness": sharpness,
        "clipped_fraction": clipped,
        "exposure": exposure,
        "mask_area": area,
        "descriptor": descriptor,
    }


def select_quality_frames(
    candidate_frames: Path,
    candidate_masks: Path,
    output_frames: Path,
    output_masks: Path,
    *,
    count: int = QUALITY_SELECTED_FRAMES,
) -> dict[str, object]:
    """Select exactly ``count`` temporally spread, sharp, non-redundant views."""
    candidates = sorted(candidate_frames.glob("*.png"))
    if len(candidates) < count:
        raise ValueError(f"need at least {count} candidate frames")
    rows: list[dict[str, object]] = []
    for index, image_path in enumerate(candidates):
        mask_path = candidate_masks / image_path.name
        if not mask_path.is_file():
            raise FileNotFoundError(mask_path)
        metrics = _frame_score(image_path, mask_path)
        rows.append({"index": index, "path": image_path, "mask": mask_path, **metrics})
    sharp = np.asarray([float(row["sharpness"]) for row in rows])
    sharp_norm = sharp / max(float(np.quantile(sharp, 0.90)), 1e-12)
    base = np.asarray(
        [
            min(float(sharp_norm[i]), 1.0)
            * float(row["exposure"])
            * (1.0 - float(row["clipped_fraction"]))
            for i, row in enumerate(rows)
        ]
    )
    selected: list[int] = []
    # One winner from each chronological bin preserves orbit coverage.  The
    # diversity tie-break prevents nearly identical neighbouring video frames.
    for start, end in zip(
        np.linspace(0, len(rows), count + 1, dtype=int)[:-1],
        np.linspace(0, len(rows), count + 1, dtype=int)[1:],
        strict=True,
    ):
        options = list(range(start, max(end, start + 1)))
        def score(index: int) -> tuple[float, float, int]:
            if not selected:
                diversity = 1.0
            else:
                descriptor = np.asarray(rows[index]["descriptor"])
                similarity = max(
                    float(descriptor @ np.asarray(rows[prior]["descriptor"]))
                    for prior in selected
                )
                diversity = 1.0 - similarity
            return (float(base[index]) + 0.15 * diversity, diversity, -index)
        selected.append(max(options, key=score))
    if output_frames.exists() or output_masks.exists():
        raise FileExistsError("quality-selected output already exists")
    output_frames.mkdir(parents=True)
    output_masks.mkdir(parents=True)
    selected_rows: list[dict[str, object]] = []
    for output_index, source_index in enumerate(selected, 1):
        row = rows[source_index]
        name = f"f_{output_index:06d}.png"
        frame_target, mask_target = output_frames / name, output_masks / name
        shutil.copy2(Path(row["path"]), frame_target)
        with Image.open(Path(row["mask"])) as handle:
            cleaned = _clean_mask(np.asarray(handle.convert("L")) >= 127)
        Image.fromarray(cleaned.astype(np.uint8) * 255).save(mask_target)
        selected_rows.append(
            {
                "frame_name": name,
                "candidate_name": Path(row["path"]).name,
                "candidate_index": int(source_index),
                "quality_score": float(base[source_index]),
                "sharpness": float(row["sharpness"]),
                "exposure": float(row["exposure"]),
                "clipped_fraction": float(row["clipped_fraction"]),
                "mask_area": float(cleaned.mean()),
                "frame_sha256": sha256_file(frame_target),
                "mask_sha256": sha256_file(mask_target),
            }
        )
    result = {
        "schema_version": 1,
        "profile": QUALITY_PROFILE,
        "candidate_count": len(rows),
        "selected_count": len(selected_rows),
        "method": "temporal_bins_masked_sharpness_exposure_and_appearance_diversity",
        "frames": selected_rows,
    }
    (output_frames.parent / "quality-frame-selection.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    return result


def build_object_crops(
    frames_dir: Path,
    masks_dir: Path,
    output_frames: Path,
    output_masks: Path,
    *,
    padding_fraction: float = 0.15,
) -> dict[str, object]:
    """Make square padded crops and a reversible original-pixel audit trail."""
    if not 0.0 <= padding_fraction < 0.5:
        raise ValueError("crop padding must be in [0, 0.5)")
    if output_frames.exists() or output_masks.exists():
        raise FileExistsError("crop output already exists")
    output_frames.mkdir(parents=True)
    output_masks.mkdir(parents=True)
    transforms: list[dict[str, object]] = []
    for frame_path in sorted(frames_dir.glob("*.png")):
        mask_path = masks_dir / frame_path.name
        with Image.open(frame_path) as handle:
            image = handle.convert("RGB")
        with Image.open(mask_path) as handle:
            mask = _clean_mask(np.asarray(handle.convert("L")) >= 127)
        yy, xx = np.nonzero(mask)
        if not len(xx):
            raise RuntimeError(f"empty crop mask: {mask_path}")
        width, height = image.size
        left0, right0 = int(xx.min()), int(xx.max()) + 1
        top0, bottom0 = int(yy.min()), int(yy.max()) + 1
        side = int(np.ceil(max(right0 - left0, bottom0 - top0) * (1.0 + 2.0 * padding_fraction)))
        side = min(max(side, 2), min(width, height))
        center_x, center_y = (left0 + right0) / 2.0, (top0 + bottom0) / 2.0
        left = int(np.clip(round(center_x - side / 2.0), 0, width - side))
        top = int(np.clip(round(center_y - side / 2.0), 0, height - side))
        transform = CropTransform(frame_path.name, width, height, left, top, side)
        crop_box = (left, top, left + side, top + side)
        image.crop(crop_box).save(output_frames / frame_path.name)
        Image.fromarray(mask[top : top + side, left : left + side].astype(np.uint8) * 255).save(output_masks / frame_path.name)
        transforms.append(
            transform.as_dict()
            | {
                "padding_fraction": padding_fraction,
                "frame_sha256": sha256_file(output_frames / frame_path.name),
                "mask_sha256": sha256_file(output_masks / frame_path.name),
            }
        )
    result = {"schema_version": 1, "padding_fraction": padding_fraction, "crops": transforms}
    (output_frames.parent / "crop-manifest.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    return result
