"""Deterministic frame extraction, masking, and outlier selection."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from .policy import sha256_file


def extract_frames(video: Path, output_dir: Path, count: int = 48) -> dict[str, object]:
    if count < 12:
        raise ValueError("at least 12 frames are required")
    import cv2

    capture = cv2.VideoCapture(str(video.resolve()))
    total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if total < count:
        capture.release()
        raise RuntimeError(f"video has {total} frames; {count} required")
    indices = np.linspace(0, total - 1, count).round().astype(int)
    output_dir.mkdir(parents=True, exist_ok=False)
    rows = []
    for number, source_index in enumerate(indices, 1):
        capture.set(cv2.CAP_PROP_POS_FRAMES, int(source_index))
        ok, bgr = capture.read()
        if not ok:
            capture.release()
            raise RuntimeError(f"could not decode source frame {source_index}")
        path = output_dir / f"f_{number:06d}.png"
        if not cv2.imwrite(str(path), bgr):
            capture.release()
            raise RuntimeError(f"could not write {path}")
        rows.append({"name": path.name, "source_index": int(source_index), "sha256": sha256_file(path)})
    capture.release()
    return {"video_frames": total, "selected_indices": indices.tolist(), "frames": rows}


def generate_birefnet_masks(frames_dir: Path, output_dir: Path, model_dir: Path) -> dict[str, object]:
    import torch
    from torchvision import transforms
    from transformers import AutoModelForImageSegmentation

    output_dir.mkdir(parents=True, exist_ok=False)
    model = AutoModelForImageSegmentation.from_pretrained(
        str(model_dir.resolve()), trust_remote_code=True, local_files_only=True
    ).to("cuda").eval()
    model_dtype = next(model.parameters()).dtype
    transform = transforms.Compose(
        [
            transforms.Resize((1024, 1024)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )
    rows = []
    for path in sorted(frames_dir.glob("*.png")):
        with Image.open(path) as handle:
            image = handle.convert("RGB")
            size = image.size
            tensor = transform(image).unsqueeze(0).to(device="cuda", dtype=model_dtype)
        with torch.inference_mode():
            prediction = model(tensor)[-1].sigmoid().cpu()[0, 0].numpy()
        mask = Image.fromarray(np.uint8(np.clip(prediction, 0, 1) * 255)).resize(
            size, Image.Resampling.BILINEAR
        )
        binary = np.asarray(mask) >= 127
        if binary.mean() < 0.01 or binary.mean() > 0.95:
            raise RuntimeError(f"implausible BiRefNet mask area for {path.name}: {binary.mean():.4f}")
        target = output_dir / path.name
        Image.fromarray(binary.astype(np.uint8) * 255).save(target)
        rows.append({"name": path.name, "area_fraction": float(binary.mean()), "sha256": sha256_file(target)})
    return {"model": "ZhengPeng7/BiRefNet", "frames": rows}


def production_blind_exclusions(masks_dir: Path, envelope_dir: Path) -> dict[str, object]:
    from .persisted_vggt import PersistedVggtRun

    run = PersistedVggtRun.load(envelope_dir)
    areas, confidence = [], []
    for frame in run.frames:
        with Image.open(masks_dir / frame.frame_name) as handle:
            areas.append(float((np.asarray(handle.convert("L")) >= 127).mean()))
        values = np.load(frame.confidence_path, mmap_mode="r")
        finite = values[np.isfinite(values)]
        confidence.append(float(np.median(finite)) if len(finite) else 0.0)
    areas_array = np.asarray(areas)
    confidence_array = np.asarray(confidence)

    def robust_bad(values: np.ndarray, *, low_only: bool = False) -> np.ndarray:
        median = float(np.median(values))
        mad = float(np.median(np.abs(values - median)))
        scale = max(1.4826 * mad, 1e-8)
        score = (values - median) / scale
        return score < -3.5 if low_only else np.abs(score) > 3.5

    excluded = robust_bad(areas_array) | robust_bad(confidence_array, low_only=True)
    if int((~excluded).sum()) < 12:
        raise RuntimeError("outlier rejection left fewer than 12 usable frames")
    result = {
        "method": "median-MAD-3.5-mask-area-and-low-confidence",
        "excluded_frames": [frame.frame_name for frame, bad in zip(run.frames, excluded, strict=True) if bad],
        "rows": [
            {"frame": frame.frame_name, "mask_area": areas[index], "confidence_p50": confidence[index], "excluded": bool(excluded[index])}
            for index, frame in enumerate(run.frames)
        ],
    }
    (envelope_dir / "production-frame-selection.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    return result
