"""VGGT-track confidence filtering — Phase 3 of VGGT-RECONSTRUCTION-PLAN.md.

Pure numpy + cv2 (already pinned for the COLMAP worker). No torch, no Modal.

Confidence is VGGT's raw, unbounded depth_conf output, NOT a 0-1 probability
— confirmed against the live facebookresearch/vggt repo's demo_colmap.py,
whose non-BA export path thresholds it with `depth_conf >= conf_thres_value`
at a literal default of 5.0. That's why `absolute_threshold` defaults to 5.0
here (a real, citable reference point) rather than an assumed [0,1] value.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class ConfidenceConfig:
    mode: str = "percentile"           # "percentile" | "absolute"
    percentile: float = 60.0           # keep pixels >= this percentile of confidence
    absolute_threshold: float = 5.0    # official demo_colmap.py's --conf_thres_value default
    per_frame_percentile: bool = True  # False = one global percentile pooled across all frames
    min_valid_ratio: float = 0.15
    min_depth: float = 0.0
    max_depth: float | None = None
    erode_px: int = 0
    use_existing_mask: bool = True


def _morphological_cleanup(valid: np.ndarray) -> np.ndarray:
    """Drop isolated confident specks, fill isolated single-pixel holes.
    Kernel size is frame-relative (matches this repo's existing convention,
    e.g. _mask_carve's dilation-by-~2%-of-frame-width), not a fixed pixel
    constant that would behave differently at different resolutions."""
    import cv2

    h, w = valid.shape
    k_size = max(3, (min(h, w) // 200) | 1)
    kernel = np.ones((k_size, k_size), np.uint8)
    m = cv2.morphologyEx(valid.astype(np.uint8), cv2.MORPH_OPEN, kernel)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, kernel)
    return m > 0


def load_existing_mask_for_frame(job_dir: Path, frame_stem: str, target_hw: tuple):
    """Reuse a prior COLMAP-path GenerateMasks output (rembg isnet-general-use,
    reconstruction_pipeline.py's generate_masks) if present, instead of running
    a second foreground-segmentation pass for the VGGT track. Returns None
    (not an error) if the job has no masks/ directory or this frame isn't in
    it — a VGGT job may run on a different, smaller frame subset than the
    COLMAP path chose, so a miss here is expected, not a bug."""
    import cv2
    from PIL import Image

    mpath = job_dir / "masks" / f"{frame_stem}.png"
    if not mpath.exists():
        return None
    m = np.asarray(Image.open(mpath).convert("L")) > 127
    if m.shape != tuple(target_hw):
        m = cv2.resize(m.astype(np.uint8), (target_hw[1], target_hw[0]),
                       interpolation=cv2.INTER_NEAREST) > 0
    return m


def filter_depth(depth: np.ndarray, confidence: np.ndarray, cfg: ConfidenceConfig = ConfidenceConfig(),
                  existing_mask: np.ndarray | None = None,
                  pooled_confidence: np.ndarray | None = None) -> tuple:
    """(H,W) depth + (H,W) confidence -> (filtered_depth, valid_mask, stats).

    `pooled_confidence`: flattened confidence values across *all* frames in
    the current job, only consulted when cfg.mode == "percentile" and
    cfg.per_frame_percentile is False — required in that case (raises if
    missing), since a global percentile needs the pooled distribution, not
    just this one frame's.

    stats["frame_rejected"] is True when valid_ratio < cfg.min_valid_ratio;
    the caller (vggt_fusion.py) must skip TSDF-integrating that frame
    entirely rather than integrating a near-empty depth map.
    """
    if cfg.mode == "absolute":
        threshold = cfg.absolute_threshold
    elif cfg.mode == "percentile":
        if cfg.per_frame_percentile:
            threshold = float(np.percentile(confidence, cfg.percentile))
        else:
            if pooled_confidence is None:
                raise ValueError("per_frame_percentile=False requires pooled_confidence")
            threshold = float(np.percentile(pooled_confidence, cfg.percentile))
    elif cfg.mode == "masked_percentile":
        if existing_mask is None or not np.any(existing_mask):
            raise ValueError("masked_percentile requires a non-empty existing mask")
        threshold = float(np.percentile(confidence[np.asarray(existing_mask, dtype=bool)], cfg.percentile))
    else:
        raise ValueError(f"unknown ConfidenceConfig.mode: {cfg.mode!r}")

    valid = confidence >= threshold
    valid &= depth >= cfg.min_depth
    if cfg.max_depth is not None:
        valid &= depth <= cfg.max_depth

    if existing_mask is not None and cfg.use_existing_mask:
        valid &= existing_mask.astype(bool)

    if cfg.erode_px > 0:
        import cv2
        k = np.ones((cfg.erode_px * 2 + 1, cfg.erode_px * 2 + 1), np.uint8)
        valid = cv2.erode(valid.astype(np.uint8), k) > 0

    valid = _morphological_cleanup(valid)

    valid_ratio = float(valid.mean())
    stats = {
        "threshold": threshold,
        "valid_ratio": valid_ratio,
        "frame_rejected": valid_ratio < cfg.min_valid_ratio,
    }
    filtered_depth = np.where(valid, depth, 0.0).astype(np.float32)
    return filtered_depth, valid, stats


if __name__ == "__main__":
    print(__doc__)
