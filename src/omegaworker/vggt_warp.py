"""Image and mask transforms shared by VGGT-conditioned production stages."""

from __future__ import annotations

import numpy as np
from PIL import Image


def warp_mask_to_model_grid(
    mask: np.ndarray,
    square_pad_coords: np.ndarray,
    model_height: int,
    model_width: int,
    target_size: int = 1024,
) -> np.ndarray:
    source = np.asarray(mask, dtype=bool)
    if source.ndim != 2:
        raise ValueError("mask must be two-dimensional")
    x1, y1, x2, y2, width, height = np.asarray(square_pad_coords, dtype=float)
    if (int(width), int(height)) != (source.shape[1], source.shape[0]):
        raise ValueError("mask dimensions do not match VGGT square-pad metadata")
    resized = Image.fromarray(source.astype(np.uint8) * 255).resize(
        (max(int(round(x2 - x1)), 1), max(int(round(y2 - y1)), 1)),
        Image.Resampling.NEAREST,
    )
    canvas = Image.new("L", (target_size, target_size), 0)
    canvas.paste(resized, (int(round(x1)), int(round(y1))))
    return np.asarray(canvas.resize((model_width, model_height), Image.Resampling.NEAREST)) > 0


def warp_image_to_model_grid(
    image: Image.Image,
    square_pad_coords: np.ndarray,
    model_height: int,
    model_width: int,
    target_size: int = 1024,
) -> Image.Image:
    source = image.convert("RGB")
    x1, y1, x2, y2, width, height = np.asarray(square_pad_coords, dtype=float)
    if (int(width), int(height)) != source.size:
        raise ValueError("image dimensions do not match VGGT square-pad metadata")
    resized = source.resize(
        (max(int(round(x2 - x1)), 1), max(int(round(y2 - y1)), 1)),
        Image.Resampling.LANCZOS,
    )
    canvas = Image.new("RGB", (target_size, target_size), (0, 0, 0))
    canvas.paste(resized, (int(round(x1)), int(round(y1))))
    return canvas.resize((model_width, model_height), Image.Resampling.LANCZOS)
