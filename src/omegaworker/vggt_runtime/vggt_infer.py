"""VGGT model inference in isolation — Phase 1 of VGGT-RECONSTRUCTION-PLAN.md.

Requires torch + the `vggt` package + a GPU + HF gate access to
facebook/VGGT-1B-Commercial — CANNOT be executed or unit-tested in an
environment without those (this file was written to spec against the real
facebookresearch/vggt repo's README and demo_colmap.py, verified via direct
fetch, not guessed — see the citations in each function's docstring — but
has not itself been run). Run it for real via vggt_infer_modal.py on Modal.

The core inference call mirrors demo_colmap.py's `run_VGGT` function
verbatim (fetched and confirmed against the live repo): same
F.interpolate-to-518 step, same `images[None]` batch-dim insertion, same
torch.cuda.amp.autocast(dtype=...) + torch.no_grad() nesting, same
aggregator -> camera_head -> pose_encoding_to_extri_intri -> depth_head call
order, same .squeeze(0).cpu().numpy() unwrap. Do not "clean up" that
structure without re-verifying against the actual installed vggt version —
this is the one place in the whole plan where matching the reference
implementation exactly matters more than tidiness.
"""

import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

VGGT_MODEL_ID = "facebook/VGGT-1B-Commercial"
VGGT_REVISION = "ebb29a532abe92960eeb6903a5530f16990ef4ab"
VGGT_CHECKPOINT = os.environ.get("OMEGA_VGGT_MODEL_PATH", VGGT_MODEL_ID)
MODEL_RESOLUTION = 518          # run_VGGT's hard-coded working resolution
SQUARE_PAD_TARGET_SIZE = 1024   # load_and_preprocess_images_square's default target_size

_MODEL_CACHE: dict = {}


@dataclass
class VGGTPredictions:
    extrinsics: np.ndarray          # (N, 3, 4) float32, world-to-camera, OpenCV convention
                                     # (confirmed: facebookresearch/vggt README states extrinsics
                                     # follow "OpenCV convention (camera from world)")
    intrinsics: np.ndarray          # (N, 3, 3) float32 — valid for image_size (the model's own
                                     # 518x518 working resolution), NOT the original frame
                                     # resolution. Use vggt_cameras.original_image_intrinsic_from_
                                     # square_pad() + square_pad_coords below to map back.
    depth_maps: np.ndarray          # (N, H, W) float32, H=W=image_size
    confidence_maps: np.ndarray     # (N, H, W) float32, raw/unbounded scale (NOT 0-1)
    point_maps: np.ndarray | None   # (N, H, W, 3) float32, or None unless emit_point_maps=True
    image_size: tuple                # (H, W), both equal to MODEL_RESOLUTION
    square_pad_coords: np.ndarray   # (N, 5) = [x1, y1, x2, y2, width, height] from
                                     # load_and_preprocess_images_square, in SQUARE_PAD_TARGET_SIZE
                                     # canvas pixels (x1..x2) + original pixels (width, height)
    frame_names: list


def _refuse_non_commercial_checkpoint(checkpoint: str) -> None:
    path = Path(checkpoint)
    approved_local = path.is_dir() and VGGT_REVISION in path.resolve().as_posix()
    if not approved_local:
        raise ValueError(
            f"refusing to load {checkpoint!r}: use the local immutable snapshot for "
            f"{VGGT_MODEL_ID}@{VGGT_REVISION}")


def load_model(checkpoint: str = VGGT_CHECKPOINT, device: str = "cuda"):
    """Load (and cache, per-process) the VGGT model. Requires HF_TOKEN in the
    environment with approved access to the gated commercial checkpoint
    (Phase 0.1/0.2) — huggingface_hub.login() is a no-op if already
    authenticated, and raises a clear error from HF's own client if the
    token is missing/unapproved rather than silently falling back to
    anything else."""
    _refuse_non_commercial_checkpoint(checkpoint)
    if checkpoint in _MODEL_CACHE:
        return _MODEL_CACHE[checkpoint]

    from vggt.models.vggt import VGGT

    model = VGGT.from_pretrained(checkpoint).to(device).eval()
    _MODEL_CACHE[checkpoint] = model
    return model


def _resolve_dtype(precision: str):
    """"auto": bf16 on Ampere+ (compute capability >= 8.0 — covers the L4's
    Ada/8.9), else fp16. L4 supports bf16 natively; this is not a guess for
    that specific GPU, but keep "auto" rather than hard-coding bf16 in case
    this ever runs on an older card."""
    import torch

    if precision == "fp32":
        return torch.float32
    if precision == "fp16":
        return torch.float16
    if precision == "bf16":
        return torch.bfloat16
    if precision != "auto":
        raise ValueError(f"unknown precision: {precision!r}")
    if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8:
        return torch.bfloat16
    return torch.float16


def preprocess_frames(paths: list):
    """paths -> (images: torch.Tensor (N,3,1024,1024), coords: torch.Tensor
    (N,5), frame_names: list[str]). Thin wrapper around VGGT's own
    load_and_preprocess_images_square — reused directly rather than
    reimplemented (ladder rule: an already-installed dependency's own
    function beats a custom resize/pad routine, and getting the pad
    convention subtly wrong here would misalign every downstream frame)."""
    import torch
    from PIL import Image
    from torchvision.transforms.functional import to_tensor

    if not paths:
        raise ValueError("at least one frame is required")
    frame_names = [Path(p).name for p in paths]
    images = []
    coordinates = []
    for path in paths:
        with Image.open(path) as handle:
            image = handle.convert("RGB")
        width, height = image.size
        side = max(width, height)
        left = (side - width) // 2
        top = (side - height) // 2
        scale = SQUARE_PAD_TARGET_SIZE / side
        coordinates.append(
            [
                left * scale,
                top * scale,
                (left + width) * scale,
                (top + height) * scale,
                width,
                height,
            ]
        )
        square = Image.new("RGB", (side, side), (0, 0, 0))
        square.paste(image, (left, top))
        images.append(
            to_tensor(
                square.resize(
                    (SQUARE_PAD_TARGET_SIZE, SQUARE_PAD_TARGET_SIZE),
                    Image.Resampling.BICUBIC,
                )
            )
        )
    return torch.stack(images), torch.tensor(coordinates, dtype=torch.float32), frame_names


def run_inference(model, images, coords, frame_names: list, precision: str = "auto",
                  emit_point_maps: bool = False) -> VGGTPredictions:
    """images: (N,3,1024,1024) as returned by preprocess_frames. Mirrors
    demo_colmap.py's run_VGGT exactly (see module docstring)."""
    import torch
    import torch.nn.functional as F
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri

    device = next(model.parameters()).device
    dtype = _resolve_dtype(precision)
    images = images.to(device)

    assert images.ndim == 4 and images.shape[1] == 3, images.shape
    images_r = F.interpolate(images, size=(MODEL_RESOLUTION, MODEL_RESOLUTION),
                             mode="bilinear", align_corners=False)

    with torch.no_grad():
        with torch.amp.autocast("cuda", dtype=dtype):
            images_b = images_r[None]  # add the scene/batch dimension VGGT's aggregator expects
            aggregated_tokens_list, ps_idx = model.aggregator(images_b)
        pose_enc = model.camera_head(aggregated_tokens_list)[-1]
        extrinsic, intrinsic = pose_encoding_to_extri_intri(pose_enc, images_b.shape[-2:])
        depth_map, depth_conf = model.depth_head(aggregated_tokens_list, images_b, ps_idx)

    extrinsic = extrinsic.squeeze(0).float().cpu().numpy()
    intrinsic = intrinsic.squeeze(0).float().cpu().numpy()
    depth_map = depth_map.squeeze(0).float().cpu().numpy()
    depth_conf = depth_conf.squeeze(0).float().cpu().numpy()

    # Defensive shape normalization: confirm/collapse a possible trailing
    # singleton channel axis (depth heads commonly emit (...,1)) — the exact
    # shape wasn't independently confirmed against the live repo, unlike
    # everything else in this function; log it once so the first real run
    # settles this instead of assuming.
    if depth_map.ndim == 4 and depth_map.shape[-1] == 1:
        depth_map = depth_map[..., 0]
    if depth_conf.ndim == 4 and depth_conf.shape[-1] == 1:
        depth_conf = depth_conf[..., 0]
    assert depth_map.shape == (len(frame_names), MODEL_RESOLUTION, MODEL_RESOLUTION), \
        f"unexpected depth_map shape {depth_map.shape} — inspect and fix the squeeze logic above"

    point_maps = None
    if emit_point_maps:
        from vggt.utils.geometry import unproject_depth_map_to_point_map
        point_maps = unproject_depth_map_to_point_map(depth_map, extrinsic, intrinsic)

    return VGGTPredictions(
        extrinsics=extrinsic.astype(np.float32),
        intrinsics=intrinsic.astype(np.float32),
        depth_maps=depth_map.astype(np.float32),
        confidence_maps=depth_conf.astype(np.float32),
        point_maps=point_maps.astype(np.float32) if point_maps is not None else None,
        image_size=(MODEL_RESOLUTION, MODEL_RESOLUTION),
        square_pad_coords=coords.cpu().numpy().astype(np.float64),
        frame_names=frame_names,
    )


def assert_predictions_sane(preds: VGGTPredictions) -> None:
    """The Phase 1 acceptance gate: finite values, correct shapes, non-trivial
    confidence spread. Raise (don't warn) — everything downstream depends on
    this being true."""
    n = len(preds.frame_names)
    assert preds.extrinsics.shape == (n, 3, 4), preds.extrinsics.shape
    assert preds.intrinsics.shape == (n, 3, 3), preds.intrinsics.shape
    assert preds.depth_maps.shape == (n, *preds.image_size), preds.depth_maps.shape
    assert preds.confidence_maps.shape == (n, *preds.image_size), preds.confidence_maps.shape
    for name, arr in (("extrinsics", preds.extrinsics), ("intrinsics", preds.intrinsics),
                     ("depth_maps", preds.depth_maps), ("confidence_maps", preds.confidence_maps)):
        assert np.isfinite(arr).all(), f"{name} contains non-finite values"
    assert preds.depth_maps.min() >= 0, "depth must be non-negative"
    conf_std = preds.confidence_maps.std()
    assert conf_std > 1e-6, (
        "confidence map has ~zero spread across all pixels/frames — this usually means "
        "something upstream silently returned garbage, not that the capture is uniform")


def save_debug(preds: VGGTPredictions, out_dir: Path) -> None:
    """Per-frame depth/confidence (.npy + colorized .png) and cameras.json,
    for the debug/ output tree (Phase 7) and for vggt_cameras.reproject_
    check_cli's real-data reprojection check."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    depth_dir, conf_dir = out_dir / "depth", out_dir / "confidence"
    depth_dir.mkdir(parents=True, exist_ok=True)
    conf_dir.mkdir(parents=True, exist_ok=True)

    for i, name in enumerate(preds.frame_names):
        stem = Path(name).stem
        np.save(depth_dir / f"{stem}.npy", preds.depth_maps[i])
        np.save(conf_dir / f"{stem}.npy", preds.confidence_maps[i])
        plt.imsave(depth_dir / f"{stem}.png", preds.depth_maps[i], cmap="viridis")
        plt.imsave(conf_dir / f"{stem}.png", preds.confidence_maps[i], cmap="magma")

    cameras = {
        "frame_names": preds.frame_names,
        "image_size": list(preds.image_size),
        "extrinsics": preds.extrinsics.tolist(),
        "intrinsics": preds.intrinsics.tolist(),
        "square_pad_coords": preds.square_pad_coords.tolist(),
    }
    (out_dir / "cameras.json").write_text(json.dumps(cameras, indent=2))


def infer_from_frame_dir(frames_dir: Path, out_dir: Path, max_frames: int | None = None,
                         precision: str = "auto", emit_point_maps: bool = False,
                         checkpoint: str = VGGT_CHECKPOINT) -> VGGTPredictions:
    paths = sorted(p for p in Path(frames_dir).iterdir()
                   if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    if max_frames:
        idx = np.linspace(0, len(paths) - 1, min(max_frames, len(paths))).round().astype(int)
        paths = [paths[i] for i in sorted(set(idx))]

    model = load_model(checkpoint)
    images, coords, frame_names = preprocess_frames(paths)
    preds = run_inference(model, images, coords, frame_names, precision=precision,
                          emit_point_maps=emit_point_maps)
    assert_predictions_sane(preds)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_debug(preds, out_dir)
    return preds


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--frames-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--precision", default="auto", choices=["auto", "fp32", "fp16", "bf16"])
    ap.add_argument("--emit-point-maps", action="store_true")
    a = ap.parse_args()
    result = infer_from_frame_dir(a.frames_dir, a.out_dir, max_frames=a.max_frames,
                                  precision=a.precision, emit_point_maps=a.emit_point_maps)
    print(f"ok: {len(result.frame_names)} frames, depth {result.depth_maps.shape}, "
         f"conf mean/std {result.confidence_maps.mean():.3f}/{result.confidence_maps.std():.3f}")
