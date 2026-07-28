"""Run only the pinned Apache MapAnything checkpoint, offline."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from omegaworker.policy import sha256_file


EXPECTED_REVISION = "00f9c245bbcb60522d1ed7f9e9d88462c6e3f38a"
EXPECTED_DINOV2_SHA256 = "baf8467e50af277596bbbafa06887c177ee899ab46033649c383577d7e9309d3"


def calibrated_confidence(raw: np.ndarray) -> np.ndarray:
    value = np.asarray(raw, dtype=np.float32)
    finite = np.isfinite(value)
    result = np.zeros_like(value)
    if finite.any():
        low, high = np.percentile(value[finite], [5, 95])
        result[finite] = np.clip((value[finite] - low) / max(high - low, 1e-12), 0, 1)
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--frames-dir", type=Path, required=True)
    parser.add_argument("--masks-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--mapanything-root", type=Path, required=True)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--dinov2-source", type=Path, required=True)
    parser.add_argument("--dinov2-checkpoint", type=Path, required=True)
    args = parser.parse_args()
    if os.environ.get("HF_HUB_OFFLINE") != "1" or os.environ.get("OMEGA_NETWORK_DISABLED") != "1":
        raise RuntimeError("MapAnything must run offline")
    checkpoint = args.checkpoint_dir.resolve()
    if EXPECTED_REVISION not in checkpoint.as_posix():
        raise RuntimeError("MapAnything checkpoint is not the approved immutable revision")
    output = args.output_dir.resolve()
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    frames = sorted(args.frames_dir.resolve().glob("*.png"))
    import torch
    dinov2_source = args.dinov2_source.resolve()
    dinov2_checkpoint = args.dinov2_checkpoint.resolve()
    if not (dinov2_source / "hubconf.py").is_file():
        raise FileNotFoundError(f"pinned DINOv2 inference source is incomplete: {dinov2_source}")
    if sha256_file(dinov2_checkpoint) != EXPECTED_DINOV2_SHA256:
        raise RuntimeError("DINOv2 checkpoint hash differs from the approved lock")
    original_hub_load = torch.hub.load

    def load_pinned_dinov2(repo_or_dir, model, *hub_args, **hub_kwargs):
        if repo_or_dir != "facebookresearch/dinov2":
            return original_hub_load(repo_or_dir, model, *hub_args, **hub_kwargs)
        if model != "dinov2_vitg14":
            raise RuntimeError(f"unapproved DINOv2 model requested: {model}")
        hub_kwargs.pop("force_reload", None)
        hub_kwargs.pop("pretrained", None)
        result = original_hub_load(
            str(dinov2_source), model, *hub_args, source="local", pretrained=False, **hub_kwargs
        )
        state = torch.load(dinov2_checkpoint, map_location="cpu", weights_only=True)
        result.load_state_dict(state, strict=True)
        return result

    torch.hub.load = load_pinned_dinov2
    from mapanything.models import MapAnything
    from mapanything.utils.cropping import crop_resize_if_necessary
    from mapanything.utils.image import load_images

    model = MapAnything.from_pretrained(str(checkpoint)).to("cuda").eval()
    views = load_images([str(path) for path in frames])
    with torch.inference_mode():
        predictions = model.infer(views, memory_efficient_inference=True, minibatch_size=1, use_amp=True, amp_dtype="bf16", apply_mask=True, mask_edges=True)
    rows = []
    for frame, prediction in zip(frames, predictions, strict=True):
        depth = prediction["depth_z"][0].squeeze(-1).cpu().numpy().astype(np.float32)
        raw = prediction["conf"][0].cpu().numpy().astype(np.float32)
        intrinsic = prediction["intrinsics"][0].cpu().numpy().astype(np.float64)
        camera_to_world = prediction["camera_poses"][0].cpu().numpy().astype(np.float64)
        internal = prediction["mask"][0].squeeze(-1).cpu().numpy().astype(bool)
        with Image.open(frame) as handle:
            image = ImageOps.exif_transpose(handle).convert("RGB")
        with Image.open(args.masks_dir.resolve() / frame.name) as handle:
            source_mask = np.asarray(ImageOps.exif_transpose(handle).convert("L"))
        _, transformed = crop_resize_if_necessary(image, resolution=depth.shape[::-1], additional_quantities=[source_mask])
        mask = (np.asarray(transformed[0]) > 127) & internal & np.isfinite(depth) & (depth > 0)
        artifact = output / f"{frame.stem}.npz"
        np.savez_compressed(artifact, depth=depth, confidence=calibrated_confidence(raw), intrinsic=intrinsic, world_to_camera=np.linalg.inv(camera_to_world), mask=mask)
        rows.append({"frame_name":frame.name,"artifact":str(artifact),"valid_fraction":float(mask.mean())})
    report = {"schema_version":1,"stage":"mapanything_apache_image_only","status":"succeeded","model":"facebook/map-anything-apache","revision":EXPECTED_REVISION,"offline":True,"frames":rows}
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
