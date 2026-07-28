"""Run cached ReconViaGen with views selected only by persisted VGGT poses.

This worker is intentionally isolated from the main environment.  Execute it
with the dedicated ReconViaGen interpreter from the ReconViaGen checkout.
Neither COLMAP nor Pi3X is accepted or imported.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import time

import numpy as np
from PIL import Image


def file_hash(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest().upper()


def camera_centers(extrinsics: np.ndarray) -> np.ndarray:
    extrinsics = np.asarray(extrinsics, dtype=np.float64)
    rotation = extrinsics[:, :3, :3]
    translation = extrinsics[:, :3, 3]
    return -np.einsum("nij,nj->ni", rotation.transpose(0, 2, 1), translation)


def farthest_point_indices(points: np.ndarray, count: int) -> list[int]:
    points = np.asarray(points, dtype=np.float64)
    if count < 1 or count > len(points):
        raise ValueError("invalid farthest-point sample count")
    selected = [int(np.argmax(np.linalg.norm(points - points.mean(axis=0), axis=1)))]
    distances = np.linalg.norm(points - points[selected[0]], axis=1)
    while len(selected) < count:
        index = int(np.argmax(distances))
        selected.append(index)
        distances = np.minimum(distances, np.linalg.norm(points - points[index], axis=1))
    return sorted(selected)


def apply_foreground_mask(
    image: Image.Image, mask: Image.Image, *, threshold: int = 127
) -> Image.Image:
    """Return RGBA input so ReconViaGen trusts the persisted object mask."""
    if not 0 <= threshold <= 255:
        raise ValueError("mask threshold must be in [0, 255]")
    rgb = image.convert("RGB")
    alpha = mask.convert("L")
    if alpha.size != rgb.size:
        alpha = alpha.resize(rgb.size, Image.Resampling.NEAREST)
    alpha_array = np.asarray(alpha)
    binary = Image.fromarray(np.where(alpha_array > threshold, 255, 0).astype(np.uint8))
    rgba = rgb.convert("RGBA")
    rgba.putalpha(binary)
    return rgba


def mesh_metrics(mesh) -> dict[str, object]:
    return {
        "vertices": int(len(mesh.vertices)),
        "triangles": int(len(mesh.faces)),
        "components": int(mesh.body_count),
        "watertight": bool(mesh.is_watertight),
        "winding_consistent": bool(mesh.is_winding_consistent),
        "area": float(mesh.area),
        "volume": float(mesh.volume),
        "extents": [float(value) for value in mesh.extents],
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--camera-json", type=Path, required=True)
    parser.add_argument("--images-dir", type=Path, required=True)
    parser.add_argument("--masks-dir", type=Path)
    parser.add_argument("--mask-threshold", type=int, default=127)
    parser.add_argument("--pipeline-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--views", type=int, default=12)
    parser.add_argument("--exclude-frame", action="append", default=[])
    parser.add_argument("--selected-frame", action="append", default=[])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--sparse-steps", type=int, default=30)
    parser.add_argument("--slat-steps", type=int, default=12)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"immutable output already exists: {args.output}")
    if args.views < 4 or args.sparse_steps < 1 or args.slat_steps < 1:
        raise ValueError("invalid ReconViaGen settings")

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    import torch
    from trellis.pipelines import TrellisVGGTTo3DPipeline

    started = time.monotonic()
    camera_json = args.camera_json.resolve()
    images_dir = args.images_dir.resolve()
    pipeline_dir = args.pipeline_dir.resolve()
    with camera_json.open("r", encoding="utf-8") as handle:
        camera_payload = json.load(handle)
    frame_names = list(camera_payload["frame_names"])
    extrinsics = np.asarray(camera_payload["extrinsics"], dtype=np.float64)
    excluded = set(args.exclude_frame)
    unknown_exclusions = excluded - set(frame_names)
    if unknown_exclusions:
        raise ValueError(f"unknown excluded frames: {sorted(unknown_exclusions)}")
    keep = np.asarray([name not in excluded for name in frame_names], dtype=bool)
    frame_names = [name for name, retained in zip(frame_names, keep, strict=True) if retained]
    extrinsics = extrinsics[keep]
    if args.views > len(frame_names):
        raise ValueError("requested views exceed non-excluded camera count")
    centers = camera_centers(extrinsics)
    if args.selected_frame:
        requested = list(args.selected_frame)
        if len(requested) != args.views or len(set(requested)) != len(requested):
            raise ValueError("selected frames must be unique and match --views")
        unknown = set(requested) - set(frame_names)
        if unknown:
            raise ValueError(f"selected frames are not available: {sorted(unknown)}")
        indices = [frame_names.index(name) for name in requested]
        selected_names = requested
        selection_method = "explicit_detail_profile_view_set"
    else:
        indices = farthest_point_indices(centers, min(args.views, len(frame_names)))
        selected_names = [frame_names[index] for index in indices]
        selection_method = "farthest_point_sampling_on_persisted_vggt_camera_centers"
    paths = [images_dir / name for name in selected_names]
    missing = [str(path) for path in paths if not path.exists()]
    if missing:
        raise FileNotFoundError(f"missing selected images: {missing}")
    if args.masks_dir is None:
        images = [Image.open(path).convert("RGB") for path in paths]
        mask_paths: list[Path] = []
    else:
        masks_dir = args.masks_dir.resolve()
        mask_paths = [masks_dir / name for name in selected_names]
        missing_masks = [str(path) for path in mask_paths if not path.exists()]
        if missing_masks:
            raise FileNotFoundError(f"missing selected masks: {missing_masks}")
        images = [
            apply_foreground_mask(
                Image.open(image_path),
                Image.open(mask_path),
                threshold=args.mask_threshold,
            )
            for image_path, mask_path in zip(paths, mask_paths, strict=True)
        ]
    print(
        json.dumps(
            {
                "stage": "load",
                "colmap_used": False,
                "pi3x_used": False,
                "selected_frames": selected_names,
            }
        ),
        flush=True,
    )

    torch.cuda.reset_peak_memory_stats()
    load_started = time.monotonic()
    pipeline = TrellisVGGTTo3DPipeline.from_pretrained(str(pipeline_dir))
    pipeline._device = torch.device("cuda")
    pipeline.low_vram = True
    if hasattr(pipeline, "birefnet_model"):
        pipeline.birefnet_model.to("cuda")
    if hasattr(pipeline, "VGGT_model"):
        pipeline.VGGT_model.to("cuda")
    load_seconds = time.monotonic() - load_started
    print(json.dumps({"stage": "model_loaded", "seconds": load_seconds}), flush=True)

    processed = [pipeline.preprocess_image(image) for image in images]
    inference_started = time.monotonic()
    outputs, _, _ = pipeline.run(
        image=processed,
        seed=args.seed,
        formats=["mesh"],
        preprocess_image=False,
        sparse_structure_sampler_params={
            "steps": args.sparse_steps,
            "cfg_strength": 7.5,
            "cfg_interval": [0.6, 1.0],
            "guidance_rescale": 0.7,
            "rescale_t": 5.0,
        },
        slat_sampler_params={
            "steps": args.slat_steps,
            "cfg_strength": 7.5,
            "cfg_interval": [0.6, 1.0],
            "guidance_rescale": 0.5,
            "rescale_t": 3.0,
        },
        mode="multidiffusion",
    )
    inference_seconds = time.monotonic() - inference_started
    mesh = outputs["mesh"][0].to_trimesh()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    mesh.export(args.output)
    import trimesh

    reloaded = trimesh.load(args.output, force="mesh", process=True)
    report = {
        "schema_version": 1,
        "stage": "reconviagen_vggt_selected_topology_proposal",
        "status": "succeeded",
        "colmap_used": False,
        "pi3x_used": False,
        "inputs": {
            "camera_json": str(camera_json),
            "camera_json_sha256": file_hash(camera_json),
            "images_dir": str(images_dir),
            "masks_dir": str(args.masks_dir.resolve()) if args.masks_dir else None,
            "selected_mask_sha256": [file_hash(path) for path in mask_paths],
            "pipeline_dir": str(pipeline_dir),
        },
        "settings": {
            "views": len(indices),
            "seed": args.seed,
            "sparse_steps": args.sparse_steps,
            "slat_steps": args.slat_steps,
            "mode": "multidiffusion",
            "low_vram": True,
            "view_selection": selection_method,
            "selected_indices": indices,
            "selected_frames": selected_names,
            "excluded_frames": sorted(excluded),
            "foreground_masking": args.masks_dir is not None,
            "mask_threshold": args.mask_threshold if args.masks_dir is not None else None,
        },
        "mesh": mesh_metrics(reloaded),
        "output": str(args.output.resolve()),
        "output_sha256": file_hash(args.output),
        "timings": {
            "model_load_seconds": load_seconds,
            "inference_seconds": inference_seconds,
            "total_seconds": time.monotonic() - started,
        },
        "peak_vram_gib": float(torch.cuda.max_memory_allocated() / 2**30),
    }
    args.output.with_suffix(".json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
