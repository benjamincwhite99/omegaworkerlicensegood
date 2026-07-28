"""Refine persisted VGGT depth by direct multi-view plane sweeping.

This is deliberately COLMAP-free: VGGT supplies cameras and anchor depth,
while neighboring RGB frames provide a bounded photometric residual.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image
from scipy.ndimage import binary_erosion

from omegaworker.persisted_vggt import PersistedVggtRun
from omegaworker.vggt_warp import warp_image_to_model_grid, warp_mask_to_model_grid


def ring_neighbors(index: int, count: int, offsets: tuple[int, ...]) -> list[int]:
    if count < 3 or not offsets or any(offset <= 0 for offset in offsets):
        raise ValueError("invalid ring-neighbor request")
    values = []
    for offset in offsets:
        for candidate in ((index - offset) % count, (index + offset) % count):
            if candidate != index and candidate not in values:
                values.append(candidate)
    return values


def scale_intrinsic(intrinsic: np.ndarray, source_hw: tuple[int, int], target_hw: tuple[int, int]):
    intrinsic = np.asarray(intrinsic, dtype=np.float64).copy()
    sy, sx = target_hw[0] / source_hw[0], target_hw[1] / source_hw[1]
    intrinsic[0] *= sx
    intrinsic[1] *= sy
    return intrinsic


def require_empty_output(path: Path) -> None:
    if path.exists() and any(path.iterdir()):
        raise FileExistsError(f"immutable output directory is not empty: {path}")
    path.mkdir(parents=True, exist_ok=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--envelope", type=Path, required=True)
    parser.add_argument("--masks-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--working-size", type=int, default=259)
    parser.add_argument("--minimum-scale", type=float, default=0.96)
    parser.add_argument("--maximum-scale", type=float, default=1.04)
    parser.add_argument("--scale-steps", type=int, default=9)
    parser.add_argument("--neighbor-offset", type=int, action="append", default=[])
    parser.add_argument("--minimum-support-views", type=int, default=2)
    parser.add_argument("--depth-consistency-relative", type=float, default=0.04)
    parser.add_argument("--regularization-weight", type=float, default=0.30)
    parser.add_argument("--minimum-cost-improvement", type=float, default=0.01)
    parser.add_argument("--mask-erode-px", type=int, default=2)
    parser.add_argument("--confidence-threshold", type=float, default=3.0)
    args = parser.parse_args()
    if args.working_size < 128 or args.scale_steps < 3:
        raise ValueError("working size or scale count is too small")
    if not 0.8 <= args.minimum_scale < 1.0 < args.maximum_scale <= 1.2:
        raise ValueError("depth scale range must be bounded around one")
    if args.minimum_support_views < 1 or args.depth_consistency_relative <= 0:
        raise ValueError("invalid support settings")

    import torch
    import torch.nn.functional as F

    if not torch.cuda.is_available():
        raise RuntimeError("photometric refinement requires CUDA")
    device = torch.device("cuda")
    started = time.monotonic()
    run = PersistedVggtRun.load(args.envelope.resolve())
    masks_root = args.masks_dir.resolve()
    output = args.output_dir.resolve()
    require_empty_output(output)
    offsets = tuple(args.neighbor_offset or (1, 2))
    target_hw = (args.working_size, args.working_size)

    images, depths, confidences, masks, intrinsics, extrinsics = [], [], [], [], [], []
    full_masks = []
    for frame in run.frames:
        with Image.open(frame.image_path) as source:
            model_image = warp_image_to_model_grid(
                source, frame.square_pad_coords, run.model_height, run.model_width
            )
        gray = np.asarray(model_image.convert("L"), dtype=np.float32) / 255.0
        mask_path = masks_root / frame.frame_name
        if not mask_path.is_file():
            raise FileNotFoundError(mask_path)
        with Image.open(mask_path) as source_mask:
            mask = warp_mask_to_model_grid(
                np.asarray(source_mask.convert("L")) >= 128,
                frame.square_pad_coords,
                run.model_height,
                run.model_width,
            )
        if args.mask_erode_px:
            mask = binary_erosion(mask, iterations=args.mask_erode_px)
        depth = np.asarray(np.load(frame.depth_path), dtype=np.float32)
        confidence = np.asarray(np.load(frame.confidence_path), dtype=np.float32)
        valid = mask & np.isfinite(depth) & (depth > 0) & (confidence >= args.confidence_threshold)

        image_tensor = torch.from_numpy(gray)[None, None].to(device)
        image_tensor = F.interpolate(image_tensor, target_hw, mode="bilinear", align_corners=True)
        mean = F.avg_pool2d(image_tensor, 7, stride=1, padding=3)
        variance = F.avg_pool2d(image_tensor.square(), 7, stride=1, padding=3) - mean.square()
        images.append((image_tensor - mean) / torch.sqrt(torch.clamp(variance, min=1e-4)))
        depths.append(
            F.interpolate(
                torch.from_numpy(depth)[None, None].to(device),
                target_hw,
                mode="bilinear",
                align_corners=True,
            )[0, 0]
        )
        confidences.append(confidence)
        full_masks.append(mask)
        masks.append(
            F.interpolate(
                torch.from_numpy(valid.astype(np.float32))[None, None].to(device),
                target_hw,
                mode="nearest",
            )[0, 0]
            > 0.5
        )
        intrinsics.append(
            torch.from_numpy(
                scale_intrinsic(
                    frame.camera.intrinsic,
                    (run.model_height, run.model_width),
                    target_hw,
                )
            ).to(device=device, dtype=torch.float32)
        )
        extrinsics.append(
            torch.from_numpy(frame.camera.world_to_camera).to(device=device, dtype=torch.float32)
        )

    height, width = target_hw
    yy, xx = torch.meshgrid(
        torch.arange(height, device=device, dtype=torch.float32),
        torch.arange(width, device=device, dtype=torch.float32),
        indexing="ij",
    )
    homogeneous = torch.stack((xx, yy, torch.ones_like(xx)), dim=-1)
    scales = torch.linspace(
        args.minimum_scale, args.maximum_scale, args.scale_steps, device=device
    )
    base_index = int(torch.argmin(torch.abs(scales - 1.0)).item())
    frame_reports = []
    for index, frame in enumerate(run.frames):
        frame_started = time.monotonic()
        inverse_k = torch.linalg.inv(intrinsics[index])
        rays = homogeneous @ inverse_k.T
        rotation = extrinsics[index][:3, :3]
        translation = extrinsics[index][:3, 3]
        neighbor_ids = ring_neighbors(index, len(run.frames), offsets)
        hypothesis_costs, hypothesis_support = [], []
        for scale in scales:
            camera_points = rays * (depths[index] * scale)[..., None]
            world = (camera_points - translation) @ rotation
            total_cost = torch.zeros((height, width), device=device)
            support = torch.zeros((height, width), device=device)
            for neighbor_index in neighbor_ids:
                target_rotation = extrinsics[neighbor_index][:3, :3]
                target_translation = extrinsics[neighbor_index][:3, 3]
                target_camera = world @ target_rotation.T + target_translation
                z = target_camera[..., 2]
                projected = target_camera @ intrinsics[neighbor_index].T
                u = projected[..., 0] / torch.clamp(projected[..., 2], min=1e-6)
                v = projected[..., 1] / torch.clamp(projected[..., 2], min=1e-6)
                grid = torch.stack(
                    (2.0 * u / max(width - 1, 1) - 1.0, 2.0 * v / max(height - 1, 1) - 1.0),
                    dim=-1,
                )[None]
                sampled_image = F.grid_sample(
                    images[neighbor_index], grid, mode="bilinear", padding_mode="zeros", align_corners=True
                )[0, 0]
                sampled_depth = F.grid_sample(
                    depths[neighbor_index][None, None],
                    grid,
                    mode="bilinear",
                    padding_mode="zeros",
                    align_corners=True,
                )[0, 0]
                sampled_mask = F.grid_sample(
                    masks[neighbor_index].float()[None, None],
                    grid,
                    mode="nearest",
                    padding_mode="zeros",
                    align_corners=True,
                )[0, 0] > 0.5
                consistent = torch.abs(z - sampled_depth) <= (
                    args.depth_consistency_relative * torch.clamp(sampled_depth, min=1e-6)
                )
                valid = (
                    masks[index]
                    & sampled_mask
                    & (z > 0)
                    & (u >= 0)
                    & (u <= width - 1)
                    & (v >= 0)
                    & (v <= height - 1)
                    & consistent
                )
                photo = torch.clamp(torch.abs(images[index][0, 0] - sampled_image), max=3.0)
                total_cost += torch.where(valid, photo, torch.zeros_like(photo))
                support += valid.float()
            mean_cost = total_cost / torch.clamp(support, min=1.0)
            mean_cost += args.regularization_weight * torch.abs(scale - 1.0)
            mean_cost = torch.where(
                support >= args.minimum_support_views,
                mean_cost,
                torch.full_like(mean_cost, 1e3),
            )
            hypothesis_costs.append(mean_cost)
            hypothesis_support.append(support)
        costs = torch.stack(hypothesis_costs)
        best_cost, best_index = torch.min(costs, dim=0)
        base_cost = costs[base_index]
        accepted = (
            masks[index]
            & torch.isfinite(best_cost)
            & (best_cost + args.minimum_cost_improvement < base_cost)
            & (best_cost < 100.0)
        )
        selected_scale = scales[best_index]
        selected_scale = torch.where(accepted, selected_scale, torch.ones_like(selected_scale))
        full_scale = F.interpolate(
            selected_scale[None, None],
            (run.model_height, run.model_width),
            mode="bilinear",
            align_corners=True,
        )[0, 0]
        full_accepted = F.interpolate(
            accepted.float()[None, None],
            (run.model_height, run.model_width),
            mode="nearest",
        )[0, 0].bool()
        cost_margin = torch.clamp(base_cost - best_cost, min=0.0)
        full_margin = F.interpolate(
            cost_margin[None, None],
            (run.model_height, run.model_width),
            mode="bilinear",
            align_corners=True,
        )[0, 0]
        source_depth = np.asarray(np.load(frame.depth_path), dtype=np.float32)
        refined_depth = source_depth * full_scale.detach().cpu().numpy().astype(np.float32)
        scale_np = selected_scale.detach().cpu().numpy()
        accepted_np = accepted.detach().cpu().numpy()
        full_accepted_np = full_accepted.detach().cpu().numpy()
        full_margin_np = full_margin.detach().cpu().numpy()
        observation_path = output / f"{Path(frame.frame_name).stem}.npz"
        np.savez_compressed(
            observation_path,
            depth=refined_depth,
            confidence=confidences[index],
            mask=full_masks[index],
            intrinsic=frame.camera.intrinsic,
            world_to_camera=frame.camera.world_to_camera,
            source=np.asarray("vggt_photometric_refined"),
            photometric_scale=scale_np.astype(np.float32),
            photometric_accepted=full_accepted_np,
            photometric_cost_margin=full_margin_np.astype(np.float32),
        )
        frame_reports.append(
            {
                "frame_name": frame.frame_name,
                "neighbors": [run.frames[value].frame_name for value in neighbor_ids],
                "accepted_pixels": int(accepted_np.sum()),
                "accepted_fraction_of_valid": float(
                    accepted_np.sum() / max(int(masks[index].sum().item()), 1)
                ),
                "selected_scale_p10": float(np.quantile(scale_np[accepted_np], 0.10))
                if accepted_np.any()
                else 1.0,
                "selected_scale_p50": float(np.median(scale_np[accepted_np]))
                if accepted_np.any()
                else 1.0,
                "selected_scale_p90": float(np.quantile(scale_np[accepted_np], 0.90))
                if accepted_np.any()
                else 1.0,
                "elapsed_seconds": time.monotonic() - frame_started,
                "artifact": str(observation_path.resolve()),
            }
        )
    report = {
        "schema_version": 1,
        "stage": "vggt_bounded_photometric_depth_refinement",
        "status": "succeeded",
        "colmap_used": False,
        "settings": {
            "working_size": args.working_size,
            "minimum_scale": args.minimum_scale,
            "maximum_scale": args.maximum_scale,
            "scale_steps": args.scale_steps,
            "neighbor_offsets": list(offsets),
            "minimum_support_views": args.minimum_support_views,
            "depth_consistency_relative": args.depth_consistency_relative,
            "regularization_weight": args.regularization_weight,
            "minimum_cost_improvement": args.minimum_cost_improvement,
            "mask_erode_px": args.mask_erode_px,
            "confidence_threshold": args.confidence_threshold,
        },
        "frames": frame_reports,
        "elapsed_seconds": time.monotonic() - started,
    }
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
