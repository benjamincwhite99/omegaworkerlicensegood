"""Run the pinned commercial VGGT envelope without registration software."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import time

import numpy as np
from PIL import Image


EXPECTED_MODEL = "facebook/VGGT-1B-Commercial"
EXPECTED_REVISION = "ebb29a532abe92960eeb6903a5530f16990ef4ab"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--frames-dir", type=Path, required=True)
    parser.add_argument("--masks-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-frames", type=int, default=48)
    parser.add_argument("--confidence-threshold", type=float, default=3.0)
    args = parser.parse_args()
    if os.environ.get("HF_HUB_OFFLINE") != "1" or os.environ.get("OMEGA_NETWORK_DISABLED") != "1":
        raise RuntimeError("VGGT must run offline with the network guard enabled")
    model_path = Path(os.environ["OMEGA_VGGT_MODEL_PATH"]).resolve()
    if EXPECTED_REVISION not in model_path.as_posix():
        raise RuntimeError(f"VGGT snapshot is not the approved revision: {model_path}")
    output = args.output_dir.resolve()
    if output.exists():
        raise FileExistsError(output)
    images_dir, predictions_dir = output / "input_images", output / "predictions"
    images_dir.mkdir(parents=True)
    paths = sorted(path for path in args.frames_dir.resolve().iterdir() if path.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if len(paths) != args.max_frames:
        raise RuntimeError(f"expected {args.max_frames} prepared frames; found {len(paths)}")
    for source in paths:
        shutil.copy2(source, images_dir / source.name)

    from omegaworker.vggt_runtime.vggt_cameras import warp_mask_through_square_pad
    from omegaworker.vggt_runtime.vggt_fusion import integrate_tsdf
    from omegaworker.vggt_runtime.vggt_infer import infer_from_frame_dir

    started = time.monotonic()
    predictions = infer_from_frame_dir(images_dir, predictions_dir, max_frames=None, precision="auto", emit_point_maps=False)
    masks = []
    for name, coordinates in zip(predictions.frame_names, predictions.square_pad_coords, strict=True):
        with Image.open(args.masks_dir.resolve() / name) as image:
            source_mask = np.asarray(image.convert("L")) > 127
        masks.append(warp_mask_through_square_pad(source_mask, coordinates, int(predictions.image_size[0])))
    mesh, fusion = integrate_tsdf(
        predictions.depth_maps,
        predictions.confidence_maps,
        predictions.extrinsics,
        predictions.intrinsics,
        predictions.image_size,
        cfg={"confidence_mode":"absolute","confidence_threshold":args.confidence_threshold,"min_valid_ratio":0.005,"erode_px":1,"use_existing_mask":True},
        existing_masks=masks,
    )
    import open3d as o3d

    native = output / "native_vggt.ply"
    if not o3d.io.write_triangle_mesh(str(native), mesh):
        raise RuntimeError("failed to write VGGT mesh")
    report = {
        "schema_version": 1,
        "stage": "commercial_vggt_envelope",
        "status": "succeeded",
        "model": EXPECTED_MODEL,
        "revision": EXPECTED_REVISION,
        "offline": True,
        "frame_count": len(predictions.frame_names),
        "native_mesh": str(native),
        "native_vertices": len(mesh.vertices),
        "native_triangles": len(mesh.triangles),
        "fusion": {key:value for key,value in fusion.items() if key != "per_frame"},
        "elapsed_seconds": time.monotonic() - started,
    }
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
