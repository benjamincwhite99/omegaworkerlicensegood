"""Run only the pinned Apache-2.0 DA3-BASE model on VGGT cameras."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

from omegaworker.persisted_vggt import PersistedVggtRun, model_intrinsic_to_original


EXPECTED_REVISION = "f4a6c9b3c95e41c82048423d3493a81ec3fa810e"


def calibrated_confidence(raw: np.ndarray) -> np.ndarray:
    value = np.asarray(raw, dtype=np.float32)
    finite = np.isfinite(value)
    result = np.zeros_like(value)
    if finite.any():
        low, high = np.percentile(value[finite], [5, 95])
        result[finite] = 1.0 if high <= low + 1e-12 and high > 0 else np.clip((value[finite] - low) / max(high - low, 1e-12), 0, 1)
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--envelope", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--process-resolution", type=int, default=504)
    args = parser.parse_args()
    if os.environ.get("HF_HUB_OFFLINE") != "1" or os.environ.get("OMEGA_NETWORK_DISABLED") != "1":
        raise RuntimeError("DA3 must run offline")
    checkpoint = args.checkpoint_dir.resolve()
    if EXPECTED_REVISION not in checkpoint.as_posix():
        raise RuntimeError("DA3 checkpoint is not the approved immutable revision")
    output = args.output_dir.resolve()
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    run = PersistedVggtRun.load(args.envelope)
    import torch
    from depth_anything_3.api import DepthAnything3

    model = DepthAnything3.from_pretrained(str(checkpoint)).to(torch.device("cuda")).eval()
    prediction = model.inference(
        image=[str(frame.image_path) for frame in run.frames],
        extrinsics=np.stack([frame.camera.world_to_camera for frame in run.frames]),
        intrinsics=np.stack([model_intrinsic_to_original(frame.camera.intrinsic, frame.square_pad_coords, run.model_height, run.model_width) for frame in run.frames]),
        align_to_input_ext_scale=True,
        process_res=args.process_resolution,
        ref_view_strategy="middle",
    )
    depth, raw_confidence, intrinsics = np.asarray(prediction.depth), np.asarray(prediction.conf), np.asarray(prediction.intrinsics)
    if depth.ndim == 4 and depth.shape[0] == 1:
        depth, raw_confidence, intrinsics = depth[0], raw_confidence[0], intrinsics[0]
    rows = []
    for index, frame in enumerate(run.frames):
        artifact = output / f"{Path(frame.frame_name).stem}.npz"
        confidence = calibrated_confidence(raw_confidence[index])
        np.savez_compressed(artifact, depth=depth[index], confidence=confidence, intrinsic=intrinsics[index], world_to_camera=frame.camera.world_to_camera)
        rows.append({"frame_name":frame.frame_name,"artifact":str(artifact)})
    report = {"schema_version":1,"stage":"da3_base_vggt_conditioned","status":"succeeded","model":"depth-anything/DA3-BASE","revision":EXPECTED_REVISION,"offline":True,"frames":rows}
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
