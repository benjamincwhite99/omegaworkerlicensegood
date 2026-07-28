"""VGGT-track TSDF fusion (Path B1) — Phase 4 of VGGT-RECONSTRUCTION-PLAN.md.

Pure numpy + Open3D (already pinned open3d==0.18.0 for the COLMAP worker).
No torch, no Modal — depths/confidences/extrinsics/intrinsics are plain numpy
arrays regardless of where they came from (a real VGGT run, or synthetic test
data), so this module is fully testable on CPU without a GPU or the vggt
package installed.

Open3D API note (verified against the installed 0.18.0, not assumed):
`ScalableTSDFVolume.integrate(image, intrinsic, extrinsic)` requires an
RGBDImage, not a bare depth Image — even in NoColor mode, a dummy color plane
must be supplied. depth_scale/depth_trunc are baked into
`RGBDImage.create_from_color_and_depth(...)`, not passed to `integrate()`
itself. VGGT's depth is in its own arbitrary/relative scale (not
millimeters), so depth_scale=1.0 (no rescaling) is used throughout — any unit
scaling happens later, in Phase 6's scale calibration, not here.
"""

import numpy as np

from .vggt_cameras import (
    unproject_depth_map,
    vggt_intrinsics_to_o3d,
    world_to_camera_for_open3d,
)
from .vggt_confidence import ConfidenceConfig, filter_depth

VGGT_DEFAULTS = {
    # Job `params` dict overrides these key-by-key — same pattern as
    # ctx.tier / params["surface"] / params["target_size_mm"] elsewhere in
    # reconstruction_pipeline.py. No YAML config loader: this repo has no
    # config-file convention to match, and one doesn't earn its keep for a
    # handful of scalars.
    "checkpoint": "facebook/VGGT-1B-Commercial",
    "precision": "auto",
    "max_frames": 50,               # placeholder until the Phase 0.5 VRAM sweep sets a real default
    # "absolute" is the default, not "percentile": confirmed against real
    # phoenix01 inference (2026-07-10) that VGGT's confidence has a hard
    # floor at exactly 1.0 covering the *majority* of pixels in every frame
    # (median confidence == 1.0 on all 10 sampled frames). A 60th-percentile
    # cutoff on that distribution lands back on the floor value itself, so
    # "percentile" mode was silently a no-op (kept ~100% of pixels, filtering
    # nothing). "absolute" at the official demo_colmap.py's own literal
    # default (5.0) gave a sane 6-22% high-confidence selection on the same
    # real data instead — use that as the default until a wider sample says
    # otherwise.
    "confidence_mode": "absolute",
    "confidence_percentile": 60.0,
    # 0.03, not 0.15: measured on 10 real phoenix01 frames at absolute
    # threshold 5.0 (2026-07-10), per-frame valid coverage naturally runs
    # ~0.037-0.174 — i.e. sparse high-confidence coverage is the NORMAL case
    # for this threshold, not a sign of a bad frame. 0.15 rejected 9/10 real
    # frames outright. 0.03 keeps everything except a frame with essentially
    # nothing above threshold, which is what this gate should actually catch.
    "min_valid_ratio": 0.03,
    "voxel_length": None,           # None = auto-estimate, see resolve_tsdf_params
    "sdf_trunc_multiplier": 4.0,
    "depth_trunc": None,            # None = auto-estimate, see resolve_tsdf_params
}


def _confidence_config_from_dict(cfg: dict) -> ConfidenceConfig:
    return ConfidenceConfig(
        mode=cfg.get("confidence_mode", "percentile"),
        percentile=cfg.get("confidence_percentile", 60.0),
        absolute_threshold=cfg.get("confidence_threshold", 5.0),
        per_frame_percentile=cfg.get("per_frame_percentile", True),
        min_valid_ratio=cfg.get("min_valid_ratio", 0.03),
        min_depth=cfg.get("min_depth", 0.0),
        max_depth=cfg.get("max_depth"),
        erode_px=cfg.get("erode_px", 0),
        use_existing_mask=cfg.get("use_existing_mask", True),
    )


def to_o3d_rgbd(depth: np.ndarray, depth_scale: float = 1.0, depth_trunc: float = 1e6):
    """(H,W) depth -> Open3D RGBDImage with a dummy (all-zero) color plane —
    required by ScalableTSDFVolume.integrate()'s signature even under
    color_type=NoColor (confirmed against the installed open3d==0.18.0 API;
    there is no depth-only integrate overload)."""
    import open3d as o3d

    h, w = depth.shape
    dummy_color = o3d.geometry.Image(np.zeros((h, w, 3), dtype=np.uint8))
    depth_img = o3d.geometry.Image(np.ascontiguousarray(depth, dtype=np.float32))
    return o3d.geometry.RGBDImage.create_from_color_and_depth(
        dummy_color, depth_img, depth_scale=depth_scale, depth_trunc=depth_trunc,
        convert_rgb_to_intensity=False)


def estimate_scene_diag(depths, confidences, extrinsics, intrinsics, conf_cfg: ConfidenceConfig,
                        max_sample_frames: int = 8, existing_masks=None):
    """Bounding-box diagonal of the scene, estimated by unprojecting a
    subsample of frames (vggt_cameras.unproject_depth_map) rather than
    requiring the memory-heavy full point_maps output (Phase 1's optional
    --emit-point-maps). 1st/99th percentile per axis, not min/max, so a
    handful of noisy far-outlier pixels can't blow up the estimate. Returns
    None if every sampled frame fails confidence filtering — caller must fall
    back to a fixed default in that case, not crash."""
    n = len(depths)
    if n == 0:
        return None
    idx = np.linspace(0, n - 1, min(max_sample_frames, n)).round().astype(int)
    pts = []
    for i in idx:
        existing = None if existing_masks is None else existing_masks[i]
        filtered, valid, stats = filter_depth(
            depths[i], confidences[i], conf_cfg, existing_mask=existing
        )
        if stats["frame_rejected"] or not valid.any():
            continue
        ext4 = world_to_camera_for_open3d(extrinsics[i])
        world_pts = unproject_depth_map(filtered, ext4, intrinsics[i])
        pts.append(world_pts[valid])
    if not pts:
        return None
    all_pts = np.concatenate(pts, axis=0)
    lo, hi = np.percentile(all_pts, 1, axis=0), np.percentile(all_pts, 99, axis=0)
    return float(np.linalg.norm(hi - lo))


def resolve_tsdf_params(depths, confidences, extrinsics, intrinsics,
                        conf_cfg: ConfidenceConfig, cfg: dict = VGGT_DEFAULTS,
                        existing_masks=None) -> dict:
    """Phase 4.3: auto-estimate voxel_length/sdf_trunc/depth_trunc from the
    actual data instead of a fixed constant, mirroring the reasoning (not the
    exact formula) of reconstruction_pipeline.py's _poisson_depth_for, which
    sizes its octree depth to the fused cloud's own measured point spacing
    rather than a flat tier constant."""
    voxel_length = cfg.get("voxel_length")
    depth_trunc = cfg.get("depth_trunc")
    diag = None
    if voxel_length is None or depth_trunc is None:
        diag = estimate_scene_diag(
            depths, confidences, extrinsics, intrinsics, conf_cfg,
            existing_masks=existing_masks,
        )

    if voxel_length is None:
        # Target ~512 voxels across the scene diagonal. If diag couldn't be
        # estimated (every frame rejected), there is no usable scene at all —
        # the caller's n_integrated==0 guard raises before this matters, but
        # a finite fallback keeps this function itself crash-free.
        voxel_length = (diag / 512.0) if diag else 0.01
    sdf_trunc = voxel_length * cfg.get("sdf_trunc_multiplier", 4.0)

    if depth_trunc is None:
        pooled = []
        masks = existing_masks or [None] * len(depths)
        for d, c, existing in zip(depths, confidences, masks):
            filtered, valid, stats = filter_depth(d, c, conf_cfg, existing_mask=existing)
            if not stats["frame_rejected"] and valid.any():
                pooled.append(filtered[valid])
        depth_trunc = float(np.percentile(np.concatenate(pooled), 99)) if pooled else 1e6

    return {"voxel_length": float(voxel_length), "sdf_trunc": float(sdf_trunc),
            "depth_trunc": float(depth_trunc), "estimated_scene_diag": diag}


def integrate_tsdf(depths, confidences, extrinsics, intrinsics, image_hw: tuple,
                    cfg: dict = VGGT_DEFAULTS, existing_masks=None):
    """(N,H,W) depths/confidences + (N,3,4) extrinsics + (N,3,3) intrinsics ->
    (o3d.geometry.TriangleMesh, stats). Skips (does not integrate) any frame
    whose confidence-filtered valid ratio falls below cfg's min_valid_ratio —
    mirrors reconstruction_pipeline.py's philosophy of gating before spending
    compute (e.g. select_best_frames' E201 gate) rather than integrating
    near-empty depth and hoping TSDF averaging fixes it.

    Raises RuntimeError if fewer than half the frames integrate, or if the
    extracted mesh has zero triangles — mirrors generate_mesh's E403 "empty
    Poisson output" gate in reconstruction_pipeline.py. The caller
    (vggt_worker.py) is expected to convert this into a StageError with a
    user-facing message; this module stays free of that ctx-coupled concern.
    """
    import open3d as o3d

    conf_cfg = _confidence_config_from_dict(cfg)
    existing_masks = existing_masks or [None] * len(depths)
    if len(existing_masks) != len(depths):
        raise ValueError("existing mask count must match depth count")
    params = resolve_tsdf_params(
        depths, confidences, extrinsics, intrinsics, conf_cfg, cfg,
        existing_masks=existing_masks,
    )
    volume = o3d.pipelines.integration.ScalableTSDFVolume(
        voxel_length=params["voxel_length"], sdf_trunc=params["sdf_trunc"],
        color_type=o3d.pipelines.integration.TSDFVolumeColorType.NoColor)

    h, w = image_hw
    n_integrated, per_frame = 0, []
    for depth, conf, extr, intr, existing in zip(depths, confidences, extrinsics, intrinsics, existing_masks):
        filtered, valid, stats = filter_depth(depth, conf, conf_cfg, existing_mask=existing)
        per_frame.append(stats)
        if stats["frame_rejected"]:
            continue
        rgbd = to_o3d_rgbd(filtered, depth_scale=1.0, depth_trunc=params["depth_trunc"])
        o3d_intr = vggt_intrinsics_to_o3d(intr, w, h)
        o3d_extr = world_to_camera_for_open3d(extr)
        volume.integrate(rgbd, o3d_intr, o3d_extr)
        n_integrated += 1

    n_total = len(depths)
    if n_total == 0 or n_integrated < 0.5 * n_total:
        raise RuntimeError(f"too few frames integrated ({n_integrated}/{n_total}); "
                           f"confidence filtering likely too aggressive for this capture")

    mesh = volume.extract_triangle_mesh()
    if len(mesh.triangles) == 0:
        raise RuntimeError("TSDF extraction produced an empty mesh")
    mesh.compute_vertex_normals()

    stats_out = {"n_integrated": n_integrated, "n_total": n_total, "per_frame": per_frame, **params}
    return mesh, stats_out


if __name__ == "__main__":
    print(__doc__)
