from __future__ import annotations

import numpy as np

from omegaworker.vggt_runtime.vggt_confidence import ConfidenceConfig, filter_depth


def test_masked_percentile_calibrates_within_the_object_crop() -> None:
    depth = np.ones((32, 32), dtype=np.float32)
    confidence = np.full((32, 32), 100.0, dtype=np.float32)
    confidence[8:24, 8:24] = np.linspace(0.1, 1.0, 256, dtype=np.float32).reshape(16, 16)
    mask = np.zeros((32, 32), dtype=bool)
    mask[8:24, 8:24] = True

    _, valid, stats = filter_depth(
        depth,
        confidence,
        ConfidenceConfig(mode="masked_percentile", percentile=65.0, min_valid_ratio=0.01),
        existing_mask=mask,
    )

    assert 0.5 < stats["threshold"] < 0.8
    assert valid.sum() > 0
    assert not stats["frame_rejected"]
    assert not valid[0, 0]
