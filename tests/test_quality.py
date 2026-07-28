from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from omegaworker.quality import build_object_crops, select_quality_frames, split_detail_views


def _fixture_frames(root: Path, count: int = 6) -> tuple[Path, Path]:
    frames, masks = root / "candidate-frames", root / "candidate-masks"
    frames.mkdir()
    masks.mkdir()
    for index in range(count):
        image = np.full((32, 32, 3), 100 + index * 10, dtype=np.uint8)
        image[10:22, 10:22] = 255 if index % 2 else 0
        mask = np.zeros((32, 32), dtype=np.uint8)
        mask[8:24, 9:25] = 255
        name = f"f_{index + 1:06d}.png"
        Image.fromarray(image).save(frames / name)
        Image.fromarray(mask).save(masks / name)
    return frames, masks


def test_quality_selection_is_deterministic_and_copies_masks(tmp_path: Path) -> None:
    frames, masks = _fixture_frames(tmp_path)
    first = select_quality_frames(frames, masks, tmp_path / "a-frames", tmp_path / "a-masks", count=3)
    second = select_quality_frames(frames, masks, tmp_path / "b-frames", tmp_path / "b-masks", count=3)
    assert first["selected_count"] == 3
    assert [row["candidate_index"] for row in first["frames"]] == [row["candidate_index"] for row in second["frames"]]
    assert len(list((tmp_path / "a-frames").glob("*.png"))) == 3
    assert len(list((tmp_path / "a-masks").glob("*.png"))) == 3


def test_object_crops_are_square_and_auditable(tmp_path: Path) -> None:
    frames, masks = _fixture_frames(tmp_path, count=2)
    result = build_object_crops(frames, masks, tmp_path / "crops", tmp_path / "crop-masks", padding_fraction=0.15)
    manifest = json.loads((tmp_path / "crop-manifest.json").read_text(encoding="utf-8"))
    assert result == manifest
    assert len(manifest["crops"]) == 2
    for row in manifest["crops"]:
        assert row["left"] >= 0 and row["top"] >= 0
        with Image.open(tmp_path / "crops" / row["frame_name"]) as image:
            assert image.size == (row["size"], row["size"])


def test_detail_view_splits_are_disjoint_and_orbit_spread() -> None:
    names = [f"f_{index:06d}.png" for index in range(1, 49)]
    splits = split_detail_views(names)
    assert {key: len(value) for key, value in splits.items()} == {
        "proposal_a": 12,
        "proposal_b": 12,
        "selection_evidence": 12,
        "validation_only": 12,
    }
    assert len(set().union(*map(set, splits.values()))) == 48
