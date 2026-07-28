"""Generate masks with only the approved local BiRefNet checkpoint."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from omegaworker.video import generate_birefnet_masks


EXPECTED_REVISION = "e2bf8e4460fc8fa32bba5ea4d94b3233d367b0e4"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--frames-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    args = parser.parse_args()
    if os.environ.get("OMEGA_NETWORK_DISABLED") != "1":
        raise RuntimeError("BiRefNet must run with the network guard enabled")
    checkpoint = args.checkpoint_dir.resolve()
    if EXPECTED_REVISION not in checkpoint.as_posix():
        raise RuntimeError("BiRefNet checkpoint is not the approved immutable revision")
    report = generate_birefnet_masks(args.frames_dir, args.output_dir, checkpoint)
    (args.output_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
