#!/usr/bin/env python3
"""Hash the sanitized source runtime used by inference."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from omegaworker.policy import sha256_source_tree


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runtime-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.runtime_root.resolve()
    sources = []
    for name in ("reconviagen", "map-anything", "depth-anything-3", "dinov2", "LICENSES"):
        tree_sha256, files = sha256_source_tree(root / name)
        sources.append({"name": name, "tree_sha256": tree_sha256, "files": files})
    args.output.resolve().write_text(
        json.dumps({"schema_version": 1, "sources": sources}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"wrote sanitized source hashes to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
