"""Select the largest watertight component from a topology proposal."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path


def file_hash(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest().upper()


def metrics(mesh) -> dict[str, object]:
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
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"immutable output already exists: {args.output}")

    import trimesh

    source = args.input.resolve()
    mesh = trimesh.load(source, force="mesh", process=True)
    components = list(mesh.split(only_watertight=False))
    if not components:
        raise RuntimeError("input mesh has no components")
    ranked = sorted(components, key=lambda item: item.area, reverse=True)
    largest = ranked[0]
    if not largest.is_watertight or not largest.is_winding_consistent:
        raise RuntimeError("largest proposal component failed topology gate")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    largest.export(args.output)
    reloaded = trimesh.load(args.output, force="mesh", process=True)
    report = {
        "schema_version": 1,
        "stage": "select_largest_watertight_topology_component",
        "status": "succeeded",
        "colmap_used": False,
        "pi3x_used": False,
        "input": str(source),
        "input_sha256": file_hash(source),
        "components": [metrics(component) for component in ranked],
        "selected": metrics(reloaded),
        "output": str(args.output.resolve()),
        "output_sha256": file_hash(args.output),
    }
    args.output.with_suffix(".json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
