"""Commercial worker command line interface."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .pipeline import PipelineConfig, run_pipeline
from .policy import audit_environment, fetch_models, generate_sbom, verify_run


DEFAULT_RUNTIME_ROOT = Path("/srv/omegaworker/runtime")
DEFAULT_MODEL_CACHE = Path("/srv/omegaworker/models")


def _print(payload: dict[str, object]) -> None:
    print(json.dumps(payload, indent=2, sort_keys=True))


def _run(args: argparse.Namespace) -> int:
    config = PipelineConfig(
        video=args.video,
        output_dir=args.output_dir,
        runtime_root=args.runtime_root,
        model_cache=args.model_cache,
        frame_count=args.frame_count,
        seed=args.seed,
        target_triangles=args.target_triangles,
    )
    _print(run_pipeline(config))
    return 0


def _fetch(args: argparse.Namespace) -> int:
    _print(fetch_models(args.cache_dir, offline=args.offline, write_lock=args.lock))
    return 0


def _audit(args: argparse.Namespace) -> int:
    report = audit_environment(
        strict_environment=not args.repository_only,
        runtime_root=args.runtime_root,
    )
    if args.sbom:
        report["sbom"] = str(generate_sbom(args.sbom))
    _print(report)
    return 0


def _verify(args: argparse.Namespace) -> int:
    _print(verify_run(args.run_dir))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="omegaworker")
    commands = parser.add_subparsers(dest="command", required=True)

    run = commands.add_parser("run", help="run the licensed phone-video-to-STL pipeline")
    run.add_argument("--video", type=Path, required=True)
    run.add_argument("--output-dir", type=Path, required=True)
    run.add_argument("--runtime-root", type=Path, default=DEFAULT_RUNTIME_ROOT)
    run.add_argument("--model-cache", type=Path, default=DEFAULT_MODEL_CACHE)
    run.add_argument("--frame-count", type=int, default=48)
    run.add_argument("--seed", type=int, default=0)
    run.add_argument("--target-triangles", type=int, default=500_000)
    run.set_defaults(handler=_run)

    fetch = commands.add_parser("fetch-models", help="fetch only approved immutable models")
    fetch.add_argument("--cache-dir", type=Path, default=DEFAULT_MODEL_CACHE)
    fetch.add_argument("--offline", action="store_true")
    fetch.add_argument("--lock", action="store_true", help="write an artifact hash manifest")
    fetch.set_defaults(handler=_fetch)

    audit = commands.add_parser("audit-licenses", help="fail closed on undeclared code or models")
    audit.add_argument("--runtime-root", type=Path)
    audit.add_argument("--repository-only", action="store_true")
    audit.add_argument("--sbom", type=Path)
    audit.set_defaults(handler=_audit)

    verify = commands.add_parser("verify-run", help="verify immutable run artifacts and gates")
    verify.add_argument("run_dir", type=Path)
    verify.set_defaults(handler=_verify)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    return int(args.handler(args))
