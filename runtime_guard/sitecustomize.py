"""Inference-process network kill switch loaded automatically by Python."""

import atexit
import builtins
import json
import os
from pathlib import Path
import socket
import sys


FORBIDDEN = {"nvdiffrast", "dust3r", "mast3r", "dsine", "dreamsim", "pi3", "pi3x", "pycolmap"}

_original_import = builtins.__import__


def _guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
    if name.split(".", 1)[0].lower() in FORBIDDEN:
        raise ImportError(f"module blocked by Omega runtime policy: {name}")
    return _original_import(name, globals, locals, fromlist, level)


builtins.__import__ = _guarded_import


if os.environ.get("OMEGA_NETWORK_DISABLED") == "1":
    _original_connect = socket.socket.connect

    def _blocked_connect(self, address):
        if self.family != socket.AF_UNIX:
            raise RuntimeError(f"network disabled by Omega runtime policy: {address!r}")
        return _original_connect(self, address)

    socket.socket.connect = _blocked_connect

    def _blocked_create_connection(*args, **kwargs):
        raise RuntimeError("network disabled by Omega runtime policy")

    socket.create_connection = _blocked_create_connection


trace_dir = os.environ.get("OMEGA_IMPORT_TRACE_DIR")
if trace_dir:
    def _write_import_trace() -> None:
        loaded = sorted(sys.modules)
        payload = {
            "schema_version": 1,
            "stage": os.environ.get("OMEGA_STAGE_NAME", "unknown"),
            "pid": os.getpid(),
            "forbidden_loaded": [
                name for name in loaded if name.split(".", 1)[0].lower() in FORBIDDEN
            ],
            "modules": loaded,
        }
        root = Path(trace_dir)
        root.mkdir(parents=True, exist_ok=True)
        target = root / f"{payload['stage']}-{payload['pid']}.json"
        target.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    atexit.register(_write_import_trace)
