#!/usr/bin/env python3
"""Generate the immutable Python distribution allowlist from the clean runtime."""

from __future__ import annotations

import argparse
from hashlib import sha256
import importlib.metadata
import json
from pathlib import Path


CLASSIFIER_TO_SPDX = {
    "License :: OSI Approved :: Apache Software License": "Apache-2.0",
    "License :: OSI Approved :: BSD License": "BSD-3-Clause",
    "License :: OSI Approved :: MIT License": "MIT",
    "License :: OSI Approved :: Python Software Foundation License": "PSF-2.0",
    "License :: OSI Approved :: GNU Lesser General Public License v2 (LGPLv2)": "LGPL-2.0-only",
    "License :: OSI Approved :: GNU Lesser General Public License v3 (LGPLv3)": "LGPL-3.0-only",
}
LICENSE_ALIASES = {
    "apache license 2.0": "Apache-2.0",
    "apache 2.0": "Apache-2.0",
    "apache-2.0": "Apache-2.0",
    "bsd": "BSD-3-Clause",
    "bsd-3-clause": "BSD-3-Clause",
    "bsd-2-clause": "BSD-2-Clause",
    "gnu general public license": "GPL-3.0-only",
    "isc license": "ISC",
    "mit": "MIT",
    "mit license": "MIT",
    "mpl-2.0": "MPL-2.0",
    "mpl-2.0 and mit": "MPL-2.0 AND MIT",
    "nvidia proprietary software": "LicenseRef-NVIDIA-Proprietary",
    "psf-2.0": "PSF-2.0",
}
OBLIGATIONS = {
    "Apache-2.0": ["retain-license", "retain-copyright", "retain-notice", "state-changes"],
    "BSD-3-Clause": ["retain-license", "retain-copyright", "no-endorsement"],
    "BSD-2-Clause": ["retain-license", "retain-copyright"],
    "GPL-3.0-only": ["hosted-internal-use-only", "source-and-gpl-terms-if-conveyed"],
    "ISC": ["retain-license", "retain-copyright"],
    "MIT": ["retain-license", "retain-copyright"],
    "MPL-2.0": ["retain-license", "source-modified-covered-files"],
    "PSF-2.0": ["retain-license", "retain-copyright"],
    "LGPL-2.0-only": ["retain-license", "relinkability-if-distributed"],
    "LGPL-3.0-only": ["retain-license", "relinkability-if-distributed"],
    "MPL-2.0 AND MIT": ["retain-license", "source-modified-covered-files-if-conveyed"],
    "LicenseRef-NVIDIA-Proprietary": ["hosted-internal-use-only", "do-not-redistribute"],
    "LicenseRef-NVIDIA-CUDA-EULA": ["hosted-internal-use-only", "follow-nvidia-eula"],
}
EVIDENCE_OVERRIDES = {
    "antlr4-python3-runtime": ("BSD-3-Clause", "https://github.com/antlr/antlr4/blob/4.9.3/LICENSE.txt"),
    "cuda-toolkit": ("LicenseRef-NVIDIA-CUDA-EULA", "https://docs.nvidia.com/cuda/eula/index.html"),
    "ptyprocess": ("ISC", "https://github.com/pexpect/ptyprocess/blob/0.7.0/LICENSE"),
    "tokenizers": ("Apache-2.0", "https://github.com/huggingface/tokenizers/blob/v0.22.2/LICENSE"),
    "transformers": ("Apache-2.0", "https://github.com/huggingface/transformers/blob/v5.13.0/LICENSE"),
    "uniception": ("BSD-3-Clause", "https://github.com/castacks/UniCeption/blob/802ebc1783d71bbaa9d139c88d87d062ad18ce62/LICENSE"),
}


def infer_spdx(distribution: importlib.metadata.Distribution) -> str:
    expression = str(distribution.metadata.get("License-Expression") or "").strip()
    if expression:
        return expression
    raw = str(distribution.metadata.get("License") or "").strip().lower()
    if raw in LICENSE_ALIASES:
        return LICENSE_ALIASES[raw]
    if raw.startswith("gnu general public license"):
        return "GPL-3.0-only"
    if raw.startswith("apache license"):
        return "Apache-2.0"
    for classifier in distribution.metadata.get_all("Classifier") or []:
        if classifier in CLASSIFIER_TO_SPDX:
            return CLASSIFIER_TO_SPDX[classifier]
    return "NOASSERTION"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    packages = []
    for dist in importlib.metadata.distributions():
        name = str(dist.metadata.get("Name") or "").strip()
        if not name:
            continue
        spdx = infer_spdx(dist)
        evidence_uri = None
        if name.lower() in EVIDENCE_OVERRIDES:
            spdx, evidence_uri = EVIDENCE_OVERRIDES[name.lower()]
        license_files = []
        record_sha256 = None
        for relative in dist.files or []:
            normalized = str(relative).replace("\\", "/")
            leaf = Path(normalized).name.lower()
            path = Path(dist.locate_file(relative))
            if leaf == "record" and ".dist-info/" in normalized and path.is_file():
                record_sha256 = sha256(path.read_bytes()).hexdigest()
            if not leaf.startswith(("license", "licence", "copying", "notice")):
                continue
            if path.is_file():
                license_files.append({"path": normalized, "sha256": sha256(path.read_bytes()).hexdigest()})
        packages.append(
            {
                "name": name,
                "version": dist.version,
                "spdx": spdx,
                "obligations": OBLIGATIONS.get(spdx, ["manual-review"]),
                "license_files": sorted(license_files, key=lambda row: row["path"]),
                "license_evidence_uri": evidence_uri,
                "installed_record_sha256": record_sha256,
            }
        )
    packages.sort(key=lambda row: row["name"].lower())
    payload = {"schema_version": 1, "packages": packages}
    args.output.resolve().write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    unknown = [
        row["name"] for row in packages
        if row["spdx"] == "NOASSERTION"
        or (not row["license_files"] and not row["license_evidence_uri"])
    ]
    if unknown:
        print("manual license review required: " + ", ".join(unknown))
        return 3
    print(f"wrote {len(packages)} approved distributions to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
