#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of gxtb-rs.
"""Verify a multipart GXNN checkpoint and optionally assemble it into one file.

No weights ship with gxtb-rs since 0.4.7. The 0.4.4-0.4.6 source archives
carry their checkpoint as four parts plus a JSON manifest; point --manifest
at that manifest, assemble with --output and pass the result to --nn PATH.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil


def verify_parts(manifest_path):
    manifest_path = Path(manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest["format"] != "GXNN-concatenated-parts-v1":
        raise ValueError("unsupported model parts manifest")
    digest = hashlib.sha256()
    size = 0
    paths = []
    for part in manifest["parts"]:
        name = part["file"]
        if Path(name).name != name or "/" in name or "\\" in name:
            raise ValueError("model parts must be adjacent plain filenames")
        path = manifest_path.parent / name
        part_digest = hashlib.sha256()
        part_size = 0
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                part_digest.update(block)
                digest.update(block)
                part_size += len(block)
        if part_size != part["bytes"] or part_digest.hexdigest() != part["sha256"]:
            raise ValueError(f"model part integrity failure: {name}")
        paths.append(path)
        size += part_size
    if size != manifest["bytes"] or digest.hexdigest() != manifest["sha256"]:
        raise ValueError("assembled model integrity failure")
    return manifest, paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True, help="the parts manifest, e.g. gxtb-weakness.parts.json; the parts sit beside it")
    parser.add_argument("--output", type=Path, help="write a GXNN file; existing files are refused")
    args = parser.parse_args()
    manifest, paths = verify_parts(args.manifest)
    if args.output is not None:
        with args.output.open("xb") as destination:
            for path in paths:
                with path.open("rb") as source:
                    shutil.copyfileobj(source, destination)
    print(f"Verified {manifest['bytes']} bytes, SHA-256 {manifest['sha256']}")


if __name__ == "__main__":
    main()
