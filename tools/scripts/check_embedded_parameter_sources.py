#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of gxtb-rs.
"""Check embedded numeric arrays against the pinned public axtb snapshot.

This establishes present numerical equivalence, not historical authorship.
The default is read-only. --report PATH explicitly writes a JSON report.
Python >= 3.10 and the standard library are sufficient; no code is imported
or executed from the upstream snapshot and no parameters are rewritten.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LOCK_PATH = "tools/scripts/axtb_import/upstream.lock.json"
VENDOR_PATH = "third_party/vendor/axtb-0.2.0"

# Local file/symbol/count, public file/symbol/count. A shorter local array
# deliberately compares the prefix; it is never expanded or changed here.
TABLES = (
    ("src/formula/eeqbc_data.rs", "PAULING_EN", 118,
     "crates/base/src/elements.rs", "PAULING_EN", 118),
    ("src/formula/eeqbc_data.rs", "VDWRAD_PACKED", 5356,
     "crates/gxtb/src/data/v1_1.rs", "VDW_RAD_PACKED", 5356),
    ("src/formula/d4srev/model.rs", "CHEMICAL_HARDNESS", 118,
     "crates/d4/src/data.rs", "CHEMICAL_HARDNESS", 118),
    ("src/formula/charge.rs", "D4_EN_CHI", 86,
     "crates/axtb/src/param/eeq_data.rs", "EEQ_CHI", 103),
    ("src/formula/charge.rs", "D4_EN_GAM", 86,
     "crates/axtb/src/param/eeq_data.rs", "EEQ_ETA", 103),
    ("src/formula/charge.rs", "D4_EN_KCN", 86,
     "crates/axtb/src/param/eeq_data.rs", "EEQ_KCNCHI", 103),
    ("src/formula/charge.rs", "D4_EN_ALP", 86,
     "crates/axtb/src/param/eeq_data.rs", "EEQ_RAD", 103),
)

NUMBER = re.compile(
    r"[+-]?[0-9][0-9_]*(?:\.[0-9_]*)?(?:[eE][+-]?[0-9][0-9_]*)?(?:_?f64)?"
)


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def read_array(path: Path, symbol: str, expected_count: int) -> list[float]:
    """Read exactly one flat literal f64 array; reject expressions and names.

    This is deliberately a reader for the reviewed declaration format, not
    a general Rust parser. Hash validation precedes reading public sources.
    """
    text = path.read_text(encoding="utf-8")
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    text = re.sub(r"//[^\n]*", "", text)
    pattern = (
        r"\b(?:const|static)\s+" + re.escape(symbol)
        + r"\s*:\s*\[\s*f64\s*;\s*([0-9_]+)\s*\]\s*=\s*\[([^\[\]]*)\]\s*;"
    )
    matches = list(re.finditer(pattern, text))
    if len(matches) != 1:
        raise ValueError(f"{path.name}::{symbol}: expected one flat literal f64 array")
    declared_count = int(matches[0].group(1).replace("_", ""))
    tokens = matches[0].group(2).strip().split(",")
    if tokens and not tokens[-1].strip():
        tokens.pop()
    values = []
    for token in tokens:
        token = token.strip()
        if NUMBER.fullmatch(token) is None:
            raise ValueError(f"{path.name}::{symbol}: non-literal array entry")
        literal = re.sub(r"_?f64$", "", token).replace("_", "")
        value = float(literal)
        if not math.isfinite(value):
            raise ValueError(f"{path.name}::{symbol}: non-finite array entry")
        values.append(value)
    if declared_count != expected_count or len(values) != expected_count:
        raise ValueError(
            f"{path.name}::{symbol}: expected {expected_count} entries, "
            f"declared {declared_count}, read {len(values)}"
        )
    return values


def value_bytes(values: list[float]) -> bytes:
    return b"".join(struct.pack("<d", value) for value in values)


def inspect(root: Path) -> dict:
    lock_bytes = (root / LOCK_PATH).read_bytes()
    lock = json.loads(lock_bytes)
    if lock.get("name") != "axtb" or lock.get("version") != "0.2.0":
        raise ValueError("the checker requires the reviewed axtb 0.2.0 source lock")
    vendor = root / VENDOR_PATH
    verified_files = {}
    # Match the parameter importer's pinning rule, including all source and
    # license files in this snapshot subset, before extracting any numbers.
    for relative, expected in sorted(lock["files"].items()):
        path = vendor / relative
        if not path.is_file():
            raise ValueError(f"missing pinned axtb source: {relative}")
        actual = sha256(path.read_bytes())
        if actual != expected:
            raise ValueError(f"pinned axtb source hash mismatch: {relative}")
        verified_files[relative] = actual

    arrays = []
    for local_file, local_symbol, count, public_file, public_symbol, public_count in TABLES:
        if public_file not in verified_files:
            raise ValueError(f"unlocked public source: {public_file}")
        local = read_array(root / local_file, local_symbol, count)
        public = read_array(vendor / public_file, public_symbol, public_count)
        compared = public[:count]
        changed = [i for i, (a, b) in enumerate(zip(local, compared))
                   if struct.pack("<d", a) != struct.pack("<d", b)]
        arrays.append({
            "local_file": local_file,
            "local_symbol": local_symbol,
            "local_count": count,
            "local_file_sha256": sha256((root / local_file).read_bytes()),
            "local_values_sha256": sha256(value_bytes(local)),
            "public_file": public_file,
            "public_symbol": public_symbol,
            "public_count": public_count,
            "public_file_sha256": verified_files[public_file],
            "compared_public_values_sha256": sha256(value_bytes(compared)),
            "comparison": ("entire array" if count == public_count
                           else f"first {count} entries, element numbers 1 through {count}"),
            "compared_count": count,
            "bit_identical": not changed,
            "bit_differences": len(changed),
            "changed_indices_0based": changed,
            "historical_origin": "not established by this numerical comparison",
        })

    return {
        "schema_version": 1,
        "purpose": "Reproducible current numerical equivalence to pinned public source",
        "scope": "Seven embedded numeric arrays only; not a code-authorship or license audit",
        "historical_origin": "unverified; equality does not establish the source originally used",
        "numeric_format": "IEEE 754 binary64, compared bit-for-bit including signed zero",
        "source": {key: lock[key] for key in (
            "name", "version", "repository", "license", "archive_name", "archive_sha256",
            "archive_declared_commit", "commit_verification")},
        "source_directory": VENDOR_PATH,
        "source_lock": {"path": LOCK_PATH, "sha256": sha256(lock_bytes)},
        "checker": {"path": "tools/scripts/check_embedded_parameter_sources.py",
                    "sha256": sha256(Path(__file__).read_bytes())},
        "verified_upstream_files": verified_files,
        "arrays": arrays,
        "summary": {
            "compared_arrays": len(arrays),
            "compared_values": sum(item["compared_count"] for item in arrays),
            "bit_identical_arrays": sum(item["bit_identical"] for item in arrays),
            "bit_differences": sum(item["bit_differences"] for item in arrays),
            "verified_upstream_file_count": len(verified_files),
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT,
                        help="project root containing src and the pinned vendor subset")
    parser.add_argument("--report", type=Path,
                        help="explicit JSON report output path; default writes no files")
    args = parser.parse_args()
    try:
        report = inspect(args.root.resolve())
        if args.report is not None:
            args.report.parent.mkdir(parents=True, exist_ok=True)
            args.report.write_text(
                json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n",
                encoding="utf-8",
            )
        summary = report["summary"]
        print(f"Checked {summary['compared_arrays']} embedded arrays / "
              f"{summary['compared_values']} values: "
              f"{summary['bit_differences']} bit differences; "
              f"{summary['verified_upstream_file_count']} pinned public files verified.")
        print("This confirms current numeric equivalence; historical origin remains unverified.")
        return 1 if summary["bit_differences"] else 0
    except (OSError, ValueError, KeyError) as error:
        print(f"embedded source check failed: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
