#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of gxtb-rs.
"""Verify all 125 shipped solvation assets against pinned public sources.

Default execution is read-only. --report PATH explicitly writes a JSON report.
Sources are xtb 6.8.0, CPCM-X 1.1.0 and numsa 0.2.0. Explicit format/unit
transformations, sparse zero omission and historical surface rounding are
checked without refitting or changing data. A separate 22-value embedded
covalent-radius table is also compared.
Requires Python >= 3.10 and only the standard library.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import re
import struct
import sys
from pathlib import Path

# Importing the pure readers must not create cache files in read-only mode.
sys.dont_write_bytecode = True
from solvation_source_checks.cpcmx import check_cpcmx
from solvation_source_checks.numsa import check_numsa

ROOT = Path(__file__).resolve().parents[2]
LOCK_PATH = "tools/scripts/axtb_import/xtb.lock.json"
SOLVATION_LOCK_PATH = "tools/scripts/solvation_sources.lock.json"
VENDOR_PATH = "third_party/vendor/xtb-6.8.0"
TABLE_DIR = "data/parameters/solvation"
SOLVENTS = (
    "acetone", "acetonitrile", "aniline", "benzaldehyde", "benzene", "ch2cl2",
    "chcl3", "cs2", "dioxane", "dmf", "dmso", "ether", "ethanol",
    "ethylacetate", "furane", "hexadecane", "hexane", "methanol",
    "nitromethane", "octanol", "phenol", "thf", "toluene", "water", "woctanol",
)
SCALARS = (
    "alpb_epsv", "alpb_smass", "alpb_rhos", "alpb_born_scale",
    "alpb_probe_rad", "alpb_gshift", "alpb_born_offset", "alpb_alpha_field",
)
ARRAYS = ("alpb_gamscale", "alpb_descreening", "alpb_hbond")
NUMBER = re.compile(r"[+-]?[0-9]+(?:\.[0-9]*)?(?:[eEdD][+-]?[0-9]+)?_wp", re.I)


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def numeric_bytes(values: list[float]) -> bytes:
    return b"".join(struct.pack("<d", value) for value in values)


def local_path(root: Path, relative: str) -> Path:
    path = Path(relative)
    if path.is_absolute() or not path.parts or ".." in path.parts:
        raise ValueError(f"invalid relative source path in lock: {relative}")
    result = (root / path).resolve()
    if not result.is_relative_to(root.resolve()):
        raise ValueError(f"source path escapes its declared root: {relative}")
    return result


def numeric_list(text: str, expected: int, label: str) -> list[float]:
    tokens = text.replace("&", "").strip().split(",")
    if tokens and not tokens[-1].strip():
        tokens.pop()
    values = []
    for token in tokens:
        token = token.strip()
        if NUMBER.fullmatch(token) is None:
            raise ValueError(f"{label}: unsupported Fortran numeric entry")
        value = float(re.sub(r"_wp$", "", token, flags=re.I).replace("D", "e").replace("d", "e"))
        if not math.isfinite(value):
            raise ValueError(f"{label}: non-finite value")
        values.append(value)
    if len(values) != expected:
        raise ValueError(f"{label}: expected {expected} values, read {len(values)}")
    return values


def read_alpb(path: Path, solvent: str) -> dict[str, list[float]]:
    """Read one constructor, requiring its 8 scalar and 3x94 array fields."""
    text = re.sub(r"!.*", "", path.read_text(encoding="utf-8"))
    symbol = "gfn2_alpb_" + solvent
    matches = list(re.finditer(r"\b" + re.escape(symbol)
                              + r"\s*=\s*gbsa_parameter\s*\(", text, re.I))
    if len(matches) != 1:
        raise ValueError(f"{path.name}: expected one {symbol} constructor")
    start = matches[0].end()
    depth, end = 1, None
    for index in range(start, len(text)):
        if text[index] == "(":
            depth += 1
        elif text[index] == ")":
            depth -= 1
            if depth == 0:
                end = index
                break
    if end is None:
        raise ValueError(f"{path.name}: unterminated constructor")
    body = text[start:end]
    blocks = list(re.finditer(r"\(/(.*?)/\)", body, re.S))
    if len(blocks) != 3:
        raise ValueError(f"{path.name}: expected three explicit array fields")
    scalars = numeric_list(body[:blocks[0].start()], 8, symbol)
    result = {name: [value] for name, value in zip(SCALARS, scalars)}
    for index, (name, block) in enumerate(zip(ARRAYS, blocks)):
        result[name] = numeric_list(block.group(1), 94, symbol + "." + name)
        following = blocks[index + 1].start() if index + 1 < len(blocks) else len(body)
        if re.fullmatch(r"[\s,&]*", body[block.end():following]) is None:
            raise ValueError(f"{path.name}: unexpected constructor content")
    return result


def read_d3(path: Path) -> dict[str, list[float]]:
    text = re.sub(r"!.*", "", path.read_text(encoding="utf-8"))
    matches = list(re.finditer(
        r"\bvanDerWaalsRadD3\s*\(\s*1\s*:\s*94\s*\)\s*=\s*aatoau\s*\*\s*\[([^\[\]]*)\]",
        text, re.I | re.S,
    ))
    if len(matches) != 1:
        raise ValueError(f"{path.name}: expected one explicit D3 radius table")
    # The TSV stores the printed Angstrom values; conversion is in its loader.
    return {"vdw_rad_d3": numeric_list(matches[0].group(1), 94, "vanDerWaalsRadD3")}


def read_tsv(path: Path) -> dict[str, list[float]]:
    lines = [line for line in path.read_text(encoding="utf-8").splitlines()
             if line and not line.startswith("#")]
    reader = csv.DictReader(io.StringIO("\n".join(lines)), delimiter="\t")
    if reader.fieldnames != ["name", "kind", "index0", "value"]:
        raise ValueError(f"{path.name}: invalid TSV header")
    arrays: dict[str, list[float]] = {}
    for row in reader:
        values = arrays.setdefault(row["name"], [])
        if row["kind"] != "float64" or int(row["index0"]) != len(values):
            raise ValueError(f"{path.name}: duplicate, noncontiguous or non-f64 entry")
        value = float(row["value"])
        if not math.isfinite(value):
            raise ValueError(f"{path.name}: non-finite TSV value")
        values.append(value)
    return arrays


def inspect(root: Path, upstream: Path) -> dict:
    lock_bytes = (root / LOCK_PATH).read_bytes()
    lock = json.loads(lock_bytes)
    if lock.get("name") != "xtb" or lock.get("version") != "6.8.0":
        raise ValueError("this checker requires the reviewed xtb 6.8.0 lock")
    for relative, expected in sorted(lock["files"].items()):
        path = local_path(upstream, relative)
        if not path.is_file() or sha256(path.read_bytes()) != expected:
            raise ValueError(f"missing or modified pinned xtb source: {relative}")
    wanted = {"alpb_" + name + ".tsv" for name in SOLVENTS}
    actual = {path.name for path in (root / TABLE_DIR).glob("alpb_*.tsv")}
    if actual != wanted:
        raise ValueError("the set of ALPB tables differs from the reviewed 25 solvents")

    specs = [("alpb_" + name + ".tsv", "include/param_alpb_" + name + ".fh",
              "gfn2_alpb_" + name, name) for name in SOLVENTS]
    specs.append(("vdw_rad_d3.tsv", "src/param/vdwradd3.f90", "vanDerWaalsRadD3", None))
    tables = []
    for filename, source_file, symbol, solvent in specs:
        if source_file not in lock["files"]:
            raise ValueError(f"source is not pinned in {LOCK_PATH}: {source_file}")
        expected = (read_alpb(upstream / source_file, solvent) if solvent is not None
                    else read_d3(upstream / source_file))
        relative = (Path(TABLE_DIR) / filename).as_posix()
        local = read_tsv(root / relative)
        if set(local) != set(expected) or any(len(local[k]) != len(expected[k]) for k in expected):
            raise ValueError(f"{filename}: local/source array names or lengths differ")
        changed = []
        for key in expected:
            for index, (a, b) in enumerate(zip(local[key], expected[key])):
                if struct.pack("<d", a) != struct.pack("<d", b):
                    changed.append({"array": key, "index0": index})
        local_values = [value for key in expected for value in local[key]]
        source_values = [value for key in expected for value in expected[key]]
        tables.append({
            "path": relative, "file_sha256": sha256((root / relative).read_bytes()),
            "source_file": source_file, "source_symbol": symbol,
            "source_file_sha256": lock["files"][source_file],
            "source_license": "LGPL-3.0-or-later",
            "transform": ("8 raw scalars followed by 3 arrays of 94 values; no unit conversion"
                          if solvent else "94 printed Angstrom values before the Fortran aatoau multiplier"),
            "logical_arrays": len(expected), "compared_values": len(local_values),
            "local_values_sha256": sha256(numeric_bytes(local_values)),
            "source_values_sha256": sha256(numeric_bytes(source_values)),
            "bit_differences": len(changed), "changed_entries": changed,
            "historical_origin": "current numerical counterpart verified; original authoring path not proven",
        })
    all_assets = [path for path in (root / TABLE_DIR).rglob("*") if path.suffix in (".tsv", ".dat")]
    return {
        "schema_version": 1,
        "scope": "25 ALPB TSVs and one D3 radius TSV; remaining CPCM-X/numsa assets are not source-verified here",
        "source": {key: lock[key] for key in (
            "name", "version", "repository", "license", "archive_name", "archive_sha256",
            "archive_declared_commit", "commit_verification")},
        "source_lock": {"path": LOCK_PATH, "sha256": sha256(lock_bytes)},
        "checker": {"path": "tools/scripts/check_solvation_parameter_sources.py",
                    "sha256": sha256(Path(__file__).read_bytes())},
        "numeric_comparison": "IEEE 754 binary64 bit equality including signed zero",
        "tables": tables,
        "summary": {
            "source_verified_table_files": len(tables),
            "compared_values": sum(t["compared_values"] for t in tables),
            "logical_arrays": sum(t["logical_arrays"] for t in tables),
            "bit_differences": sum(t["bit_differences"] for t in tables),
            "verified_pinned_source_files": len(lock["files"]),
            "other_solvation_assets_not_source_verified_by_this_check": len(all_assets) - len(tables),
        },
    }


def inspect_all(root: Path, xtb_upstream: Path) -> dict:
    lock_bytes = (root / SOLVATION_LOCK_PATH).read_bytes()
    lock = json.loads(lock_bytes)
    if lock.get("schema_version") != 1 or set(lock.get("sources", {})) != {"cpcmx", "numsa"}:
        raise ValueError("expected CPCM-X and numsa in the solvation source lock")
    source_roots = {}
    for name, expected_version in (("cpcmx", "1.1.0"), ("numsa", "0.2.0")):
        spec = lock["sources"][name]
        if spec.get("version") != expected_version:
            raise ValueError(f"unexpected {name} source version")
        source_root = local_path(root, spec["vendor_root"])
        for relative, expected in sorted(spec["files"].items()):
            path = local_path(source_root, relative)
            if not path.is_file() or sha256(path.read_bytes()) != expected:
                raise ValueError(f"missing or modified pinned {name} source: {relative}")
        source_roots[name] = source_root

    xtb = inspect(root, xtb_upstream)
    cpcmx = check_cpcmx(root, source_roots["cpcmx"])
    numsa = check_numsa(root, source_roots["numsa"])
    for relative, actual in cpcmx["files"].items():
        if lock["sources"]["cpcmx"]["files"].get(relative) != actual:
            raise ValueError(f"CPCM-X comparison used an unlocked source: {relative}")
    for item in numsa["sources"]:
        if lock["sources"]["numsa"]["files"].get(item["path"]) != item["sha256"]:
            raise ValueError(f"numsa comparison used an unlocked source: {item['path']}")

    compared = [item["path"] for item in xtb["tables"] + cpcmx["tables"] + numsa["assets"]]
    actual = {path.relative_to(root).as_posix() for path in (root / TABLE_DIR).rglob("*")
              if path.suffix in (".tsv", ".dat")}
    if len(compared) != 125 or len(set(compared)) != 125 or set(compared) != actual:
        raise ValueError("comparison does not cover exactly the 123 TSV and two DAT assets")
    cpcmx_passed = (not cpcmx["summary"]["files_with_source_differences"]
                    and not cpcmx["additional_embedded_table"]["bit_differences"])
    passed = not xtb["summary"]["bit_differences"] and cpcmx_passed and numsa["passed"]
    generator_paths = ["tools/scripts/check_solvation_parameter_sources.py"] + [
        "tools/scripts/solvation_source_checks/" + name for name in ("__init__.py", "cpcmx.py", "numsa.py")
    ]
    return {
        "schema_version": 2,
        "scope": "All 123 solvation TSVs, both SMD DAT files, and the embedded 22-value covalent-radius table",
        "method": "Verify all pinned source bytes first, then independently parse source literals/records and compare every shipped asset, key and declared transformation",
        "historical_origin": "Current source correspondence is verified; this does not establish which source was used during original authorship",
        "source_lock": {"path": SOLVATION_LOCK_PATH, "sha256": sha256(lock_bytes)},
        "locked_sources": {key: {k: v for k, v in spec.items() if k != "files"}
                           for key, spec in lock["sources"].items()},
        "generator_files": {relative: sha256((ROOT / relative).read_bytes()) for relative in generator_paths},
        "xtb": xtb, "cpcmx": cpcmx, "numsa": numsa,
        "summary": {
            "compared_table_files": len(compared), "tsv_files": 123, "dat_files": 2,
            "compared_numeric_values": (xtb["summary"]["compared_values"]
                                        + cpcmx["summary"]["compared_numeric_values"]
                                        + numsa["compared_values"]),
            "additional_embedded_numeric_values": cpcmx["additional_embedded_table"]["count"],
            "xtb_table_files": 26, "cpcmx_table_files": 97, "numsa_table_files": 2,
            "source_verified_table_files": (sum(not item["bit_differences"] for item in xtb["tables"])
                                            + cpcmx["summary"]["verified_table_files"]
                                            + sum(item["passed"] for item in numsa["assets"])),
            "assets_without_source_comparison": sorted(actual - set(compared)),
            "verified_pinned_source_files": (xtb["summary"]["verified_pinned_source_files"]
                                             + sum(len(spec["files"]) for spec in lock["sources"].values())),
            "passed": passed,
        },
        "limits": "Parameter-source correspondence and explicit transformations were checked. This is not a compiled Fortran/Rust energy-parity test or a legal conclusion.",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT, help="project root")
    parser.add_argument("--upstream", type=Path, help="optional xtb source root; CPCM-X/numsa use their pinned vendor subsets")
    parser.add_argument("--report", type=Path, help="explicit JSON output path; default writes no files")
    args = parser.parse_args()
    try:
        root = args.root.resolve()
        report = inspect_all(root, args.upstream.resolve() if args.upstream else root / VENDOR_PATH)
        if args.report is not None:
            args.report.parent.mkdir(parents=True, exist_ok=True)
            args.report.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n",
                                   encoding="utf-8")
        summary = report["summary"]
        print(f"Checked {summary['compared_table_files']} solvation tables / "
              f"{summary['compared_numeric_values']} numeric fields plus "
              f"{summary['additional_embedded_numeric_values']} embedded radii; "
              f"{summary['source_verified_table_files']} tables match their source transformations.")
        print(f"Verified {summary['verified_pinned_source_files']} pinned source files; "
              f"uncompared assets: {len(summary['assets_without_source_comparison'])}.")
        return 0 if summary["passed"] else 1
    except (OSError, ValueError, KeyError) as error:
        print(f"solvation source check failed: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
