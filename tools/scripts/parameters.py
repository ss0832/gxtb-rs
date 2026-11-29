#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of gxtb-rs.
"""Manage the complete parameter bundle from one offline entry point.

--check (default) rebuilds all 146 tables in memory, checks the embedded
public-source counterparts and verifies the canonical directory and manifest.
--write stages and verifies the canonical directory before replacing it.
--output DIR writes an independent, complete parameter directory.

Wheel builds package the same canonical data under gxtb_rs/data/parameters.
Model-specific formats, units and source licenses
are preserved. Python >= 3.10 and the standard library are sufficient.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import sys
import tempfile

sys.dont_write_bytecode = True

import import_axtb_parameters as baseline
from check_embedded_parameter_sources import inspect as inspect_embedded
from solvation_source_checks.cpcmx import check_covalent_radii
from solvation_source_checks.render import render_solvation_with_provenance

ROOT = Path(__file__).resolve().parents[2]
CANONICAL = "data/parameters"
MANIFEST = "manifest.json"
LOCKS = (
    "tools/scripts/axtb_import/upstream.lock.json",
    "tools/scripts/axtb_import/xtb.lock.json",
    "tools/scripts/axtb_import/dftd4.lock.json",
    "tools/scripts/solvation_sources.lock.json",
)


class StaleBundle(ValueError):
    """Generated files differ from the verified source reconstruction."""


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def json_bytes(value: object) -> bytes:
    return (json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False,
                       allow_nan=False) + "\n").encode("utf-8")


def relative_path(value: str) -> Path:
    path = PurePosixPath(value)
    if path.is_absolute() or not path.parts or any(p in (".", "..") for p in path.parts):
        raise ValueError(f"invalid generated relative path: {value}")
    return Path(*path.parts)


def generator_code_paths(root: Path) -> set[str]:
    paths = {"tools/scripts/parameters.py", "tools/scripts/import_axtb_parameters.py",
             "tools/scripts/check_embedded_parameter_sources.py"}
    paths.update(path.relative_to(root).as_posix()
                 for directory in ("tools/scripts/axtb_import", "tools/scripts/solvation_source_checks")
                 for path in (root / directory).glob("*.py"))
    return paths


def verify_generator_code(root: Path) -> set[str]:
    """A different input root must contain the code actually being executed."""
    running_paths = generator_code_paths(ROOT)
    requested_paths = generator_code_paths(root)
    differences = running_paths ^ requested_paths
    for relative in running_paths & requested_paths:
        candidate = root / relative
        if (not candidate.is_file()
                or candidate.read_bytes() != (ROOT / relative).read_bytes()):
            differences.add(relative)
    if differences:
        raise ValueError("generator code differs between the executing checkout and --root: "
                         f"{sorted(differences)}; run that checkout's tools/scripts/parameters.py")
    return running_paths


def solvation_identity(path: str) -> dict[str, str]:
    """Keep scientific model, namespace and storage conventions explicit."""
    name = PurePosixPath(path).name
    if name.startswith("alpb_"):
        return {"family": "ALPB", "model": "GFN2-xTB ALPB parameters",
                "format": "name/kind/index0/value TSV",
                "storage_convention": "Raw mixed-unit gbsa_parameter fields; Rust loader applies the documented unit conversions."}
    if name == "vdw_rad_d3.tsv":
        return {"family": "D3 atomic radii", "model": "DFT-D3 radius table for ALPB",
                "format": "name/kind/index0/value TSV", "storage_convention": "Angstrom, Z=1..94"}
    if "/segments/" in path:
        return {"family": "COSMO-RS solvent surfaces", "model": "CPCM-X gtb solvent database",
                "format": "typed atom/segment TSV",
                "storage_convention": "Coordinates in Angstrom, areas in Angstrom squared, charge density in e/Angstrom squared; existing decimal quantization retained."}
    if name == "solvents.tsv":
        return {"family": "solvent catalogue", "model": "CPCM-X gtb solvent database",
                "format": "solvent metadata plus alias TSV",
                "storage_convention": "Density kg/m3, mass amu, area Angstrom squared, integer counts; complete source aliases."}
    if name.startswith(("crs_", "smd_gtb_", "smd_xtb_")):
        method = "gtb" if "_gtb_" in name else "xtb"
        kind = "CRS" if name.startswith("crs_") else "SMD/CDS"
        return {"family": kind, "model": f"CPCM-X {method} {kind} parameter set",
                "format": ("sectioned DAT" if name.endswith(".dat") else
                           "sparse typed TSV" if kind == "SMD/CDS" else "key/value TSV"),
                "storage_convention": ("Source cal/(mol Angstrom squared) tensions and Angstrom cutoffs/widths; source indexing retained."
                                       if kind == "SMD/CDS" else "Per-coefficient source units and read order retained.")}
    if name == "smd_descriptors.tsv":
        return {"family": "SMD solvent descriptors", "model": "numsa SMD descriptors",
                "format": "solvent plus six descriptors TSV",
                "storage_convention": "Source descriptor values; subsequent squaring is a model operation, not a storage conversion."}
    if name == "smd_radii.tsv":
        return {"family": "SMD intrinsic radii", "model": "numsa SMD radii",
                "format": "element/radius TSV", "storage_convention": "Angstrom, Z=1..88; source-defined 2.000 stubs retained."}
    raise ValueError(f"unclassified solvation asset: {path}")


def build_bundle(root: Path) -> tuple[dict[str, bytes], dict]:
    """Reconstruct from pinned sources; never read existing table values."""
    root = Path(root).resolve()
    generator_paths = verify_generator_code(root)
    schema, axtb_lock, xtb_lock, d4_lock = baseline.load_configuration(root)
    records = baseline.build_records(
        root / "third_party/vendor/axtb-0.2.0", root / "third_party/vendor/xtb-6.8.0",
        root / "third_party/vendor/dftd4-4.3.1", schema, axtb_lock, xtb_lock, d4_lock,
        root=root,
    )
    outputs, baseline_provenance = baseline.render(
        records, schema, axtb_lock, xtb_lock, d4_lock, root=root,
    )
    solvation_outputs, solvation_provenance = render_solvation_with_provenance(root)
    if set(outputs) & set(solvation_outputs):
        raise ValueError("baseline/solvation output path collision")
    outputs.update(solvation_outputs)
    table_paths = sorted(path for path in outputs if path.endswith((".tsv", ".dat")))
    if len(table_paths) != 146 or len(solvation_outputs) != 125:
        raise ValueError("expected 21 baseline and 125 solvation data files")
    for path in outputs:
        relative_path(path)

    # These stay in their existing Rust representations. Different dimensions
    # and units must not be collapsed merely because array names are similar.
    embedded = inspect_embedded(root)
    if any(item["bit_differences"] for item in embedded["arrays"]):
        raise ValueError("an embedded axtb counterpart differs from its pinned source")
    for item in embedded["arrays"]:
        symbol = item["local_symbol"]
        item["source_id"] = "axtb"
        item["model"] = (
            "EEQ coefficients, 86-element implementation prefix" if symbol.startswith("D4_EN_") else
            "D4 chemical-hardness table" if symbol == "CHEMICAL_HARDNESS" else
            "Pauling electronegativity table" if symbol == "PAULING_EN" else
            "Raw pair radii used by the EEQ-BC helper"
        )
        item["storage_convention"] = (
            "Angstrom; not the bohr-converted baseline vdw_pair_radii_packed table"
            if symbol == "VDWRAD_PACKED" else "Existing Rust values, source dimensions and model conventions retained"
        )
    solvation_lock = json.loads((root / LOCKS[-1]).read_text(encoding="utf-8"))
    cpcmx_root = root / relative_path(solvation_lock["sources"]["cpcmx"]["vendor_root"])
    covalent = check_covalent_radii(root, cpcmx_root)
    if covalent["bit_differences"]:
        raise ValueError("embedded CPCM-X covalent radii differ from the pinned source")
    covalent["source_id"] = "cpcmx"
    covalent["model"] = "CPCM-X covalent-radius table"

    sources = {}
    for name, lock, lock_path in (("axtb", axtb_lock, LOCKS[0]),
                                  ("xtb", xtb_lock, LOCKS[1]),
                                  ("dftd4", d4_lock, LOCKS[2])):
        sources[name] = {k: v for k, v in lock.items() if k != "files"}
        sources[name]["source_lock"] = lock_path
        sources[name]["pinned_file_count"] = len(lock["files"])
        sources[name]["notice_directory"] = f"third_party/licenses/{name}-{lock['version']}"
    for name, spec in solvation_lock["sources"].items():
        sources[name] = {k: v for k, v in spec.items() if k != "files"}
        sources[name]["source_lock"] = LOCKS[-1]
        sources[name]["pinned_file_count"] = len(spec["files"])
        sources[name]["notice_directory"] = f"third_party/licenses/{name}-{spec['version']}"

    inventory = {}
    for path in sorted(baseline_provenance["files"]):
        arrays = {name: record for name, record in baseline_provenance["arrays"].items()
                  if record["file"] == path}
        origin_records = {}
        for record in arrays.values():
            for item in record["sources"]:
                item = dict(item)
                if item["origin"] == "upstream":
                    item["origin"] = "axtb"
                origin_records[json.dumps(item, sort_keys=True)] = item
        inventory[path] = {
            "family": "g-xTB baseline", "model": "g-xTB 2.0.1",
            "format": "name/kind/index0/value TSV",
            "storage_convention": "Existing per-array kinds, units and transformations are preserved; see provenance.json.",
            "array_names": sorted(arrays), "array_count": len(arrays),
            "value_count": sum(a["count"] for a in arrays.values()),
            "provenance": {"file": "provenance.json", "arrays": sorted(arrays)},
            "sources": [origin_records[key] for key in sorted(origin_records)],
            "transformations": sorted({record["transform"] for record in arrays.values()}),
        }
    for path, details in solvation_provenance["files"].items():
        if path not in solvation_outputs:
            raise ValueError(f"solvation provenance has an unknown file: {path}")
        inventory[path] = {**details, **solvation_identity(path)}
    if set(inventory) != set(table_paths):
        raise ValueError("unified inventory does not cover every table exactly once")
    for path, details in inventory.items():
        details["sha256"] = sha256(outputs[path])
        details["bytes"] = len(outputs[path])

    generator_paths.add("tools/scripts/axtb_import/schema.json")
    generator_paths.update(LOCKS)
    manifest = {
        "schema_version": 1,
        "purpose": "Unified source, generation and installation inventory; model-specific formats and units remain distinct.",
        "distribution_license": "GPL-3.0-or-later",
        "license_scope": "Upstream source copies retain their own notices and licenses; this field does not replace those grants.",
        "canonical_directory": CANONICAL,
        "wheel_directory": "gxtb_rs/data/parameters",
        "entry_point": "python3 tools/scripts/parameters.py",
        "sources": sources,
        "source_locks": {path: sha256((root / path).read_bytes()) for path in LOCKS},
        "generator_files": {path: sha256((root / path).read_bytes())
                            for path in sorted(generator_paths)},
        "files": inventory,
        "baseline": baseline_provenance["summary"],
        "solvation": {"files": 125, "tsv_files": 123, "dat_files": 2,
                      "compared_numeric_fields": 316855,
                      "provenance": {k: v for k, v in solvation_provenance.items()
                                     if k not in ("files", "generator_files")}},
        "generated_metadata": {
            "provenance.json": {"sha256": sha256(outputs["provenance.json"]),
                                "scope": "Backwards-compatible detailed baseline provenance"},
        },
        "embedded_checks": {
            "array_count": 8, "compared_values": 5958,
            "axtb": embedded["arrays"], "cpcmx": covalent,
            "scope": "Verified in the same operation; retained in Rust with their existing dimensions and units, not rewritten as runtime-overridable TSV values.",
        },
        "summary": {"data_files": 146, "tsv_files": 144, "dat_files": 2,
                    "generated_metadata_files": 2, "installed_files_per_tree": 148,
                    "embedded_arrays": 8, "embedded_values": 5958},
        "limits": "Current source reconstruction and distribution consistency do not establish historical authorship or computed-energy parity.",
    }
    outputs[MANIFEST] = json_bytes(manifest)
    return outputs, manifest


def tree_entries(directory: Path) -> dict[str, str]:
    """Inspect every entry without following symbolic links."""
    if not directory.exists():
        return {}
    result = {}
    pending = [directory]
    while pending:
        for path in pending.pop().iterdir():
            relative = path.relative_to(directory).as_posix()
            if path.is_symlink():
                result[relative] = "symbolic link"
            elif path.is_dir():
                result[relative] = "directory"
                pending.append(path)
            elif path.is_file():
                result[relative] = "file"
            else:
                result[relative] = "non-regular entry"
    return result


def expected_entries(outputs: dict[str, bytes]) -> dict[str, str]:
    entries = {}
    for relative in outputs:
        path = relative_path(relative)
        if entries.get(relative, "file") != "file":
            raise ValueError(f"generated file/directory collision: {relative}")
        entries[relative] = "file"
        for parent in path.parents:
            if parent == Path("."):
                break
            name = parent.as_posix()
            if entries.get(name, "directory") != "directory":
                raise ValueError(f"generated file/directory collision: {name}")
            entries[name] = "directory"
    return entries


def check_tree(directory: Path, outputs: dict[str, bytes]) -> None:
    if directory.is_symlink() or (directory.exists() and not directory.is_dir()):
        raise StaleBundle(f"parameter destination is not an ordinary directory: {directory}")
    actual, expected = tree_entries(directory), expected_entries(outputs)
    if actual != expected:
        wrong_types = sorted(name for name in actual.keys() & expected.keys()
                             if actual[name] != expected[name])
        raise StaleBundle(f"parameter file coverage differs in {directory}: "
                          f"missing={sorted(expected.keys()-actual.keys())}, "
                          f"unexpected={sorted(actual.keys()-expected.keys())}, "
                          f"wrong_entry_types={wrong_types}")
    for relative, content in sorted(outputs.items()):
        if (directory / relative).read_bytes() != content:
            raise StaleBundle(f"stale generated file: {directory / relative}; run tools/scripts/parameters.py --write")


def publish_bundle(directory: Path, outputs: dict[str, bytes]) -> None:
    """Publish a verified directory, restoring the previous tree on rename failure."""
    directory = directory.absolute()
    if directory.is_symlink() or (directory.exists() and not directory.is_dir()):
        raise ValueError(f"destination is not an ordinary directory: {directory}")
    expected = expected_entries(outputs)
    unsafe = sorted(name for name, kind in tree_entries(directory).items()
                    if expected.get(name) != kind)
    if unsafe:
        raise ValueError("refusing to replace unrelated or non-regular parameter entries "
                         f"in {directory}: {unsafe}")
    directory.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=".parameters-stage-", dir=directory.parent))
    backup = None
    try:
        for relative, content in outputs.items():
            path = stage / relative_path(relative)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
            path.chmod(0o644)
        stage.chmod(0o755)
        check_tree(stage, outputs)
        if directory.exists():
            backup = Path(tempfile.mkdtemp(prefix=".parameters-backup-", dir=directory.parent))
            backup.rmdir()
            os.replace(directory, backup)
        try:
            os.replace(stage, directory)
        except OSError:
            if backup is not None:
                os.replace(backup, directory)
            raise
        if backup is not None:
            shutil.rmtree(backup)
    finally:
        if stage.exists():
            shutil.rmtree(stage)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--check", action="store_true", help="verify the canonical tree without writing (default)")
    modes.add_argument("--write", action="store_true", help="regenerate the canonical parameter directory")
    modes.add_argument("--output", type=Path, help="write a complete independent parameter directory")
    parser.add_argument("--root", type=Path, default=ROOT, help="source project root")
    args = parser.parse_args(argv)
    try:
        root = args.root.resolve()
        outputs, manifest = build_bundle(root)
        if args.write:
            publish_bundle(root / CANONICAL, outputs)
            mode = "write"
        elif args.output is not None:
            if args.output.is_symlink():
                raise ValueError("--output must not be a symbolic link")
            destination = args.output.resolve()
            protected = [root, root / CANONICAL]
            if (any(destination == item or destination in item.parents for item in protected)
                    or any(item in destination.parents for item in protected[1:])):
                raise ValueError("--output must be an independent staging directory; use --write for bundled data")
            publish_bundle(destination, outputs)
            mode = "output"
        else:
            check_tree(root / CANONICAL, outputs)
            mode = "check"
        print(json.dumps({"status": "ok", "mode": mode, **manifest["summary"]}, sort_keys=True))
        return 0
    except StaleBundle as error:
        print(f"parameter bundle check failed: {error}", file=sys.stderr)
        return 1
    except (OSError, ValueError, KeyError) as error:
        print(f"parameter bundle generation failed: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
