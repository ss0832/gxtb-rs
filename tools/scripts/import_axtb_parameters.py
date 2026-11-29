#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of gxtb-rs.
"""Rebuild TSVs from pinned axtb/DFT-D4 sources and cross-check xtb overlap.

Default/--check verifies the generated tables in the canonical directory.
--output DIR writes an independent staging set. --write updates the canonical
baseline tables only after source, schema and numerical hash validation succeeds.
--compare DIR compares a prior parameter directory, without using its values
as conversion inputs. Requires Python >= 3.10; no third-party Python packages.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import os
import struct
import sys
import tempfile
from pathlib import Path

from axtb_import import basis, core, dftd4, dispersion, xtb

ROOT = Path(__file__).resolve().parents[2]
MODULES = ROOT / "tools/scripts/axtb_import"


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def json_bytes(value) -> bytes:
    return (json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")


def value_bytes(values, kind):
    code = "<d" if kind == "float64" else "<i"
    return b"".join(struct.pack(code, value) for value in values)


def load_configuration(root=ROOT):
    modules = Path(root) / "tools/scripts/axtb_import"
    return [json.loads((modules / name).read_text(encoding="utf-8"))
            for name in ("schema.json", "upstream.lock.json", "xtb.lock.json", "dftd4.lock.json")]


def verify_sources(upstream, lock):
    """Refuse missing/modified source bytes before generating or writing anything."""
    for relative, expected in sorted(lock["files"].items()):
        path = upstream / relative
        if not path.is_file():
            raise ValueError(f"missing pinned {lock['name']} source: {relative}")
        if sha256(path.read_bytes()) != expected:
            raise ValueError(f"pinned {lock['name']} source hash mismatch: {relative}")


def cross_check_xtb(records, xtb_upstream):
    """Verify every explicit xtb value against the more complete DFT-D4 table."""
    for name, older in xtb.build(xtb_upstream).items():
        newer = records[name]
        coverage = older["coverage"]
        if name == "seccnd3":
            coordinates = [(index,) for index in coverage["explicit_indices_1based"]]
            newer_coordinates = {(index,) for index in newer["coverage"]["explicit_indices_1based"]}
        else:
            coordinates = [(ref, int(z)) for z, count in coverage["reference_counts"].items()
                           for ref in range(1, count + 1)]
            newer_coordinates = {tuple(item) for item in newer["coverage"]["explicit_indices_1based"]}
        if not set(coordinates) <= newer_coordinates:
            raise ValueError(f"DFT-D4 omits an explicit xtb source entry: {name}")
        for indices in coordinates:
            index = indices[0] - 1 + (7 * (indices[1] - 1) if len(indices) == 2 else 0)
            if value_bytes([older["values"][index]], older["kind"]) != value_bytes([newer["values"][index]], newer["kind"]):
                raise ValueError(f"xtb/DFT-D4 explicit source value mismatch: {name}{indices}")
        newer["sources"].extend({**source, "role": "cross_check"} for source in older["sources"])
        newer["cross_checks"] = [{"source": "xtb", "version": "6.8.0",
                                  "explicit_values_compared": len(coordinates), "bit_identical": True}]


def verify_d4_layout(records):
    """Keep g-xTB's reference layout and its model-specific CN tables intact."""
    coverage = records["eeqbcq"]["coverage"]
    source_counts = [coverage["reference_counts"].get(str(z), 0) for z in range(1, 119)]
    if source_counts != records["refn"]["values"]:
        raise ValueError("DFT-D4 and axtb reference counts differ")
    frequencies = len(records["freq"]["values"])
    for ref, element in coverage["uninitialized_active_indices_1based"]:
        index = ref - 1 + 7 * (element - 1)
        for name in ("refsys", "refcn", "refcovcn", "hcount", "ascale"):
            if records[name]["values"][index] != 0:
                raise ValueError(f"DFT-D4 empty reference slot has axtb data: {name}[{index}]")
        if any(records["alphaiw"]["values"][index * frequencies:(index + 1) * frequencies]):
            raise ValueError(f"DFT-D4 empty reference slot has axtb polarizability: [{index}]")


def build_records(upstream, xtb_upstream, dftd4_upstream, schema, lock, xtb_lock, dftd4_lock, *, root=ROOT):
    verify_sources(upstream, lock)
    verify_sources(xtb_upstream, xtb_lock)
    verify_sources(dftd4_upstream, dftd4_lock)
    records = {}
    for module, source_root in ((core, upstream), (basis, upstream),
                                (dispersion, upstream), (dftd4, dftd4_upstream)):
        additions = module.build(source_root)
        duplicate = set(records) & set(additions)
        if duplicate:
            raise ValueError(f"duplicate generated arrays: {sorted(duplicate)}")
        records.update(additions)
    cross_check_xtb(records, xtb_upstream)
    verify_d4_layout(records)
    expected = schema["arrays"]
    if set(records) != set(expected):
        raise ValueError(f"coverage mismatch; missing={sorted(set(expected)-set(records))}; "
                         f"unexpected={sorted(set(records)-set(expected))}")
    omitted = set(dispersion.UNAVAILABLE) - set(records)
    if omitted != set(schema["omitted_legacy_arrays"]):
        raise ValueError("omitted-array policy does not match the schema")
    for name, entry in records.items():
        spec = expected[name]
        values = entry["values"]
        if entry["kind"] != spec["kind"] or len(values) != spec["count"]:
            raise ValueError(f"shape/type mismatch for {name}")
        if entry["kind"] == "int32":
            if any(type(v) is not int or not -(2**31) <= v < 2**31 for v in values):
                raise ValueError(f"invalid int32 in {name}")
        elif entry["kind"] == "float64":
            if any(type(v) is not float or not math.isfinite(v) for v in values):
                raise ValueError(f"invalid binary64 in {name}")
        else:
            raise ValueError(f"unsupported kind for {name}")
        if sha256(value_bytes(values, spec["kind"])) != spec["values_sha256"]:
            raise ValueError(f"generated values differ from the reviewed migration: {name}")
        for source in entry["sources"]:
            origin = source.get("origin", "upstream")
            source_lock = {"upstream": lock, "xtb": xtb_lock, "dftd4": dftd4_lock}.get(origin)
            if source_lock is not None:
                if source["path"] not in source_lock["files"]:
                    raise ValueError(f"unlocked source for {name}: {source['path']}")
            elif origin != "local" or not (Path(root) / source["path"]).is_file():
                raise ValueError(f"invalid mathematical source for {name}")
    return records


def render(records, schema, lock, xtb_lock, dftd4_lock, *, root=ROOT):
    """Pure rendering: no baseline parameter directory is read."""
    root = Path(root)
    modules = root / "tools/scripts/axtb_import"
    by_file = {}
    for name, spec in schema["arrays"].items():
        by_file.setdefault(spec["file"], []).append(name)
    outputs = {}
    provenance = {"schema_version": 1, "gxtb_model_version": lock["gxtb_model_version"],
                  "distribution_license": "GPL-3.0-or-later",
                  "upstream": {k: v for k, v in lock.items() if k not in ("files", "schema_version")},
                  "xtb_upstream": {k: v for k, v in xtb_lock.items() if k not in ("files", "schema_version")},
                  "dftd4_upstream": {k: v for k, v in dftd4_lock.items() if k not in ("files", "schema_version")},
                  "omitted_legacy_arrays": schema["omitted_legacy_arrays"], "arrays": {}, "files": {}}
    for filename, names in sorted(by_file.items()):
        lines = ["name\tkind\tindex0\tvalue\n"]
        for name in sorted(names):
            entry, spec = records[name], schema["arrays"][name]
            for index, value in enumerate(entry["values"]):
                # repr() preserves all binary64 bits, including negative zero.
                lines.append(f"{name}\t{entry['kind']}\t{index}\t{value!r}\n")
            sources = []
            for source in entry["sources"]:
                item = dict(source)
                item["origin"] = source.get("origin", "upstream")
                source_lock = {"upstream": lock, "xtb": xtb_lock, "dftd4": dftd4_lock}.get(item["origin"])
                item["sha256"] = (source_lock["files"][source["path"]] if source_lock is not None
                                  else sha256((root / source["path"]).read_bytes()))
                sources.append(item)
            provenance["arrays"][name] = {
                "file": filename, "kind": entry["kind"], "count": len(entry["values"]),
                "values_sha256": spec["values_sha256"],
                "baseline_values_sha256": spec["baseline_values_sha256"],
                "baseline_bit_identical": (spec["values_sha256"] == spec["baseline_values_sha256"]
                                           if spec["baseline_values_sha256"] is not None else None),
                "sources": sources, "transform": entry["transform"],
            }
            if "coverage" in entry:
                provenance["arrays"][name]["coverage"] = entry["coverage"]
            if "cross_checks" in entry:
                provenance["arrays"][name]["cross_checks"] = entry["cross_checks"]
            if "introduced_in" in spec:
                provenance["arrays"][name]["introduced_in"] = spec["introduced_in"]
        outputs[filename] = "".join(lines).encode("utf-8")
        provenance["files"][filename] = sha256(outputs[filename])
    generator_paths = [Path("tools/scripts/import_axtb_parameters.py")]
    generator_paths += [p.relative_to(root) for p in sorted(modules.glob("*.py"))]
    generator_paths += [Path("tools/scripts/axtb_import") / name
                        for name in ("schema.json", "upstream.lock.json", "xtb.lock.json", "dftd4.lock.json")]
    provenance["generator_files"] = {p.as_posix(): sha256((root / p).read_bytes()) for p in generator_paths}
    provenance["summary"] = {
        "arrays": len(records), "values": sum(len(r["values"]) for r in records.values()),
        "tsv_files": len(by_file), "omitted_arrays": len(schema["omitted_legacy_arrays"]),
        "bit_identical_arrays_to_baseline": sum(a["baseline_bit_identical"] is True
                                                for a in provenance["arrays"].values()),
        "introduced_arrays": sum(a["baseline_values_sha256"] is None
                                 for a in provenance["arrays"].values()),
        "local_mathematical_arrays": sum(all(s["origin"] == "local" for s in a["sources"])
                                         for a in provenance["arrays"].values()),
    }
    outputs["provenance.json"] = json_bytes(provenance)
    return outputs, provenance


def read_tables(directory):
    arrays = {}
    for path in sorted(directory.glob("*.tsv")):
        reader = csv.DictReader(io.StringIO(path.read_text(encoding="utf-8")), delimiter="\t")
        if reader.fieldnames != ["name", "kind", "index0", "value"]:
            raise ValueError(f"invalid TSV header: {path.name}")
        for row in reader:
            name, kind = row["name"], row["kind"]
            if kind not in ("int32", "float64"):
                raise ValueError(f"unsupported kind: {name}")
            entry = arrays.setdefault(name, {"kind": kind, "values": [], "file": path.name})
            if entry["kind"] != kind or entry["file"] != path.name or int(row["index0"]) != len(entry["values"]):
                raise ValueError(f"duplicate/noncontiguous entry: {name}[{row['index0']}]")
            value = (int if kind == "int32" else float)(row["value"])
            if not math.isfinite(value):
                raise ValueError(f"non-finite value: {name}")
            entry["values"].append(value)
    return arrays


def _ordered_bits(value):
    bits = struct.unpack("<Q", struct.pack("<d", value))[0]
    return (~bits & ((1 << 64) - 1)) if bits >> 63 else bits | (1 << 63)


def compare(directory, records, schema):
    """Read prior data only for reporting; it cannot supply any generated value."""
    previous = read_tables(directory)
    if not previous:
        raise ValueError("comparison directory contains no parameter tables")
    comparisons, additions = {}, {}
    for name, record in sorted(records.items()):
        if name not in previous:
            if schema["arrays"][name]["baseline_values_sha256"] is None:
                additions[name] = {"count": len(record["values"]), "kind": record["kind"],
                                   "after_values_sha256": sha256(value_bytes(record["values"], record["kind"])),
                                   "introduced_in": schema["arrays"][name]["introduced_in"]}
                continue
            raise ValueError(f"comparison parameter missing: {name}")
        old, new = previous[name], record
        if old["kind"] != new["kind"] or len(old["values"]) != len(new["values"]):
            raise ValueError(f"comparison shape/type mismatch: {name}")
        changed = [i for i, (a, b) in enumerate(zip(old["values"], new["values"]))
                   if value_bytes([a], old["kind"]) != value_bytes([b], new["kind"])]
        entry = {"count": len(new["values"]), "kind": new["kind"],
                 "bit_identical": not changed, "changed_indices": changed,
                 "changed_values": len(changed),
                 "before_values_sha256": sha256(value_bytes(old["values"], old["kind"])),
                 "after_values_sha256": sha256(value_bytes(new["values"], new["kind"]))}
        if changed:
            entry["max_absolute_change"] = max(abs(old["values"][i] - new["values"][i]) for i in changed)
            if new["kind"] == "float64":
                entry["max_ulp_change"] = max(abs(_ordered_bits(old["values"][i]) - _ordered_bits(new["values"][i])) for i in changed)
        comparisons[name] = entry
    extras = set(previous) - set(records)
    unknown = extras - set(schema["omitted_legacy_arrays"])
    if unknown:
        raise ValueError(f"unreviewed legacy arrays: {sorted(unknown)}")
    return {"summary": {"compared_arrays": len(comparisons),
                        "compared_values": sum(e["count"] for e in comparisons.values()),
                        "bit_identical_arrays": sum(e["bit_identical"] for e in comparisons.values()),
                        "changed_values": sum(e["changed_values"] for e in comparisons.values()),
                        "added_arrays": len(additions),
                        "added_values": sum(e["count"] for e in additions.values()),
                        "removed_arrays": len(extras),
                        "removed_values": sum(len(previous[n]["values"]) for n in extras)},
            "arrays": comparisons, "added_arrays": additions,
            "removed_arrays": {n: schema["omitted_legacy_arrays"][n] for n in sorted(extras)}}


def check_outputs(directory, outputs):
    expected_tsv = {name for name in outputs if name.endswith(".tsv")}
    actual_tsv = {p.name for p in directory.glob("*.tsv")}
    if actual_tsv != expected_tsv:
        raise ValueError(f"TSV file coverage mismatch in {directory}: missing={sorted(expected_tsv-actual_tsv)}, "
                         f"unexpected={sorted(actual_tsv-expected_tsv)}")
    for name, content in outputs.items():
        path = directory / name
        if not path.is_file() or path.read_bytes() != content:
            raise ValueError(f"stale or missing generated parameter file: {path}; run --write")


def write_outputs(directory, outputs):
    # Inputs are completely verified before this function is called. Install
    # each file atomically, with the provenance manifest last.
    directory.mkdir(parents=True, exist_ok=True)
    for name, content in outputs.items():
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(dir=directory, prefix=".axtb-", delete=False) as handle:
                temporary = Path(handle.name)
                handle.write(content)
            # Public source/package data must remain readable after a shared
            # source installation; NamedTemporaryFile starts with mode 0600.
            temporary.chmod(0o644)
            os.replace(temporary, directory / name)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="verify canonical baseline tables (default)")
    mode.add_argument("--write", action="store_true", help="regenerate the canonical baseline parameter tables")
    mode.add_argument("--output", type=Path, help="write a standalone staging directory")
    parser.add_argument("--upstream", type=Path, default=ROOT / "third_party/vendor/axtb-0.2.0", help="pinned source checkout/subset")
    parser.add_argument("--xtb-upstream", type=Path, default=ROOT / "third_party/vendor/xtb-6.8.0", help="pinned xtb source checkout/subset")
    parser.add_argument("--dftd4-upstream", type=Path, default=ROOT / "third_party/vendor/dftd4-4.3.1", help="pinned DFT-D4 source checkout/subset")
    parser.add_argument("--compare", type=Path, help="compare a prior parameter directory; never an input to conversion")
    parser.add_argument("--report", type=Path, help="write a JSON generation/comparison report")
    args = parser.parse_args(argv)
    try:
        schema, lock, xtb_lock, dftd4_lock = load_configuration()
        records = build_records(args.upstream, args.xtb_upstream, args.dftd4_upstream,
                                schema, lock, xtb_lock, dftd4_lock)
        outputs, provenance = render(records, schema, lock, xtb_lock, dftd4_lock)
        report = {"schema_version": 1, "summary": provenance["summary"],
                  "upstream": provenance["upstream"], "xtb_upstream": provenance["xtb_upstream"],
                  "dftd4_upstream": provenance["dftd4_upstream"]}
        if args.compare:
            report["comparison"] = compare(args.compare, records, schema)
        if args.output:
            write_outputs(args.output, outputs)
        elif args.write:
            write_outputs(ROOT / "data/parameters", outputs)
        else:
            check_outputs(ROOT / "data/parameters", outputs)
        if args.report:
            args.report.parent.mkdir(parents=True, exist_ok=True)
            args.report.write_bytes(json_bytes(report))
        print(json.dumps({"status": "ok", "mode": "output" if args.output else "write" if args.write else "check",
                          **report["summary"], **({"comparison": report["comparison"]["summary"]} if args.compare else {})}, sort_keys=True))
        return 0
    except (OSError, ValueError, KeyError, TypeError, IndexError, SyntaxError, struct.error) as error:
        print(f"axtb parameter import failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
