#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of gxtb-rs.
"""Compare the DFT-D4 4.3.1 reference layout with the axtb g-xTB tables.

Both sides are read from the pinned files in third_party/vendor. The default
mode writes nothing; --report writes the comparison as JSON.
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

from axtb_import import dftd4
from import_axtb_parameters import (
    ROOT,
    build_records,
    json_bytes,
    load_configuration,
    sha256,
    value_bytes,
)

VENDOR = ROOT / "third_party/vendor"
SCALAR_TABLES = ("refn", "refsys", "hcount", "ascale", "refcn", "refcovcn")


def frequency_table(text):
    """Read the 23-value alphaiw vectors as {(frequency, reference, Z): value}."""
    dftd4._polarizability_reference_slots(text)  # refuses a partial parse
    values = {}
    for match in re.finditer(
            r"\bdata\s+alphaiw\s*\(\s*:\s*,\s*(\d+)\s*,\s*(\d+)\s*\)\s*/([^/]*)/", text, re.I):
        for index, literal in enumerate(match[3].replace("&", "").split(","), 1):
            literal = re.sub(r"_wp\Z", "", literal.strip(), flags=re.I)
            values[index, int(match[1]), int(match[2])] = float(re.sub("[dD]", "e", literal))
    return values


def flatten(values, shape, kind):
    """Lay out explicit values with the first index fastest and zero padding."""
    size = 1
    for extent in shape:
        size *= extent
    result = [0 if kind == "int32" else 0.0] * size
    for indices, value in values.items():
        offset, stride = 0, 1
        for index, extent in zip(indices, shape):
            offset += (index - 1) * stride
            stride *= extent
        result[offset] = int(value) if kind == "int32" else value
    return result


def coordinates(offset, shape):
    """Return the one-based source indices of a flattened position."""
    result = []
    for extent in shape:
        offset, index = divmod(offset, extent)
        result.append(index + 1)
    return result


def audit():
    schema, *locks = load_configuration()
    # This verifies the hash of every pinned source before anything is parsed.
    records = build_records(VENDOR / "axtb-0.2.0", VENDOR / "xtb-6.8.0",
                            VENDOR / "dftd4-4.3.1", schema, *locks)
    source = VENDOR / "dftd4-4.3.1"
    text = dftd4._without_comments((source / dftd4.TABLES).read_text(encoding="utf-8"))
    shapes = dftd4._declared_shapes(
        dftd4._without_comments((source / dftd4.DECLARATIONS).read_text(encoding="utf-8")))
    tables = {}
    for name in (*SCALAR_TABLES, "alphaiw"):
        shape, retained = shapes[name], records[name]
        read = (frequency_table(text) if name == "alphaiw"
                else dftd4._scalar_initializers(text, name, shape))
        public = flatten(read, shape, retained["kind"])
        local = retained["values"]
        if len(public) != len(local):
            raise ValueError(f"{name}: {len(public)} DFT-D4 slots, {len(local)} axtb slots")
        changed = [i for i, pair in enumerate(zip(public, local))
                   if value_bytes([pair[0]], retained["kind"]) != value_bytes([pair[1]], retained["kind"])]
        tables[name] = {
            "shape": list(shape), "count": len(local), "explicit_dftd4_values": len(read),
            "bit_identical": not changed, "different_values": len(changed),
            "maximum_absolute_difference": max((abs(public[i] - local[i]) for i in changed), default=0),
            "differences": [{"index_1based": coordinates(i, shape), "dftd4": public[i],
                             "axtb": local[i]} for i in changed],
            "dftd4_values_sha256": sha256(value_bytes(public, retained["kind"])),
            "axtb_values_sha256": sha256(value_bytes(local, retained["kind"])),
        }
    return {
        "schema_version": 1,
        "index_order": "as in the Fortran declaration; [reference, atomic number] for the 7 x 118 tables",
        "generator": "tools/scripts/audit_dftd4_reference.py",
        "scope": "DFT-D4 4.3.1 reference-layout tables against the axtb 0.2.0 g-xTB tables",
        "method": "Explicit Fortran DATA literals, first index fastest, unset slots as positive zero; "
                  "compared bit for bit",
        "sources": {name: sha256((source / name).read_bytes()) for name in dftd4.REQUIRED_FILES},
        "tables": tables,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, help="JSON output path; default writes no files")
    args = parser.parse_args()
    report = audit()
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_bytes(json_bytes(report))
    for name, table in report["tables"].items():
        print(f"{name}: {table['different_values']} of {table['count']} values differ, "
              f"largest absolute difference {table['maximum_absolute_difference']!r}")


if __name__ == "__main__":
    main()
