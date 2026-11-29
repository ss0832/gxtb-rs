# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of gxtb-rs.
"""Import the nine optional D4 tables from the pinned DFT-D4 4.3.1 source.

Numerical parameters are read only from explicit Fortran DATA literals.
Uninitialized storage receives locally defined positive-zero padding; this
does not assert that Fortran specifies uninitialized variables as zero.
The source has three empty slots within its refn spans.  They are also absent
from refsys and the other reference tables, and are recorded in coverage.

The two EEQ-BC tables are the published DFT-D4 reference-system charges, not
the element-specific coefficients of the multicharge EEQ-BC charge solver.
Their values are not adjusted to match the previous binary-derived tables.
"""
from __future__ import annotations

import math
import re
from pathlib import Path


DECLARATIONS = "src/dftd4/reference.f90"
TABLES = "src/dftd4/reference.inc"
REQUIRED_FILES = (DECLARATIONS, TABLES)
CHARGE_ARRAYS = ("dftq", "dfth", "gffq", "gffh", "pbcq", "pbch", "eeqbcq", "eeqbch")

_NUMBER = re.compile(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eEdD][+-]?\d+)?(?:_wp)?\Z", re.I)


def _without_comments(text: str) -> str:
    return re.sub(r"![^\n]*", "", text)


def _scalar_initializers(text: str, symbol: str, shape: tuple[int, ...]):
    """Read every scalar DATA statement for symbol, rejecting partial parsing."""
    target = re.compile(r"\bdata\s+" + re.escape(symbol) + r"\s*\(", re.I)
    pattern = re.compile(r"\bdata\s+" + re.escape(symbol)
                         + r"\s*\(([^)]*)\)\s*/([^/]*)/", re.I)
    matches = list(pattern.finditer(text))
    if not matches or len(matches) != len(list(target.finditer(text))):
        raise ValueError(f"{TABLES}: cannot parse all DATA statements for {symbol}")
    values = {}
    for match in matches:
        coordinates = [part.strip() for part in match[1].split(",")]
        if len(coordinates) != len(shape) or any(not x.isdecimal() for x in coordinates):
            raise ValueError(f"{symbol}: expected explicit scalar indices, got {match[1]!r}")
        indices = tuple(int(x) for x in coordinates)
        if any(not 1 <= index <= extent for index, extent in zip(indices, shape)):
            raise ValueError(f"{symbol}: index outside declared shape: {indices}")
        if indices in values:
            raise ValueError(f"{symbol}: duplicate initializer for {indices}")
        literal = match[2].strip()
        if not _NUMBER.fullmatch(literal):
            raise ValueError(f"{symbol}: unsupported numeric initializer {literal!r}")
        if literal.lower().endswith("_wp"):
            literal = literal[:-3]
        value = float(literal.replace("D", "e").replace("d", "e"))
        if not math.isfinite(value):
            raise ValueError(f"{symbol}: nonfinite initializer")
        values[indices] = value
    return values


def _declared_shapes(text: str):
    maximum = re.findall(r"\bmax_elem\s*=\s*(\d+)\b", text, re.I)
    if maximum != ["118"]:
        raise ValueError("DFT-D4 maximum element must be explicitly 118")
    result = {}
    pattern = r"\b(?:real\s*\(\s*wp\s*\)|integer)\s*,\s*dimension\s*\(([^)]*)\)\s*::\s*([^\n]+)"
    for match in re.finditer(pattern, text, re.I):
        shape = []
        for dimension in match[1].split(","):
            dimension = dimension.strip().lower()
            if dimension == "max_elem":
                shape.append(118)
            elif dimension.isdecimal():
                shape.append(int(dimension))
            else:
                raise ValueError(f"unsupported source dimension {dimension!r}")
        for name in match[2].split(","):
            name = name.strip().lower()
            if not re.fullmatch(r"[a-z][a-z0-9_]*", name) or name in result:
                raise ValueError(f"invalid/duplicate source declaration {name!r}")
            result[name] = tuple(shape)
    return result


def _polarizability_reference_slots(text: str):
    """Check full 23-value DATA vectors and return their (reference,Z) slots."""
    targets = re.findall(r"\bdata\s+alphaiw\s*\(", text, re.I)
    matches = list(re.finditer(
        r"\bdata\s+alphaiw\s*\(\s*:\s*,\s*(\d+)\s*,\s*(\d+)\s*\)\s*/([^/]*)/",
        text, re.I,
    ))
    if not matches or len(matches) != len(targets):
        raise ValueError("cannot parse all alphaiw DATA vectors for null-slot validation")
    slots = set()
    for match in matches:
        slot = (int(match[1]), int(match[2]))
        if not (1 <= slot[0] <= 7 and 1 <= slot[1] <= 118) or slot in slots:
            raise ValueError(f"invalid/duplicate alphaiw reference slot: {slot}")
        literals = [item.replace("&", "").strip() for item in match[3].split(",")]
        if len(literals) != 23 or any(not _NUMBER.fullmatch(item) for item in literals):
            raise ValueError(f"alphaiw {slot}: expected 23 explicit finite numeric literals")
        for literal in literals:
            if literal.lower().endswith("_wp"):
                literal = literal[:-3]
            if not math.isfinite(float(literal.replace("D", "e").replace("d", "e"))):
                raise ValueError(f"alphaiw {slot}: nonfinite initializer")
        slots.add(slot)
    return slots


def _record(values, symbol, transform, coverage):
    return {
        "values": values,
        "kind": "float64",
        "file": "charge.tsv" if symbol in ("eeqbcq", "eeqbch") else "dispersion_reference.tsv",
        "sources": [
            {"path": TABLES, "symbol": f"DATA {symbol}", "origin": "dftd4"},
            {"path": DECLARATIONS, "symbol": f"dftd4_reference::{symbol}", "origin": "dftd4"},
        ],
        "transform": transform,
        "coverage": coverage,
    }


def build(upstream: Path) -> dict[str, dict]:
    declarations = _without_comments((upstream / DECLARATIONS).read_text(encoding="utf-8"))
    text = _without_comments((upstream / TABLES).read_text(encoding="utf-8"))
    shapes = _declared_shapes(declarations)
    if not re.search(r"\binclude\s*['\"]reference\.inc['\"]", declarations, re.I):
        raise ValueError("D4 declarations no longer include reference.inc")
    if shapes.get("refn") != (118,) or shapes.get("refsys") != (7, 118):
        raise ValueError("unexpected reference-layout declaration")
    counts = _scalar_initializers(text, "refn", shapes["refn"])
    if any(value != int(value) or not 1 <= value <= 7 for value in counts.values()):
        raise ValueError("invalid explicit DFT-D4 reference count")
    spans = {(ref, element) for (element,), count in counts.items()
             for ref in range(1, int(count) + 1)}
    reference_systems = _scalar_initializers(text, "refsys", shapes["refsys"])
    if not set(reference_systems) <= spans:
        raise ValueError("reference-system entry is outside its refn span")
    if any(value != int(value) or not 0 <= value <= 17 for value in reference_systems.values()):
        raise ValueError("invalid secondary reference-system selector")
    reference_slots = set(reference_systems)
    null_source_fields = ("refsys", "refcn", "refcovcn", "hcount", "ascale", "alphaiw")
    # A missing charge entry must not conceal a real reference environment.
    # All companion tables must share the same explicit slot set.  This
    # checks source layout only; g-xTB keeps its own axtb-derived CN values.
    for name in null_source_fields[1:-1]:
        if shapes.get(name) != (7, 118):
            raise ValueError(f"{name}: unexpected source shape")
        if set(_scalar_initializers(text, name, shapes[name])) != reference_slots:
            raise ValueError(f"{name}: source null-reference slots do not match refsys")
    if shapes.get("alphaiw") != (23, 7, 118) or _polarizability_reference_slots(text) != reference_slots:
        raise ValueError("alphaiw source null-reference slots do not match refsys")
    elements = sorted(element for (element,) in counts)
    missing_elements = sorted(set(range(1, 119)) - set(elements))
    sorted_slots = sorted(reference_slots, key=lambda item: (item[1], item[0]))
    empty_slots = sorted(spans - reference_slots, key=lambda item: (item[1], item[0]))
    result = {}
    for name in CHARGE_ARRAYS:
        if shapes.get(name) != (7, 118):
            raise ValueError(f"{name}: unexpected source shape")
        source = _scalar_initializers(text, name, shapes[name])
        if set(source) != reference_slots:
            raise ValueError(f"{name}: DATA entries do not match explicit refsys coverage")
        values = [0.0] * (7 * 118)
        for (ref, element), value in source.items():
            values[ref - 1 + 7 * (element - 1)] = value
        result[name] = _record(
            values, name,
            "Read explicit Fortran DATA literals as binary64, preserving signed zero; "
            "flatten (reference,element) with reference fastest. Fill uninitialized "
            "storage slots with local +0.0 padding, not inferred fitted charges. "
            "Three uninitialized slots inside refn spans are likewise absent from "
            "refsys and retained as empty reference storage. No legacy values or "
            "legacy rounding are used.",
            {"shape": [7, 118], "explicit_parameter_values": len(source),
             "storage_padding_values": len(values) - len(source),
             "source_elements": elements, "elements_without_explicit_refn": missing_elements,
             "reference_counts": {str(z): int(counts[(z,)]) for z in elements},
             "refn_span_values": len(spans),
             "explicit_indices_1based": [list(item) for item in sorted_slots],
             "explicit_indices_order": ["reference", "atomic_number"],
             "uninitialized_active_indices_1based": [list(item) for item in empty_slots],
             "uninitialized_active_indices_order": ["reference", "atomic_number"],
             "uninitialized_active_note": "These are empty storage slots inside refn spans; refsys has no initializer either.",
             "null_reference_source_fields": list(null_source_fields),
             "padding": "+0.0 is a local storage convention, not a source-defined fitted charge"},
        )
        result[name]["sources"].append({"path": TABLES, "symbol": "DATA refn; refsys/refcn/refcovcn/hcount/ascale/alphaiw initialized-slot layout", "origin": "dftd4"})

    name = "seccnd3"
    if shapes.get(name) != (17,):
        raise ValueError("seccnd3: unexpected source shape")
    source = _scalar_initializers(text, name, shapes[name])
    values = [0.0] * 17
    for (index,), value in source.items():
        values[index - 1] = value
    result[name] = _record(
        values, name,
        "Read explicit secondary D3 coordination DATA literals; fill the remaining "
        "unused storage slots with locally generated +0.0 padding.",
        {"shape": [17], "explicit_parameter_values": len(source),
         "storage_padding_values": len(values) - len(source),
         "explicit_indices_1based": sorted(index for (index,) in source),
         "padding": "+0.0 in uninitialized, unused storage slots"},
    )
    return result
