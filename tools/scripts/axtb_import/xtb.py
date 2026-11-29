# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of gxtb-rs.
"""Read xtb 6.8.0 D4 tables for cross-checking shared published DATA values.

Only explicit Fortran DATA initializers supply numerical parameters. Slots
not initialized by the source receive locally defined positive-zero storage
padding; this is NOT a claim that Fortran defines uninitialized variables as
zero or that an absent element has a fitted zero charge. The returned source
coverage identifies the actual source entries, excluding padding, for the
cross-check against the more complete DFT-D4 4.3.1 table. Only that DFT-D4
table supplies the final nine restored arrays.

The source archive does not contain eeqbcq or eeqbch. They cannot be obtained
by renaming EEQ/GFN2 arrays or by carrying old binary-extracted values forward.
"""
from __future__ import annotations

import math
import re
from pathlib import Path


DECLARATIONS = "src/disp/dftd4_parameters.f90"
TABLES = "include/param_ref.fh"
REQUIRED_FILES = (DECLARATIONS, TABLES)
CHARGE_ARRAYS = ("dftq", "dfth", "gffq", "gffh", "pbcq", "pbch")
UNAVAILABLE = {
    name: {
        "reason": "No declaration or DATA initializer in the supplied xtb 6.8.0 source archive",
        "source": DECLARATIONS,
        "usage": "optional EEQ-BC diagnostic charge model",
    }
    for name in ("eeqbcq", "eeqbch")
}

_NUMBER = re.compile(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eEdD][+-]?\d+)?(?:_wp)?\Z", re.I)


def _without_comments(text: str) -> str:
    return re.sub(r"![^\n]*", "", text)


def _scalar_initializers(text: str, symbol: str, shape: tuple[int, ...]):
    """Parse the target's scalar DATA statements, rejecting partial matches."""
    target = re.compile(r"\bdata\s+" + re.escape(symbol) + r"\s*\(", re.I)
    data = re.compile(r"\bdata\s+" + re.escape(symbol)
                      + r"\s*\(([^)]*)\)\s*/([^/]*)/", re.I)
    matches = list(data.finditer(text))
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
        raise ValueError("xtb reference-table maximum element must be explicitly 118")
    result = {}
    for match in re.finditer(r"\breal\s*\(\s*wp\s*\)\s*,\s*dimension\s*\(([^)]*)\)\s*::\s*([^\n]+)", text, re.I):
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


def _record(values, symbol, transform, coverage, *, kind="float64"):
    return {
        "values": values,
        "kind": kind,
        "sources": [
            {"path": TABLES, "symbol": f"DATA {symbol}", "origin": "xtb"},
            {"path": DECLARATIONS, "symbol": f"xtb_disp_dftd4param::{symbol}", "origin": "xtb"},
        ],
        "transform": transform,
        "coverage": coverage,
    }


def build(upstream: Path) -> dict[str, dict]:
    declarations = _without_comments((upstream / DECLARATIONS).read_text(encoding="utf-8"))
    text = _without_comments((upstream / TABLES).read_text(encoding="utf-8"))
    shapes = _declared_shapes(declarations)
    if not re.search(r"\binclude\s*['\"]param_ref\.fh['\"]", declarations, re.I):
        raise ValueError("D4 declarations no longer include param_ref.fh")
    counts = _scalar_initializers(text, "refn", (118,))
    if any(value != int(value) or not 1 <= value <= 7 for value in counts.values()):
        raise ValueError("invalid explicit xtb D4 reference count")
    active = {(ref, element) for (element,), count in counts.items()
              for ref in range(1, int(count) + 1)}
    elements = sorted(element for (element,) in counts)
    unsupported = sorted(set(range(1, 119)) - set(elements))
    result = {}
    for name in CHARGE_ARRAYS:
        if shapes.get(name) != (7, 118):
            raise ValueError(f"{name}: unexpected source shape")
        source = _scalar_initializers(text, name, shapes[name])
        if set(source) != active:
            raise ValueError(f"{name}: DATA entries do not match explicit refn coverage")
        values = [0.0] * (7 * 118)
        for (ref, element), value in source.items():
            values[ref - 1 + 7 * (element - 1)] = value
        result[name] = _record(
            values, name,
            "Read explicit Fortran DATA literals as binary64; flatten (reference,element) "
            "with reference fastest. Fill uninitialized storage slots with local +0.0 "
            "padding, not inferred fitted charges. The xtb source covers Z=1..86 and "
            "112..118; diagnostic use for Z=87..111 requires rejection rather than "
            "treating padding as a parameter.",
            {"shape": [7, 118], "explicit_parameter_values": len(source),
             "storage_padding_values": len(values) - len(source),
             "source_elements": elements, "unsupported_source_elements": unsupported,
             "reference_counts": {str(z): int(counts[(z,)]) for z in elements},
             "padding": "+0.0 is a local storage convention; not a source-defined parameter"},
        )
        result[name]["sources"].append({"path": TABLES, "symbol": "DATA refn (explicit coverage)", "origin": "xtb"})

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
