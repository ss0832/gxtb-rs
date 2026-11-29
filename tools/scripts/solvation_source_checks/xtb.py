# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of gxtb-rs.
"""Pure readers for the reviewed xtb solvation literals; no table files read."""
from __future__ import annotations

import math
import re
from pathlib import Path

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
