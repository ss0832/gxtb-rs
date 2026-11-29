# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of gxtb-rs.
"""Transcribe xtb's D3 van-der-Waals radii (Angstrom, Z = 1..94) into the
crate TSV store: data/parameters/solvation/vdw_rad_d3.tsv.

Source: reference/xtb_solv/vdwradd3.f90 (xtb, LGPL-3.0-or-later). Values are
stored in ANGSTROM exactly as printed there (the Fortran table multiplies by
aatoau at compile time; the Rust loader applies the same conversion)."""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT.parent / "reference" / "xtb_solv" / "vdwradd3.f90"
TARGET = ROOT / "data" / "parameters" / "solvation" / "vdw_rad_d3.tsv"

text = SOURCE.read_text()
start = text.index("vanDerWaalsRadD3(1:94) = aatoau * [")
end = text.index("]", start)
values = [float(v.replace("_wp", "")) for v in re.findall(r"\d+\.\d+_wp", text[start:end])]
assert len(values) == 94, len(values)

lines = [
    "# D3 van-der-Waals radii (Angstrom, Z = 1..94), transcribed 1:1 from the",
    "# xtb distribution (LGPL-3.0-or-later): src/param/vdwradd3.f90. Consumed by",
    "# the ALPB solvation model (Born radii + SASA); the loader converts AA->bohr.",
    "name\tkind\tindex0\tvalue",
]
lines += [f"vdw_rad_d3\tfloat64\t{z}\t{value!r}" for z, value in enumerate(values)]
TARGET.write_text("\n".join(lines) + "\n", newline="\n")
print(f"wrote {TARGET} ({len(values)} radii)")
