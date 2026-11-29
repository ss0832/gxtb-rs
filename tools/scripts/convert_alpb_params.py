# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of gxtb-rs.
"""Transcribe xtb's ALPB(GFN2) solvent parameters into the crate's TSV store.

Input : reference/xtb_solv/param_alpb_<solvent>.fh (xtb `include/` headers,
        LGPL-3.0-or-later; each file carries gfn1/gfn2/gfnff `gbsa_parameter`
        records — the gfn2 block is transcribed).
Output: data/parameters/solvation/alpb_<solvent>.tsv in the crate's flat
        name/kind/index0/value convention.

The RAW record values are stored 1:1 (verifiable against upstream by eye);
unit conversions mirror xtb src/solv/model.f90 `paramToModel` and are applied
by the Rust loader, NOT here:
  dielectric        = alpb_epsv
  free-energy shift = alpb_gshift        * kcal->Eh
  Born scale        = alpb_born_scale    (c1, dimensionless)
  Born offset       = alpb_born_offset   (soset) * 0.1 AA->bohr
  probe radius      = alpb_probe_rad     (rprobe) AA->bohr
  vdW radii         = vanDerWaalsRadD3 table (NOT per-solvent)
  surface tension_Z = alpb_gamscale[Z] * 4*pi * 1.0e-5
  descreening_Z     = alpb_descreening[Z] (sx)
  H-bond strength_Z = -(alpb_hbond[Z])^2 * kcal->Eh   (tmp; all-zero => off)
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT.parent / "reference" / "xtb_solv"
TARGET = ROOT / "data" / "parameters" / "solvation"

SCALARS = [
    "alpb_epsv",
    "alpb_smass",
    "alpb_rhos",
    "alpb_born_scale",
    "alpb_probe_rad",
    "alpb_gshift",
    "alpb_born_offset",
    "alpb_alpha_field",
]
ARRAYS = ["alpb_gamscale", "alpb_descreening", "alpb_hbond"]
NELEM = 94


def parse_gfn2_block(text: str, solvent: str) -> list[float]:
    marker = f"gfn2_alpb_{solvent}"
    start = text.index(marker)
    # The record ends at the start of the next `type(` declaration (gfnff) or EOF.
    end = text.find("type(", start + 1)
    block = text[start:end] if end > 0 else text[start:]
    values = [float(v.replace("_wp", "")) for v in re.findall(r"[-+]?\d+\.\d+(?:[eE][-+]?\d+)?_wp", block)]
    expected = len(SCALARS) + len(ARRAYS) * NELEM
    if len(values) != expected:
        raise SystemExit(f"{solvent}: expected {expected} values in the gfn2 block, got {len(values)}")
    return values


def main() -> None:
    TARGET.mkdir(parents=True, exist_ok=True)
    files = sorted(SOURCE.glob("param_alpb_*.fh"))
    if not files:
        raise SystemExit(f"no param_alpb_*.fh under {SOURCE}")
    for path in files:
        solvent = path.stem.replace("param_alpb_", "")
        values = parse_gfn2_block(path.read_text(), solvent)
        lines = [
            "# ALPB(GFN2) solvent parameters, transcribed 1:1 from the xtb",
            f"# distribution (LGPL-3.0-or-later): include/{path.name}, record gfn2_alpb_{solvent}.",
            "# Raw gbsa_parameter values; unit conversions live in the Rust loader",
            "# (mirroring xtb src/solv/model.f90 paramToModel). Fitted for GFN2",
            "# Mulliken charges -- experimental with g-xTB charges (see docs).",
            "name\tkind\tindex0\tvalue",
        ]
        for name, value in zip(SCALARS, values[: len(SCALARS)]):
            lines.append(f"{name}\tfloat64\t0\t{value!r}")
        offset = len(SCALARS)
        for array_index, name in enumerate(ARRAYS):
            base = offset + array_index * NELEM
            for z in range(NELEM):
                lines.append(f"{name}\tfloat64\t{z}\t{values[base + z]!r}")
        out = TARGET / f"alpb_{solvent}.tsv"
        out.write_text("\n".join(lines) + "\n", newline="\n")
        print(f"{out.name}: eps={values[0]}")
    print(f"wrote {len(files)} solvent files to {TARGET}")


if __name__ == "__main__":
    sys.exit(main())
