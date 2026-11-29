#!/usr/bin/env python3
# This file is part of gxtb-rs.
"""QA geometries (validation/oracle/parity_cases/qa): 4p/5p main group, alkaline earths,
4d/5d metals, and a deliberately distorted low-symmetry case. Angstrom."""

import math
from pathlib import Path

A3 = 1.0 / math.sqrt(3.0)

CASES = {
    # 4p/5p main group
    "hydrogen_selenide": [("Se", 0, 0, 0), ("H", 1.05, 0, 0.98), ("H", -1.05, 0, 0.98)],
    "arsine": [("As", 0, 0, 0), ("H", 1.06, 0, 0.95), ("H", -0.53, 0.918, 0.95), ("H", -0.53, -0.918, 0.95)],
    "bromine_trifluoride": [("Br", 0, 0, 0), ("F", 0, 0, 1.72), ("F", 0, 0, -1.72), ("F", 1.81, 0, 0)],
    "hydrogen_telluride": [("Te", 0, 0, 0), ("H", 1.24, 0, 1.08), ("H", -1.24, 0, 1.08)],
    # alkaline earths
    "calcium_dichloride": [("Ca", 0, 0, 0), ("Cl", 0, 0, 2.52), ("Cl", 0, 0, -2.52)],
    "barium_dichloride": [("Ba", 0, 0, 0), ("Cl", 0, 0, 2.85), ("Cl", 0.95, 0, -2.69)],
    # 4d metals
    "molybdenum_hexacarbonyl": [("Mo", 0, 0, 0)]
    + [(s, x * d, y * d, z * d) for (x, y, z) in [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)] for (s, d) in [("C", 2.06), ("O", 3.20)]],
    "ruthenium_tetroxide": [("Ru", 0, 0, 0)]
    + [("O", 1.71 * A3 * sx, 1.71 * A3 * sy, 1.71 * A3 * sz) for (sx, sy, sz) in [(1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)]],
    "palladium_dichloride": [("Pd", 0, 0, 0), ("Cl", 0, 0, 2.28), ("Cl", 0, 0, -2.28)],
    "silver_chloride": [("Ag", 0, 0, 0), ("Cl", 0, 0, 2.32)],
    "cadmium_dichloride": [("Cd", 0, 0, 0), ("Cl", 0, 0, 2.28), ("Cl", 0, 0, -2.28)],
    # 5d metals
    "tungsten_hexafluoride": [("W", 0, 0, 0)]
    + [("F", 1.85 * x, 1.85 * y, 1.85 * z) for (x, y, z) in [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]],
    "gold_chloride": [("Au", 0, 0, 0), ("Cl", 0, 0, 2.26)],
    "mercury_dichloride": [("Hg", 0, 0, 0), ("Cl", 0, 0, 2.30), ("Cl", 0, 0, -2.30)],
    # deliberately distorted, low-symmetry (all gradient channels alive)
    "water_distorted": [("O", 0.02, -0.03, 0.01), ("H", 1.05, 0.10, -0.05), ("H", -0.25, 0.88, 0.35)],
    "ammonia_distorted": [("N", 0, 0, 0), ("H", 1.08, 0.05, -0.10), ("H", -0.42, 0.95, 0.12), ("H", -0.35, -0.50, 0.90)],
}


def main() -> None:
    out = Path(__file__).resolve().parents[3] / "validation" / "oracle" / "parity_cases" / "qa"
    out.mkdir(parents=True, exist_ok=True)
    for name, atoms in CASES.items():
        lines = [str(len(atoms)), name]
        for sym, x, y, z in atoms:
            lines.append(f"{sym:<2} {x:>14.8f} {y:>14.8f} {z:>14.8f}")
        (out / f"{name}.xyz").write_text("\n".join(lines) + "\n", encoding="ascii")
        print(f"wrote {name}.xyz ({len(atoms)} atoms)")


if __name__ == "__main__":
    main()
