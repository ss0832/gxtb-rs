#!/usr/bin/env python3
# This file is part of gxtb-rs.
"""Large (50+ atom) QA geometries: water cluster, octadecane, C60. Angstrom."""

import math
from pathlib import Path

PHI = (1.0 + math.sqrt(5.0)) / 2.0


def water_cluster_17():
    atoms = []
    k = 0
    for ix in range(3):
        for iy in range(3):
            for iz in range(2):
                if k >= 17:
                    break
                ox, oy, oz = ix * 3.0, iy * 3.0, iz * 3.1
                # alternate orientations to avoid clashes
                s = 1.0 if (ix + iy + iz) % 2 == 0 else -1.0
                atoms.append(("O", ox, oy, oz))
                atoms.append(("H", ox + 0.7586 * s, oy + 0.1, oz + 0.5043))
                atoms.append(("H", ox - 0.7586 * s, oy - 0.1, oz + 0.5043))
                k += 1
    return atoms


def octadecane():
    # zigzag all-anti chain: C-C 1.53, CCC angle 112 deg, C-H 1.09
    atoms = []
    dx = 1.53 * math.sin(math.radians(56.0))
    dz = 1.53 * math.cos(math.radians(56.0))
    carbons = [(i * dx, 0.0, (i % 2) * dz) for i in range(18)]
    for i, (x, y, z) in enumerate(carbons):
        atoms.append(("C", x, y, z))
        up = 1.0 if i % 2 == 0 else -1.0
        # two H per CH2 (out-of-plane +-y), terminal C gets one extra H
        atoms.append(("H", x, 0.89, z - up * 0.63))
        atoms.append(("H", x, -0.89, z - up * 0.63))
        if i in (0, 17):
            atoms.append(("H", x - dx * (1 if i == 0 else -1) * 0.71, 0.0, z - up * 0.77))
    return atoms


def c60():
    base = []
    for a, b, c in [(0.0, 1.0, 3.0 * PHI), (1.0, 2.0 + PHI, 2.0 * PHI), (PHI, 2.0, 2.0 * PHI + 1.0)]:
        for sa in ((-1, 1) if a else (1,)):
            for sb in (-1, 1):
                for sc in (-1, 1):
                    base.append((sa * a, sb * b, sc * c))
    verts = set()
    for x, y, z in base:
        verts.add((x, y, z))
        verts.add((z, x, y))
        verts.add((y, z, x))
    assert len(verts) == 60, len(verts)
    # scale: shortest edge (pentagon bond) of unit truncated icosahedron = 2.0
    # target ~1.455 A for the 5-6 bond
    scale = 1.455 / 2.0
    return [("C", x * scale, y * scale, z * scale) for (x, y, z) in sorted(verts)]


def write(name, atoms):
    out = Path(__file__).resolve().parents[3] / "validation" / "oracle" / "parity_cases" / "large"
    out.mkdir(parents=True, exist_ok=True)
    lines = [str(len(atoms)), name]
    for sym, x, y, z in atoms:
        lines.append(f"{sym:<2} {x:>14.8f} {y:>14.8f} {z:>14.8f}")
    (out / f"{name}.xyz").write_text("\n".join(lines) + "\n", encoding="ascii")
    print(f"wrote {name}.xyz ({len(atoms)} atoms)")


write("water_cluster_17", water_cluster_17())
write("octadecane", octadecane())
write("fullerene_c60", c60())
