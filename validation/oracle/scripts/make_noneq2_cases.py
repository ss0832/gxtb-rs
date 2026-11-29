#!/usr/bin/env python3
# This file is part of gxtb-rs.
"""Second non-equilibrium QA set, 20+ atoms, different distortion vectors than
`noneq`: mid-bond dissociation, pi-stack compression, a CHARGED distorted
H-bond cluster, and an S-S bond stretch with jitter. Angstrom, deterministic.
"""

import math
from pathlib import Path


def lcg(seed):
    state = seed & 0x7FFFFFFF

    def step():
        nonlocal state
        state = (1103515245 * state + 12345) & 0x7FFFFFFF
        return state / 0x7FFFFFFF - 0.5

    return step


def alkane(n_carbon, mid_stretch=None):
    """Zigzag alkane; optionally stretch the central C-C bond by shifting the
    second half along the chain axis."""
    atoms = []
    dx = 1.53 * math.sin(math.radians(56.0))
    dz = 1.53 * math.cos(math.radians(56.0))
    shift = 0.0
    half = n_carbon // 2
    extra = (mid_stretch - 1.53) if mid_stretch else 0.0
    for i in range(n_carbon):
        if i == half and mid_stretch:
            shift = extra
        x = i * dx + shift
        z = (i % 2) * dz
        atoms.append(("C", x, 0.0, z))
        up = 1.0 if i % 2 == 0 else -1.0
        atoms.append(("H", x, 0.89, z - up * 0.63))
        atoms.append(("H", x, -0.89, z - up * 0.63))
        if i in (0, n_carbon - 1):
            atoms.append(("H", x - dx * (1 if i == 0 else -1) * 0.71, 0.0, z - up * 0.77))
    return atoms


def hexane_midbond_stretched():
    # Central C3-C4 bond stretched to 2.20 A (deep in the dissociation wall,
    # still closed shell for the parity comparison).
    return alkane(6, mid_stretch=2.20)


def pyridine(z_offset, rotate_deg):
    """Planar pyridine ring at height z (N at ring position 0)."""
    atoms = []
    r_ring = 1.38
    r_h = 2.46
    for k in range(6):
        ang = math.radians(60.0 * k + rotate_deg)
        sym = "N" if k == 0 else "C"
        atoms.append((sym, r_ring * math.cos(ang), r_ring * math.sin(ang), z_offset))
        if k != 0:
            atoms.append(("H", r_h * math.cos(ang), r_h * math.sin(ang), z_offset))
    return atoms


def pyridine_stack_compressed():
    # Two pyridines stacked at 2.60 A separation (vs ~3.5 equilibrium), the
    # top ring rotated 30 deg: strong pi-pi repulsive wall. 22 atoms.
    return pyridine(0.0, 0.0) + pyridine(2.60, 30.0)


def ammonium_water_cluster():
    # NH4+ surrounded by 4 jittered waters (charge +1 handled by the case
    # registry). 17 atoms... plus one more water -> 20 atoms.
    rng = lcg(47)
    atoms = [("N", 0.0, 0.0, 0.0)]
    # tetrahedral N-H
    d = 1.03 / math.sqrt(3.0)
    for sx, sy, sz in ((1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)):
        atoms.append(("H", sx * d, sy * d, sz * d))
    # five waters at ~2.8-3.1 A with jitter
    shells = [
        (2.85, (1, 1, 1)),
        (2.95, (1, -1, -1)),
        (2.90, (-1, 1, -1)),
        (3.05, (-1, -1, 1)),
        (3.30, (0, 0, -1)),
    ]
    for r, (sx, sy, sz) in shells:
        norm = math.sqrt(sx * sx + sy * sy + sz * sz)
        ox = r * sx / norm + 0.25 * rng()
        oy = r * sy / norm + 0.25 * rng()
        oz = r * sz / norm + 0.25 * rng()
        atoms.append(("O", ox, oy, oz))
        atoms.append(("H", ox + 0.76 + 0.1 * rng(), oy + 0.1 * rng(), oz + 0.50 + 0.1 * rng()))
        atoms.append(("H", ox - 0.76 + 0.1 * rng(), oy - 0.1 * rng(), oz + 0.50 + 0.1 * rng()))
    return atoms


def disulfide_stretched():
    # Dipropyl disulfide with the S-S bond stretched from 2.05 to 2.90 A and
    # +-0.15 A jitter everywhere. 22 atoms.
    rng = lcg(20260704)
    atoms = []
    dx = 1.53 * math.sin(math.radians(56.0))
    dz = 1.53 * math.cos(math.radians(56.0))

    def propyl(x0, direction):
        chain = []
        for i in range(3):
            x = x0 + direction * i * dx
            z = (i % 2) * dz
            chain.append(("C", x, 0.0, z))
            up = 1.0 if i % 2 == 0 else -1.0
            chain.append(("H", x, 0.89, z - up * 0.63))
            chain.append(("H", x, -0.89, z - up * 0.63))
            if i == 2:
                chain.append(("H", x + direction * dx * 0.71, 0.0, z - up * 0.77))
        return chain

    s_half = 2.90 / 2.0
    atoms.append(("S", -s_half, 0.0, 0.0))
    atoms.append(("S", +s_half, 0.35, 0.0))
    atoms += propyl(-s_half - 1.82, -1)
    atoms += propyl(+s_half + 1.82, +1)
    jitter = 0.15
    return [
        (sym, x + jitter * rng(), y + jitter * rng(), z + jitter * rng())
        for sym, x, y, z in atoms
    ]


def write(name, atoms):
    out = Path(__file__).resolve().parents[3] / "validation" / "oracle" / "parity_cases" / "noneq2"
    out.mkdir(parents=True, exist_ok=True)
    lines = [str(len(atoms)), name]
    for sym, x, y, z in atoms:
        lines.append(f"{sym:<2} {x:>14.8f} {y:>14.8f} {z:>14.8f}")
    (out / f"{name}.xyz").write_text("\n".join(lines) + "\n", encoding="ascii")
    print(f"wrote {name}.xyz ({len(atoms)} atoms)")


write("hexane_midbond_stretched", hexane_midbond_stretched())
write("pyridine_stack_compressed", pyridine_stack_compressed())
write("ammonium_water_cluster", ammonium_water_cluster())
write("disulfide_stretched", disulfide_stretched())
