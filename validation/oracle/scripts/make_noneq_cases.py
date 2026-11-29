#!/usr/bin/env python3
# This file is part of gxtb-rs.
"""Non-equilibrium (distorted) QA geometries, 20+ atoms each. Angstrom.

A deliberately different direction from the equilibrium-like parity sets:
torsion + bond stretch (biphenyl), compressed cluster (repulsive wall),
pseudo-random MD-like jitter (octane), and a stretched/slipped sandwich
(ferrocene). Deterministic construction only (fixed LCG for the jitter).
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


def rotate_z(p, deg):
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return (c * p[0] - s * p[1], s * p[0] + c * p[1], p[2])


def phenyl(bond_offset, twist_deg, direction):
    """One phenyl ring in the xy plane, attached along +x/-x."""
    atoms = []
    r_cc = 1.394
    r_ch = 1.087
    for k in range(6):
        ang = math.radians(60.0 * k)
        x = bond_offset + direction * r_cc * (1.0 + math.cos(ang) - 1.0 * 0)
        # regular hexagon centered at bond_offset + direction*r_cc
        cx = bond_offset + direction * r_cc
        px = cx + r_cc * math.cos(ang) * direction
        py = r_cc * math.sin(ang)
        p = (px, py, 0.0)
        if twist_deg:
            # twist about the x axis
            a = math.radians(twist_deg)
            p = (p[0], p[1] * math.cos(a), p[1] * math.sin(a))
        atoms.append(("C", p))
        if k != 3:  # position 3 carries the inter-ring bond on the other ring
            hx = cx + (r_cc + r_ch) * math.cos(ang) * direction
            hy = (r_cc + r_ch) * math.sin(ang)
            h = (hx, hy, 0.0)
            if twist_deg:
                a = math.radians(twist_deg)
                h = (h[0], h[1] * math.cos(a), h[1] * math.sin(a))
            atoms.append(("H", h))
    return atoms


def biphenyl_twisted():
    # Central C-C stretched to 1.70 A (equilibrium ~1.48) + 55 deg twist.
    stretch = 1.70
    ring_a = phenyl(stretch / 2.0, 0.0, +1)
    ring_b = phenyl(-stretch / 2.0, 55.0, -1)
    return [(sym, x, y, z) for sym, (x, y, z) in ring_a + ring_b]


def water8_compressed():
    # 2x2x2 grid at 2.55 A O-O spacing: strongly repulsive contacts.
    atoms = []
    spacing = 2.55
    for ix in range(2):
        for iy in range(2):
            for iz in range(2):
                ox, oy, oz = ix * spacing, iy * spacing, iz * spacing
                s = 1.0 if (ix + iy + iz) % 2 == 0 else -1.0
                atoms.append(("O", ox, oy, oz))
                atoms.append(("H", ox + 0.7586 * s, oy + 0.15, oz + 0.5043))
                atoms.append(("H", ox - 0.7586 * s, oy - 0.15, oz + 0.5043))
    return atoms


def octane_jittered():
    # n-octane zigzag with deterministic +-0.22 A jitter on every atom.
    rng = lcg(20260703)
    atoms = []
    dx = 1.53 * math.sin(math.radians(56.0))
    dz = 1.53 * math.cos(math.radians(56.0))
    carbons = [(i * dx, 0.0, (i % 2) * dz) for i in range(8)]
    for i, (x, y, z) in enumerate(carbons):
        atoms.append(("C", x, y, z))
        up = 1.0 if i % 2 == 0 else -1.0
        atoms.append(("H", x, 0.89, z - up * 0.63))
        atoms.append(("H", x, -0.89, z - up * 0.63))
        if i in (0, 7):
            atoms.append(("H", x - dx * (1 if i == 0 else -1) * 0.71, 0.0, z - up * 0.77))
    jitter = 0.22
    return [
        (sym, x + jitter * rng(), y + jitter * rng(), z + jitter * rng())
        for sym, x, y, z in atoms
    ]


def ferrocene_stretched():
    # Eclipsed ferrocene with the ring-Fe distance stretched x1.30 and one
    # ring slipped 0.35 A sideways (the OPPOSITE regime of the compressed
    # parity ferrocene).
    atoms = [("Fe", 0.0, 0.0, 0.0)]
    ring_z = 1.66 * 1.30
    r_c = 1.22
    r_h = 2.31
    for sign, slip in ((+1, 0.0), (-1, 0.35)):
        for k in range(5):
            ang = math.radians(72.0 * k)
            atoms.append(("C", slip + r_c * math.cos(ang), r_c * math.sin(ang), sign * ring_z))
        for k in range(5):
            ang = math.radians(72.0 * k)
            atoms.append(("H", slip + r_h * math.cos(ang), r_h * math.sin(ang), sign * (ring_z + 0.12)))
    return atoms


def write(name, atoms):
    out = Path(__file__).resolve().parents[3] / "validation" / "oracle" / "parity_cases" / "noneq"
    out.mkdir(parents=True, exist_ok=True)
    lines = [str(len(atoms)), name]
    for sym, x, y, z in atoms:
        lines.append(f"{sym:<2} {x:>14.8f} {y:>14.8f} {z:>14.8f}")
    (out / f"{name}.xyz").write_text("\n".join(lines) + "\n", encoding="ascii")
    print(f"wrote {name}.xyz ({len(atoms)} atoms)")


write("biphenyl_twisted", biphenyl_twisted())
write("water8_compressed", water8_compressed())
write("octane_jittered", octane_jittered())
write("ferrocene_stretched", ferrocene_stretched())
