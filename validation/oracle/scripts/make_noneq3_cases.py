#!/usr/bin/env python3
# This file is part of gxtb-rs.
"""Third non-equilibrium QA set, 25+ atoms, distortion vectors not covered by
`noneq`/`noneq2`: backbone curvature, a compressed hydrogen-bond wire, a
close-contact CH-pi T-shaped dimer, and a twisted/stretched TM sandwich.
Angstrom, deterministic.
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


def decane_coiled():
    # n-decane (32 atoms) with a sinusoidal backbone bend (+jitter): probes the
    # torsional/curvature response far from the all-anti minimum.
    rng = lcg(31)
    atoms = []
    dx = 1.53 * math.sin(math.radians(56.0))
    dz = 1.53 * math.cos(math.radians(56.0))
    n_carbon = 10
    for i in range(n_carbon):
        bend = 0.9 * math.sin(2.0 * math.pi * i / (n_carbon - 1))
        x = i * dx
        y = bend
        z = (i % 2) * dz
        atoms.append(("C", x, y, z))
        up = 1.0 if i % 2 == 0 else -1.0
        atoms.append(("H", x, y + 0.89, z - up * 0.63))
        atoms.append(("H", x, y - 0.89, z - up * 0.63))
        if i in (0, n_carbon - 1):
            atoms.append(("H", x - dx * (1 if i == 0 else -1) * 0.71, y, z - up * 0.77))
    jitter = 0.08
    return [
        (sym, x + jitter * rng(), y + jitter * rng(), z + jitter * rng())
        for sym, x, y, z in atoms
    ]


def water10_wire_compressed():
    # Ten-water zig-zag hydrogen-bond wire (30 atoms) at compressed O..O
    # spacing 2.55 A: a proton-wire-like stress vector.
    atoms = []
    spacing = 2.55
    for i in range(10):
        ox = i * spacing * 0.94
        oy = 0.45 * (1 if i % 2 == 0 else -1)
        oz = 0.0
        atoms.append(("O", ox, oy, oz))
        # one H pointing along the wire (H-bond donor), one off-axis
        atoms.append(("H", ox + 0.80, oy * 0.4, oz + 0.15))
        atoms.append(("H", ox - 0.23, oy + 0.85 * (1 if i % 2 == 0 else -1), oz - 0.35))
    return atoms


def toluene_dimer_tshape_close():
    # T-shaped toluene dimer (30 atoms) with the apex ring pushed to a close
    # CH-pi contact (~2.1 A H..ring-plane): repulsive stacking vector.
    def toluene(rotate_deg, translate):
        out = []
        r_cc = 1.394
        r_h = 2.481
        a = math.radians(rotate_deg[0])
        ca, sa = math.cos(a), math.sin(a)
        for k in range(6):
            ang = math.radians(60.0 * k)
            p = [r_cc * math.cos(ang), r_cc * math.sin(ang), 0.0]
            # methyl carbon on ring position 0
            if k == 0:
                out.append(("C", p, True))
            else:
                out.append(("C", p, False))
                h = [r_h * math.cos(ang), r_h * math.sin(ang), 0.0]
                out.append(("H", h, False))
        # methyl group
        cm = [r_cc + 1.50, 0.0, 0.0]
        out.append(("C", cm, False))
        for hz, hy in ((1.03, 0.0), (-0.51, 0.89), (-0.51, -0.89)):
            out.append(("H", [cm[0] + 0.36, cm[1] + hy, cm[2] + hz], False))
        final = []
        for sym, p, _ in out:
            # rotate about the x axis then translate
            y = p[1] * ca - p[2] * sa
            z = p[1] * sa + p[2] * ca
            final.append((sym, p[0] + translate[0], y + translate[1], z + translate[2]))
        return final

    flat = toluene((0.0,), (0.0, 0.0, 0.0))
    apex = toluene((90.0,), (0.3, 0.2, 3.35))
    return flat + apex


def dibenzenechromium_distorted():
    # Bis(benzene)chromium (25 atoms) with one ring rotated 15 deg, the
    # Cr-ring distance stretched x1.15, and a slight ring slip.
    atoms = [("Cr", 0.0, 0.0, 0.0)]
    ring_z = 1.61 * 1.15
    r_c = 1.40
    r_h = 2.47
    for sign, rot, slip in ((+1, 0.0, 0.0), (-1, 15.0, 0.25)):
        for k in range(6):
            ang = math.radians(60.0 * k + rot)
            atoms.append(("C", slip + r_c * math.cos(ang), r_c * math.sin(ang), sign * ring_z))
        for k in range(6):
            ang = math.radians(60.0 * k + rot)
            atoms.append(("H", slip + r_h * math.cos(ang), r_h * math.sin(ang), sign * (ring_z + 0.08)))
    return atoms


def write(name, atoms):
    out = Path(__file__).resolve().parents[3] / "validation" / "oracle" / "parity_cases" / "noneq3"
    out.mkdir(parents=True, exist_ok=True)
    lines = [str(len(atoms)), name]
    for sym, x, y, z in atoms:
        lines.append(f"{sym:<2} {x:>14.8f} {y:>14.8f} {z:>14.8f}")
    (out / f"{name}.xyz").write_text("\n".join(lines) + "\n", encoding="ascii")
    print(f"wrote {name}.xyz ({len(atoms)} atoms)")


write("decane_coiled", decane_coiled())
write("water10_wire_compressed", water10_wire_compressed())
write("toluene_dimer_tshape_close", toluene_dimer_tshape_close())
write("dibenzenechromium_distorted", dibenzenechromium_distorted())
