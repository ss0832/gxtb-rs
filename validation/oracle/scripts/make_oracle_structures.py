#!/usr/bin/env python3
# This file is part of gxtb-rs.
"""Generate the energy-oracle benchmark set: validation/oracle/.

Writes the extended-XYZ structures plus the manifest CSV that will hold the
oracle values. Angstrom throughout; every file carries an explicit
``charge=`` and ``multiplicity=`` in the comment line, which is the spelling
``Molecule::from_xyz_str`` accepts (see ``parse_xyz_metadata`` in
``src/molecule.rs``).

Four tiers:

  A  one structure per element Z = 1..103 -- the whole range the parameter
     tables carry, NOT the Z <= 86 that ``D4_EN_MAX_ELEMENT`` suggests (see
     MAX_ELEMENT below) -- every one of them DELIBERATELY off-equilibrium:
     the reference bond length is scaled by a factor in +-10..25 %.
  B  distortions of familiar closed-shell molecules -- compressed and
     stretched bonds, bent angles, twisted dihedrals, approaching
     dissociation.
  C  cations, anions and radicals, to exercise the unrestricted path and the
     charge channels.
  D  intermolecular pairs at several separations (dispersion + AES multipoles).

Reference bond lengths are NOMINAL: experimental r_e where it is well known,
otherwise a value interpolated from the neighbouring elements of the same
group. They only set the scale that the distortion factor is applied to -- no
structure in this set is claimed to be a minimum, and none should be.

Multiplicities are chosen from the g-xTB VALENCE electron count (the sum of
``ps_reference_occ`` over an element's shells), not from the nuclear charge:
Zn/Cd/Hg carry a d10 core and contribute 2, the lanthanides carry an explicit
f shell and contribute 3..17 (as do the actinides Ac-Lr). The script
recomputes that count from
``data/parameters/charge.tsv`` and REFUSES to write a structure whose declared
multiplicity has the wrong parity, so a typo in the table below is a hard
error rather than a meaningless comparison.

Usage:  python3 validation/oracle/scripts/make_oracle_structures.py [--root <repo root>]
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

# --------------------------------------------------------------------------
# elements
# --------------------------------------------------------------------------

SYMBOLS = (
    "X H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co "
    "Ni Cu Zn Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te "
    "I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir "
    "Pt Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No "
    "Lr Rf Db Sg Bh Hs Mt Ds Rg Cn Nh Fl Mc Lv Ts Og"
).split()

Z_OF = {symbol: index for index, symbol in enumerate(SYMBOLS) if index > 0}

# The element range this benchmark covers, MEASURED rather than assumed.
#
# ``formula::charge::D4_EN_MAX_ELEMENT`` is 86 and ``d4_encharges_supported``
# refuses anything above it with ``MissingParameter``, which looks like a hard
# ceiling at Rn. It is not one: ``solve_d4_en_charges`` /
# ``d4_encharges_supported`` have NO call site anywhere in ``src/`` outside
# ``formula/charge.rs`` itself (the production SCC charge channel runs on
# EEQ-BC), so nothing on the single-point path ever consults that ceiling.
# Every element from Fr (87) to Lr (103) was run through the CLI and produced
# a converged total energy; 103 is where the q-vSZP basis and the per-shell
# parameter tables actually stop.
MAX_ELEMENT = 103

# The D4 electronegativity-equilibration ceiling, kept here as documentation of
# what it does and does not gate.
D4_EN_MAX_ELEMENT = 86

G_XTB_MAX_SHELLS = 4


def load_valence_electrons(root: Path) -> dict[int, int]:
    """Sum ``ps_reference_occ`` over each element's shells.

    This is exactly what ``integrals::basis::generated_electron_count`` does
    before subtracting the total charge, so it is the count whose parity the
    declared multiplicity has to match.
    """
    table = root / "data" / "parameters" / "charge.tsv"
    raw: dict[int, float] = {}
    with table.open(encoding="utf-8-sig") as handle:
        for line in handle:
            fields = line.rstrip("\n").split("\t")
            if len(fields) < 4 or fields[0] != "ps_reference_occ":
                continue
            raw[int(fields[2])] = float(fields[3])
    counts: dict[int, int] = {}
    for z in range(1, len(raw) // G_XTB_MAX_SHELLS + 1):
        total = sum(
            raw.get((z - 1) * G_XTB_MAX_SHELLS + shell, 0.0)
            for shell in range(G_XTB_MAX_SHELLS)
        )
        counts[z] = int(round(total))
    return counts


# --------------------------------------------------------------------------
# geometry builders (Angstrom, central atom at the origin)
# --------------------------------------------------------------------------


def diatomic(a: str, b: str, r: float) -> list[tuple[str, float, float, float]]:
    return [(a, 0.0, 0.0, 0.0), (b, 0.0, 0.0, r)]


def linear_ab2(a: str, b: str, r: float):
    return [(a, 0.0, 0.0, 0.0), (b, 0.0, 0.0, r), (b, 0.0, 0.0, -r)]


def bent_ab2(a: str, b: str, r: float, angle_deg: float):
    half = math.radians(angle_deg) / 2.0
    return [
        (a, 0.0, 0.0, 0.0),
        (b, r * math.sin(half), 0.0, r * math.cos(half)),
        (b, -r * math.sin(half), 0.0, r * math.cos(half)),
    ]


def trigonal_planar_ab3(a: str, b: str, r: float):
    atoms = [(a, 0.0, 0.0, 0.0)]
    for k in range(3):
        phi = math.radians(120.0 * k)
        atoms.append((b, r * math.cos(phi), r * math.sin(phi), 0.0))
    return atoms


def pyramidal_ab3(a: str, b: str, r: float, angle_deg: float):
    """C3v AB3 whose B-A-B angle is ``angle_deg``.

    For unit ligand vectors at polar angle beta and azimuths 0/120/240,
    u1.u2 = cos^2(beta) - sin^2(beta)/2, so cos(theta) = (3 cos^2 beta - 1)/2
    and cos(beta) = sqrt((2 cos theta + 1) / 3).
    """
    cos_theta = math.cos(math.radians(angle_deg))
    arg = (2.0 * cos_theta + 1.0) / 3.0
    if arg < 0.0:
        raise ValueError(f"B-A-B angle {angle_deg} is not realizable in C3v")
    cos_beta = math.sqrt(arg)
    sin_beta = math.sqrt(max(0.0, 1.0 - arg))
    atoms = [(a, 0.0, 0.0, 0.0)]
    for k in range(3):
        phi = math.radians(120.0 * k)
        atoms.append(
            (
                b,
                r * sin_beta * math.cos(phi),
                r * sin_beta * math.sin(phi),
                r * cos_beta,
            )
        )
    return atoms


TETRAHEDRAL_DIRECTIONS = (
    (1.0, 1.0, 1.0),
    (1.0, -1.0, -1.0),
    (-1.0, 1.0, -1.0),
    (-1.0, -1.0, 1.0),
)


def tetrahedral_ab4(a: str, b: str, r: float):
    scale = r / math.sqrt(3.0)
    atoms = [(a, 0.0, 0.0, 0.0)]
    for direction in TETRAHEDRAL_DIRECTIONS:
        atoms.append((b, scale * direction[0], scale * direction[1], scale * direction[2]))
    return atoms


def square_planar_ab4(a: str, b: str, r: float):
    return [
        (a, 0.0, 0.0, 0.0),
        (b, r, 0.0, 0.0),
        (b, -r, 0.0, 0.0),
        (b, 0.0, r, 0.0),
        (b, 0.0, -r, 0.0),
    ]


def trigonal_bipyramidal_ab5(a: str, b: str, r_axial: float, r_equatorial: float):
    atoms = [(a, 0.0, 0.0, 0.0), (b, 0.0, 0.0, r_axial), (b, 0.0, 0.0, -r_axial)]
    for k in range(3):
        phi = math.radians(120.0 * k)
        atoms.append(
            (b, r_equatorial * math.cos(phi), r_equatorial * math.sin(phi), 0.0)
        )
    return atoms


def octahedral_ab6(a: str, b: str, r: float):
    atoms = [(a, 0.0, 0.0, 0.0)]
    for axis in range(3):
        for sign in (1.0, -1.0):
            position = [0.0, 0.0, 0.0]
            position[axis] = sign * r
            atoms.append((b, position[0], position[1], position[2]))
    return atoms


def translate(atoms, dx: float, dy: float, dz: float):
    return [(s, x + dx, y + dy, z + dz) for (s, x, y, z) in atoms]


def rotate_x(atoms, degrees: float):
    angle = math.radians(degrees)
    cos_a, sin_a = math.cos(angle), math.sin(angle)
    return [
        (s, x, cos_a * y - sin_a * z, sin_a * y + cos_a * z) for (s, x, y, z) in atoms
    ]


def rotate_z(atoms, degrees: float):
    angle = math.radians(degrees)
    cos_a, sin_a = math.cos(angle), math.sin(angle)
    return [
        (s, cos_a * x - sin_a * y, sin_a * x + cos_a * y, z) for (s, x, y, z) in atoms
    ]


# --------------------------------------------------------------------------
# Tier A -- one distorted structure per element, Z = 1..86
#
# columns: symbol, species label, builder key, builder arguments, charge,
#          multiplicity, reference-length note
# --------------------------------------------------------------------------

# (Z, species, kind, params, charge, multiplicity, spin rationale)
TIER_A = [
    (1, "H2", "diatomic", ("H", "H", 0.741), 0, 1, "H2 X1Sigma_g+"),
    (2, "HeH+", "diatomic", ("He", "H", 0.774), 1, 1, "HeH+ X1Sigma+ closed shell"),
    (3, "LiH", "diatomic", ("Li", "H", 1.596), 0, 1, "LiH X1Sigma+"),
    (4, "BeH2", "linear2", ("Be", "H", 1.334), 0, 1, "linear D_inf_h closed shell"),
    (5, "BH3", "planar3", ("B", "H", 1.190), 0, 1, "D3h closed shell"),
    (6, "CH4", "tetra", ("C", "H", 1.087), 0, 1, "Td closed shell"),
    (7, "NH3", "pyr3", ("N", "H", 1.012, 106.7), 0, 1, "C3v closed shell"),
    (8, "H2O", "bent", ("O", "H", 0.958, 104.5), 0, 1, "C2v closed shell"),
    (9, "HF", "diatomic", ("F", "H", 0.917), 0, 1, "X1Sigma+"),
    (10, "NeH+", "diatomic", ("Ne", "H", 0.991), 1, 1, "NeH+ X1Sigma+ closed shell"),
    (11, "NaH", "diatomic", ("Na", "H", 1.887), 0, 1, "X1Sigma+"),
    (12, "MgH2", "linear2", ("Mg", "H", 1.703), 0, 1, "linear closed shell"),
    (13, "AlH3", "planar3", ("Al", "H", 1.584), 0, 1, "D3h closed shell"),
    (14, "SiH4", "tetra", ("Si", "H", 1.480), 0, 1, "Td closed shell"),
    (15, "PH3", "pyr3", ("P", "H", 1.420, 93.3), 0, 1, "C3v closed shell"),
    (16, "H2S", "bent", ("S", "H", 1.336, 92.1), 0, 1, "C2v closed shell"),
    (17, "HCl", "diatomic", ("Cl", "H", 1.275), 0, 1, "X1Sigma+"),
    (18, "ArH+", "diatomic", ("Ar", "H", 1.280), 1, 1, "ArH+ X1Sigma+ closed shell"),
    (19, "KH", "diatomic", ("K", "H", 2.244), 0, 1, "X1Sigma+"),
    (20, "CaH2", "linear2", ("Ca", "H", 2.030), 0, 1, "closed shell Ca(II)"),
    (21, "ScCl3", "planar3", ("Sc", "Cl", 2.290), 0, 1, "Sc(III) d0 singlet"),
    (22, "TiCl4", "tetra", ("Ti", "Cl", 2.170), 0, 1, "Ti(IV) d0 singlet"),
    (23, "VCl4", "tetra", ("V", "Cl", 2.138), 0, 2, "V(IV) d1 doublet"),
    (24, "CrCl2", "linear2", ("Cr", "Cl", 2.200), 0, 5, "Cr(II) d4 high spin"),
    (25, "MnCl2", "linear2", ("Mn", "Cl", 2.202), 0, 6, "Mn(II) d5 high spin"),
    (26, "FeCl2", "linear2", ("Fe", "Cl", 2.151), 0, 5, "Fe(II) d6 high spin"),
    (27, "CoCl2", "linear2", ("Co", "Cl", 2.113), 0, 4, "Co(II) d7 high spin"),
    (28, "NiCl2", "linear2", ("Ni", "Cl", 2.076), 0, 3, "Ni(II) d8 high spin"),
    (29, "CuCl2", "linear2", ("Cu", "Cl", 2.050), 0, 2, "Cu(II) d9 doublet"),
    (30, "ZnCl2", "linear2", ("Zn", "Cl", 2.072), 0, 1, "Zn(II) d10 singlet"),
    (31, "GaH3", "planar3", ("Ga", "H", 1.550), 0, 1, "D3h closed shell"),
    (32, "GeH4", "tetra", ("Ge", "H", 1.525), 0, 1, "Td closed shell"),
    (33, "AsH3", "pyr3", ("As", "H", 1.511, 92.1), 0, 1, "C3v closed shell"),
    (34, "H2Se", "bent", ("Se", "H", 1.460, 90.6), 0, 1, "C2v closed shell"),
    (35, "HBr", "diatomic", ("Br", "H", 1.414), 0, 1, "X1Sigma+"),
    (36, "KrF2", "linear2", ("Kr", "F", 1.889), 0, 1, "D_inf_h closed shell"),
    (37, "RbH", "diatomic", ("Rb", "H", 2.367), 0, 1, "X1Sigma+"),
    (38, "SrH2", "linear2", ("Sr", "H", 2.150), 0, 1, "closed shell Sr(II)"),
    (39, "YCl3", "planar3", ("Y", "Cl", 2.430), 0, 1, "Y(III) d0 singlet"),
    (40, "ZrCl4", "tetra", ("Zr", "Cl", 2.320), 0, 1, "Zr(IV) d0 singlet"),
    (41, "NbCl5", "tbp", ("Nb", "Cl", 2.338, 2.241), 0, 1, "Nb(V) d0 singlet"),
    (42, "MoF6", "octa", ("Mo", "F", 1.820), 0, 1, "Mo(VI) d0 singlet"),
    (43, "TcO4-", "tetra", ("Tc", "O", 1.711), -1, 1, "pertechnetate Tc(VII) d0"),
    (44, "RuO4", "tetra", ("Ru", "O", 1.706), 0, 1, "Ru(VIII) d0 singlet"),
    (45, "RhCl3", "planar3", ("Rh", "Cl", 2.230), 0, 1, "Rh(III) d6 low spin"),
    (46, "PdCl4^2-", "sqplanar", ("Pd", "Cl", 2.310), -2, 1, "Pd(II) d8 square planar"),
    (47, "AgCl", "diatomic", ("Ag", "Cl", 2.281), 0, 1, "Ag(I) d10 singlet"),
    (48, "CdCl2", "linear2", ("Cd", "Cl", 2.235), 0, 1, "Cd(II) d10 singlet"),
    (49, "InCl3", "planar3", ("In", "Cl", 2.150), 0, 1, "In(III) closed shell"),
    (50, "SnH4", "tetra", ("Sn", "H", 1.711), 0, 1, "Td closed shell"),
    (51, "SbH3", "pyr3", ("Sb", "H", 1.704, 91.7), 0, 1, "C3v closed shell"),
    (52, "H2Te", "bent", ("Te", "H", 1.658, 90.3), 0, 1, "C2v closed shell"),
    (53, "HI", "diatomic", ("I", "H", 1.609), 0, 1, "X1Sigma+"),
    (54, "XeF2", "linear2", ("Xe", "F", 1.977), 0, 1, "D_inf_h closed shell"),
    (55, "CsH", "diatomic", ("Cs", "H", 2.494), 0, 1, "X1Sigma+"),
    (56, "BaH2", "linear2", ("Ba", "H", 2.232), 0, 1, "closed shell Ba(II)"),
    (57, "LaCl3", "planar3", ("La", "Cl", 2.490), 0, 1, "La(III) f0 singlet"),
    (58, "CeCl3", "planar3", ("Ce", "Cl", 2.470), 0, 2, "Ce(III) f1 high spin"),
    (59, "PrCl3", "planar3", ("Pr", "Cl", 2.460), 0, 3, "Pr(III) f2 high spin"),
    (60, "NdCl3", "planar3", ("Nd", "Cl", 2.450), 0, 4, "Nd(III) f3 high spin"),
    (61, "PmCl3", "planar3", ("Pm", "Cl", 2.440), 0, 5, "Pm(III) f4 high spin"),
    (62, "SmCl3", "planar3", ("Sm", "Cl", 2.430), 0, 6, "Sm(III) f5 high spin"),
    (63, "EuCl3", "planar3", ("Eu", "Cl", 2.420), 0, 7, "Eu(III) f6 high spin"),
    (64, "GdCl3", "planar3", ("Gd", "Cl", 2.410), 0, 8, "Gd(III) f7 high spin"),
    (65, "TbCl3", "planar3", ("Tb", "Cl", 2.400), 0, 7, "Tb(III) f8 high spin"),
    (66, "DyCl3", "planar3", ("Dy", "Cl", 2.390), 0, 6, "Dy(III) f9 high spin"),
    (67, "HoCl3", "planar3", ("Ho", "Cl", 2.380), 0, 5, "Ho(III) f10 high spin"),
    (68, "ErCl3", "planar3", ("Er", "Cl", 2.370), 0, 4, "Er(III) f11 high spin"),
    (69, "TmCl3", "planar3", ("Tm", "Cl", 2.360), 0, 3, "Tm(III) f12 high spin"),
    (70, "YbCl3", "planar3", ("Yb", "Cl", 2.350), 0, 2, "Yb(III) f13 high spin"),
    (71, "LuCl3", "planar3", ("Lu", "Cl", 2.340), 0, 1, "Lu(III) f14 singlet"),
    (72, "HfCl4", "tetra", ("Hf", "Cl", 2.316), 0, 1, "Hf(IV) d0 singlet"),
    (73, "TaCl5", "tbp", ("Ta", "Cl", 2.369, 2.227), 0, 1, "Ta(V) d0 singlet"),
    (74, "WF6", "octa", ("W", "F", 1.833), 0, 1, "W(VI) d0 singlet"),
    (75, "ReO4-", "tetra", ("Re", "O", 1.720), -1, 1, "perrhenate Re(VII) d0"),
    (76, "OsO4", "tetra", ("Os", "O", 1.711), 0, 1, "Os(VIII) d0 singlet"),
    (77, "IrCl3", "planar3", ("Ir", "Cl", 2.230), 0, 1, "Ir(III) d6 low spin"),
    (78, "PtCl4^2-", "sqplanar", ("Pt", "Cl", 2.316), -2, 1, "Pt(II) d8 square planar"),
    (79, "AuCl", "diatomic", ("Au", "Cl", 2.199), 0, 1, "Au(I) d10 singlet"),
    (80, "HgCl2", "linear2", ("Hg", "Cl", 2.252), 0, 1, "Hg(II) d10 singlet"),
    (81, "TlCl", "diatomic", ("Tl", "Cl", 2.485), 0, 1, "Tl(I) X1Sigma+"),
    (82, "PbCl2", "bent", ("Pb", "Cl", 2.440, 98.0), 0, 1, "Pb(II) bent closed shell"),
    (83, "BiH3", "pyr3", ("Bi", "H", 1.776, 90.5), 0, 1, "C3v closed shell"),
    (84, "H2Po", "bent", ("Po", "H", 1.720, 90.0), 0, 1, "C2v closed shell"),
    (85, "HAt", "diatomic", ("At", "H", 1.720), 0, 1, "X1Sigma+"),
    (86, "Rn2", "diatomic", ("Rn", "Rn", 4.200), 0, 1, "closed shell rare-gas pair"),
    # Z = 87..103. The D4 EN-charge ceiling at 86 does NOT gate the production
    # single point (see MAX_ELEMENT above), and every one of these was measured
    # to converge, so the coverage tier runs to the end of the parameter tables.
    # The An(III) trichlorides mirror the Ln(III) series exactly: the f shell is
    # explicit valence here, so the multiplicities run 7, 8, 7, 6, 5, 4, 3, 2, 1
    # across Am..Lr just as Eu..Lu do.
    (87, "FrH", "diatomic", ("Fr", "H", 2.600), 0, 1, "X1Sigma+ closed shell"),
    (88, "RaH2", "linear2", ("Ra", "H", 2.350), 0, 1, "closed shell Ra(II)"),
    (89, "AcCl3", "planar3", ("Ac", "Cl", 2.600), 0, 1, "Ac(III) f0 singlet"),
    (90, "ThCl4", "tetra", ("Th", "Cl", 2.567), 0, 1, "Th(IV) f0 singlet"),
    (91, "PaCl5", "tbp", ("Pa", "Cl", 2.500, 2.420), 0, 1, "Pa(V) f0 singlet"),
    (92, "UF6", "octa", ("U", "F", 1.996), 0, 1, "U(VI) f0 singlet"),
    (93, "NpF6", "octa", ("Np", "F", 1.981), 0, 2, "Np(VI) f1 doublet"),
    (94, "PuF6", "octa", ("Pu", "F", 1.971), 0, 3, "Pu(VI) f2 triplet"),
    (95, "AmCl3", "planar3", ("Am", "Cl", 2.550), 0, 7, "Am(III) f6 high spin"),
    (96, "CmCl3", "planar3", ("Cm", "Cl", 2.540), 0, 8, "Cm(III) f7 high spin"),
    (97, "BkCl3", "planar3", ("Bk", "Cl", 2.530), 0, 7, "Bk(III) f8 high spin"),
    (98, "CfCl3", "planar3", ("Cf", "Cl", 2.520), 0, 6, "Cf(III) f9 high spin"),
    (99, "EsCl3", "planar3", ("Es", "Cl", 2.510), 0, 5, "Es(III) f10 high spin"),
    (100, "FmCl3", "planar3", ("Fm", "Cl", 2.500), 0, 4, "Fm(III) f11 high spin"),
    (101, "MdCl3", "planar3", ("Md", "Cl", 2.490), 0, 3, "Md(III) f12 high spin"),
    (102, "NoCl3", "planar3", ("No", "Cl", 2.480), 0, 2, "No(III) f13 high spin"),
    (103, "LrCl3", "planar3", ("Lr", "Cl", 2.470), 0, 1, "Lr(III) f14 singlet"),
]

# Deterministic distortion cycle, all inside the requested +-10..25 % band.
DISTORTION_CYCLE = (1.18, 0.88, 1.22, 0.85, 1.12, 0.80)

# Elements whose distortion is forced rather than taken from the cycle.
DISTORTION_OVERRIDE = {
    86: 0.80,  # Rn2 is a rare-gas pair: compress it onto the repulsive wall.
}


def build_tier_a_geometry(kind: str, params, scale: float):
    if kind == "diatomic":
        a, b, r = params
        return diatomic(a, b, r * scale)
    if kind == "linear2":
        a, b, r = params
        return linear_ab2(a, b, r * scale)
    if kind == "bent":
        a, b, r, angle = params
        return bent_ab2(a, b, r * scale, angle)
    if kind == "planar3":
        a, b, r = params
        return trigonal_planar_ab3(a, b, r * scale)
    if kind == "pyr3":
        a, b, r, angle = params
        return pyramidal_ab3(a, b, r * scale, angle)
    if kind == "tetra":
        a, b, r = params
        return tetrahedral_ab4(a, b, r * scale)
    if kind == "sqplanar":
        a, b, r = params
        return square_planar_ab4(a, b, r * scale)
    if kind == "tbp":
        a, b, r_ax, r_eq = params
        return trigonal_bipyramidal_ab5(a, b, r_ax * scale, r_eq * scale)
    if kind == "octa":
        a, b, r = params
        return octahedral_ab6(a, b, r * scale)
    raise ValueError(f"unknown Tier A geometry kind {kind!r}")


def tier_a_records():
    records = []
    for index, (z, species, kind, params, charge, mult, spin_note) in enumerate(TIER_A):
        scale = DISTORTION_OVERRIDE.get(z, DISTORTION_CYCLE[index % len(DISTORTION_CYCLE)])
        atoms = build_tier_a_geometry(kind, params, scale)
        percent = (scale - 1.0) * 100.0
        verb = "stretched" if scale > 1.0 else "compressed"
        note = (
            f"{species}; bonds {verb} {abs(percent):.0f}% from a nominal reference; "
            f"{spin_note}"
        )
        records.append(
            {
                "tier": "A",
                "seq": index + 1,
                "label": species,
                "element_focus": SYMBOLS[z],
                "atoms": atoms,
                "charge": charge,
                "multiplicity": mult,
                "note": note,
            }
        )
    return records


# --------------------------------------------------------------------------
# Tier B -- distortions of familiar molecules
# --------------------------------------------------------------------------


def water(r_oh: float, angle_deg: float):
    return bent_ab2("O", "H", r_oh, angle_deg)


def water_one_stretched(r_short: float, r_long: float, angle_deg: float):
    half = math.radians(angle_deg) / 2.0
    return [
        ("O", 0.0, 0.0, 0.0),
        ("H", r_short * math.sin(half), 0.0, r_short * math.cos(half)),
        ("H", -r_long * math.sin(half), 0.0, r_long * math.cos(half)),
    ]


def ammonia(r_nh: float, angle_deg: float):
    return pyramidal_ab3("N", "H", r_nh, angle_deg)


def methane(r_ch: float):
    return tetrahedral_ab4("C", "H", r_ch)


def methane_one_stretched(r_ch: float, r_long: float):
    atoms = tetrahedral_ab4("C", "H", r_ch)
    symbol, x, y, z = atoms[1]
    norm = math.sqrt(x * x + y * y + z * z)
    atoms[1] = (symbol, x / norm * r_long, y / norm * r_long, z / norm * r_long)
    return atoms


def methane_squashed(r_ch: float, angle_deg: float):
    """C2v CH4: two H in the xz plane at +-angle/2, two in the yz plane."""
    half = math.radians(angle_deg) / 2.0
    other = math.radians(180.0 - angle_deg) / 2.0
    return [
        ("C", 0.0, 0.0, 0.0),
        ("H", r_ch * math.sin(half), 0.0, r_ch * math.cos(half)),
        ("H", -r_ch * math.sin(half), 0.0, r_ch * math.cos(half)),
        ("H", 0.0, r_ch * math.sin(other), -r_ch * math.cos(other)),
        ("H", 0.0, -r_ch * math.sin(other), -r_ch * math.cos(other)),
    ]


def ethane(r_cc: float, r_ch: float, hcc_deg: float, dihedral_deg: float):
    alpha = math.radians(hcc_deg)
    atoms = [("C", 0.0, 0.0, -r_cc / 2.0), ("C", 0.0, 0.0, r_cc / 2.0)]
    for k in range(3):
        phi = math.radians(120.0 * k)
        atoms.append(
            (
                "H",
                r_ch * math.sin(alpha) * math.cos(phi),
                r_ch * math.sin(alpha) * math.sin(phi),
                -r_cc / 2.0 + r_ch * math.cos(alpha),
            )
        )
    for k in range(3):
        phi = math.radians(120.0 * k + dihedral_deg)
        atoms.append(
            (
                "H",
                r_ch * math.sin(alpha) * math.cos(phi),
                r_ch * math.sin(alpha) * math.sin(phi),
                r_cc / 2.0 - r_ch * math.cos(alpha),
            )
        )
    return atoms


def ethene(r_cc: float, r_ch: float, hcc_deg: float, twist_deg: float):
    beta = math.radians(hcc_deg)
    left = [("C", -r_cc / 2.0, 0.0, 0.0)]
    right = [("C", r_cc / 2.0, 0.0, 0.0)]
    for sign in (1.0, -1.0):
        left.append(
            (
                "H",
                -r_cc / 2.0 + r_ch * math.cos(beta),
                sign * r_ch * math.sin(beta),
                0.0,
            )
        )
        right.append(
            (
                "H",
                r_cc / 2.0 - r_ch * math.cos(beta),
                sign * r_ch * math.sin(beta),
                0.0,
            )
        )
    # rotate the right CH2 about the C=C axis (x)
    rotated = rotate_x(right, twist_deg)
    return left + rotated


def ethyne(r_cc: float, r_ch: float, bend_deg: float):
    """Linear HCCH along z; ``bend_deg`` swings both C-H bonds trans."""
    atoms = [("C", 0.0, 0.0, -r_cc / 2.0), ("C", 0.0, 0.0, r_cc / 2.0)]
    tilt = math.radians(180.0 - bend_deg)
    atoms.append(
        ("H", r_ch * math.sin(tilt), 0.0, -r_cc / 2.0 - r_ch * math.cos(tilt))
    )
    atoms.append(
        ("H", -r_ch * math.sin(tilt), 0.0, r_cc / 2.0 + r_ch * math.cos(tilt))
    )
    return atoms


def benzene(r_cc: float, r_ch: float, pucker: float = 0.0):
    """Regular hexagon of side ``r_cc`` (circumradius == side).

    ``pucker`` displaces alternating carbons by +-pucker along z (a chair-like
    ring distortion); the hydrogens follow their carbon.
    """
    atoms = []
    for k in range(6):
        phi = math.radians(60.0 * k)
        dz = pucker if k % 2 == 0 else -pucker
        atoms.append(("C", r_cc * math.cos(phi), r_cc * math.sin(phi), dz))
    for k in range(6):
        phi = math.radians(60.0 * k)
        dz = pucker if k % 2 == 0 else -pucker
        radius = r_cc + r_ch
        atoms.append(("H", radius * math.cos(phi), radius * math.sin(phi), dz))
    return atoms


def benzene_one_ch_stretched(r_cc: float, r_ch: float, r_long: float):
    atoms = benzene(r_cc, r_ch)
    radius = r_cc + r_long
    atoms[6] = ("H", radius, 0.0, 0.0)
    return atoms


def formaldehyde(r_co: float, r_ch: float, hco_deg: float, oop_deg: float):
    beta = math.radians(hco_deg)
    gamma = math.radians(oop_deg)
    return [
        ("C", 0.0, 0.0, 0.0),
        ("O", 0.0, r_co * math.sin(gamma), r_co * math.cos(gamma)),
        ("H", r_ch * math.sin(beta), 0.0, r_ch * math.cos(beta)),
        ("H", -r_ch * math.sin(beta), 0.0, r_ch * math.cos(beta)),
    ]


def carbon_dioxide(r1: float, r2: float, angle_deg: float):
    half = math.radians(angle_deg) / 2.0
    return [
        ("C", 0.0, 0.0, 0.0),
        ("O", r1 * math.sin(half), 0.0, r1 * math.cos(half)),
        ("O", -r2 * math.sin(half), 0.0, r2 * math.cos(half)),
    ]


def hydrogen_cyanide(r_ch: float, r_cn: float, angle_deg: float):
    """H-C-N with an H-C-N angle of ``angle_deg`` (180 = linear)."""
    theta = math.radians(180.0 - angle_deg)
    return [
        ("C", 0.0, 0.0, 0.0),
        ("N", 0.0, 0.0, r_cn),
        ("H", r_ch * math.sin(theta), 0.0, -r_ch * math.cos(theta)),
    ]


def methanol(r_co: float, r_ch: float, r_oh: float, coh_deg: float, dihedral_deg: float):
    atoms = [("C", 0.0, 0.0, 0.0), ("O", 0.0, 0.0, r_co)]
    alpha = math.radians(110.0)
    for k in range(3):
        phi = math.radians(120.0 * k + 60.0)
        atoms.append(
            (
                "H",
                r_ch * math.sin(alpha) * math.cos(phi),
                r_ch * math.sin(alpha) * math.sin(phi),
                r_ch * math.cos(alpha),
            )
        )
    theta = math.radians(180.0 - coh_deg)
    tau = math.radians(dihedral_deg)
    atoms.append(
        (
            "H",
            r_oh * math.sin(theta) * math.cos(tau),
            r_oh * math.sin(theta) * math.sin(tau),
            r_co + r_oh * math.cos(theta),
        )
    )
    return atoms


def hydrogen_peroxide(r_oo: float, r_oh: float, ooh_deg: float, dihedral_deg: float):
    theta = math.radians(ooh_deg)
    tau = math.radians(dihedral_deg)
    return [
        ("O", 0.0, 0.0, 0.0),
        ("O", 0.0, 0.0, r_oo),
        ("H", r_oh * math.sin(theta), 0.0, r_oh * math.cos(theta)),
        (
            "H",
            r_oh * math.sin(theta) * math.cos(tau),
            r_oh * math.sin(theta) * math.sin(tau),
            r_oo - r_oh * math.cos(theta),
        ),
    ]


def methyl_fluoride(r_cf: float, r_ch: float, hcf_deg: float):
    atoms = [("C", 0.0, 0.0, 0.0), ("F", 0.0, 0.0, r_cf)]
    alpha = math.radians(hcf_deg)
    for k in range(3):
        phi = math.radians(120.0 * k)
        atoms.append(
            (
                "H",
                r_ch * math.sin(alpha) * math.cos(phi),
                r_ch * math.sin(alpha) * math.sin(phi),
                r_ch * math.cos(alpha),
            )
        )
    return atoms


def sulfur_dioxide(r_so: float, angle_deg: float):
    return bent_ab2("S", "O", r_so, angle_deg)


def cyclopropane(r_cc: float, r_ch: float):
    radius = r_cc / math.sqrt(3.0)
    atoms = []
    for k in range(3):
        phi = math.radians(120.0 * k)
        atoms.append(("C", radius * math.cos(phi), radius * math.sin(phi), 0.0))
    for k in range(3):
        phi = math.radians(120.0 * k)
        out = radius + r_ch * 0.5
        for sign in (1.0, -1.0):
            atoms.append(
                (
                    "H",
                    out * math.cos(phi),
                    out * math.sin(phi),
                    sign * r_ch * math.sqrt(3.0) / 2.0,
                )
            )
    return atoms


def dinitrogen(r: float):
    return diatomic("N", "N", r)


def tier_b_records():
    entries = [
        ("H2O_r085", "O", water(0.958 * 0.85, 104.5), 0, 1,
         "water; both O-H compressed 15%"),
        ("H2O_r125", "O", water(0.958 * 1.25, 104.5), 0, 1,
         "water; both O-H stretched 25%"),
        ("H2O_a080", "O", water(0.958, 80.0), 0, 1,
         "water; H-O-H bent to 80 deg"),
        ("H2O_a140", "O", water(0.958, 140.0), 0, 1,
         "water; H-O-H opened to 140 deg"),
        ("H2O_dissoc", "O", water_one_stretched(0.958, 2.80, 104.5), 0, 1,
         "water; one O-H at 2.8 A approaching dissociation (restricted)"),
        ("NH3_r085", "N", ammonia(1.012 * 0.85, 106.7), 0, 1,
         "ammonia; N-H compressed 15%"),
        ("NH3_r120", "N", ammonia(1.012 * 1.20, 106.7), 0, 1,
         "ammonia; N-H stretched 20%"),
        ("NH3_planar", "N", ammonia(1.012, 119.99), 0, 1,
         "ammonia; planar D3h inversion saddle"),
        ("NH3_dissoc", "N", ammonia(1.012 * 2.4, 106.7), 0, 1,
         "ammonia; all N-H at 2.4 x r_e (restricted)"),
        ("CH4_r088", "C", methane(1.087 * 0.88), 0, 1,
         "methane; C-H compressed 12%"),
        ("CH4_r120", "C", methane(1.087 * 1.20), 0, 1,
         "methane; C-H stretched 20%"),
        ("CH4_one_long", "C", methane_one_stretched(1.087, 2.20), 0, 1,
         "methane; one C-H at 2.2 A (restricted homolysis path)"),
        ("CH4_c2v", "C", methane_squashed(1.087, 80.0), 0, 1,
         "methane; C2v squash to H-C-H 80 deg"),
        ("C2H6_cc090", "C", ethane(1.535 * 0.90, 1.094, 111.2, 60.0), 0, 1,
         "ethane; C-C compressed 10% staggered"),
        ("C2H6_cc125", "C", ethane(1.535 * 1.25, 1.094, 111.2, 60.0), 0, 1,
         "ethane; C-C stretched 25% staggered"),
        ("C2H6_eclipsed", "C", ethane(1.535, 1.094, 111.2, 0.0), 0, 1,
         "ethane; eclipsed torsional maximum"),
        ("C2H6_dissoc", "C", ethane(2.90, 1.094, 111.2, 60.0), 0, 1,
         "ethane; C-C at 2.9 A approaching dissociation (restricted)"),
        ("C2H4_cc090", "C", ethene(1.339 * 0.90, 1.086, 121.3, 0.0), 0, 1,
         "ethene; C=C compressed 10%"),
        ("C2H4_cc120", "C", ethene(1.339 * 1.20, 1.086, 121.3, 0.0), 0, 1,
         "ethene; C=C stretched 20%"),
        ("C2H4_twist90", "C", ethene(1.339, 1.086, 121.3, 90.0), 0, 1,
         "ethene; 90 deg twist about C=C (restricted; biradicaloid)"),
        ("C2H2_cc120", "C", ethyne(1.203 * 1.20, 1.061, 180.0), 0, 1,
         "ethyne; C-C stretched 20%"),
        ("C2H2_bent150", "C", ethyne(1.203, 1.061, 150.0), 0, 1,
         "ethyne; trans-bent to 150 deg"),
        ("C6H6_r095", "C", benzene(1.397 * 0.95, 1.084), 0, 1,
         "benzene; ring contracted 5% uniformly"),
        ("C6H6_r110", "C", benzene(1.397 * 1.10, 1.084), 0, 1,
         "benzene; ring expanded 10% uniformly"),
        ("C6H6_chair", "C", benzene(1.397, 1.084, pucker=0.35), 0, 1,
         "benzene; chair pucker +-0.35 A out of plane"),
        ("C6H6_ch_long", "C", benzene_one_ch_stretched(1.397, 1.084, 2.10), 0, 1,
         "benzene; one C-H at 2.1 A (restricted)"),
        ("HCHO_co120", "O", formaldehyde(1.208 * 1.20, 1.116, 121.9, 0.0), 0, 1,
         "formaldehyde; C=O stretched 20%"),
        ("HCHO_pyr30", "O", formaldehyde(1.208, 1.116, 121.9, 30.0), 0, 1,
         "formaldehyde; C=O pyramidalized 30 deg out of the HCH plane"),
        ("CO2_sym115", "C", carbon_dioxide(1.162 * 1.15, 1.162 * 1.15, 180.0), 0, 1,
         "carbon dioxide; symmetric stretch +15%"),
        ("CO2_asym", "C", carbon_dioxide(1.05, 1.35, 180.0), 0, 1,
         "carbon dioxide; asymmetric stretch 1.05/1.35 A"),
        ("CO2_bent150", "C", carbon_dioxide(1.162, 1.162, 150.0), 0, 1,
         "carbon dioxide; bent to 150 deg"),
        ("N2_r125", "N", dinitrogen(1.098 * 1.25), 0, 1,
         "dinitrogen; stretched 25% (restricted)"),
        ("HCN_r115", "N", hydrogen_cyanide(1.065 * 1.15, 1.153 * 1.15, 180.0), 0, 1,
         "hydrogen cyanide; both bonds stretched 15%"),
        ("HCN_bent140", "N", hydrogen_cyanide(1.065, 1.153, 140.0), 0, 1,
         "hydrogen cyanide; H-C-N bent to 140 deg"),
        ("CH3OH_co130", "O", methanol(1.427 * 1.30, 1.094, 0.956, 108.5, 180.0), 0, 1,
         "methanol; C-O stretched 30%"),
        ("H2O2_cis", "O", hydrogen_peroxide(1.452, 0.965, 99.9, 0.0), 0, 1,
         "hydrogen peroxide; cis (0 deg) torsional maximum"),
        ("H2O2_trans", "O", hydrogen_peroxide(1.452, 0.965, 99.9, 180.0), 0, 1,
         "hydrogen peroxide; trans (180 deg) torsional saddle"),
        ("CH3F_cf125", "F", methyl_fluoride(1.383 * 1.25, 1.095, 108.7), 0, 1,
         "methyl fluoride; C-F stretched 25%"),
        ("SO2_a100", "S", sulfur_dioxide(1.431, 100.0), 0, 1,
         "sulfur dioxide; O-S-O closed to 100 deg"),
        ("C3H6_r110", "C", cyclopropane(1.510 * 1.10, 1.089), 0, 1,
         "cyclopropane; ring bonds stretched 10%"),
    ]
    records = []
    for index, (label, focus, atoms, charge, mult, note) in enumerate(entries):
        records.append(
            {
                "tier": "B",
                "seq": index + 1,
                "label": label,
                "element_focus": focus,
                "atoms": atoms,
                "charge": charge,
                "multiplicity": mult,
                "note": note,
            }
        )
    return records


# --------------------------------------------------------------------------
# Tier C -- charged and open-shell
# --------------------------------------------------------------------------


def hydronium(r_oh: float, angle_deg: float):
    return pyramidal_ab3("O", "H", r_oh, angle_deg)


def ammonium(r_nh: float):
    return tetrahedral_ab4("N", "H", r_nh)


def planar_xh3(center: str, r: float):
    return trigonal_planar_ab3(center, "H", r)


def nitrogen_dioxide(r_no: float, angle_deg: float):
    return bent_ab2("N", "O", r_no, angle_deg)


def formate(r_co: float, r_ch: float, oco_deg: float):
    half = math.radians(oco_deg) / 2.0
    return [
        ("C", 0.0, 0.0, 0.0),
        ("O", r_co * math.sin(half), 0.0, r_co * math.cos(half)),
        ("O", -r_co * math.sin(half), 0.0, r_co * math.cos(half)),
        ("H", 0.0, 0.0, -r_ch),
    ]


def tier_c_records():
    entries = [
        ("H3O+", "O", hydronium(0.976 * 1.15, 111.3), 1, 1,
         "hydronium cation; O-H stretched 15%"),
        ("OH-", "O", diatomic("O", "H", 0.964 * 1.20), -1, 1,
         "hydroxide anion; stretched 20%"),
        ("NH4+", "N", ammonium(1.021 * 0.88), 1, 1,
         "ammonium cation; N-H compressed 12%"),
        ("CH3+", "C", planar_xh3("C", 1.087 * 1.15), 1, 1,
         "methyl cation; planar D3h; C-H stretched 15%"),
        ("CH3_radical", "C", planar_xh3("C", 1.079 * 1.15), 0, 2,
         "methyl radical; planar D3h doublet; C-H stretched 15%"),
        ("CH2_triplet", "C", bent_ab2("C", "H", 1.075, 133.9), 0, 3,
         "methylene X3B1 triplet at its bent equilibrium angle"),
        ("OH_radical", "O", diatomic("O", "H", 0.970 * 1.20), 0, 2,
         "hydroxyl radical X2Pi; stretched 20%"),
        ("NO_radical", "N", diatomic("N", "O", 1.151 * 1.15), 0, 2,
         "nitric oxide X2Pi; stretched 15%"),
        ("O2_triplet", "O", diatomic("O", "O", 1.208 * 1.20), 0, 3,
         "dioxygen X3Sigma_g-; stretched 20%"),
        ("NO2_radical", "N", nitrogen_dioxide(1.193, 120.0), 0, 2,
         "nitrogen dioxide X2A1; O-N-O opened to 120 deg"),
        ("CN-", "C", diatomic("C", "N", 1.177 * 1.15), -1, 1,
         "cyanide anion; stretched 15%"),
        ("HCOO-", "C", formate(1.254 * 1.12, 1.11, 130.0), -1, 1,
         "formate anion; C-O stretched 12%; O-C-O opened to 130 deg"),
        ("C2H4+", "C", ethene(1.400, 1.086, 121.3, 30.0), 1, 2,
         "ethene radical cation; 30 deg twist; C-C at 1.40 A"),
        ("C6H6+", "C", benzene(1.397 * 1.03, 1.084), 1, 2,
         "benzene radical cation; ring expanded 3%"),
    ]
    records = []
    for index, (label, focus, atoms, charge, mult, note) in enumerate(entries):
        records.append(
            {
                "tier": "C",
                "seq": index + 1,
                "label": label,
                "element_focus": focus,
                "atoms": atoms,
                "charge": charge,
                "multiplicity": mult,
                "note": note,
            }
        )
    return records


# --------------------------------------------------------------------------
# Tier D -- intermolecular
# --------------------------------------------------------------------------


def water_dimer(r_oo: float):
    """Cs-like dimer with a near-linear O-H...O bridge along +x.

    Only ``r_oo`` varies across the scan; the two monomers are rigid.
    """
    r_oh, angle = 0.958, 104.5
    acceptor = [("O", 0.0, 0.0, 0.0)]
    half = math.radians(angle) / 2.0
    for sign in (1.0, -1.0):
        acceptor.append(
            ("H", -r_oh * math.cos(half), 0.0, sign * r_oh * math.sin(half))
        )
    donor = [("O", r_oo, 0.0, 0.0), ("H", r_oo - r_oh, 0.0, 0.0)]
    # The second donor hydrogen sits at 104.5 deg from the bridging O-H, which
    # points along -x: the unit vector at that angle from (-1, 0, 0) is
    # (cos 75.5, sin 75.5, 0), so it moves AWAY from the acceptor in +x.
    theta = math.radians(180.0 - angle)
    donor.append(
        ("H", r_oo + r_oh * math.cos(theta), r_oh * math.sin(theta), 0.0)
    )
    return acceptor + donor


def benzene_stack(separation: float, offset: float):
    lower = benzene(1.397, 1.084)
    upper = translate(rotate_z(benzene(1.397, 1.084), 30.0), offset, 0.0, separation)
    return lower + upper


def benzene_t_shaped(separation: float):
    lower = benzene(1.397, 1.084)
    upper = translate(rotate_x(benzene(1.397, 1.084), 90.0), 0.0, 0.0, separation)
    return lower + upper


def methane_dimer(separation: float):
    lower = tetrahedral_ab4("C", "H", 1.087)
    upper = translate(rotate_z(tetrahedral_ab4("C", "H", 1.087), 60.0), 0.0, 0.0, separation)
    return lower + upper


def halogen_bond(r_nbr: float):
    """H3N...Br-Br with the N lone pair pointing at the sigma hole."""
    ammonia_atoms = pyramidal_ab3("N", "H", 1.012, 106.7)
    # the C3 axis points +z toward the ligands, so the lone pair is -z:
    # flip so that the lone pair faces +z.
    flipped = [(s, x, y, -z) for (s, x, y, z) in ammonia_atoms]
    return flipped + [("Br", 0.0, 0.0, r_nbr), ("Br", 0.0, 0.0, r_nbr + 2.281)]


def water_benzene(separation: float):
    ring = benzene(1.397, 1.084)
    r_oh, angle = 0.958, 104.5
    half = math.radians(angle) / 2.0
    guest = [("O", 0.0, 0.0, separation)]
    for sign in (1.0, -1.0):
        guest.append(
            (
                "H",
                sign * r_oh * math.sin(half),
                0.0,
                separation - r_oh * math.cos(half),
            )
        )
    return ring + guest


def rare_gas_pair(symbol: str, r: float):
    return diatomic(symbol, symbol, r)


def tier_d_records():
    entries = [
        ("H2O_dimer_R250", "O", water_dimer(2.50), 0, 1,
         "water dimer; O...O 2.50 A well inside the minimum"),
        ("H2O_dimer_R291", "O", water_dimer(2.91), 0, 1,
         "water dimer; O...O 2.91 A near the equilibrium bridge"),
        ("H2O_dimer_R360", "O", water_dimer(3.60), 0, 1,
         "water dimer; O...O 3.60 A"),
        ("H2O_dimer_R500", "O", water_dimer(5.00), 0, 1,
         "water dimer; O...O 5.00 A far tail"),
        ("Kr2_R340", "Kr", rare_gas_pair("Kr", 3.40), 0, 1,
         "krypton pair; 3.40 A on the repulsive wall"),
        ("Kr2_R401", "Kr", rare_gas_pair("Kr", 4.01), 0, 1,
         "krypton pair; 4.01 A near the vdW minimum"),
        ("C6H6_stack_R300", "C", benzene_stack(3.00, 0.0), 0, 1,
         "benzene sandwich dimer; 3.00 A interplanar"),
        ("C6H6_stack_R380", "C", benzene_stack(3.80, 1.60), 0, 1,
         "benzene parallel-displaced dimer; 3.80 A / 1.60 A offset"),
        ("C6H6_tshape_R490", "C", benzene_t_shaped(4.90), 0, 1,
         "benzene T-shaped dimer; 4.90 A centroid separation"),
        ("CH4_dimer_R360", "C", methane_dimer(3.60), 0, 1,
         "methane dimer; C...C 3.60 A"),
        ("NH3_Br2_R270", "Br", halogen_bond(2.70), 0, 1,
         "halogen bond H3N...Br-Br; N...Br 2.70 A compressed"),
        ("NH3_Br2_R340", "Br", halogen_bond(3.40), 0, 1,
         "halogen bond H3N...Br-Br; N...Br 3.40 A"),
        ("H2O_C6H6_R320", "C", water_benzene(3.20), 0, 1,
         "water on benzene; O 3.20 A above the ring centroid"),
    ]
    records = []
    for index, (label, focus, atoms, charge, mult, note) in enumerate(entries):
        records.append(
            {
                "tier": "D",
                "seq": index + 1,
                "label": label,
                "element_focus": focus,
                "atoms": atoms,
                "charge": charge,
                "multiplicity": mult,
                "note": note,
            }
        )
    return records


# --------------------------------------------------------------------------
# emit
# --------------------------------------------------------------------------

HILL_HEAD = ("C", "H")


def hill_formula(atoms) -> str:
    counts: dict[str, int] = {}
    for symbol, _x, _y, _z in atoms:
        counts[symbol] = counts.get(symbol, 0) + 1
    ordered = []
    if "C" in counts:
        for head in HILL_HEAD:
            if head in counts:
                ordered.append(head)
        rest = sorted(s for s in counts if s not in HILL_HEAD)
    else:
        rest = sorted(counts)
    ordered.extend(rest)
    parts = []
    for symbol in ordered:
        count = counts[symbol]
        parts.append(symbol if count == 1 else f"{symbol}{count}")
    return "".join(parts)


def sanitize(label: str) -> str:
    """Make a label safe as a file-name stem: '+' -> '_p', '-' -> '_m'."""
    out = []
    for ch in label:
        if ch == "+":
            out.append("_p")
        elif ch == "-":
            out.append("_m")
        elif ch.isalnum() or ch == "_":
            out.append(ch)
        else:
            out.append("_")
    return "".join(out)


def min_pair_distance(atoms) -> float:
    smallest = float("inf")
    for i in range(len(atoms)):
        for j in range(i + 1, len(atoms)):
            dx = atoms[i][1] - atoms[j][1]
            dy = atoms[i][2] - atoms[j][2]
            dz = atoms[i][3] - atoms[j][3]
            smallest = min(smallest, math.sqrt(dx * dx + dy * dy + dz * dz))
    return smallest


CSV_COLUMNS = (
    "id",
    "file",
    "formula",
    "charge",
    "multiplicity",
    "tier",
    "element_focus",
    "note",
    "gxtb_rs_energy_eh",
    "gxtb_rs_converged",
    "gxtb_rs_error",
    "reference_energy_eh",
    "reference_program",
    "reference_version",
    "reference_command",
    "reference_date",
)

CSV_PROVENANCE = (
    "# gxtb-rs v0.4.0 energy-oracle benchmark manifest.",
    "# Generated by validation/oracle/scripts/make_oracle_structures.py -- edit the script, not this file,",
    "# except for the four reference_* columns, which are filled by hand from an oracle run.",
    "#",
    "# The reference_* columns hold NUMERICAL REFERENCE OUTPUTS (total energies in Hartree)",
    "# produced by an independent program, recorded here solely to verify that this",
    "# independent Rust implementation reproduces the method. Storing computed numbers",
    "# for verification is not redistribution of that program: no source, no parameter",
    "# file and no binary from it is vendored into this repository, and the numbers are",
    "# useless as a substitute for it. See validation/oracle/README.md.",
    "#",
    "# Every row must record where its number came from: reference_program,",
    "# reference_version, reference_command and reference_date are mandatory whenever",
    "# reference_energy_eh is non-empty. A bare number with no provenance is not an",
    "# oracle value; it is an assertion.",
    "#",
    "# Energies are TOTAL energies in Hartree. Geometries are Angstrom.",
    "# Lines beginning with '#' are comments and are skipped by every reader.",
)


def csv_escape(value: str) -> str:
    text = str(value)
    if any(ch in text for ch in ',"\n'):
        return '"' + text.replace('"', '""') + '"'
    return text


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        default=str(Path(__file__).resolve().parents[3]),
        help="repository root (default: three levels above this script)",
    )
    args = parser.parse_args()
    root = Path(args.root).resolve()

    valence = load_valence_electrons(root)
    if not valence:
        raise SystemExit(f"no ps_reference_occ table under {root}/data/parameters")

    out_dir = root / "validation" / "oracle"
    structures = out_dir / "structures"
    structures.mkdir(parents=True, exist_ok=True)
    for stale in structures.glob("*.xyz"):
        stale.unlink()

    records = tier_a_records() + tier_b_records() + tier_c_records() + tier_d_records()

    rows = []
    seen_ids = set()
    for record in records:
        atoms = record["atoms"]
        charge = record["charge"]
        multiplicity = record["multiplicity"]

        electrons = sum(valence[Z_OF[symbol]] for symbol, _x, _y, _z in atoms) - charge
        if electrons < 0:
            raise SystemExit(f"{record['label']}: negative electron count {electrons}")
        unpaired = multiplicity - 1
        if unpaired > electrons or (electrons - unpaired) % 2 != 0:
            raise SystemExit(
                f"{record['label']}: multiplicity {multiplicity} is impossible for "
                f"{electrons} g-xTB valence electrons (charge {charge}); "
                "the crate would refuse this with InvalidInput"
            )
        for symbol, _x, _y, _z in atoms:
            z = Z_OF[symbol]
            if z > MAX_ELEMENT:
                raise SystemExit(
                    f"{record['label']}: Z={z} is above MAX_ELEMENT={MAX_ELEMENT}, "
                    "where the q-vSZP and per-shell parameter tables stop"
                )
        closest = min_pair_distance(atoms)
        if closest < 0.35:
            raise SystemExit(
                f"{record['label']}: closest atom pair is {closest:.3f} A -- "
                "the geometry builder produced overlapping atoms"
            )
        if "," in record["note"]:
            raise SystemExit(f"{record['label']}: note may not contain a comma")

        identifier = f"{record['tier']}{record['seq']:03d}_{sanitize(record['label'])}"
        if identifier in seen_ids:
            raise SystemExit(f"duplicate structure id {identifier}")
        seen_ids.add(identifier)

        formula = hill_formula(atoms)
        filename = f"{identifier}.xyz"
        lines = [
            str(len(atoms)),
            f"charge={charge} multiplicity={multiplicity} unit=angstrom "
            f"id={identifier} tier={record['tier']} formula={formula}",
        ]
        for symbol, x, y, z in atoms:
            lines.append(f"{symbol:<3s} {x:18.10f} {y:18.10f} {z:18.10f}")
        (structures / filename).write_text("\n".join(lines) + "\n", encoding="utf-8")

        rows.append(
            {
                "id": identifier,
                "file": f"structures/{filename}",
                "formula": formula,
                "charge": str(charge),
                "multiplicity": str(multiplicity),
                "tier": record["tier"],
                "element_focus": record["element_focus"],
                "note": record["note"],
                "gxtb_rs_energy_eh": "",
                "gxtb_rs_converged": "",
                "gxtb_rs_error": "",
                "reference_energy_eh": "",
                "reference_program": "",
                "reference_version": "",
                "reference_command": "",
                "reference_date": "",
            }
        )

    csv_path = out_dir / "energies.csv"
    preserved: dict[str, dict[str, str]] = {}
    if csv_path.exists():
        preserved = read_existing(csv_path)

    keep = (
        "gxtb_rs_energy_eh",
        "gxtb_rs_converged",
        "gxtb_rs_error",
        "reference_energy_eh",
        "reference_program",
        "reference_version",
        "reference_command",
        "reference_date",
    )
    for row in rows:
        old = preserved.get(row["id"])
        if not old:
            continue
        for column in keep:
            if old.get(column):
                row[column] = old[column]

    out_lines = list(CSV_PROVENANCE)
    out_lines.append(",".join(CSV_COLUMNS))
    for row in rows:
        out_lines.append(",".join(csv_escape(row[column]) for column in CSV_COLUMNS))
    csv_path.write_text("\n".join(out_lines) + "\n", encoding="utf-8")

    per_tier: dict[str, int] = {}
    for row in rows:
        per_tier[row["tier"]] = per_tier.get(row["tier"], 0) + 1
    print(f"wrote {len(rows)} structures to {structures}")
    for tier in sorted(per_tier):
        print(f"  tier {tier}: {per_tier[tier]}")
    print(f"wrote manifest {csv_path}")
    return 0


def read_existing(path: Path) -> dict[str, dict[str, str]]:
    """Minimal RFC4180 reader for the manifest, so a regeneration keeps any
    energies and reference values already filled in."""
    text = path.read_text(encoding="utf-8")
    rows: dict[str, dict[str, str]] = {}
    header: list[str] | None = None
    for line in text.splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        fields = split_csv_line(line)
        if header is None:
            header = fields
            continue
        record = dict(zip(header, fields))
        if "id" in record:
            rows[record["id"]] = record
    return rows


def split_csv_line(line: str) -> list[str]:
    fields: list[str] = []
    current: list[str] = []
    quoted = False
    index = 0
    while index < len(line):
        ch = line[index]
        if quoted:
            if ch == '"':
                if index + 1 < len(line) and line[index + 1] == '"':
                    current.append('"')
                    index += 1
                else:
                    quoted = False
            else:
                current.append(ch)
        elif ch == '"':
            quoted = True
        elif ch == ",":
            fields.append("".join(current))
            current = []
        else:
            current.append(ch)
        index += 1
    fields.append("".join(current))
    return fields


if __name__ == "__main__":
    raise SystemExit(main())
