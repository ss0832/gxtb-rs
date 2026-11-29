#!/usr/bin/env python3
# This file is part of gxtb-rs.
"""The official-g-xTB oracle set of v0.4.2: 60 drug molecules, 60 organometallic
complexes and 40 non-covalent complexes, with the official program's energies
(per term), gradients, charges, dipoles and optimized geometries as JSON.

Steps (each writes under validation/oracle/official-v2.0.1/):

  fetch    PubChem 3D conformers (SDF) of the drug molecules and of the
           monomers the non-covalent complexes are assembled from. The raw SDF
           is kept next to the XYZ with the CID it resolved to.
  build    input geometries: drugs as deposited; organometallic complexes from
           idealized coordination templates (PubChem has no 3D conformers for
           metal complexes: its conformer generator's force field covers no
           metals); non-covalent complexes by placing PubChem monomers.
  run      the official binary (xtb 6.7.1 --gxtb, g-xTB v2.0.1 preliminary):
           a single point with gradient at the input geometry, a geometry
           optimization, and a single point with gradient at the optimized
           geometry. One JSON record per system.
  compare  gxtb-rs (release CLI, tight SCF) at both geometries against the
           records, per energy term.

The official program prints four energy terms: the core increment, the
(non-self-consistent) dispersion energy, the electronic energy (everything
else, SCF-dependent) and the total. gxtb-rs prints finer terms; its
`increment` and `dispersion` are the first two and the electronic energy is
total - increment - dispersion.

Usage (WSL, the miniconda python with numpy):
  python oracle160.py fetch|build|run|compare [--only ID ...] [--jobs N]
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "validation" / "oracle" / "official-v2.0.1"
XTB = Path(os.environ.get("GXTB_OFFICIAL", "~/gxtb-official/xtb-6.7.1/bin/xtb")).expanduser()
WORK = Path(os.environ.get("GXTB_ORACLE_WORK", "~/gxtb-oracle/work")).expanduser()
GXTB_RS = Path(os.environ.get("GXTB_RS_BIN", "~/gxtb-verify/target/release/gxtb-rs")).expanduser()
BOHR = 0.529177210903  # Angstrom
PUBCHEM = "https://pubchem.ncbi.nlm.nih.gov/rest/pug"

Z = {s: i for i, s in enumerate(
    "X H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge "
    "As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm "
    "Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi".split())}

# --------------------------------------------------------------------------
# the three sets
# --------------------------------------------------------------------------

DRUGS = [
    "aspirin", "acetaminophen", "ibuprofen", "naproxen", "caffeine", "nicotine",
    "diclofenac", "metformin", "albuterol", "lidocaine", "procaine", "benzocaine",
    "diazepam", "lorazepam", "fluoxetine", "sertraline", "citalopram", "venlafaxine",
    "carbamazepine", "phenytoin", "valproic acid", "levetiracetam", "gabapentin",
    "pregabalin", "atenolol", "propranolol", "metoprolol", "amlodipine", "nifedipine",
    "captopril", "enalapril", "losartan", "hydrochlorothiazide", "furosemide",
    "warfarin", "clopidogrel", "omeprazole", "ranitidine", "cimetidine", "loratadine",
    "cetirizine", "diphenhydramine", "ondansetron", "metoclopramide", "sildenafil",
    "tamoxifen", "imatinib", "ciprofloxacin", "sulfamethoxazole", "trimethoprim",
    "isoniazid", "fluconazole", "acyclovir", "zidovudine", "oseltamivir",
    "prednisolone", "testosterone", "estradiol", "morphine", "haloperidol",
]
# Used in order when a drug above has no PubChem 3D conformer.
DRUG_SPARES = ["theophylline", "metronidazole", "chloramphenicol", "ketamine",
               "levodopa", "dopamine", "serotonin", "atropine"]

# Monomers of the non-covalent set, fetched by PubChem name; the value is a
# built fallback (symbol list, Angstrom) for the few PubChem has no 3D for.
MONOMERS = {
    "water": None, "ammonia": None, "hydrogen fluoride": [("H", 0, 0, 0), ("F", 0, 0, 0.92)],
    "hydrogen chloride": [("H", 0, 0, 0), ("Cl", 0, 0, 1.27)],
    "formic acid": None, "acetic acid": None, "formamide": None, "methanol": None,
    "benzene": None, "methane": None, "ethylene": None, "acetylene": None,
    "hydrogen cyanide": None, "carbon dioxide": None, "pyridine": None, "uracil": None,
    "nitrogen": [("N", 0, 0, 0), ("N", 0, 0, 1.10)],
    "hydrogen": [("H", 0, 0, 0), ("H", 0, 0, 0.74)],
    "chlorine monofluoride": [("Cl", 0, 0, 0), ("F", 0, 0, 1.63)],
    "bromine": [("Br", 0, 0, 0), ("Br", 0, 0, 2.28)],
    "trifluoroiodomethane": None, "ammonium": None,
}

# --------------------------------------------------------------------------
# geometry helpers
# --------------------------------------------------------------------------


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def rotation_to(a, b):
    """Rotation matrix taking unit vector a onto unit vector b."""
    a, b = unit(a), unit(b)
    v = np.cross(a, b)
    c = float(np.dot(a, b))
    if np.linalg.norm(v) < 1e-12:
        if c > 0:
            return np.eye(3)
        # 180 degrees about any axis perpendicular to a
        p = unit(np.cross(a, [1, 0, 0] if abs(a[0]) < 0.9 else [0, 1, 0]))
        return 2 * np.outer(p, p) - np.eye(3)
    k = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + k + k @ k * (1 / (1 + c))


def frame(u, xref=None):
    """Orthonormal frame (e1, e2, u) with e1 as close to xref as possible."""
    u = unit(u)
    if xref is None:
        xref = [1, 0, 0] if abs(u[0]) < 0.9 else [0, 1, 0]
    e1 = np.asarray(xref, float) - np.dot(xref, u) * u
    if np.linalg.norm(e1) < 1e-8:
        e1 = np.cross(u, [0, 0, 1] if abs(u[2]) < 0.9 else [1, 0, 0])
    e1 = unit(e1)
    return e1, np.cross(u, e1), u


class Mol:
    def __init__(self, atoms=None):
        self.symbols = [a[0] for a in atoms or []]
        self.xyz = np.array([a[1:] for a in atoms or []], float).reshape(-1, 3)

    def add(self, symbol, position):
        self.symbols.append(symbol)
        self.xyz = np.vstack([self.xyz, np.asarray(position, float)])

    def extend(self, other):
        for s, p in zip(other.symbols, other.xyz):
            self.add(s, p)

    def copy(self):
        m = Mol()
        m.symbols = list(self.symbols)
        m.xyz = self.xyz.copy()
        return m

    def centroid(self, indices=None):
        return self.xyz[indices if indices is not None else slice(None)].mean(axis=0)

    def first(self, symbol, skip=0):
        hits = [i for i, s in enumerate(self.symbols) if s == symbol]
        return hits[skip]

    def bonded_h(self, i, cutoff=1.45):
        return [j for j, s in enumerate(self.symbols)
                if s == "H" and j != i and np.linalg.norm(self.xyz[j] - self.xyz[i]) < cutoff]

    def heavy_of(self, h, cutoff=1.25):
        d = [(np.linalg.norm(self.xyz[j] - self.xyz[h]), j) for j, s in enumerate(self.symbols)
             if j != h and s != "H"]
        return min(d)[1]

    def ring(self):
        """Six-membered aromatic ring atoms (C/N), centroid and normal."""
        heavy = [i for i, s in enumerate(self.symbols) if s in ("C", "N")]
        c = self.xyz[heavy]
        # the six heavy atoms closest to the heavy-atom centroid
        order = np.argsort(np.linalg.norm(c - c.mean(axis=0), axis=1))[:6]
        ring = [heavy[k] for k in order]
        p = self.xyz[ring]
        centre = p.mean(axis=0)
        normal = unit(np.linalg.svd(p - centre)[2][2])
        return ring, centre, normal

    def lone_pair_dir(self, i):
        hs = self.bonded_h(i)
        if hs:
            return unit(-sum(unit(self.xyz[h] - self.xyz[i]) for h in hs))
        others = [j for j in range(len(self.symbols)) if j != i]
        nearest = min(others, key=lambda j: np.linalg.norm(self.xyz[j] - self.xyz[i]))
        return unit(self.xyz[i] - self.xyz[nearest])


def place(b: Mol, anchor: int, target, u, spin=0.0) -> Mol:
    """B rotated so that (centroid - anchor) points along u, anchor moved to target."""
    b = b.copy()
    b.xyz -= b.xyz[anchor]
    v = b.centroid() - b.xyz[anchor]
    if np.linalg.norm(v) > 1e-6:
        r = rotation_to(v, u)
        b.xyz = b.xyz @ r.T
    if spin:
        axis = unit(u)
        k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
        rs = np.eye(3) + math.sin(spin) * k + (1 - math.cos(spin)) * k @ k
        b.xyz = b.xyz @ rs.T
    b.xyz += np.asarray(target, float)
    return b


# ---- ligand fragments (donor at the origin, ligand along +z) -------------------


def methyl_h(parent, carbon, bond=1.09):
    v = unit(carbon - parent)
    e1, e2, _ = frame(v)
    out = []
    for k in range(3):
        phi = 2 * math.pi * k / 3
        d = math.cos(math.radians(70.53)) * v + math.sin(math.radians(70.53)) * (
            math.cos(phi) * e1 + math.sin(phi) * e2)
        out.append(carbon + bond * d)
    return out


def fragment(kind):
    """(symbols, local coordinates) of a ligand; donor/centroid at the origin, +z outward."""
    if kind == "CO":
        return ["C", "O"], [[0, 0, 0], [0, 0, 1.14]]
    if kind == "CN":
        return ["C", "N"], [[0, 0, 0], [0, 0, 1.16]]
    if kind in ("Cl", "Br", "H", "O"):
        return [kind], [[0, 0, 0]]
    if kind == "CH3":
        c = np.zeros(3)
        return ["C", "H", "H", "H"], [c] + methyl_h(np.array([0, 0, -1.0]), c)
    if kind == "CH2":  # carbene, H in the local xz plane
        a = math.radians(60)
        return ["C", "H", "H"], [[0, 0, 0], [1.08 * math.sin(a), 0, 1.08 * math.cos(a)],
                                 [-1.08 * math.sin(a), 0, 1.08 * math.cos(a)]]
    if kind == "NH3":
        out = [[0, 0, 0]]
        for k in range(3):
            phi = 2 * math.pi * k / 3
            out.append([0.94 * math.cos(phi), 0.94 * math.sin(phi), 0.38])
        return ["N", "H", "H", "H"], out
    if kind == "PMe3":
        symbols, out = ["P"], [np.zeros(3)]
        for k in range(3):
            phi = 2 * math.pi * k / 3
            c = np.array([1.668 * math.cos(phi), 1.668 * math.sin(phi), 0.778])
            symbols.append("C")
            out.append(c)
            for h in methyl_h(np.zeros(3), c):
                symbols.append("H")
                out.append(h)
        return symbols, out
    if kind == "C2H4":  # eta2, C=C along local x
        return ["C", "C", "H", "H", "H", "H"], [
            [0.70, 0, 0], [-0.70, 0, 0], [1.24, 0.92, 0.30], [1.24, -0.92, 0.30],
            [-1.24, 0.92, 0.30], [-1.24, -0.92, 0.30]]
    if kind == "Cp":  # eta5 ring in the local xy plane
        symbols, out = [], []
        for k in range(5):
            phi = 2 * math.pi * k / 5
            symbols += ["C", "H"]
            out += [[1.20 * math.cos(phi), 1.20 * math.sin(phi), 0],
                    [2.28 * math.cos(phi), 2.28 * math.sin(phi), 0]]
        return symbols, out
    if kind == "C6H6":
        symbols, out = [], []
        for k in range(6):
            phi = 2 * math.pi * k / 6
            symbols += ["C", "H"]
            out += [[1.40 * math.cos(phi), 1.40 * math.sin(phi), 0],
                    [2.48 * math.cos(phi), 2.48 * math.sin(phi), 0]]
        return symbols, out
    raise ValueError(kind)


def complex_of(metal, ligands):
    """ligands: (kind, direction, distance[, xref]) around a metal at the origin."""
    m = Mol([(metal, 0, 0, 0)])
    for spec in ligands:
        kind, direction, distance = spec[:3]
        xref = spec[3] if len(spec) > 3 else None
        e1, e2, u = frame(direction, xref)
        symbols, local = fragment(kind)
        basis = np.array([e1, e2, u]).T
        for s, p in zip(symbols, local):
            m.add(s, u * distance + basis @ np.asarray(p, float))
    return m


def polar(theta_deg, phi_deg):
    t, p = math.radians(theta_deg), math.radians(phi_deg)
    return [math.sin(t) * math.cos(p), math.sin(t) * math.sin(p), math.cos(t)]


X, Y, Zp = [1, 0, 0], [0, 1, 0], [0, 0, 1]
MX, MY, MZ = [-1, 0, 0], [0, -1, 0], [0, 0, -1]
TET = [[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]]
TRI = [polar(90, 0), polar(90, 120), polar(90, 240)]
OCT = [X, MX, Y, MY, Zp, MZ]


def tbp(d, kinds):  # kinds: axial+, axial-, eq0, eq1, eq2
    dirs = [Zp, MZ] + TRI
    return [(k, v, d) for k, v in zip(kinds, dirs)]


def sandwich(metal, ring, d, extra=()):
    return complex_of(metal, [(ring, Zp, d), (ring, MZ, d)] + list(extra))


def stool(metal, ring, d_ring, legs, theta, d_leg):
    n = len(legs)
    return complex_of(metal, [(ring, Zp, d_ring)] + [
        (kind, polar(theta, 360 * k / n), d_leg) for k, kind in enumerate(legs)])


def bent_metallocene(metal, d_cp, d_cl):
    return complex_of(metal, [("Cp", polar(65.5, 0), d_cp), ("Cp", polar(65.5, 180), d_cp),
                              ("Cl", polar(132.5, 90), d_cl), ("Cl", polar(132.5, 270), d_cl)])


ORGANOMETALLICS = {
    # id: (name, builder, charge, uhf)
    "om01_LiMe": ("methyllithium (monomer)", lambda: complex_of("Li", [("CH3", Zp, 2.00)]), 0, 0),
    "om02_MeMgCl": ("methylmagnesium chloride", lambda: complex_of("Mg", [("CH3", Zp, 2.10), ("Cl", MZ, 2.20)]), 0, 0),
    "om03_ZnMe2": ("dimethylzinc", lambda: complex_of("Zn", [("CH3", Zp, 1.93), ("CH3", MZ, 1.93)]), 0, 0),
    "om04_CdMe2": ("dimethylcadmium", lambda: complex_of("Cd", [("CH3", Zp, 2.11), ("CH3", MZ, 2.11)]), 0, 0),
    "om05_HgMe2": ("dimethylmercury", lambda: complex_of("Hg", [("CH3", Zp, 2.08), ("CH3", MZ, 2.08)]), 0, 0),
    "om06_AlMe3": ("trimethylaluminium (monomer)", lambda: complex_of("Al", [("CH3", v, 1.96) for v in TRI]), 0, 0),
    "om07_GaMe3": ("trimethylgallium", lambda: complex_of("Ga", [("CH3", v, 1.97) for v in TRI]), 0, 0),
    "om08_InMe3": ("trimethylindium", lambda: complex_of("In", [("CH3", v, 2.16) for v in TRI]), 0, 0),
    "om09_TlMe3": ("trimethylthallium", lambda: complex_of("Tl", [("CH3", v, 2.20) for v in TRI]), 0, 0),
    "om10_SnMe4": ("tetramethyltin", lambda: complex_of("Sn", [("CH3", v, 2.14) for v in TET]), 0, 0),
    "om11_PbMe4": ("tetramethyllead", lambda: complex_of("Pb", [("CH3", v, 2.24) for v in TET]), 0, 0),
    "om12_BiMe3": ("trimethylbismuth", lambda: complex_of("Bi", [("CH3", polar(121.6, 120 * k), 2.26) for k in range(3)]), 0, 0),
    "om13_CrCO6": ("chromium hexacarbonyl", lambda: complex_of("Cr", [("CO", v, 1.92) for v in OCT]), 0, 0),
    "om14_MoCO6": ("molybdenum hexacarbonyl", lambda: complex_of("Mo", [("CO", v, 2.06) for v in OCT]), 0, 0),
    "om15_WCO6": ("tungsten hexacarbonyl", lambda: complex_of("W", [("CO", v, 2.06) for v in OCT]), 0, 0),
    "om16_FeCO5": ("iron pentacarbonyl", lambda: complex_of("Fe", tbp(1.81, ["CO"] * 5)), 0, 0),
    "om17_RuCO5": ("ruthenium pentacarbonyl", lambda: complex_of("Ru", tbp(1.95, ["CO"] * 5)), 0, 0),
    "om18_OsCO5": ("osmium pentacarbonyl", lambda: complex_of("Os", tbp(1.95, ["CO"] * 5)), 0, 0),
    "om19_NiCO4": ("nickel tetracarbonyl", lambda: complex_of("Ni", [("CO", v, 1.82) for v in TET]), 0, 0),
    "om20_VCO6": ("vanadium hexacarbonyl (doublet)", lambda: complex_of("V", [("CO", v, 2.00) for v in OCT]), 0, 1),
    "om21_HMnCO5": ("pentacarbonylhydridomanganese", lambda: complex_of("Mn", [("H", Zp, 1.60)] + [("CO", v, 1.85) for v in [X, MX, Y, MY, MZ]]), 0, 0),
    "om22_MeMnCO5": ("methylpentacarbonylmanganese", lambda: complex_of("Mn", [("CH3", Zp, 2.18)] + [("CO", v, 1.85) for v in [X, MX, Y, MY, MZ]]), 0, 0),
    "om23_HCoCO4": ("tetracarbonylhydridocobalt", lambda: complex_of("Co", [("H", Zp, 1.56), ("CO", MZ, 1.80)] + [("CO", v, 1.80) for v in TRI]), 0, 0),
    "om24_MeReCO5": ("methylpentacarbonylrhenium", lambda: complex_of("Re", [("CH3", Zp, 2.30)] + [("CO", v, 1.99) for v in [X, MX, Y, MY, MZ]]), 0, 0),
    "om25_TiMe4": ("tetramethyltitanium", lambda: complex_of("Ti", [("CH3", v, 2.05) for v in TET]), 0, 0),
    "om26_WMe6": ("hexamethyltungsten", lambda: complex_of("W", [("CH3", v, 2.15) for v in OCT]), 0, 0),
    "om27_MeReO3": ("methyltrioxorhenium", lambda: complex_of("Re", [("CH3", Zp, 2.06)] + [("O", polar(106, 120 * k), 1.71) for k in range(3)]), 0, 0),
    "om28_NiCN4": ("tetracyanonickelate(2-)", lambda: complex_of("Ni", [("CN", v, 1.87) for v in [X, MX, Y, MY]]), -2, 0),
    "om29_ferrocene": ("ferrocene", lambda: sandwich("Fe", "Cp", 1.65), 0, 0),
    "om30_ruthenocene": ("ruthenocene", lambda: sandwich("Ru", "Cp", 1.82), 0, 0),
    "om31_osmocene": ("osmocene", lambda: sandwich("Os", "Cp", 1.86), 0, 0),
    "om32_cobaltocenium": ("cobaltocenium", lambda: sandwich("Co", "Cp", 1.62), 1, 0),
    "om33_nickelocene": ("nickelocene (triplet)", lambda: sandwich("Ni", "Cp", 1.74), 0, 2),
    "om34_Cr_C6H6_2": ("bis(benzene)chromium", lambda: sandwich("Cr", "C6H6", 1.61), 0, 0),
    "om35_CpMnCO3": ("cyclopentadienylmanganese tricarbonyl", lambda: stool("Mn", "Cp", 1.77, ["CO"] * 3, 125, 1.80), 0, 0),
    "om36_C6H6CrCO3": ("(benzene)chromium tricarbonyl", lambda: stool("Cr", "C6H6", 1.72, ["CO"] * 3, 125, 1.84), 0, 0),
    "om37_CpCoCO2": ("cyclopentadienylcobalt dicarbonyl", lambda: stool("Co", "Cp", 1.71, ["CO"] * 2, 132.5, 1.73), 0, 0),
    "om38_CpRhCO2": ("cyclopentadienylrhodium dicarbonyl", lambda: stool("Rh", "Cp", 1.93, ["CO"] * 2, 132.5, 1.85), 0, 0),
    "om39_CpVCO4": ("cyclopentadienylvanadium tetracarbonyl", lambda: stool("V", "Cp", 1.93, ["CO"] * 4, 115, 1.95), 0, 0),
    "om40_Cp2TiCl2": ("titanocene dichloride", lambda: bent_metallocene("Ti", 2.06, 2.36), 0, 0),
    "om41_Cp2ZrCl2": ("zirconocene dichloride", lambda: bent_metallocene("Zr", 2.20, 2.44), 0, 0),
    "om42_Cp2HfCl2": ("hafnocene dichloride", lambda: bent_metallocene("Hf", 2.18, 2.42), 0, 0),
    "om43_CpTiCl3": ("cyclopentadienyltitanium trichloride", lambda: stool("Ti", "Cp", 2.02, ["Cl"] * 3, 118, 2.23), 0, 0),
    "om44_CpFeCO2Me": ("cyclopentadienyliron dicarbonyl methyl", lambda: stool("Fe", "Cp", 1.72, ["CO", "CO", "CH3"], 125, 1.80), 0, 0),
    "om45_zeise": ("Zeise's anion [PtCl3(C2H4)]-", lambda: complex_of("Pt", [("Cl", X, 2.32), ("Cl", MX, 2.32), ("Cl", MY, 2.34), ("C2H4", Y, 2.02, Zp)]), -1, 0),
    "om46_PtMe2NH3_2": ("cis-dimethyldiammineplatinum(II)", lambda: complex_of("Pt", [("CH3", X, 2.05), ("CH3", Y, 2.05), ("NH3", MX, 2.12), ("NH3", MY, 2.12)]), 0, 0),
    "om47_PtClMePMe3_2": ("trans-chloro(methyl)bis(trimethylphosphine)platinum(II)", lambda: complex_of("Pt", [("Cl", X, 2.40), ("CH3", MX, 2.08), ("PMe3", Y, 2.30), ("PMe3", MY, 2.30)]), 0, 0),
    "om48_vaska_PMe3": ("IrCl(CO)(PMe3)2 (Vaska-type)", lambda: complex_of("Ir", [("Cl", X, 2.38), ("CO", MX, 1.85), ("PMe3", Y, 2.33), ("PMe3", MY, 2.33)]), 0, 0),
    "om49_RhClPMe3_3": ("RhCl(PMe3)3 (Wilkinson-type)", lambda: complex_of("Rh", [("Cl", X, 2.38), ("PMe3", MX, 2.25), ("PMe3", Y, 2.32), ("PMe3", MY, 2.32)]), 0, 0),
    "om50_RhClCOPMe3_2": ("RhCl(CO)(PMe3)2", lambda: complex_of("Rh", [("Cl", X, 2.38), ("CO", MX, 1.82), ("PMe3", Y, 2.31), ("PMe3", MY, 2.31)]), 0, 0),
    "om51_PdMe2PMe3_2": ("cis-dimethylbis(trimethylphosphine)palladium(II)", lambda: complex_of("Pd", [("CH3", X, 2.08), ("CH3", Y, 2.08), ("PMe3", MX, 2.33), ("PMe3", MY, 2.33)]), 0, 0),
    "om52_NiC2H4PMe3_2": ("(ethylene)bis(trimethylphosphine)nickel(0)", lambda: complex_of("Ni", [("C2H4", TRI[0], 1.90, Y), ("PMe3", TRI[1], 2.18), ("PMe3", TRI[2], 2.18)]), 0, 0),
    "om53_AuMePMe3": ("methyl(trimethylphosphine)gold(I)", lambda: complex_of("Au", [("CH3", Zp, 2.05), ("PMe3", MZ, 2.28)]), 0, 0),
    "om54_AuMe3PMe3": ("trimethyl(trimethylphosphine)gold(III)", lambda: complex_of("Au", [("PMe3", X, 2.35), ("CH3", MX, 2.10), ("CH3", Y, 2.08), ("CH3", MY, 2.08)]), 0, 0),
    "om55_AgMePMe3": ("methyl(trimethylphosphine)silver(I)", lambda: complex_of("Ag", [("CH3", Zp, 2.10), ("PMe3", MZ, 2.40)]), 0, 0),
    "om56_CuMePMe3": ("methyl(trimethylphosphine)copper(I)", lambda: complex_of("Cu", [("CH3", Zp, 1.90), ("PMe3", MZ, 2.20)]), 0, 0),
    "om57_FeCO4C2H4": ("(ethylene)tetracarbonyliron", lambda: complex_of("Fe", [("CO", Zp, 1.81), ("CO", MZ, 1.81), ("C2H4", TRI[0], 1.98, Y), ("CO", TRI[1], 1.80), ("CO", TRI[2], 1.80)]), 0, 0),
    "om58_RuCH2Cl2PMe3_2": ("RuCl2(=CH2)(PMe3)2 (Grubbs-type carbene)", lambda: complex_of("Ru", [("CH2", Zp, 1.85), ("Cl", X, 2.38), ("Cl", MX, 2.38), ("PMe3", Y, 2.36), ("PMe3", MY, 2.36)]), 0, 0),
    "om59_WCO5PMe3": ("pentacarbonyl(trimethylphosphine)tungsten", lambda: complex_of("W", [("PMe3", Zp, 2.50)] + [("CO", v, 2.05) for v in [X, MX, Y, MY, MZ]]), 0, 0),
    "om60_PtC2H4PMe3_2": ("(ethylene)bis(trimethylphosphine)platinum(0)", lambda: complex_of("Pt", [("C2H4", TRI[0], 2.02, Y), ("PMe3", TRI[1], 2.27), ("PMe3", TRI[2], 2.27)]), 0, 0),
}

# ---- the non-covalent set -------------------------------------------------------


def nci_builders(mono):
    """id -> (name, builder, charge, uhf). `mono[name]` is a Mol."""

    def hbond(a_name, donor_heavy, b_name, acceptor, r=1.95, a_mol=None):
        a = (a_mol or mono[a_name]).copy()
        # the first atom of that element that carries an H (a carbonyl O does not)
        heavy = next(i for i, s in enumerate(a.symbols) if s == donor_heavy and a.bonded_h(i))
        h = a.bonded_h(heavy)[0]
        u = unit(a.xyz[h] - a.xyz[heavy])
        b = mono[b_name]
        idx = b.first(acceptor)
        # the acceptor's lone pair (away from its bonded atoms) faces the donor H
        lp = b.lone_pair_dir(idx) if len(b.symbols) > 1 else None
        bb = b.copy()
        if lp is not None:
            bb.xyz = (bb.xyz - bb.xyz[idx]) @ rotation_to(lp, -u).T
        else:
            bb.xyz = bb.xyz - bb.xyz[idx]
        bb.xyz += a.xyz[h] + r * u
        a.extend(bb)
        return a

    def over_ring(ring_name, b_name, anchor_symbol, d, from_h=False, ion=None):
        a = mono[ring_name].copy()
        _, centre, n = a.ring()
        if ion:
            a.add(ion, centre + d * n)
            return a
        b = mono[b_name]
        if from_h:
            heavy = b.first(anchor_symbol)
            idx = b.bonded_h(heavy)[0]
        else:
            idx = b.first(anchor_symbol)
        a.extend(place(b, idx, centre + d * n, n))
        return a

    def stack(name, d, lateral=0.0, spin=0.0):
        a = mono[name].copy()
        _, centre, n = a.ring()
        e1, _, _ = frame(n)
        b = a.copy()
        b.xyz = b.xyz - centre
        if spin:
            b.xyz = b.xyz @ rotation_about(n, spin).T
        b.xyz += centre + d * n + lateral * e1
        a.extend(b)
        return a

    def tshape(name, d):
        a = mono[name].copy()
        _, centre, n = a.ring()
        b = a.copy()
        h = b.first("H")
        a.extend(place(b, h, centre + d * n, n))
        return a

    def offset(name, vector, spin=math.pi):
        a = mono[name].copy()
        b = a.copy()
        c = b.centroid()
        b.xyz = (b.xyz - c) @ rotation_about([0, 0, 1], spin).T + c + np.asarray(vector, float)
        a.extend(b)
        return a

    def along_lone_pair(a_name, heavy, b_name, b_anchor, r):
        a = mono[a_name].copy()
        i = a.first(heavy)
        u = a.lone_pair_dir(i)
        b = mono[b_name]
        a.extend(place(b, b.first(b_anchor), a.xyz[i] + r * u, u))
        return a

    def ion_at(a_name, heavy, ion, r):
        a = mono[a_name].copy()
        i = a.first(heavy)
        a.add(ion, a.xyz[i] + r * a.lone_pair_dir(i))
        return a

    def ion_to_h(a_name, heavy, ion, r):
        a = mono[a_name].copy()
        i = a.first(heavy)
        h = a.bonded_h(i)[0]
        a.add(ion, a.xyz[h] + r * unit(a.xyz[h] - a.xyz[i]))
        return a

    def inverted_dimer(name, pair, d=2.0):
        """Cyclic dimer by point inversion (C2h): the centre sits d from the
        carbon bonded to both `pair` atoms, along the carbon -> pair-midpoint line."""
        a = mono[name].copy()
        ends = [a.first(pair[0]), a.first(pair[1], 1 if pair[0] == pair[1] else 0)]
        carbon = min((i for i, s in enumerate(a.symbols) if s == "C"),
                     key=lambda i: sum(np.linalg.norm(a.xyz[i] - a.xyz[e]) for e in ends))
        mid = a.xyz[ends].mean(axis=0)
        centre = a.xyz[carbon] + d * unit(mid - a.xyz[carbon])
        b = a.copy()
        b.xyz = 2 * centre - b.xyz
        a.extend(b)
        return a

    def t_to_bond(name, d):
        """A's X-H points at the midpoint of B's two carbons, B perpendicular."""
        a = mono[name].copy()
        heavy = next(i for i, s in enumerate(a.symbols) if s == "C" and a.bonded_h(i))
        h = a.bonded_h(heavy)[0]
        u = unit(a.xyz[h] - a.xyz[heavy])
        b = a.copy()
        carbons = [i for i, s in enumerate(b.symbols) if s == "C"][:2]
        mid = b.xyz[carbons].mean(axis=0)
        axis = b.xyz[carbons[1]] - b.xyz[carbons[0]]
        e1, _, _ = frame(u)
        b.xyz = (b.xyz - mid) @ rotation_to(axis, e1).T + a.xyz[h] + d * u
        a.extend(b)
        return a

    def water_trimer():
        w = hbond("water", "O", "water", "O")
        # the second water donates to a third
        second_o = w.first("O", 1)
        free_h = [h for h in w.bonded_h(second_o)][0]
        u = unit(w.xyz[free_h] - w.xyz[second_o])
        c = mono["water"]
        o = c.first("O")
        cc = c.copy()
        cc.xyz = (cc.xyz - cc.xyz[o]) @ rotation_to(c.lone_pair_dir(o), -u).T + w.xyz[free_h] + 1.95 * u
        w.extend(cc)
        return w

    return {
        "nc01_water2": ("water dimer", lambda: hbond("water", "O", "water", "O"), 0, 0),
        "nc02_water3": ("water trimer", water_trimer, 0, 0),
        "nc03_nh3_2": ("ammonia dimer", lambda: hbond("ammonia", "N", "ammonia", "N", 2.25), 0, 0),
        "nc04_hf2": ("hydrogen fluoride dimer", lambda: hbond("hydrogen fluoride", "F", "hydrogen fluoride", "F", 1.85), 0, 0),
        "nc05_hcl2": ("hydrogen chloride dimer", lambda: hbond("hydrogen chloride", "Cl", "hydrogen chloride", "Cl", 2.55), 0, 0),
        "nc06_formic2": ("formic acid dimer", lambda: inverted_dimer("formic acid", ("O", "O"), 2.0), 0, 0),
        "nc07_acetic2": ("acetic acid dimer", lambda: inverted_dimer("acetic acid", ("O", "O"), 2.0), 0, 0),
        "nc08_formamide2": ("formamide dimer", lambda: inverted_dimer("formamide", ("O", "N"), 2.1), 0, 0),
        "nc09_methanol2": ("methanol dimer", lambda: hbond("methanol", "O", "methanol", "O"), 0, 0),
        "nc10_water_methanol": ("water-methanol", lambda: hbond("water", "O", "methanol", "O"), 0, 0),
        "nc11_water_nh3": ("water-ammonia", lambda: hbond("water", "O", "ammonia", "N", 1.95), 0, 0),
        "nc12_water_benzene": ("water-benzene (OH-pi)", lambda: over_ring("benzene", "water", "O", 2.4, from_h=True), 0, 0),
        "nc13_nh3_benzene": ("ammonia-benzene (NH-pi)", lambda: over_ring("benzene", "ammonia", "N", 2.6, from_h=True), 0, 0),
        "nc14_ch4_2": ("methane dimer", lambda: offset("methane", [3.7, 0, 0]), 0, 0),
        "nc15_ch4_benzene": ("methane-benzene (CH-pi)", lambda: over_ring("benzene", "methane", "C", 2.5, from_h=True), 0, 0),
        "nc16_benzene2_sandwich": ("benzene dimer, sandwich", lambda: stack("benzene", 3.8), 0, 0),
        "nc17_benzene2_T": ("benzene dimer, T-shaped", lambda: tshape("benzene", 2.5), 0, 0),
        "nc18_benzene2_PD": ("benzene dimer, parallel displaced", lambda: stack("benzene", 3.5, 1.6), 0, 0),
        "nc19_ethene2": ("ethylene dimer", lambda: offset("ethylene", [0, 0, 3.8], math.pi / 2), 0, 0),
        "nc20_ethyne2_T": ("acetylene dimer, T-shaped", lambda: t_to_bond("acetylene", 2.7), 0, 0),
        "nc21_ethyne_water": ("acetylene-water", lambda: hbond("acetylene", "C", "water", "O", 2.2), 0, 0),
        "nc22_hcn2": ("hydrogen cyanide dimer", lambda: hbond("hydrogen cyanide", "C", "hydrogen cyanide", "N", 2.2), 0, 0),
        "nc23_co2_2": ("carbon dioxide dimer", lambda: offset("carbon dioxide", [0, 3.6, 0], math.pi / 2), 0, 0),
        "nc24_n2_2": ("dinitrogen dimer", lambda: offset("nitrogen", [0, 3.7, 0], math.pi / 2), 0, 0),
        "nc25_pyridine_water": ("pyridine-water", lambda: hbond("water", "O", "pyridine", "N", 1.95), 0, 0),
        "nc26_pyridine2": ("pyridine dimer, stacked", lambda: stack("pyridine", 3.6, 0.0, math.pi), 0, 0),
        "nc27_uracil_water": ("uracil-water", lambda: hbond("uracil", "N", "water", "O", 1.95), 0, 0),
        "nc28_formamide_water": ("formamide-water", lambda: hbond("water", "O", "formamide", "O", 1.95), 0, 0),
        "nc29_ar_benzene": ("argon-benzene", lambda: over_ring("benzene", None, None, 3.6, ion="Ar"), 0, 0),
        "nc30_ar2": ("argon dimer", lambda: Mol([("Ar", 0, 0, 0), ("Ar", 0, 0, 3.8)]), 0, 0),
        "nc31_h2_benzene": ("dihydrogen-benzene", lambda: over_ring("benzene", "hydrogen", "H", 2.8), 0, 0),
        "nc32_na_water": ("Na+ - water", lambda: ion_at("water", "O", "Na", 2.3), 1, 0),
        "nc33_k_benzene": ("K+ - benzene (cation-pi)", lambda: over_ring("benzene", None, None, 2.9, ion="K"), 1, 0),
        "nc34_li_benzene": ("Li+ - benzene (cation-pi)", lambda: over_ring("benzene", None, None, 1.9, ion="Li"), 1, 0),
        "nc35_nh4_benzene": ("ammonium-benzene (cation-pi)", lambda: over_ring("benzene", "ammonium", "N", 2.3, from_h=True), 1, 0),
        "nc36_cl_water": ("Cl- - water", lambda: ion_to_h("water", "O", "Cl", 2.2), -1, 0),
        "nc37_br_water": ("Br- - water", lambda: ion_to_h("water", "O", "Br", 2.4), -1, 0),
        "nc38_nh3_clf": ("ammonia-ClF (halogen bond)", lambda: along_lone_pair("ammonia", "N", "chlorine monofluoride", "Cl", 2.4), 0, 0),
        "nc39_nh3_br2": ("ammonia-Br2 (halogen bond)", lambda: along_lone_pair("ammonia", "N", "bromine", "Br", 2.8), 0, 0),
        "nc40_cf3i_nh3": ("CF3I-ammonia (halogen bond)", lambda: along_lone_pair("ammonia", "N", "trifluoroiodomethane", "I", 2.9), 0, 0),
    }


def rotation_about(axis, angle):
    a = unit(axis)
    k = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(angle) * k + (1 - math.cos(angle)) * k @ k


# --------------------------------------------------------------------------
# I/O
# --------------------------------------------------------------------------


def write_xyz(path, mol: Mol, comment=""):
    lines = [str(len(mol.symbols)), comment]
    lines += [f"{s:2s} {x:16.10f} {y:16.10f} {z:16.10f}" for s, (x, y, z) in zip(mol.symbols, mol.xyz)]
    path.write_text("\n".join(lines) + "\n")


def read_xyz(path) -> Mol:
    lines = Path(path).read_text().splitlines()
    n = int(lines[0])
    atoms = []
    for line in lines[2:2 + n]:
        p = line.split()
        atoms.append((p[0].capitalize() if len(p[0]) > 1 else p[0], float(p[1]), float(p[2]), float(p[3])))
    return Mol(atoms)


def sdf_to_mol(text):
    lines = text.splitlines()
    counts = lines[3]
    natoms = int(counts[0:3])
    atoms = []
    for line in lines[4:4 + natoms]:
        x, y, z = float(line[0:10]), float(line[10:20]), float(line[20:30])
        atoms.append((line[31:34].strip(), x, y, z))
    charge = 0
    for line in lines:
        if line.startswith("M  CHG"):
            p = line.split()
            charge += sum(int(p[4 + 2 * k]) for k in range(int(p[2])))
    return Mol(atoms), charge


def http_get(url, tries=4):
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=60) as response:
                return response.read().decode()
        except urllib.error.HTTPError as err:
            if err.code == 404:
                return None
            time.sleep(2 + 3 * attempt)
        except urllib.error.URLError:
            time.sleep(2 + 3 * attempt)
    raise RuntimeError(f"PubChem request failed: {url}")


def pubchem_3d(name, directory: Path):
    """(Mol, charge, cid) of the first CID PubChem resolves `name` to, or None."""
    safe = name.replace(" ", "_")
    sdf_path = directory / f"{safe}.sdf"
    meta_path = directory / f"{safe}.cid"
    if not sdf_path.exists():
        cids = http_get(f"{PUBCHEM}/compound/name/{urllib.parse.quote(name)}/cids/TXT")
        if not cids:
            return None
        cid = cids.split()[0]
        sdf = http_get(f"{PUBCHEM}/compound/cid/{cid}/SDF?record_type=3d")
        time.sleep(0.25)  # PubChem asks for <= 5 requests per second
        if not sdf:
            return None
        sdf_path.write_text(sdf)
        meta_path.write_text(cid + "\n")
    mol, charge = sdf_to_mol(sdf_path.read_text())
    return mol, charge, meta_path.read_text().strip()


def electrons(mol: Mol, charge: int) -> int:
    return sum(Z[s] for s in mol.symbols) - charge


# --------------------------------------------------------------------------
# steps
# --------------------------------------------------------------------------


def step_fetch(args):
    for sub in ("pubchem/drugs", "pubchem/monomers"):
        (OUT / sub).mkdir(parents=True, exist_ok=True)
    found = []
    for name in DRUGS + DRUG_SPARES:
        got = pubchem_3d(name, OUT / "pubchem/drugs")
        print(f"drug {name}: {'CID ' + got[2] if got else 'NO 3D'}", flush=True)
        if got and name in DRUGS:
            found.append(name)
    for name, fallback in MONOMERS.items():
        got = pubchem_3d(name, OUT / "pubchem/monomers")
        print(f"monomer {name}: {'CID ' + got[2] if got else 'NO 3D (built fallback)' if fallback else 'NO 3D'}", flush=True)


def monomers():
    out = {}
    for name, fallback in MONOMERS.items():
        got = pubchem_3d(name, OUT / "pubchem/monomers")
        if got:
            out[name] = got[0]
        elif fallback:
            out[name] = Mol(fallback)
        else:
            raise SystemExit(f"monomer {name}: no PubChem 3D and no fallback")
    return out


def step_build(args):
    systems = []
    # drugs: the first 60 names with a 3D conformer, spares filling gaps
    drugs = []
    for name in DRUGS + DRUG_SPARES:
        if len(drugs) == 60:
            break
        got = pubchem_3d(name, OUT / "pubchem/drugs")
        if got:
            drugs.append((name, got))
    for k, (name, (mol, charge, cid)) in enumerate(drugs, 1):
        systems.append(dict(id=f"dr{k:02d}_{name.replace(' ', '_')}", set="drug", name=name,
                            mol=mol, charge=charge, uhf=electrons(mol, charge) % 2,
                            source=f"PubChem CID {cid} 3D conformer"))
    for sid, (name, builder, charge, uhf) in ORGANOMETALLICS.items():
        systems.append(dict(id=sid, set="organometallic", name=name, mol=builder(), charge=charge,
                            uhf=uhf, source="idealized coordination template (oracle160.py)"))
    mono = monomers()
    for sid, (name, builder, charge, uhf) in nci_builders(mono).items():
        systems.append(dict(id=sid, set="noncovalent", name=name, mol=builder(), charge=charge,
                            uhf=uhf, source="PubChem 3D monomers placed by oracle160.py"))
    manifest = []
    for s in systems:
        n_el = electrons(s["mol"], s["charge"])
        if n_el % 2 != s["uhf"] % 2:
            raise SystemExit(f"{s['id']}: {n_el} electrons do not fit uhf={s['uhf']}")
        # no two atoms closer than 0.5 A (a template or placement error)
        d = np.linalg.norm(s["mol"].xyz[:, None] - s["mol"].xyz[None], axis=2)
        np.fill_diagonal(d, 9)
        if d.min() < 0.5:
            raise SystemExit(f"{s['id']}: atoms {d.min():.2f} A apart")
        directory = OUT / s["set"]
        directory.mkdir(parents=True, exist_ok=True)
        write_xyz(directory / f"{s['id']}.input.xyz", s["mol"],
                  f"charge={s['charge']} uhf={s['uhf']} {s['name']} | {s['source']}")
        manifest.append({k: s[k] for k in ("id", "set", "name", "charge", "uhf", "source")}
                        | {"atoms": len(s["mol"].symbols), "min_distance_angstrom": round(float(d.min()), 3)})
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    counts = {k: sum(1 for m in manifest if m["set"] == k) for k in ("drug", "organometallic", "noncovalent")}
    print(json.dumps(counts))


# ---- the official program ---------------------------------------------------------

FLOAT = r"(-?\d+\.\d+(?:[EeDd][+-]?\d+)?)"


def parse_official(directory: Path, stem: str, stdout: str):
    def last(pattern):
        hits = re.findall(pattern, stdout, re.M)
        return float(hits[-1].replace("D", "E")) if hits else None

    out = {
        "core_increment_eh": last(r"^core increment energy\s+" + FLOAT),
        "dispersion_eh": last(r"^dispersion energy\s+" + FLOAT),
        "electronic_eh": last(r"^electronic energy\s+" + FLOAT),
        "total_eh": last(r"^total energy\s+" + FLOAT),
        "homo_lumo_gap_eh": last(r"HL-Gap\s+" + FLOAT + r"\s+Eh"),
        "normal_termination": "normal termination of xtb" in stdout,
    }
    # The reference prints one HL-Gap PER SPIN for an unrestricted run (the
    # summary line repeats the alpha one); gxtb-rs reports the overall gap
    # min(LUMO) - max(HOMO) over both spins. Keep the per-spin frontier
    # orbitals and compare the overall gap on that common definition.
    orbital = r"^\s*\d+\s+(?:\d+\.\d+\s+)?(-?\d+\.\d+)\s+-?\d+\.\d+\s+\((HOMO|LUMO)\)"
    frontier = re.findall(orbital, stdout, re.M)
    homos = [float(e) for e, kind in frontier if kind == "HOMO"]
    lumos = [float(e) for e, kind in frontier if kind == "LUMO"]
    if homos and lumos:
        out["homo_eh_per_spin"] = homos
        out["lumo_eh_per_spin"] = lumos
        out["homo_lumo_gap_per_spin_eh"] = [float(g) for g in re.findall(r"HL-Gap\s+" + FLOAT + r"\s+Eh", stdout)]
        out["homo_lumo_gap_eh"] = min(lumos) - max(homos)
    # The reference prints no "dispersion energy" line for some systems (Ar2);
    # then the total is increment + electronic and the field stays None.
    wavefunction = re.findall(r"^wavefunction\s+(\w+)", stdout, re.M)
    out["wavefunction"] = wavefunction[-1] if wavefunction else None
    fragments = re.findall(r"# atoms in fragment [\d/]+:\s+([\d\s]+)$", stdout, re.M)
    out["fragments_detected"] = len(fragments[-1].split()) if fragments else 1
    # "Atomic dipole moments": the molecular total line and |total| in au and Debye
    dip = re.findall(r"^\s+total\s+" + FLOAT + r"\s+" + FLOAT + r"\s+" + FLOAT + r"\s*$", stdout, re.M)
    if dip:
        out["dipole_au"] = [float(v) for v in dip[-1]]
    norm = re.findall(r"\|total\|\s+" + FLOAT + r"\s+" + FLOAT + r"\s+Debye", stdout)
    if norm:
        out["dipole_norm_au"] = float(norm[-1][0])
        out["dipole_debye"] = float(norm[-1][1])
    engrads = sorted(directory.glob("*.engrad"))
    engrad = engrads[0] if engrads else directory / f"{stem}.engrad"
    if engrad.exists():
        values = [line.split()[0] for line in engrad.read_text().splitlines()
                  if line.strip() and not line.startswith("#")]
        natoms = int(values[0])
        out["engrad_total_eh"] = float(values[1])
        g = [float(v) for v in values[2:2 + 3 * natoms]]
        out["gradient_eh_per_bohr"] = [g[3 * i:3 * i + 3] for i in range(natoms)]
    charges = directory / "charges"
    if charges.exists():
        out["charges"] = [float(line.split()[0]) for line in charges.read_text().splitlines() if line.strip()]
    return out


def run_official(directory: Path, xyz: Path, charge: int, uhf: int, extra: list[str]):
    directory.mkdir(parents=True, exist_ok=True)
    local = directory / xyz.name
    local.write_text(xyz.read_text())
    for stale in ["charges", "xtbopt.xyz", "xtbrestart"] + [p.name for p in directory.glob("*.engrad")]:
        (directory / stale).unlink(missing_ok=True)
    # `--uhf 0` switches the reference to its UNRESTRICTED formalism even for a
    # closed shell; gxtb-rs runs a singlet restricted, so the flag is passed only
    # for an open shell (measured: every run carried "wavefunction unrestricted").
    spin = ["--uhf", str(uhf)] if uhf else []
    command = [str(XTB), local.name, "--gxtb", "--chrg", str(charge)] + spin + ["--norestart"] + extra
    env = dict(os.environ, OMP_NUM_THREADS="2", OMP_STACKSIZE="1G")
    t0 = time.time()
    done = subprocess.run(command, cwd=directory, env=env, capture_output=True, text=True, timeout=7200)
    (directory / "official.out").write_text(done.stdout + done.stderr)
    return command, done.stdout + done.stderr, time.time() - t0


def geometry(mol: Mol):
    return {"symbols": mol.symbols, "angstrom": [[round(float(v), 10) for v in p] for p in mol.xyz]}


def run_one(entry, binary_sha):
    sid, cset = entry["id"], entry["set"]
    xyz = OUT / cset / f"{sid}.input.xyz"
    record_path = OUT / cset / f"{sid}.json"
    work = WORK / sid
    charge, uhf = entry["charge"], entry["uhf"]
    record = {k: entry[k] for k in ("id", "set", "name", "charge", "uhf", "source")}
    record["program"] = {
        "name": "xtb 6.7.1 (26dd68d) with --gxtb: g-xTB v2.0.1 (preliminary), grimme-lab/g-xtb release",
        "binary_sha256": binary_sha,
        "date": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
    }
    sp = ["--grad", "--acc", "0.001"]
    command, text, seconds = run_official(work / "sp_input", xyz, charge, uhf, sp)
    record["input"] = {"geometry": geometry(read_xyz(xyz)), "command": " ".join(command[1:]),
                       "seconds": round(seconds, 2)} | parse_official(work / "sp_input", xyz.stem, text)
    command, text, seconds = run_official(work / "opt", xyz, charge, uhf, ["--opt", "tight"])
    converged = "GEOMETRY OPTIMIZATION CONVERGED" in text
    record["optimization"] = {"command": " ".join(command[1:]), "converged": converged,
                              "seconds": round(seconds, 2),
                              "cycles": len(re.findall(r"CYCLE\s+\d+", text))}
    opt_xyz = work / "opt" / "xtbopt.xyz"
    if opt_xyz.exists():
        optimized = OUT / cset / f"{sid}.optimized.xyz"
        optimized.write_text(opt_xyz.read_text())
        command, text, seconds = run_official(work / "sp_optimized", optimized, charge, uhf, sp)
        record["optimized"] = {"geometry": geometry(read_xyz(optimized)), "command": " ".join(command[1:]),
                               "seconds": round(seconds, 2)} | parse_official(work / "sp_optimized", optimized.stem, text)
    record_path.write_text(json.dumps(record, indent=1) + "\n")
    status = "ok" if record["input"].get("total_eh") is not None else "NO-ENERGY"
    return f"{sid}: {status} opt_converged={converged} E_in={record['input'].get('total_eh')}"


def step_run(args):
    manifest = json.loads((OUT / "manifest.json").read_text())
    if args.only:
        manifest = [m for m in manifest if m["id"] in args.only or m["set"] in args.only]
    binary_sha = hashlib.sha256(XTB.read_bytes()).hexdigest()
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        for line in pool.map(lambda e: run_one(e, binary_sha), manifest):
            print(line, flush=True)


# ---- gxtb-rs against the records ------------------------------------------------------

RS_TERM = re.compile(r"^(increment|dispersion|total)\s*=\s*" + FLOAT, re.M)


def run_gxtb_rs(xyz: Path, charge: int, uhf: int):
    command = [str(GXTB_RS), str(xyz), "--charge", str(charge), "--uhf", str(uhf),
               "--scf-energy-tol", "1e-11", "--scf-density-tol", "1e-9", "--scf-residual-tol", "1e-9"]
    env = dict(os.environ, DIAG_PRINT_CHARGES="1", RAYON_NUM_THREADS="2")
    done = subprocess.run(command, capture_output=True, text=True, env=env, timeout=7200)
    text = done.stdout
    terms = {k: float(v) for k, v in RS_TERM.findall(text)}
    out = {"exit": done.returncode, "error": done.stderr.strip().splitlines()[-1:] if done.returncode else []}
    if {"increment", "dispersion", "total"} <= terms.keys():
        out.update(core_increment_eh=terms["increment"], dispersion_eh=terms["dispersion"],
                   total_eh=terms["total"],
                   electronic_eh=terms["total"] - terms["increment"] - terms["dispersion"])
    block = re.search(r"^gradient\n((?:\s+\d+\s+\S+\s+\S+\s+\S+\n)+)", text, re.M)
    if block:
        out["gradient_eh_per_bohr"] = [[float(v) for v in line.split()[1:4]]
                                       for line in block.group(1).splitlines()]
    gap = re.search(r"^homo_lumo_gap\s*=\s*" + FLOAT + " Eh", text, re.M)
    if gap:
        out["homo_lumo_gap_eh"] = float(gap.group(1))
    dip = re.search(r"^dipole_au\s*=\s*" + FLOAT + r"\s+" + FLOAT + r"\s+" + FLOAT, text, re.M)
    if dip:
        out["dipole_au"] = [float(v) for v in dip.groups()]
    charges = re.search(r"converged_charges = \[([^\]]*)\]", done.stderr)
    if charges:
        out["charges"] = [float(v) for v in charges.group(1).split(",")]
    return out


# Bars fixed BEFORE the first comparison was run (2026-09-27).
BARS = {"core_increment_eh": 1e-9, "dispersion_eh": 1e-9, "electronic_eh": 1e-6, "total_eh": 1e-6,
        "gradient_eh_per_bohr": 1e-5, "charges": 1e-4, "homo_lumo_gap_eh": 1e-5}


def compare_block(ref, ours):
    row = {}
    for key, bar in BARS.items():
        if ref.get(key) is None:
            row[key] = {"status": "reference_unavailable", "pass": None}
            continue
        if ours.get(key) is None:
            row[key] = {"status": "calculation_unavailable", "pass": False}
            continue
        a, b = np.asarray(ref[key], float), np.asarray(ours[key], float)
        if a.shape != b.shape:
            row[key] = {"status": "shape_mismatch", "pass": False, "error": f"shape {a.shape} vs {b.shape}"}
            continue
        diff = float(np.max(np.abs(a - b)))
        row[key] = {"status": "match" if diff <= bar else "mismatch", "max_abs_diff": diff, "bar": bar, "pass": diff <= bar}
    if ref.get("dipole_au") is not None and ours.get("dipole_au") is not None:
        # the official dipole is about its own origin choice; compare the norm
        row["dipole_norm_au"] = {"max_abs_diff": abs(float(np.linalg.norm(ref["dipole_au"]))
                                                     - float(np.linalg.norm(ours["dipole_au"])))}
    return row


def comparison_status(result):
    """Missing official labels are excluded; missing calculations never pass."""
    excluded, problems = [], []
    for geometry in ("input", "optimized"):
        block = result.get(geometry)
        if block is None:
            excluded.append(f"{geometry}:reference_unavailable")
            continue
        if block.get("gxtb_rs", {}).get("exit") != 0:
            problems.append(f"{geometry}:calculation_unavailable")
        for term in BARS:
            item = block.get("comparison", {}).get(term)
            if item is None or item.get("status") == "reference_unavailable":
                excluded.append(f"{geometry}.{term}:reference_unavailable")
            elif item.get("pass") is not True:
                problems.append(f"{geometry}.{term}:{item.get('status', 'unresolved')}")
    status = "UNRESOLVED" if problems else "PASS_AVAILABLE" if excluded else "PASS"
    return {"status": status, "excluded": excluded, "problems": problems}


def compare_one(entry):
    sid, cset = entry["id"], entry["set"]
    record = json.loads((OUT / cset / f"{sid}.json").read_text())
    result = {"id": sid, "set": cset, "name": entry["name"]}
    for key, suffix in (("input", "input"), ("optimized", "optimized")):
        if key not in record:
            continue
        xyz = OUT / cset / f"{sid}.{suffix}.xyz"
        ours = run_gxtb_rs(xyz, entry["charge"], entry["uhf"])
        result[key] = {"gxtb_rs": ours, "comparison": compare_block(record[key], ours)}
    return result


def step_compare(args):
    manifest = json.loads((OUT / "manifest.json").read_text())
    if args.only:
        manifest = [m for m in manifest if m["id"] in args.only or m["set"] in args.only]
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        results = list(pool.map(compare_one, manifest))
    stamp = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
    rs_sha = hashlib.sha256(GXTB_RS.read_bytes()).hexdigest()
    (OUT / "comparison.json").write_text(json.dumps({"bars": BARS, "date": stamp, "gxtb_rs": str(GXTB_RS),
                                                      "gxtb_rs_sha256": rs_sha,
                                                      "results": results}, indent=1) + "\n")
    for r in results:
        summary = comparison_status(r)
        details = summary["problems"] + summary["excluded"]
        print(f"{r['id']}: {summary['status']}" + (" " + "; ".join(details) if details else ""), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=["fetch", "build", "run", "compare"])
    parser.add_argument("--only", nargs="*")
    parser.add_argument("--jobs", type=int, default=3)
    args = parser.parse_args()
    {"fetch": step_fetch, "build": step_build, "run": step_run, "compare": step_compare}[args.step](args)


if __name__ == "__main__":
    main()
