# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of gxtb-rs.
"""Independent parent and attached-electron spectra for alkali-like atoms.

PySCF evaluates all Gaussian integrals. scipy.linalg diagonalizes the Fock
operator and forms null spaces. Only the ordinary parent/ion g-xTB orbitals
(Molden) and total energies (hartree) are supplied by the program under test.
The initial state must have one unpaired electron outside closed semicore
shells. Transition dipoles are in e bohr and oscillator strengths dimensionless.
"""

import argparse
import re
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from generate_ionic_semicore import ROOT, load_ecps
from pyscf import gto, lib, scf
from pyscf.data.elements import ELEMENTS
from scipy.linalg import eigh, null_space


def atomic_valence(binary, directory, z, charge, spin):
    xyz = directory / "atom.xyz"
    xyz.write_text(f"1\natom\n{ELEMENTS[z]} 0 0 0\n", encoding="ascii")
    wf = directory / "state.molden"
    out = subprocess.run(
        [
            binary,
            str(xyz),
            "--params",
            str(ROOT / "data/parameters"),
            "--charge",
            str(charge),
            "--uhf",
            str(spin),
            "--molden",
            str(wf),
        ],
        text=True,
        capture_output=True,
        check=True,
    ).stdout
    energy = float(re.search(r"^total = (.*)$", out, re.MULTILINE)[1])
    lines = iter(wf.read_text().split("[GTO]")[1].split("[")[0].splitlines())
    shells = []
    for line in lines:
        fields = line.split()
        if fields and fields[0] in {"s", "p", "d", "f"}:
            shells.append(
                [
                    "spdf".index(fields[0]),
                    *[
                        list(map(float, next(lines).split()))
                        for _ in range(int(fields[1]))
                    ],
                ]
            )
    if spin:
        from pyscf.tools import molden

        parent, _, orbitals, occupations, _, _ = molden.load(str(wf), verbose=0)
        active = orbitals[0][:, 0]
        if np.count_nonzero(occupations[0]) != 1 or np.count_nonzero(occupations[1]):
            raise ValueError("reference requires one active alpha electron")
        active /= np.sqrt(active @ parent.intor("int1e_ovlp") @ active)
        return energy, shells, parent, active
    return energy, shells, None, None


def molecule(z, ecp, shells):
    labels = [ELEMENTS[z]] + [f"X-H{i + 1}" for i in range(len(shells) - 1)]
    return gto.M(
        atom=[(s, [0, 0, 0]) for s in labels],
        unit="Bohr",
        verbose=0,
        basis={s: [g] for s, g in zip(labels, shells, strict=True)},
        ecp={labels[0]: ecp},
        charge=z - ecp[0],
    )


def spectrum(binary, z, charge, layers):
    with tempfile.TemporaryDirectory() as tmp:
        en, _, parent, active = atomic_valence(binary, Path(tmp), z, charge, 1)
        ei, ion, _, _ = atomic_valence(binary, Path(tmp), z, charge + 1, 0)
    ecps = load_ecps()
    core = []
    for s in (ROOT / "data/ionic_core/semicore.tsv").read_text().splitlines()[1:]:
        v = s.split()
        if int(v[0]) == z:
            core.append(
                [
                    int(v[1]),
                    *[list(map(float, v[i : i + 2])) for i in range(4, len(v), 2)],
                ]
            )
    diffuse = [[l, [0.75 / 2.5**j, 1.0]] for j in range(layers) for l in [0, 1]]
    mol = molecule(z, ecps[z], ion + core + diffuse)

    start = sum(2 * g[0] + 1 for g in ion)
    nc = sum(2 * g[0] + 1 for g in core)
    s = mol.intor("int1e_ovlp")
    c = np.eye(mol.nao_nr())[:, start : start + nc]
    if nc:
        v, u = eigh(c.T @ s @ c)
        c = c @ ((u / np.sqrt(v)) @ u.T)
    dens = c @ c.T
    j, k = scf.hf.get_jk(mol, dens)
    f = (
        mol.intor("int1e_kin")
        + mol.intor("int1e_nuc")
        + mol.intor("ECPscalar")
        + 2 * j
        - k
    )
    r = -mol.intor("int1e_r", comp=3)
    # Independent Löwdin orthogonalization followed by SVD null spaces.
    v, u = eigh(s)
    b = u[:, v > 1e-9] / np.sqrt(v[v > 1e-9])
    if nc:
        b = b @ null_space(c.T @ s @ b)
    e, t = eigh(b.T @ f @ b)
    orb = b @ t
    ni = np.count_nonzero(abs(e - e[0]) < 1e-9)
    gaps = e[ni:] - e[0]
    dip = np.einsum("ik,dij,ja->kad", orb[:, :ni], r, orb[:, ni:])
    osc = (2 / 3) * gaps * np.sum(dip * dip, axis=(0, 2)) / ni
    cross = (active @ gto.intor_cross("int1e_ovlp", parent, mol))[None, :]
    # Remove the frozen atomic core from the neutral active orbital.
    cproj = c @ (c.T @ cross.T)
    g = 1.0 - float((cross @ cproj).item())
    direction = (cross - cproj.T @ s) / np.sqrt(g)
    q = b @ null_space(direction @ b)
    ep, tp = eigh(q.T @ f @ q)
    ex = ep + ei - en
    mup = -np.einsum(
        "i,dij->dj", active, gto.intor_cross("int1e_r", parent, mol, comp=3)
    )[:, None, :] / np.sqrt(g)
    mup -= np.einsum("ia,dij->daj", cproj, r) / np.sqrt(g)
    dp = np.einsum("dij,ja->ad", mup, q @ tp)
    fp = (2 / 3) * ex * np.sum(dp * dp, axis=1)
    return gaps, osc, ex, fp


def sodium_hydride(binary):
    """Singlet NaH to a doublet ion plus beta attachment, with one spectator alpha."""
    from pyscf.tools import molden

    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        xyz = directory / "NaH.xyz"
        xyz.write_text("2\nNaH\nNa 0 0 0\nH 0 0 3.57\n", encoding="ascii")
        states = []
        for charge in [0, 1]:
            wf = directory / f"NaH-{charge}.molden"
            report = subprocess.run(
                [
                    binary,
                    str(xyz),
                    "--bohr",
                    "--params",
                    str(ROOT / "data/parameters"),
                    "--charge",
                    str(charge),
                    "--uhf",
                    str(charge),
                    "--scf-energy-tol",
                    "1e-12",
                    "--scf-density-tol",
                    "1e-10",
                    "--scf-residual-tol",
                    "1e-10",
                    "--molden",
                    str(wf),
                ],
                check=True,
                capture_output=True,
                text=True,
            ).stdout
            energy = float(re.search(r"^total = (.*)$", report, re.MULTILINE)[1])
            mol, _, coeff, _, _, _ = molden.load(str(wf), verbose=0)
            states.append((mol, (coeff[0] if charge else coeff)[:, 0], energy))
    neutral, h, en = states[0]
    ion, beta, ei = states[1]
    geo = [(ion.atom_symbol(i), ion.atom_coord(i)) for i in range(ion.natm)]
    extras = [("X-H102", geo[0][1]), ("X-H103", geo[1][1])]
    diffuse = [[lval, [0.75, 1.0]] for lval in (0, 1)]
    ext = gto.M(
        atom=geo + extras,
        unit="Bohr",
        verbose=0,
        charge=1,
        spin=1,
        basis={**ion._basis, **{sym: diffuse for sym, _ in extras}},
        ecp={geo[0][0]: load_ecps()[11]},
    )
    s = ext.intor("int1e_ovlp")
    c = np.zeros(ext.nao_nr())
    c[: ion.nao_nr()] = beta
    c /= np.sqrt(c @ s @ c)
    h /= np.sqrt(h @ neutral.intor("int1e_ovlp") @ h)
    j, _ = scf.hf.get_jk(ext, np.outer(c, c))
    f = ext.intor("int1e_kin") + ext.intor("int1e_nuc") + ext.intor("ECPscalar") + j
    r = -ext.intor("int1e_r", comp=3)
    e, t = eigh(f, s)
    gaps = e[1:] - e[0]
    df = np.einsum("i,dij,ja->ad", t[:, 0], r, t[:, 1:])
    ff = (2 / 3) * gaps * np.sum(df * df, axis=1)
    sp = h @ gto.intor_cross("int1e_ovlp", neutral, ext)
    spectator = sp @ c
    q = null_space(sp[None, :])
    ep, tp = eigh(q.T @ f @ q, q.T @ s @ q)
    ex = ep + ei - en
    # S_beta=0 by construction. The alpha contribution to the one-body
    # matrix element therefore vanishes; the beta part has spectator S_alpha.
    dp = -spectator * np.einsum(
        "i,dij,ja->ad", h, gto.intor_cross("int1e_r", neutral, ext, comp=3), q @ tp
    )
    fp = (2 / 3) * ex * np.sum(dp * dp, axis=1)
    return np.c_[gaps, ff, ex, fp]


def f_block_spectra(binary):
    rows = []
    for z, charge in [(58, 3), (92, 5), (103, 16)]:
        gaps, osc, ex, fp = spectrum(binary, z, charge, 3)
        for branch, (energies, strengths) in enumerate(((gaps, osc), (ex, fp))):
            i = 0
            while i < min(8, len(energies)):
                end = i + np.count_nonzero(abs(energies[i:] - energies[i]) < 1e-9)
                rows.append(
                    (
                        z,
                        charge,
                        branch,
                        i,
                        end,
                        energies[i:end].mean(),
                        strengths[i:end].sum(),
                    )
                )
                i = end
    return rows


def main():
    lib.num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = []
    for z, charge in [(11, 0), (87, 0), (88, 1)]:
        for layers in (3, 6, 8):
            gaps, osc, ex, fp = spectrum(args.binary, z, charge, layers)
            for a in range(min(len(gaps), len(ex), 8)):
                rows.append([z, charge, layers, a, gaps[a], osc[a], ex[a], fp[a]])
    np.savetxt(args.output, rows, fmt=["%d"] * 4 + ["%.14e"] * 4)
    np.savetxt(
        args.output.with_name("f_block.tsv"),
        f_block_spectra(args.binary),
        fmt=["%d"] * 5 + ["%.14e"] * 2,
    )
    np.savetxt(
        args.output.with_name("nah.tsv"), sodium_hydride(args.binary), fmt="%.14e"
    )


if __name__ == "__main__":
    main()
