# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of gxtb-rs.
"""Reproduce the scalar ECP reference integrals using PySCF's native ECP engine.

Reference energies are in hartree, coordinates in bohr and exponents in
bohr^-2. PySCF's p order is x, y, z. gxtb-rs uses y, z, x. The higher
real harmonics have the same -l to +l order in the two packages.
"""

import numpy as np
from generate_ionic_semicore import ROOT, load_ecps
from pyscf import gto, lib
from pyscf.data.elements import ELEMENTS


def main():
    lib.num_threads(1)
    ecps = load_ecps()
    output = ROOT / "tests" / "fixtures" / "ionic_core"
    output.mkdir(exist_ok=True, parents=True)
    atom = []
    for z in range(11, 104):
        symbol = ELEMENTS[z]
        basis = [[lval, [0.8, 1.0]] for lval in range(4)]
        mol = gto.M(
            atom=[(symbol, [0.0] * 3)],
            unit="Bohr",
            basis={symbol: basis},
            ecp={symbol: ecps[z]},
            charge=z - ecps[z][0],
            verbose=0,
        )
        mat = mol.intor("ECPscalar")
        atom.append(
            [z, ecps[z][0], *(mat[lval * lval, lval * lval] for lval in range(4))]
        )
    np.savetxt(output / "atomic.tsv", atom, fmt=["%d", "%d", *(["%.15e"] * 4)])
    # Use non-coplanar displacements and all magnetic sublevels. Sc has a
    # nonzero local ECP; U contains a g-projector in addition to s,p,d,f.
    for z in [21, 92]:
        sym = ELEMENTS[z]
        mol = gto.M(
            atom=[
                (sym, [0.0, 0.0, 0.0]),
                ("X-H", [0.43, -0.62, 0.81]),
                ("X-He", [-0.74, 0.26, 0.57]),
            ],
            unit="Bohr",
            verbose=0,
            basis={
                sym: [[0, [0.8, 1.0]]],
                "X-H": [[1, [1.1, 1.0]], [2, [0.65, 1.0]]],
                "X-He": [[3, [0.48, 1.0]]],
            },
            ecp={sym: ecps[z]},
            charge=z - ecps[z][0],
        )
        perm = np.r_[0, 2, 3, 1, np.arange(4, 16)]
        np.savetxt(
            output / f"displaced_{z}.tsv",
            mol.intor("ECPscalar")[np.ix_(perm, perm)],
            fmt="%.15e",
        )
    # Every ERI for one s/p/d/f primitive shell, transformed to the gxtb
    # component order. Two dense spin densities exercise nonspherical J and K.
    mol = gto.M(
        atom="He 0 0 0",
        unit="Bohr",
        verbose=0,
        basis={"He": [[l, [float(0.44 + 0.21 * l), 1.0]] for l in range(4)]},
    )
    perm = np.r_[0, 2, 3, 1, np.arange(4, 16)]
    eri = mol.intor("int2e")[np.ix_(perm, perm, perm, perm)]
    idx = np.arange(1, 17, dtype=float)
    d = np.cos(0.17 * (idx[:, None] + idx[None, :]))
    spin = np.sin(0.23 * (idx[:, None] + idx[None, :]))
    f = np.einsum("ijkl,kl->ij", eri, d) - np.einsum("ikjl,kl->ij", eri, spin)
    np.savetxt(output / "atomic_jk.tsv", f, fmt="%.15e")
    centers = [(0, 0, 0), (0.4, 0.2, -0.6), (0.2, -0.7, 0.3), (-0.5, 0.1, 0.8)]
    labels = [f"He{i}" for i in range(4)]
    mol = gto.M(
        atom=list(zip(labels, centers, strict=True)),
        unit="Bohr",
        verbose=0,
        basis={s: [[3, [0.4 + 0.1 * i, 1.0]]] for i, s in enumerate(labels)},
    )
    quartet = mol.intor_by_shell("int2e_sph", (0, 1, 2, 3))
    np.savetxt(output / "four_center_ffff.tsv", quartet.reshape(-1, 7), fmt="%.15e")


if __name__ == "__main__":
    main()
