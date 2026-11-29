# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of gxtb-rs.
"""Generate the extra closed shells between q-vSZP ECPs and g-xTB cores.

PySCF 2.15.1, doi:10.1063/5.0006074, supplies integrals and spherical-atom RHF.
All lengths are bohr and all energies are hartree. The orbital expansion is
in normalized spherical Gaussian primitives. No empirical target enters the
calculation. Use one BLAS/OpenMP thread for reproducibility.
"""

import argparse
import hashlib
from pathlib import Path

import numpy as np
from pyscf import gto, lib
from pyscf.data.elements import ELEMENTS
from pyscf.scf.atom_hf import AtomSphAverageRHF

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "data" / "ionic_core" / "qvszp" / "ecpq"
HASH = "ebe39d9a8cd8d33f91cc209b51b95a3db32aed4f4e3c027113b555fba5b497e6"


def load_ecps():
    raw = INPUT.read_bytes()
    if hashlib.sha256(raw).hexdigest() != HASH:
        raise ValueError("unexpected q-vSZP ECP hash")
    result = {}
    for entry in raw.decode("ascii").split("*"):
        lines = entry.strip().splitlines()
        if not lines:
            continue
        z = int(lines[0])
        ncore = int(lines[1].split()[2])
        channels = []
        for line in lines[2:]:
            tokens = line.split()
            if len(tokens) == 1:
                lval = "spdfgh".index(tokens[0][0]) if "-" in tokens[0] else -1
                channels.append([lval, [[] for _ in range(7)]])
            else:
                coeff, n, expnt = tokens
                if float(coeff):
                    channels[-1][1][int(n)].append([float(expnt), float(coeff)])
        result[z] = [ncore, channels]
    return result


def atom(z, ecp, radial):
    # Restore 4s4p4d5s5p or 5s5p5d6s6p outside the f-block ECP.
    # Fr and Ra need just 6s6p outside their 78-electron core.
    occupied = (1, 1) if z in (87, 88) else (2, 2, 1)
    count = sum(2 * (2 * lval + 1) * occ for lval, occ in enumerate(occupied))
    sym = ELEMENTS[z]
    # The public basis is ordered by angular momentum, then input shell order.
    basis = [[lval, [float(a), 1.0]] for lval in range(len(occupied)) for a in radial]
    mol = gto.M(
        atom=[(sym, (0, 0, 0))],
        basis={sym: basis},
        ecp={sym: ecp},
        charge=z - ecp[0] - count,
        spin=0,
        verbose=0,
        unit="Bohr",
    )
    solver = AtomSphAverageRHF(mol)
    solver.conv_tol = 2e-12
    solver.conv_tol_grad = 5e-9
    solver.max_cycle = 150
    # eig() groups all m partners before the next radial root.
    occ_vec = []
    for lval, nocc in enumerate(occupied):
        block = np.zeros((len(radial), 2 * lval + 1))
        block[:nocc] = 2
        occ_vec.extend(block.ravel())
    solver.get_occ = lambda *args: np.array(occ_vec)
    solver.kernel(dm0=solver.get_init_guess(key="1e"))

    def stationarity():
        # AtomSphAverageRHF supplies a zero gradient for arbitrary fractional
        # occupations. These cores are integer closed shells, so compute the
        # physical occupied/virtual Fock block explicitly in the MO metric.
        fock = solver.get_hcore() + solver.get_veff(dm=solver.make_rdm1())
        occ = solver.mo_occ > 0
        grad = solver.mo_coeff[:, ~occ].T @ fock @ solver.mo_coeff[:, occ]
        return float(np.max(np.abs(grad), initial=0.0))

    residual = stationarity()
    if not solver.converged or residual > 1e-7:
        # Near float64 precision a large absolute total energy can oscillate
        # in its last few digits while the occupied projector is stationary.
        # Still require a small orbital gradient, independently of the energy.
        solver.conv_tol = max(2e-12, np.finfo(float).eps * mol.nao * abs(solver.e_tot))
        solver.get_grad = lambda coeff, occupations, fock: (
            coeff[:, occupations == 0].T @ fock @ coeff[:, occupations > 0]
        ).ravel()
        solver.kernel(dm0=solver.make_rdm1())
        residual = stationarity()
    if not solver.converged or residual > 1e-7:
        raise ValueError(
            f"atomic semicore SCF failed for Z={z}, occupied/virtual residual {residual:.3e} Eh"
        )
    shells = []
    start = 0
    for lval, nocc in enumerate(occupied):
        width = 2 * lval + 1
        rows = start + width * np.arange(len(radial))
        for root in range(nocc):
            column = start + width * root
            coeffs = solver.mo_coeff[rows, column].copy()
            coeffs *= np.sign(coeffs[np.argmax(np.abs(coeffs))])
            shells.append((lval, solver.mo_energy[column], coeffs))
        start += width * len(radial)
    return solver.e_tot, shells


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--radial-size", type=int, default=19)
    args = parser.parse_args()
    lib.num_threads(1)
    # Use a common log mesh, not an element-dependent optimized fit. The outer
    # and inner limits are held fixed when studying discretization convergence.
    radial = np.geomspace(160.0, 0.025, args.radial_size)
    ecps = load_ecps()
    lines = [
        "# Z l atomic_RHF_energy_Eh orbital_energy_Eh exponent_bohr^-2 coefficient"
    ]
    for z in [*range(58, 72), *range(87, 104)]:
        energy, shells = atom(z, ecps[z], radial)
        for lval, orbital_energy, coeff in shells:
            lines.append(
                f"{z} {lval} {energy:.16e} {orbital_energy:.16e} "
                + " ".join(
                    f"{a:.16e} {c:.16e}" for a, c in zip(radial, coeff, strict=True)
                )
            )
    args.output.write_text("\n".join(lines) + "\n", encoding="ascii")


if __name__ == "__main__":
    main()
