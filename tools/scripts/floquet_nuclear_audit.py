# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of gxtb-rs.
"""Reproduce every Cartesian SCC force and Hessian comparison in docs/floquet-validation.md."""

from __future__ import annotations

import argparse
import csv
import sys
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
from ase import Atoms
from ase.io import read
from gxtb_rs import floquet_scc
from gxtb_rs.gxtb_ase import Bohr


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--molecule", choices=("h2", "water"), default="h2")
    case = parser.parse_args().molecule
    if case == "water":
        atoms = read(Path(__file__).resolve().parents[2] / "data" / "water.xyz")
        if not isinstance(atoms, Atoms):
            raise ValueError("the water fixture must contain a single geometry")
        numbers, positions = atoms.numbers, atoms.positions / Bohr
        settings: dict[str, Any] = {
            "field": 3e-4,
            "cutoff": 2,
            "samples": 13,
            "ramp_steps": 2,
            "tolerance": 1e-12,
            "max_iterations": 90,
            "harmonic_order": 0,
        }
    else:
        numbers = np.array([1, 1])
        positions = np.array([[0.0, 0.0, 0.0], [0.23, 0.34, 1.4]])
        settings = {
            "field": 0.01,
            "cutoff": 4,
            "samples": 25,
            "ramp_steps": 4,
            "tolerance": 2e-12,
            "max_iterations": 120,
            "harmonic_order": 3,
        }
    molecular_action = partial(
        floquet_scc,
        numbers,
        omega=0.12,
        polarization=[1.0, 2.0, 3.0],
        **settings,
        mixing=0.5,
        etemp=0.0,
        scf_energy_tol=1e-12,
        scf_density_tol=1e-10,
        scf_residual_tol=1e-10,
        nuclear_gradient=True,
    )
    steps = np.array([0.016, 0.008, 0.004, 0.002])
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        [
            "kernel",
            "quantity",
            "first",
            "second",
            "analytic",
            *(f"h={step}" for step in steps),
            "richardson",
            "error",
            "order",
            "prefactor",
            "r_squared",
        ]
    )
    for kernel in ("full_complex", "real_symmetric"):
        central = molecular_action(
            positions=positions, kernel=kernel, nuclear_hessian=True
        )
        gradients = np.asarray(central["nuclear_gradient"]).ravel()
        hessian = np.asarray(central["nuclear_hessian"])
        for i, basis in enumerate(np.eye(positions.size)):
            direction = basis.reshape(positions.shape)
            differences = []
            for step in steps:
                lo = molecular_action(
                    positions=positions - step * direction, kernel=kernel
                )
                hi = molecular_action(
                    positions=positions + step * direction, kernel=kernel
                )
                de = hi["total_quasienergy"] - lo["total_quasienergy"]
                dg = hi["nuclear_gradient"] - lo["nuclear_gradient"]
                differences.append(np.r_[de, dg.ravel()] / (2 * step))
            estimates = np.asarray(differences)
            exact = np.r_[gradients[i], hessian[i]]
            extrapolation = (4 * estimates[-1] - estimates[-2]) / 3
            for j, measured in enumerate(estimates.T):
                errors = np.abs(measured - exact[j])
                fit: list[float | str] = ["", "", ""]
                if np.all(errors > np.finfo(float).eps):
                    x, y = np.log(steps), np.log(errors)
                    slope, offset = np.polyfit(x, y, 1)
                    ss = np.sum((y - np.mean(y)) ** 2)
                    if ss > 0:
                        fit = [
                            slope,
                            np.exp(offset),
                            1 - np.sum((y - slope * x - offset) ** 2) / ss,
                        ]
                writer.writerow(
                    [
                        kernel,
                        "hessian" if j else "gradient",
                        i,
                        j - 1 if j else "",
                        exact[j],
                        *measured,
                        extrapolation[j],
                        extrapolation[j] - exact[j],
                        *fit,
                    ]
                )


if __name__ == "__main__":
    main()
