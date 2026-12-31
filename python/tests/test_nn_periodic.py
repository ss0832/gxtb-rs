# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of gxtb-rs.
"""NN-xTB in a cell from Python and ASE: energy, forces, stress, relaxation."""

from pathlib import Path

import numpy as np
from ase import Atoms
from gxtb_rs import gxtb_native
from gxtb_rs.gxtb_ase import Bohr, GxTB, Hartree

MODEL = str(Path(__file__).resolve().parents[2] / "tests/fixtures/nn/mace-v003.gxnn")
TIGHT = {"scf_energy_tol": 1e-11, "scf_density_tol": 1e-9}
NUMBERS = [8, 1, 1]
POSITIONS = np.array([[0.0, 0.05, 0.0], [1.43, 0.1, 1.11], [-1.38, -0.05, 1.16]])
# Wide enough that each SCF is cheap: this model shifts the basis, so a force or
# a stress in a cell costs 42 of them.
CELL = np.array([[9.0, 0.0, 0.0], [0.3, 9.1, 0.0], [-0.2, 0.25, 8.9]])


def crystal() -> Atoms:
    return Atoms(
        numbers=NUMBERS, positions=POSITIONS * Bohr, cell=CELL * Bohr, pbc=True
    )


def test_native_and_ase_share_one_nn_surface_in_a_cell() -> None:
    native = gxtb_native.periodic_single_point(
        NUMBERS, POSITIONS, CELL, forces=True, stress=True, nn_model=MODEL, **TIGHT
    )
    bare = gxtb_native.periodic_single_point(
        NUMBERS, POSITIONS, CELL, forces=True, stress=True, **TIGHT
    )
    energy_only = gxtb_native.periodic_single_point(
        NUMBERS, POSITIONS, CELL, nn_model=MODEL, **TIGHT
    )
    assert bare["nn_force_correction_max"] is None
    assert native["nn_force_correction_max"] > 0.0
    assert abs(native["energy"] - energy_only["energy"]) < 1e-9
    assert abs(native["energy"] - bare["energy"]) > 1e-8
    assert np.max(np.abs(native["forces"] - bare["forces"])) > 1e-8

    atoms = crystal()
    atoms.calc = GxTB(nn_model=MODEL, **TIGHT)
    np.testing.assert_allclose(
        atoms.get_forces(), native["forces"] * (Hartree / Bohr), rtol=0, atol=1e-6
    )
    voigt = native["stress"][[0, 1, 2, 1, 0, 0], [0, 1, 2, 2, 2, 1]]
    np.testing.assert_allclose(
        atoms.get_stress(), voigt * (Hartree / Bohr**3), rtol=0, atol=1e-7
    )
    assert abs(atoms.get_potential_energy() - native["energy"] * Hartree) < 1e-7


def test_forces_and_stress_differentiate_the_ase_energy() -> None:
    atoms = crystal()
    atoms.calc = GxTB(nn_model=MODEL, **TIGHT)
    forces, stress = atoms.get_forces(), atoms.get_stress(voigt=False)

    def energy(shift: float = 0.0, strain: float = 0.0) -> float:
        moved = crystal()
        moved.positions[1, 0] += shift
        moved.set_cell(moved.cell[:] * (1.0 + strain), scale_atoms=True)
        moved.calc = GxTB(nn_model=MODEL, **TIGHT)
        return moved.get_potential_energy()

    step = 2e-3
    slope = (energy(shift=step) - energy(shift=-step)) / (2 * step)
    assert abs(forces[1, 0] + slope) < 2e-4
    strain = 5e-4
    work = (energy(strain=strain) - energy(strain=-strain)) / (2 * strain)
    assert abs(np.trace(stress) * atoms.get_volume() - work) < 5e-3


def test_relaxation_lowers_the_nn_energy() -> None:
    relaxed = gxtb_native.optimize_periodic(
        NUMBERS, POSITIONS, CELL, nn_model=MODEL, max_iterations=1
    )
    start = gxtb_native.periodic_single_point(NUMBERS, POSITIONS, CELL, nn_model=MODEL)
    assert relaxed["energy"] < start["energy"]
    again = GxTB(nn_model=MODEL)
    result = again.optimize_periodic(crystal(), max_iterations=1)
    assert np.isfinite(result["energy"])
