# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of gxtb-rs.
"""An NN-xTB model that reads charges and spins, from Python and ASE."""

from pathlib import Path

import numpy as np
import pytest
from ase import Atoms
from gxtb_rs import gxtb_native
from gxtb_rs.gxtb_ase import Bohr, GxTB, Hartree

MODEL = str(Path(__file__).resolve().parents[2] / "tests/fixtures/nn/density-v008.gxnn")
TIGHT = {"scf_energy_tol": 1e-11, "scf_density_tol": 1e-9}
NUMBERS = [8, 1, 1]
POSITIONS = np.array([[0.02, 0.0, -0.14], [0.1, 1.49, 1.137], [0.0, -1.45, 1.10]])


@pytest.mark.parametrize(("charge", "uhf"), [(0, 0), (1, 1)])
def test_forces_are_the_slope_of_the_energy(charge: int, uhf: int) -> None:
    native = gxtb_native.single_point(
        NUMBERS, POSITIONS, charge=charge, uhf=uhf, nn_model=MODEL, **TIGHT
    )
    assert abs(native["energy_breakdown"]["nn_density"]) > 1e-5

    def atoms(shift: float = 0.0) -> Atoms:
        positions = POSITIONS * Bohr
        positions[1, 1] += shift
        out = Atoms(numbers=NUMBERS, positions=positions)
        out.calc = GxTB(nn_model=MODEL, charge=charge, uhf=uhf, **TIGHT)
        return out

    here = atoms()
    assert abs(here.get_potential_energy() - native["energy"] * Hartree) < 1e-7
    step = 2e-3
    slope = (
        atoms(step).get_potential_energy() - atoms(-step).get_potential_energy()
    ) / (2 * step)
    assert abs(here.get_forces()[1, 1] + slope) < 2e-4


def test_the_hessian_is_symmetric_and_the_model_acts_on_it() -> None:
    model = gxtb_native.hessian_report(NUMBERS, POSITIONS, nn_model=MODEL)["hessian"]
    bare = gxtb_native.hessian_report(NUMBERS, POSITIONS)["hessian"]
    model, bare = np.array(model).reshape(9, 9), np.array(bare).reshape(9, 9)
    np.testing.assert_allclose(model, model.T, rtol=0, atol=1e-10)
    assert np.max(np.abs(model - bare)) > 1e-5


def test_plain_gxtb_has_no_such_term() -> None:
    plain = gxtb_native.single_point(NUMBERS, POSITIONS)
    assert "nn_density" not in plain["energy_breakdown"]
