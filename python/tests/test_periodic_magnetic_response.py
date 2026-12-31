# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of gxtb-rs.
"""Uniform-field responses of a crystal through the shared entry points."""

import numpy as np
import pytest
from ase import Atoms
from gxtb_rs import gxtb_native
from gxtb_rs.gxtb_ase import Bohr, GxTB, Hartree

NUMBERS = np.array([1, 1], dtype=np.int64)
POSITIONS = np.array([[0.12, -0.04, 0.01], [1.35, 0.31, 0.45]])
CELL = np.array([[5.6, 0.0, 0.0], [0.4, 5.9, 0.0], [-0.3, 0.5, 6.3]])
MESH = (2, 2, 1)
SCF = {"scf_energy_tol": 1e-12, "scf_density_tol": 1e-10, "scf_residual_tol": 1e-10}


@pytest.fixture
def crystal():
    atoms = Atoms(numbers=NUMBERS, positions=POSITIONS * Bohr, cell=CELL * Bohr, pbc=True)
    atoms.calc = GxTB(kpts=MESH, **SCF)
    return atoms


def test_susceptibility_and_fourth_response(crystal):
    chi = gxtb_native.magnetizability(NUMBERS, POSITIONS, cell=CELL, kpoints=MESH, **SCF)
    fourth = gxtb_native.hypermagnetizability(NUMBERS, POSITIONS, cell=CELL, kpoints=MESH, **SCF)
    assert chi["converged"] and fourth["converged"]
    np.testing.assert_allclose(chi["chi"], np.transpose(chi["chi"]), atol=1e-14)
    np.testing.assert_allclose(crystal.calc.get_magnetizability(crystal)["chi"], chi["chi"], rtol=1e-6)
    np.testing.assert_allclose(fourth["magnetizability"], chi["chi"], rtol=5e-2, atol=1e-6)


def test_shieldings_belong_to_the_primitive_cell(crystal):
    native = gxtb_native.nmr_shieldings(NUMBERS, POSITIONS, cell=CELL, kpoints=MESH, **SCF)
    assert native["converged"] and len(native["atoms"]) == 2
    ase = crystal.calc.get_nmr_shieldings(crystal)
    for a, b in zip(native["atoms"], ase["atoms"], strict=True):
        np.testing.assert_allclose(a["sigma_ppm"], b["sigma_ppm"], rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("method", ["tda", "rpa"])
def test_faraday_terms_of_vertical_excitations(crystal, method):
    native = gxtb_native.mcd(
        NUMBERS, POSITIONS, n_states=4, method=method, cell=CELL, kpoints=MESH, **SCF,
    )
    ase = crystal.calc.get_mcd(crystal, n_states=4, method=method)
    assert native["converged"] and len(native["states"]) == 4
    assert max(abs(line["faraday_b"]) for line in native["states"]) > 1e-6
    for a, b in zip(native["states"], ase["states"], strict=True):
        assert a["omega"] * Hartree == pytest.approx(b["omega"], abs=1e-6)
        assert a["faraday_b"] == pytest.approx(b["faraday_b"], rel=1e-5, abs=1e-9)


def test_the_susceptibility_derivative_is_that_of_the_primitive_cell(crystal):
    native = gxtb_native.magnetizability_gradient(NUMBERS, POSITIONS, cell=CELL, kpoints=MESH, **SCF)
    assert native["converged"]
    derivative = np.asarray(native["derivative"])
    assert derivative.shape == (2, 3, 3, 3)
    np.testing.assert_allclose(derivative.sum(axis=0), 0.0, atol=1e-12)
    ase = crystal.calc.get_magnetizability_gradient(crystal)
    np.testing.assert_allclose(ase["derivative"], derivative, rtol=1e-5, atol=1e-10)


def test_the_susceptibility_derivative_matches_differences():
    # A loose crystal, whose density is negligible at the edge of the mesh.
    arguments = {"cell": 2.0 * CELL, "kpoints": (2, 1, 1), **SCF}
    derivative = np.asarray(
        gxtb_native.magnetizability_gradient(NUMBERS, POSITIONS, **arguments)["derivative"]
    )
    step = np.zeros((2, 3))
    step[1, 0] = 5e-3
    chi = [
        np.asarray(gxtb_native.magnetizability(NUMBERS, POSITIONS + sign * step, **arguments)["chi"])
        for sign in (1, -1)
    ]
    size = np.abs(derivative).max()
    np.testing.assert_allclose(derivative[1, 0], (chi[0] - chi[1]) / 1e-2, atol=1e-2 * size)


@pytest.mark.parametrize("method", ["tda", "rpa"])
def test_rotatory_strengths_of_vertical_excitations(crystal, method):
    arguments = {"n_states": 4, "method": method}
    native = gxtb_native.td_ecd_giao(
        NUMBERS, POSITIONS, cell=CELL, kpoints=MESH, **arguments, **SCF,
    )
    ase = crystal.calc.get_td_ecd_giao(crystal, **arguments)
    assert native["converged"] and len(native["states"]) == 4
    for a, b in zip(native["states"], ase["states"], strict=True):
        assert a["omega"] * Hartree == pytest.approx(b["omega"], abs=1e-6)
        assert a["rotatory_length_giao"] == pytest.approx(b["rotatory_length_giao"], abs=1e-6)
        assert np.isfinite(a["rotatory_derivative"])


def test_a_mesh_needs_a_cell():
    with pytest.raises(ValueError, match="kpoints needs a cell"):
        gxtb_native.magnetizability(NUMBERS, POSITIONS, kpoints=MESH)
