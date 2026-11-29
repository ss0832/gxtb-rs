# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of gxtb-rs.
"""Projected direct orbital shielding on the public bulk LiH paths."""

import os

import numpy as np
import pytest
from ase import Atoms
from gxtb_rs import gxtb_native, gxtb_rs
from gxtb_rs.gxtb_ase import Bohr, GxTB
from test_response_diagnostics import cli_response

NUMBERS = np.array([3, 1], dtype=np.int64)
POSITIONS = np.array([[0.0, 0.0, 0.0], [1.9, 0.35, -0.24]])
CELL = np.array([[5.3, 0.0, 0.0], [0.21, 5.5, 0.0], [-0.15, 0.32, 5.9]])


@pytest.mark.skipif(os.getenv("GXTB_API_SLOW") != "1", reason="periodic shielding adjoints")
@pytest.mark.parametrize("grid", [(1, 1, 1), (2, 1, 1)])
def test_projected_direct_nmr_public_surfaces(grid, tmp_path, record_property):
    request = f"""
kind = "projected-direct-nmr"
kpoints = {list(grid)}
real_cutoff_bohr = 7.2
reciprocal_cutoff_inverse_bohr = 8.0
[geometry]
atomic_numbers = {NUMBERS.tolist()}
positions_bohr = {POSITIONS.tolist()}
cell_bohr = {CELL.tolist()}
"""
    cli = cli_response(request, tmp_path)
    py = gxtb_rs.projected_direct_nmr_shieldings(
        NUMBERS, POSITIONS, CELL, kpoints=grid,
        real_cutoff_bohr=7.2, reciprocal_cutoff_inverse_bohr=8.0,
    )
    native = gxtb_native.projected_direct_nmr_shieldings(
        NUMBERS, POSITIONS, CELL, kpoints=grid,
        real_cutoff_bohr=7.2, reciprocal_cutoff_inverse_bohr=8.0,
    )
    assert cli == py == native
    atoms = Atoms(numbers=NUMBERS, positions=POSITIONS * Bohr, cell=CELL * Bohr, pbc=True)
    with pytest.warns(UserWarning, match="SCF-grid Fock interpolation"):
        ase = GxTB(kpts=grid).get_projected_direct_nmr_shieldings(
            atoms, real_cutoff_angstrom=7.2 * Bohr, reciprocal_cutoff_inverse_angstrom=8.0 / Bohr,
        )
    assert cli["model"] == ase["model"] == "scf-grid-projected-valence-adjoint"
    assert cli["provenance"] == ase["provenance"] == "Analytic"
    assert cli["converged"] and ase["converged"]
    assert cli["relative_residual"] <= 1e-10 and cli["operator_applications"] > 0
    assert cli["kpoints"] == ase["kpoints"] == list(grid)
    assert cli["cell_volume_bohr_cubed"] == pytest.approx(np.linalg.det(CELL), abs=1e-11)
    values = np.asarray(cli["sigma_ppm"])
    assert values.shape == (2, 3, 3)
    assert np.max(np.abs(values)) > 1.0
    np.testing.assert_allclose(ase["sigma_ppm"], values, rtol=0, atol=1e-8)

    opposite = gxtb_native.converse_nmr_shieldings(
        NUMBERS, POSITIONS, CELL, kpoints=grid,
        real_cutoff_bohr=7.2, reciprocal_cutoff_inverse_bohr=8.0,
    )
    assert opposite["converged"]
    np.testing.assert_allclose(values, opposite["sigma_ppm"], rtol=0, atol=3e-7)
    record_property("maximum_direct_converse_difference_ppm", float(np.max(np.abs(values - opposite["sigma_ppm"]))))
    record_property("maximum_ase_difference_ppm", float(np.max(np.abs(values - ase["sigma_ppm"]))))


def test_projected_direct_nmr_requires_physical_cutoffs_and_bulk():
    with pytest.raises(ValueError, match="cutoffs must be finite and positive"):
        gxtb_native.projected_direct_nmr_shieldings(NUMBERS, POSITIONS, CELL, real_cutoff_bohr=0.0)
    atoms = Atoms(numbers=NUMBERS, positions=POSITIONS * Bohr, cell=CELL * Bohr, pbc=[True, True, False])
    with pytest.raises(NotImplementedError, match="needs a 3D bulk cell"):
        GxTB().get_projected_direct_nmr_shieldings(atoms)


@pytest.mark.parametrize(
    ("kind", "native_name"),
    [("projected-direct-nmr", "projected_direct_nmr_shieldings"),
     ("converse-nmr", "converse_nmr_shieldings")],
)
@pytest.mark.parametrize(
    ("field", "value", "message"),
    [("max_iterations", 0, "max_iterations must be at least 1"),
     ("min_denominator", 10.0, "gap.*below the requested response minimum")],
)
def test_periodic_shielding_solver_config_reaches_all_surfaces(
    kind, native_name, field, value, message, tmp_path,
):
    request = f"""
kind = "{kind}"
solver = {{{field} = {value}}}
[geometry]
atomic_numbers = {NUMBERS.tolist()}
positions_bohr = {POSITIONS.tolist()}
cell_bohr = {CELL.tolist()}
"""
    overrides = {f"response_{field}": value}
    with pytest.raises(AssertionError, match=message):
        cli_response(request, tmp_path)
    for surface in (gxtb_rs, gxtb_native):
        with pytest.raises(ValueError, match=message):
            getattr(surface, native_name)(NUMBERS, POSITIONS, CELL, **overrides)
    atoms = Atoms(numbers=NUMBERS, positions=POSITIONS * Bohr, cell=CELL * Bohr, pbc=True)
    with pytest.raises(ValueError, match=message):
        getattr(GxTB(**overrides), f"get_{native_name}")(atoms)
    with pytest.raises(ValueError, match="does not follow a stability eigenmode"):
        getattr(GxTB(stabilize=True), f"get_{native_name}")(atoms)
