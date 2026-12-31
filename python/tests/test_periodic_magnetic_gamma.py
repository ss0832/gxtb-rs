# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of gxtb-rs.
"""Public parity and field reversal for the commensurate orbital Gamma SCF."""

from typing import Any, TypedDict

import numpy as np
import pytest
from ase import Atoms
from gxtb_rs import gxtb_native, gxtb_rs
from gxtb_rs.gxtb_ase import Bohr, GxTB
from test_response_diagnostics import cli_response

NUMBERS = np.array([1, 1], dtype=np.int64)
POSITIONS = np.array([[0.12, -0.04, 0.01], [1.55, 0.21, 0.25]])
CELL = np.array([[6.0, 0.0, 0.0], [0.35, 6.3, 0.0], [0.0, 0.0, 7.1]])


class ScfAccuracy(TypedDict):
    scf_energy_tol: float
    scf_density_tol: float
    scf_residual_tol: float


SCF: ScfAccuracy = {"scf_energy_tol": 1e-12, "scf_density_tol": 1e-9, "scf_residual_tol": 1e-9}

REQUEST = f"""
kind = "magnetic-gamma-scf"
flux_numerator = 2
flux_denominator = 6
plane = [0, 1]
[geometry]
atomic_numbers = {NUMBERS.tolist()}
positions_bohr = {POSITIONS.tolist()}
cell_bohr = {CELL.tolist()}
scf_energy_tolerance = 1e-12
scf_density_tolerance = 1e-9
scf_residual_tolerance = 1e-9
"""


def complex_matrix(result: dict[str, Any], key: str) -> np.ndarray:
    entries = np.asarray(result[key])
    return entries[..., 0] + 1j * entries[..., 1]


def test_magnetic_gamma_public_surfaces(tmp_path, record_property):
    cli = cli_response(REQUEST, tmp_path)
    py = gxtb_rs.periodic_magnetic_gamma_scf(NUMBERS, POSITIONS, CELL, 2, 6, (0, 1), **SCF)
    native = gxtb_native.periodic_magnetic_gamma_scf(NUMBERS, POSITIONS, CELL, 2, 6, **SCF)
    assert cli == py == native
    atoms = Atoms(numbers=NUMBERS, positions=POSITIONS * Bohr, cell=CELL * Bohr, pbc=True)
    ase = GxTB(**SCF).get_periodic_magnetic_gamma_scf(2, 6, atoms)
    assert cli["model"] == ase["model"] == "restricted-gamma-pair-midpoint-orbital-scc"
    assert cli["converged"] and ase["converged"] and cli["scf_cycles"] > 0
    assert cli["acp_included"] is False
    assert "zero_field_acp_projector_difference" not in cli
    assert "spin" not in cli
    assert max(cli["residual"], cli["occupation_residual"]) < 1e-9
    for key in ("flux_numerator", "flux_denominator", "plane", "magnetic_replication"):
        assert cli[key] == ase[key]
    assert (cli["flux_numerator"], cli["flux_denominator"]) == (1, 3)
    assert cli["magnetic_replication"] == [3, 1, 1]
    assert cli["primitive_plane_area_bohr2"] == pytest.approx(37.8, abs=2e-13)
    energy = cli["electronic_energy_hartree_per_magnetic_cell"]
    assert energy / 3 == cli["electronic_energy_hartree_per_primitive_cell"]
    assert energy == pytest.approx(ase["electronic_energy_hartree_per_magnetic_cell"], abs=1e-12)
    delta = energy - cli["reference_electronic_energy_hartree_per_magnetic_cell"]
    assert delta == pytest.approx(0.1559620066408, abs=1e-9)
    np.testing.assert_allclose(ase["magnetic_field_atomic_units"], cli["magnetic_field_atomic_units"])

    density = complex_matrix(cli, "density")
    overlap = complex_matrix(cli, "overlap")
    for key, matrix in [("density", density), ("overlap", overlap)]:
        # The standard hydrogen basis has one AO per site. There are three
        # copies of the two-site primitive cell in this magnetic supercell.
        assert matrix.shape == (6, 6)
        np.testing.assert_allclose(matrix, matrix.conj().T, atol=1e-12)
        np.testing.assert_allclose(complex_matrix(ase, key), matrix, atol=1e-12)
    electrons = np.trace(density @ overlap)
    assert abs(electrons - 6.0) < 1e-9
    assert cli["electrons_per_magnetic_cell"] == pytest.approx(electrons.real, abs=1e-12)
    assert np.max(np.abs(density.imag)) == pytest.approx(0.1223136394, abs=1e-9)
    np.testing.assert_allclose(density @ overlap @ density, 2 * density, atol=1e-9)

    negative = gxtb_native.periodic_magnetic_gamma_scf(NUMBERS, POSITIONS, CELL, -1, 3, **SCF)
    assert negative["converged"]
    np.testing.assert_allclose(negative["magnetic_field_atomic_units"], -np.asarray(cli["magnetic_field_atomic_units"]))
    assert negative["electronic_energy_hartree_per_magnetic_cell"] == pytest.approx(energy, abs=1e-10)
    np.testing.assert_allclose(complex_matrix(negative, "density"), density.conj(), atol=1e-9)
    np.testing.assert_allclose(complex_matrix(negative, "overlap"), overlap.conj(), atol=1e-12)
    record_property("max_ase_complex_density_difference", float(np.max(np.abs(complex_matrix(ase, "density") - density))))
    record_property("electronic_energy_change_hartree_per_magnetic_cell", delta)
    record_property("maximum_scf_residual", max(cli["residual"], cli["occupation_residual"]))


def test_magnetic_gamma_acp_public_surfaces(tmp_path, record_property):
    request = REQUEST.replace("[geometry]", "include_acp = true\n[geometry]")
    cli = cli_response(request, tmp_path)
    py = gxtb_rs.periodic_magnetic_gamma_scf(
        NUMBERS, POSITIONS, CELL, 2, 6, (0, 1), include_acp=True, **SCF,
    )
    native = gxtb_native.periodic_magnetic_gamma_scf(
        NUMBERS, POSITIONS, CELL, 2, 6, include_acp=True, **SCF,
    )
    assert cli == py == native
    atoms = Atoms(numbers=NUMBERS, positions=POSITIONS * Bohr, cell=CELL * Bohr, pbc=True)
    ase = GxTB(**SCF).get_periodic_magnetic_gamma_scf(2, 6, atoms, include_acp=True)
    assert cli["converged"] and ase["converged"] and cli["acp_included"] and ase["acp_included"]
    assert cli["zero_field_acp_projector_difference"] < 1e-11
    assert ase["zero_field_acp_projector_difference"] < 1e-11
    density = complex_matrix(cli, "density")
    overlap = complex_matrix(cli, "overlap")
    assert density.shape == overlap.shape == (6, 6)
    np.testing.assert_allclose(complex_matrix(ase, "density"), density, atol=1e-12)
    np.testing.assert_allclose(complex_matrix(ase, "overlap"), overlap, atol=1e-12)
    assert abs(np.trace(density @ overlap) - 6.0) < 1e-9
    energy = cli["electronic_energy_hartree_per_magnetic_cell"]
    assert energy == pytest.approx(ase["electronic_energy_hartree_per_magnetic_cell"], abs=1e-12)
    assert abs(energy - (-2.3263659263907615)) > 1e-4
    record_property("acp_electronic_energy_hartree_per_magnetic_cell", energy)
    record_property("maximum_ase_acp_density_error", float(np.max(np.abs(complex_matrix(ase, "density") - density))))


def test_magnetic_gamma_reports_capped_field_scf(tmp_path):
    result = cli_response(REQUEST + "scf_max_cycles = 5\n", tmp_path)
    assert result["reference_cycles"] == result["scf_cycles"] == 5
    assert not result["converged"]
    assert min(result["residual"], result["occupation_residual"]) > 1e-9
    assert any("the finite-field SCF did not converge in 5 cycles" in item for item in result["warnings"])


def test_open_shell_magnetic_gamma_public_surfaces(tmp_path, record_property):
    numbers = np.array([7, 1, 1], dtype=np.int64)
    positions = np.array([[0.18, -0.04, 0.12], [1.96, 0.17, 0.51], [-0.19, 1.70, 0.34]])
    cell = np.array([[8.0, 0.0, 0.0], [0.35, 8.3, 0.0], [0.0, 0.0, 9.1]])
    report = cli_response(
        f"""
kind = "magnetic-gamma-scf"
flux_numerator = 1
flux_denominator = 3
plane = [0, 1]
include_acp = true
[geometry]
atomic_numbers = {numbers.tolist()}
positions_bohr = {positions.tolist()}
cell_bohr = {cell.tolist()}
multiplicity = 2
scf_energy_tolerance = 1e-12
scf_density_tolerance = 1e-9
scf_residual_tolerance = 1e-9
""",
        tmp_path,
    )
    py = gxtb_rs.periodic_magnetic_gamma_scf(
        numbers, positions, cell, 1, 3, (0, 1), include_acp=True, uhf=1, **SCF,
    )
    native = gxtb_native.periodic_magnetic_gamma_scf(
        numbers, positions, cell, 1, 3, include_acp=True, uhf=1, **SCF,
    )
    assert report == py == native
    atoms = Atoms(numbers=numbers, positions=positions * Bohr, cell=cell * Bohr, pbc=True)
    ase = GxTB(uhf=1, **SCF).get_periodic_magnetic_gamma_scf(1, 3, atoms, include_acp=True)
    assert report["model"] == ase["model"] == "unrestricted-gamma-pair-midpoint-orbital-scc"
    assert report["converged"] and ase["converged"] and report["acp_included"]
    assert report["flux_numerator"] == 1 and report["flux_denominator"] == 3
    assert report["electrons_per_magnetic_cell"] == pytest.approx(21.0, abs=1e-9)
    metric = complex_matrix(report, "overlap")
    densities = []
    for name, count in (("alpha", 12.0), ("beta", 9.0)):
        values = report["spin"]
        density = complex_matrix(values, f"{name}_density")
        assert density.shape == metric.shape == (18, 18)
        np.testing.assert_allclose(
            complex_matrix(ase["spin"], f"{name}_density"), density, rtol=0, atol=1e-10,
        )
        np.testing.assert_allclose(density @ metric @ density, density, rtol=0, atol=1e-8)
        assert np.trace(density @ metric) == pytest.approx(count, abs=1e-9)
        assert values[f"{name}_electrons_per_magnetic_cell"] == pytest.approx(count, abs=1e-9)
        assert np.max(np.abs(density.imag)) > 1e-5
        densities.append(density)
    np.testing.assert_allclose(sum(densities), complex_matrix(report, "density"), atol=1e-12)
    assert report["electronic_energy_hartree_per_magnetic_cell"] == pytest.approx(
        ase["electronic_energy_hartree_per_magnetic_cell"], abs=1e-9,
    )
    record_property("open_shell_magnetic_energy", report["electronic_energy_hartree_per_magnetic_cell"])
    record_property("open_shell_magnetic_maximum_residual", max(report["residual"], report["occupation_residual"]))


def test_complete_model_mesh_and_field_direction(tmp_path):
    """Finite temperature, multipoles, a momentum mesh and a tilted field."""
    options: dict[str, Any] = {"include_acp": True, "include_multipoles": True, "etemp": 3000.0, **SCF}
    request = REQUEST.replace("flux_numerator = 2", "flux_numerator = [1, 0, -1]").replace(
        "flux_denominator = 6\nplane = [0, 1]",
        "flux_denominator = 2\nmesh = [1, 2, 1]\ninclude_acp = true\ninclude_multipoles = true",
    )
    cli = cli_response(request + "electronic_kt_hartree = 0.0095\n", tmp_path)
    native = gxtb_native.periodic_magnetic_gamma_scf(
        NUMBERS, POSITIONS, CELL, [1, 0, -1], 2, mesh=(1, 2, 1), **options,
    )
    atoms = Atoms(numbers=NUMBERS, positions=POSITIONS * Bohr, cell=CELL * Bohr, pbc=True)
    ase = GxTB(kpts=(1, 2, 1), etemp=3000.0, **SCF).get_periodic_magnetic_gamma_scf(
        [1, 0, -1], 2, atoms, include_acp=True, include_multipoles=True,
    )
    assert cli["converged"] and cli["multipoles_included"] and cli["momentum_mesh"] == [1, 2, 1]
    assert native["converged"] and native["multipoles_included"]
    assert native["momentum_mesh"] == [1, 2, 1] and native["magnetic_replication"] == [2, 2, 1]
    assert native["electrons_per_magnetic_cell"] == pytest.approx(4.0, abs=1e-8)
    energy = native["electronic_energy_hartree_per_primitive_cell"]
    assert energy == pytest.approx(ase["electronic_energy_hartree_per_primitive_cell"], abs=1e-10)
    # The face fluxes are those of the field, in units of the flux quantum.
    quantum = 2.0 * np.pi * 137.035999
    faces = [np.cross(CELL[(k + 1) % 3], CELL[(k + 2) % 3]) for k in range(3)]
    fluxes = [np.dot(native["magnetic_field_atomic_units"], face) / quantum for face in faces]
    np.testing.assert_allclose(fluxes, [0.5, 0.0, -0.5], atol=1e-8)


def test_magnetic_gamma_rejects_unsupported_conditions():
    with pytest.raises(ValueError, match="denominator q must be positive"):
        gxtb_native.periodic_magnetic_gamma_scf(NUMBERS, POSITIONS, CELL, 1, 0)
    with pytest.raises(ValueError, match="two distinct lattice axes"):
        gxtb_native.periodic_magnetic_gamma_scf(NUMBERS, POSITIONS, CELL, 1, 3, (1, 1))
    tilted_transverse_cell = CELL.copy()
    tilted_transverse_cell[2, :2] = (0.1, -0.2)
    with pytest.raises(ValueError, match="transverse magnetic-supercell face"):
        gxtb_native.periodic_magnetic_gamma_scf(
            NUMBERS, POSITIONS, tilted_transverse_cell, 1, 3,
        )
    atoms = Atoms(numbers=NUMBERS, positions=POSITIONS * Bohr, cell=CELL * Bohr, pbc=True)
    atoms.pbc = [True, True, False]
    with pytest.raises(NotImplementedError, match="needs a 3D bulk cell"):
        GxTB().get_periodic_magnetic_gamma_scf(1, 3, atoms)
