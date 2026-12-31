# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of gxtb-rs.
"""ROKS, MRSF and spinor g-xTB on cells, in fields and in solvents.

Every quantity is compared between the native API and ASE, and the derivatives
with central differences of the quantity they differentiate.
"""

from __future__ import annotations

import re

import gxtb_rs
import numpy as np
import pytest
from ase import Atoms
from ase.calculators.calculator import PropertyNotImplementedError
from ase.data import chemical_symbols
from ase.units import Hartree
from gxtb_rs import gxtb_native
from gxtb_rs.gxtb_ase import Bohr, GxTB

from _ase_native import in_atomic_units

OH = ([8, 1], np.array([[0.0, 0.0, 0.0], [0.35, 0.12, 1.83]]))
CELL = np.diag([6.1, 14.0, 14.0])
FIELD = [0.002, -0.001, 0.003]
#: Triplet methylene and the water cation: no spatial degeneracy, so a
#: displacement or a field cannot rotate the open shell among equal orbitals.
CH2 = ([6, 1, 1], np.array([[0, 0, 0], [0, 0.9953, 0.4128], [0.05, -0.9953, 0.4128]]) / Bohr)
WATER_CATION = ([8, 1, 1], np.array([[0, 0, 0.1], [0, 1.6, 1.15], [0.05, -1.6, 1.15]]))


def _atoms(numbers, positions, cell=None, pbc=False):
    return Atoms(numbers, positions=np.asarray(positions) * Bohr,
                 cell=None if cell is None else np.asarray(cell) * Bohr, pbc=pbc)


def _same(ase_report, native, keys, tolerance=1e-9):
    converted = in_atomic_units(ase_report, {key: native[key] for key in keys})
    for key in keys:
        np.testing.assert_allclose(
            np.asarray(converted[key], dtype=float), np.asarray(native[key], dtype=float),
            rtol=0, atol=tolerance, err_msg=key,
        )


def _difference(energy, positions, atom, axis, step=2e-3):
    values = []
    for sign in (1, -1):
        moved = np.array(positions, dtype=float)
        moved[atom, axis] += sign * step
        values.append(energy(moved))
    return (values[0] - values[1]) / (2 * step)


@pytest.mark.parametrize("settings", [
    dict(efield=FIELD),
    dict(solvent="water"),
    dict(cpcmx="water"),
    dict(cpcmx="water", cpcmx_mode="post-scf"),
    dict(etemp=3000.0, efield=FIELD),
], ids=["field", "alpb", "cpcmx", "cpcmx-post", "thermal-field"])
def test_molecular_roks_environments(settings):
    numbers, positions = OH
    native = gxtb_native.roks(numbers, positions, uhf=1, **settings)
    report = GxTB(uhf=1, **settings).get_roks(_atoms(numbers, positions))
    _same(report, native, ["energy", "gradient", "dipole"])

    slope = _difference(
        lambda moved: gxtb_native.roks(numbers, moved, uhf=1, **settings)["energy"],
        positions, 1, 2,
    )
    assert native["gradient"][1, 2] == pytest.approx(slope, abs=2e-6)

    surface = _atoms(numbers, positions)
    surface.calc = GxTB(uhf=1, roks=True, **settings)
    np.testing.assert_allclose(
        surface.get_forces(), -native["gradient"] * Hartree / Bohr, atol=1e-7)
    np.testing.assert_allclose(
        surface.get_dipole_moment(), native["dipole"] * Bohr, atol=1e-7)


def test_roks_electric_response_and_infrared():
    numbers, positions = WATER_CATION
    state = dict(uhf=1, charge=1)
    native = gxtb_native.roks(numbers, positions, hessian=True, **state)
    atoms = _atoms(numbers, positions)
    report = GxTB(**state).get_roks(atoms, hessian=True)
    _same(report, native, ["polarizability", "apt", "ir_intensities"], 1e-6)

    step = 1e-3
    for axis in range(3):
        field = [0.0, 0.0, 0.0]
        dipoles = []
        for sign in (1, -1):
            field[axis] = sign * step
            dipoles.append(gxtb_native.roks(numbers, positions, efield=field, **state)["dipole"])
        np.testing.assert_allclose(
            native["polarizability"][axis], (dipoles[0] - dipoles[1]) / (2 * step), atol=2e-5)
    slope = _difference(
        lambda moved: gxtb_native.roks(numbers, moved, **state)["dipole"], positions, 1, 2, 5e-4)
    np.testing.assert_allclose(native["apt"][5], slope, atol=2e-5)

    calc = GxTB(roks=True, **state)
    atoms.calc = calc
    spectrum = calc.get_vibrational_spectra(atoms)
    np.testing.assert_allclose(spectrum["frequencies_cm"], native["frequencies_cm"], atol=1e-3)
    np.testing.assert_allclose(calc.get_frequencies(atoms), native["frequencies_cm"], atol=1e-3)
    np.testing.assert_allclose(spectrum["ir_intensities"], native["ir_intensities"], atol=1e-4)
    np.testing.assert_allclose(
        calc.get_property("polarizability", atoms), native["polarizability"] * Bohr**3, atol=1e-6)
    heavy = atoms.copy()
    heavy.set_masses([15.999, 2.014, 2.014])
    assert max(calc.get_frequencies(heavy)) < 0.8 * max(native["frequencies_cm"])


@pytest.mark.parametrize("etemp", [None, 9000.0], ids=["integer", "thermal"])
def test_roks_on_a_kpoint_mesh(etemp):
    numbers, positions = OH
    settings = dict(cell=CELL, kpoints=[2, 1, 1], etemp=etemp, uhf=1)
    native = gxtb_native.roks(numbers, positions, stress=True, **settings)
    assert native["converged"] is True
    assert native["bvk_replicas"] == 2
    assert native["translation_residual"] < 1e-9
    atoms = _atoms(numbers, positions, CELL, True)
    report = GxTB(uhf=1, etemp=etemp, kpts=(2, 1, 1)).get_roks(atoms, stress=True)
    _same(report, native, ["energy", "gradient", "stress"])

    slope = _difference(
        lambda moved: gxtb_native.roks(numbers, moved, **settings)["energy"], positions, 1, 2)
    assert native["gradient"][1, 2] == pytest.approx(slope, abs=2e-6)

    atoms.calc = GxTB(uhf=1, etemp=etemp, kpts=(2, 1, 1), roks=True)
    np.testing.assert_allclose(
        atoms.get_stress(voigt=False), native["stress"] * Hartree / Bohr**3, atol=1e-8)
    with pytest.raises(PropertyNotImplementedError, match="for a cell"):
        atoms.get_dipole_moment()


def test_roks_stress_is_the_strain_derivative():
    numbers, positions = OH
    native = gxtb_native.roks(numbers, positions, uhf=1, cell=CELL, stress=True)
    step, volume = 1e-3, np.linalg.det(CELL)
    for a, b in ((0, 0), (2, 2), (0, 2)):
        energies = []
        for sign in (1, -1):
            strain = np.eye(3)
            strain[a, b] += sign * step
            energies.append(gxtb_native.roks(
                numbers, positions @ strain.T, uhf=1, cell=CELL @ strain.T)["energy"])
        slope = (energies[0] - energies[1]) / (2 * step * volume)
        assert native["stress"][a, b] == pytest.approx(slope, abs=2e-8)


def test_roks_cell_hessian_matches_gradient_differences():
    numbers, positions = [2, 1], np.array([[0.0, 0.0, 0.0], [0.2, 0.3, 1.7]])
    settings = dict(uhf=1, cell=CELL, kpoints=[2, 1, 1])
    native = gxtb_native.roks(numbers, positions, hessian=True, **settings)
    column = _difference(
        lambda moved: gxtb_native.roks(numbers, moved, **settings)["gradient"].ravel(),
        positions, 1, 2,
    )
    np.testing.assert_allclose(native["hessian"]["hessian"][:, 5], column, atol=1e-5)
    calc = GxTB(uhf=1, roks=True, kpts=(2, 1, 1))
    atoms = _atoms(numbers, positions, CELL, True)
    np.testing.assert_allclose(
        calc.get_hessian(atoms), native["hessian"]["hessian"] * Hartree / Bohr**2, atol=1e-6)


def test_gks_stress_dipole_and_stability():
    numbers, positions = OH
    settings = dict(uhf=1, cell=CELL)
    native = gxtb_native.gks(
        numbers, positions, order=1, stress=True, follow_instabilities=True, **settings)
    assert native["lowest_curvature"] > -1e-4
    assert native["instabilities_followed"] >= 0
    report = GxTB(uhf=1).get_gks(
        _atoms(numbers, positions, CELL, True), order=1, stress=True, follow_instabilities=True)
    _same(report, native, ["energy", "gradient", "stress"], 1e-8)
    step, volume = 1e-3, np.linalg.det(CELL)
    energies = [
        gxtb_native.gks(
            numbers, positions * [1, 1, 1 + d], uhf=1, cell=CELL * [1, 1, 1 + d],
            follow_instabilities=True)["energy"]
        for d in (step, -step)
    ]
    slope = (energies[0] - energies[1]) / (2 * step * volume)
    assert native["stress"][2, 2] == pytest.approx(slope, abs=2e-8)


@pytest.mark.parametrize("settings", [dict(efield=FIELD), dict(cpcmx="water")],
                         ids=["field", "cpcmx"])
def test_gks_electric_response(settings):
    numbers, positions = [1, 1, 1], np.array([[0, 0, 0], [1.9, 0.1, 0], [0.8, 1.7, 0.2]])
    native = gxtb_native.gks(numbers, positions, order=2, uhf=1, **settings)
    report = GxTB(uhf=1, **settings).get_gks(_atoms(numbers, positions), order=2)
    _same(report, native, ["dipole", "polarizability", "apt", "ir_intensities"], 1e-5)
    slope = _difference(
        lambda moved: gxtb_native.gks(numbers, moved, uhf=1, **settings)["dipole"],
        positions, 1, 0, 5e-4)
    np.testing.assert_allclose(native["apt"][3], slope, atol=4e-5)


@pytest.mark.parametrize("settings", [dict(efield=FIELD), dict(solvent="water")],
                         ids=["field", "alpb"])
def test_mrsf_environments(settings):
    numbers, positions = CH2
    native = gxtb_native.mrsf(numbers, positions, n_states=2, gradient_state="S0", **settings)
    report = GxTB(**settings).get_mrsf(
        _atoms(numbers, positions), n_states=2, gradient_state="S0")
    _same(report, native, ["omega"], 1e-8)
    slope = _difference(
        lambda moved: gxtb_native.mrsf(
            numbers, moved, n_states=2, gradient_state="S0", **settings)["gradient"]["energy"],
        positions, 1, 1)
    assert native["gradient"]["gradient"][1, 1] == pytest.approx(slope, abs=2e-5)


def test_mrsf_states_of_a_cell_at_gamma():
    numbers, positions = CH2
    cell = np.diag([12.0, 13.0, 14.0])
    native = gxtb_native.mrsf(numbers, positions, n_states=2, cell=cell)
    report = GxTB().get_mrsf(_atoms(numbers, positions, cell, True), n_states=2)
    _same(report, native, ["omega"], 1e-8)
    with pytest.raises(ValueError, match="at Gamma"):
        GxTB(kpts=(2, 1, 1)).get_mrsf(_atoms(numbers, positions, cell, True))


def _command_line(tmp_path, capfd, numbers, positions, cell, *arguments):
    path = tmp_path / "input.xyz"
    lattice = "" if cell is None else (
        'Lattice="' + " ".join(repr(float(x)) for x in np.ravel(cell)) + '" pbc="T T T"')
    rows = [f"{z} " + " ".join(repr(float(x)) for x in row)
            for z, row in zip([chemical_symbols[z] for z in numbers], positions)]
    path.write_text("\n".join([str(len(rows)), lattice, *rows]) + "\n")
    capfd.readouterr()
    status = gxtb_rs.cli_main([str(path), "--bohr", *arguments])
    output = capfd.readouterr()
    assert status == 0, output.err
    return output.out


def _after(output, label, count):
    tail = output.split(label, 1)[1]
    numbers = re.findall(r"[+-]?\d+\.\d+(?:e[+-]?\d+)?", tail)
    return np.array([float(x) for x in numbers[:count]])


def test_command_line_reports_the_same_numbers(tmp_path, capfd):
    numbers, positions = WATER_CATION
    state = dict(uhf=1, charge=1, efield=FIELD)
    native = gxtb_native.roks(numbers, positions, hessian=True, **state)
    output = _command_line(
        tmp_path, capfd, numbers, positions, None, "--charge", "1", "--uhf", "1", "--roks",
        "--roks-hessian", "--efield", ",".join(map(repr, FIELD)))
    np.testing.assert_allclose(
        _after(output, "ROKS total energy =", 1), [native["energy"]], atol=2e-9)
    np.testing.assert_allclose(
        _after(output, "ROKS dipole moment (e bohr):", 3), native["dipole"], atol=1e-7)
    np.testing.assert_allclose(
        _after(output, "ROKS static polarizability (bohr^3)", 9),
        native["polarizability"].ravel(), atol=1e-5)

    numbers, positions = [2, 1], np.array([[0.0, 0.0, 0.0], [0.2, 0.3, 1.7]])
    grid = dict(cell=CELL, kpoints=[2, 1, 1], uhf=1, stress=True)
    mesh = gxtb_native.roks(numbers, positions, **grid)
    output = _command_line(
        tmp_path, capfd, numbers, positions, CELL, "--uhf", "1", "--roks", "--roks-stress",
        "--kpoints", "2", "1", "1")
    np.testing.assert_allclose(
        _after(output, "ROKS total energy per primitive cell =", 1), [mesh["energy"]], atol=2e-9)
    np.testing.assert_allclose(
        _after(output, "d(strain) (Eh/bohr^3):", 9), mesh["stress"].ravel(), atol=1e-8)
    spinor = gxtb_native.gks(numbers, positions, **grid)
    output = _command_line(
        tmp_path, capfd, numbers, positions, CELL, "--uhf", "1", "--gks-stress",
        "--gks-follow-instabilities", "--kpoints", "2", "1", "1")
    np.testing.assert_allclose(
        _after(output, "GKS analytic stress (1/V) dA/d(strain) (Eh/bohr^3)", 9), spinor["stress"].ravel(), atol=1e-8)


def test_requests_outside_the_scope_are_named():
    numbers, positions = OH
    with pytest.raises(ValueError, match="require cell="):
        gxtb_native.roks(numbers, positions, uhf=1, stress=True)
    with pytest.raises(ValueError, match="require cell="):
        gxtb_native.gks(numbers, positions, uhf=1, stress=True)
    with pytest.raises(ValueError, match="excited_state"):
        GxTB(uhf=1, excited_state=1).get_roks(_atoms(numbers, positions))
