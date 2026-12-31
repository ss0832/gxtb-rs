# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of gxtb-rs.
"""CPCM-X on the Python, ASE and command-line surfaces of the property calls."""

import inspect
import re
import warnings
from typing import Any

import numpy as np
import pytest
from ase import Atoms
from conftest import slow
from gxtb_rs import gxtb_native, gxtb_rs
from gxtb_rs.gxtb_ase import Bohr, GxTB, Hartree

NUMBERS = np.array([8, 1, 1], dtype=np.int64)
RADICAL = np.array([7, 1, 1], dtype=np.int64)
POSITIONS = np.array([[0.03, 0.07, -0.143], [0.08, 1.489, 1.136], [-0.04, -1.43, 1.10]])
TIGHT: dict[str, Any] = {
    "scf_energy_tol": 1e-12, "scf_density_tol": 1e-10, "scf_residual_tol": 1e-10,
}
POST = {"cpcmx": "water", "cpcmx_mode": "post-scf"}
CONSISTENT = {"cpcmx": "water", "cpcmx_mode": "scf"}
CONDUCTOR = {"cpcmx": "eps:1e30", "cpcmx_mode": "electrostatic"}

#: Results that the post-SCF mode takes from the conductor density.
ON_THE_CONDUCTOR = [
    "excitations", "td_ecd", "electronic_structure", "molecular_multipole", "hyperfine",
    "magnetizability_gradient", "hypermagnetizability", "mcd", "td_ecd_giao", "spin_orbit",
    "g_tensor", "magnetoelectric", "optical_activity", "roa", "magneto_optical",
    "spinor_dynamic_polarizability", "magnetic_anisotropy", "magnon", "write_molden",
    "response_derivatives", "spin_susceptibility", "pauli_susceptibility",
    "fermi_contact_couplings", "spin_spin_couplings", "save_orbitals", "optimize_excited_state",
    "conceptual_dft", "spin_conceptual_dft",
]


def _quiet(call, *args, **kwargs):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = call(*args, **kwargs)
    return result, [str(item.message) for item in caught]


def _distance(left, right):
    return np.max(np.abs(np.asarray(left) - np.asarray(right)))


def _atoms(numbers=NUMBERS):
    return Atoms(numbers=numbers, positions=POSITIONS * Bohr)


def test_every_solvated_property_call_takes_both_solvents():
    """A function with ALPB keywords has the CPCM-X ones."""
    missing = []
    for name in dir(gxtb_rs):
        function = getattr(gxtb_rs, name)
        try:
            parameters = inspect.signature(function).parameters
        except (TypeError, ValueError):
            continue
        if "solvent" in parameters and "cpcmx" not in parameters:
            missing.append(name)
        wrapper = getattr(gxtb_native, name, None)
        if "solvent" in parameters and wrapper is not None:
            accepted = inspect.signature(wrapper).parameters
            free = any(p.kind is p.VAR_KEYWORD for p in accepted.values())
            if not free and "cpcmx" not in accepted:
                missing.append(f"gxtb_native.{name}")
    assert missing == []


@pytest.mark.parametrize("name", ["electronic_structure", "molecular_multipole", "hyperfine"])
def test_a_conductor_property_says_so_in_the_post_scf_mode_only(name):
    assert name in ON_THE_CONDUCTOR
    numbers, spin = (RADICAL, 1) if name == "hyperfine" else (NUMBERS, 0)
    call = getattr(gxtb_rs, name)
    extra = {"order": 2} if name == "molecular_multipole" else {}
    for solvent, expected in ((POST, 1), (CONSISTENT, 0), (CONDUCTOR, 0)):
        _, lines = _quiet(call, numbers, POSITIONS, uhf=spin, **extra, **solvent)
        assert sum(line.startswith("MODEL [CPCM-X post-SCF]") for line in lines) == expected


def test_solvent_arguments_are_checked_on_property_calls():
    call = gxtb_native.magnetizability
    with pytest.raises(ValueError, match="cpcmx_mode requires cpcmx"):
        call(NUMBERS, POSITIONS, cpcmx_mode="scf")
    with pytest.raises(ValueError, match="pick one"):
        call(NUMBERS, POSITIONS, solvent="water", cpcmx="water")
    with pytest.raises(ValueError, match="no-such-solvent"):
        call(NUMBERS, POSITIONS, cpcmx="no-such-solvent")


@pytest.mark.parametrize(
    ("name", "read"),
    [
        ("magnetizability", lambda result: np.asarray(result["chi"])),
        ("nmr_shieldings", lambda result: np.array([a["sigma_ppm"] for a in result["atoms"]])),
        ("polarizability", lambda result: np.asarray(result["tensor"])),
    ],
)
def test_the_post_scf_response_follows_the_consistent_model(name, read):
    """Through first order in the restoring free energy the two modes agree,
    and the conductor alone does not."""
    values = {}
    for key, solvent in (("post", POST), ("scf", CONSISTENT), ("conductor", CONDUCTOR)):
        result, _ = _quiet(getattr(gxtb_native, name), NUMBERS, POSITIONS, **TIGHT, **solvent)
        assert result["converged"]
        values[key] = read(result)
    first = _distance(values["conductor"], values["scf"])
    assert first > 0
    assert _distance(values["post"], values["scf"]) < 0.3 * first


def test_the_dipole_moment_is_the_field_derivative_on_both_surfaces():
    direction = np.array([0.6, -0.5, 0.7])
    step = 1e-3

    def energy(sign):
        field = tuple(sign * step * direction)
        return _quiet(gxtb_native.single_point, NUMBERS, POSITIONS, gradient=False, efield=field,
                      **TIGHT, **POST)[0]["energy"]

    here, _ = _quiet(gxtb_native.single_point, NUMBERS, POSITIONS, gradient=True, **TIGHT, **POST)
    slope = -(energy(1) - energy(-1)) / (2 * step)
    # The h² term of the quotient is the third derivative in the field.
    assert np.dot(here["dipole"], direction) == pytest.approx(slope, abs=2e-5, rel=0)
    atoms = _atoms()
    atoms.calc = GxTB(**TIGHT, **POST)
    moment, _ = _quiet(atoms.get_dipole_moment)
    np.testing.assert_allclose(moment, np.asarray(here["dipole"]) * Bohr, atol=1e-8)


def test_infrared_and_raman_intensities_agree_between_the_surfaces(tmp_path, capfd):
    native, _ = _quiet(gxtb_native.vibrational_spectra, NUMBERS, POSITIONS, raman=True, **TIGHT, **POST)
    conductor, _ = _quiet(
        gxtb_native.vibrational_spectra, NUMBERS, POSITIONS, raman=True, **TIGHT, **CONDUCTOR,
    )
    assert _distance(native["ir_intensities"], conductor["ir_intensities"]) > 1e-2
    wrapped, _ = _quiet(GxTB(**TIGHT, **POST).get_vibrational_spectra, _atoms(), raman=True)
    for key in ("frequencies_cm", "ir_intensities", "raman_activities"):
        np.testing.assert_allclose(wrapped[key], native[key], atol=1e-5, rtol=0)
    path = tmp_path / "water.xyz"
    path.write_text("3\nbohr\n" + "".join(
        f"{symbol} {x:.17g} {y:.17g} {z:.17g}\n"
        for symbol, (x, y, z) in zip("OHH", POSITIONS, strict=True)
    ), encoding="ascii")
    capfd.readouterr()
    assert gxtb_rs.cli_main([
        str(path), "--bohr", "--cpcmx", "water", "--cpcmx-mode", "post-scf", "--raman",
        "--scf-energy-tol", "1e-12", "--scf-density-tol", "1e-10", "--scf-residual-tol", "1e-10",
    ]) == 0
    out = capfd.readouterr().out
    assert "analytic Hessian" in out
    rows = re.findall(r"^ +\d+ +(\d+\.\d+) +(\d+\.\d+) +(\d\.\d+)$", out, re.MULTILINE)
    assert len(rows) >= 3
    activity = np.array([float(row[1]) for row in rows[-3:]])
    np.testing.assert_allclose(activity, np.asarray(native["raman_activities"])[-3:], atol=1e-4, rtol=0)


@pytest.mark.parametrize("name", ["roks", "gks"])
def test_open_shell_hessians_carry_the_restoring_part(name):
    call = getattr(gxtb_native, name)
    request = {"hessian": True} if name == "roks" else {"order": 2}

    def run(solvent):
        return _quiet(call, RADICAL, POSITIONS, uhf=1, **request, **TIGHT, **solvent)[0]

    def matrix(result):
        return result["hessian"]["hessian"] if name == "roks" else result["hessian"]

    post, consistent, conductor = (run(solvent) for solvent in (POST, CONSISTENT, CONDUCTOR))
    first = _distance(matrix(conductor), matrix(consistent))
    assert first > 1e-4
    assert _distance(matrix(post), matrix(consistent)) < 0.3 * first
    if name == "gks":
        assert post["hessian_provenance"].startswith("FiniteDifference")
        assert consistent["hessian_provenance"] == "Analytic"


@slow
def test_mrsf_hessian_in_the_post_scf_mode():
    numbers = np.array([6, 1, 1], dtype=np.int64)
    positions = np.array([[0.0, 0.0, 0.2], [0.0, 1.88, -0.6], [0.0, -1.88, -0.6]])

    def run(solvent):
        return _quiet(gxtb_native.mrsf, numbers, positions, uhf=2, n_states=2, hessian_state="S0",
                      **TIGHT, **solvent)[0]["hessian"]["hessian"]

    post, consistent, conductor = (run(solvent) for solvent in (POST, CONSISTENT, CONDUCTOR))
    first = _distance(conductor, consistent)
    assert first > 1e-4 and _distance(post, consistent) < 0.3 * first


def test_the_excited_surface_of_the_calculator_differentiates_its_energy():
    calculator = GxTB(excited_state=1, **TIGHT, **POST)
    atoms = _atoms()
    atoms.calc = calculator
    forces, lines = _quiet(atoms.get_forces)
    assert any("excitations" in line for line in lines)
    pattern = np.array([[0.3, -0.2, 0.5], [0.1, 0.4, -0.3], [-0.6, 0.2, 0.1]])
    step = 2e-3

    def energy(sign):
        moved = _atoms()
        moved.positions += sign * step * pattern
        moved.calc = GxTB(excited_state=1, **TIGHT, **POST)
        return _quiet(moved.get_potential_energy)[0]

    slope = (energy(1) - energy(-1)) / (2 * step)
    assert -np.sum(forces * pattern) == pytest.approx(slope, abs=2e-4 * Hartree / Bohr, rel=0)


def test_helpers_without_the_model_refuse_it():
    calculator = GxTB(cpcmx="water")
    with pytest.raises(ValueError, match="cpcmx= is not supported by get_multipole_gradient"):
        calculator.get_multipole_gradient(1, atoms=_atoms())
