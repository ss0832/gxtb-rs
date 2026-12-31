# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of gxtb-rs.
"""The response with diffuse functions through Python, ASE and the command line."""

from pathlib import Path

import numpy as np
import pytest
from ase import Atoms
from ase.units import Hartree
from gxtb_rs import (
    BOHR_PER_ANGSTROM,
    GxTB,
    cli_main,
    excitations,
    polarizability,
    vibrational_spectra,
)
from hypothesis import given, settings
from hypothesis import strategies as st

tomllib = pytest.importorskip("tomllib")
MODEL = Path(__file__).parents[2] / "tests/fixtures/nn/mace-v003.gxnn"
NUMBERS = [8, 1, 1]
_R, _HALF = 0.9578 * BOHR_PER_ANGSTROM, np.radians(104.4776 / 2)
WATER = np.array([
    [0.0, 0.0, 0.0],
    [_R * np.sin(_HALF), 0.0, _R * np.cos(_HALF)],
    [-_R * np.sin(_HALF), 0.0, _R * np.cos(_HALF)],
])
TIGHT = {"scf_energy_tol": 1e-12, "scf_density_tol": 1e-10, "scf_residual_tol": 1e-10}


def write_xyz(path, numbers=("O", "H", "H"), positions=WATER):
    rows = "".join(f"{s} {x:.14f} {y:.14f} {z:.14f}\n" for s, (x, y, z) in zip(numbers, positions))
    path.write_text(f"{len(numbers)}\nbohr\n{rows}")
    return str(path)


def test_polarizability_matches_the_independent_prototype_in_every_interface(tmp_path, capfd):
    result = polarizability(NUMBERS, WATER, diffuse=True, **TIGHT)
    np.testing.assert_allclose(result["tensor"], np.diag([10.138004, 8.782573, 8.903517]), atol=1e-5)
    assert result["isotropic"] == pytest.approx(np.trace(result["tensor"]) / 3)
    assert result["converged"] and result["max_residual"] < 1e-9
    assert (result["added_functions"], result["dropped_functions"]) == (17, 0)
    assert result["warnings"] == []
    atoms = Atoms("OH2", positions=WATER / BOHR_PER_ANGSTROM)
    ase = GxTB().get_polarizability(atoms, diffuse=True)
    np.testing.assert_allclose(ase * BOHR_PER_ANGSTROM**3, result["tensor"], atol=1e-5)
    xyz = write_xyz(tmp_path / "water.xyz")
    assert cli_main([xyz, "--bohr", "--polarizability", "--diffuse", "--diffuse-memory-limit", "1024"]) == 0
    lines = capfd.readouterr().out.split("static dipole polarizability with diffuse functions")[1].splitlines()
    printed = np.array([[float(x) for x in line.split()] for line in lines[1:4]])
    np.testing.assert_allclose(printed, result["tensor"], atol=1e-5)
    assert "added functions: 17 (0 dropped" in "\n".join(lines)


def test_raman_changes_and_the_rest_of_the_spectrum_does_not(tmp_path, capfd):
    standard = vibrational_spectra(NUMBERS, WATER, raman=True, **TIGHT)
    diffuse = vibrational_spectra(NUMBERS, WATER, raman=True, diffuse=True, **TIGHT)
    for key in ("frequencies_cm", "ir_intensities", "apt", "hessian"):
        np.testing.assert_allclose(diffuse[key], standard[key], atol=1e-6)
    tensor = np.asarray(diffuse["dalpha_dr"]).reshape(9, 3, 3)
    assert np.abs(tensor - np.asarray(standard["dalpha_dr"]).reshape(9, 3, 3)).max() > 1.0
    # One displaced coordinate against differences through the other entry.
    h = 5e-3
    values = []
    for sign in (1, -1):
        moved = WATER.copy()
        moved[1, 0] += sign * h
        values.append(np.asarray(polarizability(NUMBERS, moved, diffuse=True, **TIGHT)["tensor"]))
    np.testing.assert_allclose(tensor[3], (values[0] - values[1]) / (2 * h), atol=2e-4)
    atoms = Atoms("OH2", positions=WATER / BOHR_PER_ANGSTROM)
    ase = GxTB().get_vibrational_spectra(atoms, raman=True, diffuse=True)
    np.testing.assert_allclose(ase["raman_activities"], diffuse["raman_activities"], rtol=1e-4, atol=1e-4)
    xyz, saved = write_xyz(tmp_path / "water.xyz"), tmp_path / "dalpha.txt"
    assert cli_main([xyz, "--bohr", "--raman", "--diffuse", "--dalphadr-save", str(saved)]) == 0
    assert "Raman (dalpha/dR) with diffuse functions" in capfd.readouterr().out
    np.testing.assert_allclose(np.loadtxt(saved).reshape(9, 3, 3), tensor, atol=1e-4)


@settings(max_examples=8, deadline=None)
@given(
    st.tuples(*[st.floats(-1, 1)] * 4).filter(lambda q: np.linalg.norm(q) > 0.2),
    st.tuples(*[st.floats(-20, 20)] * 3),
    st.permutations([0, 1, 2]),
)
def test_the_tensor_rotates_with_the_molecule(quaternion, shift, order):
    w, x, y, z = np.asarray(quaternion) / np.linalg.norm(quaternion)
    turn = np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])
    base = np.asarray(polarizability(NUMBERS, WATER, diffuse=True, **TIGHT)["tensor"])
    moved = (WATER @ turn.T + np.asarray(shift))[list(order)]
    numbers = [NUMBERS[i] for i in order]
    other = np.asarray(polarizability(numbers, moved, diffuse=True, **TIGHT)["tensor"])
    np.testing.assert_allclose(other, turn @ base @ turn.T, atol=1e-6)


def test_requests_outside_the_model_are_refused(tmp_path, capfd):
    for kwargs, name in [
        ({"efield": [0, 0, 1e-3]}, "a static electric field"),
        ({"etemp": 300.0}, "an electronic temperature"),
        ({"solvent": "water"}, "implicit solvation"),
        ({"cpcmx": "water"}, "implicit solvation"),
        ({"charge": 1}, "an odd number of electrons"),
        ({"charge": 1, "uhf": 1}, "an open-shell or unrestricted reference"),
        ({"uhf": 2}, "an open-shell or unrestricted reference"),
        ({"memory_limit_mib": 0}, "the memory limit is 0 B"),
    ]:
        with pytest.raises(ValueError, match=name):
            polarizability(NUMBERS, WATER, diffuse=True, **kwargs)
        with pytest.raises(ValueError, match=name):
            vibrational_spectra(NUMBERS, WATER, raman=True, diffuse=True, **kwargs)
    # An element without parameters, at each position of the input.
    for place in range(3):
        numbers = list(NUMBERS)
        numbers[place] = 9 if place else 16
        with pytest.raises(ValueError, match=f"atomic number {numbers[place]}"):
            polarizability(numbers, WATER, diffuse=True)
        with pytest.raises(ValueError, match=f"atomic number {numbers[place]}"):
            vibrational_spectra(numbers, WATER, raman=True, diffuse=True)
    with pytest.raises(ValueError, match="needs raman=True"):
        vibrational_spectra(NUMBERS, WATER, diffuse=True)
    for call in (polarizability, vibrational_spectra):
        with pytest.raises(ValueError, match="requires diffuse=True"):
            call(NUMBERS, WATER, memory_limit_mib=10)
        with pytest.raises(ValueError, match="64-bit"):
            call(NUMBERS, WATER, diffuse=True, memory_limit_mib=2**63)
        with pytest.raises((OverflowError, TypeError)):
            call(NUMBERS, WATER, diffuse=True, memory_limit_mib=-1)
    atoms = Atoms("OH2", positions=WATER / BOHR_PER_ANGSTROM)
    with pytest.raises(NotImplementedError, match="closed-shell reference"):
        GxTB(roks=True).get_vibrational_spectra(atoms, diffuse=True)

    xyz = write_xyz(tmp_path / "water.xyz")
    for flags, name in [
        (["--diffuse"], "changes --polarizability, --raman and --td"),
        (["--ir", "--diffuse"], "changes --polarizability, --raman and --td"),
        (["--raman", "--diffuse-memory-limit", "10"], "requires --diffuse"),
        (["--raman", "--diffuse", "--diffuse-memory-limit", "x"], "requires a number of MiB, got 'x'"),
        (["--raman", "--diffuse", "--diffuse-memory-limit"], "requires a number of MiB, got ''"),
        (["--raman", "--diffuse", "--diffuse-memory-limit", "0"], "the memory limit is 0 B"),
        (["--raman", "--diffuse", "--efield", "0,0,0.001"], "a static electric field"),
        (["--polarizability", "--diffuse", "--uhf", "2"], "an open-shell or unrestricted reference"),
    ]:
        assert cli_main([xyz, "--bohr", *flags]) != 0, flags
        assert name in capfd.readouterr().err, flags
    # Models and structures that the parameters do not describe.
    crystal = tmp_path / "cell.extxyz"
    rows = "".join(f"{s} {x:.9f} {y:.9f} {z:.9f}\n" for s, (x, y, z) in zip("OHH", WATER / BOHR_PER_ANGSTROM))
    crystal.write_text(f'3\nLattice="8 0 0 0 8 0 0 0 8" Properties=species:S:1:pos:R:3 pbc="T T T"\n{rows}')
    fluoride = write_xyz(tmp_path / "hf.xyz", ("H", "F"), [[0, 0, 0], [0, 0, 1.73]])
    for request in ("--polarizability", "--raman"):
        for arguments, name in [
            ([str(crystal)], "a periodic cell"),
            ([xyz, "--bohr", "--alpb", "water"], "implicit solvation"),
            ([xyz, "--bohr", "--cpcmx", "water"], "implicit solvation"),
            ([xyz, "--bohr", "--etemp", "300"], "an electronic temperature"),
            ([fluoride, "--bohr"], "atomic number 9"),
        ]:
            assert cli_main([*arguments, request, "--diffuse"]) != 0, arguments
            assert name in capfd.readouterr().err, arguments
    assert cli_main([xyz, "--bohr", "--raman", "--diffuse", "--nn", str(MODEL)]) != 0
    assert "does not take --nn" in capfd.readouterr().err


def test_a_stopped_solver_is_reported():
    with pytest.warns(UserWarning, match="diffuse response"):
        result = polarizability(NUMBERS, WATER, diffuse=True, response_max_iterations=1)
    assert not result["converged"] and result["max_residual"] > 1e-6 and result["warnings"]
    with pytest.raises(ValueError, match="converged responses"):
        vibrational_spectra(NUMBERS, WATER, raman=True, diffuse=True, response_max_iterations=1)


FORMAMIDE = [6, 8, 7, 1, 1, 1]
FORMAMIDE_XYZ = np.array([
    [0.02, 0.01, 0.05], [1.21, -0.03, 0.0], [-0.68, 1.18, -0.04],
    [-0.58, -0.94, 0.1], [-1.69, 1.2, 0.12], [-0.18, 2.05, -0.15],
]) * BOHR_PER_ANGSTROM
MODELS = [
    {"method": method, "triplets": triplets, "time_odd_exchange": whole}
    for method in ("tda", "rpa") for triplets in (False, True) for whole in (False, True)
]
LISTS = ("particle", "hole", "added", "singlet", "triplet")


def test_the_excitations_sum_to_the_polarizability_with_diffuse_functions():
    alpha = polarizability(NUMBERS, WATER, diffuse=True, **TIGHT)["tensor"]
    for whole in (False, True):
        states = excitations(
            NUMBERS, WATER, diffuse=True, method="rpa", n_states=1000, time_odd_exchange=whole, **TIGHT)
        dipoles = states["transition_dipoles"]
        total = 2 * np.einsum("nx,ny,n->xy", dipoles, dipoles, 1 / states["energies"])
        np.testing.assert_allclose(total, alpha, atol=1e-6)
        assert len(states["energies"]) == states["n_occupied"] * (states["n_virtual"] + 17)


@pytest.mark.parametrize("model", MODELS, ids=str)
def test_python_ase_and_the_command_line_give_the_same_excitations(model, tmp_path, capfd):
    shifts = {
        "particle": [0.01 * np.sin(k + 1) for k in range(9)],
        "hole": [0.01 * np.sin(2 * k + 1) for k in range(9)],
        "added": [0.01 * np.sin(3 * k + 1) for k in range(15)],
        "singlet": [0.05 * np.sin(4 * k + 1) for k in range(9)],
        "triplet": [0.05 * np.sin(5 * k + 1) for k in range(9)],
    }
    result = excitations(
        FORMAMIDE, FORMAMIDE_XYZ, n_states=4, diffuse=True, excitation_shifts=shifts, **model)
    plain = excitations(FORMAMIDE, FORMAMIDE_XYZ, n_states=4, diffuse=True, **model)
    assert np.abs(result["energies"] - plain["energies"]).max() > 1e-4
    assert result["converged"] and result["max_residual"] < 1e-6
    assert result["time_odd_exchange"] is model["time_odd_exchange"]
    expected_warnings = 2 if model["time_odd_exchange"] else 1
    assert sum("RESULT LIKELY WRONG" in line for line in result["warnings"]) == expected_warnings
    assert (result["method"], result["spin"]) == (
        model["method"], "triplet" if model["triplets"] else "singlet")
    assert result["parent_shells"] == [
        (atom, l) for atom in range(6) for l in range(2 if atom < 3 else 1)]
    assert result["added_shells"] == [
        (atom, l) for atom in range(6) for l in range(3 if atom < 3 else 2)]
    assert ((result["added_fraction"] > 0) & (result["added_fraction"] < 1)).all()
    assert {entry["channel"] for state in result["dominant"] for entry in state} <= {"restricted", "added"}
    for key in ("oscillator_strengths_velocity", "excited_gradient", "excited_hessian"):
        assert result[key] is None

    atoms = Atoms(FORMAMIDE, positions=FORMAMIDE_XYZ / BOHR_PER_ANGSTROM)
    with pytest.warns(UserWarning, match="RESULT LIKELY WRONG"):
        ase = GxTB().get_excitations(atoms, n_states=4, diffuse=True, excitation_shifts=shifts, **model)
    np.testing.assert_allclose(ase["energies"], result["energies_ev"], atol=1e-5)
    np.testing.assert_allclose(ase["oscillator_strengths"], result["oscillator_strengths"], atol=1e-6)
    for name in LISTS:
        np.testing.assert_allclose(
            ase["shift_derivatives"][name], result["shift_derivatives"][name], atol=1e-5)

    given = tmp_path / "shifts.toml"
    given.write_text("\n".join(f"{name} = {[float(v) for v in values]}" for name, values in shifts.items()))
    saved, spectrum = tmp_path / "derivatives.toml", tmp_path / "spectrum.dat"
    command = [
        write_xyz(tmp_path / "formamide.xyz", "CONHHH", FORMAMIDE_XYZ), "--bohr", "--td", "4", "--diffuse",
        "--excitation-shifts", str(given), "--shift-derivatives-save", str(saved),
        "--td-spectrum", str(spectrum),
    ]
    command += ["--td-full"] * (model["method"] == "rpa") + ["--td-triplet"] * model["triplets"]
    command += ["--time-odd-exchange"] * model["time_odd_exchange"]
    assert cli_main(command) == 0
    out, err = capfd.readouterr()
    assert (out + err).count("RESULT LIKELY WRONG") == expected_warnings
    title = f"{model['method'].upper()} {result['spin']} excitations with diffuse functions (4 states"
    table = [line.split() for line in out.split(title)[1].splitlines()[2:6]]
    np.testing.assert_allclose([float(row[1]) for row in table], result["energies"], atol=2e-6)
    np.testing.assert_allclose([float(row[4]) for row in table], result["oscillator_strengths"], atol=2e-5)
    np.testing.assert_allclose([float(row[5]) for row in table], result["added_fraction"], atol=1e-3)
    assert ("time-odd exchange included" in out) is model["time_odd_exchange"]
    document = tomllib.loads(saved.read_text())
    assert [(s["atom"], s["angular_momentum"]) for s in document["added_shells"]] == result["added_shells"]
    assert [(s["atom"], s["angular_momentum"]) for s in document["parent_shells"]] == result["parent_shells"]
    for k, state in enumerate(document["states"]):
        assert state["omega"] == pytest.approx(result["energies"][k], abs=1e-6)
        for name in LISTS:
            np.testing.assert_allclose(
                state["shift_derivatives"][name], result["shift_derivatives"][name][k], atol=1e-5)
    sticks = [line.split() for line in spectrum.read_text().splitlines() if line.startswith("# stick ")]
    np.testing.assert_allclose([float(row[3]) for row in sticks], result["energies_ev"], atol=1e-4)
    np.testing.assert_allclose([float(row[5]) for row in sticks], result["oscillator_strengths"], atol=2e-5)


@pytest.mark.parametrize("name", ["mace-v003", "density-v008", "bundled"])
def test_stored_network_weights_serve_every_interface(name, tmp_path, capfd):
    weights = name if name == "bundled" else str(MODEL.with_name(f"{name}.gxnn"))
    request = {"n_states": 4, "diffuse": True, "time_odd_exchange": True}
    plain = excitations(NUMBERS, WATER, **request)["energies"]
    result = excitations(NUMBERS, WATER, nn_model=weights, **request)
    assert sum("RESULT LIKELY WRONG" in line for line in result["warnings"]) == 3
    assert np.abs(result["energies"] - plain).max() > 1e-5
    atoms = Atoms("OH2", positions=WATER / BOHR_PER_ANGSTROM)
    calculator = GxTB(nn_model=weights)
    ase = calculator.get_excitations(atoms, **request)
    np.testing.assert_allclose(ase["energies"], result["energies_ev"], atol=1e-4)
    alpha = polarizability(NUMBERS, WATER, diffuse=True, nn_model=weights)
    assert sum("RESULT LIKELY WRONG" in line for line in alpha["warnings"]) == 1
    alpha = alpha["tensor"]
    np.testing.assert_allclose(
        calculator.get_polarizability(atoms, diffuse=True) * BOHR_PER_ANGSTROM**3, alpha, atol=1e-4)
    xyz = write_xyz(tmp_path / "water.xyz")
    command = [xyz, "--bohr", "--nn", weights, "--diffuse", "--td", "4", "--time-odd-exchange", "--polarizability"]
    assert cli_main(command) == 0
    out = capfd.readouterr().out
    assert "takes the ground state of the network model" in out
    rows = out.split("dominant (d: added orbital)\n")[1].splitlines()[:4]
    np.testing.assert_allclose([float(row.split()[1]) for row in rows], result["energies"], atol=2e-6)
    lines = out.split("static dipole polarizability with diffuse functions")[1].splitlines()[1:4]
    np.testing.assert_allclose([[float(x) for x in line.split()] for line in lines], alpha, atol=1e-5)
    with pytest.raises(ValueError, match="NN-xTB spectra do not take it"):
        vibrational_spectra(NUMBERS, WATER, raman=True, diffuse=True, nn_model=weights)


@pytest.mark.parametrize("model", MODELS, ids=str)
def test_python_ase_and_the_command_line_give_the_same_excited_gradient(model, tmp_path, capfd):
    states = {"n_states": 3, "diffuse": True, **model}
    plain = excitations(FORMAMIDE, FORMAMIDE_XYZ, **states)
    result = excitations(FORMAMIDE, FORMAMIDE_XYZ, gradient_state=2, **states)
    np.testing.assert_allclose(result["energies"], plain["energies"], atol=1e-8)
    assert result["converged"] and "RESULT LIKELY WRONG" in "".join(result["warnings"])
    gradient = result["excited_gradient"]
    assert gradient["state"] == 2 and gradient["z_residual"] < 1e-6
    # The difference of two energies along a direction that moves every atom.
    direction = np.cos(1.3 * np.arange(18)).reshape(6, 3)
    ends = [
        excitations(FORMAMIDE, FORMAMIDE_XYZ + step * direction, **states, **TIGHT)["energies"][1]
        for step in (2e-3, -2e-3)
    ]
    slope = (gradient["excitation_gradient"] * direction).sum()
    assert slope == pytest.approx((ends[0] - ends[1]) / 4e-3, abs=2e-5)
    assert abs(slope) > 1e-2

    atoms = Atoms(FORMAMIDE, positions=FORMAMIDE_XYZ / BOHR_PER_ANGSTROM)
    ase = GxTB().get_excitations(atoms, gradient_state=2, **states)["excited_gradient"]
    factor = Hartree * BOHR_PER_ANGSTROM
    for key in ("excitation_gradient", "total_gradient"):
        np.testing.assert_allclose(ase[key], gradient[key] * factor, atol=2e-5)

    command = [write_xyz(tmp_path / "formamide.xyz", "CONHHH", FORMAMIDE_XYZ), "--bohr", "--td", "3",
               "--diffuse", "--td-state", "2"]
    command += ["--td-full"] * (model["method"] == "rpa") + ["--td-triplet"] * model["triplets"]
    command += ["--time-odd-exchange"] * model["time_odd_exchange"]
    assert cli_main(command) == 0
    out = capfd.readouterr().out
    assert "excited-state analytic gradient (state 2" in out
    for title, key in [("  d(omega)/dR", "excitation_gradient"), ("  total excited-state", "total_gradient")]:
        rows = [line.split()[1:] for line in out.split(title)[1].splitlines()[1:7]]
        np.testing.assert_allclose(np.array(rows, float), gradient[key], atol=1e-6)


def test_the_first_order_energy_follows_the_shift_derivatives():
    base = excitations(FORMAMIDE, FORMAMIDE_XYZ, n_states=1, diffuse=True, **TIGHT)
    for name in LISTS:
        slopes = base["shift_derivatives"][name][0]
        direction = np.cos(1.7 * np.arange(len(slopes)))
        energies = [
            excitations(
                FORMAMIDE, FORMAMIDE_XYZ, n_states=1, diffuse=True,
                excitation_shifts={name: step * direction}, **TIGHT)["energies"][0]
            for step in (1e-3, -1e-3)
        ]
        assert (energies[0] - energies[1]) / 2e-3 == pytest.approx(slopes @ direction, abs=2e-5)
    assert not base["shift_derivatives"]["triplet"].any()


def test_excitation_requests_outside_the_diffuse_model_are_refused_by_name(tmp_path, capfd):
    for kwargs, message in [
        ({"gradient_state": 1, "excitation_shifts": {}}, "does not take excitation_shifts"),
        ({"gradient_state": 1, "nn_model": "bundled"}, "neural-network"),
        ({"hessian_state": 1}, "hessian_state"),
        ({"efield": [0.0, 0.0, 0.01]}, "electric field"),
        ({"etemp": 0.01}, "electronic temperature"),
        ({"uhf": 2}, "open-shell"),
        ({"solvent": "water"}, "solvation"),
        ({"cell": np.eye(3) * 20}, "cell"),
        ({"memory_limit_mib": 0}, "memory"),
        ({"excitation_shifts": {"particles": [0.0]}}, "unknown list 'particles'"),
        ({"excitation_shifts": {"added": [0.0]}}, "'added' have 1 numbers for 7 added shells"),
    ]:
        with pytest.raises(ValueError, match=message):
            excitations(NUMBERS, WATER, diffuse=True, **kwargs)
    for kwargs in ({"memory_limit_mib": 100}, {"excitation_shifts": {}}):
        with pytest.raises(ValueError, match="requires diffuse=True"):
            excitations(NUMBERS, WATER, **kwargs)
    xyz = write_xyz(tmp_path / "water.xyz")
    shifts = tmp_path / "shifts.toml"
    shifts.write_text("added = [0.0]\n")
    other = tmp_path / "other.toml"
    other.write_text("particles = [0.0]\n")
    capfd.readouterr()
    for arguments, message in [
        (["--diffuse"], "give one of them"),
        (["--td", "2", "--diffuse", "--td-state", "1", "--excitation-shifts", str(shifts)],
         "does not take --excitation-shifts"),
        (["--td", "2", "--diffuse", "--td-state", "1", "--nn", "bundled"],
         "--nn cannot be combined with --td-state"),
        (["--td", "2", "--diffuse", "--td-state", "3"], "2 were requested"),
        (["--td", "2", "--diffuse", "--td-hessian", "1"], "does not take --td-hessian"),
        (["--td", "2", "--diffuse", "--td-ecd"], "does not take --td-ecd"),
        (["--td", "2", "--diffuse", "--td-ecd-giao"], "does not take --td-ecd-giao"),
        (["--td", "2", "--diffuse", "--opt-excited", "1"], "does not take --opt-excited"),
        (["--td", "2", "--diffuse", "--fc-spectrum", "x"], "does not take --fc-spectrum"),
        (["--td", "2", "--excitation-shifts", str(shifts)], "requires --td N --diffuse"),
        (["--polarizability", "--diffuse", "--shift-derivatives-save", "x"], "requires --td N --diffuse"),
        (["--td", "2", "--diffuse", "--excitation-shifts", str(shifts)], "'added' have 1 numbers"),
        (["--td", "2", "--diffuse", "--excitation-shifts", str(other)], "unknown field `particles`"),
        (["--td", "2", "--diffuse", "--excitation-shifts", str(tmp_path / "none")], "cannot read"),
    ]:
        assert cli_main([xyz, "--bohr", *arguments]) != 0
        captured = capfd.readouterr()
        assert message in captured.out + captured.err, arguments
