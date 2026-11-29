# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of gxtb-rs.
"""Independent reference calculations and public CLI, native and ASE parity."""

import math
import os
import subprocess
import sys

import numpy as np
import pytest
from gxtb_rs import gxtb_native, gxtb_rs
from gxtb_rs.gxtb_ase import GxTB


def diagnostic(request):
    native = gxtb_native.response_diagnostic(request)
    assert gxtb_rs.response_diagnostic(request) == native
    assert GxTB().get_response_diagnostic(request) == native
    return native


def cli_response(request, tmp_path):
    tomllib = pytest.importorskip("tomllib")
    path = tmp_path / "request.toml"
    path.write_text(request, encoding="utf-8")
    executable = os.environ.get("GXTB_DIAGNOSTIC_CLI")
    command = (
        [executable]
        if executable
        else [
            sys.executable,
            "-c",
            "import sys; from gxtb_rs import cli_main; raise SystemExit(cli_main(sys.argv[1:]))",
        ]
    )
    run = subprocess.run(
        [*command, "--response-diagnostic", str(path)],
        check=False, capture_output=True, text=True,
    )
    assert run.returncode == 0, run.stderr or run.stdout
    return tomllib.loads(run.stdout)


def occupation_request():
    return """
kind = "occupation"
kt_hartree = 0.03
delta_kt_hartree = 0.007
ensemble = { type = "canonical" }

[[channels]]
chemical_potential_hartree = 0.004
f_max = 2.0
[[channels.points]]
weight = 0.3
energies_hartree = [-0.08, -0.012, 0.031, 0.14]
delta_energies_hartree = [0.013, -0.008, 0.024, 0.005]
[[channels.points]]
weight = 0.7
energies_hartree = [-0.09, -0.017, 0.018, 0.11]
delta_energies_hartree = [-0.016, 0.019, -0.017, 0.02]
"""


def test_occupation(tmp_path, record_property):
    response = diagnostic(occupation_request())
    assert cli_response(occupation_request(), tmp_path) == response
    energy = np.array([[-0.08, -0.012, 0.031, 0.14], [-0.09, -0.017, 0.018, 0.11]])
    shift = np.array([[0.013, -0.008, 0.024, 0.005], [-0.016, 0.019, -0.017, 0.02]])
    weights = np.array([0.3, 0.7])
    mu0 = 0.004

    def populations(mu, step):
        return 2.0 / (1.0 + np.exp((energy + step * shift - mu) / (0.03 + step * 0.007)))

    target = weights @ populations(mu0, 0.0).sum(axis=1)

    def equilibrium(step):
        left, right = -0.5, 0.5
        for _ in range(70):
            mu = (left + right) / 2
            if weights @ populations(mu, step).sum(axis=1) < target:
                left = mu
            else:
                right = mu
        return mu, populations(mu, step)

    max_error = 0.0
    for step in (1e-3, 5e-4, 2.5e-4, 1.25e-4):
        mu_plus, f_plus = equilibrium(step)
        mu_minus, f_minus = equilibrium(-step)
        central = (f_plus - f_minus) / (2 * step)
        max_error = max(max_error, float(np.max(np.abs(response["delta_f"][0] - central))))
        np.testing.assert_allclose(response["delta_f"][0], central, rtol=0, atol=2e-8)
        np.testing.assert_allclose(response["delta_mu_hartree"], [(mu_plus - mu_minus) / (2 * step)],
                                   rtol=0, atol=1e-9)
    np.testing.assert_allclose(response["delta_particles"], [0.0], atol=1e-14)
    f0 = populations(mu0, 0.0)
    np.testing.assert_allclose(response["fermi_dos_inverse_hartree"],
                               [weights @ (f0 * (1 - f0 / 2)).sum(axis=1) / 0.03])
    record_property("max_band_finite_difference_error", max_error)


UNIFORM = """
kind = "spectral"
constraint = "fixed-chemical-potential"
source_hartree = [[[0.03, 0.0], [0.2, -0.07]], [[0.1, 0.08], [-0.02, 0.0]]]
frequency = { type = "retarded", omega_hartree = 0.18, eta_hartree = 0.04 }
reference = { type = "integer", energies_hartree = [-0.2, 0.3], occupations = [1.0, 0.0], f_max = 1.0 }
"""


def complex_entries(values):
    components = np.asarray(values)
    return components[..., 0] + 1j * components[..., 1]


def request_matrix(values):
    return np.stack([values.real, values.imag], axis=-1).tolist()


def test_uniform_spectral(tmp_path, record_property):
    output = diagnostic(UNIFORM)
    assert cli_response(UNIFORM, tmp_path) == output
    source = np.array([[0.03, 0.2 - 0.07j], [0.1 + 0.08j, -0.02]])
    energies = np.array([-0.2, 0.3])
    occupations = np.array([1.0, 0.0])
    bare = (occupations[None, :] - occupations[:, None]) / (
        0.18 + 0.04j - energies[:, None] + energies[None, :]
    )
    density = complex_entries(output["delta_density"])
    np.testing.assert_allclose(density, bare * source, rtol=2e-13, atol=1e-15)
    record_property("max_complex_error", float(np.max(np.abs(density - bare * source))))
    assert output["transfer_fractional"] == [0.0] * 3


@pytest.mark.parametrize("screened", [False, True], ids=["bare", "screened"])
def test_rectangular_spectral_and_screened(screened, tmp_path, record_property):
    bra = np.array([-0.32, 0.02, 0.33])
    ket = np.array([-0.19, 0.18])
    source = np.array([[0.13, -0.21j], [0.44, 0.27j], [-0.4 + 0.12j, -0.19]])
    kt, mu, frequency = 0.13, 0.012, 0.19 + 0.08j
    f_bra = 1.0 / (1.0 + np.exp((bra - mu) / kt))
    f_ket = 1.0 / (1.0 + np.exp((ket - mu) / kt))
    chi = (f_ket[None, :] - f_bra[:, None]) / (frequency - bra[:, None] + ket[None, :])
    kernel = 0.015 * np.eye(6) + (0.003 + 0.006j) * np.triu(np.ones((6, 6)), 1)
    expected = chi * source
    kernel_arg = ""
    if screened:
        matrix = np.eye(6) - chi.reshape(-1, 1) * kernel
        expected = np.linalg.solve(matrix, expected.ravel()).reshape(3, 2)
        kernel_arg = f"kernel_hartree = {request_matrix(kernel)}"
    kind = "screened" if screened else "spectral"
    request = f"""
kind = "{kind}"
constraint = "fixed-number"
source_hartree = {request_matrix(source)}
{kernel_arg}
frequency = {{ type = "retarded", omega_hartree = 0.19, eta_hartree = 0.08 }}
reference = {{ type = "thermal", energies_hartree = [-0.19, 0.18], kt_hartree = 0.13, chemical_potential_hartree = 0.012, f_max = 1.0 }}
[pair]
transfer_fractional = [0.25, 0.125, 0.0]
bra_energies_hartree = [-0.32, 0.02, 0.33]
"""
    output = diagnostic(request)
    assert cli_response(request, tmp_path) == output
    density = complex_entries(output["delta_density"])
    np.testing.assert_allclose(density, expected, rtol=1e-9, atol=1e-11)
    record_property("max_complex_error", float(np.max(np.abs(density - expected))))
    assert output["transfer_fractional"] == [0.25, 0.125, 0.0]
    if screened:
        assert output["operator_applications"] > 1
        assert output["converged"] and output["relative_residual"] < 1e-10
        record_property("measured_relative_residual", output["relative_residual"])


def test_matsubara_screening_at_zero_transfer(tmp_path, record_property):
    energies = np.array([-0.32, 0.18])
    kt, mu, index = 0.13, 0.012, 2
    source = np.array([[0.13, -0.21j], [0.44, 0.27j]])
    kernel = 0.025 * np.eye(4) + (0.004 - 0.007j) * np.triu(np.ones((4, 4)), 1)
    occupation = 1.0 / (1.0 + np.exp((energies - mu) / kt))
    chi = (occupation[None, :] - occupation[:, None]) / (
        2j * np.pi * index * kt - energies[:, None] + energies[None, :]
    )
    expected = np.linalg.solve(
        np.eye(4) - chi.reshape(-1, 1) * kernel,
        (chi * source).ravel(),
    ).reshape(2, 2)
    request = f"""
kind = "screened"
constraint = "fixed-chemical-potential"
source_hartree = {request_matrix(source)}
kernel_hartree = {request_matrix(kernel)}
frequency = {{ type = "matsubara", index = {index}, kt_hartree = {kt} }}
[reference]
type = "thermal"
energies_hartree = {energies.tolist()}
kt_hartree = {kt}
chemical_potential_hartree = {mu}
f_max = 1.0
"""
    result = diagnostic(request)
    assert cli_response(request, tmp_path) == result
    assert result["converged"]
    density = complex_entries(result["delta_density"])
    np.testing.assert_allclose(density, expected, rtol=1e-10, atol=2e-13)
    record_property("max_complex_error", float(np.max(np.abs(density - expected))))


def synthetic_request(phase, mu, mesh=36):
    return f"""
kind = "synthetic-magnetism"
t1_hartree = 1.0
t2_hartree = 0.15
phase_radian = {phase}
mass_hartree = 0.3
mesh = [{mesh}, {mesh}]
chemical_potential_hartree = {mu}
"""


def test_synthetic_magnetism(tmp_path):
    request = synthetic_request(np.pi / 2, 0.08)
    plus = diagnostic(request)
    assert cli_response(request, tmp_path) == plus
    minus = diagnostic(synthetic_request(np.pi / 2, -0.08))
    reverse = diagnostic(synthetic_request(-np.pi / 2, 0.08))
    symmetric = diagnostic(synthetic_request(0.0, -0.4))
    assert plus["model"] == "synthetic-haldane"
    assert abs(plus["chern"]) == pytest.approx(1.0, abs=2e-12)
    assert reverse["chern"] == pytest.approx(-plus["chern"], abs=2e-12)
    assert plus["minimum_gap_hartree"] > 0.0
    assert plus["chemical_potential_margin_hartree"] > 0.0
    assert abs(plus["dm_dmu_au_per_hartree"][2]) > 1e-5
    derivative = abs(plus["dm_dmu_au_per_hartree"][2])
    coarse = diagnostic(synthetic_request(np.pi / 2, 0.08, 18))
    reference = 1.0 / (2 * np.pi * 137.035999084)
    assert abs(derivative - reference) < abs(abs(coarse["dm_dmu_au_per_hartree"][2]) - reference)
    assert derivative == pytest.approx(reference, rel=5e-3)
    np.testing.assert_allclose(
        plus["dm_dmu_au_per_hartree"],
        (np.asarray(plus["magnetization_au"]) - minus["magnetization_au"]) / 0.16,
        atol=2e-14,
    )
    np.testing.assert_allclose(plus["magnetization_au"], -np.asarray(reverse["magnetization_au"]),
                               atol=2e-14)
    np.testing.assert_allclose(symmetric["magnetization_au"], [0.0] * 3, atol=1e-14)


@pytest.mark.parametrize("request_text", [
    UNIFORM.replace("eta_hartree = 0.04", "eta_hartree = 0.0"),
    UNIFORM.replace("[0.1, 0.08]", "[nan, 0.08]"),
    UNIFORM.replace("kind = ", "typo = 0\nkind = "),
])
def test_invalid_diagnostic(request_text):
    with pytest.raises(ValueError):
        gxtb_native.response_diagnostic(request_text)


HEH_NUMBERS = [2, 1]
HEH_POSITIONS = np.array([[0.0, 0.0, 0.0], [0.1, 0.2, 1.45]])
HEH_SCF = {
    "scf_energy_tol": 1e-12,
    "scf_density_tol": 1e-10,
    "scf_residual_tol": 1e-10,
}
HEH_GEOMETRY = f"""
[geometry]
atomic_numbers = {HEH_NUMBERS}
positions_bohr = {HEH_POSITIONS.tolist()}
charge = 1
scf_energy_tolerance = 1e-12
scf_density_tolerance = 1e-10
scf_residual_tolerance = 1e-10
"""


@pytest.mark.parametrize("kt", [0.0, 0.08], ids=["integer", "smeared"])
def test_gxtb_spectral_polarizability(kt, tmp_path, record_property):
    request = 'kind = "spectral-polarizability"\n' + HEH_GEOMETRY
    request += f"electronic_kt_hartree = {kt}\n"
    value = diagnostic(request)
    assert cli_response(request, tmp_path) == value
    assert value["converged"]
    assert max(value["relative_residuals"]) <= 1e-10
    np.testing.assert_allclose(value["delta_particles_per_atomic_field"], [0.0] * 3, atol=2e-12)

    scf = dict(HEH_SCF, etemp=kt / 3.166808578545117e-06)
    reference = gxtb_native.single_point(HEH_NUMBERS, HEH_POSITIONS, charge=1, orbitals=True, **scf)
    occupations = reference["orbitals"]["restricted"]["occupations"]
    if kt > 0:
        assert np.count_nonzero((1e-3 < occupations) & (occupations < 2 - 1e-3)) >= 2
    else:
        assert np.all((occupations == 0) | (occupations == 2))
    usual = gxtb_native.polarizability(HEH_NUMBERS, HEH_POSITIONS, charge=1, **scf)
    screened = np.asarray(value["screened_tensor_bohr_cubed"])
    assert np.max(np.abs(screened - np.asarray(value["bare_tensor_bohr_cubed"]))) > 1e-3
    np.testing.assert_allclose(screened, usual["tensor"], rtol=1e-8, atol=1e-10)
    record_property("max_error_vs_standard", float(np.max(np.abs(screened - usual["tensor"]))))
    record_property("max_gmres_relative_residual", max(value["relative_residuals"]))
    errors = []
    for step in (2e-4, 1e-4, 5e-5, 2.5e-5):
        max_error = 0.0
        for axis, direction in enumerate(np.eye(3)):
            dipole = [
                np.asarray(gxtb_native.single_point(
                    HEH_NUMBERS, HEH_POSITIONS, charge=1, efield=sign * step * direction, **scf,
                )["dipole"])
                for sign in (1.0, -1.0)
            ]
            numeric = (dipole[0] - dipole[1]) / (2 * step)
            max_error = max(max_error, float(np.max(np.abs(screened[:, axis] - numeric))))
            np.testing.assert_allclose(screened[:, axis], numeric, rtol=1e-5, atol=3e-7)
        errors.append(max_error)
    record_property("max_dipole_derivative_errors", errors)


def test_field_taylor(tmp_path, record_property):
    request = 'kind = "taylor"\norder = 2\ndirection = {type = "field", axes = [0, 2]}\n'
    request += HEH_GEOMETRY
    value = diagnostic(request)
    assert cli_response(request, tmp_path) == value
    assert value["direction_units"] == "atomic-electric-field"
    assert value["converged"] and value["solve_count"] == 5
    dipole = np.asarray(gxtb_native.single_point(
        HEH_NUMBERS, HEH_POSITIONS, charge=1, **HEH_SCF,
    )["dipole"])
    alpha = np.asarray(gxtb_native.polarizability(
        HEH_NUMBERS, HEH_POSITIONS, charge=1, **HEH_SCF,
    )["tensor"])
    expected = {(1, 0): -dipole[0], (0, 1): -dipole[2], (2, 0): -alpha[0, 0],
                (1, 1): -alpha[0, 2], (0, 2): -alpha[2, 2]}
    max_error = 0.0
    for row in value["coefficients"]:
        index = tuple(row["alpha"])
        max_error = max(max_error, abs(row["energy_derivative"] - expected[index]))
        np.testing.assert_allclose(row["energy_derivative"], expected[index], atol=2e-8)
        factor = math.prod(math.factorial(n) for n in index)
        assert factor * row["energy_coefficient"] == row["energy_derivative"]
    record_property("max_field_derivative_error", max_error)


def test_nuclear_taylor(tmp_path, record_property):
    pattern = np.array([[-0.1, -0.15, -0.4], [0.1, 0.15, 0.4]])
    request = (
        'kind = "taylor"\norder = 2\n'
        f'direction = {{type = "nuclear-pattern", pattern = {pattern.tolist()}}}\n'
        + HEH_GEOMETRY
    )
    value = diagnostic(request)
    assert cli_response(request, tmp_path) == value
    assert value["direction_units"] == "bohr"
    assert value["converged"] and value["solve_count"] == 2
    analytic = {row["alpha"][0]: row["energy_derivative"] for row in value["coefficients"]}

    def response(step):
        state = gxtb_native.single_point(
            HEH_NUMBERS, HEH_POSITIONS + step * pattern, charge=1, gradient=True, **HEH_SCF,
        )
        return state["energy"], np.sum(np.asarray(state["gradient"]) * pattern)

    differences = []
    for step in (1e-3, 5e-4, 2.5e-4, 1.25e-4):
        plus, minus = response(step), response(-step)
        differences.append((np.asarray(plus) - minus) / (2 * step))
    max_error = 0.0
    for coarse, fine in zip(differences, differences[1:]):
        extrapolated = (4 * fine - coarse) / 3
        max_error = max(max_error, float(np.max(np.abs(extrapolated - [analytic[1], analytic[2]]))))
        np.testing.assert_allclose([analytic[1], analytic[2]], extrapolated, rtol=0, atol=1e-9)
    record_property("max_richardson_error", max_error)


def test_third_field_assembly(tmp_path, record_property):
    request = 'kind = "third-field-derivative"\n' + HEH_GEOMETRY
    value = diagnostic(request)
    assert cli_response(request, tmp_path) == value
    derivative = np.asarray(value["derivative_atomic_units"])
    assert value["provenance"] == "analytic-2n+1"
    assert value["converged"] and value["solve_count"] == 3
    assert derivative.shape == (3, 3, 3)
    assert np.max(np.abs(derivative)) > 1e-4
    max_error = 0.0
    for step in (8e-4, 4e-4, 2e-4, 1e-4):
        for axis, direction in enumerate(np.eye(3)):
            alpha = [
                np.asarray(gxtb_native.polarizability(
                    HEH_NUMBERS, HEH_POSITIONS, charge=1, efield=sign * step * direction, **HEH_SCF,
                )["tensor"])
                for sign in (1.0, -1.0)
            ]
            numeric = -(alpha[0] - alpha[1]) / (2 * step)
            max_error = max(max_error, float(np.max(np.abs(derivative[:, :, axis] - numeric))))
            np.testing.assert_allclose(derivative[:, :, axis], numeric, rtol=6e-5, atol=3e-6)
    record_property("max_27_component_difference_error", max_error)


@pytest.mark.parametrize("periodic", [False, True])
def test_streamed_gradient(periodic, tmp_path, record_property):
    request = 'kind = "streamed-gradient"\n'
    if periodic:
        numbers = [1, 1]
        positions = np.array([[0.0, 0.0, 0.0], [0.30, 0.53, 1.39]])
        cell = np.array([[8.1, 0, 0], [0.1, 8.3, 0], [0.05, 0.2, 8.5]])
        request += f"""
[geometry]
atomic_numbers = {numbers}
positions_bohr = {positions.tolist()}
cell_bohr = {cell.tolist()}
"""
        reference = gxtb_native.periodic_single_point(numbers, positions, cell, forces=True)
        gradient = -np.asarray(reference["forces"])
    else:
        request += HEH_GEOMETRY
        reference = gxtb_native.single_point(
            HEH_NUMBERS, HEH_POSITIONS, charge=1, gradient=True, **HEH_SCF,
        )
        gradient = np.asarray(reference["gradient"])
    value = diagnostic(request)
    assert cli_response(request, tmp_path) == value
    assert value["converged"] and value["scf_cycles"] > 0
    assert value["provenance"] == "analytic-streamed"
    assert value["adjoint_legs"] and value["derivative_families"]
    assert np.max(np.abs(gradient)) > 1e-4
    assert value["energy_hartree"] == pytest.approx(reference["energy"], abs=3e-10)
    np.testing.assert_allclose(value["gradient_hartree_per_bohr"], gradient, atol=3e-10)
    record_property("max_gradient_error", float(np.max(np.abs(value["gradient_hartree_per_bohr"] - gradient))))


def test_periodic_converse_nmr_rejects_nonbulk_and_invalid_controls():
    from ase import Atoms
    from gxtb_rs.gxtb_ase import Bohr

    numbers = np.array([1, 1], dtype=np.int64)
    positions = np.array([[0.0, 0.0, 0.0], [0.1, 0.2, 1.4]])
    cell = np.diag([5.5, 5.8, 7.1])
    request = f"""
kind = "converse-nmr"
[geometry]
atomic_numbers = {numbers.tolist()}
positions_bohr = {positions.tolist()}
cell_bohr = {cell.tolist()}
periodic_axes = [true, true, false]
"""
    with pytest.raises(NotImplementedError, match="converse NMR shielding for a slab"):
        gxtb_native.response_diagnostic(request)
    atoms = Atoms(numbers=numbers, positions=positions * Bohr, cell=cell * Bohr, pbc=[True, True, False])
    with pytest.raises(NotImplementedError, match="needs a 3D bulk cell"):
        GxTB().get_converse_nmr_shieldings(atoms)
    with pytest.raises(ValueError, match="kpoints must be positive"):
        gxtb_native.converse_nmr_shieldings(numbers, positions, cell, kpoints=(0, 1, 1))
    with pytest.raises(ValueError, match="cutoffs must be finite and positive"):
        gxtb_rs.converse_nmr_shieldings(numbers, positions, cell, real_cutoff_bohr=float("inf"))


@pytest.mark.skipif(os.getenv("GXTB_API_SLOW") != "1", reason="periodic valence nuclear response")
@pytest.mark.parametrize("grid", [(1, 1, 1), (2, 1, 1)])
def test_periodic_converse_nmr_public_entrances(grid, tmp_path, record_property):
    from ase import Atoms
    from gxtb_rs.gxtb_ase import Bohr

    numbers = np.array([3, 1], dtype=np.int64)
    positions = np.array([[0.0, 0.0, 0.0], [1.9, 0.35, -0.24]])
    cell = np.array([[5.3, 0.0, 0.0], [0.21, 5.5, 0.0], [-0.15, 0.32, 5.9]])
    request = f"""
kind = "converse-nmr"
kpoints = {list(grid)}
real_cutoff_bohr = 7.2
reciprocal_cutoff_inverse_bohr = 8.0
[geometry]
atomic_numbers = {numbers.tolist()}
positions_bohr = {positions.tolist()}
cell_bohr = {cell.tolist()}
"""
    cli = cli_response(request, tmp_path)
    controls = {"kpoints": grid, "real_cutoff_bohr": 7.2, "reciprocal_cutoff_inverse_bohr": 8.0}
    native = gxtb_native.converse_nmr_shieldings(numbers, positions, cell, **controls)
    assert gxtb_rs.converse_nmr_shieldings(numbers, positions, cell, **controls) == native
    assert cli == native
    atoms = Atoms(numbers=numbers, positions=positions * Bohr, cell=cell * Bohr, pbc=True)
    with pytest.warns(UserWarning, match="SCF-grid Fock interpolation"):
        ase = GxTB(kpts=grid).get_converse_nmr_shieldings(
            atoms, real_cutoff_angstrom=7.2 * Bohr, reciprocal_cutoff_inverse_angstrom=8.0 / Bohr,
        )
    assert cli["converged"] and cli["provenance"] == "Analytic"
    assert cli["relative_residual"] <= 1e-10 and cli["operator_applications"] > 0
    assert cli["kpoints"] == list(grid)
    assert ase["provenance"] == cli["provenance"]
    assert cli["cell_volume_bohr_cubed"] == pytest.approx(np.linalg.det(cell), rel=1e-12)
    assert ase["cell_volume_bohr_cubed"] == pytest.approx(cli["cell_volume_bohr_cubed"], rel=1e-12)
    values = np.asarray(cli["sigma_ppm"])
    assert values.shape == (2, 3, 3)
    assert np.max(np.abs(values)) > 1e-4
    np.testing.assert_allclose(ase["sigma_ppm"], values, rtol=1e-9, atol=1e-8)
    record_property("max_ase_shielding_difference_ppm", float(np.max(np.abs(ase["sigma_ppm"] - values))))
    record_property("max_relative_residual", cli["relative_residual"])
