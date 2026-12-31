# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of gxtb-rs.
"""Molecular attachment spectra against independent s-Gaussian and radial integrals."""

from itertools import product
from math import erf, exp, gamma, pi, sqrt

import numpy as np
import pytest
from _ase_native import in_atomic_units
from ase import Atoms
from gxtb_rs import (
    BOHR_PER_ANGSTROM,
    GxTB,
    cli_main,
    extended_energy_gradient,
    extended_energy_hessian,
    extended_excitations,
    ionic_attachment_excitations,
    ionic_energy_gradient,
    ionic_energy_hessian,
    ionic_parent_excitations,
    ionic_spin_orbit_excitations,
    ionic_virtual_orbitals,
    single_point,
)
from hypothesis import given, settings
from hypothesis import strategies as st
from numpy.typing import NDArray


@pytest.mark.parametrize("parent_orthogonal", [False, True])
def test_ionic_nuclear_gradient_interfaces(parent_orthogonal, tmp_path, capfd):
    direction = np.array([0.31, -0.46, 0.83])
    axis = direction / np.linalg.norm(direction)
    coordinates = np.stack((-0.7 * axis, 0.7 * axis))
    atoms = Atoms("H2", positions=coordinates / BOHR_PER_ANGSTROM)
    settings = {"root": 0, "parent_orthogonal": parent_orthogonal, "shells": 2, "max_l": 0}
    native = ionic_energy_gradient([1, 1], coordinates, **settings)
    ase = in_atomic_units(GxTB().get_ionic_energy_gradient(atoms, **settings), native)
    keys = (
        "parent_gradient_eh_per_bohr", "ion_gradient_eh_per_bohr", "attachment_gradient_eh_per_bohr",
        "final_gradient_eh_per_bohr", "excitation_gradient_eh_per_bohr",
    )
    assert native["provenance"] == ase["provenance"] == "analytic"
    assert native["coordinates"] == list(range(6))
    expected = np.stack([native[key] for key in keys], axis=1)
    np.testing.assert_allclose(expected, np.stack([ase[key] for key in keys], axis=1), rtol=0, atol=3e-8)
    path = tmp_path / "h2.xyz"
    path.write_text("2\nH2 in bohr\n" + "".join(f"H {x:.16f} {y:.16f} {z:.16f}\n" for x, y, z in coordinates))
    flag = "--ionic-parent-gradient" if parent_orthogonal else "--ionic-attachment-gradient"
    assert cli_main([
        "excited", str(path), "--bohr", flag, "1", "--ionic-shells", "2", "--ionic-max-l", "0",
    ]) == 0
    stdout = capfd.readouterr().out
    rows = stdout.split("# atom axis parent_Eh_per_bohr ion_Eh_per_bohr attachment_Eh_per_bohr final_Eh_per_bohr excitation_Eh_per_bohr\n")[1].splitlines()[:6]
    observed = np.array([[float(x) for x in row.split()[2:]] for row in rows])
    np.testing.assert_allclose(observed, expected, rtol=0, atol=3e-8)


@pytest.mark.parametrize("parent_orthogonal", [False, True])
def test_ionic_nuclear_hessian_interfaces(parent_orthogonal, tmp_path, capfd):
    axis = np.array([0.31, -0.46, 0.83])
    axis /= np.linalg.norm(axis)
    coordinates = np.stack((-0.7 * axis, 0.7 * axis))
    atoms = Atoms("H2", positions=coordinates / BOHR_PER_ANGSTROM)
    settings = {"root": 0, "parent_orthogonal": parent_orthogonal, "shells": 2, "max_l": 0}
    native = ionic_energy_hessian([1, 1], coordinates, **settings)
    ase = in_atomic_units(GxTB().get_ionic_energy_hessian(atoms, **settings), native)
    keys = (
        "parent_hessian_eh_per_bohr2", "ion_hessian_eh_per_bohr2",
        "attachment_hessian_eh_per_bohr2", "final_hessian_eh_per_bohr2",
        "excitation_hessian_eh_per_bohr2",
    )
    assert native["provenance"] == ase["provenance"] == "analytic"
    assert native["coordinates"] == list(range(6))
    assert native["antisymmetry_eh_per_bohr2"] < 1e-8
    assert native["excitation_acoustic_sum_residual_eh_per_bohr2"] < 1e-8
    expected = np.stack([native[key] for key in keys], axis=-1)
    np.testing.assert_allclose(expected, np.stack([ase[key] for key in keys], axis=-1), rtol=0, atol=3e-8)
    path = tmp_path / "h2.xyz"
    path.write_text("2\nH2 in bohr\n" + "".join(f"H {x:.16f} {y:.16f} {z:.16f}\n" for x, y, z in coordinates))
    flag = "--ionic-parent-hessian" if parent_orthogonal else "--ionic-attachment-hessian"
    assert cli_main([
        "excited", str(path), "--bohr", flag, "1", "--ionic-shells", "2", "--ionic-max-l", "0",
    ]) == 0
    stdout = capfd.readouterr().out
    marker = (
        "# row column parent_Eh_per_bohr2 ion_Eh_per_bohr2 attachment_Eh_per_bohr2 "
        "final_Eh_per_bohr2 excitation_Eh_per_bohr2\n"
    )
    rows = stdout.split(marker)[1].splitlines()[:36]
    observed = np.array([[float(x) for x in row.split()[2:]] for row in rows]).reshape((6, 6, 5))
    np.testing.assert_allclose(observed, expected, rtol=0, atol=3e-8)


@pytest.mark.parametrize("method", ["tda", "rpa"])
def test_augmented_h2_response_interfaces(method, tmp_path, capfd):
    coordinates = np.array([[0.0, 0.0, -0.7], [0.0, 0.0, 0.7]])
    atoms = Atoms("H2", positions=coordinates / BOHR_PER_ANGSTROM)
    options = {
        "n_states": 8, "method": method, "shells": 1, "largest_exponent": 0.12,
        "frequencies_hartree": [0.0, 0.1] if method == "rpa" else None,
    }
    native = extended_excitations([1, 1], coordinates, **options)
    ase_result = in_atomic_units(GxTB().get_extended_excitations(atoms, **options), native)
    for key in ("excitation_energies_hartree", "oscillator_strengths", "polarizabilities_au"):
        np.testing.assert_allclose(ase_result[key], native[key], rtol=0, atol=2e-8)
    energies = native["excitation_energies_hartree"]
    starts = np.r_[0, np.flatnonzero(np.diff(energies) > 1e-9) + 1]
    ends = np.r_[starts[1:], len(energies)]
    for i, j in zip(starts, ends, strict=True):
        a = native["transition_dipoles_e_bohr"][i:j]
        b = ase_result["transition_dipoles_e_bohr"][i:j]
        np.testing.assert_allclose(a.T @ a, b.T @ b, rtol=0, atol=2e-8)
    assert native["converged"]
    assert native["ground_energy_hartree"] < native["parent_energy_hartree"]
    path = tmp_path / "h2.xyz"
    path.write_text("2\nH2 in bohr\nH 0 0 -0.7\nH 0 0 0.7\n")
    assert cli_main([
        "excited", str(path), "--bohr", f"--extended-{method}", "8",
        "--ionic-shells", "1", "--ionic-exponent", "0.12",
    ]) == 0
    stdout = capfd.readouterr().out
    values = stdout.split("# root excitation_Eh mu_x_ea0 mu_y_ea0 mu_z_ea0 f\n")[1].splitlines()
    n = len(native["excitation_energies_hartree"])
    lines = np.array([[float(v) for v in line.split()] for line in values[:n]])
    np.testing.assert_allclose(lines[:, 1], native["excitation_energies_hartree"], rtol=0, atol=2e-8)
    np.testing.assert_allclose(lines[:, 5], native["oscillator_strengths"], rtol=0, atol=2e-8)
    for i, j in zip(starts, ends, strict=True):
        cli_dipoles = lines[i:j, 2:5]
        native_dipoles = native["transition_dipoles_e_bohr"][i:j]
        np.testing.assert_allclose(cli_dipoles.T @ cli_dipoles, native_dipoles.T @ native_dipoles, rtol=0, atol=2e-8)
    if method == "rpa":
        printed = stdout.split("# static_polarizability_e2bohr2_per_Eh\n")[1].splitlines()[:3]
        np.testing.assert_allclose(np.array([line.split() for line in printed], float), native["polarizabilities_au"][0], rtol=0, atol=2e-8)


@pytest.mark.parametrize("method", [None, "tda", "rpa"])
def test_augmented_h2_gradient_interfaces(method, tmp_path, capfd):
    axis = np.array([0.31, -0.46, 0.83])
    axis /= np.linalg.norm(axis)
    coordinates = np.stack((-0.7 * axis, 0.7 * axis))
    atoms = Atoms("H2", positions=coordinates / BOHR_PER_ANGSTROM)
    options = {"shells": 1, "largest_exponent": 0.13, "max_l": 0}
    if method is None:
        flag = ["--extended-ground-gradient"]
        keys = (
            "parent_gradient_eh_per_bohr", "correction_gradient_eh_per_bohr",
            "ground_gradient_eh_per_bohr",
        )
        marker = "# atom axis parent_Eh_per_bohr correction_Eh_per_bohr ground_Eh_per_bohr\n"
    else:
        options.update({"method": method, "root": 0})
        flag = [f"--extended-{method}-gradient", "1"]
        keys = (
            "ground_gradient_eh_per_bohr", "excitation_gradient_eh_per_bohr",
            "total_gradient_eh_per_bohr",
        )
        marker = "# atom axis ground_Eh_per_bohr gap_Eh_per_bohr total_Eh_per_bohr\n"
    native = extended_energy_gradient([1, 1], coordinates, **options)
    ase = in_atomic_units(GxTB().get_extended_energy_gradient(atoms, **options), native)
    assert native["provenance"] == ase["provenance"] == "analytic"
    assert native["coordinates"] == list(range(6))
    expected = np.stack([native[key] for key in keys], axis=-1)
    np.testing.assert_allclose(expected, np.stack([ase[key] for key in keys], axis=-1), rtol=0, atol=3e-8)
    path = tmp_path / "h2.xyz"
    path.write_text("2\nH2 in bohr\n" + "".join(f"H {x:.16f} {y:.16f} {z:.16f}\n" for x, y, z in coordinates))
    assert cli_main([
        "excited", str(path), "--bohr", *flag, "--ionic-shells", "1", "--ionic-max-l", "0",
        "--ionic-exponent", "0.13",
    ]) == 0
    rows = capfd.readouterr().out.split(marker)[1].splitlines()[:6]
    observed = np.array([[float(x) for x in row.split()[2:]] for row in rows])
    np.testing.assert_allclose(observed, expected, rtol=0, atol=3e-8)


@pytest.mark.parametrize("method", [None, "tda", "rpa"])
def test_augmented_h2_hessian_interfaces(method, tmp_path, capfd):
    axis = np.array([0.31, -0.46, 0.83])
    axis /= np.linalg.norm(axis)
    coordinates = np.stack((-0.7 * axis, 0.7 * axis))
    atoms = Atoms("H2", positions=coordinates / BOHR_PER_ANGSTROM)
    options = {"shells": 1, "largest_exponent": 0.13, "max_l": 0}
    if method is None:
        flag = ["--extended-ground-hessian"]
        keys = (
            "parent_hessian_eh_per_bohr2", "correction_hessian_eh_per_bohr2",
            "ground_hessian_eh_per_bohr2",
        )
        marker = "# row column parent_Eh_per_bohr2 correction_Eh_per_bohr2 ground_Eh_per_bohr2\n"
    else:
        options.update({"method": method, "root": 0})
        flag = [f"--extended-{method}-hessian", "1"]
        keys = (
            "ground_hessian_eh_per_bohr2", "excitation_hessian_eh_per_bohr2",
            "total_hessian_eh_per_bohr2",
        )
        marker = "# row column ground_Eh_per_bohr2 gap_Eh_per_bohr2 total_Eh_per_bohr2\n"
    native = extended_energy_hessian([1, 1], coordinates, **options)
    ase = in_atomic_units(GxTB().get_extended_energy_hessian(atoms, **options), native)
    assert native["provenance"] == ase["provenance"] == "analytic"
    assert native["coordinates"] == list(range(6))
    assert native["antisymmetry_eh_per_bohr2"] < 1e-8
    assert native["ground_acoustic_sum_residual_eh_per_bohr2"] < 1e-8
    expected = np.stack([native[key] for key in keys], axis=-1)
    np.testing.assert_allclose(expected, np.stack([ase[key] for key in keys], axis=-1), rtol=0, atol=3e-8)
    path = tmp_path / "h2.xyz"
    path.write_text("2\nH2 in bohr\n" + "".join(f"H {x:.16f} {y:.16f} {z:.16f}\n" for x, y, z in coordinates))
    assert cli_main([
        "excited", str(path), "--bohr", *flag, "--ionic-shells", "1", "--ionic-max-l", "0",
        "--ionic-exponent", "0.13",
    ]) == 0
    rows = capfd.readouterr().out.split(marker)[1].splitlines()[:36]
    observed = np.array([[float(x) for x in row.split()[2:]] for row in rows]).reshape((6, 6, 3))
    np.testing.assert_allclose(observed, expected, rtol=0, atol=3e-8)


def test_nuclear_derivatives_check_metric_rank_and_isolated_roots():
    h2 = [[0.0, 0.0, -0.7], [0.0, 0.0, 0.7]]
    restricted_rank = {"shells": 2, "max_l": 0, "metric_cutoff": 0.15, "coordinates": [2]}
    # The gradient now follows discarded overlap directions, so this cutoff fails
    # only because it leaves no attachment state orthogonal to the parent.
    with pytest.raises(ValueError, match="no parent-orthogonal final state"):
        ionic_energy_gradient([1, 1], h2, **restricted_rank)
    with pytest.raises(NotImplementedError, match="discarded overlap directions"):
        ionic_energy_hessian([1, 1], h2, **restricted_rank)
    for fn in (extended_energy_gradient, extended_energy_hessian):
        with pytest.raises(ValueError, match="fixed-rank augmented metric"):
            fn([1, 1], h2, **restricted_rank)
        for method in ("tda", "rpa"):
            with pytest.raises(ValueError, match="isolated nondegenerate root"):
                fn(
                    [1], [[0.0, 0.0, 0.0]], root=0, method=method, coordinates=[0],
                    shells=1, max_l=1, largest_exponent=0.13, uhf=1,
                )


def test_fr_ionic_spin_orbit_interfaces(tmp_path, capfd):
    options = {"n_multiplets": 4, "shells": 3, "largest_exponent": 0.75, "ratio": 2.5}
    native = ionic_spin_orbit_excitations([87], [[0.0, 0.0, 0.0]], **options)
    ase_result = GxTB(uhf=1).get_ionic_spin_orbit_excitations(
        Atoms("Fr", positions=[[0.0, 0.0, 0.0]]), **options,
    )
    ase_result = in_atomic_units(ase_result, native)
    assert native["converged"] and ase_result["converged"]
    assert [r["multiplicity"] for r in native["lines"][:2]] == [2, 4]
    for first, second in zip(native["lines"], ase_result["lines"], strict=True):
        for key in ("excitation_energy_hartree", "oscillator_strength"):
            assert first[key] == pytest.approx(second[key], abs=1e-10, rel=0)
        np.testing.assert_allclose(first["line_strength_e2_bohr2"], second["line_strength_e2_bohr2"], rtol=0, atol=1e-10)
    path = tmp_path / "fr.xyz"
    path.write_text("1\nFr\nFr 0 0 0\n")
    assert cli_main([
        "excited", str(path), "--uhf", "1", "--ionic-spin-orbit-excitations", "4",
        "--ionic-shells", "3", "--ionic-exponent", "0.75", "--ionic-ratio", "2.5",
    ]) == 0
    stdout = capfd.readouterr().out.split("# l 2j multiplicity orbital_Eh excitation_Eh f Sxx_e2a02\n")[1]
    rows = np.array([[float(v) for v in line.split()] for line in stdout.splitlines()[:4]])
    np.testing.assert_allclose(rows[:, 4], [line["excitation_energy_hartree"] for line in native["lines"]], rtol=0, atol=1e-10)
    np.testing.assert_allclose(rows[:, 5], [line["oscillator_strength"] for line in native["lines"]], rtol=0, atol=1e-10)
    np.testing.assert_allclose(rows[:, 6], [line["line_strength_e2_bohr2"][0][0] for line in native["lines"]], rtol=0, atol=1e-10)


def _eigenvalues(h, s):
    cholesky = np.linalg.cholesky(s)
    left = np.linalg.solve(cholesky, h)
    return np.linalg.eigvalsh(np.linalg.solve(cholesky, left.T).T)


def _boys(x):
    return sqrt(pi) * erf(sqrt(x)) / (2 * sqrt(x)) if x > 1e-12 else 1 - x / 3


def _ss_oracle(basis, nuclei, charges=None, core_index=None):
    """Use direct normalized s-product formulas, including the erf potential."""
    if charges is None:
        charges = np.ones(len(nuclei))
    pairs: dict[tuple[int, int], list[tuple[float, NDArray[np.float64], float]]] = {}
    n = len(basis)
    s, h = np.zeros((n, n)), np.zeros((n, n))
    for i, j in product(range(n), repeat=2):
        left, right = basis[i], basis[j]
        assert left["angular_momentum"] == right["angular_momentum"] == 0
        aa, bb = np.array(left["center_bohr"]), np.array(right["center_bohr"])
        ab2 = np.dot(aa - bb, aa - bb)
        pairs[i, j] = []
        for a, ca in zip(left["exponents_bohr_minus2"], left["coefficients"]):
            for b, cb in zip(right["exponents_bohr_minus2"], right["coefficients"]):
                p, mu = a + b, a * b / (a + b)
                center = (aa * a + bb * b) / p
                w = ca * cb * (4 * a * b / pi**2) ** 0.75 * exp(-mu * ab2)
                pairs[i, j].append((p, center, w))
                ov = w * (pi / p) ** 1.5
                s[i, j] += ov
                t = mu * (3 - 2 * mu * ab2) * ov
                v = sum(z * 2 * pi * w * _boys(p * np.dot(center - c, center - c)) / p for z, c in zip(charges, nuclei))
                h[i, j] += t - v

    def eri(i, j, k, l):
        total = 0.0
        for p, c, w in pairs[i, j]:
            for q, d, v in pairs[k, l]:
                x = p * q / (p + q) * np.dot(c - d, c - d)
                total += 2 * pi**2.5 * w * v * _boys(x) / (p * q * sqrt(p + q))
        return total

    # H2+ has exactly one occupied, bonding spin orbital. In its two
    # identical contracted valence AOs the normalized gerade vector is exact.
    occupied = np.zeros(n)
    if core_index is None:
        occupied[:2] = 1 / sqrt(s[:2, :2].sum())
        core = [0, 1]
        electrons = 1
    else:
        occupied[core_index] = 1 / sqrt(s[core_index, core_index])
        core = [core_index]
        electrons = 2
    direct, exchange = np.zeros_like(s), np.zeros_like(s)
    for i, j, k, l in product(range(n), range(n), core, core):
        dkl = occupied[k] * occupied[l]
        direct[i, j] += dkl * eri(i, j, k, l)
        exchange[i, j] += dkl * eri(i, k, j, l)
    return s, h + electrons * direct, exchange, occupied


@pytest.mark.parametrize("uhf", [0, 2])
def test_h2_full_spin_spectrum_api_and_cli(uhf, tmp_path, capfd):
    nuclei = np.array([[0, 0, -0.7], [0, 0, 0.7]], dtype=float)
    options = {"shells": 1, "max_l": 0}
    native = ionic_virtual_orbitals([1, 1], nuclei, uhf=uhf, **options)
    atoms = Atoms("H2", positions=nuclei / BOHR_PER_ANGSTROM)
    ase_result = GxTB(uhf=uhf).get_ionic_virtual_orbitals(atoms, **options)
    ase_result = in_atomic_units(ase_result, native)
    s, f, exchange, occupied = _ss_oracle(native["basis"], nuclei)
    if uhf:
        f -= exchange
        q = np.linalg.svd((occupied @ s)[None, :], full_matrices=True)[2][1:, :].T
    else:
        q = np.eye(s.shape[0])
    levels = _eigenvalues(q.T @ f @ q, q.T @ s @ q)
    assert native["core_electrons"] == [1, 0]
    assert native["attachment_spin"] == ("alpha" if uhf else "beta")
    assert native["converged"] and ase_result["converged"]
    assert native["projected_residual_hartree"] < 2e-10
    for result in (native, ase_result):
        c = result["coefficients"]
        np.testing.assert_allclose(c.T @ s @ c, np.eye(len(levels)), atol=1e-10)
        np.testing.assert_allclose(q.T @ (f @ c - (s @ c) * levels), 0.0, atol=2e-8)
        np.testing.assert_allclose(result["orbital_energies_hartree"], levels, rtol=0, atol=2e-8)
        np.testing.assert_allclose(result["excitation_energies_hartree"], levels + native["ionization_hartree"], rtol=0, atol=2e-8)
        if uhf:
            np.testing.assert_allclose(occupied @ s @ c, 0.0, atol=1e-10)
    xyz = tmp_path / "h2.xyz"
    xyz.write_text("2\nH2 in bohr\nH 0 0 -0.7\nH 0 0 0.7\n")
    status = cli_main([str(xyz), "--bohr", "--uhf", str(uhf), "--ionic-virtuals", "--ionic-shells", "1", "--ionic-max-l", "0"])
    assert status == 0
    lines = capfd.readouterr().out.split("# root orbital_Eh excitation_Eh\n")[1].splitlines()[:len(levels)]
    np.testing.assert_allclose([[float(x) for x in line.split()[1:]] for line in lines], np.column_stack((levels, levels + native["ionization_hartree"])), rtol=0, atol=2e-8)


def test_hydrogen_all_spherical_components_against_radial_integrals():
    result = ionic_virtual_orbitals([1], [[0, 0, 0]], uhf=1, shells=4, max_l=2, largest_exponent=2)
    n = result["coefficients"].shape[0]
    s, h = np.zeros((n, n)), np.zeros((n, n))
    for left, right in product(result["basis"], repeat=2):
        l = left["angular_momentum"]
        if l != right["angular_momentum"]:
            continue
        overlap = kinetic = attraction = 0.0
        for a, ca in zip(left["exponents_bohr_minus2"], left["coefficients"]):
            for b, cb in zip(right["exponents_bohr_minus2"], right["coefficients"]):
                def moment(k, exponent_sum=a + b):
                    return gamma((k + 1) / 2) / (2 * exponent_sum ** ((k + 1) / 2))

                scale = ca * cb * 2 * (4 * a * b) ** (0.5 * l + 0.75) / gamma(l + 1.5)
                overlap += scale * moment(2 * l + 2)
                attraction -= scale * moment(2 * l + 1)
                kinetic += 0.5 * scale * (
                    l * (2 * l + 1) * moment(2 * l)
                    - 2 * l * (a + b) * moment(2 * l + 2)
                    + 4 * a * b * moment(2 * l + 4)
                )
        for m in range(2 * l + 1):
            i, j = left["ao_offset"] + m, right["ao_offset"] + m
            s[i, j], h[i, j] = overlap, kinetic + attraction
    exact = _eigenvalues(h, s)
    c = result["coefficients"]
    np.testing.assert_allclose(c.T @ s @ c, np.eye(n), atol=1e-9)
    np.testing.assert_allclose(h @ c - (s @ c) * exact, 0, atol=2e-9)
    np.testing.assert_allclose(result["orbital_energies_hartree"], exact, rtol=1e-11, atol=2e-10)


@given(
    largest=st.floats(min_value=0.15, max_value=2.0, allow_nan=False),
    ratio=st.floats(min_value=2.0, max_value=4.0, allow_nan=False),
    offset=st.floats(min_value=-5.0, max_value=5.0, allow_nan=False),
)
@settings(max_examples=8, deadline=None)
def test_hydrogen_nested_radial_spaces(largest, ratio, offset):
    common = {"uhf": 1, "largest_exponent": largest, "ratio": ratio, "max_l": 0}
    a = ionic_virtual_orbitals([1], [[0.0, 0.0, 0.0]], shells=1, **common)
    b = ionic_virtual_orbitals([1], [[offset, offset, -offset]], shells=2, **common)
    assert a["coefficients"].shape[1] + 1 == b["coefficients"].shape[1]
    ea, eb = a["orbital_energies_hartree"], b["orbital_energies_hartree"]
    # Rayleigh--Ritz interlacing for a one-dimensional space enlargement.
    assert np.all(eb[:-1] <= ea + 1e-10)
    assert np.all(ea <= eb[1:] + 1e-10)
    assert eb[0] >= -0.5 - 1e-10


def test_lithium_frozen_core_attachment_radial_spectrum():
    nuclei = np.zeros((1, 3))
    result = ionic_virtual_orbitals([3], nuclei, uhf=1, shells=4, max_l=0)
    assert result["frozen_core_orbitals"] == 1 and result["core_electrons"] == [1, 1]
    shells = [b for b in result["basis"] if b["angular_momentum"] == 0]
    rows = [b["ao_offset"] for b in shells]
    index = rows.index(result["original_ao_count"])
    s, f, k, occupied = _ss_oracle(shells, nuclei, charges=[3], core_index=index)
    q = np.linalg.svd((occupied @ s)[None, :], full_matrices=True)[2][1:, :].T
    reference = _eigenvalues(q.T @ (f-k) @ q, q.T @ s @ q)
    s_weight = result["coefficients"][rows, :]
    s_norm = np.diag(s_weight.T @ s @ s_weight)
    np.testing.assert_allclose(np.sort(result["orbital_energies_hartree"][s_norm > 0.99]), reference, atol=2e-9, rtol=0)
    np.testing.assert_allclose(occupied @ s @ s_weight, 0, atol=2e-10)


def test_cli_all_basis_controls_and_modifier_refusals(tmp_path, capfd):
    xyz = tmp_path / "h2.xyz"
    xyz.write_text("2\nH2 in bohr\nH 0 0 -0.7\nH 0 0 0.7\n")
    controls = [
        ("--ionic-shells", "2"), ("--ionic-exponent", "0.34"),
        ("--ionic-ratio", "1.001"), ("--ionic-max-l", "1"),
        ("--ionic-multiplicity", "2"), ("--ionic-metric-cutoff", "1e-5"),
        ("--ionic-memory-limit", "1024"),
    ]
    flat = [word for pair in controls for word in pair]
    status = cli_main([str(xyz), "--bohr", "--ionic-virtuals", *flat])
    assert status == 0
    stdout = capfd.readouterr().out
    r = ionic_virtual_orbitals(
        [1, 1], [[0, 0, -0.7], [0, 0, 0.7]], shells=2, largest_exponent=0.34,
        ratio=1.001, max_l=1, ion_multiplicity=2, metric_cutoff=1e-5,
    )
    assert r["discarded_metric_directions"] > 0
    assert f"dropped_metric {r['discarded_metric_directions']}" in stdout
    lines = stdout.split("# root orbital_Eh excitation_Eh\n")[1].splitlines()
    energies = [float(line.split()[1]) for line in lines[:len(r["orbital_energies_hartree"])]]
    np.testing.assert_allclose(energies, r["orbital_energies_hartree"], rtol=1e-12)
    for option, value in controls:
        assert cli_main([str(xyz), "--bohr", option, value]) != 0
        assert "ionic basis settings require --ionic-virtuals" in capfd.readouterr().err

    xyz.write_text('2\nLattice="7 0 0 0 7 0 0 0 7" pbc="T T T"\nH 0 0 0\nH 0 0 0.74\n')
    assert cli_main([str(xyz), "--ionic-virtuals"]) != 0
    assert "isolated field-free gas-phase molecule" in capfd.readouterr().err


def test_memory_limit_reaches_cli_python_and_ase(tmp_path, capfd):
    xyz = tmp_path / "h2.xyz"
    xyz.write_text("2\nH2 in bohr\nH 0 0 -0.7\nH 0 0 0.7\n")
    h2 = ([1, 1], [[0, 0, -0.7], [0, 0, 0.7]])
    atoms = Atoms("H2", positions=np.asarray(h2[1]) / BOHR_PER_ANGSTROM)
    for flag, function, method in [
        ("--ionic-virtuals", ionic_virtual_orbitals, "get_ionic_virtual_orbitals"),
        ("--extended-rpa", extended_excitations, "get_extended_excitations"),
    ]:
        count = ["1"] if flag == "--extended-rpa" else []
        assert cli_main([str(xyz), "--bohr", flag, *count, "--ionic-memory-limit", "0"]) != 0
        assert "the memory limit is 0 B" in capfd.readouterr().err
        with pytest.raises(ValueError, match="the memory limit is 0 B"):
            function(*h2, memory_limit_mib=0)
        with pytest.raises((ValueError, RuntimeError), match="the memory limit is 0 B"):
            getattr(GxTB(), method)(atoms, memory_limit_mib=0)
        with pytest.raises(ValueError, match="64-bit"):
            function(*h2, memory_limit_mib=2**63)
        with pytest.raises((OverflowError, TypeError)):
            function(*h2, memory_limit_mib=-1)
    for bad in ["-1", "1.5", "x", str(2**63)]:
        assert cli_main([str(xyz), "--bohr", "--ionic-virtuals", "--ionic-memory-limit", bad]) != 0
        assert "--ionic-memory-limit" in capfd.readouterr().err


def test_ase_rejects_periodic_cores_and_fields():
    atoms = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]], cell=[6, 6, 6], pbc=True)
    with pytest.raises(NotImplementedError, match="molecular|periodic"):
        GxTB().get_ionic_virtual_orbitals(atoms)
    atoms.pbc = False
    with pytest.raises(ValueError, match="k mesh"):
        GxTB(kpts=[2, 1, 1]).get_ionic_virtual_orbitals(atoms)
    with pytest.raises(ValueError, match="field-free"):
        GxTB(efield=[0, 0, 0.01]).get_ionic_virtual_orbitals(atoms)
    sodium = ionic_virtual_orbitals([11], [[0, 0, 0]], uhf=1)
    assert sodium["core_electrons"] == [5, 5]
    assert sodium["orbital_energies_hartree"][0] < 0


def test_hydrogen_attachment_absorption_against_lyman_alpha(tmp_path, capfd):
    """The nonrelativistic 1s-2p multiplet has f = 8192 / 19683."""
    options = {"uhf": 1, "shells": 9, "largest_exponent": 4.0, "ratio": 3.0, "max_l": 1}
    geometry = [[0.0, 0.0, 0.0]]
    result = ionic_attachment_excitations([1], geometry, n_states=4, **options)
    atoms = Atoms("H", positions=[[0.0, 0.0, 0.0]])
    basis_options = {k: v for k, v in options.items() if k != "uhf"}
    ase = GxTB(uhf=1).get_ionic_attachment_excitations(atoms, n_states=4, **basis_options)
    ase = in_atomic_units(ase, result)
    assert result["attachment_spin"] == "alpha"
    assert result["energy_gaps_hartree"].shape == (1, 4)
    assert result["transition_dipoles_e_bohr"].shape == (1, 4, 3)
    np.testing.assert_allclose(result["energy_gaps_hartree"], 0.375, rtol=0, atol=2e-4)
    f = result["oscillator_strengths"]
    assert np.min(f) < 1e-16  # 1s to 2s is parity forbidden.
    np.testing.assert_allclose(np.sort(f)[1:], 8192 / 19683 / 3, rtol=0, atol=7e-4)
    for field in ("energy_gaps_hartree", "oscillator_strengths", "transition_dipoles_e_bohr"):
        np.testing.assert_allclose(ase[field], result[field], rtol=0, atol=1e-10)
    xyz = tmp_path / "hydrogen.xyz"
    xyz.write_text("1\nBohr\nH 0 0 0\n")
    assert cli_main(["excited", str(xyz), "--bohr", "--uhf", "1", "--ionic-shells", "9",
                     "--ionic-exponent", "4", "--ionic-attachment-excitations", "4"]) == 0
    block = capfd.readouterr().out.split("final_ensemble_f\n")[1].splitlines()[:4]
    data = np.asarray([[float(value) for value in row.split()] for row in block])
    np.testing.assert_allclose(data[:, 2], result["energy_gaps_hartree"][0], atol=2e-10)
    np.testing.assert_allclose(data[:, -1], f, atol=2e-10)


def _cross_s_moments(left, right):
    """Independent overlap and electronic dipole of contracted s Gaussians."""
    overlap = np.zeros((len(left), len(right)))
    dipole = np.zeros((3, len(left), len(right)))
    for i, bra in enumerate(left):
        for j, ket in enumerate(right):
            a_xyz, b_xyz = (np.asarray(shell["center_bohr"]) for shell in (bra, ket))
            r2 = np.sum((a_xyz - b_xyz) ** 2)
            for a, ca in zip(bra["exponents_bohr_minus2"], bra["coefficients"]):
                for b, cb in zip(ket["exponents_bohr_minus2"], ket["coefficients"]):
                    ab = a + b
                    element = ca * cb * (2 * sqrt(a * b) / ab) ** 1.5 * exp(-a * b / ab * r2)
                    overlap[i, j] += element
                    dipole[:, i, j] -= (a * a_xyz + b * b_xyz) * element / ab
    return overlap, dipole


def test_h2_parent_absorption_against_independent_determinants(tmp_path, capfd):
    """Solve the parent-orthogonal s-space using independent Gaussian integrals."""
    nuclei = np.array([[0.2, -0.4, -0.7], [0.2, -0.4, 0.7]])
    opts = {"shells": 1, "max_l": 0}
    levels = ionic_virtual_orbitals([1, 1], nuclei, **opts)
    # The ionic calculation on H2- supplies the actual neutral H2 valence
    # basis. The normalized bonding combination is fixed by inversion symmetry.
    bra = ionic_virtual_orbitals([1, 1], nuclei, charge=-1, uhf=1, **opts)["basis"][:2]
    ket = levels["basis"]
    s, fock, _, ion_occ = _ss_oracle(ket, nuclei)
    sb, _ = _cross_s_moments(bra, bra)
    cross, moment = _cross_s_moments(bra, ket)
    parent_occ = np.ones(2) / sqrt(sb.sum())
    cross_bra = parent_occ @ cross
    q = np.linalg.svd(cross_bra[None, :], full_matrices=True)[2][1:, :].T
    metric = np.linalg.cholesky(q.T @ s @ q)
    right = q @ np.linalg.inv(metric.T)
    roots, c = np.linalg.eigh(right.T @ fock @ right)
    finals = right @ c
    threshold = (single_point([1, 1], nuclei, charge=1, uhf=1)["energy"]
                 - single_point([1, 1], nuclei)["energy"])
    gap = threshold + roots
    spectator = cross_bra @ ion_occ
    dipoles = np.stack([spectator * (parent_occ @ d @ finals)
                        + (parent_occ @ d @ ion_occ) * (cross_bra @ finals) for d in moment], axis=1)
    strength = 2 / 3 * gap * np.sum(dipoles**2, axis=1)
    assert np.max(strength) > 0.01
    result = ionic_parent_excitations([1, 1], nuclei, n_states=3, **opts)
    assert result["parent_overlap_error"] < 1e-10
    assert result["attachment_spin"] == "beta"
    atoms = Atoms("H2", positions=nuclei / BOHR_PER_ANGSTROM)
    ase = GxTB().get_ionic_parent_excitations(atoms, n_states=3, **opts)
    ase = in_atomic_units(ase, result)
    for spectrum in (result, ase):
        np.testing.assert_allclose(spectrum["excitation_energies_hartree"], gap, atol=2e-9)
        np.testing.assert_allclose(spectrum["oscillator_strengths"], strength, atol=2e-9)
        np.testing.assert_allclose(abs(spectrum["transition_dipoles_e_bohr"]), abs(dipoles), atol=2e-9)
    xyz = tmp_path / "h2.xyz"
    xyz.write_text("2\nBohr\nH 0.2 -0.4 -0.7\nH 0.2 -0.4 0.7\n")
    assert cli_main(["excited", str(xyz), "--bohr", "--ionic-shells", "1",
                     "--ionic-max-l", "0", "--ionic-parent-excitations", "3"]) == 0
    block = capfd.readouterr().out.split("mu_z_ea0 f\n")[1].splitlines()[:len(gap)]
    data = np.asarray([[float(value) for value in row.split()] for row in block])
    np.testing.assert_allclose(data[:, 2], gap, atol=2e-9)
    np.testing.assert_allclose(abs(data[:, 3:6]), abs(dipoles), atol=2e-9)
    np.testing.assert_allclose(data[:, -1], strength, atol=2e-9)
