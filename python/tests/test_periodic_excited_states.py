# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of gxtb-rs.
"""Excited states of a crystal and noncollinear solutions, native against ASE.

The derivatives themselves are checked in Rust against finite differences
(tests/excited_state_periodic.rs, tests/generalized_stability.rs). These tests
check that both Python surfaces reach them, that the ASE report is in eV and
angstrom, and that the ASE forces belong to the ASE energy.
"""

from __future__ import annotations

import numpy as np
import pytest

from gxtb_rs import gxtb_native

ase = pytest.importorskip("ase")

from _ase_native import in_atomic_units  # noqa: E402
from ase import Atoms  # noqa: E402
from ase.units import Hartree  # noqa: E402

from gxtb_rs.gxtb_ase import Bohr, GxTB  # noqa: E402

POSITIONS = np.array([[0.05, -0.02, 0.03], [1.31, 0.42, -0.25]])
CELL = np.array([[6.6, 0.0, 0.0], [0.4, 6.1, 0.0], [-0.2, 0.3, 6.3]])
NUMBERS = np.array([1, 1])


@pytest.fixture
def hydrogen_crystal():
    return Atoms(NUMBERS, positions=POSITIONS * Bohr, cell=CELL * Bohr, pbc=True)


def _agree(ase_report, native, keys, atol=1e-8):
    converted = in_atomic_units(ase_report, native)
    for name in keys:
        actual, expected = converted, native
        for key in name.split("."):
            actual, expected = actual[key], expected[key]
        np.testing.assert_allclose(actual, expected, atol=atol, err_msg=name)


def test_a_crystal_has_excited_state_derivatives(hydrogen_crystal):
    options = dict(n_states=2, method="rpa", gradient_state=1, hessian_state=1)
    native = gxtb_native.excitations(NUMBERS, POSITIONS, cell=CELL, **options)
    assert native["converged"]
    report = GxTB().get_excitations(hydrogen_crystal, **options)
    _agree(
        report,
        native,
        ("energies", "excited_gradient.excitation_gradient", "excited_hessian.omega_hessian"),
    )
    gradient = np.asarray(native["excited_gradient"]["excitation_gradient"])
    assert np.abs(gradient).max() > 1e-2
    np.testing.assert_allclose(gradient.sum(axis=0), 0.0, atol=1e-9)

    step = 1e-3
    derivatives = []
    for sign in (1, -1):
        moved = POSITIONS.copy()
        moved[1, 2] += sign * step
        derivatives.append(
            gxtb_native.excitations(
                NUMBERS, moved, cell=CELL, n_states=2, method="rpa", gradient_state=1
            )
        )
    slope = (derivatives[0]["energies"][0] - derivatives[1]["energies"][0]) / (2 * step)
    assert slope == pytest.approx(gradient[1, 2], abs=2e-5)
    column = np.subtract(
        *(result["excited_gradient"]["excitation_gradient"] for result in derivatives)
    ).ravel() / (2 * step)
    hessian = np.asarray(native["excited_hessian"]["omega_hessian"])
    np.testing.assert_allclose(hessian[:, 5], column, atol=2e-5)


def test_a_k_mesh_is_the_supercell(hydrogen_crystal):
    options = dict(n_states=2, method="rpa", gradient_state=1)
    mesh = gxtb_native.excitations(NUMBERS, POSITIONS, cell=CELL, kpoints=[2, 1, 1], **options)
    doubled = np.concatenate([POSITIONS, POSITIONS + CELL[0]])
    wide = CELL * np.array([[2.0], [1.0], [1.0]])
    supercell = gxtb_native.excitations(np.tile(NUMBERS, 2), doubled, cell=wide, **options)
    np.testing.assert_allclose(mesh["energies"], supercell["energies"], atol=1e-8)
    of_mesh, of_supercell = (
        np.asarray(result["excited_gradient"]["excitation_gradient"])
        for result in (mesh, supercell)
    )
    assert of_mesh.shape == (4, 3)
    # The atom order of the replicas is the library's own.
    assert np.abs(of_mesh).max() == pytest.approx(np.abs(of_supercell).max(), abs=1e-7)
    report = GxTB(kpts=(2, 1, 1)).get_excitations(hydrogen_crystal, **options)
    _agree(report, mesh, ("energies", "excited_gradient.excitation_gradient"))


def test_the_crystal_descends_its_excited_surface(hydrogen_crystal):
    """Three steps; tests/excited_optimize.rs runs a cell to convergence."""
    options = dict(state=1, n_states=2, max_iterations=3)
    native = gxtb_native.optimize_excited_state(NUMBERS, POSITIONS, cell=CELL, **options)
    energies = [step["energy"] for step in native["history"]]
    assert len(energies) > 1 and energies[-1] < energies[0]
    with pytest.warns(UserWarning):
        report = GxTB().get_optimized_excited_state(hydrogen_crystal, **options)
    # The final positions are in angstrom on both surfaces.
    np.testing.assert_allclose(report["positions"], native["positions"], atol=1e-7)
    assert np.abs(native["positions"] - POSITIONS * Bohr).max() > 1e-3


def test_ase_forces_follow_the_excited_surface_of_a_cell(hydrogen_crystal):
    atoms = hydrogen_crystal
    atoms.calc = GxTB(excited_state=1, td_states=2)
    forces = atoms.get_forces()
    assert np.abs(forces).max() > 0.1
    coordinates = atoms.positions.copy()
    step = 5e-4
    for atom, axis in ((0, 0), (1, 1)):
        energies = []
        for sign in (1, -1):
            atoms.positions[:] = coordinates
            atoms.positions[atom, axis] += sign * step
            energies.append(atoms.get_potential_energy())
        slope = (energies[0] - energies[1]) / (2 * step)
        assert -slope == pytest.approx(forces[atom, axis], abs=2e-3)
    atoms.positions[:] = coordinates
    with pytest.raises((NotImplementedError, ValueError), match="stress"):
        atoms.get_stress()
    atoms.calc = GxTB(excited_state=1, td_states=2, kpts=(2, 1, 1))
    with pytest.raises((NotImplementedError, ValueError), match="kpts"):
        atoms.get_potential_energy()


def test_exafs_takes_a_phonon_q_grid_and_not_a_k_mesh():
    """The grid reaches the engine on both surfaces; the numbers are gated in Rust."""
    scattering = "# provenance: SYNTHETIC flat table, |F| = 1 A, phi = 0\n" + "".join(
        f"1 {0.5 * step} 1.0 0.0\n" for step in range(41)
    )
    arguments = (1, 0.9, 8.0)
    with pytest.raises(ValueError, match="needs a periodic cell"):
        gxtb_native.exafs(
            NUMBERS, POSITIONS, *arguments, scattering=scattering, qgrid=[2, 1, 1]
        )
    with pytest.raises(ValueError, match="needs a phonon q grid"):
        gxtb_native.exafs(NUMBERS, POSITIONS, *arguments, cell=CELL, scattering=scattering)
    atoms = Atoms(NUMBERS, positions=POSITIONS * Bohr, cell=CELL * Bohr, pbc=True)
    with pytest.raises(ValueError, match="kpts"):
        GxTB(kpts=(2, 1, 1)).get_exafs(
            *arguments, atoms=atoms, scattering=scattering, qgrid=[2, 1, 1]
        )


def test_following_an_external_instability_reaches_the_120_degree_triangle():
    side = 3.5
    angles = np.arange(3) * 2 * np.pi / 3
    positions = side / np.sqrt(3) * np.stack([np.cos(angles), np.sin(angles), 0 * angles], axis=1)
    numbers = np.array([1, 1, 1])
    native = gxtb_native.stability(numbers, positions, uhf=1, follow_external=True)
    solution = native["generalized"]
    assert solution["channel"] == "external-generalized"
    assert solution["energy_after"] < solution["energy_before"] - 3e-3
    moments = np.asarray(solution["atomic_moments"])
    lengths = np.linalg.norm(moments, axis=1)
    np.testing.assert_allclose(lengths, lengths[0], atol=1e-3)
    for a, b in ((0, 1), (1, 2), (2, 0)):
        assert moments[a] @ moments[b] / (lengths[a] * lengths[b]) == pytest.approx(-0.5, abs=1e-3)

    atoms = Atoms("H3", positions=positions * Bohr)
    report = GxTB(uhf=1).get_stability(atoms, follow_external=True)
    assert report["generalized"]["energy_after"] / Hartree == pytest.approx(
        solution["energy_after"], abs=1e-6
    )
    plain = GxTB(uhf=1).get_stability(atoms)
    assert plain.get("generalized") is None
