# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of gxtb-rs.
# See docs/floquet-validation.md for the literature and the independent comparison protocols.
"""Compare every Cartesian dressed-surface force constant with displaced energies."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import numpy as np
import pytest
from _ase_native import in_atomic_units
from ase import Atoms
from gxtb_rs import floquet_hessian, floquet_path, floquet_spectrum, single_point
from gxtb_rs.gxtb_ase import Bohr, GxTB

Z = [1, 1]
R = np.asarray([[0.0, 0.0, 0.0], [0.21, 0.14, 1.37]])
POL = [0.1, 0.4, 1.0]
SCF: dict[str, Any] = {
    "etemp": 0.0,
    "scf_energy_tol": 1e-12,
    "scf_density_tol": 1e-10,
    "scf_residual_tol": 1e-10,
}


@lru_cache(None)
def measured(shift: tuple[float, ...]) -> np.ndarray:
    geom = R + np.array(shift).reshape(R.shape)
    spec = floquet_spectrum(Z, geom, 0.13, 0.004, POL, cutoff=5, **SCF)
    ground = single_point(Z, geom, **SCF)["energy"]
    return np.r_[spec["quasienergies"], ground + 2 * spec["quasienergy_shifts"].sum()]


def test_cartesian_hessian_and_illuminated_path() -> None:
    atoms = Atoms(numbers=Z, positions=R * Bohr)
    native = floquet_hessian(Z, R, 0.13, 0.004, POL, cutoff=5, **SCF)
    calc = GxTB(**SCF)
    ase = calc.get_floquet_hessian(0.13, 0.004, POL, atoms=atoms, cutoff=5)
    for key in ("quasienergy_hessian", "frozen_surface_hessian"):
        assert ase["ase_units"][key] == "eV/angstrom^2"
    ase = in_atomic_units(ase, native)
    for key in (
        "quasienergy_hessian",
        "quasienergy_gradient",
        "frozen_surface_hessian",
        "frozen_surface_gradient",
    ):
        np.testing.assert_allclose(native[key], ase[key], atol=1e-11, rtol=0)
    axes = np.eye(6)
    center = measured(tuple(np.zeros(6)))
    analytic = np.concatenate(
        [
            np.asarray(native["quasienergy_hessian"]),
            native["frozen_surface_hessian"][None],
        ],
        axis=0,
    )
    g = np.vstack([native["quasienergy_gradient"], native["frozen_surface_gradient"]])
    assert analytic.shape == (2, 6, 6)
    rows = []
    for h in [0.02, 0.01, 0.005, 0.0025]:
        approx = np.zeros_like(analytic)
        grad = np.zeros_like(g)
        for i in range(6):
            plus = measured(tuple(h * axes[i]))
            minus = measured(tuple(-h * axes[i]))
            grad[:, i] = (plus - minus) / (2 * h)
            approx[:, i, i] = (plus + minus - 2 * center) / h**2
            for j in range(i):
                mixed = sum(
                    s * t * measured(tuple(h * (s * axes[i] + t * axes[j])))
                    for s in [-1.0, 1.0]
                    for t in [-1.0, 1.0]
                ) / (4 * h * h)
                approx[:, i, j] = approx[:, j, i] = mixed
        rows.append((grad, approx))
    np.testing.assert_allclose(
        (4 * rows[-1][0] - rows[-2][0]) / 3, g, atol=3e-7, rtol=0
    )
    np.testing.assert_allclose(
        (4 * rows[-1][1] - rows[-2][1]) / 3, analytic, atol=4e-6, rtol=0
    )
    tangent = np.asarray([[-0.06, 0.02, 0.01], [0.1, -0.2, 0.3]])
    offsets = np.array([-0.03, 0.0, 0.03])
    geometries = R + offsets[:, None, None] * tangent
    tangents = np.broadcast_to(tangent, geometries.shape)
    path = floquet_path(Z, geometries, tangents, 0.13, 0.004, POL, cutoff=5, **SCF)
    images = [Atoms(numbers=Z, positions=geom * Bohr) for geom in geometries]
    ase_path = calc.get_floquet_path(images, tangents, 0.13, 0.004, POL, cutoff=5)
    assert ase_path["ase_units"]["tangent_curvature"] == "eV/angstrom^2"
    ase_path = in_atomic_units(ase_path, path)
    for key in ("energy", "tangent_gradient", "tangent_curvature"):
        np.testing.assert_allclose(ase_path[key], path[key], rtol=0, atol=1e-11)
    expected = [measured(tuple((s * tangent).ravel()))[-1] for s in offsets]
    np.testing.assert_allclose(path["energy"], expected, atol=1e-11, rtol=0)
    np.testing.assert_allclose(
        path["tangent_gradient"][1], g[-1] @ tangent.ravel(), atol=1e-10
    )
    np.testing.assert_allclose(
        path["tangent_curvature"][1],
        tangent.ravel() @ analytic[-1] @ tangent.ravel(),
        atol=1e-9,
    )
    images[-1].pbc = True
    with pytest.raises(NotImplementedError, match="molecular-only"):
        calc.get_floquet_path(images, tangents, 0.13, 0.004)


def test_ase_illuminated_minimum_and_cross_geometry_branch() -> None:
    from ase.constraints import FixAtoms, FixCartesian
    from ase.units import Hartree
    from gxtb_rs import floquet_branch_overlap, floquet_surface

    coords = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.7]])
    arguments = (0.13, 0.006, [0.0, 0.0, 1.0])
    atoms = Atoms(numbers=Z, positions=coords * Bohr)
    atoms.set_constraint(
        [FixAtoms(indices=[0]), FixCartesian(1, mask=(True, True, False))]
    )
    calculator = GxTB(**SCF)
    initial = floquet_surface(Z, coords, *arguments, cutoff=5, **SCF)
    orbital = floquet_surface(
        Z, coords, *arguments, surface="orbital", orbital=0, cutoff=5, **SCF
    )
    assert orbital["energy"] == orbital["quasienergies"][0]
    assert abs(initial["energy"] - orbital["energy"]) > 0.01
    result = calculator.optimize_floquet(
        *arguments, atoms=atoms, fmax=1e-4, maxstep=0.04, steps=30, cutoff=5
    )
    assert result["converged"], result["reason"]
    assert result["steps"] > 0 and result["history"][-1]["max_force"] < 1e-4
    assert (
        result["hessian"][5, 5] > 0 and result["energy"] < initial["energy"] * Hartree
    )
    np.testing.assert_allclose(atoms.positions, coords * Bohr, rtol=0, atol=0)
    np.testing.assert_allclose(
        result["atoms"].positions, result["positions"], rtol=0, atol=1e-15
    )
    np.testing.assert_allclose(
        result["positions"].ravel()[:5], (coords * Bohr).ravel()[:5], rtol=0, atol=0
    )
    assert all(p["minimum_subspace_overlap"] > 0.98 for p in result["history"])
    assert np.all(np.diff([p["energy"] for p in result["history"]]) < 0.0)
    final = result["positions"] / Bohr
    same = floquet_branch_overlap(Z, final, final, *arguments, cutoff=5, **SCF)
    np.testing.assert_allclose(same["overlaps"], 1.0, atol=1e-10)
    np.testing.assert_array_equal(same["photon_shifts"], [0])
    dz = np.zeros_like(final)
    dz[-1, -1] = 1.0

    def energy(shift: float) -> float:
        geom = final + shift * dz
        ground = single_point(Z, geom, **SCF)["energy"]
        spectrum = floquet_spectrum(Z, geom, *arguments, cutoff=5, **SCF)
        return float(ground + 2 * spectrum["quasienergy_shifts"].sum())

    e0 = energy(0.0)
    differences = []
    for h in (0.016, 0.008, 0.004, 0.002):
        lo, hi = energy(-h), energy(h)
        differences.append(np.array([(hi - lo) / (2 * h), (hi + lo - 2 * e0) / h**2]))
    rich = (4 * differences[-1] - differences[-2]) / 3
    np.testing.assert_allclose(
        -rich[0] * Hartree / Bohr, result["forces"][-1, -1], atol=2e-6
    )
    np.testing.assert_allclose(
        rich[1] * Hartree / Bohr**2, result["hessian"][5, 5], atol=1e-4
    )


def test_ase_scc_action_optimization_keeps_the_periodic_determinant() -> None:
    from ase.constraints import FixAtoms, FixCartesian
    from ase.units import Hartree
    from gxtb_rs import floquet_scc

    atoms = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.83]])
    atoms.set_constraint(
        [FixAtoms(indices=[0]), FixCartesian(1, mask=(True, True, False))]
    )
    omega, field, polarization = 0.13, 0.001, [0.0, 0.0, 1.0]
    options: dict[str, Any] = {
        "cutoff": 3,
        "samples": 15,
        "ramp_steps": 2,
        "tolerance": 1e-11,
        "mixing": 0.5,
    }
    result = GxTB(**SCF).optimize_floquet(
        omega,
        field,
        polarization,
        surface="scc_total",
        atoms=atoms,
        fmax=0.002,
        maxstep=0.04,
        steps=15,
        **options,
    )
    assert result["converged"], result["reason"]
    assert result["steps"] > 0 and result["kernel"] == "full_complex"
    assert result["nuclear_response_residual"] < 1e-7
    assert all(h["minimum_subspace_overlap"] > 0.98 for h in result["history"])
    geometry = result["positions"] / Bohr

    def energy(delta: float) -> float:
        displaced = geometry.copy()
        displaced[1, 2] += delta
        return float(
            floquet_scc(
                Z,
                displaced,
                omega,
                field,
                polarization,
                harmonic_order=0,
                **options,
                **SCF,
            )["total_quasienergy"]
        )

    base = energy(0.0)
    np.testing.assert_allclose(base * Hartree, result["energy"], atol=1e-9)
    approximations = []
    for h in [0.016, 0.008, 0.004, 0.002]:
        lo, hi = energy(-h), energy(h)
        approximations.append(
            np.array([(hi - lo) / (2 * h), (hi + lo - 2 * base) / h**2])
        )
    rich = (4 * approximations[-1] - approximations[-2]) / 3
    np.testing.assert_allclose(
        -rich[0] * Hartree / Bohr, result["forces"][1, 2], atol=2e-6
    )
    np.testing.assert_allclose(
        rich[1] * Hartree / Bohr**2, result["hessian"][5, 5], atol=1e-4
    )
