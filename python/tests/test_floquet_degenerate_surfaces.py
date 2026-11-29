# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of gxtb-rs.
"""Check occupied traces and isolated branches through degeneracies of other orbitals.

The generalized-pencil derivatives and the primary references are in docs/floquet-validation.md.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import numpy as np
import pytest
from ase import Atoms
from ase.constraints import FixAtoms, FixCartesian
from gxtb_rs import (
    floquet_branch_overlap,
    floquet_spectrum,
    floquet_surface,
    gxtb_native,
    single_point,
)
from gxtb_rs.gxtb_ase import Bohr, GxTB

SCF: dict[str, Any] = {
    "etemp": 0.0,
    "scf_energy_tol": 1e-12,
    "scf_density_tol": 1e-10,
    "scf_residual_tol": 1e-10,
}
Z = np.array([7, 7])
R = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 2.08]])
DRIVE = (0.117, 0.001, [0.0, 0.0, 1.0])
OPTS = {**SCF, "cutoff": 4, "ramp_steps": 4}


def test_isolated_nitrogen_orbital_and_occupied_trace_have_smooth_cartesian_hessians() -> (
    None
):
    center = floquet_spectrum(Z, R, *DRIVE, **OPTS)
    assert abs(center["quasienergies"][2] - center["quasienergies"][3]) < 1e-12
    with pytest.raises(ValueError, match="degeneracy|degenerate"):
        floquet_surface(Z, R, *DRIVE, surface="orbital", orbital=2, **OPTS)
    surfaces = [
        floquet_surface(Z, R, *DRIVE, **OPTS),
        floquet_surface(Z, R, *DRIVE, surface="orbital", orbital=0, **OPTS),
    ]

    @lru_cache(None)
    def energies(delta: tuple[float, ...]) -> np.ndarray:
        positions = R + np.asarray(delta).reshape(R.shape)
        result = floquet_spectrum(Z, positions, *DRIVE, **OPTS)
        assert result["converged"]
        energy = single_point(Z, positions, **SCF)["energy"]
        return np.array(
            [
                energy + 2 * result["quasienergy_shifts"].sum(),
                result["quasienergies"][0],
            ]
        )

    e0 = energies(tuple(np.zeros(R.size)))
    axes = np.eye(R.size)
    gradients, hessians = [], []
    for h in (0.032, 0.016, 0.008, 0.004):
        grad = np.empty((2, R.size))
        hess = np.empty((2, R.size, R.size))
        for i, ei in enumerate(axes):
            left, right = energies(tuple(-h * ei)), energies(tuple(h * ei))
            grad[:, i] = (right - left) / (2 * h)
            hess[:, i, i] = (left + right - 2 * e0) / h**2
            for j, ej in enumerate(axes[:i]):
                pp, mm = energies(tuple(h * (ei + ej))), energies(tuple(-h * (ei + ej)))
                pm, mp = energies(tuple(h * (ei - ej))), energies(tuple(-h * (ei - ej)))
                hess[:, i, j] = hess[:, j, i] = (pp + mm - pm - mp) / (4 * h**2)
        gradients.append(grad)
        hessians.append(hess)
    grad = (4 * gradients[-1] - gradients[-2]) / 3
    hess = (4 * hessians[-1] - hessians[-2]) / 3
    for i, result in enumerate(surfaces):
        np.testing.assert_allclose(
            result["forces"].ravel(), -grad[i], atol=4e-8, rtol=0
        )
        np.testing.assert_allclose(result["hessian"], hess[i], atol=4e-7, rtol=0)
        np.testing.assert_allclose(
            result["hessian"], result["hessian"].T, atol=1e-13, rtol=0
        )
    for axis in axes:
        match = floquet_branch_overlap(
            Z, R, R + 0.032 * axis.reshape(R.shape), *DRIVE, **OPTS
        )
        assert match["indices"][0] == 0 and match["photon_shifts"][0] == 0
        assert match["minimum_subspace_overlap"] > 0.99


@pytest.mark.parametrize("surface", ["frozen_total", "scc_total"])
def test_zero_light_molecular_forces_and_full_hessian_match_the_ground_state(
    surface: str,
) -> None:
    z = [1, 1]
    positions = np.array([[0.0, 0.0, 0.0], [0.23, 0.34, 1.4]])
    opts: dict[str, Any] = (
        {"samples": 11, "tolerance": 1e-12} if surface == "scc_total" else {}
    )
    result = floquet_surface(
        z,
        positions,
        0.12,
        0.0,
        [1, 2, 3],
        surface=surface,
        cutoff=2,
        ramp_steps=2,
        **opts,
        **SCF,
    )
    ground = single_point(z, positions, gradient=True, **SCF)
    curvature = gxtb_native.hessian(z, positions, method="analytic", **SCF)
    np.testing.assert_allclose(result["energy"], ground["energy"], rtol=0, atol=1e-12)
    np.testing.assert_allclose(
        result["gradient"], ground["gradient"], rtol=0, atol=2e-8
    )
    np.testing.assert_allclose(result["hessian"], curvature, rtol=0, atol=2e-7)


def test_illuminated_nitrogen_optimization_tracks_the_degenerate_occupied_pair() -> (
    None
):
    atoms = Atoms(numbers=Z, positions=[[0, 0, 0], [0, 0, 2.3 * Bohr]])
    atoms.set_constraint(
        [FixAtoms(indices=[0]), FixCartesian(1, mask=[True, True, False])]
    )
    result = GxTB(**SCF).optimize_floquet(
        *DRIVE, atoms=atoms, fmax=0.002, maxstep=0.04, steps=25, cutoff=4
    )
    assert result["converged"], result["reason"]
    assert result["steps"] > 0 and result["history"][-1]["max_force"] <= 0.002
    assert result["history"][-1]["lowest_curvature"] > 0.0
    assert min(point["minimum_subspace_overlap"] for point in result["history"]) > 0.98
    assert result["energy"] < result["history"][0]["energy"]
