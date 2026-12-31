# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of gxtb-rs.
# See docs/floquet-validation.md for the literature and the independent comparison protocols.
"""Nuclear derivatives of the independent-particle optical response and a periodic SCC solution."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from _ase_native import in_atomic_units
from gxtb_rs import (
    floquet_branch_overlap,
    floquet_geometry,
    floquet_nonlinear,
    floquet_scc,
)

REFERENCE = json.loads(
    (Path(__file__).resolve().parents[2] / "validation/floquet/water.json").read_text()
)
Z = np.asarray(REFERENCE["atomic_numbers"])
R = np.asarray(REFERENCE["positions_bohr"])
P = np.asarray([[0.05, 0.03, -0.04], [0.14, -0.06, 0.17], [-0.11, 0.13, 0.025]])
SCF: dict[str, Any] = {
    "scf_energy_tol": 1e-12,
    "scf_density_tol": 1e-10,
    "scf_residual_tol": 1e-10,
}


@pytest.mark.parametrize(
    "direction",
    [
        (1, 0, 0),
        (0, 1, 0),
        (0, 0, 1),
        (1, 1, 0),
        (1, -1, 0),
        (1, 0, 1),
        (1, 0, -1),
        (0, 1, 1),
        (0, 1, -1),
        (1, 2, 3),
        (-2, 1, 3),
        (3, -2, 1),
        (1, 1, 1),
    ],
)
def test_optical_gradients_against_reconverged_finite_amplitudes(
    direction: tuple[int, int, int],
) -> None:
    analytic = floquet_geometry(Z, R, P, 0.12, 0.002, direction, cutoff=5, **SCF)
    values = []
    for h in [0.04, 0.02, 0.01, 0.005]:
        both = [
            floquet_nonlinear(
                Z,
                R + sign * h * P,
                0.12,
                [0.032, 0.024, 0.016, 0.008],
                direction,
                cutoff=7,
                **SCF,
            )
            for sign in (-1.0, 1.0)
        ]
        values.append(
            np.asarray(
                [
                    (both[1][key] - both[0][key]) / (2 * h)
                    for key in ("alpha", "beta_shg", "gamma_thg")
                ]
            )
        )
    rich = (4 * values[-1] - values[-2]) / 3
    for i, k in enumerate(
        ("alpha_gradient", "beta_shg_gradient", "gamma_thg_gradient")
    ):
        np.testing.assert_allclose(
            analytic[k], rich[i], atol=[2e-6, 2e-5, 3e-4][i], rtol=3e-5
        )


@pytest.mark.parametrize(
    ("kernel", "reference"),
    [("full_complex", "screened_alpha_complex"), ("real_symmetric", "screened_alpha")],
)
def test_periodic_weak_field_scc_against_screened_optics(
    kernel: str, reference: str
) -> None:
    direction = np.array([1.0, 2.0, 3.0])
    direction /= np.linalg.norm(direction)
    expected = np.asarray(REFERENCE[reference]) @ direction
    result = floquet_scc(
        Z,
        R,
        0.12,
        0.0005,
        direction,
        kernel=kernel,
        tolerance=2e-11,
        cutoff=4,
        rt_steps=128,
        **SCF,
    )
    assert result["converged"] and result["warnings"] == []
    assert result["kernel"] == kernel
    np.testing.assert_allclose(
        2 * result["harmonics"][1] / 0.0005, expected, atol=2e-4, rtol=0
    )
    assert result["equation_residual"] < 1e-8
    assert result["rt_periodicity_error"] < 2e-6 and result["rt_harmonic_error"] < 2e-6
    np.testing.assert_allclose(
        result["rt_harmonics"], result["harmonics"], atol=2e-6, rtol=0
    )


def test_periodic_scc_ase_matches_native() -> None:
    ase = pytest.importorskip("ase")
    from gxtb_rs.gxtb_ase import Bohr, GxTB

    direction = np.array([1.0, 2.0, 3.0])
    direction /= np.linalg.norm(direction)
    settings = {"tolerance": 2e-11, "cutoff": 4, "rt_steps": 128}
    result = floquet_scc(Z, R, 0.12, 0.0005, direction, **settings, **SCF)
    atoms = ase.Atoms(numbers=Z, positions=R * Bohr)
    ase_result = GxTB(**SCF).get_floquet_scc(
        0.12, 0.0005, direction, atoms=atoms, **settings,
    )
    assert ase_result["ase_units"]["rt_harmonics"] == "e angstrom"
    ase_result = in_atomic_units(ase_result, result)
    assert result["converged"] and ase_result["converged"]
    np.testing.assert_allclose(ase_result["harmonics"], result["harmonics"], atol=1e-12, rtol=0)
    np.testing.assert_allclose(ase_result["rt_harmonics"], result["rt_harmonics"], atol=1e-12, rtol=0)


def test_scc_nuclear_action_removes_the_common_photon_phase() -> None:
    numbers = [1, 1]
    positions = [[0.0, 0.0, 0.0], [0.23, 0.34, 1.4]]
    options = {
        **SCF,
        "cutoff": 3,
        "samples": 15,
        "tolerance": 1e-11,
        "ramp_steps": 3,
        "mixing": 0.5,
        "kernel": "full_complex",
    }
    drive = (0.12, 0.003, [1.0, 2.0, 3.0])
    reference = floquet_scc(numbers, positions, *drive, nuclear_hessian=True, **options)
    for phase in (0.37, 1.3):
        shifted = floquet_scc(
            numbers, positions, *drive, phase=phase, nuclear_hessian=True, **options
        )
        for quantity in ("total_quasienergy", "nuclear_gradient", "nuclear_hessian"):
            np.testing.assert_allclose(
                shifted[quantity], reference[quantity], rtol=0, atol=2e-12
            )
        match = floquet_branch_overlap(
            numbers, positions, positions, *drive, phase=phase, **options
        )
        np.testing.assert_allclose(match["overlaps"], 1.0, rtol=0, atol=1e-12)
        np.testing.assert_array_equal(match["photon_shifts"], [0])
