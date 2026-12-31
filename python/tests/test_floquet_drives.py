# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of gxtb-rs.
# See docs/floquet-validation.md for the literature and the independent comparison protocols.
"""Independent integration and interface tests for pulsed and multicolor molecular drives."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from _ase_native import in_atomic_units
from ase import Atoms
from gxtb_rs import floquet_dynamics, floquet_multitone, floquet_spectrum
from gxtb_rs.gxtb_ase import Bohr, GxTB
from scipy.integrate import solve_ivp
from scipy.linalg import eigh

ROOT = Path(__file__).resolve().parents[2]
WATER = json.loads((ROOT / "validation/floquet/water.json").read_text())
Z = np.array(WATER["atomic_numbers"])
R = np.array(WATER["positions_bohr"])
SCF: dict[str, Any] = {
    "scf_energy_tol": 1e-12,
    "scf_residual_tol": 1e-10,
    "scf_density_tol": 1e-10,
}


def test_pulse_with_dc_and_incommensurate_tones() -> None:
    duration = 20.0
    omega = np.array([0.12, 0.12 * np.sqrt(2.0)])
    fields = np.array([0.021, 0.012])
    phases = np.array([0.3, -0.2])
    directions = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    bias = [0.0, 0.002, 0.0]
    opts: dict[str, Any] = {
        "envelopes": ["sin2", "continuous"],
        "dc_field": bias,
        "phases": phases,
        "duration": duration,
        "analysis_frequencies": [0.0, 0.12, float(omega.sum())],
        "initial_orbitals": [0, 1, 2, 4],
    }
    energy, c = eigh(WATER["fock"], WATER["overlap"])
    operators = c.T @ np.asarray(WATER["field_coupling"]) @ c
    filled = [0, 1, 2, 4]

    def rhs(t: float, state: np.ndarray) -> np.ndarray:
        drive = (
            np.asarray(bias)
            + (
                (fields * np.cos(omega * t + phases))
                * [np.sin(np.pi * t / duration) ** 2, 1.0]
            )
            @ directions
        )
        return (
            -1j
            * (np.diag(energy) + np.einsum("a,aij->ij", drive, operators))
            @ state.reshape(6, 4)
        ).ravel()

    fine = solve_ivp(
        rhs,
        (0.0, duration),
        np.eye(6, dtype=complex)[:, filled].ravel(),
        method="DOP853",
        rtol=1e-12,
        atol=1e-14,
        dense_output=True,
    )
    assert fine.success and fine.sol is not None
    errors = []
    for steps in [64, 128, 256, 512]:
        result = floquet_dynamics(
            Z, R, omega, fields, directions, steps=steps, **opts, **SCF
        )
        state = fine.sol(result["times"]).T.reshape(-1, 6, 4)
        populations = 2 * np.sum(abs(state) ** 2, axis=-1)
        density = 2 * state @ state.conj().swapaxes(1, 2)
        dipole = -np.einsum("aij,tji->ta", operators, density).real
        errors.append(
            [
                np.max(abs(populations - result["orbital_populations"])),
                np.max(abs(dipole - result["dipoles"])),
            ]
        )
        np.testing.assert_allclose(
            result["virtual_population"],
            result["orbital_populations"][:, 4:].sum(axis=1),
            atol=1e-14,
        )
        assert result["max_charge_error"] < 5e-11 and result["converged"] is None
        signal = (
            np.exp(-1j * np.outer(result["times"], opts["analysis_frequencies"]))[
                :, :, None
            ]
            * result["dipoles"][:, None, :]
        )
        reference = (signal[0] / 2 + signal[-1] / 2 + signal[1:-1].sum(axis=0)) / steps
        np.testing.assert_allclose(result["harmonics"], reference, atol=5e-13)
    ratios = np.asarray(errors[:-1]) / np.asarray(errors[1:])
    np.testing.assert_allclose(ratios, 4.0, atol=0.12, rtol=0)
    atoms = Atoms(numbers=Z, positions=R * Bohr)
    result_ase = GxTB(**SCF).get_floquet_dynamics(
        omega, fields, directions, steps=512, atoms=atoms, **opts
    )
    converted = in_atomic_units(result_ase, result)
    for key in ("orbital_populations", "dipoles", "harmonics", "virtual_population"):
        np.testing.assert_allclose(converted[key], result[key], atol=2e-11, rtol=0)


def test_stationary_multicolor_and_sampling_rejections() -> None:
    opts: dict[str, Any] = {"cutoff": 6, "harmonic_order": 4}
    a = floquet_spectrum(Z, R, 0.12, 0.005, [1.0, 2.0, 3.0], phase=0.22, **opts, **SCF)
    b = floquet_multitone(
        Z, R, 0.12, [0.12], [0.005], [[1.0, 2.0, 3.0]], phases=[0.22], **opts, **SCF
    )
    for key in ("quasienergies", "harmonics", "orbital_weights", "sideband_weights"):
        np.testing.assert_allclose(a[key], b[key], atol=1e-11, rtol=0)
    atoms = Atoms(numbers=Z, positions=R * Bohr)
    frequencies = [0.12, 0.24]
    fields = [0.004, 0.003]
    polarizations = [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
    c = floquet_multitone(
        Z,
        R,
        0.12,
        frequencies,
        fields,
        polarizations,
        dc_field=[0.001, 0.0, 0.0],
        **opts,
        **SCF,
    )
    d = GxTB(**SCF).get_floquet_multitone(
        0.12,
        frequencies,
        fields,
        polarizations,
        dc_field=[0.001, 0.0, 0.0],
        atoms=atoms,
        **opts,
    )
    d = in_atomic_units(d, c)
    np.testing.assert_allclose(c["harmonics"], d["harmonics"], atol=2e-12, rtol=0)
    with pytest.raises(ValueError, match="incommensurate"):
        floquet_multitone(
            Z, R, 0.12, [0.12 * np.sqrt(2.0)], [0.005], [[1.0, 0.0, 0.0]], **SCF
        )
    with pytest.raises(ValueError, match="aliases"):
        floquet_dynamics(
            Z, R, [0.12], [0.005], [[1.0, 0.0, 0.0]], duration=100.0, steps=2, **SCF
        )
