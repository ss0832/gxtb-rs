# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of gxtb-rs.
# Equations, conventions and primary sources are listed in docs/floquet-validation.md.
"""Dressed molecular orbitals and complex electronic dipole harmonics."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from . import gxtb_rs
from ._paramdir import parameter_argument


def floquet_spectrum(
    numbers: ArrayLike,
    positions: ArrayLike,
    omega: float,
    field: float,
    polarization: ArrayLike = (0.0, 0.0, 1.0),
    **kwargs: Any,
) -> dict[str, Any]:
    """Solve a frozen molecular determinant under E(t)=field*p*cos(omega*t+phase).

    A restricted singlet gives the per-orbital arrays at the top level. An
    unrestricted reference (``uhf > 0``) solves each spin channel separately:
    the top level holds the spin-summed harmonics, rectified dipole and
    virtual population, and ``alpha`` / ``beta`` hold each channel's arrays
    (``None`` for an empty channel). ``spin`` names which case ran.

    Coordinates are in bohr. Frequency, field and electronic dipoles use atomic
    units. Each row of `harmonics` gives the complex xyz dipole coefficient for
    exp(+i l omega t). `rectified_dipole` subtracts the zero-field electronic
    dipole. `virtual_population` is a cycle-averaged projection of stationary
    dressed states onto field-free virtual MOs. See docs/floquet-validation.md.
    """
    raw = gxtb_rs.floquet_spectrum(
        np.ascontiguousarray(numbers, dtype=np.int64),
        np.ascontiguousarray(positions, dtype=np.float64),
        omega,
        field,
        np.asarray(polarization, dtype=np.float64).tolist(),
        params=parameter_argument(kwargs.pop("params", None)),
        **kwargs,
    )
    return _spectrum_arrays(dict(raw))


def floquet_multitone(
    numbers: ArrayLike,
    positions: ArrayLike,
    fundamental: float,
    frequencies: ArrayLike,
    fields: ArrayLike,
    polarizations: ArrayLike,
    **kwargs: Any,
) -> dict[str, Any]:
    """Return stationary harmonics under integer multiples of fundamental and a DC bias."""
    raw = gxtb_rs.floquet_multitone(
        np.ascontiguousarray(numbers, dtype=np.int64),
        np.ascontiguousarray(positions, dtype=np.float64),
        fundamental,
        np.asarray(frequencies, dtype=float).tolist(),
        np.asarray(fields, dtype=float).tolist(),
        np.asarray(polarizations, dtype=float).tolist(),
        params=parameter_argument(kwargs.pop("params", None)),
        **kwargs,
    )
    return _spectrum_arrays(dict(raw))


def _spectrum_arrays(result: dict[str, Any]) -> dict[str, Any]:
    for key in (
        "quasienergies",
        "quasienergy_shifts",
        "all_quasienergies",
        "field_free_energies",
        "sideband_weights",
        "orbital_weights",
        "harmonics_real",
        "harmonics_imag",
        "rectified_dipole",
    ):
        # An unrestricted spectrum keeps the per-orbital arrays in its
        # "alpha" and "beta" channels and only the spin sums at the top.
        if key in result:
            result[key] = np.asarray(result[key], dtype=np.float64)
    if "photon_indices" in result:
        result["photon_indices"] = np.asarray(result["photon_indices"], dtype=np.int64)
    result["harmonics"] = result["harmonics_real"] + 1j * result["harmonics_imag"]
    for spin in ("alpha", "beta"):
        if result.get(spin) is not None:
            result[spin] = _spectrum_arrays(dict(result[spin]))
    return result


def floquet_geometry(
    numbers: ArrayLike,
    positions: ArrayLike,
    pattern: ArrayLike,
    omega: float,
    field: float,
    polarization: ArrayLike = (0.0, 0.0, 1.0),
    **kwargs: Any,
) -> dict[str, Any]:
    """Analytic first and second nuclear directional derivatives for R(t)=R0+t*pattern (bohr).

    The response derivatives have xyz output and all incident fields along polarization.
    Gradients of the independent-particle quasienergies are orbital quantities. The
    reference energy gradient/curvature are those of the field-free SCC total energy.
    """
    raw = gxtb_rs.floquet_geometry(
        np.ascontiguousarray(numbers, dtype=np.int64),
        np.ascontiguousarray(positions, dtype=np.float64),
        np.asarray(pattern, dtype=float).tolist(),
        omega,
        field,
        np.asarray(polarization, dtype=float).tolist(),
        params=parameter_argument(kwargs.pop("params", None)),
        **kwargs,
    )
    result: dict[str, Any] = dict(raw)
    for key in (
        "quasienergies",
        "quasienergy_gradient",
        "quasienergy_curvature",
        "alpha_gradient",
        "beta_shg_gradient",
        "gamma_thg_gradient",
    ):
        result[key] = np.asarray(result[key], dtype=float)
    return result


def floquet_dynamics(
    numbers: ArrayLike,
    positions: ArrayLike,
    frequencies: ArrayLike,
    fields: ArrayLike,
    polarizations: ArrayLike,
    *,
    duration: float,
    steps: int,
    **kwargs: Any,
) -> dict[str, Any]:
    """Propagate coherent, spin-paired molecular orbitals under a sum of external drives.

    Initial occupied indices are zero-based. Time, frequencies, fields and
    dipoles use atomic units. Each tone has an optional phase and envelope
    ('continuous' or 'sin2'). Fourier coefficients refer to the finite interval
    [0, duration]. Compare progressively smaller time steps for convergence.
    """
    raw = gxtb_rs.floquet_dynamics(
        np.ascontiguousarray(numbers, dtype=np.int64),
        np.ascontiguousarray(positions, dtype=np.float64),
        np.asarray(frequencies, dtype=float).tolist(),
        np.asarray(fields, dtype=float).tolist(),
        np.asarray(polarizations, dtype=float).tolist(),
        duration=duration,
        steps=steps,
        params=parameter_argument(kwargs.pop("params", None)),
        **kwargs,
    )
    result: dict[str, Any] = dict(raw)
    for key in (
        "times",
        "orbital_populations",
        "virtual_population",
        "dipoles",
        "analysis_frequencies",
    ):
        result[key] = np.asarray(result[key], dtype=float)
    for key in ("harmonics_real", "harmonics_imag"):
        result[key] = np.asarray(result[key], dtype=float).reshape(-1, 3)
    result["harmonics"] = result["harmonics_real"] + 1j * result["harmonics_imag"]
    return result


def floquet_scc(
    numbers: ArrayLike,
    positions: ArrayLike,
    omega: float,
    field: float,
    polarization: ArrayLike = (0.0, 0.0, 1.0),
    **kwargs: Any,
) -> dict[str, Any]:
    """Find a periodic adiabatic ground-state-connected SCC density and optionally verify one RT period."""
    raw = gxtb_rs.floquet_scc(
        np.ascontiguousarray(numbers, dtype=np.int64),
        np.ascontiguousarray(positions, dtype=np.float64),
        omega,
        field,
        np.asarray(polarization, dtype=float).tolist(),
        params=parameter_argument(kwargs.pop("params", None)),
        **kwargs,
    )
    result: dict[str, Any] = dict(raw)
    for key in ("quasienergies", "harmonics_real", "harmonics_imag"):
        result[key] = np.asarray(result[key], dtype=float)
    result["harmonics"] = result["harmonics_real"] + 1j * result["harmonics_imag"]
    result["rt_harmonics"] = None
    if result["nuclear_hessian"] is not None:
        result["nuclear_hessian"] = np.asarray(result["nuclear_hessian"], dtype=float)
    if result["nuclear_gradient"] is not None:
        result["nuclear_gradient"] = np.asarray(result["nuclear_gradient"], dtype=float)
        result["nuclear_forces"] = -result["nuclear_gradient"]
    else:
        result["nuclear_forces"] = None
    if result["rt_harmonics_real"] is not None:
        for key in ("rt_harmonics_real", "rt_harmonics_imag"):
            result[key] = np.asarray(result[key], dtype=float)
        result["rt_harmonics"] = (
            result["rt_harmonics_real"] + 1j * result["rt_harmonics_imag"]
        )
    return result
