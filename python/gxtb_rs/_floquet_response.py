# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of gxtb-rs.
# Equations, conventions and primary sources are listed in docs/floquet-validation.md.
"""Separate degenerate monochromatic response orders using a converged sequence of Floquet calculations."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from ._native_floquet import floquet_spectrum


def floquet_nonlinear(
    numbers: ArrayLike,
    positions: ArrayLike,
    omega: float,
    amplitudes: ArrayLike,
    polarization: ArrayLike = (0.0, 0.0, 1.0),
    **kwargs: Any,
) -> dict[str, Any]:
    """Return projected alpha, optical rectification, SHG, Kerr and THG tensors.

    Supply at least four distinct positive field amplitudes. Fits of the normalized
    complex moments against A² isolate the response-order intercept (or fundamental
    cubic slope). The returned fit residuals and amplitudes retain the evidence for
    assessing the field interval. All incoming polarizations are equal.
    """
    fields = np.asarray(amplitudes, dtype=float)
    if (
        fields.ndim != 1
        or len(fields) < 4
        or not np.isfinite(fields).all()
        or np.any(fields <= 0)
        or len(np.unique(fields)) != len(fields)
    ):
        raise ValueError(
            "at least four distinct finite positive field amplitudes are required"
        )
    order = kwargs.pop("harmonic_order", 3)
    if order < 3:
        raise ValueError("response separation requires at least three harmonics")
    phase = kwargs.get("phase", 0.0)
    fields = np.sort(fields)
    results = [
        floquet_spectrum(
            numbers,
            positions,
            omega,
            float(a),
            polarization,
            harmonic_order=order,
            **kwargs,
        )
        for a in fields
    ]
    if not all(r["converged"] for r in results):
        raise ValueError(
            "response separation requires all photon cutoffs to have converged"
        )
    # Remove time-origin phases and scale the abscissa before least squares.
    moments = (
        np.stack([r["harmonics"][:4] for r in results])
        * np.exp(-1j * np.arange(4) * phase)[None, :, None]
    )
    normalized = np.stack(
        [
            moments[:, 1] / fields[:, None],
            np.asarray([r["rectified_dipole"] for r in results]) / fields[:, None] ** 2,
            moments[:, 2] / fields[:, None] ** 2,
            moments[:, 3] / fields[:, None] ** 3,
        ],
        axis=1,
    )
    scale = fields[-1] ** 2
    x = fields**2 / scale
    design = np.column_stack((np.ones_like(x), x, x**2))
    coefficients, _, rank, _ = np.linalg.lstsq(
        design, normalized.reshape(len(x), -1), rcond=None
    )
    if rank < 3:
        raise ValueError("field amplitudes do not resolve the amplitude fit")
    fit = coefficients.reshape(3, 4, 3)
    return {
        "amplitudes": fields,
        "alpha": 2 * fit[0, 0],
        "beta_rectification": 4 * fit[0, 1],
        "beta_shg": 8 * fit[0, 2],
        "gamma_kerr": 16 * fit[1, 0] / scale,
        "gamma_thg": 48 * fit[0, 3],
        "fit_residual": (design @ coefficients).reshape(normalized.shape) - normalized,
        "normalized_moments": normalized,
        "converged": True,
        "warnings": list(dict.fromkeys(w for r in results for w in r["warnings"])),
    }
