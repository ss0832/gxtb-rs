# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of gxtb-rs.
"""Molecular vibronic absorption in native atomic units and on ASE geometries."""

import numpy as np

from . import gxtb_rs
from ._paramdir import parameter_argument


def vibronic_absorption(
    numbers, positions, positions_excited, origin_cm, *, params=None, **kwargs
):
    """Return absolute absorption lines, thermal populations, and optional cross sections.

    Both position arrays are in bohr. Supply the absolute 0–0 wavenumber in
    cm⁻¹, temperature in kelvin and an optional wavenumber grid in cm⁻¹.
    Oscillator strengths are dimensionless. Each population-weighted integrated
    cross section is in cm/molecule and its broadened value is in cm²/molecule.
    With herzberg_teller=True the electric dipole gradient is analytic and its
    mode rows are per sqrt(amu)·bohr. State indices start at one.
    """
    return gxtb_rs.vibronic_absorption(
        np.ascontiguousarray(numbers, dtype=np.int64),
        np.ascontiguousarray(positions, dtype=np.float64),
        positions_excited=np.ascontiguousarray(positions_excited, dtype=np.float64),
        origin_cm=float(origin_cm),
        params=parameter_argument(params),
        **kwargs,
    )
