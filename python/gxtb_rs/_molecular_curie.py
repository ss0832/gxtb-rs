# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of gxtb-rs.
"""Thermal populations in a molecular active-space Faraday experiment."""

import numpy as np

from . import gxtb_rs
from ._paramdir import parameter_argument


def molecular_mcd_curie(
    numbers, positions, *, guide_charge, active_orbitals, params=None, **kwargs
):
    """Return molecular Faraday C for the chosen CI space and electronic guide.

    Positions are in bohr. The report contains conditional ground-multiplet
    slopes and the slopes weighted by the Gibbs population of that multiplet.
    """
    return gxtb_rs.molecular_mcd_curie(
        np.asarray(numbers, dtype=np.int64, order="C"),
        np.asarray(positions, dtype=np.float64, order="C"),
        guide_charge=guide_charge,
        active_orbitals=active_orbitals,
        params=parameter_argument(params),
        **kwargs,
    )
