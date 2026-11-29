# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of gxtb-rs.
"""Quantized Hall transport on a named insulating crystal plane."""

import numpy as np

from . import gxtb_rs
from ._paramdir import parameter_argument


def hall_conductivity(
    numbers,
    positions,
    cell,
    *,
    replication,
    plane,
    offset,
    mesh,
    repeat_distance_bohr,
    spin=None,
    params=None,
    **scf,
):
    """Return the sheet conductance in S and the tested stack conversion in S/m.

    The oriented plane is a pair of distinct zero-based reciprocal axes.
    Offset is fractional along the remaining axis. Mesh gives the two plane
    divisions. The layer repeat, cell vectors and positions are in bohr.
    The default sums the occupied spin channels. An isolated layer should
    use the sheet conductance. A second slice probes stacking consistency.
    """
    return gxtb_rs.hall_conductivity(
        np.ascontiguousarray(numbers, dtype=np.int64),
        np.ascontiguousarray(positions, dtype=float),
        np.ascontiguousarray(cell, dtype=float),
        replication=replication,
        plane=plane,
        offset=offset,
        mesh=mesh,
        repeat_distance_bohr=repeat_distance_bohr,
        spin=spin,
        params=parameter_argument(params),
        **scf,
    )
