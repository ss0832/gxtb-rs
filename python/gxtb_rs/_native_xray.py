# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of gxtb-rs.
"""Native wrappers for core and extended X-ray absorption spectra."""

import numpy as np

from . import gxtb_rs
from ._native_inputs import _as_array
from ._paramdir import parameter_argument


def exafs(numbers, positions, absorber, s02, mean_free_path, **kwargs):
    """EXAFS chi(k) and its windowed transform to R space. Molecular AND
    periodic (a periodic 'cell' makes the path list the lattice image sum).

    EXAFS uses a k axis. The separate nexafs function computes C, N and O
    K-edge near-edge spectra on an energy axis.

    's02' and 'mean_free_path' are REQUIRED INPUTS this model does not
    compute: a many-body intrinsic-loss factor and an inelastic loss length.
    So is the scattering table, supplied as EITHER 'scattering' (the table
    text) or 'scattering_path' (a file), never both; the table must carry a
    '# provenance:' line, which comes back in 'scattering_provenance'.

    Without 'sigma_squared' the Debye-Waller factor comes from THIS crate's
    own analytic Hessian at 'temperature' -- the mean-square RELATIVE
    displacement projected on each bond, over the Eckart-projected genuine
    modes. It is never defaulted to zero, because sigma^2 = 0 is the physical
    claim of a rigid lattice at T = 0. In a crystal sigma^2 is a sum over the
    phonons of the commensurate q grid 'qgrid' = (n1, n2, n3), from one
    analytic supercell Hessian; a periodic cell takes 'qgrid' or
    'sigma_squared'. Converge sigma^2 in the grid.

    'hessian' carries convergence and provenance for Debye-Waller factors
    differentiated from the analytic molecular Hessian. It is None with
    supplied values and for a cell, whose phonon verdict is in 'converged'
    and 'warnings'.

    'r' is the transform coordinate, NOT a bond length: the scattering phase
    shifts every peak below the true half-path distance and this
    implementation does not correct for it.
    """
    cell = kwargs.pop("cell", None)
    if cell is not None:
        kwargs["cell"] = np.ascontiguousarray(cell, dtype=np.float64)
    if kwargs.get("qgrid") is not None:
        kwargs["qgrid"] = [int(n) for n in kwargs["qgrid"]]
    params = kwargs.pop("params", None)
    result = gxtb_rs.exafs(
        np.ascontiguousarray(numbers, dtype=np.int64),
        np.ascontiguousarray(positions, dtype=np.float64),
        absorber,
        s02,
        mean_free_path,
        params=parameter_argument(params),
        **kwargs,
    )
    for key in (
        "k",
        "chi",
        "window",
        "r",
        "chi_r_magnitude",
        "chi_r_real",
        "chi_r_imaginary",
    ):
        result[key] = _as_array(result[key])
    return result


def nexafs(numbers, positions, absorber=None, **kwargs):
    """Return localized C/N/O K-edge lines and a Gaussian spectrum.

    Positions and the optional primitive cell use bohr. Absorber indices start
    at one, and element accepts an atomic number or C, N, O. Energy ranges,
    FWHM and grid spacing use eV. The intensity sums the selected sites.
    """
    if kwargs.get("cell") is not None:
        kwargs["cell"] = np.ascontiguousarray(kwargs["cell"], dtype=np.float64)
    if isinstance(kwargs.get("element"), str):
        symbol = kwargs["element"]
        if symbol not in {"C", "N", "O"}:
            raise ValueError(f"NEXAFS: unsupported K-edge element {symbol!r}")
        kwargs["element"] = {"C": 6, "N": 7, "O": 8}[symbol]
    return gxtb_rs.nexafs(
        np.ascontiguousarray(numbers, dtype=np.int64),
        np.ascontiguousarray(positions, dtype=np.float64),
        absorber=absorber,
        params=parameter_argument(kwargs.pop("params", None)),
        **kwargs,
    )


def xanes(*_args, **_kwargs):
    """ALWAYS RAISES NotImplementedError, by design, and returns nothing.

    The valence-only g-xTB basis has no initial state for a core excitation.
    For C, N, or O K edges, use nexafs to add an explicit localized 1s state
    and a screened electron-hole coupling.

    The arguments are accepted and ignored so that a caller who wrote a full
    XANES call gets the explanation rather than a TypeError about arity.
    """
    return gxtb_rs.xanes()
