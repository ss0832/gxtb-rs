# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of gxtb-rs.
"""Array and parameter preparation for compiled feature calls."""

import warnings

import numpy as np

from . import gxtb_rs
from ._paramdir import parameter_argument


def _as_array(value):
    """None-preserving ``np.asarray(..., float)``."""
    return None if value is None else np.asarray(value, dtype=float)


#: The CPCM-X parameter-provenance note, in the CLI's own words.
#:
#: The CLI prints this on EVERY run that names ``--cpcmx``, at every
#: derivative order. The Python surface has no banner, so it is emitted here
#: as a warning instead: a user who takes a solvated number without reading
#: ``docs/solvation.md`` is exactly the person the note is for, and a number
#: reported without it is a number whose parameters look like g-xTB's and are
#: not.
CPCMX_PROVENANCE = (
    "cpcmx: PROVISIONAL PARAMETERS -- no CPCM-X constant was fitted to g-xTB. "
    "The COSMO-RS constants, the solvent sigma-surfaces and the SMD/CDS "
    "surface tensions are CPCM-X's own sets, transferred as shipped (gtb, "
    "the default: a TURBOMOLE-COSMO fit on a P-gTB density; xtb: the GFN2-xTB "
    "fit). Refit with param_fit -- see docs/solvation.md."
)


def _feature_call(name, numbers, positions, cell=None, params=None, **kwargs):
    """Call one feature entry point on the extension with normalised arrays."""
    if kwargs.get("cpcmx") is not None:
        warnings.warn(CPCMX_PROVENANCE, stacklevel=3)
    args = [
        np.ascontiguousarray(numbers, dtype=np.int64),
        np.ascontiguousarray(positions, dtype=np.float64),
    ]
    if cell is not None:
        cell_array = np.ascontiguousarray(cell, dtype=np.float64)
        if name in {
            "hessian_report", "frequencies_report",
            "magnetizability", "magnetizability_gradient",
            "hypermagnetizability", "nmr_shieldings", "mcd",
            "td_ecd_giao", "optimize_excited_state", "roks", "mrsf",
            "analytic_mixed_derivatives",
        }:
            kwargs["cell"] = cell_array
        else:
            args.append(cell_array)
    return getattr(gxtb_rs, name)(*args, params=parameter_argument(params), **kwargs)
