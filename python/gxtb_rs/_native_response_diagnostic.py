# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of gxtb-rs.
"""Response diagnostics on supplied electronic references."""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from . import gxtb_rs
from ._paramdir import parameter_argument


def response_diagnostic(request: str) -> Mapping[str, Any]:
    """Read an atomic-unit TOML request and return the full diagnostic report.

    The tagged schema and reference assumptions are in
    `docs/response-diagnostics.md`.
    """
    return gxtb_rs.response_diagnostic(request)


def periodic_magnetic_gamma_scf(
    numbers: Any,
    positions: Any,
    cell: Any,
    flux_numerator: int,
    flux_denominator: int,
    plane: tuple[int, int] = (0, 1),
    *,
    include_acp: bool = False,
    params: str | None = None,
    **controls: Any,
) -> dict[str, Any]:
    """Re-converge an orbital state at magnetic Γ in a 3D bulk cell.

    Positions and lattice rows are in bohr. The signed fraction is the flux
    through the ordered lattice plane. Energies are in Hartree and reported
    per magnetic and primitive cell. The density and overlap are complex
    matrices encoded as pairs of real and imaginary components. This
    zero-temperature fixed-basis model uses pair-midpoint magnetic kinetic
    integrals, shell-charge SCC and unified exchange. Set ``include_acp`` to
    include the phased atomic correction potential. Open-shell references
    carry fixed collinear populations and return both spin densities.
    The model excludes spin Zeeman coupling, AES,
    zeroth-order anisotropy and dispersion.
    """
    result = gxtb_rs.periodic_magnetic_gamma_scf(
        np.ascontiguousarray(numbers, dtype=np.int64),
        np.ascontiguousarray(positions, dtype=np.float64),
        np.ascontiguousarray(cell, dtype=np.float64),
        flux_numerator,
        flux_denominator,
        plane,
        include_acp=include_acp,
        params=parameter_argument(params),
        **controls,
    )
    return dict(result)


def converse_nmr_shieldings(
    numbers: Any,
    positions: Any,
    cell: Any,
    *,
    kpoints: tuple[int, int, int] | list[int] | None = None,
    real_cutoff_bohr: float | None = None,
    reciprocal_cutoff_inverse_bohr: float | None = None,
    params: str | None = None,
    **controls: Any,
) -> dict[str, Any]:
    """Return periodic valence converse-NMR shielding tensors in ppm.

    Cartesian positions and lattice rows are in bohr. The real-space cutoff
    is in bohr and the reciprocal-space cutoff is in inverse bohr. The report
    gives one tensor per input-cell atom, the source cell volume in bohr³, the
    electronic k grid, and the response verdict.
    """
    report = gxtb_rs.converse_nmr_shieldings(
        np.ascontiguousarray(numbers, dtype=np.int64),
        np.ascontiguousarray(positions, dtype=np.float64),
        np.ascontiguousarray(cell, dtype=np.float64),
        kpoints=kpoints,
        real_cutoff_bohr=real_cutoff_bohr,
        reciprocal_cutoff_inverse_bohr=reciprocal_cutoff_inverse_bohr,
        params=parameter_argument(params),
        **controls,
    )
    return dict(report)


def projected_direct_nmr_shieldings(
    numbers: Any,
    positions: Any,
    cell: Any,
    *,
    kpoints: tuple[int, int, int] | list[int] | None = None,
    real_cutoff_bohr: float | None = None,
    reciprocal_cutoff_inverse_bohr: float | None = None,
    params: str | None = None,
    **controls: Any,
) -> dict[str, Any]:
    """Return the direct adjoint orbital shielding of a projected bulk model.

    Positions, lattice rows and the real-space cutoff are in bohr. The
    reciprocal-space cutoff is in inverse bohr. Each input-cell nucleus has
    one tensor in ppm, with field rows and nuclear moment columns. The
    report includes the SCF mesh and the coupled adjoint residual.
    """
    report = gxtb_rs.projected_direct_nmr_shieldings(
        np.ascontiguousarray(numbers, dtype=np.int64),
        np.ascontiguousarray(positions, dtype=np.float64),
        np.ascontiguousarray(cell, dtype=np.float64),
        kpoints=kpoints,
        real_cutoff_bohr=real_cutoff_bohr,
        reciprocal_cutoff_inverse_bohr=reciprocal_cutoff_inverse_bohr,
        params=parameter_argument(params),
        **controls,
    )
    return dict(report)
