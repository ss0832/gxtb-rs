# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of gxtb-rs.
"""Response diagnostics on supplied electronic references."""

from __future__ import annotations

from collections.abc import Sequence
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
    flux_numerator: int | Sequence[int],
    flux_denominator: int,
    plane: tuple[int, int] = (0, 1),
    *,
    mesh: tuple[int, int, int] | list[int] = (1, 1, 1),
    include_acp: bool = False,
    include_multipoles: bool = False,
    params: str | None = None,
    **controls: Any,
) -> dict[str, Any]:
    """Re-converge the orbital state of a bulk crystal in a magnetic field.

    Positions and lattice rows are in bohr. An integer ``flux_numerator`` over
    ``flux_denominator`` is the signed flux through the ordered lattice
    ``plane``. Three integers are the fluxes through the faces opposite to the
    three lattice vectors, which reaches every commensurate field direction;
    ``plane`` does not apply then. ``mesh`` samples the momenta along the
    vectors of the magnetic cell.

    Energies are in Hartree, per magnetic and per primitive cell. The density
    and overlap are complex matrices of the whole Born-von Karman cell,
    encoded as pairs of real and imaginary components.

    The model uses pair-midpoint magnetic kinetic integrals, shell-charge SCC
    and unified exchange. Set ``include_acp`` for the phased atomic correction
    potential and ``include_multipoles`` for the multipole electrostatics and
    the zeroth-order anisotropy. ``etemp`` gives Fermi occupations. Open-shell
    references carry fixed collinear populations and return both spin
    densities. Spin Zeeman coupling and dispersion are not included.
    """
    result = gxtb_rs.periodic_magnetic_gamma_scf(
        np.ascontiguousarray(numbers, dtype=np.int64),
        np.ascontiguousarray(positions, dtype=np.float64),
        np.ascontiguousarray(cell, dtype=np.float64),
        flux_numerator if isinstance(flux_numerator, int) else list(flux_numerator),
        flux_denominator,
        plane,
        mesh=list(mesh),
        include_acp=include_acp,
        include_multipoles=include_multipoles,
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
