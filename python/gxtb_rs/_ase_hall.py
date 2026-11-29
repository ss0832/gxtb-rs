# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of gxtb-rs.
"""Quantized crystal Hall transport on ASE structures."""

from . import _ase_units as _au
from ._ase_context import CalculatorContext
from ._native_hall import hall_conductivity


class HallMethods:
    """Insulating crystal sheet conductance and stacked-layer conductivity."""

    @_au.ase_result(
        suffixes=True,
    )
    def get_hall_conductivity(
        self: CalculatorContext,
        *,
        plane,
        offset,
        mesh,
        repeat_distance_angstrom,
        atoms=None,
        replication=None,
        spin=None,
    ):
        """Return S and S/m for an oriented reciprocal plane. Layer repeat in ångström."""
        from .gxtb_ase import Bohr

        feature = "get_hall_conductivity"
        numbers, positions, cell = self._periodic_arrays(atoms, feature)
        grid = self._grid_for(feature, replication, self.dfpt_replication)
        return self._record(
            hall_conductivity(
                numbers,
                positions,
                cell,
                replication=grid,
                plane=plane,
                offset=offset,
                mesh=mesh,
                repeat_distance_bohr=repeat_distance_angstrom / Bohr,
                spin=spin,
                charge=self.charge,
                uhf=self.uhf,
                params=self.params,
                **self._scf_conditions(periodic=True, derived=feature),
            )
        )
