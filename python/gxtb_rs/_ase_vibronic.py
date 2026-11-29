# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of gxtb-rs.
"""Vibronic absorption on ASE structures."""

import numpy as np

from . import _ase_units as _au
from ._ase_context import CalculatorContext
from ._native_vibronic import vibronic_absorption


class AbsorptionMethods:
    """Molecular thermal and Herzberg–Teller absorption."""

    @_au.ase_result(
        suffixes=True,
    )
    def get_vibronic_absorption(
        self: CalculatorContext, excited_atoms, origin_cm, atoms=None, **kwargs
    ):
        """Compute the electronic absorption band of two ASE geometries in ångström."""
        from .gxtb_ase import Bohr

        name = "get_vibronic_absorption"
        numbers, positions = self._molecular_arrays(atoms, name)
        if hasattr(excited_atoms, "get_positions"):
            excited_numbers, coordinates = self._molecular_arrays(excited_atoms, name)
            if not np.array_equal(numbers, excited_numbers):
                raise ValueError(
                    "vibronic absorption requires the same ordered elements"
                )
        else:
            coordinates = np.asarray(excited_atoms, dtype=float) / Bohr
        if coordinates.shape != positions.shape or not np.isfinite(coordinates).all():
            raise ValueError("excited positions must be a finite (N, 3) array")
        return self._record(
            vibronic_absorption(
                numbers,
                positions,
                coordinates,
                origin_cm,
                params=self.params,
                charge=self.charge,
                uhf=self.uhf,
                **self._scf_conditions(derived=name),
                **kwargs,
            )
        )
