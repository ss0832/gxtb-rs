# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of gxtb-rs.
# Equations, conventions and primary sources are listed in docs/floquet-validation.md.
"""ASE units and fixed Cartesian constraints for driven molecular geometry optimization."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from ._ase_context import CalculatorContext
from ._floquet_optimization import floquet_surface, optimize_floquet


def _ase_units(result: dict[str, Any]) -> dict[str, Any]:
    from ase.units import Hartree

    from .gxtb_ase import Bohr

    for key in ("energy", "quasienergies"):
        result[key] = result[key] * Hartree
    for key in ("forces", "gradient"):
        result[key] = result[key] * Hartree / Bohr
    result["hessian"] = result["hessian"] * Hartree / Bohr**2
    if "positions" in result:
        result["positions"] = result["positions"] * Bohr
    for point in result.get("history", []):
        point["energy"] *= Hartree
        point["quasienergies"] *= Hartree
        point["positions"] *= Bohr
        point["max_force"] *= Hartree / Bohr
        point["lowest_curvature"] *= Hartree / Bohr**2
    result["units"] = {
        "energy": "eV",
        "positions": "angstrom",
        "forces": "eV/angstrom",
        "hessian": "eV/angstrom^2",
    }
    return result


class FloquetOptimizationMethods:
    """Energy, forces, curvature and overlap-tracked molecular optimization for a driven state."""

    def get_floquet_surface(
        self: CalculatorContext,
        omega: float,
        field: float,
        polarization: ArrayLike = (0.0, 0.0, 1.0),
        *,
        atoms: Any = None,
        surface: str = "frozen_total",
        orbital: int | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Return energy (eV), forces (eV/Å) and Cartesian Hessian (eV/Å²)."""
        atoms = self._resolve_atoms(atoms)
        numbers, positions = self._molecular_arrays(atoms, "get_floquet_surface")
        options = dict(self._scf_conditions(derived="get_floquet_surface"))
        options.update(kwargs)
        result = floquet_surface(
            numbers,
            positions,
            omega,
            field,
            polarization,
            surface=surface,
            orbital=orbital,
            charge=self.charge,
            uhf=self.uhf,
            params=self.params,
            **options,
        )
        return self._record(_ase_units(result))

    def optimize_floquet(
        self: CalculatorContext,
        omega: float,
        field: float,
        polarization: ArrayLike = (0.0, 0.0, 1.0),
        *,
        atoms: Any = None,
        surface: str = "frozen_total",
        orbital: int | None = None,
        fmax: float = 0.02,
        maxstep: float = 0.1,
        steps: int = 100,
        minimum_overlap: float = 0.8,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Optimize a copy of the supplied ASE structure using analytic first and second derivatives.

        fmax is in eV/Å and maxstep in Å. The returned Atoms and accepted-step history
        give geometries, unwrapped energies, force norms, photon shifts and state overlaps.
        Supports fixed atoms and fixed Cartesian components.
        """
        from ase.constraints import FixAtoms, FixCartesian
        from ase.units import Hartree

        from .gxtb_ase import Bohr

        atoms = self._resolve_atoms(atoms)
        numbers, positions = self._molecular_arrays(atoms, "optimize_floquet")
        free = np.ones_like(positions, dtype=bool)
        for constraint in atoms.constraints:
            if isinstance(constraint, FixAtoms):
                free[constraint.get_indices()] = False
            elif isinstance(constraint, FixCartesian):
                free[constraint.get_indices()] &= ~np.asarray(
                    constraint.mask, dtype=bool
                )
            else:
                raise NotImplementedError(
                    "the analytic optimizer supports FixAtoms and FixCartesian constraints"
                )
        options = dict(self._scf_conditions(derived="optimize_floquet"))
        options.update(kwargs)
        result = optimize_floquet(
            numbers,
            positions,
            omega,
            field,
            polarization,
            surface=surface,
            orbital=orbital,
            force_tolerance=fmax * Bohr / Hartree,
            max_displacement=maxstep / Bohr,
            max_steps=steps,
            minimum_overlap=minimum_overlap,
            free_coordinates=free,
            charge=self.charge,
            uhf=self.uhf,
            params=self.params,
            **options,
        )
        result = _ase_units(result)
        structure = deepcopy(atoms.todict())
        structure["positions"] = result["positions"].copy()
        if atoms.constraints:
            structure["constraints"] = [c.todict() for c in atoms.constraints]
        result["atoms"] = type(atoms).fromdict(structure)
        return self._record(result)
