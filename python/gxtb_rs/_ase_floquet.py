# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of gxtb-rs.
# Equations, conventions and primary sources are listed in docs/floquet-validation.md.
"""Frozen-Fock Floquet response on an ASE molecular structure."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from . import _ase_units as _au
from ._ase_context import CalculatorContext
from ._ase_floquet_optimization import FloquetOptimizationMethods
from ._floquet_response import floquet_nonlinear
from ._floquet_surfaces import floquet_hessian, floquet_path
from ._native_floquet import (
    floquet_dynamics,
    floquet_geometry,
    floquet_multitone,
    floquet_scc,
    floquet_spectrum,
)


class FloquetMethods(FloquetOptimizationMethods):
    """Monochromatic field response for molecular singlets."""

    @_au.ase_result(
        (_au._ENERGY, "quasienergies frozen_surface_energy"),
        (_au._HESSIAN, "quasienergy_hessian frozen_surface_hessian"),
        (_au._GRADIENT, "quasienergy_gradient frozen_surface_gradient"),
        (_au._AREA, "alpha_gradient"),
        (_au._BETA_GRADIENT, "beta_shg_gradient"),
        (_au._GAMMA_GRADIENT, "gamma_thg_gradient"),
    )
    def get_floquet_hessian(
        self: CalculatorContext,
        omega: float,
        field: float,
        polarization: ArrayLike = (0.0, 0.0, 1.0),
        *,
        atoms: Any = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Return the analytic Cartesian frozen-surface and occupied-branch Hessians in eV/angstrom²."""
        atoms = self._resolve_atoms(atoms)
        numbers, positions = self._molecular_arrays(atoms, "get_floquet_hessian")
        options = dict(self._scf_conditions(derived="get_floquet_hessian"))
        options.update(kwargs)
        return self._record(
            floquet_hessian(
                numbers,
                positions,
                omega,
                field,
                polarization,
                charge=self.charge,
                uhf=self.uhf,
                params=self.params,
                **options,
            )
        )

    @_au.ase_result(
        (
            _au._ENERGY,
            "energy quasienergies unwrapped_quasienergies frozen_surface_energy total_quasienergy "
            "reference_total_energy max_fock_change",
        ),
        (
            _au._GRADIENT,
            "tangent_gradient gradient quasienergy_gradient reference_energy_gradient "
            "frozen_surface_gradient nuclear_gradient nuclear_forces",
        ),
        (
            _au._HESSIAN,
            "tangent_curvature curvature quasienergy_curvature reference_energy_curvature "
            "frozen_surface_curvature nuclear_hessian",
        ),
        (_au._DIPOLE, "harmonics harmonics_real harmonics_imag rt_harmonics rt_harmonics_real rt_harmonics_imag"),
        (_au._AREA, "alpha_gradient"),
        (_au._BETA_GRADIENT, "beta_shg_gradient"),
        (_au._GAMMA_GRADIENT, "gamma_thg_gradient"),
    )
    def get_floquet_path(
        self: CalculatorContext,
        images: Sequence[Any],
        tangents: ArrayLike,
        omega: float,
        field: float,
        polarization: ArrayLike = (0.0, 0.0, 1.0),
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Evaluate supplied ASE geometries with dimensionless tangents dR/ds, in eV and angstrom."""
        if not len(images):
            raise ValueError("a Floquet path needs at least one molecular geometry")
        geometries = []
        numbers, first = self._molecular_arrays(images[0], "get_floquet_path")
        geometries.append(first)
        for atoms in images[1:]:
            z, r = self._molecular_arrays(atoms, "get_floquet_path")
            if not np.array_equal(numbers, z):
                raise ValueError(
                    "all Floquet path images must have identical atomic numbers and ordering"
                )
            geometries.append(r)
        options = dict(self._scf_conditions(derived="get_floquet_path"))
        options.update(kwargs)
        return self._record(
            floquet_path(
                numbers,
                geometries,
                tangents,
                omega,
                field,
                polarization,
                charge=self.charge,
                uhf=self.uhf,
                params=self.params,
                **options,
            )
        )

    @_au.ase_result(
        (_au._ENERGY, "total_quasienergy reference_total_energy quasienergies max_fock_change"),
        (_au._GRADIENT, "nuclear_gradient nuclear_forces"),
        (_au._HESSIAN, "nuclear_hessian"),
        (_au._DIPOLE, "harmonics harmonics_real harmonics_imag rt_harmonics rt_harmonics_real rt_harmonics_imag"),
    )
    def get_floquet_scc(
        self: CalculatorContext,
        omega: float,
        field: float,
        polarization: ArrayLike = (0.0, 0.0, 1.0),
        *,
        atoms: Any = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Solve the self-consistent periodic molecular density and return its residual and harmonics.

        ``omega`` and ``field`` are in atomic units."""
        atoms = self._resolve_atoms(atoms)
        numbers, positions = self._molecular_arrays(atoms, "get_floquet_scc")
        options = dict(self._scf_conditions(derived="get_floquet_scc"))
        options.update(kwargs)
        return self._record(
            floquet_scc(
                numbers,
                positions,
                omega,
                field,
                polarization,
                charge=self.charge,
                uhf=self.uhf,
                params=self.params,
                **options,
            )
        )

    @_au.ase_result(
        (_au._FIELD, "amplitudes"),
        (_au._VOLUME, "alpha"),
        (_au._BETA, "beta_rectification beta_shg"),
        (_au._GAMMA, "gamma_kerr gamma_thg"),
    )
    def get_floquet_nonlinear(
        self: CalculatorContext,
        omega: float,
        amplitudes: ArrayLike,
        polarization: ArrayLike = (0.0, 0.0, 1.0),
        *,
        atoms: Any = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Separate alpha, optical rectification, SHG, Kerr and THG for the incident polarization.

        ``omega`` and ``amplitudes`` are in atomic units."""
        atoms = self._resolve_atoms(atoms)
        numbers, positions = self._molecular_arrays(atoms, "get_floquet_nonlinear")
        options = dict(self._scf_conditions(derived="get_floquet_nonlinear"))
        options.update(kwargs)
        return self._record(
            floquet_nonlinear(
                numbers,
                positions,
                omega,
                amplitudes,
                polarization,
                charge=self.charge,
                uhf=self.uhf,
                params=self.params,
                **options,
            )
        )

    @_au.ase_result(
        (_au._ENERGY, "quasienergies frozen_surface_energy"),
        (_au._GRADIENT, "quasienergy_gradient reference_energy_gradient frozen_surface_gradient"),
        (_au._HESSIAN, "quasienergy_curvature reference_energy_curvature frozen_surface_curvature"),
        (_au._AREA, "alpha_gradient"),
        (_au._BETA_GRADIENT, "beta_shg_gradient"),
        (_au._GAMMA_GRADIENT, "gamma_thg_gradient"),
    )
    def get_floquet_geometry(
        self: CalculatorContext,
        pattern: ArrayLike,
        omega: float,
        field: float,
        polarization: ArrayLike = (0.0, 0.0, 1.0),
        *,
        atoms: Any = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Project quasienergy and multiphoton response derivatives along a Cartesian nuclear pattern.

        ``omega`` and ``field`` are in atomic units."""
        atoms = self._resolve_atoms(atoms)
        numbers, positions = self._molecular_arrays(atoms, "get_floquet_geometry")
        options = dict(self._scf_conditions(derived="get_floquet_geometry"))
        options.update(kwargs)
        return self._record(
            floquet_geometry(
                numbers,
                positions,
                pattern,
                omega,
                field,
                polarization,
                charge=self.charge,
                uhf=self.uhf,
                params=self.params,
                **options,
            )
        )

    @_au.ase_result(
        (_au._ENERGY, "quasienergies quasienergy_shifts all_quasienergies field_free_energies"),
        (_au._DIPOLE, "harmonics harmonics_real harmonics_imag rectified_dipole"),
    )
    def get_floquet_multitone(
        self: CalculatorContext,
        fundamental: float,
        frequencies: ArrayLike,
        fields: ArrayLike,
        polarizations: ArrayLike,
        *,
        atoms: Any = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Return stationary multi-frequency harmonics and sideband mixing with energies in eV and dipoles in e angstrom."""
        atoms = self._resolve_atoms(atoms)
        numbers, positions = self._molecular_arrays(atoms, "get_floquet_multitone")
        options = dict(self._scf_conditions(derived="get_floquet_multitone"))
        options.update(kwargs)
        return self._record(
            floquet_multitone(
                numbers,
                positions,
                fundamental,
                frequencies,
                fields,
                polarizations,
                charge=self.charge,
                uhf=self.uhf,
                params=self.params,
                **options,
            )
        )

    @_au.ase_result(
        (_au._ENERGY, "analysis_frequencies"),
        (_au._DIPOLE, "dipoles harmonics harmonics_real harmonics_imag"),
    )
    def get_floquet_dynamics(
        self: CalculatorContext,
        frequencies: ArrayLike,
        fields: ArrayLike,
        polarizations: ArrayLike,
        *,
        duration: float,
        steps: int,
        atoms: Any = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Return time-dependent populations and dipoles for a prepared molecule.

        ``frequencies``, ``fields`` and ``duration`` are in atomic units."""
        atoms = self._resolve_atoms(atoms)
        numbers, positions = self._molecular_arrays(atoms, "get_floquet_dynamics")
        options = dict(self._scf_conditions(derived="get_floquet_dynamics"))
        options.update(kwargs)
        return self._record(
            floquet_dynamics(
                numbers,
                positions,
                frequencies,
                fields,
                polarizations,
                duration=duration,
                steps=steps,
                charge=self.charge,
                uhf=self.uhf,
                params=self.params,
                **options,
            )
        )

    @_au.ase_result(
        (_au._ENERGY, "quasienergies quasienergy_shifts all_quasienergies field_free_energies"),
        (_au._DIPOLE, "harmonics harmonics_real harmonics_imag rectified_dipole"),
    )
    def get_floquet_spectrum(
        self: CalculatorContext,
        omega: float,
        field: float,
        atoms: Any = None,
        polarization: ArrayLike = (0.0, 0.0, 1.0),
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Return dressed orbitals with energies in eV and electronic dipole harmonics in e angstrom."""
        atoms = self._resolve_atoms(atoms)
        numbers, positions = self._molecular_arrays(atoms, "get_floquet_spectrum")
        options = dict(self._scf_conditions(derived="get_floquet_spectrum"))
        options.update(kwargs)
        return self._record(
            floquet_spectrum(
                numbers,
                positions,
                omega,
                field,
                polarization,
                charge=self.charge,
                uhf=self.uhf,
                params=self.params,
                **options,
            )
        )
