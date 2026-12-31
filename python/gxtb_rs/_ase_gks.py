# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of gxtb-rs.
"""Noncollinear spinor g-xTB on ASE structures."""

from __future__ import annotations

from collections.abc import Sequence

from . import _ase_units as _au
from . import gxtb_native
from ._ase_context import CalculatorContext


class GksMethods:
    """Access the native spinor reference and its Cartesian derivatives."""

    @_au.ase_result(
        (_au._ENERGY, "energy energy_electronic free_energy electronic_energy electronic_entropy entropy_term band_energies orbital_energies chemical_potential electronic_kt thermal_stability_floor smallest_orbital_curvature max_abs hermiticity_residual"),
        (_au._GRADIENT, "gradient"),
        (_au._HESSIAN, "hessian hessian_asymmetry"),
        (_au._STRESS, "stress"),
        (_au._DIPOLE, "dipole"),
        (_au._VOLUME, "polarizability"),
    )
    def get_gks(
        self: CalculatorContext,
        atoms=None,
        *,
        order: int = 0,
        spin_rotations: Sequence[Sequence[float]] | None = None,
        spin_weights: bool = False,
        soc_zeta: dict[tuple[int, int], float] | None = None,
        soc_provenance: str | None = None,
        soc_model: str | None = None,
        kpoints: Sequence[int] | None = None,
        stress: bool = False,
        follow_instabilities: bool = False,
    ):
        """Return spinor energy and optional analytic derivatives in eV and angstrom.

        Order 0 returns the energy, order 1 adds the Cartesian gradient, and
        order 2 adds the Hessian. Spin rotations specify (x, y, z, degrees)
        in atom order. They select the initial spin texture.
        With spin_weights=True, project the determinant or the fixed-number
        Fermi sector onto total-spin multiplets of the full finite system.
        A positive electronic temperature selects Fermi occupations. The
        gradient and Hessian then differentiate the reported free energy.
        Supply either an on-site SOC table with its provenance or a named
        SOC model to include spin–orbit coupling self-consistently.
        Periodic structures use a full Gamma-centered grid. The periodic
        axes come from the Atoms object and extensive observables are per
        input cell. An explicit kpoints value overrides the calculator grid.

        A periodic structure takes stress=True for the analytic stress in
        eV/angstrom^3. A molecule reports its dipole moment, and its Hessian
        brings the frequencies in cm^-1, the IR intensities in km/mol, the
        static polarizability and the atomic polar tensors (apt, in e). The
        frequencies use the masses set on the Atoms object.
        With follow_instabilities=True, a stationary point with a negative
        second variation is followed to a lower one. The result then has
        lowest_curvature (in hartree at zero temperature, dimensionless at a
        finite one) and instabilities_followed.
        The calculator's solvent and cpcmx settings apply to molecules.
        """
        structure = self._resolve_atoms(atoms)
        periodic = {}
        if structure.pbc.any():
            from .gxtb_ase import Bohr

            numbers = structure.get_atomic_numbers()
            positions = structure.get_positions() / Bohr
            periodic = {
                "cell": structure.cell.array / Bohr,
                "pbc": structure.pbc.tolist(),
                "kpoints": self._kpoints_argument() if kpoints is None else kpoints,
            }
        else:
            numbers, positions = self._molecular_arrays(structure, "get_gks")
            if kpoints is not None or self._kpoints_argument() is not None:
                raise ValueError("get_gks kpoints requires a periodic Atoms object")
        return self._record(gxtb_native.gks(
            numbers,
            positions,
            order=order,
            spin_rotations=spin_rotations,
            spin_weights=spin_weights,
            soc_zeta=soc_zeta,
            soc_provenance=soc_provenance,
            soc_model=soc_model,
            charge=self.charge,
            uhf=self.uhf,
            params=self.params,
            efield=self.efield,
            stress=stress,
            follow_instabilities=follow_instabilities,
            masses=structure.get_masses() if structure.has("masses") else None,
            **periodic,
            **self._scf_conditions(derived="get_gks", allow_field=True),
        ))

    @_au.ase_result(
        ((0, -3, "atomic units of magnetic moment per angstrom^3"), "magnetization"),
        suffixes=True,
    )
    def get_gks_orbital_magnetization(
        self: CalculatorContext,
        atoms=None,
        *,
        spin_rotations: Sequence[Sequence[float]] | None = None,
        soc_zeta: dict[tuple[int, int], float] | None = None,
        soc_provenance: str | None = None,
        soc_model: str | None = None,
        kpoints: Sequence[int] | None = None,
        chemical_potential: float | None = None,
    ):
        """Return projected orbital magnetization of a bulk spinor insulator.

        The moment is reported per cubic angstrom, in atomic units of magnetic moment. The
        optional chemical potential in Hartree defaults to the gap midpoint.
        The bulk Atoms object and calculator specify the electronic state,
        with optional spin rotations and on-site SOC parameters as in get_gks.
        """
        numbers, positions, cell = self._periodic_arrays(atoms, "get_gks_orbital_magnetization")
        grid = self._kpoints_argument() if kpoints is None else kpoints
        return self._record(gxtb_native.gks_orbital_magnetization(
            numbers,
            positions,
            cell,
            spin_rotations=spin_rotations,
            soc_zeta=soc_zeta,
            soc_provenance=soc_provenance,
            soc_model=soc_model,
            kpoints=grid,
            chemical_potential=chemical_potential,
            charge=self.charge,
            uhf=self.uhf,
            params=self.params,
            **self._scf_conditions(periodic=True, derived="get_gks_orbital_magnetization"),
        ))
