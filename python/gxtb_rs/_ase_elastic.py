# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of gxtb-rs.
"""ASE properties for elasticity, strain response and equations of state."""

from __future__ import annotations

from . import _ase_units as _au
from . import gxtb_native
from ._ase_context import CalculatorContext


class ElasticMethods:
    """Elastic and thermodynamic properties of periodic material."""

    @_au.ase_result(
        (_au._STRESS, "voigt bulk_modulus base_stress symmetry_deviation cauchy_violation interchange_asymmetry clamped frozen response internal_strain_correction"),
        (_au._HESSIAN, "hessian_acoustic_residual"),
        (_au._GRADIENT, "internal_strain internal_strain_acoustic_residual"),
    )
    def get_elastic_constants(
        self: CalculatorContext,
        atoms=None,
        relax_ions=False,
        strain_step=None,
        finite_difference=False, **response_controls):
        """Elastic constants: 'voigt' in Eh/bohr**3 and 'voigt_gpa' in GPa.

        Engineering-shear Voigt convention. The DEFAULT route is the ANALYTIC
        2n+1 tensor (design §7 (strain response)): six Voigt strain CPHF solves, no finite
        difference in the value, with the measured 'interchange_asymmetry'
        beside it. ``finite_difference=True`` -- and any configuration the
        analytic route refuses by name (an external field,
        solvation, a finite etemp, the iterated basis) -- takes the central
        difference of the analytic stress instead, with 'route_reason' saying
        which. ``relax_ions=True`` gives the relaxed-ion tensor. Periodic
        only.
        """
        numbers, positions, cell = self._periodic_arrays(atoms, "get_elastic_constants")
        extra: dict[str, object] = {} if strain_step is None else {"strain_step": float(strain_step)}
        return self._record(gxtb_native.elastic_constants(
            numbers,
            positions,
            cell,
            kpoints=self._kpoints_argument(),
            charge=self.charge,
            uhf=self.uhf,
            params=self.params,
            relax_ions=bool(relax_ions),
            finite_difference=bool(finite_difference),
            **extra,
            **self._response_conditions(**response_controls),
            **self._scf_conditions(periodic=True, allow_nn=True),
        ))


    @_au.ase_result(
        (_au._STRESS, "voigt permutation_asymmetry rotational_residual"),
    )
    def get_third_order_elastic_constants(self: CalculatorContext, atoms=None, strain_step=None,
                                          route=None):
        """Third-order elastic constants C3_abc (Eh/bohr**3 and GPa).

        EXPERIMENTAL, ENGINEERING strain -- NOT Brugger constants. Periodic
        only. Two routes, and ``result["route"]`` says which one ran:

        * ``route="analytic"`` -- the 2n+1 third derivative on six strain CPHF
          legs, no strain step; ``result["rotational_residual"]`` is then None
          (NOT MEASURED, not zero) and ``strain_step`` is refused.
        * ``route="stress-differences"`` (default) -- 73 stress SCFs through
          the symmetric probe T = (1/V0) dE/de.

        Check ``result["warnings"]`` and ``result["provenance"]``.
        """
        numbers, positions, cell = self._periodic_arrays(
            atoms, "get_third_order_elastic_constants"
        )
        extra: dict[str, object] = {} if strain_step is None else {"strain_step": float(strain_step)}
        if route is not None:
            extra["route"] = str(route)
        return self._record(gxtb_native.third_order_elastic_constants(
            numbers,
            positions,
            cell,
            kpoints=self._kpoints_argument(),
            charge=self.charge,
            uhf=self.uhf,
            params=self.params,
            **extra,
            **self._scf_conditions(periodic=True, allow_nn=True),
        ))


    @_au.ase_result(
        (_au._STRESS, "voigt permutation_asymmetry rotational_residual"),
    )
    def get_fourth_order_elastic_constants(self: CalculatorContext, atoms=None, strain_step=None,
                                           route=None):
        """Fourth-order elastic constants C4_abcd (Eh/bohr**3).

        The default route uses 244 displaced stresses. Its third difference
        amplifies the stress noise floor by 1/h**3.
        ``route="analytic"`` uses the pure-strain 2n+2 response of a restricted
        periodic reference. The report identifies the derivative provenance
        and displaced stress count.
        """
        numbers, positions, cell = self._periodic_arrays(
            atoms, "get_fourth_order_elastic_constants"
        )
        extra: dict[str, object] = {} if strain_step is None else {"strain_step": float(strain_step)}
        if route is not None:
            extra["route"] = str(route)
        return self._record(gxtb_native.fourth_order_elastic_constants(
            numbers,
            positions,
            cell,
            kpoints=self._kpoints_argument(),
            charge=self.charge,
            uhf=self.uhf,
            params=self.params,
            **extra,
            **self._scf_conditions(periodic=True, allow_nn=True),
        ))


    @_au.ase_result(
        (_au._STRESS, "voigt stability_eigenvalues symmetry_deviation bulk_voigt bulk_reuss bulk_hill shear_voigt shear_reuss shear_hill young"),
    )
    def get_elastic_moduli(self: CalculatorContext, atoms=None, relax_ions=False, strain_step=None,
                           finite_difference=False, **response_controls):
        """Born stability, Voigt/Reuss/Hill moduli, anisotropy and velocities.

        CHECK ``result["stable"]`` FIRST: when the Born criteria fail,
        ``result["moduli"]`` and ``result["acoustic"]`` are None rather than
        numbers, because an unstable cell lowers its energy under some strain
        and a modulus for it has no referent. Moduli in Hartree/bohr^3 (with
        ``*_gpa`` companions), velocities in m/s, the Debye temperature in K.
        Periodic only.

        ``result["route"]`` names WHICH tensor the averages were built from:
        the ANALYTIC 2n+1 second derivative ``C_IJ = (1/V) d2E/deps_I deps_J``
        by default, or the finite-difference stress cross gate
        ``B_IJ = dsigma_I/deps_J`` under ``finite_difference=True`` or when the
        analytic route is blocked (the blocker is named). They are DIFFERENT
        OBJECTS at a cell that is not relaxed -- they differ by the base stress
        -- so the route is part of the answer, not a detail: on the Gamma-only
        2-atom NaCl cell at a = 5.6 A the analytic route gives
        ``C44 = +1.198`` GPa and the finite-difference one ``B44 = -11.542``
        GPa, i.e. a shear instability the energy Hessian does not have.
        """
        numbers, positions, cell = self._periodic_arrays(atoms, "get_elastic_moduli")
        return self._record(gxtb_native.elastic_moduli(
            numbers,
            positions,
            cell,
            kpoints=self._kpoints_argument(),
            relax_ions=bool(relax_ions),
            strain_step=strain_step,
            finite_difference=bool(finite_difference),
            charge=self.charge,
            uhf=self.uhf,
            params=self.params,
            **self._response_conditions(**response_controls),
            **self._scf_conditions(periodic=True, allow_nn=True),
        ))


    @_au.ase_result(
        (_au._VOLUME, "volume"),
    )
    def get_electrostriction(self: CalculatorContext, atoms=None, replication=None, route=None,
                             strain_step=None, columns=None,
                             rotation_probe=None):
        """Electrostriction: the strain derivative of eps_inf. Periodic.

        This is a LABELLED finite difference -- exactly one of the three
        derivatives of the (eps, F, F) tuple is numerical -- and
        ``result["provenance"]`` says so. ``route="analytic"`` is a TYPED
        REFUSAL naming what is missing: the analytic field slot is
        molecular-only because under PBC the uniform field is a d/dk
        perturbation, while the strain slot needs a cell.

        Conventions are on every result and in ``result["messages"]``: the
        affine strain with FRACTIONAL coordinates fixed, CONV-VOIGT
        engineering shears, ``eps_inf`` and never ``eps_0``, and the
        ``(1/4pi) d eps / d eps`` convention rather than the fixed-volume
        polarizability one (``result["polarizability_convention"]`` is the
        exact conversion).

        ``result["minor_symmetry"]`` is EXACTLY zero by construction and is
        reported rather than asserted; pass ``rotation_probe="yz"`` (or
        ``"xz"``/``"xy"``) for the antisymmetric-deformation measurement that
        makes it non-vacuous.
        """
        numbers, positions, cell = self._periodic_arrays(
            atoms, "get_electrostriction"
        )
        grid = self._grid_for("get_electrostriction", replication, self.phonon_replication)
        extra: dict[str, object] = {}
        if route is not None:
            extra["route"] = str(route)
        if strain_step is not None:
            extra["strain_step"] = float(strain_step)
        if columns is not None:
            extra["columns"] = [str(name) for name in columns]
        if rotation_probe is not None:
            extra["rotation_probe"] = str(rotation_probe)
        return self._record(gxtb_native.electrostriction(
            numbers,
            positions,
            cell,
            replication=[int(n) for n in grid],
            charge=self.charge,
            uhf=self.uhf,
            params=self.params,
            **extra,
            **self._scf_conditions(periodic=True, allow_nn=True),
        ))


    @_au.ase_result(
        (_au._VOLUME, "volume"),
        (_au._LENGTH, "worst_relaxation_displacement"),
        (_au._POLARIZATION, "clamped improper_route tensor relaxed"),
    )
    def get_piezo_higher(self: CalculatorContext, atoms=None, replication=None, route=None,
                         inner_step=None, outer_step=None, columns=None,
                         directions=None, relax_ions=False,
                         electrostriction_replication=None):
        """d e / d eps, and d e / d F when an electrostriction grid is given.

        CLAMPED and RELAXED ion are separate keys and are never summed:
        ``result["clamped"]`` is what a calculation that forgets the internal
        relaxation returns, ``result["relaxed"]`` is the measurable one. With
        ``relax_ions=True`` every strained corner is relaxed at FIXED CELL
        first, because ``du/dv = -Phi^+ Lambda`` is an equilibrium identity
        and a strained corner is not at equilibrium until relaxed.

        ``outer_step`` defaults to ``6.4e-2``, far coarser than any other
        strain step here, and the reason is MEASURED: this stencil differences
        a quantity that is itself a central difference, so ``e`` carries a
        step-like floor that the outer difference divides by ``2h``. Read
        ``result["status_census"]`` (arbitrated / converged / UNARBITRATED)
        and ``result["ratio_windows"]`` before reading the tensor.

        ``electrostriction_replication`` adds ``result["field_derivative"]``
        at fixed Cartesian electric field, including electrostriction, volume
        and signed polarization transport contributions.

        ``inner_step`` and ``outer_step`` are strains (no unit).
        """
        numbers, positions, cell = self._periodic_arrays(atoms, "get_piezo_higher")
        grid = self._grid_for("get_piezo_higher", replication, self.phonon_replication)
        extra: dict[str, object] = {}
        if route is not None:
            extra["route"] = str(route)
        if inner_step is not None:
            extra["inner_step"] = float(inner_step)
        if outer_step is not None:
            extra["outer_step"] = float(outer_step)
        if columns is not None:
            extra["columns"] = [str(name) for name in columns]
        if directions is not None:
            extra["directions"] = [str(name) for name in directions]
        if electrostriction_replication is not None:
            extra["electrostriction_replication"] = [
                int(n) for n in electrostriction_replication
            ]
        return self._record(gxtb_native.piezo_higher(
            numbers,
            positions,
            cell,
            replication=[int(n) for n in grid],
            relax_ions=bool(relax_ions),
            charge=self.charge,
            uhf=self.uhf,
            params=self.params,
            **extra,
            **self._scf_conditions(periodic=True, allow_nn=True),
        ))


    @_au.ase_result(
        (_au._VOLUME, "volume volumes"),
        (_au._ENERGY, "static_energy zero_point_energy vibrational_free_energy entropy heat_capacity free_energy heat_capacity_v heat_capacity_p cp_minus_cv fit_residual_rms"),
        (_au._STRESS, "bulk_modulus"),
    )
    def get_quasi_harmonic(self: CalculatorContext, atoms=None, replication=None, scales=None,
                           temperatures=None, form=None):
        """Quasi-harmonic thermal expansion: V(T), alpha_V(T), B_T(T), C_p - C_v.

        COST: one analytic supercell Hessian PER SAMPLED VOLUME on the BvK
        torus (``replication`` defaults to the calculator's
        ``phonon_replication``).

        ``alpha_V`` is the thermodynamic identity ``(dS/dV)_T / B_T``, not a
        temperature difference of ``V(T)``, and both ingredients come from
        stated fits whose residuals are on every row.

        Read ``volume_diagnostics`` for each child solver's convergence,
        warnings and refusal reason. Only stable, converged volumes enter a
        fit. ``refused_volumes`` contains the imaginary frequencies, and
        ``refused_temperatures`` explains unsuccessful minima. ``temperatures``
        are in kelvin. Requires 3D PBC.
        """
        numbers, positions, cell = self._periodic_arrays(atoms, "get_quasi_harmonic")
        grid = self.phonon_replication if replication is None else replication
        extra: dict[str, object] = {}
        if scales is not None:
            extra["scales"] = [float(v) for v in scales]
        if temperatures is not None:
            extra["temperatures"] = [float(v) for v in temperatures]
        if form is not None:
            extra["form"] = str(form)
        return self._record(gxtb_native.quasi_harmonic(
            numbers,
            positions,
            cell,
            replication=[int(n) for n in grid],
            charge=self.charge,
            uhf=self.uhf,
            params=self.params,
            **extra,
            **self._scf_conditions(periodic=True, allow_nn=True),
        ))


    @_au.ase_result(
        (_au._STRESS, "base_stress_max base_stress stiffness_max stiffness degeneracy_gap"),
    )
    def get_christoffel_velocities(self: CalculatorContext, atoms=None, relax_ions=False,
                                   strain_step=None, finite_difference=False,
                                   polar_samples=None, directions=None,
                                   strain=None, **response_controls):
        """Direction-resolved acoustic changes and the anisotropic Debye temperature.

        The source records the elastic route, ion treatment and stress scale.
        The current-cell wave operator includes the reference Cauchy stress.

        Quasi-longitudinal is MEASURED from ``|p.n|``, not taken to be the
        largest eigenvalue; ``fastest_is_quasi_longitudinal`` says when the two
        disagree. A non-positive Christoffel eigenvalue leaves that branch's
        ``velocity_m_per_s`` None and the sphere's ``averages`` None -- an
        unstable direction is reported, never clamped.

        The optional strain contains the engineering components xx, yy, zz,
        yz, xz, xy. The calculation uses the deformed cell and mass density.
        """
        numbers, positions, cell = self._periodic_arrays(
            atoms, "get_christoffel_velocities"
        )
        extra: dict[str, object] = {}
        if polar_samples is not None:
            extra["polar_samples"] = int(polar_samples)
        if directions is not None:
            extra["directions"] = [[float(v) for v in axis] for axis in directions]
        if strain is not None:
            extra["strain"] = [float(v) for v in strain]
        return self._record(gxtb_native.christoffel_velocities(
            numbers,
            positions,
            cell,
            kpoints=self._kpoints_argument(),
            relax_ions=bool(relax_ions),
            strain_step=strain_step,
            finite_difference=bool(finite_difference),
            charge=self.charge,
            uhf=self.uhf,
            params=self.params,
            **extra,
            **self._response_conditions(**response_controls),
            **self._scf_conditions(periodic=True, allow_nn=True),
        ))


    @_au.ase_result(
        (_au._VOLUME, "v0 volumes"),
        (_au._ENERGY, "e0 energies residual_rms"),
        (_au._STRESS, "b0 b0_spread"),
    )
    def get_equation_of_state(self: CalculatorContext, atoms=None, scales=None):
        """E(V) over an isotropic volume scan, fitted to two closed forms.

        Quote ``result["b0_spread_gpa"]`` as the error bar on B0 -- the
        Birch-Murnaghan and Vinet forms extrapolate differently and their
        disagreement is the honest uncertainty, whereas either fit's residual
        only says how well it describes the points it was given. Volumes in
        bohr^3 and energies in Hartree. Periodic only.
        """
        numbers, positions, cell = self._periodic_arrays(atoms, "get_equation_of_state")
        return self._record(gxtb_native.equation_of_state(
            numbers,
            positions,
            cell,
            kpoints=self._kpoints_argument(),
            scales=scales,
            charge=self.charge,
            uhf=self.uhf,
            params=self.params,
            **self._scf_conditions(periodic=True, allow_nn=True),
        ))


    @_au.ase_result(
        (_au._VOLUME, "volume"),
        (_au._POLARIZATION, "clamped phase_leg aes_leg improper convective route_deviation relaxed relaxed_correction polarization polarization_quantum"),
        (_au._GRADIENT, "residual_force"),
    )
    def get_piezoelectric_tensor(
        self: CalculatorContext,
        atoms=None,
        replication=None,
        strain_step=None,
        relax_ions=False,
        strain_charge=False,
        columns=None,
    ):
        """PROPER piezoelectric tensor e (the piezoelectric response), ATOMIC UNITS.

        ``result["clamped"]`` is (3, 6) in e/bohr**2 -- polarization rows
        ``alpha = x, y, z``, Voigt strain columns ``I = xx, yy, zz, yz, xz,
        xy`` in the ENGINEERING amplitude convention -- and
        ``result["clamped_c_per_m2"]`` is the same tensor in C/m**2. With
        ``strain_charge=True`` the strain-charge tensor d = e*C^-1 comes back
        as well, in ``result["strain_charge_pc_per_n"]`` (pC/N).

        The route is the strain finite difference of the REDUCED Berry phase
        plus the AES atomic-dipole leg, and the two legs are returned
        separately ('phase_leg', 'aes_leg') because a route that DROPS the AES
        leg still passes every symmetry gate. 'improper', 'convective' and
        'route_deviation' are the second derivation and the measured gap
        between them.

        **READ ``result["column_determined"]`` (3, 6).** P is a Wilson-loop
        phase, so a lattice direction with fewer than three BvK divisions
        carries NO string and the Cartesian components that depend on it are
        UNDETERMINED. Those entries are left at ZERO and named in
        ``calc.warnings`` -- indistinguishable from a symmetry zero unless the
        mask is read. ``replication`` defaults to the calculator's
        ``dfpt_replication``; a chain or a slab-like cell needs the string
        directions chosen deliberately and ``columns`` restricted to the
        strains that keep the determined row determined (a shear tilts a
        vacuum vector).

        ``relax_ions=True`` adds the internal-strain correction and REFUSES a
        geometry that is not at internal equilibrium. Periodic 3D bulk only.
        """
        numbers, positions, cell = self._periodic_arrays(
            atoms, "get_piezoelectric_tensor"
        )
        grid = self._grid_for("get_piezoelectric_tensor", replication, self.dfpt_replication)
        extra: dict[str, object] = {} if strain_step is None else {"strain_step": float(strain_step)}
        if columns is not None:
            extra["columns"] = [bool(flag) for flag in columns]
        return self._record(gxtb_native.piezoelectric_tensor(
            numbers,
            positions,
            cell,
            replication=[int(n) for n in grid],
            relax_ions=bool(relax_ions),
            strain_charge=bool(strain_charge),
            charge=self.charge,
            uhf=self.uhf,
            params=self.params,
            **extra,
            **self._scf_conditions(periodic=True, allow_nn=True),
        ))
