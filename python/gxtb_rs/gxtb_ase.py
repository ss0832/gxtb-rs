# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of gxtb-rs.
"""ASE calculator for gxtb-rs (eV / Angstrom units).

This wraps the atomic-units native API (``gxtb_native``, backed by the
``gxtb_rs`` PyO3 extension) and applies ASE's unit conventions:

    positions   Angstrom
    energy      eV
    forces      eV/Angstrom
    dipole      e*Angstrom
    Hessian     eV/Angstrom**2

Only what is needed is computed. A plain energy request runs a single SCF (the
Mulliken charges and dipole are free by-products of that SCF and are cached);
the expensive analytic gradient is evaluated ONLY when 'forces' is requested,
and the numerical Hessian ONLY when ``get_hessian()`` is called explicitly --
it is never part of the standard property batch.

Build the compiled extension first::

    maturin develop --release --features python

Example::

    from ase.build import molecule
    from gxtb_ase import GxTB

    atoms = molecule("H2O")
    atoms.calc = GxTB(params="path/to/data/parameters")
    atoms.get_potential_energy()   # eV      (energy only; no forces computed)
    atoms.get_forces()             # eV/Angstrom (adds the analytic gradient)
    atoms.get_charges()            # e
    atoms.get_dipole_moment()      # e*Angstrom

An external uniform electric field (atomic units) can be applied with
``GxTB(efield=(0.0, 0.0, 0.001), ...)``; the per-term energy decomposition
(Hartree) of the last calculation is available as ``atoms.calc.energy_breakdown``.

The SCC convergence controls can be overridden at construction with
``GxTB(scf_max_cycles=..., scf_energy_tol=..., scf_density_tol=...,
scf_residual_tol=..., ...)`` (defaults reproduce the official g-xTB behaviour).
The converged electronic state (MO energies in eV, MO coefficients, occupations,
HOMO/LUMO/gap) is available via ``atoms.calc.get_orbitals()``.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

from . import _ase_units as _au
from . import gxtb_native
from . import gxtb_rs as _native_extension
from ._ase_elastic import ElasticMethods as _ElasticMethods
from ._ase_floquet import FloquetMethods as _FloquetMethods
from ._ase_gks import GksMethods as _GksMethods
from ._ase_hall import HallMethods as _HallMethods
from ._ase_settings import SETTINGS, CalculatorSettings, normalize_changes
from ._ase_settings import mesh as kpoint_mesh
from ._ase_vibronic import AbsorptionMethods as _AbsorptionMethods
from ._ase_xray import XrayMethods as _XrayMethods
from ._native_response_diagnostic import (
    converse_nmr_shieldings,
    periodic_magnetic_gamma_scf,
    projected_direct_nmr_shieldings,
    response_diagnostic,
)

if TYPE_CHECKING:
    from ase import Atoms

# ASE is an OPTIONAL dependency. Importing it unconditionally here made
# `import gxtb_rs` fail outright for anyone without ASE installed, because the
# package __init__ star-imports this module — a hard failure of the whole
# native API caused by a missing optional extra.
#
# The fallback base class exists only so the class statement below can be
# evaluated; constructing it raises with the install command.
try:
    from ase.calculators.calculator import Calculator, all_changes
    from ase.units import Hartree

    ASE_AVAILABLE = True
    ASE_IMPORT_ERROR: ImportError | None = None
except ImportError as _error:  # pragma: no cover - exercised without ASE
    ASE_AVAILABLE = False
    ASE_IMPORT_ERROR = _error
    # CODATA value, so the module's unit constants stay usable (and correct)
    # even when ASE is absent; it is only read after a successful import in
    # practice, but a silently wrong constant here would be worse than none.
    Hartree = 27.211386245988

    all_changes = [
        "positions",
        "numbers",
        "cell",
        "pbc",
        "initial_charges",
        "initial_magmoms",
    ]

    class Calculator:  # type: ignore[no-redef]
        """Placeholder so the `GxTB(Calculator)` statement can be evaluated."""

        implemented_properties: list[str] = []

        def __init__(self, *_args, **_kwargs):
            raise ImportError(
                "the g-xTB ASE calculator needs ASE, which is not installed. "
                "Install it with `pip install ase` (or `pip install "
                "'gxtb-rs-python[ase]'` -- the DISTRIBUTION is "
                "`gxtb-rs-python`; `gxtb_rs` is the import name and `gxtb-rs` "
                "the console script). The native API in `gxtb_rs.gxtb_native` "
                "works without ASE."
            ) from ASE_IMPORT_ERROR


# THE project's Angstrom<->bohr factor, taken from the compiled extension
# (`molecule::BOHR_PER_ANGSTROM`, CODATA 2018) rather than from
# `ase.units.Bohr`.
#
# Why this module must NOT use `ase.units.Bohr` (a review):
# ASE ships an older CODATA, `1 / ase.units.Bohr = 1.8897261258369282` against
# the crate's `1.8897261246257702` -- 6.41e-10 relative. That is not a unit
# nicety, it is a DIFFERENT GEOMETRY: the same Angstrom numbers typed into
# `gxtb-rs --angstrom` and into `GxTB()` reached the SCF as different bohr
# coordinates. Measured on water: 1.12e-13 relative on the energy and 4.13e-9
# on beta (design §739 records ~5000x amplification of a 4e-10 shift on another
# fixture, where a third derivative turned it into a visible sixth-digit
# mismatch). The project defines this constant once; this module reads it
# rather than redefining it, and
# `test_surface_parity.test_the_two_surfaces_share_one_angstrom_constant`
# fails the day a second definition reappears.
BOHR_PER_ANGSTROM: float = float(_native_extension.BOHR_PER_ANGSTROM)
#: Angstrom per bohr. Named `Bohr` because that is what the conversions below
#: already call it; the VALUE is the crate's, not ASE's.
Bohr: float = 1.0 / BOHR_PER_ANGSTROM


def _constructor_keywords(cls):
    """Every keyword `cls(...)` legitimately accepts.

    Read from the real signatures rather than a hand-kept list: this class's
    own `__init__` plus every base `__init__` up the MRO (which is where
    ASE's `restart` / `label` / `atoms` / `directory` come from). A keyword
    added to either side is picked up automatically, so the guard in
    `GxTB.__init__` cannot reject something ASE itself introduced.
    """
    import inspect

    allowed = set()
    for base in cls.__mro__:
        init = base.__dict__.get("__init__")
        if init is None:
            continue
        try:
            parameters = inspect.signature(init).parameters
        except (TypeError, ValueError):  # a C-level `object.__init__`
            continue
        for name, parameter in parameters.items():
            if name == "self":
                continue
            if parameter.kind in (
                parameter.POSITIONAL_OR_KEYWORD,
                parameter.KEYWORD_ONLY,
            ):
                allowed.add(name)
    return allowed


def _orbital_set_to_ev(entry):
    """Convert one native orbital-set dict (Hartree) to ASE eV units; MO
    coefficients and occupations are dimensionless and pass through."""
    if entry is None:
        return None

    def ev(value):
        return None if value is None else float(value) * Hartree

    return {
        "energies": np.asarray(entry["energies"], dtype=float) * Hartree,
        "coefficients": np.asarray(entry["coefficients"], dtype=float),
        "occupations": np.asarray(entry["occupations"], dtype=float),
        "homo": entry["homo"],
        "lumo": entry["lumo"],
        "homo_energy": ev(entry["homo_energy"]),
        "lumo_energy": ev(entry["lumo_energy"]),
        "homo_lumo_gap": ev(entry["homo_lumo_gap"]),
    }


def _orbitals_to_ev(orbitals):
    """Convert the full native orbital-analysis dict (Hartree) to ASE eV."""
    if orbitals is None:
        return None
    gap = orbitals["homo_lumo_gap"]
    return {
        "restricted": _orbital_set_to_ev(orbitals["restricted"]),
        "alpha": _orbital_set_to_ev(orbitals["alpha"]),
        "beta": _orbital_set_to_ev(orbitals["beta"]),
        "homo_lumo_gap": None if gap is None else float(gap) * Hartree,
    }


# How each periodic helper takes the calculator's k grid (0.4.1). The
# principle is the folding identity: the primitive cell on the N1 x N2 x N3
# grid IS the N1 x N2 x N3 Born-von-Karman supercell at Gamma.
#
# PASSED -- the native function takes ``kpoints`` and runs on that supercell
#   (energies, strains, relaxations, DC, the stability analysis), folding its
#   extensive results back per primitive cell; get_bands / get_dos take the
#   grid directly.
# AS_REPLICATION -- the helper's ``replication`` torus IS its electronic k
#   grid (a q = 0 or purely electronic property): the grid is the default
#   when no ``replication`` is passed.
# REFUSED -- the helper displaces single atoms in its own supercell, whose
#   size also fixes the phonon q grid (or, for the spin spiral, the spiral's
#   torus): a k grid on top has no single meaning, so a non-trivial kpts is
#   refused by name and the helper's own grid is the knob.
_KPTS_PASSED = frozenset({
    "get_elastic_constants", "optimize_periodic", "get_third_order_elastic_constants",
    "get_fourth_order_elastic_constants", "get_elastic_moduli", "get_christoffel_velocities",
    "get_equation_of_state", "get_periodic_dc", "get_dc_stress", "get_stability",
    "get_converse_nmr_shieldings", "get_periodic_magnetic_gamma_scf",
    "get_projected_direct_nmr_shieldings",
    "get_gks_orbital_magnetization",
    "get_magnetizability", "get_magnetizability_gradient", "get_hypermagnetizability", "get_nmr_shieldings", "get_mcd",
    "get_td_ecd_giao",
    "get_excitations", "get_optimized_excited_state",
    "get_bands", "get_dos",
})
_KPTS_AS_REPLICATION = frozenset({
    "get_nexafs",
    "get_ionic_virtual_orbitals",
    "get_ionic_parent_excitations",
    "get_ionic_attachment_excitations",
    "get_ionic_energy_gradient",
    "get_ionic_energy_hessian",
    "get_extended_energy_gradient",
    "get_extended_energy_hessian",
    "get_extended_excitations",
    "get_ionic_spin_orbit_excitations",
    "get_ionic_two_component_excitations",
    "get_ionic_mcd_curie",
    "get_molecular_mcd_curie",
    "get_polarization", "get_quantum_hall", "get_hall_conductivity", "get_wannier_flow", "get_boltzmann_transport",
    "get_berry_curvature_dipole", "get_effective_mass", "get_dielectric_tensor",
    "get_dielectric_at_q", "get_periodic_hyperpolarizability", "get_periodic_raman",
    "get_born_charges", "get_piezoelectric_tensor", "get_electrostriction", "get_piezo_higher",
    "get_crystal_ir", "get_static_dielectric",
})
_KPTS_REFUSED = frozenset({
    "get_phonons", "get_phonon_band", "get_phonon_thermodynamics", "get_gruneisen",
    "get_quasi_harmonic", "get_cubic_force_constants", "get_cubic_force_constants_along",
    "get_quartic_force_constants", "get_quartic_force_constants_along", "get_electron_phonon",
    "get_spin_spiral", "get_dmi",
})


class GxTB(
    _XrayMethods, _ElasticMethods, _FloquetMethods, _AbsorptionMethods, _HallMethods,
    _GksMethods, CalculatorSettings, Calculator,
):
    """g-xTB single-point calculator (energy, forces, charges, dipole, Hessian).

    Periodic cells: when any ``atoms.pbc`` flag is set, the calculator
    dispatches to the periodic BvK engine — energy, analytic forces, and the
    ``stress`` property (analytic single-SCF tensor for closed shells; a 12-SCF
    finite-difference fallback for open shells) become
    available, and cell relaxation works through ASE's ``FrechetCellFilter`` /
    ``UnitCellFilter``. ``kpts=(n1, n2, n3)`` samples a Γ-centered grid via
    the BvK supercell engine, with ``uhf`` counted per primitive cell for an
    open shell; returned energy/forces/
    charges are folded back to the primitive cell. The same grid reaches the
    derived periodic helpers (0.4.1, ``_KPTS_*`` below): the energy / strain
    / relaxation helpers run the grid's supercell at Γ and report per
    primitive cell, the q = 0 response helpers take it as their default
    ``replication``, and the phonon-type helpers (whose own supercell fixes
    the q grid) refuse it by name. ``atoms.pbc`` is honoured
    PER AXIS: ``[True, True, False]`` is a slab and ``[True, False, False]`` a
    chain (see ``_calculate_periodic`` for what is exact, what is gated and
    what is refused); the derived periodic helpers (elastic, phonons, bands,
    ...) remain 3D-bulk only. NOTE: periodic g-xTB has NO official oracle — it
    is validated by internal machine-precision gates only (see
    src/periodic/THEORY.md). ``efield`` and the excited-state / Hessian /
    spectra helpers are molecular-only.
    """

    #: ASE property names this calculator can produce. `polarizability`,
    #: `born_effective_charges` and `dielectric_tensor` are computed ONLY when
    #: requested (they are far more expensive than the SCF batch), so a plain
    #: `get_potential_energy()` never pays for them.
    #:
    #: `dielectric_tensor` is the FIRST-PRINCIPLES eps_infinity of the periodic electric-field response
    #: (`dfpt::report::dielectric_tensor_report`, the d/dk-DFPT route of the design notes
    #: section 6) on `dfpt_replication`. It is UNRELATED to the phonon band
    #: path's eps_infinity, which is still an INPUT (`get_phonon_band(
    #: epsilon=...)` / `--nac-epsilon`) and does NOT consume this tensor.
    #:
    #: `born_effective_charges` returns the MODEL Z_model, unchanged, because
    #: that is what it has always returned and what `--nac` consumes; the
    #: first-principles route is `get_born_charges(source="dfpt")`.
    #:
    #: `polarization` IS an ASE standard property name in this ASE version,
    #: and it is DELIBERATELY NOT implemented here -- see `get_polarization`
    #: for why (P is defined only modulo the polarization quantum, and a bare
    #: 3-vector under a plain name is one branch of a multivalued quantity
    #: with no way to say so). `test_ase_wiring` asserts both halves of that
    #: decision so a future ASE version cannot silently invalidate it.
    implemented_properties = [
        "energy",
        "free_energy",
        "forces",
        "charges",
        "dipole",
        "stress",
        "polarizability",
        "born_effective_charges",
        "dielectric_tensor",
    ]

    discard_results_on_any_change = True

    def __init__(
        self,
        params=None,
        charge=0,
        uhf=0,
        efield=None,
        kpts=None,
        phonon_replication=(1, 1, 1),
        born_replication=(1, 1, 1),
        dfpt_replication=(1, 1, 1),
        hessian_step_bohr=5.0e-3,
        hessian_method="analytic",
        excited_state=None,
        td_method="tda",
        td_states=None,
        td_tolerance=None,
        scf_max_cycles=None,
        scf_energy_tol=None,
        scf_density_tol=None,
        scf_residual_tol=None,
        mixer=None,
        etemp=None,
        unrestricted=False,
        roks=False,
        stabilize=False,
        keep_degenerate_state=False,
        saddle_check=None,
        descend_saddle=False,
        solvent=None,
        solvent_params=None,
        cpcmx: str | None = None,
        cpcmx_mode: str | None = None,
        nn_model: str | None = None,
        response_max_iterations=None,
        response_tolerance=None,
        response_accept_residual=None,
        response_divergence_factor=None,
        response_min_denominator=None,
        response_preconditioner_floor=None,
        **kwargs,
    ):
        """params: g-xTB parameter directory (default: GXTB_PARAMS or installed
        package assets, independently of the working directory);
        charge: total charge; uhf: number of unpaired electrons;
        efield: optional uniform external electric field (Ex, Ey, Ez) in
        atomic units; hessian_step_bohr: displacement for ``get_hessian``
        (numerical method only); hessian_method: 'analytic' (the
        fully-analytic relaxed Hessian, one SCF; the default) or 'numerical'
        (finite difference of the analytic gradient);
        excited_state: 1-based excited-state index -- energy and forces then
        come from the TD-g-xTB EXCITED-state surface E0 + omega_K (analytic
        excited-state gradient), so geometry optimization / dynamics run on
        that state. A bulk cell uses its Gamma-point excitations and has no
        excited-state stress; td_method:
        'tda' (default) or 'rpa'; td_states: roots to converge for
        excited_state (default: excited_state + 2); td_tolerance: Davidson
        residual threshold;
        scf_max_cycles / scf_energy_tol / scf_density_tol / scf_residual_tol:
        optional SCC convergence overrides (None keeps the official-compliant
        defaults; tolerances are in atomic units);
        etemp: electronic temperature in KELVIN (default None = 0 K, integer
        aufbau filling). At a finite temperature the variational quantity is the
        Mermin free energy A = E - T*S_el; ASE's ``get_potential_energy(
        force_consistent=True)`` returns A and the plain call returns E, which
        is ASE's own convention for exactly this distinction;
        unrestricted: run the UHF loop on a multiplicity-1 closed shell
        (broken-symmetry M_s = 0, Na = Nb = N/2). Restricted is the default
        and stays bit-identical. This is the keyword that lets a singlet reach
        a lower UHF solution, and it is what makes ``get_orbitals()`` return
        alpha/beta sets instead of one restricted set. It rides on the
        SINGLE-POINT entry point only -- the derived-property getters build
        their own restricted reference, so a derived call with this set is
        REFUSED rather than quietly answered from a restricted state, and a
        periodic cell is refused because the periodic entry point does not take
        it (a cell with ``uhf`` > 0 is unrestricted anyway);
        stabilize: follow the reference's INTERNAL wavefunction
        instabilities (RHF -> RHF, UHF -> UHF) before the single point (the
        CLI's ``--stab-follow``: up to 3 descents) and put ``energy``,
        ``forces``, ``charges`` and ``dipole`` on the STABILIZED reference.
        The reference class is never switched: an external RHF -> UHF
        instability is reported, not followed (``unrestricted=True`` is the
        explicit way to the broken-symmetry UHF). Carried by the
        single-point surface only: the derived getters (Hessian, TD, response,
        ...) build their own reference and refuse ``stabilize=True`` rather
        than answer from the unstabilized one; periodic cells and
        ``roks=True`` refuse it too. ``calc.stability_report`` holds the
        descent count, the verdict and the warnings of the last call;
        keep_degenerate_state: keep an open-shell state that filled one
        component of a degenerate shell where the SCF stopped (the CLI's
        ``--keep-degenerate-state``). By default such a state (the pi shell
        of a nearly linear radical; CH3O, C5H5, CH4+ and other states that
        break a symmetry of their geometry) is put on the lowest state, so
        every property is the same whatever density the SCF started from;
        molecules only;
        saddle_check: which molecules are checked for an SCF state on a saddle
        of the energy in the orbital rotations (the CLI's ``--saddle-check``):
        ``"transition-metals"`` (default; molecules with a d- or f-block
        element), ``"all"`` or ``"off"``. A saddle is said with a
        ``RESULT LIKELY WRONG`` warning on the energy and every derivative,
        and the state is kept as the reference g-xTB program leaves it.
        Periodic Gamma cells are always checked and descended;
        descend_saddle: follow a molecule's saddle down to a minimum (the
        CLI's ``--descend-saddle``); the result is then no longer the
        reference program's state;
        roks: put ``energy`` / ``free_energy`` / ``forces`` on the RO-g-xTB
        surface -- the ROKS reference of the open-shell input (``uhf`` >= 1;
        high spin; the restricted Mermin functional at ``etemp``, where the
        energy IS the free energy) and its ANALYTIC gradient (theory section
        31.2, MRSF the ROKS gradient), so ASE optimizers and dynamics run on it. The
        same Hamiltonian as the default spin-unrestricted run under a
        spin-restricted constraint, not a reparametrization. A periodic
        ``Atoms`` runs on ``kpts`` and adds the analytic stress. A molecule
        accepts efield=, solvent=, cpcmx= and nn_model=, and gives its dipole
        and polarizability. ``get_hessian()``, ``get_frequencies()`` and the
        IR part of ``get_vibrational_spectra()`` follow the same surface.
        charges are not produced, and excited_state= is refused with it;
        solvent: ALPB implicit solvent name (e.g. 'water', 'DCM'), or
        solvent_params: a path to a custom ALPB parameter TSV. Molecular only;
        a periodic cell is refused. [EXPERIMENTAL with g-xTB: the parameters
        were fitted for GFN2 Mulliken charges.]

        The six ``response_*`` options are the design §2.2 CPSCF/CPHF solver
        controls. Set once here, they are inherited by EVERY response getter
        (``get_polarizability``, ``get_hessian``, ``get_dynamic_polarizability``,
        the analytic force-constant tensors, the periodic DFPT family, ...);
        the getters that take a per-call keyword of the same name let that call
        override this value. ``None`` keeps the design §2.2 default BIT-FOR-BIT:

        ``response_max_iterations``       CG iteration cap (500)
        ``response_tolerance``            CG stop, ||r||/||b|| < tol (1e-10)
        ``response_accept_residual``      largest relative residual a caller
                                          will USE rather than refuse (1e-6);
                                          tighter than ``response_tolerance``
                                          is REJECTED with the library's own
                                          message
        ``response_divergence_factor``    non-SPD / divergence guard (1e6)
        ``response_min_denominator``      degeneracy screen on |eps_m - eps_n|,
                                          E_h (1e-3)
        ``response_preconditioner_floor`` Jacobi floor in
                                          z = r / max(|d_eps|, floor), E_h
                                          (1e-10), and the propagator's
                                          degenerate-pair cutoff

        Lowering ``response_max_iterations`` is how design §2.2's convergence
        report is exercised from ASE: at 1 the numbers still come back,
        ``calc.converged`` is False, and every ``WARNING [cpscf]`` line is in
        ``calc.warnings``. A capped or loosened solve is a deliberately wrong
        number -- do not use one for production values."""
        # A keyword this class does not know is a TYPO, not a parameter.
        # ASE's base `Calculator.__init__` files every unrecognised keyword
        # into `self.parameters`, where nothing ever reads it: before this
        # check, `GxTB(unrestricted=True)` constructed happily, landed in
        # `calc.parameters` and changed NOTHING, and the same went for every
        # misspelling of every keyword below. A silently accepted no-op is how
        # a caller concludes a setting took effect. The allowed set is built
        # from the two real signatures at run time -- this class's own and
        # ASE's base -- so it cannot drift from either.
        _allowed = _constructor_keywords(type(self))
        _unknown = sorted(set(kwargs) - _allowed)
        if _unknown:
            raise TypeError(
                f"GxTB() got unexpected keyword argument(s) {_unknown}. "
                f"Known keywords: {sorted(_allowed)}"
            )
        arguments = locals()
        settings = {key: arguments[key] for key in SETTINGS}
        super().__init__(**kwargs, **settings)
        self._clear_diagnostics()

    def set(self, **kwargs):
        """Apply physical settings atomically and invalidate cached results on change."""
        if "parameters" in kwargs:
            from ase.calculators.calculator import Parameters

            file_settings = Parameters.read(kwargs.pop("parameters"))
            kwargs = {**file_settings, **kwargs}
        return super().set(**normalize_changes(self.parameters, kwargs))

    def _clear_diagnostics(self):
        self.warnings: list[str] = []
        self.converged = True
        self._pending_notes: list[str] = []
        self.stability_report = None
        self.energy_breakdown = None
        self.vacuum_potential_step = None
        self.last_excitations = None

    def reset(self):
        super().reset()
        self._clear_diagnostics()

    @staticmethod
    def get_response_diagnostic(request: str) -> dict[str, Any]:
        """Evaluate a self-contained model request in its stated atomic units."""
        return response_diagnostic(request)

    def get_periodic_magnetic_gamma_scf(
        self,
        flux_numerator: int | Sequence[int],
        flux_denominator: int,
        atoms: Atoms | None = None,
        *,
        plane: tuple[int, int] = (0, 1),
        include_acp: bool = False,
        include_multipoles: bool = False,
    ) -> dict[str, Any]:
        """Solve the orbital SCC of a crystal at a commensurate magnetic flux.

        An integer numerator is the flux through ``plane``; three integers are
        the fluxes through the faces of the cell. The calculator's ``kpts``
        samples the momenta along the vectors of the magnetic cell.

        The geometry follows ASE's ångström convention. The returned field,
        electronic energies and cell area are in the named atomic units.
        The reduced denominator specifies the length of the magnetic cell.
        A collinear open-shell reference includes both spin densities and counts.
        """
        feature = "get_periodic_magnetic_gamma_scf"
        if self.stabilize:
            raise ValueError(f"{feature} does not follow a stability eigenmode")
        numbers, positions, cell = self._periodic_arrays(atoms, feature)
        return self._record(periodic_magnetic_gamma_scf(
            numbers,
            positions,
            cell,
            flux_numerator,
            flux_denominator,
            plane,
            mesh=self._kpoints_argument() or [1, 1, 1],
            include_acp=include_acp,
            include_multipoles=include_multipoles,
            charge=self.charge,
            uhf=self.uhf,
            params=self.params,
            **self._scf_conditions(periodic=True, derived=feature),
        ))

    def get_converse_nmr_shieldings(
        self,
        atoms=None,
        *,
        real_cutoff_angstrom=None,
        reciprocal_cutoff_inverse_angstrom=None,
        **response_controls,
    ):
        """Return periodic valence orbital shielding tensors in ppm.

        Atomic positions and the cell use ASE's ångström convention. The
        report retains its named volume in bohr³. The calculator's `kpts`
        selects the electronic mesh for the insulating bulk reference.
        """
        feature = "get_converse_nmr_shieldings"
        if self.stabilize:
            raise ValueError(f"{feature} does not follow a stability eigenmode")
        numbers, positions, cell = self._periodic_arrays(atoms, feature)
        return self._record(converse_nmr_shieldings(
            numbers,
            positions,
            cell,
            kpoints=self._kpoints_argument(),
            real_cutoff_bohr=None if real_cutoff_angstrom is None else real_cutoff_angstrom / Bohr,
            reciprocal_cutoff_inverse_bohr=(
                None if reciprocal_cutoff_inverse_angstrom is None
                else reciprocal_cutoff_inverse_angstrom * Bohr
            ),
            charge=self.charge,
            uhf=self.uhf,
            params=self.params,
            **self._scf_conditions(periodic=True, derived=feature),
            **self._response_conditions(**response_controls),
        ))

    def get_projected_direct_nmr_shieldings(
        self,
        atoms: Atoms | None = None,
        *,
        real_cutoff_angstrom: float | None = None,
        reciprocal_cutoff_inverse_angstrom: float | None = None,
        **response_controls: Any,
    ) -> dict[str, Any]:
        """Return direct adjoint orbital shielding tensors in ppm.

        The projected valence model uses the calculator's insulating bulk k
        grid. The method accepts geometry and distance cutoffs in ASE units.
        """
        feature = "get_projected_direct_nmr_shieldings"
        if self.stabilize:
            raise ValueError(f"{feature} does not follow a stability eigenmode")
        numbers, positions, cell = self._periodic_arrays(atoms, feature)
        return self._record(projected_direct_nmr_shieldings(
            numbers,
            positions,
            cell,
            kpoints=self._kpoints_argument(),
            real_cutoff_bohr=None if real_cutoff_angstrom is None else real_cutoff_angstrom / Bohr,
            reciprocal_cutoff_inverse_bohr=(
                None if reciprocal_cutoff_inverse_angstrom is None
                else reciprocal_cutoff_inverse_angstrom * Bohr
            ),
            charge=self.charge,
            uhf=self.uhf,
            params=self.params,
            **self._scf_conditions(periodic=True, derived=feature),
            **self._response_conditions(**response_controls),
        ))

    def _scf_conditions(
        self,
        periodic=False,
        derived: str | None = None,
        allow_nn: bool = False,
        allow_field: bool = False,
    ):
        """The SCC / model overrides as native-API kwargs.

        `periodic` drops the solvation keys: ALPB is molecular-only, and
        `periodic_single_point` does not accept them at all — passing them
        would be a TypeError rather than the clear refusal a user should get.

        `derived` names a helper (e.g. ``get_hessian``) whose native function
        has no CPCM/NN support in v0.4.0. A configured ``cpcmx=``/``nn_model=``
        is then refused loudly — silently dropping the model would return
        baseline g-xTB numbers under an NN/CPCM label — and the keys are
        omitted so the native call does not see unknown kwargs.
        """
        conditions = dict(
            scf_max_cycles=self.scf_max_cycles,
            scf_energy_tol=self.scf_energy_tol,
            scf_density_tol=self.scf_density_tol,
            scf_residual_tol=self.scf_residual_tol,
            mixer=self.mixer,
            etemp=self.etemp,
        )
        if periodic:
            if self.efield is not None:
                raise NotImplementedError(
                    "a FINITE applied electric field is not part of the periodic SCF. "
                    "It requires a Berry-phase electric-enthalpy calculation. "
                    "For zero-field response, clear efield= and use "
                    "get_dielectric_tensor(), get_born_charges(source='dfpt'), "
                    "or get_polarization()."
                )
            if self.unrestricted:
                raise ValueError(
                    "unrestricted= (forced UHF on a closed-shell singlet) is "
                    "molecular-only: the library refuses a broken-symmetry "
                    "M_s = 0 loop together with a k-point grid, and the "
                    "native `periodic_single_point` takes no such keyword. "
                    "Give the cell an odd electron count or a multiplicity "
                    "above 1 to reach the unrestricted channel under PBC"
                )
            if self.nn_model is not None and not allow_nn:
                raise ValueError(
                    f"nn_model=: {derived or 'this property'} of a cell would "
                    "be computed for plain g-xTB"
                )
            if self.cpcmx is not None:
                raise ValueError(
                    "CPCM solvation is molecular-only: the cavity is a cluster "
                    "construction"
                )
            if self.solvent is not None or self.solvent_params is not None:
                raise ValueError(
                    "ALPB implicit solvation is molecular-only: the Born radii "
                    "and the solvent-accessible surface are cluster "
                    "constructions, so a periodic cell would get a plausible "
                    "but meaningless solvation free energy"
                )
            if allow_nn:
                conditions["nn_model"] = self.nn_model
            return conditions
        conditions["solvent"] = self.solvent
        conditions["solvent_params"] = self.solvent_params
        # Only when asked: the default (settle the state) is every native
        # function's own default, so no call gains a keyword it may lack.
        if self.keep_degenerate_state:
            conditions["keep_degenerate_state"] = True
        if self.saddle_check is not None:
            conditions["saddle_check"] = self.saddle_check
        if self.descend_saddle:
            conditions["descend_saddle"] = True
        if derived is not None:
            if self.stabilize:
                raise ValueError(
                    f"stabilize= is not carried by {derived} in v0.4.0: that "
                    "entry point builds its own reference, so answering would "
                    "hand back numbers of the UNSTABILIZED reference under a "
                    "stabilized label. Use the CLI's --stab-follow (every "
                    "property on the stabilized reference), or drop stabilize="
                )
            if self.unrestricted:
                raise ValueError(
                    f"unrestricted= is not carried by {derived}: the "
                    "derived-property entry points build their own RESTRICTED "
                    "reference, so answering this call would hand back "
                    "restricted numbers under an unrestricted label. Use "
                    "get_stability(follow_unstable=True) to find the "
                    "broken-symmetry solution, or drop unrestricted="
                )
            # allow_field: the helper passes efield= itself.
            if self.efield is not None and not allow_field:
                raise ValueError(
                    f"efield= is not supported by {derived}; its result would "
                    "be that without the field"
                )
            # allow_nn: the helper's native function takes nn_model=.
            if self.nn_model is not None and not allow_nn:
                raise ValueError(
                    f"nn_model= is not supported by {derived}; its result would "
                    "be that of plain g-xTB"
                )
            # The helpers whose native function takes no CPCM-X keywords.
            if derived in {
                "get_magnetic_field_state", "get_magnetic_field_gradient",
                "get_multipole_gradient", "get_orbital_energy_gradients",
                "get_frontier_gap_gradient", "get_lanczos_spectrum",
                "get_hyper_raman",
            } or derived.startswith(("get_ionic_", "get_extended_")):
                if self.cpcmx is not None:
                    raise ValueError(
                        f"cpcmx= is not supported by {derived}; construct the "
                        "calculator without it for this property"
                    )
            else:
                conditions["cpcmx"] = self.cpcmx
                conditions["cpcmx_mode"] = self.cpcmx_mode
            if allow_nn:
                conditions["nn_model"] = self.nn_model
            return conditions
        conditions["cpcmx"] = self.cpcmx
        conditions["cpcmx_mode"] = self.cpcmx_mode
        conditions["nn_model"] = self.nn_model
        # Only `single_point` accepts this, and the two bare
        # `_scf_conditions()` call sites (the molecular property batch and
        # `get_orbitals`) are exactly the two that call it.
        conditions["unrestricted"] = self.unrestricted
        return conditions

    #: The six design §2.2 response-solver controls, in the order the native
    #: signatures list them. Named once so the constructor attribute, the
    #: per-call keyword and the native keyword cannot drift into three lists.
    _RESPONSE_CONTROLS = (
        "response_max_iterations",
        "response_tolerance",
        "response_accept_residual",
        "response_divergence_factor",
        "response_min_denominator",
        "response_preconditioner_floor",
    )

    def _response_conditions(self, **overrides):
        """The design §2.2 response-solver controls as native-API kwargs.

        Precedence, per control: an explicit PER-CALL value wins; otherwise the
        CONSTRUCTOR value; otherwise the key is OMITTED entirely and the library
        default stands bit-for-bit (`response_solver_config` in
        ``src/python.rs`` writes only the fields the caller passed, which is why
        omission and "the default value spelled out" are not the same thing for
        bit-parity).

        Deliberately SEPARATE from ``_scf_conditions``: those keys go to every
        native entry point, while these are accepted only by the ones that run
        a linear response. Folding them in would turn a plain
        ``get_potential_energy()`` into a ``TypeError`` about an unknown
        keyword.
        """
        unknown = set(overrides) - set(self._RESPONSE_CONTROLS)
        if unknown:
            raise TypeError(
                f"unknown response-solver control(s) {sorted(unknown)}; "
                f"expected a subset of {list(self._RESPONSE_CONTROLS)}"
            )
        conditions = {}
        for name in self._RESPONSE_CONTROLS:
            value = overrides.get(name)
            if value is None:
                value = getattr(self, name)
            if value is None:
                continue
            conditions[name] = (
                int(value) if name == "response_max_iterations" else float(value)
            )
        return conditions

    def _record(self, result):
        """Surface a native result's design §2.2 convergence report, then return it.

        Two channels, because either alone is escapable:

        * ``self.warnings`` -- the accumulated diagnostic lines of every native
          call this calculator has made, so a script can assert on them; and
          ``self.converged``, the AND over those calls.
        * a real Python ``UserWarning`` per line, so a caller that only reads
          ``atoms.get_potential_energy()`` still sees it, and ``python -W
          error`` turns an unconverged CPSCF into an exception.

        **These are calculator ATTRIBUTES, deliberately not entries in
        ``self.results``.** ``results`` is ASE's own namespace with a closed
        vocabulary (``ase.calculators.calculator.all_properties``): putting a
        non-property key there makes ``SinglePointCalculator(atoms,
        **calc.results)`` raise, which is what a trajectory writer, a result
        copy and most "save the optimised structure" idioms do at the END of a
        run. That regression shipped once and is what this
        docstring exists to prevent -- see
        ``python/tests/test_convergence_report.py`` for the regression gate.

        The native extension raises the same warnings itself
        (``set_solve_report`` in ``src/python.rs``); re-emitting here is
        deliberate, because the ``get_*`` methods below do not go through
        ``calculate()`` at all.
        """
        notes = getattr(self, "_pending_notes", None) or []
        self._pending_notes = []
        if not isinstance(result, dict):
            return result
        if notes:
            result["warnings"] = notes + [
                line for line in (result.get("warnings") or []) if line not in notes
            ]
        lines = result.get("warnings") or []
        for line in lines:
            if line not in self.warnings:
                self.warnings.append(line)
                warnings.warn(line, stacklevel=2)
        converged = result.get("converged")
        if converged is not None:
            self.converged = bool(self.converged) and bool(converged)
        return result

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        # A fresh calculate() starts a fresh report. The base class has just
        # reset `results`, but the report does NOT live there (see `_record`),
        # so clear it here: a stale warning from the previous geometry would
        # be worse than none, and an optimisation calls this once per step.
        self.warnings = []
        self.converged = True
        self._pending_notes = []

        geometry = self._resolve_atoms(None)
        if self.roks:
            self._calculate_roks(geometry, properties)
            return
        if geometry.pbc.any():
            self._calculate_periodic(properties)
            return

        # ASE positions are Angstrom; the native API is Bohr.
        positions_bohr = geometry.get_positions() / Bohr
        numbers = geometry.get_atomic_numbers()

        # The analytic gradient is the only expensive extra -- build it ONLY when
        # forces are requested. Energy / charges / dipole all come from the one
        # SCF at no extra cost.
        need_forces = "forces" in properties
        result = gxtb_native.single_point(
            numbers,
            positions_bohr,
            charge=self.charge,
            uhf=self.uhf,
            params=self.params,
            efield=self.efield,
            gradient=need_forces and self.excited_state is None,
            stabilize=self.stabilize,
            **self._scf_conditions(),
        )
        if self.stabilize:
            self.stability_report = (
                result["stability_descents"],
                result["stabilized"],
                result["stability_warnings"],
            )
            for line in result["stability_warnings"] or []:
                if line not in self.warnings:
                    self.warnings.append(line)
                    warnings.warn(line, stacklevel=2)

        # Publish energies only after the selected surface has been evaluated.
        omega = 0.0
        excited_gradient = None
        if self.excited_state is not None:
            omega, excited_gradient = self._excited_surface(
                numbers,
                positions_bohr,
                need_forces,
                efield=self.efield,
                **self._scf_conditions(derived="excited-state surfaces", allow_field=True),
            )
        # energy (eV)
        self.results["energy"] = (result["energy"] + omega) * Hartree
        # ASE's 'free_energy' is what `get_potential_energy(
        # force_consistent=True)` returns, and it means exactly the Mermin
        # A = E - T*S_el that a smeared run is variational in. At the default
        # kt = 0 the two are identical, so setting it always is safe and
        # spares callers a branch.
        self.results["free_energy"] = (result["free_energy"] + omega) * Hartree
        if need_forces:
            gradient = result["gradient"] if excited_gradient is None else excited_gradient
            self.results["forces"] = -np.asarray(gradient, dtype=float) * (Hartree / Bohr)
        # Mulliken charges (e) -- free by-product of the SCF.
        charges = result["charges"]
        if charges is not None:
            self.results["charges"] = np.asarray(charges, dtype=float)
        # dipole (ASE stores it in e*Angstrom) -- free by-product of the SCF,
        # and MOLECULAR only. For a cell `result["dipole"]` is None: `Sum q r`
        # is the position operator, which under PBC is `i d/dk`, and the
        # home-cell sum changes when a basis atom is written one lattice
        # vector away (the same crystal). Leaving the key OUT is what makes
        # `atoms.get_dipole_moment()` raise ASE's own
        # PropertyNotImplementedError instead of returning a lattice-gauge
        # artefact; use get_berry_polarization() / get_born_charges() there.
        dipole = result["dipole"]
        if dipole is not None:
            self.results["dipole"] = np.asarray(dipole, dtype=float) * Bohr

        self.energy_breakdown = result["energy_breakdown"]

        if "polarizability" in properties:
            self.results["polarizability"] = self.get_polarizability(geometry)

    def _excited_surface(self, numbers, positions, need_forces, **conditions):
        """Excitation energy of ``excited_state`` and, with forces, the total
        gradient E0 + omega, both in atomic units."""
        state = self.excited_state
        td = self._record(gxtb_native.excitations(
            numbers,
            positions,
            charge=self.charge,
            uhf=self.uhf,
            params=self.params,
            n_states=self.td_states if self.td_states is not None else state + 2,
            method=self.td_method,
            tolerance=self.td_tolerance,
            gradient_state=state if need_forces else None,
            **conditions,
        ))
        self.last_excitations = td
        if state > len(td["energies"]):
            raise ValueError(f"excited_state={state} exceeds the {len(td['energies'])} returned TD roots")
        gradient = td["excited_gradient"]["total_gradient"] if need_forces else None
        return float(td["energies"][state - 1]), gradient

    def _roks_result(self, geometry, tolerance=1e-9, hessian=False, stress=False):
        """One native ROKS call in atomic units on the calculator's settings:
        a molecule, or a cell on its ``pbc`` axes and the calculator's grid."""
        refused = [
            name
            for name, value in (
                ("excited_state", self.excited_state is not None),
                ("stabilize", self.stabilize),
            )
            if value
        ]
        if refused:
            raise ValueError(
                f"the ROKS surface is the high-spin ground state; {refused} "
                "select a different surface"
            )
        if geometry.pbc.any():
            settings = dict(
                cell=geometry.get_cell()[:] / Bohr,
                pbc=[bool(flag) for flag in geometry.pbc],
                kpoints=self._kpoints_argument(),
                stress=bool(stress),
                **self._scf_conditions(periodic=True, derived="get_roks", allow_field=True),
            )
        else:
            if self._kpoints_argument() is not None:
                raise ValueError("get_roks: kpts requires a periodic Atoms object")
            settings = dict(
                efield=self.efield,
                **self._scf_conditions(derived="get_roks", allow_nn=True, allow_field=True),
            )
        return self._record(gxtb_native.roks(
            geometry.get_atomic_numbers(),
            geometry.get_positions() / Bohr,
            charge=self.charge,
            uhf=self.uhf,
            params=self.params,
            tolerance=float(tolerance),
            hessian=bool(hessian),
            masses=geometry.get_masses() if geometry.has("masses") else None,
            **settings,
        ))

    def _calculate_roks(self, geometry, properties):
        """The RO-g-xTB surface (``roks=True``): the ROKS energy with its
        analytic forces, for a cell the analytic stress and for a molecule
        the dipole moment. The polarizability needs the orbital response, so
        it is computed only when asked for."""
        periodic = bool(geometry.pbc.any())
        unavailable = {"charges", "born_effective_charges", "dielectric_tensor"}
        unavailable |= {"dipole", "polarizability"} if periodic else {"stress"}
        missing = sorted(unavailable.intersection(properties))
        if missing:
            from ase.calculators.calculator import PropertyNotImplementedError

            raise PropertyNotImplementedError(
                f"roks=True does not produce {missing} for "
                f"{'a cell' if periodic else 'a molecule'}"
            )
        need_polarizability = "polarizability" in properties
        result = self._roks_result(
            geometry, stress="stress" in properties, hessian=need_polarizability
        )
        self.results["energy"] = result["energy"] * Hartree
        self.results["free_energy"] = result["energy"] * Hartree
        self.results["forces"] = -np.asarray(result["gradient"], dtype=float) * (
            Hartree / Bohr
        )
        if not periodic:
            self.results["dipole"] = np.asarray(result["dipole"], dtype=float) * Bohr
        if need_polarizability:
            self.results["polarizability"] = (
                np.asarray(result["polarizability"], dtype=float) * Bohr**3
            )
        if "stress" in properties:
            stress = np.asarray(result["stress"], dtype=float) * (Hartree / Bohr**3)
            self.results["stress"] = stress[[0, 1, 2, 1, 0, 0], [0, 1, 2, 2, 2, 1]]
        self.energy_breakdown = None
        self.vacuum_potential_step = None

    def _calculate_periodic(self, properties):
        """Periodic (BvK) property batch: energy + analytic forces +
        analytic stress (single-SCF for closed shells, FD fallback for open
        shells); folds k-point supercell results back to the primitive
        cell (cell-major replica order, home cell first).

        ``atoms.pbc`` is passed through per axis: ``[True, True, False]`` is a
        slab, ``[True, False, False]`` a chain. The native side images only
        the periodic axes in every real-space lattice sum (exact) and keeps
        the electrostatics on the 3D Ewald sum over the vacuum-padded cell,
        which it GATES after the SCF: a charged slab/chain, a chain with a
        dipole across it, or a vacuum too thin for the replica-interaction
        bound to fall under 1e-6 Eh/cell all raise instead of returning a
        plausible number. A slab may be polar; ``self.vacuum_potential_step``
        is then the difference of the potential beyond its two faces (V). ``stress`` for a slab/chain
        is the affine-strain derivative of the computed energy with ``V``
        including the vacuum (components along the vacuum axis are the
        affine virial there, not a lattice property) -- use a
        ``FrechetCellFilter``/``UnitCellFilter`` ``mask`` that excludes the
        vacuum axis when relaxing a slab's in-plane lattice."""
        scf_conditions = self._scf_conditions(
            periodic=True, allow_nn=self.excited_state is None
        )
        if self.excited_state is not None:
            if "stress" in properties:
                raise NotImplementedError(
                    "excited_state= has energy and forces in a cell, but no stress: "
                    "relax the atoms at a fixed cell"
                )
            if self._kpoints_argument() is not None:
                raise ValueError(
                    "excited_state= in a cell is a surface of the Gamma point: one "
                    "excitation per k-point supercell has no energy per primitive "
                    "cell. Build the supercell with ase.build.make_supercell and drop kpts="
                )
        if self.stabilize:
            raise NotImplementedError(
                "stabilize=True is molecular on the Python surface in v0.4.0: "
                "the periodic single point takes no stabilized reference; use "
                "the CLI's --stab-follow on the cell"
            )
        geometry = self._resolve_atoms(None)
        if not geometry.pbc.all() and any(
            p in properties for p in ("born_effective_charges", "dielectric_tensor")
        ):
            feature = "get_born_charges" if "born_effective_charges" in properties else "get_dielectric_tensor"
            self._periodic_arrays(geometry, feature)
        need_forces = "forces" in properties
        need_stress = "stress" in properties
        if self.nn_model is not None and not self.uhf:
            # One calculation gives both, and for a model that shifts the basis
            # it is dozens of SCFs: ASE asks for one after the other.
            need_forces = need_stress = need_forces or need_stress
        nat = len(geometry)
        result = gxtb_native.periodic_single_point(
            geometry.get_atomic_numbers(),
            geometry.get_positions() / Bohr,
            geometry.get_cell()[:] / Bohr,
            charge=self.charge,
            uhf=self.uhf,
            params=self.params,
            forces=need_forces,
            stress=need_stress,
            kpoints=self.kpts,
            pbc=[bool(flag) for flag in geometry.pbc],
            **scf_conditions,
        )

        omega, excited_gradient = 0.0, None
        if self.excited_state is not None:
            numbers, positions, cell = self._periodic_arrays(geometry, "get_excitations")
            omega, excited_gradient = self._excited_surface(
                numbers,
                positions,
                need_forces,
                cell=cell,
                **self._scf_conditions(periodic=True, derived="excited-state surfaces"),
            )
        # Per-primitive-cell energy (== total energy without kpts).
        self.results["energy"] = (result["energy_per_cell"] + omega) * Hartree
        # Same per-primitive-cell convention as `energy`; identical to it at
        # the default kt = 0.
        self.results["free_energy"] = (result["free_energy_per_cell"] + omega) * Hartree
        if need_forces:
            # With kpts the native call ran on the replicated supercell;
            # replica symmetry lets the home-cell rows (first nat atoms,
            # cell-major order) stand for the primitive cell.
            forces = (
                np.asarray(result["forces"], dtype=float)[:nat]
                if excited_gradient is None
                else -np.asarray(excited_gradient, dtype=float)
            )
            self.results["forces"] = forces * (Hartree / Bohr)
        if need_stress:
            # sigma is intensive; ASE wants the Voigt 6-vector in eV/A^3.
            stress = np.asarray(result["stress"], dtype=float) * (Hartree / Bohr**3)
            self.results["stress"] = np.array(
                [
                    stress[0, 0],
                    stress[1, 1],
                    stress[2, 2],
                    stress[1, 2],
                    stress[0, 2],
                    stress[0, 1],
                ]
            )
        charges = result["charges"]
        if charges is not None:
            self.results["charges"] = np.asarray(charges, dtype=float)[:nat]
        step = result["vacuum_potential_step"]
        self.vacuum_potential_step = None if step is None else step * Hartree
        self.energy_breakdown = result["energy_breakdown"]

        # ASE property 'born_effective_charges' (natoms, 3, 3), in units of e.
        # These are the MODEL charges Z_model (static Mulliken + the
        # supercell-CPHF charge-flow term), acoustic-sum-rule projected -- NOT
        # the first-principles Berry-phase Z*, which is design §6. They are
        # computed on the PRIMITIVE cell with `born_replication`, independently
        # of `kpts`, and only when asked for: the construction costs an extra
        # SCF plus 3*nat CPHF columns.
        if "born_effective_charges" in properties:
            born = self.get_born_charges(atoms=self.atoms)
            self.results["born_effective_charges"] = np.asarray(
                born["born"], dtype=float
            )

        # ASE property 'dielectric_tensor' (3, 3), dimensionless: the
        # FIRST-PRINCIPLES eps_infinity of the d/dk-DFPT route (design section 6)
        # on `dfpt_replication`, computed only when asked for (three field
        # response solves on top of a supercell SCF).
        #
        # UNRELATED to the phonon band path's eps_infinity: `get_phonon_band(
        # epsilon=...)` takes eps_infinity as an INPUT and does NOT consume
        # this tensor. Setting one does not change the other.
        #
        # The bare (3, 3) array is what ASE's property vocabulary can hold; the
        # diagnostics (symmetry residual, smallest eigenvalue, provenance,
        # convergence) come back from `get_dielectric_tensor()`, and the
        # convergence verdict also lands on `self.converged` / `self.warnings`
        # via `_record` -- never in `results`, which is ASE's namespace.
        if "dielectric_tensor" in properties:
            dielectric = self.get_dielectric_tensor(atoms=self.atoms)
            self.results["dielectric_tensor"] = np.asarray(
                dielectric["epsilon_infinity"], dtype=float
            )

    @_au.ase_result(
        (_au._ENERGY, "energies"),
        (_au._GRADIENT, "excitation_gradient total_gradient"),
        (_au._HESSIAN, "omega_hessian total_hessian permutation_asymmetry"),
        (_au._DIPOLE, "transition_dipoles"),
    )
    def get_excitations(
        self,
        atoms=None,
        n_states=5,
        method=None,
        triplets=False,
        tolerance=None,
        gradient_state=None,
        hessian_state=None,
        time_odd_exchange=False,
        diffuse=False,
        memory_limit_mib=None,
        excitation_shifts=None,
    ):
        """TD-g-xTB excited states in eV, with transition dipoles in e angstrom
        and optional gradients in eV/angstrom. `hessian_state` (1-based)
        additionally returns the analytic excited-state Hessian
        `excited_hessian` (eV/angstrom^2)
        with projected excited-state frequencies. Both take every isolated
        singlet, triplet and open-shell root, TDA and RPA. The lowest
        restricted TDA doublet has a Cartesian Hessian when one quadratic
        branch stays lowest in all directions. Other unresolved manifolds
        raise an error.
        g-xTB is ground-state parameterized -- treat absolute excitation
        energies as qualitative.

        ``time_odd_exchange=True`` keeps the whole electron-hole attraction
        in TDA and RPA (energies and strengths, likely wrong: not compared
        with reference data).

        ``diffuse=True`` adds diffuse functions to the space of the excited
        electron: energies, strengths and gradients of isolated closed-shell molecules
        of H, C, N and O, likely wrong and flagged by a warning. ``memory_limit_mib`` bounds
        its matrices, and ``excitation_shifts`` (hartree) and the result keys
        are those of :func:`gxtb_native.excitations`; 'shift_derivatives'
        are pure numbers. See docs/diffuse-response.md.

        A bulk crystal gives the vertical excitations of its cell with
        velocity-gauge strengths only. The calculator's ``kpts`` select the
        Born-von Karman supercell, and the gradient and Hessian then list all
        of its atoms."""
        numbers, positions, conditions = self._molecular_or_crystal(
            atoms, "get_excitations", allow_nn=True
        )
        result = self._record(gxtb_native.excitations(
            numbers,
            positions,
            charge=self.charge,
            uhf=self.uhf,
            params=self.params,
            n_states=int(n_states),
            method=self.td_method if method is None else str(method),
            triplets=bool(triplets),
            tolerance=self.td_tolerance if tolerance is None else float(tolerance),
            gradient_state=gradient_state,
            hessian_state=hessian_state,
            time_odd_exchange=bool(time_odd_exchange),
            diffuse=bool(diffuse),
            memory_limit_mib=memory_limit_mib,
            excitation_shifts=excitation_shifts,
            **conditions,
        ))
        self.last_excitations = result
        return result

    def get_ionic_virtual_orbitals(self, atoms=None, **kwargs):
        """Compute vertical ionic-core attachment levels and AO coefficients in atomic units."""
        return self._ionic_calculation(gxtb_native.ionic_virtual_orbitals, atoms, kwargs)

    def get_ionic_parent_excitations(self, atoms=None, **kwargs):
        """Compute parent-to-attachment vertical energies, dipoles and oscillator strengths, in atomic units."""
        return self._ionic_calculation(gxtb_native.ionic_parent_excitations, atoms, kwargs)

    def get_ionic_energy_gradient(self, atoms=None, **kwargs):
        """Return frozen-core analytic nuclear gradients in hartree per bohr."""
        return self._ionic_calculation(gxtb_native.ionic_energy_gradient, atoms, kwargs)

    def get_ionic_energy_hessian(self, atoms=None, **kwargs):
        """Analytic frozen-ion Cartesian energy Hessians in Hartree per bohr squared."""
        return self._ionic_calculation(gxtb_native.ionic_energy_hessian, atoms, kwargs)

    def get_ionic_attachment_excitations(self, atoms=None, **kwargs):
        """Compute absorption within the frozen ionic attachment spectrum, in atomic units."""
        return self._ionic_calculation(gxtb_native.ionic_attachment_excitations, atoms, kwargs)

    def get_extended_excitations(self, atoms=None, **kwargs):
        """Compute self-consistent augmented TDA or full RPA spectra in atomic units."""
        return self._ionic_calculation(gxtb_native.extended_excitations, atoms, kwargs)

    def get_extended_energy_gradient(self, atoms=None, **kwargs):
        """Analytic augmented ground and optional excited-surface nuclear gradients, in hartree per bohr."""
        return self._ionic_calculation(gxtb_native.extended_energy_gradient, atoms, kwargs)

    def get_extended_energy_hessian(self, atoms=None, **kwargs):
        """Analytic augmented ground and optional excited-surface Cartesian Hessians, in hartree per bohr squared."""
        return self._ionic_calculation(gxtb_native.extended_energy_hessian, atoms, kwargs)

    def get_ionic_spin_orbit_excitations(self, atoms=None, **kwargs):
        """Compute atomic spin-orbit line strengths for Fr, Ra⁺ or Lr¹⁶⁺, in atomic units."""
        return self._ionic_calculation(gxtb_native.ionic_spin_orbit_excitations, atoms, kwargs)

    def get_ionic_two_component_excitations(self, atoms=None, **kwargs):
        """Two-component attachment levels and lines with Fr, Ra or Lr spin-orbit cores, in atomic units."""
        return self._ionic_calculation(gxtb_native.ionic_two_component_excitations, atoms, kwargs)

    @_au.ase_result(
        (_au._ENERGY, "omega"),
    )
    def get_ionic_mcd_curie(self, atoms=None, **kwargs):
        """Faraday C and its thermal line-strength slope in Gaussian atomic units."""
        return self._ionic_calculation(gxtb_native.ionic_mcd_curie, atoms, kwargs)

    @_au.ase_result(
        (_au._ENERGY, "omega"),
        suffixes=True,
    )
    def get_molecular_mcd_curie(self, atoms=None, *, guide_charge, active_orbitals, **kwargs):
        """Molecular Faraday C from a correlated active-space CI multiplet."""
        numbers, positions = self._molecular_arrays(atoms, "get_molecular_mcd_curie")
        conditions = self._scf_conditions(derived="get_molecular_mcd_curie", allow_field=True)
        conditions.update(kwargs)
        return self._record(gxtb_native.molecular_mcd_curie(
            numbers, positions, guide_charge=guide_charge, active_orbitals=active_orbitals,
            params=self.params, charge=self.charge, efield=self.efield, **conditions,
        ))

    @_au.ase_result(
        suffixes=True,
    )
    def _ionic_calculation(self, function, atoms, kwargs):
        method = "get_" + function.__name__
        numbers, positions = self._molecular_arrays(atoms, method)
        if self._kpoints_argument() is not None:
            raise ValueError("ionic virtual orbitals require an isolated molecule without a k mesh")
        settings = self._scf_conditions(derived=method)
        solvent = settings.pop("solvent")
        solvent_params = settings.pop("solvent_params")
        if self.efield is not None or solvent is not None or solvent_params is not None:
            raise ValueError("ionic virtual orbitals require a field-free gas-phase molecule")
        if self.excited_state is not None or self.roks:
            raise ValueError("ionic virtual orbitals require a ground-state parent")
        settings.update(kwargs)
        return self._record(function(
            numbers, positions, charge=self.charge, uhf=self.uhf, params=self.params, **settings
        ))

    @_au.ase_result(
        (_au._ENERGY, "energy energy_electronic uhf_energy_electronic entropy_term"),
        (_au._GRADIENT, "gradient nn_gradient_correction_max"),
        (_au._HESSIAN, "hessian frozen asymmetry"),
        (_au._STRESS, "stress"),
        (_au._DIPOLE, "dipole"),
        (_au._VOLUME, "polarizability"),
    )
    def get_roks(self, atoms=None, tolerance=1e-9, hessian=False, stress=False):
        """The ROKS reference of the open-shell system and its ANALYTIC
        nuclear gradient (theory section 31), in eV and angstrom.

        Uses the calculator's charge, uhf (unpaired electrons, >= 1), etemp,
        efield, solvent, cpcmx and nn_model. ``hessian=True`` adds the
        ANALYTIC Hessian (theory section 31.10) with the harmonic frequencies
        in cm^-1, and for a molecule the IR intensities in km/mol, the static
        polarizability and the atomic polar tensors (``apt``, in e).

        A periodic ``Atoms`` runs on the calculator's Gamma-centered ``kpts``
        and its ``pbc`` axes. Its energies and gradient are per input cell,
        ``stress=True`` adds the analytic stress, and the Hessian is that of
        cell-periodic displacements. The field, the solvents and the network
        are molecular. ``tolerance`` and ``gradient_max`` are in hartree."""
        geometry = self._resolve_atoms(atoms)
        if stress and not geometry.pbc.any():
            raise ValueError("get_roks: stress=True requires a periodic Atoms object")
        return self._roks_result(
            geometry, tolerance=tolerance, hessian=hessian, stress=stress
        )

    @_au.ase_result(
        (_au._ENERGY, "reference_energy_electronic omega energy_electronic energy omega_without_antisymmetric_exchange gap"),
        (_au._GRADIENT, "gradient reference_gradient"),
        (_au._HESSIAN, "hessian reference_hessian excitation_hessian asymmetry"),
        (_au._DIPOLE, "transition_dipole"),
    )
    def get_mrsf(
        self,
        atoms=None,
        n_states=3,
        kernel=None,
        coupling=None,
        gradient_state=None,
        tolerance=None,
        hessian_state=None,
    ):
        """MRSF-TDA states from the M_s = 1 ROKS triplet (theory section 31):
        singlets and triplets with <S^2>, oscillator strengths S0 -> Sn, and
        optionally the ANALYTIC gradient of one state (``gradient_state`` =
        "S<k>" / "T<k>", 0-based within the channel; S0 is the lowest
        singlet) and the ANALYTIC Hessian of one state (``hessian_state``,
        the same labels; theory section 31.10). The calculator describes a
        SINGLET (``uhf=0``, the default: a closed-shell molecule, whose ground
        state is then S0, not the RHF) or the TRIPLET (``uhf=2``); both run on
        the ROKS triplet of the same electron count and give the same states.
        An odd electron count (a doublet) is outside MRSF and refused. Native
        atomic units (the dict also carries ``omega_ev``; the Hessian is in
        Eh/bohr^2).

        The calculator's efield, solvent and cpcmx act on the reference, its
        states and their derivatives. A periodic ``Atoms`` gives the states
        of the cell at Gamma; use a supercell in place of ``kpts``."""
        geometry = self._resolve_atoms(atoms)
        configured = [
            name
            for name, value in (
                ("nn_model", self.nn_model),
                ("etemp", self.etemp),
            )
            if value is not None
        ]
        if configured or self.unrestricted:
            raise ValueError(
                "get_mrsf runs the integer ROKS triplet and carries "
                f"none of {configured or ['unrestricted']}; answering would "
                "mislabel the states. Drop them for MRSF"
            )
        if self.uhf not in (0, 2):
            raise ValueError(
                "get_mrsf describes a singlet (uhf=0) or a triplet (uhf=2) through "
                "the ROKS TRIPLET of the same electron count; uhf="
                f"{self.uhf} has no such reference (doublets and quartets are "
                "outside MRSF)"
            )
        if self._kpoints_argument() is not None:
            raise ValueError(
                "get_mrsf gives the states of the cell at Gamma; repeat the "
                "Atoms object in place of kpts"
            )
        if geometry.pbc.any():
            settings = dict(
                cell=geometry.get_cell()[:] / Bohr,
                pbc=[bool(flag) for flag in geometry.pbc],
                **self._scf_conditions(periodic=True, derived="get_mrsf", allow_field=True),
            )
        else:
            settings = dict(efield=self.efield, **self._scf_conditions(derived="get_mrsf", allow_field=True))
        settings.pop("etemp")
        return self._record(gxtb_native.mrsf(
            geometry.get_atomic_numbers(),
            geometry.get_positions() / Bohr,
            **settings,
            charge=self.charge,
            uhf=self.uhf,
            params=self.params,
            n_states=int(n_states),
            kernel=None if kernel is None else str(kernel),
            coupling=None if coupling is None else str(coupling),
            gradient_state=None if gradient_state is None else str(gradient_state),
            tolerance=None if tolerance is None else float(tolerance),
            hessian_state=None if hessian_state is None else str(hessian_state),
        ))

    @_au.ase_result(
        (_au._LENGTH, "origin"),
        (_au._HESSIAN, "hessian_antisymmetry"),
    )
    def get_vcd(self, atoms=None, origin=None, fwhm=10.0, start=0.0,
                stop=4000.0, points=2001, profile="lorentzian"):
        """Analytic harmonic VCD and signed continuous spectrum in cm^-1.

        Common-origin orbital magnetic model, including effective-core nuclear
        AAT. ``origin`` is in bohr; default is the reference centre of mass.
        Strengths are experimental and depend on origin in a finite basis.
        """
        numbers, positions = self._molecular_arrays(atoms, "get_vcd")
        return self._record(gxtb_native.vcd(numbers, positions, charge=self.charge,
            uhf=self.uhf, params=self.params, origin=origin, fwhm=fwhm,
            start=start, stop=stop, points=points, profile=profile,
            **self._scf_conditions(derived="get_vcd")))

    def get_ecd_spectrum(self, atoms=None, n_states=5, method=None,
                         triplets=False, tolerance=None, origin=None,
                         fwhm=0.4, start=None, stop=None, points=2001,
                         profile="gaussian", gauge="length"):
        """Continuous ECD in eV, from one TD calculation, retaining its report.

        Width is FWHM. Returns signed rotatory density and differential molar
        extinction in L/mol/cm; companion wavelengths are not a per-nm density.
        """
        sticks = self.get_td_ecd(atoms=atoms, n_states=n_states, method=method,
                                 triplets=triplets, tolerance=tolerance, origin=origin)
        return self._record(gxtb_native.ecd_spectrum(sticks, fwhm=fwhm, start=start,
            stop=stop, points=points, profile=profile, gauge=gauge))

    @_au.ase_result(
        (_au._ENERGY, "omega"),
        (_au._LENGTH, "origin"),
    )
    def get_td_ecd(
        self,
        atoms=None,
        n_states=5,
        method=None,
        triplets=False,
        tolerance=None,
        origin=None,
        time_odd_exchange=False,
    ):
        """ECD rotatory strengths of the TD excited states, BOTH gauges.

        ``R = Im(<0|mu|n>.<n|m|0>)`` with ``mu = -r``, ``m = -L/2c``, about
        ONE global gauge origin (``origin``, in BOHR -- native atomic units,
        like the rest of ``gxtb_native``; the default is the coordinate
        origin). The dict carries ``rotatory_length``/``rotatory_velocity`` in
        atomic units and ``*_cgs`` in 1e-40 esu^2 cm^2, the unit other
        programs print. ``omega_ev`` is in eV.

        ``rotatory_velocity`` does NOT depend on ``origin``;
        ``rotatory_length`` does. The ``gauge_ratio`` column is a BASIS
        diagnostic (the gauges agree only in a complete basis) and is
        ``[experimental]``.

        ``time_odd_exchange=True`` takes the states of
        :meth:`get_excitations` with the same option.

        MOLECULAR ONLY. A periodic ``Atoms`` is REFUSED: the length-gauge
        position operator is ``i d/dk`` under PBC, so a rotatory strength
        built on the crate's zeroed periodic dipole would be a silent zero."""
        numbers, positions = self._molecular_arrays(atoms, "get_td_ecd")
        return self._record(gxtb_native.td_ecd(
            numbers,
            positions,
            charge=self.charge,
            uhf=self.uhf,
            params=self.params,
            n_states=int(n_states),
            method=self.td_method if method is None else str(method),
            triplets=bool(triplets),
            tolerance=self.td_tolerance if tolerance is None else float(tolerance),
            origin=origin,
            time_odd_exchange=bool(time_odd_exchange),
            efield=self.efield,
            **self._scf_conditions(derived="get_td_ecd", allow_nn=True, allow_field=True),
        ))

    def get_polarizability(
        self,
        atoms=None,
        response_max_iterations=None,
        response_tolerance=None,
        response_accept_residual=None,
        response_divergence_factor=None,
        response_min_denominator=None,
        response_preconditioner_floor=None,
        magnetic_field=None,
        diffuse=False,
        memory_limit_mib=None,
    ):
        """Static dipole polarizability volume tensor (angstrom^3), shape (3, 3).

        The method and the ASE polarizability property use the same units.
        Pass ``magnetic_field`` in Gaussian atomic units to use the complex
        molecular SCF at that field.
        Static post-SCF CPCM-X includes the restoring response for real
        collinear references with integer or thermal occupations.

        ``diffuse=True`` takes the response from added diffuse functions,
        without two-electron integrals (isolated closed-shell molecules of H,
        C, N and O in the gas phase), and ``memory_limit_mib`` bounds its
        matrices. See docs/diffuse-response.md.

        MOLECULAR ONLY (the CPHF route here has no periodic branch): a
        periodic ``Atoms`` is REFUSED rather than silently computed without
        its cell.

        The six ``response_*`` keywords are the design §2.2 solver controls
        (docs/interfaces.md, "The response-solver options"); each defaults to the
        ``GxTB(...)`` constructor value, and passing one here overrides it for
        THIS call only. ``response_max_iterations`` caps the CPHF CG loop
        (default 500) and exists so the convergence-report policy is testable
        from ASE: at 1 the tensor is still returned, ``calc.converged`` is
        False and every ``WARNING [cpscf]`` line is in ``calc.warnings`` and
        raised as a Python warning. Lower a threshold for that purpose only."""
        numbers, positions = self._molecular_arrays(atoms, "get_polarizability")
        result = self._record(gxtb_native.polarizability(
            numbers,
            positions,
            charge=self.charge,
            uhf=self.uhf,
            params=self.params,
            efield=self.efield,
            magnetic_field=magnetic_field,
            diffuse=diffuse,
            memory_limit_mib=memory_limit_mib,
            **self._response_conditions(
                response_max_iterations=response_max_iterations,
                response_tolerance=response_tolerance,
                response_accept_residual=response_accept_residual,
                response_divergence_factor=response_divergence_factor,
                response_min_denominator=response_min_denominator,
                response_preconditioner_floor=response_preconditioner_floor,
            ),
            **self._scf_conditions(derived="get_polarizability", allow_nn=True, allow_field=True),
        ))
        return np.asarray(result["tensor"]) * Bohr**3

    @_au.ase_result(
        (_au._HESSIAN, "hessian hessian_asr_residual hessian_antisymmetry"),
        (_au._AREA, "dalpha_dr"),
    )
    def get_vibrational_spectra(
        self,
        atoms=None,
        ir=True,
        raman=False,
        diffuse=False,
        memory_limit_mib=None,
        **response_overrides,
    ):
        """Harmonic modes with IR intensities (km/mol) and/or Raman activities
        (A^4/amu) — the native ``vibrational_spectra`` dict: frequencies in
        cm^-1, with the APT and polarizability derivative tensors in
        e and angstrom^2, respectively. The Hessian engine follows ``hessian_method``. Expensive
        (builds the Hessian). The analytic APT and Raman include isothermal
        occupation response at positive electronic temperature. Molecular
        Raman allows a static electric bias and uses nine solves for
        closed-shell gas phase or ALPB and for thermal gas-phase open shells.
        Integer-occupation open shells in the gas phase use 3N+3 coupled
        solves. Derivative provenance names the method, and the geometry
        difference route gives its reason in ``warnings``. With roks=True the
        modes and the IR intensities are those of the ROKS surface. With
        nn_model= everything belongs to the NN-xTB energy; the property
        derivatives are then differences over displaced geometries.

        ``diffuse=True`` takes dalpha/dR, and with it the Raman activities,
        from a response with added diffuse functions; the modes and the IR
        intensities do not change. It needs ``raman=True``.
        ``memory_limit_mib`` bounds its matrices. See
        docs/diffuse-response.md.

        MOLECULAR ONLY: a periodic ``Atoms`` is REFUSED (use ``get_phonons()``
        / ``get_phonon_band()`` for a cell)."""
        atoms = self._resolve_atoms(atoms)
        numbers, positions = self._molecular_arrays(atoms, "get_vibrational_spectra")
        if self.roks:
            if diffuse or memory_limit_mib is not None:
                raise NotImplementedError(
                    "the response with diffuse functions needs a closed-shell reference"
                )
            if raman:
                raise NotImplementedError(
                    "ROKS Raman activities need the third derivative of the ROKS energy"
                )
            result = self._roks_hessian_result(atoms, response_overrides)
            return gxtb_native.ResultDict(
                frequencies_cm=result["frequencies_cm"],
                ir_intensities=result["ir_intensities"] if ir else None,
                raman_activities=None,
                apt=result["apt"] if ir else None,
                hessian=result["hessian"]["hessian"],
                hessian_antisymmetry=result["hessian"]["asymmetry"],
                converged=result["converged"],
                max_residual=result["max_residual"],
                reference="ROKS",
                warnings=result["warnings"],
            )
        return self._record(gxtb_native.vibrational_spectra(
            numbers,
            positions,
            masses=atoms.get_masses() if atoms.has("masses") else None,
            charge=self.charge,
            uhf=self.uhf,
            params=self.params,
            ir=ir,
            raman=raman,
            efield=self.efield,
            method=self.hessian_method,
            step_bohr=self.hessian_step_bohr,
            **self._response_conditions(**response_overrides),
            diffuse=diffuse,
            memory_limit_mib=memory_limit_mib,
            **self._scf_conditions(derived="get_vibrational_spectra", allow_nn=True, allow_field=True),
        ))

    def _roks_hessian_result(self, atoms, response_overrides=None):
        """The native ROKS result with its Hessian, for the standard harmonic
        methods of a ``roks=True`` calculator. Atomic units."""
        if self.hessian_method != "analytic":
            raise NotImplementedError("the ROKS Hessian requires hessian_method='analytic'")
        if self._response_conditions(**(response_overrides or {})):
            raise ValueError("the ROKS Hessian uses its own orbital-response solver settings")
        return self._roks_result(atoms, hessian=True)

    def get_hessian_report(self, atoms=None):
        """``get_hessian()`` WITH the design §2.2 convergence report, as a dict.

        Keys: ``hessian`` (3N, 3N, **eV/Angstrom**2**, the same array
        ``get_hessian()`` returns), ``converged``, ``max_residual``,
        ``antisymmetry`` (eV/Angstrom**2, measured before symmetrization),
        ``provenance``, ``warnings``, ``messages``.

        Everything ``get_hessian()`` records on ``self.converged`` /
        ``self.warnings`` is recorded here too -- this method just also HANDS
        YOU the report instead of only filing it. With roks=True the
        report also identifies the ROKS reference.
        """
        atoms = self._resolve_atoms(atoms)
        if self.roks:
            reference = self._roks_hessian_result(atoms)
            derived = reference["hessian"]
            factor = Hartree / Bohr**2
            return gxtb_native.ResultDict(
                hessian=np.asarray(derived["hessian"], dtype=float) * factor,
                converged=reference["converged"],
                max_residual=derived["max_residual"],
                antisymmetry=derived["asymmetry"] * factor,
                provenance="Analytic",
                reference="ROKS",
                warnings=reference["warnings"],
                messages=[],
            )
        numbers, positions_bohr, geometry = self._harmonic_arrays(atoms)
        report = self._record(gxtb_native.hessian_report(
            numbers,
            positions_bohr,
            **geometry,
            charge=self.charge,
            uhf=self.uhf,
            params=self.params,
            efield=self.efield,
            step_bohr=self.hessian_step_bohr,
            method=self.hessian_method,
            # allow_nn: the native entry point takes `nn_model=` and returns the
            # Hessian of the NN-xTB energy.
            **self._response_conditions(),
            **self._scf_conditions(derived="get_hessian", allow_nn=True, allow_field=True),
        ))
        # Hartree/Bohr**2 -> eV/Angstrom**2, on a COPY of the dict, so the
        # caller cannot be handed a mixed-unit object.
        converted = dict(report)
        converted["hessian"] = np.asarray(report["hessian"], dtype=float) * (
            Hartree / Bohr**2
        )
        if report["antisymmetry"] is not None:
            converted["antisymmetry"] = report["antisymmetry"] * (Hartree / Bohr**2)
        return gxtb_native.ResultDict(converted)

    def get_hessian(self, atoms=None):
        """Cartesian Hessian in eV/Angstrom**2, shape (3N, 3N).

        Computed on demand only (this is NOT part of the standard property set,
        so it never runs during ``get_potential_energy``/``get_forces``). With
        ``hessian_method='numerical'`` it uses ``2 * 3N``
        analytic-gradient evaluations; with ``'analytic'`` (the default) it is
        the fully-analytic relaxed Hessian from ONE SCF.

        **The design §2.2 convergence report lands on the CALCULATOR.** This call
        goes through the native ``hessian_report`` and passes the dict through
        ``_record``, so afterwards ``self.converged`` is the AND over every
        CPHF/UCPHF solve behind the matrix (or, with
        ``hessian_method='numerical'``, over the 6N displaced SCFs) and
        ``self.warnings`` carries the ``WARNING [cpscf]`` lines. Previously
        it called the bare-array native ``hessian``, which ``_record``
        ignored because it is not a dict -- so ``calc.converged`` kept whatever
        value the previous call had left, and a Hessian built on a stalled CPHF
        read as converged. Use ``get_hessian_report()`` when you want the
        verdict returned rather than filed.

        A periodic structure uses its cell and periodic axes at Gamma.
        With roks=True the Hessian follows the analytic ROKS surface. The Cartesian electronic Hessian is independent of isotope
        masses.
        """
        return self.get_hessian_report(atoms)["hessian"]

    @_au.ase_result((_au._HESSIAN, "antisymmetry"))
    def get_frequencies_report(self, atoms=None):
        """``get_frequencies()`` WITH the design §2.2 convergence report, as a dict.

        Keys: ``frequencies_cm`` (3N,), ``converged``, ``max_residual``,
        ``antisymmetry``, ``provenance``, ``warnings``, ``messages``. The
        diagonalization adds no solve of its own, so every report key is the
        HESSIAN's verdict.
        """
        atoms = self._resolve_atoms(atoms)
        if self.roks:
            reference = self._roks_hessian_result(atoms)
            return gxtb_native.ResultDict(
                frequencies_cm=reference["frequencies_cm"],
                converged=reference["converged"],
                max_residual=reference["max_residual"],
                antisymmetry=reference["hessian"]["asymmetry"],
                provenance="Analytic",
                reference="ROKS",
                warnings=reference["warnings"],
                messages=[],
            )
        numbers, positions_bohr, geometry = self._harmonic_arrays(atoms)
        return self._record(gxtb_native.frequencies_report(
            numbers,
            positions_bohr,
            masses=atoms.get_masses() if atoms.has("masses") else None,
            **geometry,
            charge=self.charge,
            uhf=self.uhf,
            params=self.params,
            efield=self.efield,
            step_bohr=self.hessian_step_bohr,
            method=self.hessian_method,
            **self._response_conditions(),
            **self._scf_conditions(derived="get_frequencies", allow_nn=True, allow_field=True),
        ))

    def get_frequencies(self, atoms=None):
        """Harmonic vibrational frequencies in cm^-1, shape (3N,).

        Computed on demand only (never part of the standard property set). cm^-1
        is unit-system independent, so no eV/Angstrom conversion is applied. The
        translations and the rotations allowed by symmetry appear as exact
        zeros. A fixed electric field permits only axial rotation, so
        physical librations remain in the spectrum. Negative values are
        imaginary modes. For the per-mode
        ``rigid_body`` flag and the projection diagnostics use
        ``get_vibrational_spectra()``.

        **The design §2.2 convergence report lands on the CALCULATOR**, exactly as
        for ``get_hessian()``: this goes through the native
        ``frequencies_report`` and ``_record``, so ``self.converged`` and
        ``self.warnings`` describe the Hessian these frequencies came from.
        ``get_frequencies_report()`` returns that report instead of only filing
        it.

        In periodic cells this returns Gamma frequencies and projects out the
        three rigid translations. Explicit ASE atomic masses are in amu.
        """
        return self.get_frequencies_report(atoms)["frequencies_cm"]

    def get_orbitals(self, atoms=None):
        """The converged SCC electronic state, eV units.

        Runs one SCF and returns a dict with ``restricted`` / ``alpha`` /
        ``beta`` sub-dicts (each ``None`` when the channel is absent) plus the
        overall ``homo_lumo_gap`` (eV). Each sub-dict holds ``energies`` (eV),
        ``coefficients`` (nao x nmo, dimensionless), ``occupations``, the
        ``homo``/``lumo`` MO indices and ``homo_energy``/``lumo_energy``/
        ``homo_lumo_gap`` (eV). MO energies use ASE's eV convention; the
        coefficients are the same dimensionless AO-basis MO coefficients the
        native (atomic-units) API returns. The occupations are the filling
        THIS run used: with ``GxTB(etemp=...)`` they are the Fermi
        occupations, FRACTIONAL near the gap, and identical to the CLI's
        ``--orbitals`` column.

        MOLECULAR ONLY: a periodic ``Atoms`` is REFUSED. ``single_point`` has
        no cell argument, so accepting one would return the MOs of the
        isolated fragment; the periodic electronic structure is
        ``get_bands()`` / ``get_dos()``.
        """
        numbers, positions_bohr = self._molecular_arrays(atoms, "get_orbitals")
        result = gxtb_native.single_point(
            numbers,
            positions_bohr,
            charge=self.charge,
            uhf=self.uhf,
            params=self.params,
            efield=self.efield,
            gradient=False,
            orbitals=True,
            stabilize=self.stabilize,
            **self._scf_conditions(),
        )
        return _orbitals_to_ev(result["orbitals"])

    # -----------------------------------------------------------------
    # the design notes 11c the surface-wiring backlog: every implemented feature reachable from ASE.
    #
    # Three of these are ASE STANDARD property names and go through
    # ``implemented_properties`` / ``calculate`` ('polarizability',
    # 'born_effective_charges', 'dielectric_tensor'); the rest have no
    # standard name and are ``get_<feature>()`` methods that delegate to
    # ``gxtb_native``.
    #
    # ONE standard name is deliberately NOT implemented: 'polarization'. It IS
    # in this ASE version's ``all_properties``, but the Berry-phase P is
    # defined only MODULO the polarization quantum a/V, and a bare 3-vector in
    # ``results`` is one branch of a multivalued quantity with no room for the
    # 'quantum' / 'sampled' / 'determined' fields that say so. It is
    # ``get_polarization()`` instead, returning the whole dict; the wiring
    # tests assert both halves of that decision.
    #
    # UNITS: the native results are ATOMIC UNITS and spectroscopic units
    # (cm^-1, GPa, MHz, dimensionless gammas), and the get_* methods return
    # them UNCONVERTED. That is deliberate. A Grueneisen parameter and a
    # permutation-asymmetry error bar have no eV/Angstrom form, and silently
    # rescaling half a result dict would be worse than one documented
    # convention. Each method says which units it returns.
    #
    # Every dict from a feature backed by a library report carries 'messages'
    # and 'warnings'. READ 'warnings' -- they carry the withheld-term and
    # validity verdicts.
    # -----------------------------------------------------------------

    @staticmethod
    def feature_registry():
        """The three-surface feature registry, as a list of dicts.

        The SAME rows `gxtb_rs::features::feature_registry()` gives the Rust
        wiring tests: `id`, `rust_entry`, `python_name`, `ase_name`, `status`
        and (for a `NotWired` row) `reason`. It is on the calculator so an ASE
        user can ask "what can this calculator do, and under what name" from
        the object they already have, instead of reading the README:

        >>> from gxtb_rs.gxtb_ase import GxTB              # doctest: +SKIP
        >>> [r["id"] for r in GxTB.feature_registry()      # doctest: +SKIP
        ...  if r["ase_name"] is None and r["status"] == "wired"]

        `python/tests` iterates these rows rather than a hand-kept copy of the
        name lists, which is what makes the Rust registry the single source of
        truth for all three surfaces (the design notes 11c surface completion).
        """
        from . import gxtb_rs as _native  # the compiled extension

        return _native.feature_registry()

    def _harmonic_arrays(self, atoms):
        """Return Cartesian geometry in bohr and preserve the periodic axes."""
        geometry = {}
        if atoms.pbc.any():
            grid = self._kpoints_argument()
            if grid is not None and tuple(grid) != (1, 1, 1):
                raise ValueError("periodic Hessians and frequencies use Gamma electronic sampling")
            geometry = {"cell": atoms.get_cell()[:] / Bohr, "pbc": atoms.pbc.tolist()}
        return atoms.get_atomic_numbers(), atoms.get_positions() / Bohr, geometry

    def _molecular_arrays(self, atoms, feature):
        """Return molecular positions in bohr for a molecule-only feature."""
        atoms = self._resolve_atoms(atoms)
        if atoms.pbc.any():
            raise NotImplementedError(
                f"{feature} is molecular-only: this Atoms object has periodic boundary conditions"
            )
        if feature in {"get_vcd", "get_anharmonic", "get_anharmonic_intensities", "get_franck_condon", "get_vibronic_absorption"}:
            self._require_element_masses(atoms, feature)
        return atoms.get_atomic_numbers(), atoms.get_positions() / Bohr

    def _molecular_or_crystal(self, atoms, feature, allow_nn=False):
        """Arguments of a uniform-magnetic-field property.

        Returns numbers, positions in bohr, and the keywords that select a
        bulk crystal on the calculator's ``kpts`` or a molecule."""
        atoms = self._resolve_atoms(atoms)
        if not atoms.pbc.any():
            numbers, positions = self._molecular_arrays(atoms, feature)
            return numbers, positions, dict(
                efield=self.efield,
                **self._scf_conditions(derived=feature, allow_nn=allow_nn, allow_field=True),
            )
        numbers, positions, cell = self._periodic_arrays(atoms, feature)
        return numbers, positions, dict(
            cell=cell,
            kpoints=self._kpoints_argument(),
            **self._scf_conditions(periodic=True, derived=feature, allow_nn=allow_nn, allow_field=True),
        )

    @staticmethod
    def _require_element_masses(atoms, feature):
        if atoms.has("masses"):
            from ase.data import atomic_masses
            if not np.array_equal(atoms.get_masses(), atomic_masses[atoms.numbers]):
                raise NotImplementedError(f"{feature} uses element masses and does not support isotope substitution")

    def _kpoints_argument(self):
        """The calculator's k grid as a native ``kpoints`` argument: a list, or
        None for no grid or the trivial Gamma grid (0.4.1)."""
        if self.kpts is None or all(int(n) == 1 for n in self.kpts):
            return None
        return [int(n) for n in self.kpts]

    def _grid_for(self, feature, replication, configured):
        """The torus of a helper whose ``replication`` IS its electronic k
        grid (``_KPTS_AS_REPLICATION``, 0.4.1), in this order: the call's own
        ``replication``; the calculator's replication setting for the family
        (``configured``: ``dfpt_``, ``born_`` or ``phonon_replication``) when
        it is not the Gamma default; the calculator's ``kpts``; Gamma. When a
        grid chosen before ``kpts`` differs from it, the unused ``kpts`` is
        named, never dropped silently."""
        grid = self._kpoints_argument()
        setting = [int(n) for n in configured]
        if replication is not None:
            chosen, source = [int(n) for n in replication], "replication"
        elif any(n != 1 for n in setting):
            chosen, source = setting, "the calculator's replication setting"
        elif grid is not None:
            return grid
        else:
            return setting
        if grid is not None and chosen != grid:
            line = (
                f"{feature}: {source} {tuple(chosen)} is this call's k sampling; the "
                f"calculator's kpts={tuple(grid)} is not used"
            )
            self._pending_notes.append(line)
            if line not in self.warnings:
                self.warnings.append(line)
                warnings.warn(line, stacklevel=3)
        return chosen

    def _periodic_arrays(self, atoms, feature):
        """(numbers, positions, cell) in BOHR for a periodic DERIVED feature.

        These helpers (elastic constants, phonons, Born charges, bands, ...)
        take a bare ``cell`` on the native side and therefore compute the 3D
        BULK of it. A slab or chain (mixed ``atoms.pbc``) is refused here
        rather than silently treated as its padded bulk; the energy /
        forces / stress batch is the surface that honours a mixed mask.

        ``kpts`` (0.4.1): see ``_KPTS_PASSED`` / ``_KPTS_AS_REPLICATION`` /
        ``_KPTS_REFUSED`` above. A helper in none of them computes no
        electronic structure (EXAFS), and a calculator grid is named as unused
        there, in ``self.warnings``, as a ``UserWarning`` and in the result's
        ``warnings``."""
        self._pending_notes = []
        grid = self._kpoints_argument()
        if grid is not None and feature in _KPTS_REFUSED:
            raise ValueError(
                f"{feature}: kpts={tuple(grid)} cannot be applied here. This helper "
                "displaces single atoms in its own Born-von-Karman supercell "
                "(`replication`, or the spiral's `factors`), whose size also fixes "
                "the phonon q grid; its Gamma point already IS its electronic k "
                "sampling, and a k grid on top has no single meaning. Set the "
                "helper's own grid for a denser sampling, and call it from a "
                "calculator without kpts"
            )
        if (
            grid is not None
            and feature not in _KPTS_PASSED
            and feature not in _KPTS_AS_REPLICATION
        ):
            line = (
                f"{feature}: kpts={tuple(grid)} on this calculator is NOT used by "
                "this helper: it computes no electronic structure to sample"
            )
            self._pending_notes.append(line)
            if line not in self.warnings:
                self.warnings.append(line)
                warnings.warn(line, stacklevel=3)
        atoms = self._resolve_atoms(atoms)
        if feature in {
            "get_phonons", "get_phonon_band", "get_gruneisen", "get_phonon_thermodynamics",
            "get_elastic_moduli", "get_crystal_ir", "get_electron_phonon", "get_quasi_harmonic",
            "get_christoffel_velocities",
        }:
            self._require_element_masses(atoms, feature)
        if not atoms.pbc.all():
            raise NotImplementedError(
                f"{feature} needs a 3D bulk cell: atoms.pbc must be all True. Mixed "
                "periodicity (a slab or chain) is honoured by the energy/forces/stress "
                "batch only; this helper would compute the vacuum-padded BULK instead"
            )
        cell = atoms.get_cell()[:]
        if abs(np.linalg.det(cell)) < 1e-10:
            raise ValueError(
                f"{feature} needs a non-degenerate cell; this Atoms object has "
                f"cell volume {np.linalg.det(cell):.3e} Angstrom**3"
            )
        return (
            atoms.get_atomic_numbers(),
            atoms.get_positions() / Bohr,
            cell / Bohr,
        )

    def _resolve_atoms(self, atoms: Atoms | None) -> Atoms:
        if atoms is None:
            atoms = self.atoms
        if atoms is None:
            raise ValueError("no atoms available: attach the calculator or pass atoms=")
        return atoms

    @_au.ase_result(
        (_au._ENERGY, "damping input_frequencies omega_sigma leg_frequencies lowest_excitation resonance_margin"),
        (_au._BETA, "tensor tensor_imaginary vector_z vector_z_imaginary max_abs"),
        (_au._FIELD, "field_step"),
    )
    def get_hyperpolarizability(
        self, atoms=None, field_step=None, process="static", omega=None,
        omega_2=None, damping=None, time_odd_exchange=False,
    ):
        """First hyperpolarizability beta in ATOMIC UNITS (3, 3, 3).

        ONE object at six sets of frequency arguments, printed in the standard
        beta(-w_sigma; w1, w2) notation as ``result["label"]``:
        ``process="static"`` (the default) is beta(0; 0, 0); ``"shg"`` is
        second-harmonic generation beta(-2w; w, w); ``"eope"`` the
        electro-optic (Pockels) effect beta(-w; w, 0); ``"or"`` optical
        rectification beta(0; w, -w); ``"sfg"`` beta(-(w1+w2); w1, w2) and
        ``"dfg"`` beta(-(w1-w2); w1, -w2). ``omega`` (and ``omega_2`` for
        sfg / dfg) are MAGNITUDES in HARTREE -- the process fixes the signs --
        and are required for every process but ``"static"``, which refuses
        one.

        STATIC: the symmetric 2n+1 assembly (3 response solves, no finite
        differences), reported as ``result["route"]``. This molecular response
        accepts collinear open shells, a static bias, fixed neural-network
        parameters and self-consistent CPCM-X. The undamped static post-SCF
        CPCM-X route uses analytic Taylor derivatives of the restoring free
        energy for real collinear references with integer or thermal
        occupations. A finite frequency or damping selects the derivative of
        the time-averaged restoring free energy.
        ``result["permutation_asymmetry"]`` is the error bar --
        beta is exactly index-symmetric and nothing in the construction
        enforces that; on the analytic route it is at machine precision
        (~1e-16), NOT an O(h**2) truncation error.

        FINITE FREQUENCY: the same 2n+1 assembly on three FIRST-ORDER paired
        legs per |w| group and NO second-order pair (six solves for shg /
        eope / or, nine for sfg / dfg), a closed shell or a collinear open
        shell (per spin since open-shell dynamic response, theory section 24.11),
        every leg tested against the lowest RPA excitation BEFORE any solve
        and a resonant request refused, never regularized. Kleinman symmetry
        is NOT expected at finite frequency: ``result["kleinman_dispersion"]``
        is a DISPERSION measure there (and ``permutation_asymmetry`` is
        deliberately absent), ``result["intrinsic_asymmetry"]`` the GATE (the
        two INPUT legs swapped with their frequencies) and
        ``result["overall_permutation_residual"]`` the lossless overall
        symmetry, MEASURED, with ``overall_comparisons`` saying whether the
        arguments gave anything to compare. A positive damping width per
        incident field (Hartree) returns the absorptive tensor in
        tensor_imaginary and the dispersive tensor in tensor.
        At finite electronic temperature, static response without damping
        follows equilibrium occupations at fixed electron count. The lossless
        collisionless response preserves the density eigenvalues even when
        a signed frequency sum is zero.

        ``time_odd_exchange=True`` includes the time-odd exchange kernel,
        (A-B) = Delta + K^-, the response of the complex g-xTB Hamiltonian
        that the full_complex Floquet solver uses; ``process="static"`` then
        runs the dynamic driver at the static arguments. Undamped, gapped
        molecular references at zero electronic temperature; other cases are
        refused with the reason. Off by default.
        """
        numbers, positions = self._molecular_arrays(atoms, "get_hyperpolarizability")
        extra = {} if field_step is None else {"field_step": float(field_step)}
        extra["process"] = process
        if omega is not None:
            extra["omega"] = float(omega)
        if omega_2 is not None:
            extra["omega_2"] = float(omega_2)
        if damping is not None:
            extra["damping"] = float(damping)
        if time_odd_exchange:
            extra["time_odd_exchange"] = True
        # allow_nn: the native entry point takes `nn_model=` and this method
        # passes it on, so the generic derived-helper NN refusal must not fire
        #. It is EXACT, not tolerated: beta is a pure
        # field derivative and the shifts do not depend on the field.
        return self._record(gxtb_native.hyperpolarizability(
            numbers,
            positions,
            charge=self.charge,
            uhf=self.uhf,
            params=self.params,
            efield=self.efield,
            **extra,
            **self._scf_conditions(
                derived="get_hyperpolarizability", allow_nn=True, allow_field=True
            ),
        ))

    @_au.ase_result(
        (_au._ENERGY, "damping input_frequencies omega_sigma leg_frequencies pair_frequencies lowest_excitation resonance_margin"),
        (_au._GAMMA, "tensor tensor_imaginary isotropic_average isotropic_average_imaginary max_abs"),
    )
    def get_second_hyperpolarizability(
        self, atoms=None, process="static", omega=None, damping=None,
        time_odd_exchange=False,
    ):
        """Second hyperpolarizability gamma in ATOMIC UNITS (3, 3, 3, 3).

        ONE object at four sets of arguments, printed in the standard
        gamma(-w_sigma; w1, w2, w3) notation as ``result["label"]``:
        ``process="static"`` (the default), ``"thg"`` (third-harmonic
        generation), ``"kerr"`` (the optical Kerr effect) and ``"dc-kerr"``
        (electro-optical). ``omega`` is a MAGNITUDE in HARTREE -- the process
        fixes the signs -- and is required for every process but ``"static"``,
        which refuses one. The static arguments reproduce the static route bit
        for bit in the same nine solves.

        ACCURACY: the static limit is EXACT; at finite frequency every leg
        enters through its SIGNED response U(+-omega) and every pair with its
        odd sector (theory 24.10, signed dynamic-response legs), and the tensor agrees with
        an independent alpha(omega) field-difference oracle to the same floor
        as the static one on water (before signed dynamic-response legs it drifted as omega**2:
        2.9e-3 relative at omega = 0.04 Eh).

        Undamped response checks all legs and pairs for resonance. A positive
        damping width per incident field (Hartree) returns the complex response
        as the arrays tensor and tensor_imaginary.
        At finite electronic temperature, static response without damping
        follows equilibrium occupations at fixed electron count. The lossless
        collisionless response preserves the density eigenvalues even when
        a signed frequency sum is zero.
        Self-consistent CPCM-X includes the nonlinear restoring density
        kernels. The undamped static post-SCF route adds analytic Taylor
        derivatives of the restoring free energy for real collinear
        references, including thermal occupations at fixed spin particle
        numbers. A finite frequency or damping selects the derivative of the
        time-averaged restoring free energy.

        Three permutation numbers, meaning three different things.
        ``result["intrinsic_asymmetry"]`` is a GATE: the three INPUT legs
        permuted with their frequencies, which the assembly imposes.
        ``result["overall_permutation_residual"]`` is the LOSSLESS overall
        permutation symmetry, which is just as true of the exact response but
        is NOT imposed by the assembly -- MEASURED, not gated; it is an exact
        zero unless an input leg carries the output's signed frequency (only
        ``process="kerr"`` does), and there it grows as omega**2 and is a
        recorded OPEN QUESTION. ``result["kleinman_dispersion"]`` is NOT an
        error at finite frequency -- it measures how much the tensor depends
        on which leg carries which frequency, and it vanishes as the arguments
        go static. Molecular; a closed shell, or a collinear open shell
        through the per-spin engine (open-shell dynamic response, theory section 24.11).

        ``time_odd_exchange=True`` includes the time-odd exchange kernel
        (A-B) = Delta + K^-; see ``get_hyperpolarizability``. Off by default.
        """
        numbers, positions = self._molecular_arrays(
            atoms, "get_second_hyperpolarizability"
        )
        extra = {"process": process}
        if omega is not None:
            extra["omega"] = float(omega)
        if damping is not None:
            extra["damping"] = float(damping)
        if time_odd_exchange:
            extra["time_odd_exchange"] = True
        return self._record(gxtb_native.second_hyperpolarizability(
            numbers,
            positions,
            charge=self.charge,
            uhf=self.uhf,
            params=self.params,
            efield=self.efield,
            **extra,
            **self._scf_conditions(derived="get_second_hyperpolarizability", allow_nn=True, allow_field=True),
        ))

    def get_anharmonic(
        self, atoms=None, mode_step=None, richardson=False, route=None
    ):
        """Cubic force constants + VPT2 fundamentals (cm^-1). Molecular only.

        EXPERIMENTAL. ``result["resonances"]`` lists selected harmonic
        resonance conditions. ``result["polyads"]`` gives the variational
        levels and their harmonic occupation weights. ``result["resonant_quartic"]``
        gives the additional mode-basis derivatives in Eh/(amu²·bohr⁴).
        ``result["watson_zero_point_cm"]`` gives the equilibrium nonlinear
        Watson contribution to the zero-point energy in cm⁻¹.
        In an applied electric field, a linear molecule aligned at an
        internal minimum retains its two librations. Its field-fixed
        Cartesian model reports ``result["coriolis_applied"] = False``.

        ``route`` is ``"analytic"`` (the default) or ``"mode-differenced"``;
        ``result["route"]`` is the one that RAN, and with it whether the
        semi-diagonal ``result["quartic"]`` VPT2 consumed is the ANALYTIC
        2n+2 FOURTH nuclear derivative or a second difference of the analytic
        Hessian.

        With ``nn_model=`` the constants are those of the NN-xTB energy.
        """
        numbers, positions = self._molecular_arrays(atoms, "get_anharmonic")
        extra: dict[str, float | str] = {} if mode_step is None else {"mode_step": float(mode_step)}
        if route is not None:
            extra["route"] = str(route)
        return self._record(gxtb_native.anharmonic(
            numbers,
            positions,
            charge=self.charge,
            uhf=self.uhf,
            params=self.params,
            richardson=bool(richardson),
            efield=self.efield,
            **extra,
            **self._scf_conditions(derived="get_anharmonic", allow_nn=True, allow_field=True),
        ))

    def get_anharmonic_intensities(
        self,
        atoms=None,
        raman=False,
        mechanical=True,
        electrical=True,
        third_dipole_derivative=False,
        overtones=True,
        combinations=True,
        route=None,
    ):
        """Anharmonic IR (and optionally Raman) intensities. Molecular only.

        Beyond the double-harmonic approximation in BOTH senses, and every
        band says which it contains: MECHANICAL anharmonicity (the
        first-order vibrational wavefunction in the cubic force field) and
        ELECTRICAL anharmonicity (the second property derivative with respect
        to the normal coordinates). Fundamentals, OVERTONES and COMBINATION
        bands, each beside its double-harmonic value -- exactly 0.0 for the
        forbidden kinds.

        ``result["route"]`` is the FORCE-FIELD route that ran, so an
        intensity built on a mode-differenced force field cannot present
        itself as an analytic one.

        EXPENSIVE, and ``raman=True`` much more so (six 2n+2 quadruples per
        unordered mode pair). ``third_dipole_derivative=True`` adds the
        (R,R,R,F) route; there is no Raman counterpart at any cost and asking
        for one raises.
        """
        numbers, positions = self._molecular_arrays(
            atoms, "get_anharmonic_intensities"
        )
        extra = {} if route is None else {"route": str(route)}
        return self._record(gxtb_native.anharmonic_intensities(
            numbers,
            positions,
            charge=self.charge,
            uhf=self.uhf,
            params=self.params,
            efield=self.efield,
            raman=bool(raman),
            mechanical=bool(mechanical),
            electrical=bool(electrical),
            third_dipole_derivative=bool(third_dipole_derivative),
            overtones=bool(overtones),
            combinations=bool(combinations),
            **extra,
            **self._scf_conditions(derived="get_anharmonic_intensities", allow_nn=True, allow_field=True),
        ))

    @_au.ase_result(
        (_au._ENERGY, "total_energy ground_energy excitation_energy adiabatic_excitation_energy energy"),
        (_au._GRADIENT, "gradient gradient_rms"),
        (_au._LENGTH, "step_norm"),
    )
    def get_optimized_excited_state(
        self,
        atoms=None,
        state=1,
        n_states=2,
        td_method=None,
        td_triplet=False,
        tracking_threshold=0.8,
        refuse_on_lost_tracking=False,
        ground_state_minimum=None,
        max_iterations=None,
        gradient_tolerance=None,
    ):
        """Excited-state geometry optimization of a molecule or of the atoms
        of a fixed bulk cell.

        The final Cartesian positions are in angstrom. With the calculator's
        ``kpts`` the atoms of the Born-von Karman supercell relax, and
        ``positions`` and ``gradient`` list all of them.

        The root is selected by the normalized overlap of spin-resolved AO
        transition densities at consecutive geometries. ``result["root_changes"]`` lists every crossing and every character
        change, and ``result["history"]`` carries the per-step overlaps with
        both the previous step and the starting state.

        The adiabatic excitation energy requires the ground-state minimum
        energy in Hartree and convergence of the excited optimization and
        its electronic response. The emission-side vertical gap is
        evaluated at the final excited geometry.
        """
        numbers, positions, conditions = self._molecular_or_crystal(
            atoms, "get_optimized_excited_state"
        )
        extra: dict[str, str | int | float] = {}
        if td_method is not None:
            extra["td_method"] = str(td_method)
        if ground_state_minimum is not None:
            extra["ground_state_minimum"] = float(ground_state_minimum)
        if max_iterations is not None:
            extra["max_iterations"] = int(max_iterations)
        if gradient_tolerance is not None:
            extra["gradient_tolerance"] = float(gradient_tolerance)
        return self._record(gxtb_native.optimize_excited_state(
            numbers,
            positions,
            state=int(state),
            charge=self.charge,
            uhf=self.uhf,
            params=self.params,
            n_states=int(n_states),
            td_triplet=bool(td_triplet),
            tracking_threshold=float(tracking_threshold),
            refuse_on_lost_tracking=bool(refuse_on_lost_tracking),
            **extra,
            **conditions,
        ))

    @_au.ase_result(
        (_au._LENGTH, "alignment_rmsd"),
        (_au._HESSIAN, "ground_hessian"),
    )
    def get_franck_condon(
        self,
        excited_atoms,
        atoms=None,
        state=1,
        n_states=2,
        td_method=None,
        td_triplet=False,
        origin_cm=0.0,
        max_quanta_per_mode=4,
        max_total_quanta=6,
        broadening_cm=100.0,
        oscillator_strength=1.0,
    ):
        """Franck-Condon vibronic band between two geometries. Molecular only.

        ``atoms`` is the optimized GROUND geometry (or the calculator's), and
        ``excited_atoms`` the optimized EXCITED one -- typically the
        ``positions`` that ``get_optimized_excited_state()`` returned. The
        excited geometry is Eckart-aligned onto the ground one and the
        Duschinsky rotation's orthogonality is MEASURED
        (``result["orthogonality_residual"]``), not imposed.

        Read every intensity against ``result["sum_rule_fraction"]``: that is
        the fraction of the band the truncation captured, and it is 1 only in
        the complete limit. ``result["spectrum_text"]`` is the
        self-describing stick + broadened file, in the same house style as
        ``--ir-spectrum``.

        ``result["converged"]`` combines both Hessians. The ground Hessian's
        own convergence and provenance are in ``result["ground_hessian"]``.
        The calculator's response settings control that ground Hessian.

        VERY EXPENSIVE: two Hessians, one of them the analytic EXCITED-state
        Hessian.
        """
        numbers, positions = self._molecular_arrays(atoms, "get_franck_condon")
        if hasattr(excited_atoms, "get_positions"):
            excited_numbers, excited_positions = self._molecular_arrays(
                excited_atoms, "get_franck_condon"
            )
            if not np.array_equal(numbers, excited_numbers):
                raise ValueError("Franck-Condon geometries require the same ordered elements")
        else:
            # The ASE optimizer returns positions in angstrom.
            excited_positions = np.asarray(excited_atoms, dtype=float) / Bohr
        if excited_positions.shape != positions.shape or not np.isfinite(excited_positions).all():
            raise ValueError("Franck-Condon excited positions must be a finite (N, 3) array")
        extra = {} if td_method is None else {"td_method": str(td_method)}
        return self._record(gxtb_native.franck_condon(
            numbers,
            positions,
            excited_positions,
            state=int(state),
            charge=self.charge,
            uhf=self.uhf,
            params=self.params,
            efield=self.efield,
            n_states=int(n_states),
            td_triplet=bool(td_triplet),
            origin_cm=float(origin_cm),
            max_quanta_per_mode=int(max_quanta_per_mode),
            max_total_quanta=int(max_total_quanta),
            broadening_cm=float(broadening_cm),
            oscillator_strength=float(oscillator_strength),
            **extra,
            **self._scf_conditions(derived="get_franck_condon", allow_field=True),
            **{f"ground_{name}": value for name, value in self._response_conditions().items()},
        ))

    @_au.ase_result(
        (_au._ENERGY, "energy"),
        (_au._GRADIENT, "gradient max_force gradient_rms"),
        (_au._STRESS, "stress max_stress"),
        (_au._LENGTH, "positions cell step_norm"),
    )
    def optimize_periodic(
        self,
        atoms=None,
        relax_cell=False,
        max_force=1.0e-4,
        max_stress=1.0e-5,
        max_iterations=120,
        initial_step=0.05,
        cell_factor=None,
        strain_step=None,
    ):
        """Relax a periodic structure with the native L-BFGS (the design notes 11c).

        ``relax_cell=False`` moves the atoms inside the input cell and
        converges on ``max|F| <= max_force`` (Eh/bohr). ``relax_cell=True``
        relaxes atoms AND cell through the unit-cell filter -- the same
        construction as ASE's own ``UnitCellFilter``/``ExpCellFilter`` -- and
        additionally requires ``max|sigma| <= max_stress`` (Eh/bohr**3).

        This is the NATIVE route. The calculator also works unchanged under
        ASE's own optimizers with a cell filter (``FIRE(ExpCellFilter(atoms))``),
        which is the independent route the parity test compares against;
        neither is a wrapper of the other.

        Returns a dict with ``positions`` and ``cell`` in BOHR (the native
        units), plus energy, gradient, stress, converged, iterations,
        max_force, max_stress and the per-iteration history. It does NOT
        mutate the ``Atoms`` object -- do that yourself from the result if you
        want it, so a relaxation cannot silently move a structure a caller is
        still using.
        """
        numbers, positions, cell = self._periodic_arrays(atoms, "optimize_periodic")
        extra = {} if strain_step is None else {"strain_step": float(strain_step)}
        if cell_factor is not None:
            extra["cell_factor"] = float(cell_factor)
        return self._record(gxtb_native.optimize_periodic(
            numbers,
            positions,
            cell,
            kpoints=self._kpoints_argument(),
            charge=self.charge,
            uhf=self.uhf,
            params=self.params,
            relax_cell=bool(relax_cell),
            max_force=float(max_force),
            max_stress=float(max_stress),
            max_iterations=int(max_iterations),
            initial_step=float(initial_step),
            **extra,
            **self._scf_conditions(periodic=True, allow_nn=True),
        ))

    def get_phonons(self, atoms=None, replication=None):
        """Phonon frequencies (cm^-1) at every commensurate q of a BvK torus.

        ONE analytic supercell Hessian, exact on that grid. ``replication``
        defaults to the calculator's ``phonon_replication``. Periodic only.

        ``result["eigenvectors"]`` is (nq, 3*nat, 3*nat, 2): the complex
        MASS-WEIGHTED polarization vectors, last axis (re, im), normalized to
        ``sum |e|^2 = 1``. The overall PHASE IS ARBITRARY and a DEGENERATE
        multiplet is defined only up to its span, so compare such a set by
        projection, never vector against vector. ``result["vectors_table"]``
        is the same data as self-describing text (``--phonons-vectors-save``).
        """
        numbers, positions, cell = self._periodic_arrays(atoms, "get_phonons")
        grid = self.phonon_replication if replication is None else replication
        return self._record(gxtb_native.phonons(
            numbers,
            positions,
            cell,
            replication=[int(n) for n in grid],
            charge=self.charge,
            uhf=self.uhf,
            params=self.params,
            **self._scf_conditions(periodic=True, allow_nn=True),
        ))

    def get_phonon_band(
        self,
        path,
        atoms=None,
        replication=None,
        points_per_segment=20,
        nac=None,
        epsilon=None,
    ):
        """Interpolated phonon dispersion (cm^-1) along a q path.

        ``path`` is a fractional spec ``"0,0,0:0.5,0,0"`` or a sequence of
        (q1, q2, q3) triples. A non-positive fitted amplitude withholds the
        Gamma LO-TO term in ``approx-mulliken`` mode. In ``replace:FILE``
        mode the supplied correction sets the Gamma limit.
        ``result["eigenvectors"]`` follows the
        ``get_phonons()`` convention, one entry per path sample.
        ``path_breaks`` gives zero-based line-start indices at distinct Gamma
        limits. Both one-sided samples have the same path distance. Periodic only.
        """
        numbers, positions, cell = self._periodic_arrays(atoms, "get_phonon_band")
        grid = self.phonon_replication if replication is None else replication
        return self._record(gxtb_native.phonon_band(
            numbers,
            positions,
            cell,
            path,
            replication=[int(n) for n in grid],
            points_per_segment=int(points_per_segment),
            nac=nac,
            epsilon=epsilon,
            charge=self.charge,
            uhf=self.uhf,
            params=self.params,
            **self._scf_conditions(periodic=True, allow_nn=True),
        ))

    def get_born_charges(
        self,
        atoms=None,
        replication=None,
        source="model",
        response_max_iterations=None,
        response_tolerance=None,
        response_accept_residual=None,
        response_divergence_factor=None,
        response_min_denominator=None,
        response_preconditioner_floor=None,
    ):
        """Born effective charges of the primitive cell (nat, 3, 3), in e.

        ``source`` selects WHICH Z*. They are DIFFERENT OBJECTS, not two
        estimates of one number:

        * ``"model"`` (the DEFAULT, and what this method has always returned):
          Z_model = static Mulliken + the supercell-CPHF charge-flow term, on
          ``born_replication``. This is what ``--nac`` and the ASE-standard
          ``born_effective_charges`` property consume, and neither of them
          changes. Keys: 'born' (acoustic-sum-rule projected), 'raw_tensors',
          'static_charges', 'asr_removed',
          'charge_conservation_residual'.
        * ``"dfpt"``: the FIRST-PRINCIPLES d/dk response of design section 6, on
          ``dfpt_replication`` -- one response solve per primitive degree of
          freedom. Keys: 'tensors', 'frozen' (the same with the solved orbital
          response zeroed), 'ionic', 'sum_rule_residual', 'grid_residue',
          'response_size', 'iterations', 'provenance', 'messages'.

        Both carry 'source', 'replication', 'converged' and 'warnings'; the
        convergence verdict also lands on ``self.converged`` /
        ``self.warnings``. ``response_max_iterations`` caps the CG loop of the
        dfpt route and does nothing for the model one.

        CHECK 'provenance' on the dfpt route: 'Analytic' for a converged
        run (the periodic AES F_R columns are analytic since the periodic AES F_R ledger item
        closed); anything else is reported rather than laundered. Periodic
        3D bulk only.
        """
        numbers, positions, cell = self._periodic_arrays(atoms, "get_born_charges")
        if source not in ("model", "dfpt"):
            raise ValueError(
                f"unknown Born-charge source {source!r}: use 'model' (the default "
                "Z_model, which --nac consumes) or 'dfpt' (the first-principles "
                "d/dk response of design section 6)"
            )
        default_grid = (
            self.born_replication if source == "model" else self.dfpt_replication
        )
        grid = self._grid_for("get_born_charges", replication, default_grid)
        return self._record(gxtb_native.born_charges(
            numbers,
            positions,
            cell,
            replication=[int(n) for n in grid],
            source=str(source),
            charge=self.charge,
            uhf=self.uhf,
            params=self.params,
            **self._response_conditions(
                response_max_iterations=response_max_iterations,
                response_tolerance=response_tolerance,
                response_accept_residual=response_accept_residual,
                response_divergence_factor=response_divergence_factor,
                response_min_denominator=response_min_denominator,
                response_preconditioner_floor=response_preconditioner_floor,
            ),
            **self._scf_conditions(periodic=True, allow_nn=True),
        ))

    @_au.ase_result(
        (_au._VOLUME, "volume polarizability"),
    )
    def get_dielectric_tensor(
        self,
        atoms=None,
        replication=None,
        response_max_iterations=None,
        response_tolerance=None,
        response_accept_residual=None,
        response_divergence_factor=None,
        response_min_denominator=None,
        response_preconditioner_floor=None,
    ):
        """FIRST-PRINCIPLES high-frequency eps_infinity (3, 3), dimensionless.

        The d/dk-DFPT route of design section 6: three field response solves give
        the cell polarizability alpha^cell (bohr**3), and
        eps_infinity = 1 + (4*pi/V) alpha^cell.

        NOT the phonon band path's eps_infinity. ``get_phonon_band(
        epsilon=...)`` takes eps_infinity as an INPUT from you and does NOT
        consume this tensor; the two are unrelated in v0.4.0, and setting one
        does not change the other.

        eps_infinity converges to its dense-k limit in ``replication``
        (default ``dfpt_replication``), not in ``kpts``: measured 95 at
        [1,1,1] and 12 at [3,1,1] on NaCl. The ASE property
        ``dielectric_tensor`` returns the same tensor as a bare array; this
        method also gives 'asymmetry', 'minimum_eigenvalue',
        'operator_hermiticity', 'real_space_imaginary', 'provenance',
        'converged', 'messages' and 'warnings'. Periodic 3D bulk only.
        """
        numbers, positions, cell = self._periodic_arrays(
            atoms, "get_dielectric_tensor"
        )
        grid = self._grid_for("get_dielectric_tensor", replication, self.dfpt_replication)
        return self._record(gxtb_native.dielectric_tensor(
            numbers,
            positions,
            cell,
            replication=[int(n) for n in grid],
            charge=self.charge,
            uhf=self.uhf,
            params=self.params,
            **self._response_conditions(
                response_max_iterations=response_max_iterations,
                response_tolerance=response_tolerance,
                response_accept_residual=response_accept_residual,
                response_divergence_factor=response_divergence_factor,
                response_min_denominator=response_min_denominator,
                response_preconditioner_floor=response_preconditioner_floor,
            ),
            **self._scf_conditions(periodic=True, allow_nn=True),
        ))

    @_au.ase_result(
        (_au._VOLUME, "volume polarizability_total"),
        (_au._RECIPROCAL_LENGTH, "q_cartesian q_norm"),
        (_au._ENERGY, "model_induced_potential induced_shell_potentials"),
    )
    def get_dielectric_at_q(
        self,
        atoms=None,
        q=(0.5, 0.0, 0.0),
        replication=None,
        response_max_iterations=None,
        response_tolerance=None,
        response_accept_residual=None,
        response_divergence_factor=None,
        response_min_denominator=None,
        response_preconditioner_floor=None,
    ):
        """Macroscopic test-charge dielectric function at finite commensurate q.
        
        The self-consistent shell response gives chi per unit external potential.
        epsilon_inverse = 1 + (4 pi / |q|^2) chi is the inverse dielectric head.
        epsilon is its reciprocal. polarizability_total is chi * epsilon.
        model_induced_potential is the separately projected induced shell field.
        Complex entries are (real, imaginary) pairs in atomic units.
        Use a 3D cell and a non-Gamma q on the replication grid. Collinear
        references must retain primitive-cell symmetry. With an electronic
        temperature, the response conserves each spin population separately.
        """
        numbers, positions, cell = self._periodic_arrays(atoms, "get_dielectric_at_q")
        grid = self._grid_for("get_dielectric_at_q", replication, self.dfpt_replication)
        return self._record(gxtb_native.dielectric_at_q(
            numbers,
            positions,
            cell,
            [float(x) for x in q],
            replication=[int(n) for n in grid],
            charge=self.charge,
            uhf=self.uhf,
            params=self.params,
            **self._response_conditions(
                response_max_iterations=response_max_iterations,
                response_tolerance=response_tolerance,
                response_accept_residual=response_accept_residual,
                response_divergence_factor=response_divergence_factor,
                response_min_denominator=response_min_denominator,
                response_preconditioner_floor=response_preconditioner_floor,
            ),
            **self._scf_conditions(periodic=True, allow_nn=True),
        ))

    @_au.ase_result(
        (_au._VOLUME, "volume polarizability"),
        (_au._BETA, "tensor covariant max_abs covariant_max_abs covariant_imaginary"),
    )
    def get_periodic_hyperpolarizability(
        self,
        atoms=None,
        replication=None,
        response_max_iterations=None,
        response_tolerance=None,
        response_accept_residual=None,
        response_divergence_factor=None,
        response_min_denominator=None,
        response_preconditioner_floor=None,
    ):
        """PERIODIC first hyperpolarizability beta^cell (3, 3, 3), ATOMIC UNITS.

        Per primitive cell, by the symmetric 2n+1 form on the Bloch k stack
        (theory section 23, periodic β): the three d/dk field legs of
        ``get_dielectric_tensor``, the crystal-only covariant i d/dk leg in
        closed form, six third-kernel evaluations, no second-order solve. The
        molecular beta is ``get_hyperpolarizability``.

        beta^cell converges to its dense-k limit in ``replication`` (default
        ``dfpt_replication``); 'interchange_residue' (theory 23.15) is the
        exact difference between this tensor and its Hellmann-Feynman partner
        on THIS grid -- a quadrature residue of the BvK torus that vanishes in
        the dense-k limit -- and tells whether the replication is converged
        (a WARNING above 1e-2 of max |beta|). 3D bulk, closed or collinear
        open shell (construct the calculator with ``uhf``; the reference
        decides the route -- per-spin k stack and coupled UCPHF kernels for an
        open shell, open-shell periodic β).
        Also gives 'covariant' (3, 3, 3), 'polarizability', 'kleinman_asymmetry',
        'covariant_imaginary', 'interpolant_defect', 'provenance', 'converged',
        'messages' and 'warnings'.
        """
        numbers, positions, cell = self._periodic_arrays(
            atoms, "get_periodic_hyperpolarizability"
        )
        grid = self._grid_for("get_periodic_hyperpolarizability", replication, self.dfpt_replication)
        return self._record(gxtb_native.periodic_hyperpolarizability(
            numbers,
            positions,
            cell,
            replication=[int(n) for n in grid],
            charge=self.charge,
            uhf=self.uhf,
            params=self.params,
            **self._response_conditions(
                response_max_iterations=response_max_iterations,
                response_tolerance=response_tolerance,
                response_accept_residual=response_accept_residual,
                response_divergence_factor=response_divergence_factor,
                response_min_denominator=response_min_denominator,
                response_preconditioner_floor=response_preconditioner_floor,
            ),
            **self._scf_conditions(periodic=True, allow_nn=True),
        ))

    @_au.ase_result(
        (_au._VOLUME, "volume polarizability"),
        (_au._AREA, "tensor covariant max_abs"),
    )
    def get_periodic_raman(
        self,
        atoms=None,
        replication=None,
        modes=False,
        response_max_iterations=None,
        response_tolerance=None,
        response_accept_residual=None,
        response_divergence_factor=None,
        response_min_denominator=None,
        response_preconditioner_floor=None,
    ):
        """PERIODIC Raman tensor d alpha^cell/du (3N, 3, 3), bohr^2 per cell.

        Per primitive cell, ``tensor[3 * atom + gamma][a][b]`` with every image
        of the atom moved (theory section 30, periodic Raman): the displacement
        is the Hellmann-Feynman index of the d/dk field response -- the field
        legs of ``get_dielectric_tensor`` and six second-order pair solves --
        so the tensor is ANALYTIC. It converges to its dense-k limit in
        ``replication`` (default ``dfpt_replication``); 'metric_grid_residue'
        (theory 30.6*) says how far it is (a WARNING above 1e-2 of max
        |d alpha/du|). ``modes=True`` adds the Gamma modes of the folded
        supercell Hessian with their Raman activities (A^4/amu per cell) and
        'modes_provenance' -- FiniteDifference, the periodic Hessian's frozen
        rows (the periodic finite-difference rows). 3D bulk, closed or collinear open shell
        (construct the calculator with ``uhf``; the reference decides the
        route). The molecular Raman tensor is ``get_vibrational_spectra(raman=True)``.
        """
        atoms = self._resolve_atoms(atoms)
        if modes:
            self._require_element_masses(atoms, "get_periodic_raman(modes=True)")
        numbers, positions, cell = self._periodic_arrays(atoms, "get_periodic_raman")
        grid = self._grid_for("get_periodic_raman", replication, self.dfpt_replication)
        return self._record(gxtb_native.periodic_raman(
            numbers,
            positions,
            cell,
            replication=[int(n) for n in grid],
            modes=bool(modes),
            charge=self.charge,
            uhf=self.uhf,
            params=self.params,
            **self._response_conditions(
                response_max_iterations=response_max_iterations,
                response_tolerance=response_tolerance,
                response_accept_residual=response_accept_residual,
                response_divergence_factor=response_divergence_factor,
                response_min_denominator=response_min_denominator,
                response_preconditioner_floor=response_preconditioner_floor,
            ),
            **self._scf_conditions(periodic=True),
        ))

    @_au.ase_result(
        (_au._POLARIZATION, "total electronic ionic quantum"),
        (_au._DIPOLE, "atomic_dipole"),
        (_au._VOLUME, "volume"),
    )
    def get_polarization(self, atoms=None, replication=None):
        """Berry-phase macroscopic polarization P (3,), ATOMIC UNITS.

        P IS DEFINED ONLY MODULO THE POLARIZATION QUANTUM a_alpha/V: its
        absolute value is meaningful only as a DIFFERENCE along an adiabatic
        path, reduced to the nearest quantum. A single P is one branch of a
        multivalued quantity -- adding any lattice vector over the volume gives
        an equally valid answer.

        That is why this is a METHOD returning a dict and not the ASE-standard
        ``polarization`` PROPERTY, even though ``polarization`` is in this ASE
        version's ``all_properties``: a bare 3-vector in ``calc.results`` would
        hand a caller one branch under a plain name with nowhere to say so.
        The dict never returns 'total' without 'quantum' (3, 3), 'sampled'
        (which LATTICE directions carried a Wilson-loop string at all -- a
        direction with fewer than three BvK divisions carries none) and
        'determined' (which CARTESIAN components are complete). There is
        deliberately no "reduce to the first branch" convenience.

        Also: 'electronic', 'ionic', 'atomic_dipole', 'phase' (radians),
        'string_length', 'worst_link_deficit', 'volume', 'replication',
        'provenance', 'converged', 'messages', 'warnings'. No linear-response
        solve is involved, so 'converged' is the SCC fixed point's.
        Periodic 3D bulk only.
        """
        numbers, positions, cell = self._periodic_arrays(atoms, "get_polarization")
        grid = self._grid_for("get_polarization", replication, self.dfpt_replication)
        return self._record(gxtb_native.berry_polarization(
            numbers,
            positions,
            cell,
            replication=[int(n) for n in grid],
            charge=self.charge,
            uhf=self.uhf,
            params=self.params,
            **self._scf_conditions(periodic=True, allow_nn=True),
        ))

    @_au.ase_result(
        (_au._ENERGY, "indirect_gap zeeman_shift"),
        suffixes=True,
    )
    def get_quantum_hall(
        self, atoms=None, field=None, flux=None, replication=None, plane=(0, 1),
        max_q=64, mesh=12, spin=None,
    ):
        """Quantized Hall conductance at a finite B under PBC.

        design section 8.8 the commensurate-flux magnetic supercell + section 8.9 the Hall conductance. A uniform
        B breaks lattice translation at a general flux, so the field is
        admitted ONLY at a COMMENSURATE flux Phi_cell/Phi_0 = p/q with p, q
        coprime; at such a field a supercell of q primitive cells is an
        ordinary Bloch problem carrying the same Peierls/London pair phase the
        molecular route applies. An INCOMMENSURATE ``field`` RAISES, and the
        message names the nearest admissible fields and the q each one costs --
        nothing is snapped silently, because a field the caller did not ask for
        reported under the name of the one they did is worse than a refusal.

        Name the field EITHER as ``flux=(p, q)`` -- the exact fraction of the
        flux quantum, which cannot be incommensurate by construction -- OR as
        ``field``, the component of B normal to ``plane`` in atomic units.
        Exactly one of the two is REQUIRED. ``plane`` is a pair of distinct
        lattice axes. ``max_q`` is the
        magnetic-supercell budget; ``mesh`` the number of k divisions along
        each plane axis for the Fukui-Hatsugai-Suzuki plaquette sum, which is
        an EXACT integer on any mesh that keeps every plaquette phase inside
        (-pi, pi]: what a coarse mesh costs is VALIDITY, not accuracy, and
        'worst_plaquette_phase_over_pi' is what says so.

        THE BANDS ARE THE PEIERLS SPECTRUM OF THE CONVERGED ZERO-FIELD
        HAMILTONIAN: the density is not re-converged in the field (a separate
        stage, refused by name in the library).

        This is a METHOD returning a dict rather than an ASE property: the
        answer is a STAIRCASE (one quantized plateau per filling of the
        magnetic supercell, with the fillings that have no isolated manifold
        marked as such), and a single number in ``calc.results`` would have to
        pick one filling silently.

        ``spin='alpha'`` / ``spin='beta'`` selects which channel of a
        COLLINEAR OPEN-SHELL reference the bands come from (default alpha).
        The two channels have different Fock blocks and therefore different
        magnetic spectra and different Chern numbers, and 'channel' in the
        result says which one it is.

        Returns a dict: 'flux', 'plateaus', 'full_manifold_chern' (the TKNN sum
        rule, measured), 'bands', 'mesh', 'plane', 'replication',
        'open_shell', 'zeeman_shift', 'channel', 'messages', 'warnings'.
        Periodic 3D bulk only.
        """
        if (field is None) == (flux is None):
            raise ValueError(
                "get_quantum_hall needs the field it is taken at, named exactly "
                "once: pass flux=(p, q) (the EXACT fraction of the flux quantum) "
                "or field=<B in atomic units>. There is no default, because a "
                "flux nobody asked for is the silent snap design section 8.8 "
                "forbids"
            )
        numbers, positions, cell = self._periodic_arrays(atoms, "get_quantum_hall")
        grid = self._grid_for("get_quantum_hall", replication, self.dfpt_replication)
        return self._record(gxtb_native.quantum_hall(
            numbers,
            positions,
            cell,
            field=None if field is None else float(field),
            flux=None if flux is None else (int(flux[0]), int(flux[1])),
            replication=[int(n) for n in grid],
            plane=[int(axis) for axis in plane],
            max_q=int(max_q),
            mesh=int(mesh),
            spin=None if spin is None else str(spin),
            charge=self.charge,
            uhf=self.uhf,
            params=self.params,
            **self._scf_conditions(periodic=True),
        ))

    def get_wannier_flow(
        self, atoms=None, replication=None, loop_axis=0, flow_axis=1, offset=0.0,
        loop_divisions=24, flow_points=48, spin=None,
    ):
        """Hybrid Wannier charge centres and their flow.

        Wannier charge centres. The eigenphases of the Wilson loop of the occupied
        manifold along ``loop_axis``, as a function of ``flow_axis``. The
        centres are in [0, 1), in units of the lattice vector along the loop
        axis, in the SAME sign convention the crystal polarization uses.

        The WINDING of their sum is the Chern number of the (loop, flow)
        plane. The result carries that integer computed a SECOND way as well,
        through the Fukui-Hatsugai-Suzuki plaquette sum -- a genuinely
        different algorithm, so the two agreeing is worth more than either
        alone, and a disagreement is a defect in one of them rather than a
        tolerance. 'plaquette_chern' is None when that route declines the
        manifold on its mesh, with the reason in 'messages'.

        The Chern number is MINUS the forward winding of 'total_phase'. That
        sign is lattice Stokes -- the plaquette sum telescopes to a BACKWARD
        difference -- not a convention choice, and 'total_phase_winding'
        carries the raw value so the convention stays visible.

        Unlike the plaquette sum, this construction is NOT exact on a finite
        mesh: it is a discrete winding, so 'worst_phase_step' (in units of the
        polarization quantum) is what says whether the flow was resolved. Past
        half a quantum per step the winding lands on a DIFFERENT integer with
        no other symptom.

        This is a METHOD returning a dict rather than an ASE property: the
        answer is a CURVE plus two integers, and ASE has no standard property
        for a Wannier charge centre or a Chern number.

        Returns a dict: 'replication', 'loop_axis', 'flow_axis', 'offset',
        'loop_divisions', 'flow_divisions', 'bands', 'centres',
        'total_phase', 'chern_winding', 'total_phase_winding',
        'plaquette_chern', 'worst_phase_step', 'worst_unitarity_defect',
        'worst_sum_defect', 'open_shell', 'channel', 'messages', 'warnings'.
        Periodic 3D bulk only.
        """
        numbers, positions, cell = self._periodic_arrays(atoms, "get_wannier_flow")
        grid = self._grid_for("get_wannier_flow", replication, self.dfpt_replication)
        return self._record(gxtb_native.wannier_flow(
            numbers,
            positions,
            cell,
            replication=[int(n) for n in grid],
            loop_axis=int(loop_axis),
            flow_axis=int(flow_axis),
            offset=float(offset),
            loop_divisions=int(loop_divisions),
            flow_points=int(flow_points),
            spin=None if spin is None else str(spin),
            charge=self.charge,
            uhf=self.uhf,
            params=self.params,
            **self._scf_conditions(periodic=True),
        ))

    @_au.ase_result(
        (_au._ENERGY, "kt chemical_potential"),
        (_au._VOLUME, "volume"),
    )
    def get_boltzmann_transport(
        self, atoms=None, temperatures=None, replication=None, mesh=(12, 12, 12),
        doping=0.0, mu=None,
    ):
        """Electronic Boltzmann transport in the constant relaxation time approximation.

        electronic Boltzmann transport. THIS IS NOT THE PHONON BOLTZMANN SOLVER, which the design notes
        section 18.1 quasi-harmonic expansion and thermal transport puts out of scope by name -- that is a different
        theory consuming force-constant tensors. This is the closed-form
        ELECTRONIC transport integral over the analytic band velocities of
        band-derived quantities, so no finite difference enters a production value.

        'sigma_over_tau' and 'kappa_over_tau' are DIVIDED BY the relaxation
        time. CRTA makes tau an INPUT and no ground-state calculation
        determines one, so returning a sigma would mean inventing a scattering
        time. Multiply by whatever tau you can defend. The Seebeck coefficient
        and the Lorenz number are tau-FREE -- tau cancels in both -- and come
        back on numerically resolved conductivity directions. If no direction
        is resolved, their tensor entries are NaN and the Lorenz average is
        None. Each row retains raw conductivity and `sigma_roundoff_bound`;
        this arithmetic estimate excludes SCF, interpolation and mesh error.
        Open-circuit electronic thermal conductivity uses the same resolved
        subspace and is NaN if no direction is resolved.

        ``temperatures`` is REQUIRED (a sequence, in kelvin): every tensor
        reported is a function OF temperature, so there is no default to pick.
        ``mesh`` is the Gamma-centered transport k mesh; the Fermi window is
        about 10 kT wide, so a low temperature needs a fine mesh or the
        integrals sample noise rather than physics. ``doping`` adds electrons
        per primitive cell and ``mu`` replaces the carrier-count solve
        outright; they are mutually exclusive.

        On an OPEN-SHELL reference both spin channels are summed under ONE
        chemical potential, which is the physical statement -- so unlike the
        magnetic and field drivers there is no channel to select.

        This is a METHOD returning a dict rather than an ASE property: the
        answer is a LADDER of temperatures, each with four tensors, and there
        is no ASE standard property for any of them.

        Returns a dict: 'replication', 'mesh', 'volume', 'open_shell',
        'electrons_per_cell', 'doping_per_cell', 'rows', 'messages',
        'warnings'. Periodic 3D bulk only.
        """
        if temperatures is None:
            raise ValueError(
                "get_boltzmann_transport needs the temperatures it is taken at: "
                "pass temperatures=[T1, T2, ...] in kelvin. There is no default, "
                "because every tensor it reports is a function OF temperature"
            )
        if mu is not None and doping:
            raise ValueError(
                "get_boltzmann_transport: mu and doping both fix the carrier "
                "count; give one. The chemical potential IS the carrier count"
            )
        numbers, positions, cell = self._periodic_arrays(
            atoms, "get_boltzmann_transport"
        )
        grid = self._grid_for("get_boltzmann_transport", replication, self.dfpt_replication)
        return self._record(gxtb_native.boltzmann_transport(
            numbers,
            positions,
            cell,
            [float(value) for value in temperatures],
            replication=[int(n) for n in grid],
            mesh=[int(n) for n in mesh],
            doping=float(doping),
            mu=None if mu is None else float(mu),
            charge=self.charge,
            uhf=self.uhf,
            params=self.params,
            **self._scf_conditions(periodic=True),
        ))

    @_au.ase_result(
        (_au._ENERGY, "kt chemical_potential"),
        (_au._VOLUME, "volume"),
    )
    def get_berry_curvature_dipole(
        self, atoms=None, temperature=None, replication=None, mesh=(12, 12, 12),
        doping=0.0, mu=None, shifted=True,
    ):
        """The Berry curvature dipole D_ab (the Berry curvature dipole), dimensionless in 3D.

        The intrinsic, time-reversal-even second-order Hall coefficient
        ``D_ab = sum_n int [dk] f_0 d_a Omega^n_b`` in its Fermi-surface form:
        the exact band velocities of the ``d/dk`` stack times the per-band
        Fukui-Hatsugai-Suzuki plaquette curvature, under the same Fermi window
        and chemical potential ``get_boltzmann_transport`` uses. It is a
        PSEUDOTENSOR -- zero in a centrosymmetric crystal, and only
        ``D_xy = -D_yx`` (the polar vector) in a polar ``C_4v`` one -- and a
        FERMI-SURFACE quantity: zero in a gapped crystal at ``T -> 0``.

        ``temperature`` (kelvin) is REQUIRED: the Fermi window IS the
        temperature and there is no default. ``doping`` adds electrons per
        primitive cell and ``mu`` replaces the carrier-count solve; they are
        mutually exclusive. ``mesh`` is half-shifted off Gamma unless
        ``shifted=False``, so no mesh point sits on a symmetry line where the
        one-band curvature is undefined. ``active_states == 0`` in the result
        means nothing is on the Fermi surface and the zero is for that
        reason, not by symmetry.

        The sign follows the Chern-number convention of ``get_quantum_hall``.
        The second-order Hall conductivity ``chi_abc`` needs a relaxation
        time no ground state supplies, so ``D`` is returned and ``chi`` is
        not. A METHOD returning a dict rather than an ASE property: a
        temperature and a filling are named per call. Periodic 3D bulk only.
        """
        if temperature is None:
            raise ValueError(
                "get_berry_curvature_dipole needs the temperature it is taken at: "
                "pass temperature=T in kelvin. There is no default, because the "
                "dipole is a Fermi-surface integral whose window IS the temperature"
            )
        if mu is not None and doping:
            raise ValueError(
                "get_berry_curvature_dipole: mu and doping both fix the carrier "
                "count; give one. The chemical potential IS the carrier count"
            )
        numbers, positions, cell = self._periodic_arrays(
            atoms, "get_berry_curvature_dipole"
        )
        grid = self._grid_for("get_berry_curvature_dipole", replication, self.dfpt_replication)
        return self._record(gxtb_native.berry_curvature_dipole(
            numbers,
            positions,
            cell,
            float(temperature),
            replication=[int(n) for n in grid],
            mesh=[int(n) for n in mesh],
            doping=float(doping),
            mu=None if mu is None else float(mu),
            shifted=bool(shifted),
            charge=self.charge,
            uhf=self.uhf,
            params=self.params,
            **self._scf_conditions(periodic=True),
        ))

    @_au.ase_result(
        (_au._ENERGY, "energy energy_spread degeneracy_tolerance"),
    )
    def get_effective_mass(
        self, atoms=None, replication=None, k=(0.0, 0.0, 0.0), tolerance=None,
        spin=None,
    ):
        """Band group velocities and the effective mass tensor at one k.

        design section 18.2 band-derived quantities. Atomic units: hbar = m_e = 1, so d2E/dk2 IS
        an inverse mass and m* is its reciprocal, in electron masses.

        ``k`` is FRACTIONAL (primitive reciprocal units), default Gamma.
        ``tolerance`` is the energy window in Eh that groups bands into one
        degenerate multiplet, and defaults to the same 1e-6 floor below which
        the band-by-band k-derivative route declines to differentiate an
        eigenvector at all.

        A DEGENERATE multiplet has NO per-band 3x3 mass tensor. The |D| mass
        matrices M^ab do not generally commute, so no basis inside the
        multiplet diagonalizes the mass along every direction at once. Such a
        multiplet reports 'axial_mass' -- the |D| eigenvalues of M^aa along
        each Cartesian axis, i.e. diagonalized WITHIN the multiplet -- and
        'commutator_defect', which sits at round-off exactly when the three
        axes do happen to share an eigenbasis. An axis along which the
        multiplet splits at FIRST order carries no second-order mass at all
        (the dispersion is linear there) and its entry is None, with the
        measured splitting in 'linear_splitting'.

        THE BANDS ARE THE FOURIER INTERPOLANT of the converged BvK supercell
        Fock. Its resolution is set by ``replication``, never by how densely k
        is sampled: a finer k on a small grid shows smooth curves carrying no
        more information than the grid points do.

        This is a METHOD returning a dict rather than an ASE property: the
        answer is per band MULTIPLET at ONE k, a degenerate multiplet has no
        mass tensor to store, and there is no ASE standard property for an
        effective mass.

        ``spin='alpha'`` / ``spin='beta'`` selects which channel of a
        COLLINEAR OPEN-SHELL reference the bands come from (default alpha);
        'channel' in the result says which one it is.

        Returns a dict: 'k_fractional', 'k_cartesian', 'replication',
        'occupied_bands', 'degeneracy_tolerance', 'open_shell', 'channel',
        'worst_gradient_imaginary', 'worst_hermiticity_defect', 'multiplets',
        'messages', 'warnings'. Periodic 3D bulk only.
        """
        numbers, positions, cell = self._periodic_arrays(atoms, "get_effective_mass")
        grid = self._grid_for("get_effective_mass", replication, self.dfpt_replication)
        return self._record(gxtb_native.effective_mass(
            numbers,
            positions,
            cell,
            replication=[int(n) for n in grid],
            k=[float(value) for value in k],
            tolerance=None if tolerance is None else float(tolerance),
            spin=None if spin is None else str(spin),
            charge=self.charge,
            uhf=self.uhf,
            params=self.params,
            **self._scf_conditions(periodic=True),
        ))

    @_au.ase_result(
        (_au._STRESS, "constants permutation_residual acoustic_residual"),
        (_au._LENGTH, "step"),
    )
    def get_cubic_force_constants(
        self, atoms=None, replication=None, step=None, return_tensor=True,
        route=None,
    ):
        """Periodic third-order force constants (Eh/bohr**3). EXPERIMENTAL.

        ``route=None``/``"analytic"``: the 2n+1 tensor on the BvK supercell
        (no displacement; ``step`` is refused). ``"hessian-differences"``:
        ``6*nat`` analytic supercell Hessians differenced with ``step``.
        Check ``result["provenance"]`` and ``result["warnings"]``: the
        analytic legs are analytic under PBC too since the periodic AES F_R ledger item closed.
        Periodic only.
        """
        numbers, positions, cell = self._periodic_arrays(
            atoms, "get_cubic_force_constants"
        )
        grid = self.phonon_replication if replication is None else replication
        extra: dict[str, float | str] = {} if step is None else {"step": float(step)}
        if route is not None:
            extra["route"] = str(route)
        return self._record(gxtb_native.cubic_force_constants(
            numbers,
            positions,
            cell,
            replication=[int(n) for n in grid],
            return_tensor=bool(return_tensor),
            charge=self.charge,
            uhf=self.uhf,
            params=self.params,
            **extra,
            **self._scf_conditions(periodic=True, allow_nn=True),
        ))

    @_au.ase_result(
        (_au._STRESS, "blocks integrability_residual acoustic_residual"),
        (_au._LENGTH, "step"),
    )
    def get_cubic_force_constants_along(
        self, probes, atoms=None, replication=None, step=None
    ):
        """``Phi3`` contracted on its first index with each probe. Periodic only.

        TWO analytic supercell Hessians per probe, against the full tensor's
        ``2*3*nat_primitive`` — and the entries returned are the same numbers
        the full tensor carries, so restricting the request is exact rather
        than approximate. A three-phonon solver that wants one mode's coupling
        passes that mode's displacement pattern and pays two Hessians whatever
        the cell size.

        ``probes`` is a list whose entries are each an integer home-cell
        coordinate (``3*atom + axis``, reproducing that row of the full tensor
        bit for bit) or a sequence of ``3*N_super`` floats (an arbitrary
        pattern — pass a phonon eigenvector to get that mode's coupling). The
        amplitude is yours; the finite-difference step stays a displacement in
        bohr whatever normalisation you use.

        Read ``result["integrability_residual"]``: it is ``None`` when the
        request could not check the mixed-partial identity at all. A lone
        direction probe pairs with nothing, and an unchecked residual is not a
        clean one.
        """
        numbers, positions, cell = self._periodic_arrays(
            atoms, "get_cubic_force_constants_along"
        )
        grid = self.phonon_replication if replication is None else replication
        extra = {} if step is None else {"step": float(step)}
        return self._record(gxtb_native.cubic_force_constants_along(
            numbers,
            positions,
            cell,
            probes,
            replication=[int(n) for n in grid],
            charge=self.charge,
            uhf=self.uhf,
            params=self.params,
            **extra,
            **self._scf_conditions(periodic=True, allow_nn=True),
        ))

    @_au.ase_result(
        (_au._QUARTIC, "blocks integrability_residual acoustic_residual"),
        (_au._LENGTH, "step"),
    )
    def get_quartic_force_constants_along(
        self, pairs, atoms=None, replication=None, step=None
    ):
        """``Phi4`` contracted on its first two indices with each probe pair.

        FOUR analytic supercell Hessians per pair of distinct probes, or two
        plus one shared centre per pair of equal ones — against the full
        tensor's ``1 + 2n + 4*binom(n,2)``. ``step`` is in bohr. Periodic only.

        ``pairs`` is a list of two-element sequences, each entry decoded
        exactly as in :meth:`get_cubic_force_constants_along`. The equal-probe
        case is detected from the resolved directions, so an integer
        coordinate and the matching unit vector are recognised as the same
        probe rather than run as a four-corner stencil whose two off-diagonal
        corners are the same geometry.

        Read ``result["integrability_residual"]``: it is ``None`` when the
        request could not check it, which is NOT the same as ``0.0``. The
        mixed-partial identity needs two entries sharing a first coordinate,
        so a lone pair cross-checks nothing, and an unchecked residual must
        not be read as a clean one. ``result["integrability_checked"]`` is the
        number of comparisons actually made.
        """
        numbers, positions, cell = self._periodic_arrays(
            atoms, "get_quartic_force_constants_along"
        )
        grid = self.phonon_replication if replication is None else replication
        extra = {} if step is None else {"step": float(step)}
        return self._record(gxtb_native.quartic_force_constants_along(
            numbers,
            positions,
            cell,
            pairs,
            replication=[int(n) for n in grid],
            charge=self.charge,
            uhf=self.uhf,
            params=self.params,
            **extra,
            **self._scf_conditions(periodic=True, allow_nn=True),
        ))

    @_au.ase_result(
        (_au._VOLUME, "volume"),
    )
    def get_gruneisen(self, atoms=None, replication=None, bulk_modulus_gpa=None):
        """Mode Grueneisen parameters (dimensionless) on the commensurate grid.

        With ``bulk_modulus_gpa`` the result also carries the QHA LINEAR
        thermal expansion table (1/K; volumetric = 3x). Modes the eigenvector
        tracker cannot follow come back with ``gruneisen=None`` and a
        ``skip_reason`` rather than a made-up number. Periodic only.
        """
        numbers, positions, cell = self._periodic_arrays(atoms, "get_gruneisen")
        grid = self.phonon_replication if replication is None else replication
        return self._record(gxtb_native.gruneisen(
            numbers,
            positions,
            cell,
            replication=[int(n) for n in grid],
            bulk_modulus_gpa=bulk_modulus_gpa,
            charge=self.charge,
            uhf=self.uhf,
            params=self.params,
            **self._scf_conditions(periodic=True, allow_nn=True),
        ))

    @_au.ase_result(
        (_au._ENERGY, "zero_point_energy free_energy internal_energy"),
        (_au._ENTROPY, "entropy heat_capacity"),
    )
    def get_phonon_thermodynamics(
        self,
        atoms=None,
        replication=None,
        temperatures=None,
        imaginary=None,
        dos=True,
        dos_bins=None,
        dos_smearing_cm=None,
    ):
        """Harmonic phonon thermodynamics and the phonon DOS, per PRIMITIVE CELL.

        Energies in eV, entropy and heat capacity in eV/K,
        temperatures in K.

        The Gamma acoustic branches are removed by PROJECTION onto the rigid
        translations, never by a frequency cut. An IMAGINARY mode is REFUSED
        unless ``imaginary="exclude"``; an unstable structure has no harmonic
        free energy, and every excluded frequency is then named in
        ``result["warnings"]``. Periodic only.
        """
        numbers, positions, cell = self._periodic_arrays(
            atoms, "get_phonon_thermodynamics"
        )
        grid = self.phonon_replication if replication is None else replication
        return self._record(gxtb_native.phonon_thermodynamics(
            numbers,
            positions,
            cell,
            replication=[int(n) for n in grid],
            temperatures=temperatures,
            imaginary=imaginary,
            dos=bool(dos),
            dos_bins=dos_bins,
            dos_smearing_cm=dos_smearing_cm,
            charge=self.charge,
            uhf=self.uhf,
            params=self.params,
            **self._scf_conditions(periodic=True, allow_nn=True),
        ))

    def get_crystal_ir(self, atoms=None, epsilon_infinity=None, damping_cm=None,
                       replication=None, born_source=None, declaration=None,
                       points=None, stop_cm=None):
        """Crystal lattice IR: eps(omega), reflectivity and the mode strengths.

        ``epsilon_infinity`` and ``damping_cm`` are REQUIRED and are INPUTS.
        ``damping_cm`` is never modelled -- it stands for anharmonic decay,
        isotope and defect scattering and instrumental width, none of which a
        harmonic spectrum knows about -- so it is echoed in ``result["source"]``
        and in the header of ``result["spectrum_text"]``.

        The spectrum must be the TRANSVERSE one. The module cannot check that,
        so ``declaration`` states it and is echoed; ``"lo-split"`` is a typed
        refusal, because the macroscopic field would be counted twice.

        Two gates run on every call and REFUSE rather than report: the
        Lyddane-Sachs-Teller identity (``result["lst_residual"]``) and the
        acoustic branches carrying zero oscillator strength
        (``result["acoustic_strength_fraction"]``). Periodic only.
        """
        numbers, positions, cell = self._periodic_arrays(atoms, "get_crystal_ir")
        if epsilon_infinity is None:
            raise ValueError(
                "get_crystal_ir needs epsilon_infinity: it is an INPUT here "
                "(get_dielectric_tensor computes one), and a default would be a "
                "number nobody chose"
            )
        if damping_cm is None:
            raise ValueError(
                "get_crystal_ir needs damping_cm (cm^-1): gamma stands for physics "
                "a harmonic spectrum does not contain, so it is an INPUT and is "
                "never modelled"
            )
        grid = self._grid_for("get_crystal_ir", replication, self.phonon_replication)
        extra: dict[str, str | int | float] = {}
        if born_source is not None:
            extra["born_source"] = str(born_source)
        if declaration is not None:
            extra["declaration"] = str(declaration)
        if points is not None:
            extra["points"] = int(points)
        if stop_cm is not None:
            extra["stop_cm"] = float(stop_cm)
        return self._record(gxtb_native.crystal_ir(
            numbers,
            positions,
            cell,
            float(epsilon_infinity),
            float(damping_cm),
            replication=[int(n) for n in grid],
            charge=self.charge,
            uhf=self.uhf,
            params=self.params,
            **extra,
            **self._scf_conditions(periodic=True, allow_nn=True),
        ))

    @_au.ase_result(
        (_au._ENERGY, "fermi_level fermi_smearing phonon_smearing omega_log frequencies area"),
        (_au._DOS, "fermi_dos"),
    )
    def get_electron_phonon(self, atoms=None, fermi_smearing=None,
                            phonon_smearing=None, mu_star=None,
                            replication=None, q_mesh=None,
                            smearing_ladder=None, points=None,
                            acoustic_cutoff_cm=None):
        """Electron-phonon coupling: alpha^2 F(w), lambda and Allen-Dynes T_c.

        Periodic and METALLIC. The ground state needs an electronic
        temperature (``etemp`` on the calculator); on an integer-filled state
        there is no Fermi surface for the double delta and the route refuses.

        A collinear result reports the two spin-resolved spectral functions
        in ``spin_channels`` and their DOS-weighted aggregate. Each channel
        keeps its SCF particle number and has its own chemical potential.

        ``fermi_smearing`` (sigma_F) and ``phonon_smearing`` (sigma_ph) are
        REQUIRED, in Hartree, and are SEPARATE inputs on separate energy
        scales -- one number cannot serve both. ``mu_star`` is REQUIRED and is
        an input of the Allen-Dynes FIT FORMULA, which is a fit to numerical
        solutions of the isotropic Eliashberg equations and not a solution of
        them.

        g-xTB is semiempirical and minimal-valence and its parameters never
        saw a deformation potential: ``result["coupling_lambda"]`` is
        INTERNALLY CONSISTENT with this package's bands and phonons, NOT a
        predicted material lambda. ``result["caveat"]`` carries the sentence.

        Any q the DFPT route refuses leaves the coupling, ``omega_log`` and
        ``tc_kelvin`` as ``None`` and fills ``result["blocked"]``: a
        Brillouin-zone average with a hole in it is a wrong average, not a
        smaller one.
        """
        numbers, positions, cell = self._periodic_arrays(
            atoms, "get_electron_phonon"
        )
        if fermi_smearing is None:
            raise ValueError(
                "get_electron_phonon needs fermi_smearing (Hartree): sigma_F is "
                "the ELECTRONIC width of the Fermi-surface double delta, where "
                "this calculation is usually wrong, and a default would be a "
                "number nobody chose"
            )
        if phonon_smearing is None:
            raise ValueError(
                "get_electron_phonon needs phonon_smearing (Hartree): sigma_ph "
                "is the width of delta(w - w_qv) and lives on the PHONON scale, "
                "orders of magnitude below the electronic one, so it is a "
                "separate INPUT"
            )
        if mu_star is None:
            raise ValueError(
                "get_electron_phonon needs mu_star: it is an INPUT of the "
                "Allen-Dynes FIT FORMULA and is never modelled here"
            )
        grid = self.phonon_replication if replication is None else replication
        extra: dict[str, list[int] | list[float] | int | float] = {}
        if q_mesh is not None:
            extra["q_mesh"] = [int(n) for n in q_mesh]
        if smearing_ladder is not None:
            extra["smearing_ladder"] = [float(v) for v in smearing_ladder]
        if points is not None:
            extra["points"] = int(points)
        if acoustic_cutoff_cm is not None:
            extra["acoustic_cutoff_cm"] = float(acoustic_cutoff_cm)
        return self._record(gxtb_native.electron_phonon(
            numbers,
            positions,
            cell,
            float(fermi_smearing),
            float(phonon_smearing),
            float(mu_star),
            replication=[int(n) for n in grid],
            charge=self.charge,
            uhf=self.uhf,
            params=self.params,
            **extra,
            **self._scf_conditions(periodic=True),
        ))

    @_au.ase_result(
        (_au._QUARTIC, "values magnitude permutation_residual acoustic_residual"),
        (_au._LENGTH, "step"),
    )
    def get_quartic_force_constants(
        self, atoms=None, replication=None, step=None, threshold=1.0e-10, save=None,
        route=None,
    ):
        """Periodic fourth-order force constants: the four-phonon material.

        ``route=None``/``"analytic"``: the 2n+2 quartic tensor on the BvK
        supercell (closed-shell cells, no displacement; ``step`` is refused).
        ``"hessian-differences"``: ``1 + 2n + 2n(n-1)`` analytic supercell
        Hessians for ``n = 3*N_primitive`` (73 for a two-atom cell),
        second-differenced with ``step`` (bohr) -- a STRUCTURAL-level tensor, since a
        second difference amplifies the Hessian's own floor by ``1/h^2``.
        EXPENSIVE either way. Check ``result["provenance"]`` and
        ``result["warnings"]`` (the analytic legs are analytic under PBC too
        since the periodic AES F_R ledger item closed). Read ``permutation_residual``
        and ``acoustic_residual`` before the numbers. ``save`` writes the
        self-describing export. Periodic only.
        """
        numbers, positions, cell = self._periodic_arrays(
            atoms, "get_quartic_force_constants"
        )
        grid = self.phonon_replication if replication is None else replication
        extra: dict[str, float | str] = {} if step is None else {"step": float(step)}
        if route is not None:
            extra["route"] = str(route)
        return self._record(gxtb_native.quartic_force_constants(
            numbers,
            positions,
            cell,
            replication=[int(n) for n in grid],
            threshold=float(threshold),
            save=save,
            charge=self.charge,
            uhf=self.uhf,
            params=self.params,
            **extra,
            **self._scf_conditions(periodic=True, allow_nn=True),
        ))

    def get_static_dielectric(
        self, epsilon_infinity, atoms=None, replication=None, born=None
    ):
        """Static dielectric tensor from the Gamma spectrum and Born charges.

        ``epsilon_infinity`` is an INPUT scalar; the first-principles tensor is
        the ``dielectric_tensor`` property. ``born`` selects ``"model"``
        (default) or ``"dfpt"``. An imaginary or sub-1 cm^-1 optical mode is
        REFUSED, because eps_0 sums ``S/omega^2`` over the optical branches and
        such a structure has no static dielectric constant. Periodic only.
        """
        numbers, positions, cell = self._periodic_arrays(atoms, "get_static_dielectric")
        grid = self._grid_for("get_static_dielectric", replication, self.phonon_replication)
        return self._record(gxtb_native.static_dielectric(
            numbers,
            positions,
            cell,
            float(epsilon_infinity),
            replication=[int(n) for n in grid],
            born=born,
            charge=self.charge,
            uhf=self.uhf,
            params=self.params,
            **self._scf_conditions(periodic=True, allow_nn=True),
        ))

    def _cphf_conditions(self, derived):
        """SCF conditions for the closed-shell CPHF routes that take NO
        solvation: a configured ALPB solvent is REFUSED loudly here rather than
        dropped, because a gradient of a solvated energy computed in vacuum is
        a different number under the same name."""
        if self.solvent is not None or self.solvent_params is not None:
            raise ValueError(
                f"{derived}: the analytic dP/dR behind this route has no solvation "
                "term (design section 16, molecular multipoles/orbital-energy response restrictions); construct the "
                "calculator without solvent= / solvent_params= for it"
            )
        conditions = dict(self._scf_conditions(derived=derived))
        conditions.pop("solvent", None)
        conditions.pop("solvent_params", None)
        return conditions

    @_au.ase_result(
        (_au._ENERGY, "core_hamiltonian orbital_energies fermi_level electronic_kt"),
        groups=("orbital_energies", "fermi_level"),
    )
    def get_electronic_structure(self, atoms=None):
        """exposing existing quantities: S, H0, P, orbital energies, occupations, Fermi level, EEQ
        charges, Mulliken populations and the reference valence count, with
        the MEASURED identity residuals (items 11-22). The core Hamiltonian,
        the orbital energies and the Fermi level are in eV; the matrices of
        the overlap and the density have no unit. Molecular only.
        """
        numbers, positions = self._molecular_arrays(atoms, "get_electronic_structure")
        return self._record(gxtb_native.electronic_structure(
            numbers,
            positions,
            charge=self.charge,
            uhf=self.uhf,
            params=self.params,
            efield=self.efield,
            **self._scf_conditions(derived="get_electronic_structure", allow_nn=True, allow_field=True),
        ))

    def get_molecular_multipole(self, order, atoms=None, convention="detraced", origin=None):
        """molecular multipoles: the rank-``order`` molecular multipole (e angstrom^n), in the named convention -- 'detraced' (traceless),
        'cartesian' (raw) or 'buckingham'. Read ``metric_regularizer_leak``
        before comparing against ``get_dipole_moment()``: the two are taken in
        different metrics and differ by up to leak*|R|. The optional origin is specified in angstrom. Molecular only.
        """
        numbers, positions = self._molecular_arrays(atoms, "get_molecular_multipole")
        report = self._record(gxtb_native.molecular_multipole(
            numbers,
            positions,
            int(order),
            convention=convention,
            origin=None if origin is None else [float(c) / Bohr for c in origin],
            charge=self.charge,
            uhf=self.uhf,
            params=self.params,
            efield=self.efield,
            **self._scf_conditions(derived="get_molecular_multipole", allow_nn=True, allow_field=True),
        ))

        return _au.multipole_result(report, derivative=False)

    def get_multipole_gradient(self, order, atoms=None, convention="detraced", origin=None):
        """molecular multipoles item 49: analytic dM^(n)/dR (e angstrom^(n-1)). Closed shell, no
        field, no solvation, no NN (typed refusals otherwise). Rank 1 is the
        APT. The optional origin is specified in angstrom. Molecular only.
        """
        numbers, positions = self._molecular_arrays(atoms, "get_multipole_gradient")
        report = self._record(gxtb_native.multipole_gradient(
            numbers,
            positions,
            int(order),
            convention=convention,
            origin=None if origin is None else [float(c) / Bohr for c in origin],
            charge=self.charge,
            uhf=self.uhf,
            params=self.params,
            **self._cphf_conditions("get_multipole_gradient"),
        ))

        return _au.multipole_result(report, derivative=True)

    @_au.ase_result(
        (_au._ENERGY, "orbital_energies"),
        (_au._GRADIENT, "gradients degenerate_block_derivatives"),
    )
    def get_orbital_energy_gradients(
        self,
        atoms=None,
        response_max_iterations=None,
        response_tolerance=None,
        response_accept_residual=None,
        response_divergence_factor=None,
        response_min_denominator=None,
        response_preconditioner_floor=None,
    ):
        """orbital-energy response items 77/78: d(eps_n)/dR for every MO (Hartree/bohr) and the
        U^R amplitudes. READ ``result["has_degeneracy"]`` first -- inside a
        degenerate block the per-orbital number is not defined and the
        block-resolved derivatives are the object to use. Molecular only.
        """
        numbers, positions = self._molecular_arrays(atoms, "get_orbital_energy_gradients")
        return self._record(gxtb_native.orbital_energy_gradients(
            numbers,
            positions,
            charge=self.charge,
            uhf=self.uhf,
            params=self.params,
            **self._response_conditions(
                response_max_iterations=response_max_iterations,
                response_tolerance=response_tolerance,
                response_accept_residual=response_accept_residual,
                response_divergence_factor=response_divergence_factor,
                response_min_denominator=response_min_denominator,
                response_preconditioner_floor=response_preconditioner_floor,
            ),
            **self._cphf_conditions("get_orbital_energy_gradients"),
        ))

    @_au.ase_result(
        (_au._ENERGY, "homo lumo gap"),
        (_au._GRADIENT, "gradient homo_gradient lumo_gradient"),
    )
    def get_frontier_gap_gradient(self, atoms=None):
        """orbital-energy response item 69: d(eps_LUMO - eps_HOMO)/dR (Hartree/bohr), with
        ``frontier_degenerate`` set when either edge is degenerate. Molecular
        only.
        """
        numbers, positions = self._molecular_arrays(atoms, "get_frontier_gap_gradient")
        return self._record(gxtb_native.frontier_gap_gradient(
            numbers,
            positions,
            charge=self.charge,
            uhf=self.uhf,
            params=self.params,
            **self._cphf_conditions("get_frontier_gap_gradient"),
        ))

    @_au.ase_result(
        (_au._ENERGY, "total zero_field_total energy_delta orbital_energies magnetic h0 acp exchange tmag spin_zeeman charge_terms"),
        groups=("charge_terms",),
    )
    def get_magnetic_field_state(
        self,
        field,
        atoms=None,
        full_phase=False,
        tmag=True,
        zero_field_reference=True,
        spin_zeeman=True,
    ):
        """An SCF converged IN a finite uniform magnetic field. Molecular only.

        ``field`` is ``(Bx, By, Bz)`` in ATOMIC UNITS. **1 a.u. = 1715.3 T**
        on this track's Gaussian convention (``mu_B = 1/(2c) = alpha/2``), so
        a laboratory 10 T field is ``5.8e-3`` a.u. and the strong-field
        regime the literature calls interesting starts near 100 a.u.

        There is no ASE standard property for this, and deliberately not a
        calculator keyword either: a finite ``B`` selects a different
        Hamiltonian rather than adding a term, so ``calc.get_potential_energy``
        must not quietly become ``E(B)``. This is a method that hands back the
        field's own state; :meth:`get_magnetic_field_gradient` is the
        matching ``dE(B)/dR``.

        Two switches change the physics rather than the accuracy:

        ``tmag``
            The kinetic extension ``T^mag`` is a DECLARED MODEL EXTENSION, not
            a consequence of the London phase — g-xTB's H0 is a parametrised
            two-centre form, not an operator integral, so phase inheritance
            alone produces neither the paramagnetic ``L.B/2c`` nor the
            diamagnetic ``A^2/8c^2``. Pass ``tmag=False`` to measure what it
            contributes.
        ``full_phase``
            Evaluates the London phase inside the molecular operator integrals,
            including generated H0 anisotropy and the AES multipoles.
            Analytic finite-field nuclear gradients use the pair-midpoint model.

        Read ``result["hermiticity_defect"]``: it is MEASURED and asserted,
        never symmetrised away.
        """
        numbers, positions = self._molecular_arrays(atoms, "get_magnetic_field_state")
        # The finite-B entry point takes neither solvation nor CPCM/NN, so the
        # generic SCF conditions cannot be splatted in whole: `solvent=None`
        # alone was enough to make this getter raise `TypeError: magnetic_field()
        # got an unexpected keyword argument 'solvent'` on EVERY call. It was
        # invisible because `bfield` had no surface-parity test — the gap audit
        # H3 named. A configured solvent is REFUSED here rather than dropped,
        # because dropping it would return gas-phase numbers under a solvent
        # label.
        conditions = self._scf_conditions(derived="get_magnetic_field_state")
        for key in ("solvent", "solvent_params"):
            if conditions.pop(key, None) is not None:
                raise ValueError(
                    "implicit solvation is not supported by "
                    "get_magnetic_field_state in v0.4.0: the finite-B SCF is a "
                    "different Hamiltonian (London-phased, complex) and carries "
                    "no solvation operator, so the solvent would be silently "
                    "absent from the field's own energy"
                )
        return self._record(gxtb_native.magnetic_field(
            numbers,
            positions,
            [float(component) for component in field],
            full_phase=bool(full_phase),
            tmag=bool(tmag),
            zero_field_reference=bool(zero_field_reference),
            spin_zeeman=bool(spin_zeeman),
            charge=self.charge,
            uhf=self.uhf,
            params=self.params,
            **conditions,
        ))

    @_au.ase_result(
        (_au._ENERGY, "energy energy_delta tmag_energy spin_zeeman_energy spin_energy exchange_energy acp_energy energy_breakdown"),
        (_au._GRADIENT, "gradient forces exchange_correction acp_correction phase_leg acp_phase_leg tmag_leg tmag_midpoint_channel zeeman_integral_leg zeeman_phase_leg zeeman_pulay_leg"),
        groups=("energy_breakdown",),
    )
    def get_magnetic_field_gradient(
        self,
        field,
        atoms=None,
        full_phase=False,
        tmag=True,
        spin_zeeman=True,
    ):
        """``dE(B)/dR`` of a state converged IN a finite uniform magnetic
        field (design §8.2 (the imaginary response and magnetizability)). Molecular only. RESTRICTED and collinear
        OPEN-SHELL -- set ``GxTB(uhf=...)`` or a charge that makes the molecule
        a radical.

        ``field`` is ``(Bx, By, Bz)`` in ATOMIC UNITS. **1 a.u. = 1715.3 T**
        on this track's Gaussian convention.

        Deliberately a method and NOT the ``forces`` property: a finite ``B``
        selects a different Hamiltonian, so returning ``dE(B)/dR`` from
        ``atoms.get_forces()`` would let an optimizer relax on one surface
        while reporting the energy of another. ``result["forces"]`` is
        ``-gradient`` in eV/angstrom, and the energies are in eV.

        Read the per-leg vectors when you want to know what the field is doing
        to the forces: ``phase_leg`` and ``acp_phase_leg`` are the derivative
        of the London phase itself (a term with no zero-field counterpart),
        ``tmag_leg`` is the declared model extension's, and on an open-shell
        run ``zeeman_integral_leg`` / ``zeeman_pulay_leg`` are the two halves
        of the spin-Zeeman block, which cancel.
        """
        numbers, positions = self._molecular_arrays(atoms, "get_magnetic_field_gradient")
        # Same refusal as `get_magnetic_field_state`, and for the same reason:
        # the finite-B entry point takes no solvation, so splatting the generic
        # SCF conditions raises `TypeError: ... unexpected keyword argument
        # 'solvent'`, and dropping a configured solvent would return gas-phase
        # forces under a solvent label.
        conditions = self._scf_conditions(derived="get_magnetic_field_gradient")
        for key in ("solvent", "solvent_params"):
            if conditions.pop(key, None) is not None:
                raise ValueError(
                    "implicit solvation is not supported by "
                    "get_magnetic_field_gradient in v0.4.0: the finite-B SCF is "
                    "a different Hamiltonian (London-phased, complex) and "
                    "carries no solvation operator, so the solvent would be "
                    "silently absent from the field's own forces"
                )
        return self._record(gxtb_native.magnetic_field_gradient(
            numbers,
            positions,
            [float(component) for component in field],
            full_phase=bool(full_phase),
            tmag=bool(tmag),
            spin_zeeman=bool(spin_zeeman),
            charge=self.charge,
            uhf=self.uhf,
            params=self.params,
            **conditions,
        ))

    @_au.ase_result(
        (
            _au._ENERGY,
            "chemical_potential electronegativity hardness electrophilicity "
            "ionisation_potential electron_affinity",
        ),
        (_au._SOFTNESS, "softness local_softness_plus local_softness_minus local_softness_zero"),
    )
    def get_conceptual_dft(
        self,
        atoms=None,
        route="finite-difference",
        cation_multiplicity=2,
        anion_multiplicity=2,
    ):
        """Conceptual-DFT descriptors (property items 51-70). Molecular only.

        Chemical potential, electronegativity, hardness, softness,
        electrophilicity, IP/EA, and the condensed Fukui functions
        ``f_plus`` / ``f_minus`` / ``f_zero`` with the dual descriptor and the
        local softness.

        ``route`` picks WHICH derivative, and the three are different objects
        rather than three spellings of one:

        ``'grand-canonical'``
            Analytic, and needs ``etemp > 0``. The chemical potential IS the
            SCF's Fermi level and ``d/dN = (1/D_F) d/dmu``. The hardness
            ``1/D_F`` DIVERGES as the temperature falls on a gapped molecule
            — physics, not a defect — and the route is refused outright below
            the Fermi-DOS floor rather than dividing by a finite float that
            happens to be 1e-178.
        ``'finite-difference'``
            Two extra SCFs at ``N-1`` and ``N+1``. A finite difference, and
            the provenance says so.
        ``'frozen-orbital'``
            Koopmans descriptors from the frontier energies, neglecting
            relaxation of the ion. Degenerate frontiers use normalized
            equal-weight block projectors, an explicit ensemble convention
            invariant to rotations within each block.
            ``result["route_approximates_finite_difference"]`` is ``True``.

        Read ``result["sum_rules"]``: ``sum_A f_A = 1`` is MEASURED and
        reported, never imposed by normalising, so it is the check that the
        condensation is complete.
        """
        numbers, positions = self._molecular_arrays(atoms, "get_conceptual_dft")
        return self._record(gxtb_native.conceptual_dft(
            numbers,
            positions,
            route=str(route),
            cation_multiplicity=int(cation_multiplicity),
            anion_multiplicity=int(anion_multiplicity),
            charge=self.charge,
            uhf=self.uhf,
            params=self.params,
            **self._scf_conditions(derived="get_conceptual_dft"),
        ))

    @_au.ase_result(
        (
            _au._ENERGY,
            "chemical_potential chemical_potential_alpha chemical_potential_beta "
            "spin_chemical_potential electronic_kt hardness spin_hardness charge_spin_coupling "
            "charge_spin_coupling_transpose independent_particle_hardness "
            "independent_particle_spin_hardness",
        ),
        (_au._SOFTNESS, "spin_softness local_spin_softness"),
        (_au._DOS, "dos_alpha dos_beta"),
    )
    def get_spin_conceptual_dft(
        self,
        atoms=None,
        route="grand-canonical",
        kernel_coupling="self-consistent",
    ):
        """SPIN-channel conceptual-DFT descriptors (items 57 spin, 65, 66, 67).

        Molecular only. The spin chemical potential ``mu_S = dA/dM``, the spin
        hardness ``eta_SS = d2A/dM2``, the charge-spin coupling
        ``eta_NS = d2A/dNdM`` and the four condensed first derivatives
        ``charge_fukui`` (drho/dN), ``spin_fukui`` (dm/dN, item 57),
        ``charge_response_to_spin`` (drho/dM) and ``magnetization_fukui``
        (dm/dM).

        CONVENTION, because there are two in the literature:
        ``M = N_alpha - N_beta``, NOT ``M/2`` and not ``S_z``. Against a source
        that uses ``S_z`` this ``mu_S`` is half and these second derivatives a
        quarter, and no sum rule anywhere would notice the difference.

        A CLOSED-SHELL reference makes EVERY number here identically zero. Set
        the calculator's ``uhf`` (or hand it a charged/open-shell system)
        before reading anything: ``result["open_shell"]`` is the flag and a
        warning repeats it.

        ``route`` picks WHICH derivative:

        ``'grand-canonical'``
            Analytic, needs ``etemp > 0``. The 2x2 constrained occupation
            response with two particle-number constraints, two chemical
            potentials and the coupled UHF kernel. Its hardnesses DIVERGE as
            the temperature falls on a gapped channel -- physics, not a defect
            -- and the route is refused below the Fermi-DOS floor rather than
            dividing two vanishing numbers.
        ``'finite-difference'``
            Up to seven SCFs on the integer ``(N, M)`` lattice. ``hardness``
            (eta_NN) is ``None`` there: ``N`` and ``M`` share parity, so the
            lattice has no ``dN`` step at fixed ``M``, and the number is
            reported ABSENT rather than as the contaminated combination the
            four-corner stencil would give.
        ``'frozen-orbital'``
            Koopmans, per spin channel, at ``kT -> 0``. There the free energy
            has a KINK and not a curvature, so every second-order number is a
            unit-step difference with the step stated.
            Degenerate frontier densities use normalized equal-weight block
            projectors separately in each channel.

        ``kernel_coupling='independent-particle'`` is a FALSIFIER SWITCH on the
        grand-canonical route: it drops the coupled kernel, after which the
        spin hardness collapses onto the charge hardness EXACTLY. Use it to
        reproduce the gate that shows the kernel matters, not as an
        approximation.

        Read ``result["sum_rules"]`` (the four sums are 1, 0, 0, 1, MEASURED
        and never imposed) and ``result["identities"]["maxwell_residual"]``
        (item 67 is built twice, from two separate solves; this is their
        difference).
        """
        numbers, positions = self._molecular_arrays(atoms, "get_spin_conceptual_dft")
        return self._record(gxtb_native.spin_conceptual_dft(
            numbers,
            positions,
            route=str(route),
            kernel_coupling=str(kernel_coupling),
            charge=self.charge,
            uhf=self.uhf,
            params=self.params,
            **self._scf_conditions(derived="get_spin_conceptual_dft"),
        ))

    def get_hyperfine(self, atoms=None):
        """Isotropic Fermi-contact hyperfine couplings A_iso per nucleus, MHz.

        ``A_iso = (8pi/3) g_e mu_B g_N mu_N rho_spin(R_N)/(2<Sz>)`` from the
        UHF spin density evaluated AT the nucleus; construct the calculator
        with ``uhf>=1`` (a closed shell returns exact zeros). Molecular only.
        Every atom entry names the isotope and the nuclear g-factor ``g_N`` it
        refers to (the most abundant magnetic isotope; 13C/17O/29Si/33S where
        the abundant one has I = 0); atoms with no tabulated magnetic isotope
        get ``a_iso_mhz=None`` and only a spin density. The dipolar part is
        computed ('dipolar', one traceless spin-dipole tensor per atom, same
        isotope and g_N). [experimental]: the cuspless q-vSZP basis
        OVERSHOOTS the contact density by ~1.5x (H atom 2162 vs 1420.4 MHz
        exact) and the values are reported as is.
        """
        numbers, positions = self._molecular_arrays(atoms, "get_hyperfine")
        return self._record(gxtb_native.hyperfine(
            numbers,
            positions,
            charge=self.charge,
            uhf=self.uhf,
            params=self.params,
            efield=self.efield,
            **self._scf_conditions(derived="get_hyperfine", allow_nn=True, allow_field=True),
        ))

    @_au.ase_result(
        (_au._LENGTH, "gauge_origin"),
    )
    def get_magnetizability(self, atoms=None, tmag=True):
        """Static magnetizability chi = -d2E/dB2 in a.u. (design §8.2 (the imaginary response and magnetizability)).

        The imaginary CPSCF on the pair-midpoint London Hamiltonian with the
        declared ``T^mag`` extension -- the same Hamiltonian
        ``get_magnetic_field_state()`` converges. A closed shell, or
        a collinear open shell (construct the calculator with ``uhf>=1``),
        where the CPSCF is solved per spin channel and the spin-Zeeman block
        is excluded (a permanent moment, not a susceptibility) -- the
        'reference' key names which. ``tmag=False`` selects pure phase
        inheritance. The configured electric field in atomic units selects
        the molecular reference SCF. A bulk crystal gives the response per
        primitive cell on the calculator's ``kpts``.

        [experimental]: the functional form is verified by identities, the
        absolute numbers are not claimed to reproduce experiment.
        """
        numbers, positions, conditions = self._molecular_or_crystal(
            atoms, "get_magnetizability", allow_nn=True
        )
        return self._record(gxtb_native.magnetizability(
            numbers,
            positions,
            charge=self.charge,
            uhf=self.uhf,
            params=self.params,
            tmag=tmag,
            **conditions,
        ))

    def get_magnetizability_gradient(self, atoms=None, tmag=True):
        """Analytic nuclear derivative dchi/dR of ``get_magnetizability()``.

        ``derivative`` has the shape (N,3,3,3), atom and axis first, in atomic
        units per bohr; no ASE eV/Angstrom conversion. A bulk crystal gives
        the value per primitive cell on ``kpts``, where an atom moves together
        with its lattice images. Reference, model and field conditions are
        those of ``get_magnetizability()``.
        """
        numbers, positions, conditions = self._molecular_or_crystal(
            atoms, "get_magnetizability_gradient"
        )
        return self._record(gxtb_native.magnetizability_gradient(
            numbers,
            positions,
            charge=self.charge,
            uhf=self.uhf,
            params=self.params,
            tmag=tmag,
            **conditions,
        ))

    def get_hypermagnetizability(self, atoms=None, tmag=True):
        """Pure magnetic fourth response X = -d^4E/dB^4, shape (3,3,3,3).

        Gaussian magnetic atomic units; no ASE eV/Angstrom conversion.
        Analytic stationary Taylor energy with first- and second-order
        CPSCF. Restricted or collinear open shell; spin-Zeeman excluded. A
        bulk crystal gives the response per primitive cell on ``kpts``. Returns the native report, including convergence,
        directional reconstruction residual and the matching chi tensor.
        Absolute magnetic accuracy remains experimental.
        """
        feature = "get_hypermagnetizability"
        numbers, positions, conditions = self._molecular_or_crystal(
            atoms, feature, allow_nn=True
        )
        if conditions.pop("efield", None) is not None:
            raise ValueError(f"{feature} needs a reference without an electric field")
        return self._record(gxtb_native.hypermagnetizability(
            numbers, positions, charge=self.charge, uhf=self.uhf,
            params=self.params, tmag=tmag,
            **conditions,
        ))

    def get_cotton_mouton(self, atoms=None, tmag=True, temperature=None, **response_controls):
        """The Cotton-Mouton hypermagnetizability eta(B,B,F,F), ATOMIC UNITS.

        ``result["eta"]`` is (3, 3, 3, 3) as nested lists, indexed
        ``[B_a][B_b][F_c][F_d]``, with ``eta = -d^4E/dB dB dF dF``;
        ``result["anisotropy"]`` is ``(1/15) sum(3 eta_abab - eta_aabb)``,
        the quantity a Cotton-Mouton experiment measures (design §13, theory 33;
        the Cotton-Mouton hypermagnetizability). Analytic -- the 2n+2 assembly of
        theory 6.1 with the pairing functional written out for legs that
        carry a metric -- and gated against the second field difference of
        the analytic magnetizability.

        The identities that certify it come back MEASURED, never imposed:
        ``pairing_asymmetry`` (theory 6.4 (ii)), ``index_symmetry_magnetic``
        and ``index_symmetry_field`` (the assembly is not symmetric row by
        row, so these test its signs), and ``charge_chain_nonlinearity`` (the
        exchange lambda(q) chain's affinity, on which its exact two-point
        terms rest).

        NOT converted to eV: a fourth derivative with respect to two magnetic
        and two electric fields has no eV/Angstrom form worth inventing.
        Molecular; a closed shell, or a collinear open shell (``uhf``)
        assembled per spin channel (open-shell Cotton-Mouton).

        ``temperature=T`` (kelvin) adds ``result["constant"]``: the molar
        Cotton-Mouton CONSTANT ``_mC = (2 pi N_A/27)[Delta eta + (2/(15 kT))
        Delta(alpha chi)]`` (Buckingham-Pople), the scalar an experiment
        reports, with its temperature-independent and Langevin pieces in
        a.u. and the constant in cm^3 G^-2 mol^-1, from the static
        polarizability and the magnetizability of the SAME state. There is
        no default temperature: the Langevin term IS the temperature
        dependence.
        """
        numbers, positions = self._molecular_arrays(atoms, "get_cotton_mouton")
        return self._record(gxtb_native.cotton_mouton(
            numbers,
            positions,
            charge=self.charge,
            uhf=self.uhf,
            params=self.params,
            tmag=tmag,
            temperature=None if temperature is None else float(temperature),
            efield=self.efield,
            **self._response_conditions(**response_controls),
            **self._scf_conditions(
                derived="get_cotton_mouton", allow_nn=True, allow_field=True
            ),
        ))

    @_au.ase_result(
        (_au._ENERGY, "omega"),
        (_au._DIPOLE, "electric_dipole"),
    )
    def get_td_ecd_giao(self, atoms=None, n_states=5, method=None, phase_model="pair-midpoint"):
        """London length-gauge ECD of the spin-conserving RPA or TDA, in atomic units.

        A bulk crystal gives the vertical excitations per primitive cell on
        the calculator's ``kpts``.
        """
        if self.roks or self.excited_state is not None:
            raise NotImplementedError("London-orbital ECD requires a collinear ground-state reference")
        numbers, positions, conditions = self._molecular_or_crystal(atoms, "get_td_ecd_giao", allow_nn=True)
        if self.td_tolerance is not None:
            conditions["tolerance"] = self.td_tolerance
        return self._record(gxtb_native.td_ecd_giao(
            numbers,
            positions,
            n_states=n_states,
            method=method,
            charge=self.charge,
            uhf=self.uhf,
            params=self.params,
            unrestricted=self.unrestricted,
            phase_model=phase_model,
            **conditions,
        ))

    @_au.ase_result(
        (_au._ENERGY, "energy_shift first_order relaxation expectation energy_reference energy_with_soc orbital_energies orbital_energies_reference zeta"),
    )
    def get_spin_orbit(
        self, atoms=None, zeta=None, provenance=None, model=None
    ):
        """Spin-orbit coupling IN the spinor Fock (spin-orbit coupling in the spinor Fock), Hartree.

        ``H_SO = sum_A sum_l zeta(Z_A, l) L.S`` on the AO x spin basis, added
        to the spinor Fock; the spin-orbit energy ``result["energy_shift"]``
        is ``E_el(zeta) - E_el(0)`` between two spinor SCFs on ONE code path.
        ``zeta`` is a REQUIRED input with no default: a dict
        ``{(Z, l): zeta_Eh}`` with a ``provenance`` string (source, method,
        basis), or ``model="unscreened-hydrogenic"`` selected by name (its
        magnitudes are badly too large; only the ordering is meaningful, and
        it says so). A missing ``(Z, l)`` for a shell that is present raises
        NotImplementedError per element -- never a silent zero (p on the
        second row, p and d from the third; hydrogen has only s).
        ``first_order`` is
        exactly zero for a real collinear reference; ``expectation`` is
        ``<H_SO>`` at the converged spinor density. Molecular (a k stack
        raises NotImplementedError, k-point spin-orbit coupling). See
        ``gxtb_native.spin_orbit``. [experimental].
        """
        numbers, positions = self._molecular_arrays(atoms, "get_spin_orbit")
        extra: dict[str, dict[tuple[int, int], float] | str] = {}
        if zeta is not None:
            extra["zeta"] = {
                (int(z), int(l)): float(value) for (z, l), value in dict(zeta).items()
            }
        if provenance is not None:
            extra["provenance"] = str(provenance)
        if model is not None:
            extra["model"] = str(model)
        return self._record(gxtb_native.spin_orbit(
            numbers,
            positions,
            charge=self.charge,
            uhf=self.uhf,
            params=self.params,
            efield=self.efield,
            **extra,
            **self._scf_conditions(derived="get_spin_orbit", allow_field=True),
        ))

    @_au.ase_result(
        (_au._ENERGY, "manifold_gap zeta"),
    )
    def get_g_tensor(
        self, atoms=None, zeta=None, provenance=None, model=None, tmag=True
    ):
        """The electronic g-tensor (the g-tensor), dimensionless.

        ``g = g_e 1 + Delta g`` with ``Delta g_lk = E^(B_l, lambda_k)/(mu_B S)``:
        the COUPLED orbital-Zeeman / spin-orbit cross term of the collinear
        open-shell reference (construct the calculator with ``uhf>=1``; a
        closed shell raises ValueError, there is no spin to define g on). By
        2n+1 it is one contraction of the per-spin London first-order density
        of the magnetizability with ``Im(zeta L_k/2)`` of ``H_SO``, so it is
        first order in zeta. NOT included, and stated in the warnings: the
        relativistic mass and diamagnetic gauge corrections.

        A degenerate molecular doublet with one active electron or hole uses
        a frozen active-space SOC/Zeeman projection onto an isolated Kramers
        pair. Read ``method``, ``manifold_dimension`` and ``manifold_gap``.
        Its g is a symmetric positive splitting tensor with pseudospin
        columns; the collinear magnetizability is unavailable (NaN).

        ``zeta`` is REQUIRED as for ``get_spin_orbit`` -- a dict
        ``{(Z, l): zeta_Eh}`` with ``provenance``, or
        ``model="unscreened-hydrogenic"`` by name. ``result["delta_g"]`` is
        (3, 3) with the field index on the rows and the spin axis on the
        columns; ``principal`` holds the principal g values;
        ``asymmetry`` is measured, never imposed. Gated on NH: no parallel
        shift for a Sigma state, rotation covariance, translation invariance,
        and the finite-B derivative of <H_SO>. See ``gxtb_native.g_tensor``.
        [experimental].
        """
        numbers, positions = self._molecular_arrays(atoms, "get_g_tensor")
        extra: dict[str, dict[tuple[int, int], float] | str] = {}
        if zeta is not None:
            extra["zeta"] = {
                (int(z), int(l)): float(value) for (z, l), value in dict(zeta).items()
            }
        if provenance is not None:
            extra["provenance"] = str(provenance)
        if model is not None:
            extra["model"] = str(model)
        return self._record(gxtb_native.g_tensor(
            numbers,
            positions,
            charge=self.charge,
            uhf=self.uhf,
            params=self.params,
            tmag=tmag,
            **extra,
            **self._scf_conditions(derived="get_g_tensor"),
        ))

    @_au.ase_result(
        (_au._ENERGY, "zeta"),
    )
    def get_magnetoelectric(
        self, atoms=None, zeta=None, provenance=None, model=None, tmag=True
    ):
        """The linear MAGNETOELECTRIC response (the magnetoelectric response), ATOMIC UNITS.

        ``result["tensor"]`` is (3, 3, 3) as nested lists, indexed
        ``[F axis a][B axis b][spin axis k]``, with ``alpha^ME_ab,k =
        d mu_a / d B_b = -E^(F_a, B_b, lambda_k)``: the electric dipole a
        magnetic field induces on the collinear open-shell reference
        (construct the calculator with ``uhf>=1``; a closed shell raises
        ValueError) to first order in the spin-orbit coupling. By 2n+1 it is
        one contraction of the per-spin MIXED magnetic x electric second-order
        density of the open-shell Cotton-Mouton assembly (open-shell Cotton-Mouton) with
        ``Im(zeta L_k/2)`` of ``H_SO``, so it is EXACTLY linear in zeta; a
        centrosymmetric radical gives a structural zero. NOT included, and
        said in the warnings: the relativistic mass and diamagnetic gauge
        corrections and every nuclear contribution.

        ``zeta`` is REQUIRED as for ``get_spin_orbit``. ``along_spin_axis``
        is the (3, 3) ``k = z`` slice; ``multiplier_form_gap`` and
        ``energy_weighted_gap`` are the mixed pairs' identities, measured.
        Gated on the water cation against the electric-field derivative of
        the g-tensor's contraction, on O2 (a structural zero), on linearity
        in zeta and on rotation covariance. See
        ``gxtb_native.magnetoelectric``. [experimental]
        """
        numbers, positions = self._molecular_arrays(atoms, "get_magnetoelectric")
        extra: dict[str, dict[tuple[int, int], float] | str] = {}
        if zeta is not None:
            extra["zeta"] = {
                (int(z), int(l)): float(value) for (z, l), value in dict(zeta).items()
            }
        if provenance is not None:
            extra["provenance"] = str(provenance)
        if model is not None:
            extra["model"] = str(model)
        return self._record(gxtb_native.magnetoelectric(
            numbers,
            positions,
            charge=self.charge,
            uhf=self.uhf,
            params=self.params,
            tmag=tmag,
            **extra,
            **self._scf_conditions(derived="get_magnetoelectric", allow_nn=True),
        ))

    @_au.ase_result(
        (_au._ENERGY, "omega lowest_excitation"),
        (_au._LENGTH, "origin"),
        (_au._VOLUME, "alpha_length"),
    )
    def get_optical_activity(
        self,
        atoms=None,
        omegas=(0.02,),
        origin=None,
        near_resonance_window=None,
    ):
        """The optical-activity tensor G'(omega) (optical activity), ATOMIC UNITS.
        Returns a LIST of dicts, one per frequency.

        ``result[i]["g_prime"]`` is (3, 3) as nested lists, indexed
        ``[electric a][magnetic b]``: G'_ab = -2 omega sum_n
        Im(<0|mu_a|n><n|m_b|0>)/(omega_n^2 - omega^2) from the paired Casida
        response (no eigenstates), cross-gated against the complete sum over
        states. 'isotropic' is the part that carries the optical rotation of
        a fluid (a structural zero on an achiral molecule); 'alpha_length' the
        exact-dipole polarizability of the same legs. Length gauge about
        ``origin`` (bohr): origin dependent in a finite basis. Restricted or
        collinear UHF molecules at integer occupations. Frequencies are in
        hartree below the lowest RPA excitation. [experimental]
        """
        numbers, positions = self._molecular_arrays(atoms, "get_optical_activity")
        extra: dict[str, list[float] | float] = {}
        if origin is not None:
            extra["origin"] = [float(x) for x in origin]
        if near_resonance_window is not None:
            extra["near_resonance_window"] = float(near_resonance_window)
        results = gxtb_native.optical_activity(
            numbers,
            positions,
            [float(omega) for omega in omegas],
            charge=self.charge,
            uhf=self.uhf,
            params=self.params,
            **extra,
            **self._scf_conditions(derived="get_optical_activity", allow_nn=True),
        )
        for entry in results:
            self._record(entry)
        return results

    @_au.ase_result(
        (_au._ENERGY, "omega lowest_excitation"),
        (_au._LENGTH, "origin"),
        (_au._VOLUME, "alpha"),
        (_au._AREA, "dalpha_dr"),
    )
    def get_roa(
        self,
        atoms=None,
        omega=0.02,
        origin=None,
        near_resonance_window=None,
    ):
        """Raman optical activity in atomic units at the laser
        frequency ``omega`` in HARTREE. Returns the dict of
        ``gxtb_native.roa``: per mode the Barron invariants of the
        mass-weighted normal-coordinate derivatives of alpha, G' and A and
        the dimensionless CIDs Delta(0), Delta(180), Delta_x(90), Delta_z(90),
        plus the Cartesian derivatives. Length gauge about ``origin`` (bohr)
        for molecular restricted and collinear unrestricted references. The
        origin affects finite-basis results. [experimental]
        """
        numbers, positions = self._molecular_arrays(atoms, "get_roa")
        extra: dict[str, list[float] | float] = {}
        if origin is not None:
            extra["origin"] = [float(x) for x in origin]
        if near_resonance_window is not None:
            extra["near_resonance_window"] = float(near_resonance_window)
        result = gxtb_native.roa(
            numbers,
            positions,
            float(omega),
            charge=self.charge,
            uhf=self.uhf,
            params=self.params,
            **extra,
            **self._scf_conditions(derived="get_roa"),
        )
        self._record(result)
        return result

    @_au.ase_result(
        (_au._ENERGY, "energy j_yamaguchi j_noodleman j_bencini"),
    )
    def get_broken_symmetry_exchange(self, atoms=None, site_a=(0,), site_b=(1,), unpaired=None):
        """The BROKEN-SYMMETRY exchange coupling ``J`` between two spin sites
        (broken-symmetry exchange coupling), ATOMIC UNITS plus cm^-1: ``H = -2 J S_A.S_B``, ``J < 0``
        antiferromagnetic. Construct the calculator with ``uhf`` = the
        HIGH-SPIN unpaired count (at least 2); ``site_a`` / ``site_b`` are
        0-based atom indices; ``unpaired=(nA, nB)`` states the site counts
        (default: read off the HS site spin populations). Returns the dict of
        ``gxtb_rs.broken_symmetry_exchange``: ``j_yamaguchi`` (the headline),
        ``j_noodleman`` and ``j_bencini`` with their ``*_cm`` values, both
        determinants' energies, ``<S^2>`` and site spins, and ``localized``.
        An interpretation of two g-xTB SCF energies (theory 28.7).
        """
        numbers, positions = self._molecular_arrays(atoms, "get_broken_symmetry_exchange")
        extra = {}
        if unpaired is not None:
            extra["unpaired"] = (int(unpaired[0]), int(unpaired[1]))
        result = gxtb_native.broken_symmetry_exchange(
            numbers,
            positions,
            [int(atom) for atom in site_a],
            [int(atom) for atom in site_b],
            self.uhf,
            charge=self.charge,
            params=self.params,
            **extra,
            **self._scf_conditions(derived="get_broken_symmetry_exchange"),
        )
        self._record(result)
        return result

    @_au.ase_result(
        (_au._ENERGY, "omega lowest_excitation"),
    )
    def get_magneto_optical(
        self,
        atoms=None,
        omegas=(0.02,),
        zeta=None,
        provenance=None,
        model=None,
        near_resonance_window=None,
    ):
        """The MAGNETO-OPTICAL response (the magneto-optical response), ATOMIC UNITS. Returns a
        LIST of dicts, one per frequency.

        ``result[i]["tensor"]`` is (3, 3, 3) as nested lists, indexed
        ``[F axis a][F axis b][spin axis k]``: ``alpha^MO_ab,k(omega)``, the
        a<->b-odd part of ``d alpha_ab(omega)/d lambda_k`` on the collinear
        open-shell reference (construct the calculator with ``uhf>=1``; a
        closed shell raises ValueError) -- the antisymmetric dynamic
        polarizability behind the Faraday rotation and the magneto-optical
        Kerr effect, to first order in the spin-orbit coupling
        (``1/2 [alpha_ab - alpha_ba] = i alpha^MO``). ``vector`` is the
        Faraday/Kerr pseudo-vector ``1/2 eps_abc alpha^MO_ab`` per spin axis.
        Built from the paired Casida legs of both channels and the ODD half
        ``D = omega Delta^-1 Z`` of the response; algebraic under the TD
        convention ``A - B = Delta``. ORACLE-GATED by the spinor dynamic polarizability: the
        Richardson zeta-difference of the antisymmetric alpha(omega) of the
        spin-orbit spinor state (``get_spinor_dynamic_polarizability``)
        reproduces it to 5.2e-10 on 2.665e-3 on the water cation; its
        structural gates are measured.

        ``omegas`` are non-negative frequencies in HARTREE, each validated
        against the lowest UHF-RPA excitation before any solve; ``zeta`` is
        REQUIRED as for ``get_spin_orbit``. [experimental]
        """
        numbers, positions = self._molecular_arrays(atoms, "get_magneto_optical")
        extra: dict[str, dict[tuple[int, int], float] | str | float] = {}
        if zeta is not None:
            extra["zeta"] = {
                (int(z), int(l)): float(value) for (z, l), value in dict(zeta).items()
            }
        if provenance is not None:
            extra["provenance"] = str(provenance)
        if model is not None:
            extra["model"] = str(model)
        if near_resonance_window is not None:
            extra["near_resonance_window"] = float(near_resonance_window)
        results = gxtb_native.magneto_optical(
            numbers,
            positions,
            [float(omega) for omega in omegas],
            charge=self.charge,
            uhf=self.uhf,
            params=self.params,
            **extra,
            **self._scf_conditions(derived="get_magneto_optical"),
        )
        for entry in results:
            self._record(entry)
        return results

    @_au.ase_result(
        (_au._ENERGY, "omega precession_frequency guard_frequency guard_eigenvalues precession_guard_frequency precession_guard_eigenvalues min_gap reference_energy"),
        (_au._VOLUME, "real imaginary antisymmetric"),
    )
    def get_spinor_dynamic_polarizability(
        self,
        atoms=None,
        omegas=(0.02,),
        zeta=None,
        provenance=None,
        model=None,
        near_resonance_window=None,
        *,
        spinor_scf_max_cycles=None,
        response_max_iterations=None,
        response_tolerance=None,
    ):
        """The dynamic polarizability of the SPIN-ORBIT SPINOR state (The spinor dynamic polarizability), ATOMIC UNITS. Returns a LIST of dicts, one per frequency.

        The spinor SCF of the TD-convention functional ``E[Pi_s P]`` with
        ``H_SO`` in its Fock, then ``alpha_ab(omega)`` of its 2N spinors:
        ``result[i]["real"]`` and ``["imaginary"]`` are the 3x3 real and
        imaginary parts ``[observable axis][field axis]``, ``["antisymmetric"]``
        is ``Im alpha^A`` with ``alpha^A = (alpha - alpha^T)/2`` -- the
        Faraday/Kerr tensor at FINITE zeta. On a magnetized state the
        response operator has one precession root below every other root
        (``precession_roots``), so the solve is MINRES and every request
        carries an inertia certificate (``guard_eigenvalues``).

        ``omegas`` in HARTREE (negative allowed: ``alpha(-omega) =
        alpha(omega)*``); ``zeta`` is REQUIRED as for ``get_spin_orbit``.
        Each row gives the reference, per-frequency response and overall
        convergence verdicts. [experimental]
        """
        numbers, positions = self._molecular_arrays(
            atoms, "get_spinor_dynamic_polarizability"
        )
        extra: dict[str, dict[tuple[int, int], float] | str | float] = {}
        if zeta is not None:
            extra["zeta"] = {
                (int(z), int(l)): float(value) for (z, l), value in dict(zeta).items()
            }
        if provenance is not None:
            extra["provenance"] = str(provenance)
        if model is not None:
            extra["model"] = str(model)
        if near_resonance_window is not None:
            extra["near_resonance_window"] = float(near_resonance_window)
        results = gxtb_native.spinor_dynamic_polarizability(
            numbers,
            positions,
            [float(omega) for omega in omegas],
            charge=self.charge,
            uhf=self.uhf,
            params=self.params,
            spinor_scf_max_cycles=spinor_scf_max_cycles,
            response_max_iterations=response_max_iterations,
            response_tolerance=response_tolerance,
            **extra,
            **self._scf_conditions(derived="get_spinor_dynamic_polarizability"),
        )
        for entry in results:
            self._record(entry)
        return results

    @_au.ase_result(
        (_au._ENERGY, "energy energy_per_cell"),
        (_au._RECIPROCAL_LENGTH, "q_cartesian"),
    )
    def get_spin_spiral(
        self, atoms=None, q=None, factors=None, cone_angle=None, projected=True
    ):
        """E(q_s) of a COMMENSURATE lab-frame spin spiral (design §9.3 (the commensurate lab-frame spin spiral)),
        Hartree, on the Born-von-Karman torus ``factors`` builds from the
        PRIMITIVE cell of ``atoms`` (3D bulk). ``q`` is the wavevector as
        fractions of the primitive reciprocal lattice and must be commensurate
        with the torus; ``uhf`` is the primitive cell's unpaired count.
        ``cone_angle`` in radians (default pi/2, planar). See
        ``gxtb_native.spin_spiral``. [experimental].
        """
        if q is None or factors is None:
            raise ValueError("get_spin_spiral needs q=(f1, f2, f3) and factors=(n1, n2, n3)")
        numbers, positions, cell = self._periodic_arrays(atoms, "get_spin_spiral")
        extra: dict[str, bool | float] = {"projected": bool(projected)}
        if cone_angle is not None:
            extra["cone_angle"] = float(cone_angle)
        return self._record(gxtb_native.spin_spiral(
            numbers,
            positions,
            cell,
            q,
            factors,
            charge=self.charge,
            uhf=self.uhf,
            params=self.params,
            **extra,
            **self._scf_conditions(periodic=True, derived="get_spin_spiral"),
        ))

    @_au.ase_result(
        (_au._ENERGY, "d_first_order first_order_plus first_order_minus symmetric_first_order reference_odd_part reference_energy_plus reference_energy_minus d_self_consistent self_consistent_energy_plus self_consistent_energy_minus"),
    )
    def get_dmi(
        self, atoms=None, q=None, factors=None, cone_angle=None, zeta=None,
        provenance=None, model=None,
    ):
        """The Dzyaloshinskii-Moriya energy (the Dzyaloshinskii-Moriya interaction), Hartree per cell:
        the ODD-in-q_s part of the spin-orbit energy of the spiral
        ``get_spin_spiral`` describes, first order (``d_first_order``, exactly
        linear in zeta -- the deliverable) and self-consistently
        (``d_self_consistent``, with ``self_consistent_in_sector``). ``zeta`` /
        ``provenance`` / ``model`` as in ``get_spin_orbit``. See
        ``gxtb_native.dmi``. [experimental].
        """
        if q is None or factors is None:
            raise ValueError("get_dmi needs q=(f1, f2, f3) and factors=(n1, n2, n3)")
        numbers, positions, cell = self._periodic_arrays(atoms, "get_dmi")
        extra: dict[str, dict[tuple[int, int], float] | str | float] = {}
        if cone_angle is not None:
            extra["cone_angle"] = float(cone_angle)
        if zeta is not None:
            extra["zeta"] = {
                (int(z), int(l)): float(value) for (z, l), value in dict(zeta).items()
            }
        if provenance is not None:
            extra["provenance"] = str(provenance)
        if model is not None:
            extra["model"] = str(model)
        return self._record(gxtb_native.dmi(
            numbers,
            positions,
            cell,
            q,
            factors,
            charge=self.charge,
            uhf=self.uhf,
            params=self.params,
            **extra,
            **self._scf_conditions(periodic=True, derived="get_dmi"),
        ))

    @_au.ase_result(
        (_au._ENERGY, "band_energy_reference band_energy force_theorem_shift force_theorem_anisotropy self_consistent_energy self_consistent_shift self_consistent_anisotropy reference_energy reference_band_spread"),
    )
    def get_magnetic_anisotropy(
        self, atoms=None, axes=None, zeta=None, provenance=None, model=None
    ):
        """The magnetic anisotropy energy under H_SO (magnetic anisotropy), Hartree,
        relative to the FIRST axis: the unconstrained self-consistent spinor
        SCF (``self_consistent_anisotropy``, the deliverable where
        ``moment_deviation`` is small) beside the force theorem
        (``force_theorem_anisotropy``, the non-self-consistent second order;
        on NH a third of the self-consistent value). ``axes`` is a
        list of directions; ``zeta`` / ``provenance`` / ``model`` as in
        ``get_spin_orbit``. Molecular. See
        ``gxtb_native.magnetic_anisotropy``. [experimental].
        """
        if axes is None:
            raise ValueError("get_magnetic_anisotropy needs axes=[(x, y, z), ...]")
        numbers, positions = self._molecular_arrays(atoms, "get_magnetic_anisotropy")
        extra: dict[str, dict[tuple[int, int], float] | str] = {}
        if zeta is not None:
            extra["zeta"] = {
                (int(z), int(l)): float(value) for (z, l), value in dict(zeta).items()
            }
        if provenance is not None:
            extra["provenance"] = str(provenance)
        if model is not None:
            extra["model"] = str(model)
        return self._record(gxtb_native.magnetic_anisotropy(
            numbers,
            positions,
            axes,
            charge=self.charge,
            uhf=self.uhf,
            params=self.params,
            efield=self.efield,
            **extra,
            **self._scf_conditions(derived="get_magnetic_anisotropy", allow_field=True),
        ))

    @_au.ase_result(
        (_au._ENERGY, "zeeman_gap"),
    )
    def get_magnon(
        self, atoms=None, zeeman_gap=0.0, *, polish_max_cycles=None, response_max_iterations=None
    ):
        """Transverse (spin-flip) magnon susceptibility chi+-(q = 0), a.u.

        design §9.3 magnon DFPT (the molecular magnon steps): the shell x shell response of
        ``m+`` to a transverse shell field, solved DEFLATED against the
        Goldstone mode (the divergent uniform rotation is named in
        'goldstone_note', never regularized). Closed shell (the triplet
        response) or ``uhf>=1``; molecular only (a cell raises
        ``NotImplementedError`` naming the commensurate lab-frame spin spiral). The Goldstone,
        Hermiticity and sum-rule residuals are measured. The reference polish
        and transverse response report their convergence separately. See
        ``gxtb_native.magnon``. [experimental].
        """
        numbers, positions = self._molecular_arrays(atoms, "get_magnon")
        return self._record(gxtb_native.magnon(
            numbers,
            positions,
            charge=self.charge,
            uhf=self.uhf,
            params=self.params,
            zeeman_gap=zeeman_gap,
            polish_max_cycles=polish_max_cycles,
            response_max_iterations=response_max_iterations,
            efield=self.efield,
            **self._scf_conditions(derived="get_magnon", allow_field=True),
        ))

    @_au.ase_result(
        (
            _au._ENERGY,
            "eigenvalue energy_before energy_after lowest resolution "
            "rotation_residual orbital_energies",
        ),
    )
    def get_stability(
        self,
        atoms=None,
        follow_unstable=False,
        max_descents=None,
        step_angle=None,
        tolerance=None,
        follow_external=False,
    ):
        """Wavefunction stability eigenvalues per channel (design §17 STAB).

        Report-only by default: ``stable``, per-channel ``lowest``
        eigenvalues with ``verdict`` (stable/unstable/indefinite), dominant
        excitations and the design §2.2 report. ``follow_unstable=True``
        descends unstable internal channels into their basins (rotated guess
        + re-converged SCF, energy drop enforced) and reports the
        ``descents`` trajectory (``step_angle`` in radians, ``tolerance`` in
        hartree). ``follow_external=True`` does the same and
        then follows the lowest external instability into the complex
        noncollinear spinor SCF, reported as ``generalized``. Molecular or 3D-bulk cells (Gamma-point
        analysis); a slab/chain mask is refused rather than treated as
        its padded bulk. See ``gxtb_native.stability``.

        The descent is REPORTED here, not applied to anything else: for the
        energy, forces, charges and dipole of the stabilized reference use
        ``GxTB(stabilize=True)``; for every property on it, the CLI's
        ``--stab-follow``.
        """
        resolved = self._resolve_atoms(atoms)
        if resolved.pbc.any():
            numbers, positions, cell = self._periodic_arrays(atoms, "get_stability")
        else:
            numbers, positions = self._molecular_arrays(atoms, "get_stability")
            cell = None
        return self._record(gxtb_native.stability(
            numbers,
            positions,
            charge=self.charge,
            uhf=self.uhf,
            params=self.params,
            cell=cell,
            kpoints=None if cell is None else self._kpoints_argument(),
            follow_unstable=bool(follow_unstable),
            max_descents=max_descents,
            step_angle=None if step_angle is None else float(step_angle),
            tolerance=None if tolerance is None else float(tolerance),
            follow_external=bool(follow_external),
            efield=self.efield,
            **self._scf_conditions(derived="get_stability", allow_nn=True, allow_field=True),
        ))

    @_au.ase_result(
        (_au._ENERGY, "omega"),
    )
    def get_mcd(self, atoms=None, n_states=5, method=None):
        """Isotropic Faraday coefficients of spin-conserving TD.

        Returns complete excited bands through root ``n_states``. Band
        energies are in hartree and the field unit is the Gaussian atomic
        unit. Set ``method="rpa"`` for the full orbital response. A bulk
        crystal gives the vertical excitations per primitive cell on the
        calculator's ``kpts``.
        """
        if self.roks or self.excited_state is not None:
            raise NotImplementedError("MCD needs a restricted or collinear ground-state reference")
        numbers, positions, conditions = self._molecular_or_crystal(atoms, "get_mcd", allow_nn=True)
        if self.td_tolerance is not None:
            conditions["tolerance"] = self.td_tolerance
        result = gxtb_native.mcd(
            numbers,
            positions,
            n_states=n_states,
            charge=self.charge,
            uhf=self.uhf,
            params=self.params,
            method=method,
            unrestricted=self.unrestricted,
            **conditions,
        )
        self._record(result)
        return result

    @_au.ase_result(
        (_au._ENERGY, "fermi_level signed_indirect_gap band_gap scf_band_energies energies"),
        (_au._RECIPROCAL_LENGTH, "distances kpoints_cartesian"),
        indexed_energies=("valence_band_maximum", "conduction_band_minimum", "direct_band_gap"),
    )
    def get_bands(self, path, atoms=None, kpts=None, points_per_segment=None, save=None):
        """Band structure (Hartree) along a k path, from a k-point SCF.

        ``path`` is a spec such as ``"G:0.5,0,0"``; ``G``/``GAMMA`` is the one
        label resolved for you, because every other conventional name (X, L, M)
        has coordinates that depend on the Bravais lattice and cell setting.
        The default path has 41 points per segment, including its endpoints;
        adjacent segments share one vertex. The electronic resolution is set by the k grid. A NEGATIVE
        ``result["band_gap"]`` means bands cross E_F on this sampling and is
        reported rather than clamped. An open shell reports the alpha channel
        and holds the beta channel, with the same keys, under
        ``result["beta"]`` (None for a closed shell). Periodic only.
        """
        numbers, positions, cell = self._periodic_arrays(atoms, "get_bands")
        grid = self.kpts if kpts is None else kpts
        if grid is None:
            raise ValueError(
                "get_bands needs a k-point grid: construct GxTB(kpts=(n1, n2, n3)) "
                "or pass kpts=. At Gamma alone there is one k point, so there is "
                "no dispersion to plot"
            )
        return self._record(gxtb_native.bands(
            numbers,
            positions,
            cell,
            path,
            kpoints=kpoint_mesh(grid),
            points_per_segment=points_per_segment,
            save=save,
            charge=self.charge,
            uhf=self.uhf,
            params=self.params,
            **self._scf_conditions(periodic=True),
        ))

    @_au.ase_result(
        (_au._ENERGY, "fermi_level signed_indirect_gap band_gap scf_band_energies energies"),
        (_au._DOS, "values"),
        indexed_energies=("valence_band_maximum", "conduction_band_minimum", "direct_band_gap"),
    )
    def get_dos(self, atoms=None, kpts=None, broadening_ev=0.1, points=2001, save=None):
        """Density of states (states/eV per primitive cell) over the SCF k grid.

        Broadened from the SCF k points ONLY, so a ``broadening_ev`` below the
        level spacing resolves the SAMPLED LEVELS, not the true band structure.
        An open shell reports the alpha channel and holds the beta channel under
        ``result["beta"]`` (None for a closed shell). Periodic only.
        """
        numbers, positions, cell = self._periodic_arrays(atoms, "get_dos")
        grid = self.kpts if kpts is None else kpts
        if grid is None:
            raise ValueError(
                "get_dos needs a k-point grid: construct GxTB(kpts=(n1, n2, n3)) or "
                "pass kpts=. At Gamma alone there is one k point, so there is no "
                "Brillouin zone to integrate"
            )
        return self._record(gxtb_native.dos(
            numbers,
            positions,
            cell,
            kpoints=kpoint_mesh(grid),
            broadening_ev=float(broadening_ev),
            points=int(points),
            save=save,
            charge=self.charge,
            uhf=self.uhf,
            params=self.params,
            **self._scf_conditions(periodic=True),
        ))

    def write_molden(self, path, atoms=None):
        """Write a Molden wavefunction file and return the path written.

        Runs one SCF and exports the orbital REPORT built at that run's own
        electronic temperature and SCF density tolerance -- at a finite
        ``etemp`` the occupations are the run's Fermi filling, not an aufbau
        column, and the writer REFUSES a column that does not reproduce the
        SCF density. Molecular only: the format has no periodic Bloch
        wavefunction section this writer supports.
        """
        numbers, positions = self._molecular_arrays(atoms, "write_molden")
        return gxtb_native.write_molden(
            numbers,
            positions,
            str(path),
            charge=self.charge,
            uhf=self.uhf,
            params=self.params,
            efield=self.efield,
            **self._scf_conditions(derived="write_molden", allow_field=True),
        )

    @_au.ase_result(
        (_au._VOLUME, "polarizability isotropic"),
    )
    def get_response_derivatives(self, atoms=None, save_prefix=None):
        """Raw response derivatives U^F, dP/dF and (when available) dP/dR.

        ATOMIC UNITS, AO basis. ``result["dp_dr"]`` is None -- WITHHELD, with
        the reason in ``result["messages"]`` -- for open shells. Molecular only.
        """
        numbers, positions = self._molecular_arrays(atoms, "get_response_derivatives")
        return self._record(gxtb_native.response_derivatives(
            numbers,
            positions,
            charge=self.charge,
            uhf=self.uhf,
            params=self.params,
            save_prefix=None if save_prefix is None else str(save_prefix),
            efield=self.efield,
            **self._scf_conditions(derived="get_response_derivatives", allow_nn=True, allow_field=True),
        ))

    @_au.ase_result(
        (_au._ENERGY, "energy free_energy entropy_term chemical_potential fermi_level electronic_kt"),
        (_au._GRADIENT, "gradient forces"),
    )
    def get_divide_conquer(
        self,
        atoms=None,
        preset=None,
        central_angstrom=None,
        buffer_angstrom=None,
        smooth=None,
    ):
        """DC-g-xTB (divide-and-conquer SCF), EXPERIMENTAL. Molecular only.

        ``result["free_energy"]`` (Hartree) is THE DC energy: A = E - T*S_el is
        the quantity the method is stationary in. READ ``result["warnings"]``:
        smooth partitioning carries an over-binding bias that does NOT cancel
        between a complex and its fragments, and the DC gradient is approximate
        because the Yang-Lee DC energy is not variational.
        """
        numbers, positions = self._molecular_arrays(atoms, "get_divide_conquer")
        return self._record(gxtb_native.divide_conquer(
            numbers,
            positions,
            charge=self.charge,
            uhf=self.uhf,
            params=self.params,
            preset=preset,
            central_angstrom=central_angstrom,
            buffer_angstrom=buffer_angstrom,
            smooth=smooth,
            efield=self.efield,
            **self._scf_conditions(derived="get_divide_conquer", allow_field=True),
        ))

    # -----------------------------------------------------------------
    # the design notes 11c surface wiring,: The piezoelectric response piezoelectricity, the
    # design section 9 collinear spin response, alpha(omega) and the orbital
    # JSON export. All four are ``get_*`` / verb methods rather than ASE
    # properties: none of the four has a standard name in
    # ``ase.calculators.calculator.all_properties`` (checked in
    # test_ase_wiring.py, not assumed), and each returns a dict whose
    # determination masks, sum-rule residuals and deferred-channel markers
    # have nowhere to live in a bare array.
    # -----------------------------------------------------------------

    def get_spin_susceptibility(
        self,
        atoms=None,
        response_max_iterations=None,
        response_tolerance=None,
        response_accept_residual=None,
        response_divergence_factor=None,
        response_min_denominator=None,
        response_preconditioner_floor=None,
    ):
        """Local spin susceptibility chi(A,A') = dm_A/dh_A', ATOMIC UNITS.

        ``result["chi"]`` is (nshell, nshell) and ``result["chi_atoms"]`` its
        atom-resolved contraction (nat, nat); ``result["shell_atoms"]`` is the
        shell->atom map. ``result["reference"]`` is 'rhf-triplet' (a closed
        shell has a degenerate triplet, so ONE s_z solve supplies the whole
        response) or 'uhf' (the alpha and beta channels are solved
        independently).

        Two identities are MEASURED, never imposed:
        ``result["sum_rule_residual"]`` = max_A |sum_A' chi(A,A')|, which is
        exactly zero in exact arithmetic because summing the local spin fields
        rebuilds the uniform one, and ``result["symmetry_residual"]``, the
        Maxwell relation of a mixed second derivative built asymmetrically.
        Read both against ``result["max_abs"]``, the scale of chi. The diagonal
        is NEGATIVE.

        NOT converted to eV: a susceptibility per unit spin field has no
        eV/Angstrom form, and rescaling half a result dict would be worse than
        one documented convention. Molecular only, kT = 0.
        """
        numbers, positions = self._molecular_arrays(atoms, "get_spin_susceptibility")
        return self._record(gxtb_native.spin_susceptibility(
            numbers,
            positions,
            charge=self.charge,
            uhf=self.uhf,
            params=self.params,
            efield=self.efield,
            **self._response_conditions(
                response_max_iterations=response_max_iterations,
                response_tolerance=response_tolerance,
                response_accept_residual=response_accept_residual,
                response_divergence_factor=response_divergence_factor,
                response_min_denominator=response_min_denominator,
                response_preconditioner_floor=response_preconditioner_floor,
            ),
            **self._scf_conditions(derived="get_spin_susceptibility", allow_nn=True, allow_field=True),
        ))

    @_au.ase_result(
        (_au._ENERGY, "kt delta_mu"),
    )
    def get_pauli_susceptibility(
        self,
        atoms=None,
        response_max_iterations=None,
        response_tolerance=None,
        response_accept_residual=None,
        response_divergence_factor=None,
        response_min_denominator=None,
        response_preconditioner_floor=None,
    ):
        """Uniform (Pauli) spin susceptibility chi = dM/dh, ATOMIC UNITS.

        One number, in electrons per hartree -- NOT the atom-resolved
        chi(A,A') of ``get_spin_susceptibility``. The two differ by the
        particle constraint rather than by resolution. Holding N_alpha and
        N_beta separately, which is what the unrestricted SCF converges under,
        lets the two Fermi levels absorb the Zeeman shift completely and chi
        is then exactly zero; the Pauli question holds only the TOTAL N with
        one shared level, so electrons flow between the channels.

        ``result["independent_particle"]`` is the same solve with the coupled
        kernel switched off. That is a KNOWN-WRONG value for an interacting
        system and is returned anyway, so the kernel's share is a measurement
        rather than a claim. ``result["delta_mu"]`` is returned for the same
        reason: it vanishes by the alpha/beta antisymmetry of the
        perturbation on a restricted reference, and returning it is what makes
        that an observation instead of an assumption.

        Needs a RESTRICTED reference: an unrestricted one is refused, because
        it is not stationary in the magnetization. Needs a finite electronic
        temperature to be non-zero -- set ``etemp`` on the calculator. At
        etemp = 0 there are no diagonal unknowns and chi is exactly 0.0,
        reported with ``result["diagonal_unknowns"] == 0`` rather than as a
        failure: the uniform Zeeman operator has no occupied-virtual block,
        and integer occupations do not respond.

        NOT converted to eV, for the same reason as
        ``get_spin_susceptibility``. Molecular here; the Rust entry point also
        admits a Gamma cell.
        """
        numbers, positions = self._molecular_arrays(atoms, "get_pauli_susceptibility")
        return self._record(gxtb_native.pauli_susceptibility(
            numbers,
            positions,
            charge=self.charge,
            uhf=self.uhf,
            params=self.params,
            efield=self.efield,
            **self._response_conditions(
                response_max_iterations=response_max_iterations,
                response_tolerance=response_tolerance,
                response_accept_residual=response_accept_residual,
                response_divergence_factor=response_divergence_factor,
                response_min_denominator=response_min_denominator,
                response_preconditioner_floor=response_preconditioner_floor,
            ),
            **self._scf_conditions(derived="get_pauli_susceptibility", allow_nn=True, allow_field=True),
        ))

    def get_fermi_contact_couplings(
        self,
        atoms=None,
        response_max_iterations=None,
        response_tolerance=None,
        response_accept_residual=None,
        response_divergence_factor=None,
        response_min_denominator=None,
        response_preconditioner_floor=None,
    ):
        """The FERMI-CONTACT CHANNEL of the nuclear spin-spin coupling.

        **NOT J.** K^FC is one of four channels; SD, PSO and DSO are typed as
        DEFERRED, so every pair has ``is_complete`` False and ``j_hz`` None.
        The honest partial number is ``fc_j_hz`` -- the Fermi-contact channel
        ALONE in Hz -- which is None unless both nuclei have a tabulated
        magnetic isotope. ``fc`` is the reduced coupling K^FC in atomic units.

        ``result["fermi_contact_symmetry_residual"]`` is the Maxwell residual
        over the pairs present in both orders, asserted rather than imposed
        because the matrix is built asymmetrically, and is None rather than 0.0
        when nothing was comparable; read it against
        ``result["fermi_contact_scale"]``. Molecular only, kT = 0.
        """
        numbers, positions = self._molecular_arrays(
            atoms, "get_fermi_contact_couplings"
        )
        return self._record(gxtb_native.fermi_contact_couplings(
            numbers,
            positions,
            charge=self.charge,
            uhf=self.uhf,
            params=self.params,
            efield=self.efield,
            **self._response_conditions(
                response_max_iterations=response_max_iterations,
                response_tolerance=response_tolerance,
                response_accept_residual=response_accept_residual,
                response_divergence_factor=response_divergence_factor,
                response_min_denominator=response_min_denominator,
                response_preconditioner_floor=response_preconditioner_floor,
            ),
            **self._scf_conditions(derived="get_fermi_contact_couplings", allow_nn=True, allow_field=True),
        ))

    def get_spin_spin_couplings(
        self,
        atoms=None,
        response_max_iterations=None,
        response_tolerance=None,
        response_accept_residual=None,
        response_divergence_factor=None,
        response_min_denominator=None,
        response_preconditioner_floor=None,
    ):
        """The FULL nuclear spin-spin coupling J (design §9.2 (nuclear-moment perturbations and J coupling)).

        The FOUR CHANNELS ARE REPORTED SEPARATELY as well as summed, per
        ordered distinct pair: ``fc``, ``sd``, ``pso``, ``dso`` (isotropic
        reduced couplings, a.u.), ``k_total``, and ``j_hz`` in HERTZ (None
        without a tabulated isotope). ``k_tensors_au`` carries the per-channel
        3x3 tensors including ``fc_sd_cross``, which can contribute to the
        isotropic UHF result. ``j_tensor_hz`` and ``j_anisotropy_hz`` are the tensor and its
        anisotropy in hertz. ``dso_grid`` reports the DSO quadrature's
        convergence. Supports restricted and collinear UHF molecules at zero
        electronic temperature. UHF fixes the total spin direction along
        Cartesian z.

        [experimental]. ``warnings`` always carries a ``MODEL [j fc]`` line:
        the minimal q-vSZP valence basis has no core s shell and no nuclear
        cusp, so the Fermi-contact density is a model surrogate for
        |psi(0)|^2. The operator normalization itself is arbitrated against a
        Richardson-ladder finite-FC-field oracle, so that caveat is about the
        MODEL and not about the implementation.
        """
        numbers, positions = self._molecular_arrays(atoms, "get_spin_spin_couplings")
        return self._record(gxtb_native.spin_spin_couplings(
            numbers,
            positions,
            charge=self.charge,
            uhf=self.uhf,
            params=self.params,
            efield=self.efield,
            **self._response_conditions(
                response_max_iterations=response_max_iterations,
                response_tolerance=response_tolerance,
                response_accept_residual=response_accept_residual,
                response_divergence_factor=response_divergence_factor,
                response_min_denominator=response_min_denominator,
                response_preconditioner_floor=response_preconditioner_floor,
            ),
            **self._scf_conditions(derived="get_spin_spin_couplings", allow_nn=True, allow_field=True),
        ))

    def get_nmr_spectrum(self, atoms=None, fwhm_ppm=0.01, references=None,
                         element=None, start=None, stop=None, points=None,
                         **response_conditions):
        """NMR Lorentzians with FWHM in ppm and a width-resolving grid.

        ``element`` and ``references`` use atomic numbers. Uses one shielding
        calculation and preserves its report. Supply a reference for every
        selected element to obtain shifts; otherwise the axis is shielding.
        """
        sticks = self.get_nmr_shieldings(atoms=atoms, **response_conditions)
        return self._record(gxtb_native.nmr_spectrum(sticks, fwhm_ppm=fwhm_ppm,
            references=references, element=element, start=start, stop=stop, points=points))

    @_au.ase_result(
        (_au._LENGTH, "gauge_origin"),
    )
    def get_nmr_shieldings(
        self,
        atoms=None,
        tmag=True,
        response_max_iterations=None,
        response_tolerance=None,
        response_accept_residual=None,
        response_divergence_factor=None,
        response_min_denominator=None,
        response_preconditioner_floor=None,
    ):
        """Orbital NMR shielding tensors sigma (ppm) per nucleus.

        The 2n+1 on the field response of ``get_magnetizability()``'s
        Hamiltonian (pair-midpoint London phase plus the declared ``T^mag``
        extension), for restricted or collinear UHF molecules at zero
        electronic temperature. The UHF result is orbital shielding at fixed
        spin populations. A bulk crystal gives the nuclei of one primitive
        cell on the calculator's ``kpts``. [experimental]: gated by
        identities, no core shells.
        """
        feature = "get_nmr_shieldings"
        numbers, positions, conditions = self._molecular_or_crystal(
            atoms, feature, allow_nn=True
        )
        if conditions.pop("efield", None) is not None:
            raise ValueError(f"{feature} needs a reference without an electric field")
        return self._record(gxtb_native.nmr_shieldings(
            numbers,
            positions,
            charge=self.charge,
            uhf=self.uhf,
            params=self.params,
            tmag=tmag,
            **self._response_conditions(
                response_max_iterations=response_max_iterations,
                response_tolerance=response_tolerance,
                response_accept_residual=response_accept_residual,
                response_divergence_factor=response_divergence_factor,
                response_min_denominator=response_min_denominator,
                response_preconditioner_floor=response_preconditioner_floor,
            ),
            **conditions,
        ))

    @_au.ase_result(
        (_au._ENERGY, "omegas width poles"),
        (_au._VOLUME, "tensor tensor_imaginary static_polarizability"),
        (_au._AREA, "cross_section"),
    )
    def get_lanczos_spectrum(
        self, energies, width=0.27, atoms=None, vectors=None, tolerance=None,
        time_odd_exchange=False,
    ):
        """Coupled dipole response at the photon ``energies`` with the half
        width ``width``, both in eV, from one Lanczos space.

        One run serves a broad spectrum: no sum over unoccupied states and no
        solve per frequency. Keys: 'omegas' and 'width' (eV), 'tensor' and
        'tensor_imaginary' (n, 3, 3, polarizability volumes in angstrom^3),
        'cross_section' (n, the orientational average in angstrom^2),
        'residuals' (n, relative), 'poles' (eV) and 'weights' (atomic units),
        'static_polarizability', 'oscillator_strength_sum' (of this basis),
        'vectors', 'dimension', 'converged', 'max_residual' and 'warnings'.
        Molecules only.
        """
        numbers, positions = self._molecular_arrays(atoms, "get_lanczos_spectrum")
        extra = {}
        if vectors is not None:
            extra["vectors"] = int(vectors)
        if tolerance is not None:
            extra["tolerance"] = float(tolerance)
        return self._record(gxtb_native.lanczos_spectrum(
            numbers,
            positions,
            [float(energy) / Hartree for energy in energies],
            width=float(width) / Hartree,
            time_odd_exchange=bool(time_odd_exchange),
            charge=self.charge,
            uhf=self.uhf,
            params=self.params,
            efield=self.efield,
            **extra,
            **self._scf_conditions(derived="get_lanczos_spectrum", allow_nn=True, allow_field=True),
        ))

    @_au.ase_result(
        (_au._AREA, "metric covariant spread k_metric k_curvature"),
        (_au._ENERGY, "k_gap direct_gap omegas width"),
        (_au._VOLUME, "volume"),
    )
    def get_quantum_metric(self, replication=None, energies=(), width=0.27, atoms=None):
        """Quantum metric of the occupied bands of an insulator.

        ``replication`` is the k grid (default ``dfpt_replication``, then
        ``kpts``). Keys: 'metric' (3, 3, summed over the electrons of the
        cell), 'covariant' (without the atomic dipoles), 'spread' (per
        electron) in angstrom^2; 'conductivity_moment', the integral of
        Re sigma(w)/w that the metric fixes, and 'conductivity' (n, 3, 3) of
        independent particles at the photon ``energies`` with the half width
        ``width`` (eV), both in atomic units; 'k_points', 'k_metric',
        'k_curvature', 'k_gap'; 'electrons', 'volume', 'direct_gap',
        'messages' and 'warnings'. Bulk cells only.
        """
        numbers, positions, cell = self._periodic_arrays(atoms, "get_quantum_metric")
        grid = self._grid_for("get_quantum_metric", replication, self.dfpt_replication)
        return self._record(gxtb_native.quantum_metric(
            numbers,
            positions,
            cell,
            [int(n) for n in grid],
            omegas=[float(energy) / Hartree for energy in energies],
            width=float(width) / Hartree,
            charge=self.charge,
            uhf=self.uhf,
            params=self.params,
            **self._scf_conditions(periodic=True, allow_nn=True),
        ))

    @_au.ase_result(
        (_au._ENERGY, "omega damping lowest_excitation"),
        (_au._VOLUME, "tensor isotropic tensor_imaginary"),
    )
    def get_dynamic_polarizability(
        self, atoms=None, omegas=(0.0,), near_resonance_window=None, damping=None,
        time_odd_exchange=False,
    ):
        """Frequency-dependent polarizability alpha(omega), ATOMIC UNITS
        (Bohr**3). Returns a LIST of dicts, one per frequency.

        ``omegas`` are nonnegative frequencies in Hartree. The ASE
        ``polarizability`` property uses Å³. This method and
        ``get_polarizability()`` both use bohr³.

        Without damping, ``omegas=[0.0]`` gives the same isothermal derivative
        as ``get_polarizability()``. Positive frequencies retain the converged
        occupations and require separation from the lowest pole by
        ``near_resonance_window`` (default 0.01 Eh).
        Supply a positive ``damping`` in Hartree for the retarded response
        and its ``tensor_imaginary`` in bohr³. The reported ``regime``
        distinguishes both treatments at zero real frequency.
        Post-SCF CPCM-X includes the restoring free energy at every frequency
        and width for real collinear references.

        ``time_odd_exchange=True`` includes the time-odd exchange kernel
        (A-B) = Delta + K^-; the lowest paired root moves down, so the
        resonance window narrows. Off by default.

        MOLECULAR ONLY (the position-operator RHS has no periodic branch).
        """
        numbers, positions = self._molecular_arrays(
            atoms, "get_dynamic_polarizability"
        )
        extra = (
            {}
            if near_resonance_window is None
            else {"near_resonance_window": float(near_resonance_window)}
        )
        if damping is not None:
            extra["damping"] = float(damping)
        if time_odd_exchange:
            extra["time_odd_exchange"] = True
        results = gxtb_native.dynamic_polarizability(
            numbers,
            positions,
            [float(omega) for omega in omegas],
            charge=self.charge,
            uhf=self.uhf,
            params=self.params,
            efield=self.efield,
            **extra,
            **self._response_conditions(),
            **self._scf_conditions(derived="get_dynamic_polarizability", allow_nn=True, allow_field=True),
        )
        # One report per frequency: a solve that stalled at one omega must not
        # be hidden by a clean one at another, so every entry goes through
        # `_record` and `calc.converged` is the AND over all of them.
        return [self._record(entry) for entry in results]

    def save_orbitals(self, path, atoms=None):
        """Write the temperature-aware ORBITAL REPORT as JSON and return the
        path -- the CLI's ``--orbitals-save``, through the SAME library writer.

        This is NOT ``json.dump(get_orbitals())``. The file additionally
        carries the per-channel FERMI LEVEL, the kt the occupations were filled
        at, the frontier indices and the MEASURED deviation between the
        report's density and the SCF's -- and the writer REFUSES to create the
        file when that deviation exceeds the run's tolerance, because a
        mismatched occupation column drawn by a viewer is worse than no file.

        Energies inside the file are HARTREE (it is the library artefact, byte
        for byte what the CLI writes), not the eV that ``get_orbitals()``
        returns. Molecular only, for the same reason ``get_orbitals()`` is.
        """
        numbers, positions = self._molecular_arrays(atoms, "save_orbitals")
        return gxtb_native.save_orbitals(
            numbers,
            positions,
            str(path),
            charge=self.charge,
            uhf=self.uhf,
            params=self.params,
            efield=self.efield,
            **self._scf_conditions(derived="save_orbitals", allow_nn=True, allow_field=True),
        )

    # -----------------------------------------------------------------
    # the design notes 11c surface wiring,: periodic DC at Gamma, the DC
    # stress, and the three MOLECULAR ANALYTIC response tensors.
    #
    # All five are ``get_*`` methods rather than ASE properties, and the
    # diagnostics stay on ``calc.warnings`` / ``calc.converged`` (through
    # ``_record``) rather than in ``calc.results``: ``results`` is ASE's
    # namespace with a closed vocabulary, and a foreign key there makes
    # ``SinglePointCalculator(atoms, **calc.results)`` raise -- the
    # regression.
    #
    # ``get_dc_stress`` is DELIBERATELY not the ``stress`` property. That
    # name is the PRODUCTION periodic stress, which every ASE cell
    # relaxation calls; the DC stress is an EXPERIMENTAL tensor carrying a
    # Yang-Lee residual, and silently substituting it would change what
    # ``atoms.get_stress()`` means.
    #
    # ``get_analytic_cubic_force_constants`` / ``..._quartic_...`` carry
    # the ``analytic_`` prefix because ``get_cubic_force_constants`` and
    # ``get_quartic_force_constants`` above are the PERIODIC phonon
    # tensors. Same words, different objects.
    # -----------------------------------------------------------------

    def _analytic_response_conditions(self, derived, *, allow_field=False):
        """SCF conditions for the molecular ANALYTIC response tensors.

        These routes are the density-Jet frozen functional, which has no
        solvation term and (except for the field slots of the hyper-Raman
        engine) no external-field sector on this path. A configured
        ``solvent=`` / ``cpcmx=`` / ``efield=`` is therefore REFUSED loudly
        rather than dropped: a vacuum tensor returned under a solvated
        calculator is a different number under the same name.
        """
        if not allow_field and self.efield is not None:
            raise ValueError(
                f"{derived}: the frozen functional behind this assembly refuses "
                "an external field on the nuclear-slot path; construct the "
                "calculator without efield= for it"
            )
        nuclear = derived in {
            "get_analytic_cubic_force_constants", "get_analytic_cubic_force_constants_along",
            "get_analytic_cubic_force_constants_block", "get_analytic_quartic_force_constants",
            "get_analytic_quartic_force_constants_block", "get_analytic_quartic_force_constants_tensor",
        }
        if not nuclear and (self.solvent is not None or self.solvent_params is not None):
            raise ValueError(
                f"{derived}: the analytic response assembly behind this route "
                "has no solvation term; construct the calculator without "
                "solvent= / solvent_params= for it"
            )
        conditions = dict(self._scf_conditions(derived=derived, allow_nn=True))
        if not nuclear:
            conditions.pop("solvent", None)
            conditions.pop("solvent_params", None)
        return conditions

    @_au.ase_result(
        (_au._ENERGY, "energy free_energy entropy_term fermi_level electronic_kt"),
        (_au._VOLUME, "volume"),
        (_au._GRADIENT, "gradient"),
    )
    def get_periodic_dc(
        self,
        atoms=None,
        preset=None,
        central_angstrom=None,
        buffer_angstrom=None,
        smooth=None,
    ):
        """DC-g-xTB on a periodic CELL at Gamma (the divide-and-conquer track). EXPERIMENTAL.

        The periodic sibling of ``get_divide_conquer()`` -- a separate method,
        not a keyword, because they are separate library entry points: the
        partition here is built on the TORUS (minimum-image distances) and the
        local eigenproblems see the folded Gamma Fock. ``kpts=`` is not used;
        an explicit k-point grid is refused by the library toward the
        Born-von-Karman supercell at Gamma (the two are the same calculation by
        the folding identity), so pass the supercell as the ``Atoms``.

        ``result["free_energy"]`` (Hartree) is THE DC energy: A = E - T*S_el is
        the quantity the method is stationary in. READ ``calc.warnings``:
        smooth partitioning carries an over-binding bias that does NOT cancel
        between a complex and its fragments, and the DC gradient is approximate
        because the Yang-Lee DC energy is not variational.

        ATOMIC UNITS (this is the library artefact, not an ASE property).
        The stress of this run is ``get_dc_stress()``. Periodic 3D bulk only.
        """
        numbers, positions, cell = self._periodic_arrays(atoms, "get_periodic_dc")
        return self._record(gxtb_native.periodic_dc(
            numbers,
            positions,
            cell,
            kpoints=self._kpoints_argument(),
            charge=self.charge,
            uhf=self.uhf,
            params=self.params,
            preset=preset,
            central_angstrom=central_angstrom,
            buffer_angstrom=buffer_angstrom,
            smooth=smooth,
            **self._scf_conditions(periodic=True),
        ))

    @_au.ase_result(
        (_au._ENERGY, "free_energy energy electronic_kt"),
        (_au._STRESS, "stress pressure"),
        (_au._VOLUME, "volume"),
    )
    def get_dc_stress(
        self,
        atoms=None,
        strain_step=None,
        preset=None,
        central_angstrom=None,
        buffer_angstrom=None,
        smooth=None,
    ):
        """Stress tensor of a periodic DC run, in Eh/bohr**3. EXPERIMENTAL.

        NOT the ``stress`` ASE property: that is the PRODUCTION periodic
        tensor, which cell relaxation and ``atoms.get_stress()`` use. This one
        is the production strain path with the DC solver installed -- EXACT in
        the single-subsystem limit, and carrying the same Yang-Lee residual the
        DC gradient does on a real partition. ``calc.warnings`` says which case
        the run was, and the residual is NOT gated.

        The DC run happens inside this call rather than being reused from
        ``get_periodic_dc()``: the stress needs that run's own partition and
        resolved electronic temperature.

        ATOMIC UNITS, so ``result["stress"]`` is Eh/bohr**3 and NOT the
        eV/Angstrom**3 Voigt vector ASE's ``stress`` property returns.
        Periodic 3D bulk only.
        """
        numbers, positions, cell = self._periodic_arrays(atoms, "get_dc_stress")
        extra = {} if strain_step is None else {"strain_step": float(strain_step)}
        return self._record(gxtb_native.dc_stress(
            numbers,
            positions,
            cell,
            kpoints=self._kpoints_argument(),
            charge=self.charge,
            uhf=self.uhf,
            params=self.params,
            preset=preset,
            central_angstrom=central_angstrom,
            buffer_angstrom=buffer_angstrom,
            smooth=smooth,
            **extra,
            **self._scf_conditions(periodic=True),
        ))

    @_au.ase_result(
        (_au._BETA_GRADIENT, "dbeta_dr max_abs"),
    )
    def get_hyper_raman(
        self,
        atoms=None,
        coordinates=None,
        response_max_iterations=None,
        response_tolerance=None,
        response_accept_residual=None,
        response_divergence_factor=None,
        response_min_denominator=None,
        response_preconditioner_floor=None,
        allow_unconverged=False,
    ):
        """Analytic hyper-Raman derivatives dbeta/dR, a.u. per bohr.

        ``result["dbeta_dr"]`` is (n_coordinates, 3, 3, 3): the mixed 2n+2
        engine on ONE nuclear slot and THREE field slots, with no finite
        differences anywhere.

        EXPENSIVE -- all 27 field-index orders are assembled in their own slot
        order, per requested coordinate. ``coordinates=None`` asks for all 3N;
        pass a list of ``3*atom + axis`` integers to restrict it.

        READ ``result["field_permutation_asymmetry"]``. Kleinman symmetry is
        EXACT for the static tensor, so that number is the assembly's own
        residual and not a property of the molecule; the library warns above
        1e-8 relative to the largest element, through ``calc.warnings``.

        ``allow_unconverged=True`` returns the tensor from an unconverged
        response with ``calc.converged`` False instead of refusing. Molecular,
        closed shell.
        """
        numbers, positions = self._molecular_arrays(atoms, "get_hyper_raman")
        extra = {}
        if coordinates is not None:
            extra["coordinates"] = [int(c) for c in coordinates]
        extra.update(
            self._response_conditions(
                response_max_iterations=response_max_iterations,
                response_tolerance=response_tolerance,
                response_accept_residual=response_accept_residual,
                response_divergence_factor=response_divergence_factor,
                response_min_denominator=response_min_denominator,
                response_preconditioner_floor=response_preconditioner_floor,
            )
        )
        return self._record(gxtb_native.hyper_raman(
            numbers,
            positions,
            efield=self.efield,
            charge=self.charge,
            uhf=self.uhf,
            params=self.params,
            allow_unconverged=bool(allow_unconverged),
            **extra,
            # allow_field: the hyper-Raman engine's frozen functional HAS a
            # field sector (the base field is part of it), so a configured
            # efield= is passed on rather than refused.
            **self._analytic_response_conditions(
                "get_hyper_raman", allow_field=True
            ),
        ))

    @_au.ase_result(
        (_au._QUARTIC, "values max_abs"),
    )
    def get_analytic_quartic_force_constants(
        self,
        quadruples,
        atoms=None,
        patterns=None,
        response_max_iterations=None,
        response_tolerance=None,
        response_accept_residual=None,
        response_divergence_factor=None,
        response_min_denominator=None,
        response_preconditioner_floor=None,
        allow_unconverged=False,
    ):
        """Molecular analytic quartic force constants Phi_abcd.

        NOT ``get_quartic_force_constants()``: that one is the PERIODIC tensor
        (second finite differences of the analytic supercell Hessian on a BvK
        torus). This is molecular, fully analytic, and refuses a cell.

        ``quadruples`` is a list of four-element index sequences. With
        ``patterns=None`` they are CARTESIAN coordinates (``3*atom + axis``)
        and ``result["values"]`` is in Eh/bohr**4; with ``patterns`` given -- a
        list of (nat, 3) displacement patterns -- they index that table and the
        values are Eh per unit**4 of the pattern variables (a mass-weighted
        normal mode L/sqrt(m) gives the constant in VPT2's normal-coordinate
        units). ``result["along_patterns"]`` says which.

        EXPENSIVE: 3N first-order legs, one second-order pair solve per
        distinct unordered coordinate pair the request touches, and ~30
        frozen-functional evaluations per quadruple. Ask for what you need.

        Ask for a quadruple twice in two slot orders to check permutation
        symmetry. Self-consistent CPCM-X uses nuclear Taylor polarization,
        including integer-occupied collinear open shells.
        """
        numbers, positions = self._molecular_arrays(
            atoms, "get_analytic_quartic_force_constants"
        )
        extra = {}
        if patterns is not None:
            extra["patterns"] = [
                [[float(x) for x in row] for row in pattern] for pattern in patterns
            ]
        extra.update(
            self._response_conditions(
                response_max_iterations=response_max_iterations,
                response_tolerance=response_tolerance,
                response_accept_residual=response_accept_residual,
                response_divergence_factor=response_divergence_factor,
                response_min_denominator=response_min_denominator,
                response_preconditioner_floor=response_preconditioner_floor,
            )
        )
        return self._record(gxtb_native.analytic_quartic_force_constants(
            numbers,
            positions,
            [[int(index) for index in quadruple] for quadruple in quadruples],
            charge=self.charge,
            uhf=self.uhf,
            params=self.params,
            allow_unconverged=bool(allow_unconverged),
            **extra,
            **self._analytic_response_conditions(
                "get_analytic_quartic_force_constants"
            ),
        ))

    def get_analytic_mixed_derivatives(
        self,
        tuples,
        atoms=None,
        patterns=None,
        response_max_iterations=None,
        response_tolerance=None,
        response_accept_residual=None,
        response_divergence_factor=None,
        response_min_denominator=None,
        response_preconditioner_floor=None,
        allow_unconverged=False,
    ):
        """Mixed analytic third or fourth derivatives over pattern, strain and
        field slots (v0.6.0), on a molecule or a periodic cell (Gamma point).

        ``tuples`` is the text the native ``analytic_mixed_derivatives`` takes:
        tuples separated by ``;``, slots by ``,``; ``c<i>`` a Cartesian
        coordinate, ``p<i>`` a row of ``patterns``, ``e<v>`` an engineering
        Voigt strain (``xx yy zz yz xz xy``), ``f<a>`` a unit field. Three
        slots per tuple give third derivatives, four give fourth.

        ``result["values"]`` stays in ATOMIC units (Eh per bohr for each
        ``c`` slot, per unit strain for each ``e`` slot, per au field for each
        ``f`` slot): the mixed slots have no single ASE unit.
        """
        resolved = self._resolve_atoms(atoms)
        name = "get_analytic_mixed_derivatives"
        # The native engine has no CPCM-X and no NN-xTB keyword: refuse them
        # rather than return plain g-xTB values under the configured label.
        if self.cpcmx is not None:
            raise ValueError(
                f"cpcmx= is not supported by {name}; construct the calculator "
                "without it for this property"
            )
        if self.nn_model is not None:
            raise ValueError(
                f"nn_model= is not supported by {name}; its result would be "
                "that of plain g-xTB"
            )
        extra = {}
        if resolved.pbc.any():
            if self._kpoints_argument() is not None:
                raise ValueError(
                    f"{name}: the mixed analytic engines are Gamma-point only; "
                    "construct the calculator without kpts for it"
                )
            numbers, positions, cell = self._periodic_arrays(resolved, name)
            extra["cell"] = cell
        else:
            numbers, positions = self._molecular_arrays(resolved, name)
        if patterns is not None:
            extra["patterns"] = [
                [[float(x) for x in row] for row in pattern] for pattern in patterns
            ]
        extra.update(
            self._response_conditions(
                response_max_iterations=response_max_iterations,
                response_tolerance=response_tolerance,
                response_accept_residual=response_accept_residual,
                response_divergence_factor=response_divergence_factor,
                response_min_denominator=response_min_denominator,
                response_preconditioner_floor=response_preconditioner_floor,
            )
        )
        return self._record(gxtb_native.analytic_mixed_derivatives(
            numbers,
            positions,
            str(tuples),
            charge=self.charge,
            uhf=self.uhf,
            params=self.params,
            allow_unconverged=bool(allow_unconverged),
            **extra,
            **{
                key: value
                for key, value in self._analytic_response_conditions(name).items()
                if key not in ("cpcmx", "cpcmx_mode", "nn_model")
            },
        ))

    @_au.ase_result(
        (_au._STRESS, "cartesian max_abs permutation_asymmetry translation_residual"),
    )
    def get_analytic_cubic_force_constants(
        self,
        atoms=None,
        permutation_samples=0,
        response_max_iterations=None,
        response_tolerance=None,
        response_accept_residual=None,
        response_divergence_factor=None,
        response_min_denominator=None,
        response_preconditioner_floor=None,
        allow_unconverged=False,
    ):
        """MOLECULAR analytic cubic force constants Phi_abc, Eh/bohr**3 (2n+1).

        NOT ``get_cubic_force_constants()``: that one is the PERIODIC tensor
        (finite differences of the analytic supercell Hessian on a BvK torus).
        This is molecular, fully analytic, and a cell is a typed refusal.

        CLOSED and OPEN shell: the open-shell frozen-kernel engine branch (per-spin legs on the coupled
        UCPHF) is selected inside the library from the converged reference, so
        ``GxTB(uhf=...)`` is the whole interface and ``result["open_shell"]``
        says which branch ran.

        ``result["cartesian"]`` is the full (3N, 3N, 3N) tensor, filled from
        the a <= b <= c evaluations: (3N)**3/6 frozen-functional evaluations
        plus 3N CPHF solves, so it grows fast with the molecule.

        READ THE TWO RESIDUALS FIRST. ``translation_residual`` is the sum rule
        Sum_kappa Phi_{ab,(kappa beta)} = 0 and ``permutation_asymmetry`` the
        disagreement between two slot orders of one triple -- both are
        IDENTITIES of the exact tensor, so they measure the assembly and
        nothing else. ``permutation_samples`` defaults to 0, and the reported
        0.0 then means NOT MEASURED; ``result["permutation_samples"]`` says how
        many triples were sampled. ATOMIC UNITS. Molecular.
        """
        numbers, positions = self._molecular_arrays(
            atoms, "get_analytic_cubic_force_constants"
        )
        extra = {}
        extra.update(
            self._response_conditions(
                response_max_iterations=response_max_iterations,
                response_tolerance=response_tolerance,
                response_accept_residual=response_accept_residual,
                response_divergence_factor=response_divergence_factor,
                response_min_denominator=response_min_denominator,
                response_preconditioner_floor=response_preconditioner_floor,
            )
        )
        return self._record(gxtb_native.analytic_cubic_force_constants(
            numbers,
            positions,
            charge=self.charge,
            uhf=self.uhf,
            params=self.params,
            permutation_samples=int(permutation_samples),
            allow_unconverged=bool(allow_unconverged),
            **extra,
            **self._analytic_response_conditions(
                "get_analytic_cubic_force_constants"
            ),
        ))

    @_au.ase_result(
        (_au._STRESS, "values max_abs permutation_asymmetry"),
    )
    def get_analytic_cubic_force_constants_along(
        self,
        patterns,
        triples,
        atoms=None,
        permutation_samples=0,
        response_max_iterations=None,
        response_tolerance=None,
        response_accept_residual=None,
        response_divergence_factor=None,
        response_min_denominator=None,
        response_preconditioner_floor=None,
        allow_unconverged=False,
    ):
        """MOLECULAR analytic cubic force constants on caller displacement
        patterns (directional 3rd order, Eh per unit**3 of the pattern
        variables): ``patterns`` is a list of (nat, 3) displacement tables,
        ``triples`` names pattern indices. Uses the same analytic methods as
        ``get_analytic_cubic_force_constants``, including spin-coupled nuclear
        Taylor polarization for open-shell self-consistent CPCM-X.
        """
        numbers, positions = self._molecular_arrays(
            atoms, "get_analytic_cubic_force_constants_along"
        )
        extra = {}
        extra.update(
            self._response_conditions(
                response_max_iterations=response_max_iterations,
                response_tolerance=response_tolerance,
                response_accept_residual=response_accept_residual,
                response_divergence_factor=response_divergence_factor,
                response_min_denominator=response_min_denominator,
                response_preconditioner_floor=response_preconditioner_floor,
            )
        )
        return self._record(gxtb_native.analytic_cubic_force_constants_along(
            numbers,
            positions,
            patterns,
            triples,
            charge=self.charge,
            uhf=self.uhf,
            params=self.params,
            permutation_samples=int(permutation_samples),
            allow_unconverged=bool(allow_unconverged),
            **extra,
            **self._analytic_response_conditions(
                "get_analytic_cubic_force_constants_along"
            ),
        ))

    @_au.ase_result(
        (_au._STRESS, "values max_abs permutation_asymmetry"),
    )
    def get_analytic_cubic_force_constants_block(
        self,
        coordinates,
        atoms=None,
        permutation_samples=0,
        response_max_iterations=None,
        response_tolerance=None,
        response_accept_residual=None,
        response_divergence_factor=None,
        response_min_denominator=None,
        response_preconditioner_floor=None,
        allow_unconverged=False,
    ):
        """MOLECULAR analytic cubic force constants on a coordinate block
        (Eh/bohr**3): the sub-tensor over ``coordinates`` (3*atom + axis).
        """
        numbers, positions = self._molecular_arrays(
            atoms, "get_analytic_cubic_force_constants_block"
        )
        extra = {}
        extra.update(
            self._response_conditions(
                response_max_iterations=response_max_iterations,
                response_tolerance=response_tolerance,
                response_accept_residual=response_accept_residual,
                response_divergence_factor=response_divergence_factor,
                response_min_denominator=response_min_denominator,
                response_preconditioner_floor=response_preconditioner_floor,
            )
        )
        return self._record(gxtb_native.analytic_cubic_force_constants_block(
            numbers,
            positions,
            coordinates,
            charge=self.charge,
            uhf=self.uhf,
            params=self.params,
            permutation_samples=int(permutation_samples),
            allow_unconverged=bool(allow_unconverged),
            **extra,
            **self._analytic_response_conditions(
                "get_analytic_cubic_force_constants_block"
            ),
        ))

    @_au.ase_result(
        (_au._QUARTIC, "cartesian max_abs permutation_asymmetry translation_residual"),
    )
    def get_analytic_quartic_force_constants_tensor(
        self,
        atoms=None,
        permutation_samples=2,
        response_max_iterations=None,
        response_tolerance=None,
        response_accept_residual=None,
        response_divergence_factor=None,
        response_min_denominator=None,
        response_preconditioner_floor=None,
        allow_unconverged=False,
    ):
        """The FULL MOLECULAR analytic quartic tensor Phi_abcd (Eh/bohr**4,
        2n+2): every unordered quadruple of the 3N coordinates assembled once
        and written into all its orderings; ``result["cartesian"]`` is
        (3N, 3N, 3N, 3N).

        Closed AND open shell (``uhf=`` on the calculator). EXPENSIVE:
        C(3N + 3, 4) quadruples (126 for H2, 495 for water), each ~30
        frozen-functional evaluations of orders 3-4. READ
        ``permutation_asymmetry`` (``permutation_samples`` quadruples
        re-assembled in two further slot orders; 0 = NOT MEASURED) and
        ``translation_residual`` first: both are identities of the exact
        tensor. Solvation is carried like the other 3rd/4th-order tensors.
        """
        numbers, positions = self._molecular_arrays(
            atoms, "get_analytic_quartic_force_constants_tensor"
        )
        extra = dict(
            self._response_conditions(
                response_max_iterations=response_max_iterations,
                response_tolerance=response_tolerance,
                response_accept_residual=response_accept_residual,
                response_divergence_factor=response_divergence_factor,
                response_min_denominator=response_min_denominator,
                response_preconditioner_floor=response_preconditioner_floor,
            )
        )
        return self._record(gxtb_native.analytic_quartic_force_constants_tensor(
            numbers,
            positions,
            charge=self.charge,
            uhf=self.uhf,
            params=self.params,
            permutation_samples=int(permutation_samples),
            allow_unconverged=bool(allow_unconverged),
            **extra,
            **self._analytic_response_conditions(
                "get_analytic_quartic_force_constants_tensor"
            ),
        ))

    @_au.ase_result(
        (_au._QUARTIC, "values max_abs"),
    )
    def get_analytic_quartic_force_constants_block(
        self,
        coordinates,
        atoms=None,
        response_max_iterations=None,
        response_tolerance=None,
        response_accept_residual=None,
        response_divergence_factor=None,
        response_min_denominator=None,
        response_preconditioner_floor=None,
        allow_unconverged=False,
    ):
        """MOLECULAR analytic quartic force constants on a coordinate block
        (Eh/bohr**4): every a<=b<=c<=d quadruple within ``coordinates``
        (3*atom + axis), through the same 2n+2 engine the full Cartesian
        request uses, so a block entry is bit-identical to the same entry
        there.

        Closed AND open shell -- the open-shell frozen-kernel engine branch is chosen inside the
        library from the converged reference, so ``uhf=`` on the calculator is
        the whole interface.

        EXPENSIVE: the quadruple count grows as n(n+1)(n+2)(n+3)/24 in the
        block size n (9 coordinates -> 495 quadruples), each ~30
        frozen-functional evaluations on top of the shared legs and pairs.

        Solvation is carried: ``solvent=`` (ALPB) and ``cpcmx=`` /
        ``cpcmx_mode=`` (``scf``, ``post-scf``, ``electrostatic``). CPCM-X
        PARAMETER PROVENANCE -- no constant of the restoring term was fitted
        to g-xTB; the COSMO-RS constants, the solvent sigma-surfaces and the
        SMD surface tensions are CPCM-X's own ``gtb``/``xtb`` sets,
        transferred as they ship (``docs/solvation.md``).
        """
        numbers, positions = self._molecular_arrays(
            atoms, "get_analytic_quartic_force_constants_block"
        )
        extra = dict(
            self._response_conditions(
                response_max_iterations=response_max_iterations,
                response_tolerance=response_tolerance,
                response_accept_residual=response_accept_residual,
                response_divergence_factor=response_divergence_factor,
                response_min_denominator=response_min_denominator,
                response_preconditioner_floor=response_preconditioner_floor,
            )
        )
        return self._record(gxtb_native.analytic_quartic_force_constants_block(
            numbers,
            positions,
            coordinates,
            charge=self.charge,
            uhf=self.uhf,
            params=self.params,
            allow_unconverged=bool(allow_unconverged),
            **extra,
            **self._analytic_response_conditions(
                "get_analytic_quartic_force_constants_block"
            ),
        ))
