# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of gxtb-rs.
"""Native (atomic-units) Python API for gxtb-rs.

This is the low-level, unit-faithful interface. EVERYTHING is in ATOMIC UNITS:

    positions          Bohr
    energy             Hartree
    gradient (dE/dR)   Hartree/Bohr
    dipole             e*Bohr
    Hessian            Hartree/Bohr**2
    electric field     Hartree/(e*Bohr)

If you want Angstrom / eV (e.g. for ASE), use ``gxtb_ase.GxTB`` instead, which
wraps this module and applies the unit conversions.

Build the compiled extension first::

    maturin develop --release --features python

Parameters are read from an explicit ``params`` directory, else the ``GXTB_PARAMS``
environment variable, else the parameter tree packaged inside this wheel, else a
``data/parameters`` directory in a source checkout (see :mod:`gxtb_rs._paramdir`).
Direct calls to the compiled extension use the same package-local locator.
"""

from __future__ import annotations

import functools
import warnings

import numpy as np

from . import gxtb_rs
from ._floquet_optimization import (
    floquet_branch_overlap,
    floquet_surface,
    optimize_floquet,
)
from ._floquet_response import floquet_nonlinear
from ._floquet_surfaces import floquet_hessian, floquet_path
from ._molecular_curie import molecular_mcd_curie
from ._native_elastic import (
    christoffel_velocities,
    elastic_constants,
    elastic_moduli,
    electrostriction,
    equation_of_state,
    fourth_order_elastic_constants,
    piezo_higher,
    piezoelectric_tensor,
    quasi_harmonic,
    third_order_elastic_constants,
)
from ._native_floquet import (
    floquet_dynamics,
    floquet_geometry,
    floquet_multitone,
    floquet_scc,
    floquet_spectrum,
)
from ._native_hall import hall_conductivity
from ._native_inputs import CPCMX_PROVENANCE, _as_array, _feature_call
from ._native_response_diagnostic import (
    converse_nmr_shieldings,
    periodic_magnetic_gamma_scf,
    projected_direct_nmr_shieldings,
    response_diagnostic,
)
from ._native_vibronic import vibronic_absorption
from ._native_xray import exafs, nexafs, xanes
from ._paramdir import parameter_argument
from ._virtual_orbitals import (
    extended_energy_gradient,
    extended_energy_hessian,
    extended_excitations,
    ionic_attachment_excitations,
    ionic_energy_gradient,
    ionic_energy_hessian,
    ionic_mcd_curie,
    ionic_parent_excitations,
    ionic_spin_orbit_excitations,
    ionic_two_component_excitations,
    ionic_virtual_orbitals,
)

# Package-level feature functions use these result-normalising wrappers.
__all__ = [
    "ResultDict",
    "single_point",
    "periodic_single_point",
    "hessian",
    "frequencies",
    "hessian_report",
    "frequencies_report",
    "excitations",
    "roks",
    "gks",
    "gks_orbital_magnetization",
    "mrsf",
    "polarizability",
    "vibrational_spectra",    "hyperpolarizability",
    "second_hyperpolarizability",
    "anharmonic",
    "optimize_periodic",
    "elastic_constants",
    "third_order_elastic_constants",
    "fourth_order_elastic_constants",
    "phonons",
    "phonon_band",
    "born_charges",
    "dielectric_tensor",
    "periodic_hyperpolarizability",
    "periodic_raman",
    "dielectric_at_q",
    "berry_polarization",
    "quantum_hall",
    "effective_mass",
    "boltzmann_transport",
    "wannier_flow",
    "berry_curvature_dipole",
    "cubic_force_constants",
    "gruneisen",
    "phonon_thermodynamics",
    "elastic_moduli",
    "christoffel_velocities",
    "quasi_harmonic",
    "crystal_ir",
    "electron_phonon",
    "electrostriction",
    "piezo_higher",
    "equation_of_state",
    "quartic_force_constants",
    "static_dielectric",
    "electronic_structure",
    "molecular_multipole",
    "multipole_gradient",
    "orbital_energy_gradients",
    "frontier_gap_gradient",
    "hyperfine",
    "bands",
    "dos",
    "write_molden",
    "response_derivatives",
    "divide_conquer",
    "magnetic_field",
    "magnetic_field_gradient",
    "conceptual_dft",
    "spin_conceptual_dft",
    "cubic_force_constants_along",
    "quartic_force_constants_along",
    "piezoelectric_tensor",
    "spin_susceptibility",
    "fermi_contact_couplings",
    "dynamic_polarizability",
    "lanczos_spectrum",
    "quantum_metric",
    "save_orbitals",
    "periodic_dc",
    "dc_stress",
    "hyper_raman",
    "analytic_quartic_force_constants",
    "analytic_mixed_derivatives",
    "analytic_quartic_force_constants_tensor",
    "analytic_cubic_force_constants",
    "analytic_cubic_force_constants_along",
    "analytic_cubic_force_constants_block",
    "analytic_quartic_force_constants_block",
    "anharmonic_intensities",
    "optimize_excited_state",
    "franck_condon",
    "vibronic_absorption",
    "hall_conductivity",
    "response_diagnostic",
    "converse_nmr_shieldings",
    "periodic_magnetic_gamma_scf",
    "projected_direct_nmr_shieldings",
    "magnon",
    "magnetizability",
    "magnetizability_gradient",
    "hypermagnetizability",
    "cotton_mouton",
    "mcd",
    "td_ecd_giao",
    "pauli_susceptibility",
    "spin_orbit",
    "g_tensor",
    "magnetoelectric",
    "magneto_optical",
    "spinor_dynamic_polarizability",
    "broken_symmetry_exchange",
    "optical_activity",
    "roa",
    "spin_spiral",
    "dmi",
    "magnetic_anisotropy",
    "exafs",
    "nexafs",
    "ionic_virtual_orbitals",
    "extended_energy_gradient",
    "extended_energy_hessian",
    "extended_excitations",
    "ionic_attachment_excitations",
    "ionic_energy_gradient",
    "ionic_energy_hessian",
    "ionic_parent_excitations",
    "ionic_spin_orbit_excitations",
    "ionic_two_component_excitations",
    "ionic_mcd_curie",
    "molecular_mcd_curie",
    "floquet_spectrum",
    "floquet_dynamics",
    "floquet_multitone",
    "floquet_geometry",
    "floquet_branch_overlap",
    "floquet_surface",
    "optimize_floquet",
    "floquet_nonlinear",
    "floquet_hessian",
    "floquet_path",
    "floquet_scc",
    "xanes",
    "td_ecd",
    "ecd_spectrum",
    "nmr_spectrum",
    "vcd",
    "spin_spin_couplings",
    "nmr_shieldings",
    "stability",
]


class ResultDict(dict):
    """A result ``dict`` whose keys are ALSO readable as attributes.

    ``res.energy`` and ``res["energy"]`` are the same value. This is sugar, not
    a new contract: the object IS a ``dict`` (``isinstance(res, dict)`` is
    True, ``**res`` unpacks, ``json.dumps`` serialises it, and the ASE
    calculator's ``_record`` still recognises it), and the DICT FORM remains
    the documented interface. Nothing in this package ever requires the
    attribute form.

    **The collision rule.** ``__getattr__`` runs only when NORMAL attribute
    lookup has already failed, so any key that shares a name with a ``dict``
    method -- ``keys``, ``values``, ``items``, ``get``, ``copy``, ``update``,
    ``pop``, ... -- resolves to the METHOD, not to the data. There is exactly
    one such key in the native surface today,
    ``analytic_quartic_force_constants(...)["values"]`` (and the nested
    ``["dos"]["values"]`` of ``bands`` / ``dos``); ``res.values`` there is the
    bound ``dict.values`` method and the array is only at ``res["values"]``.
    ``python/tests/test_result_attributes.py`` enumerates every key the native
    module can return, straight out of the ``set_item`` literals in
    ``src/python.rs``, and fails if a NEW collision appears -- see that test for
    why the known one is not renamed.

    A missing attribute raises ``AttributeError`` (not ``KeyError``), because
    ``getattr(res, "x", default)`` and ``hasattr`` are defined in terms of
    ``AttributeError`` and a ``KeyError`` escaping ``__getattr__`` would break
    both.
    """

    __slots__ = ()

    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError:
            raise AttributeError(
                f"{type(self).__name__} has no attribute or key {name!r}; "
                f"available keys: {sorted(self)}"
            ) from None

    def __dir__(self):
        # So tab-completion and `dir()` show the data keys next to the dict
        # methods. `str` filter: a non-identifier key is not reachable as an
        # attribute anyway, and offering it would be incorrect.
        return sorted(set(super().__dir__()) | {k for k in self if isinstance(k, str)})


def _may_hold_dicts(sequence):
    """Cheap probe: can this list contain a dict, at any nesting depth?

    Walks the FIRST list-valued element only, so a `(3N)**3` nested float list
    (``analytic_cubic_force_constants(...)["cartesian"]``) costs one scan of
    its innermost row rather than a full traversal of millions of entries.
    That is sound because every list the PyO3 layer builds comes from ONE Rust
    ``Vec<T>`` and is therefore homogeneous in shape; elements that are neither
    dict nor list (``None`` from an ``Option``, numbers, strings) are skipped
    rather than treated as proof of absence.
    """
    for item in sequence:
        if isinstance(item, dict):
            return True
        if isinstance(item, list):
            return _may_hold_dicts(item)
    return False


def _attribute_access(value):
    """Recursively give every dict in `value` attribute access."""
    if isinstance(value, dict):
        return ResultDict((key, _attribute_access(item)) for key, item in value.items())
    if isinstance(value, list) and _may_hold_dicts(value):
        return [_attribute_access(item) for item in value]
    return value


def _attribute_results(function):
    """Wrap `function` so its returned dicts (and dicts in returned lists) get
    attribute access. Non-dict returns (the ndarrays of :func:`hessian` /
    :func:`frequencies`, the path strings of :func:`save_orbitals` /
    :func:`write_molden`) pass through untouched."""

    @functools.wraps(function)
    def wrapper(*args, **kwargs):
        return _attribute_access(function(*args, **kwargs))

    return wrapper


#: The keys of the design §2.2 convergence report and the library report log.
#: These are what a caller must be able to READ to know whether the numbers
#: beside them mean anything, so a wrapper that rebuilds its result dict from
#: named fields has to carry them through explicitly -- three of them did not,
#: and an unconverged CPSCF reached Python looking exactly like a converged one.
_REPORT_KEYS = ("converged", "max_residual", "warnings", "messages")


def _with_report(out, result):
    """Copy whichever report keys `result` carries into `out`, and return it."""
    for key in _REPORT_KEYS:
        if key in result:
            out[key] = result[key]
    return out


def _orbital_set_to_arrays(entry):
    """Convert one native orbital-set dict (restricted or a spin channel) to
    numpy arrays; passes the scalar HOMO/LUMO fields through unchanged."""
    if entry is None:
        return None
    return {
        "energies": np.asarray(entry["energies"], dtype=float),
        "coefficients": np.asarray(entry["coefficients"], dtype=float),
        "occupations": np.asarray(entry["occupations"], dtype=float),
        "homo": entry["homo"],
        "lumo": entry["lumo"],
        "homo_energy": entry["homo_energy"],
        "lumo_energy": entry["lumo_energy"],
        "homo_lumo_gap": entry["homo_lumo_gap"],
    }


def _orbitals_to_arrays(orbitals):
    """Convert the native orbital-analysis dict to numpy arrays (or None)."""
    if orbitals is None:
        return None
    return {
        "restricted": _orbital_set_to_arrays(orbitals["restricted"]),
        "alpha": _orbital_set_to_arrays(orbitals["alpha"]),
        "beta": _orbital_set_to_arrays(orbitals["beta"]),
        "homo_lumo_gap": orbitals["homo_lumo_gap"],
    }


def single_point(
    numbers,
    positions,
    charge=0,
    uhf=0,
    params=None,
    efield=None,
    gradient=False,
    orbitals=False,
    scf_max_cycles=None,
    scf_energy_tol=None,
    scf_density_tol=None,
    scf_residual_tol=None,
    mixer=None,
    keep_degenerate_state=False,
    saddle_check=None,
    descend_saddle=False,
    etemp=None,
    unrestricted=False,
    solvent=None,
    solvent_params=None,
    cpcmx=None,
    cpcmx_mode=None,
    nn_model=None,
    stabilize=False,
):
    """Single-point g-xTB energy, and optionally the analytic gradient.

    Parameters
    ----------
    numbers : (N,) int array-like
        Atomic numbers.
    positions : (N, 3) float array-like
        Cartesian coordinates in BOHR.
    charge : int
        Total molecular charge.
    uhf : int
        Number of unpaired electrons.
    params : str or None
        External parameter directory or TSV file. When omitted, use
        GXTB_PARAMS if set, otherwise use the compiled standard tables.
    efield : (3,) array-like or None
        Uniform external electric field in atomic units.
    gradient : bool
        Also compute dE/dR (Hartree/Bohr). Off by default so the expensive
        gradient buffers are built only when requested.
    orbitals : bool
        Also return the SCC electronic state (MO energies in Hartree, MO
        coefficients, occupations, HOMO/LUMO indices and energies, gap). Off by
        default.
    scf_max_cycles, scf_energy_tol, scf_density_tol, scf_residual_tol : optional
        SCC convergence overrides (None keeps the official-compliant defaults).
    cpcmx : str or None
        CPCM implicit solvation (the CPCM-X electrostatic core): a shipped
        solvent name or ``eps:VALUE``. Mutually exclusive with
        ``solvent``/``solvent_params``.
    nn_model : str or None
        Path to a GXNN checkpoint whose per-atom parameter shifts are applied
        for this geometry. With gradient=True the forces are CONSISTENT with
        the NN energy (the (dE/dDp)(dDp/dR) chain is included; see
        'nn_force_mode'); without a gradient request only the shifted energy
        is computed.
    stabilize : bool
        Follow the reference's INTERNAL wavefunction instabilities FIRST
        (the CLI's ``--stab-follow``: RHF -> RHF or UHF -> UHF, up to 3
        descents, each re-analysed) and compute everything returned on the
        stabilized reference. The reference class is never switched: an
        external instability (RHF -> UHF triplet, complex) is reported in
        'stability_warnings' and not followed; pass ``unrestricted=True``
        yourself to stabilize the broken-symmetry UHF.
        'stability_descents', 'stabilized' and 'stability_warnings' report
        the descent (None when not requested).

    Returns
    -------
    dict
        'energy'           : float, Hartree
        'free_energy'      : float, Hartree; A = E - T*S_el (== 'energy' at kt = 0)
        'electronic_entropy' : float, Hartree; the -T*S_el term itself
        'gradient'         : (N, 3) float ndarray in Hartree/Bohr, or None
        'charges'          : (N,) float ndarray in e, or None
        'dipole'           : (3,) float ndarray in e*Bohr
        'energy_breakdown' : dict[str, float], per-term energies in Hartree
        'orbitals'         : dict with 'restricted'/'alpha'/'beta' sub-dicts
                             (arrays + HOMO/LUMO/gap, Hartree) and an overall
                             'homo_lumo_gap', or None when orbitals=False.
                             The occupations are the filling THIS run used --
                             at a finite `etemp` they are the Fermi
                             occupations, FRACTIONAL near the gap, and
                             identical to the CLI's `--orbitals` column
        'converged'        : None -- a single point runs no iterative response
                             solve, and an unconverged SCF is already a hard
                             error, so there is no boolean to certify
        'warnings'         : the orbital report's diagnostic lines (empty on
                             the normal path); also raised as UserWarnings
        'max_residual'     : None, for the same reason as 'converged'
        'nn_force_mode'    : "consistent", only when nn_model= and
                             gradient=True: the forces include the
                             (dE/dDp)(dDp/dR) chain and integrate the energy;
                             'nn_force_correction_max' reports the chain's
                             largest component (Eh/bohr)
    """
    numbers = np.ascontiguousarray(numbers, dtype=np.int64)
    positions = np.ascontiguousarray(positions, dtype=np.float64)
    efield_arg = None if efield is None else [float(c) for c in efield]
    result = gxtb_rs.calculate(
        numbers,
        positions,
        charge=int(charge),
        uhf=int(uhf),
        params=parameter_argument(params),
        gradient=bool(gradient),
        efield=efield_arg,
        orbitals=bool(orbitals),
        scf_max_cycles=None if scf_max_cycles is None else int(scf_max_cycles),
        scf_energy_tol=None if scf_energy_tol is None else float(scf_energy_tol),
        scf_density_tol=None if scf_density_tol is None else float(scf_density_tol),
        scf_residual_tol=None if scf_residual_tol is None else float(scf_residual_tol),
        mixer=None if mixer is None else str(mixer),
        keep_degenerate_state=bool(keep_degenerate_state),
        saddle_check=saddle_check,
        descend_saddle=bool(descend_saddle),
        etemp=etemp,
        unrestricted=bool(unrestricted),
        solvent=None if solvent is None else str(solvent),
        solvent_params=(
            None if solvent_params is None else str(solvent_params)
        ),
        cpcmx=None if cpcmx is None else str(cpcmx),
        cpcmx_mode=cpcmx_mode,
        nn_model=None if nn_model is None else str(nn_model),
        stabilize=bool(stabilize),
    )
    grad = result["gradient"]
    charges = result["charges"]
    out = {
        "energy": float(result["energy"]),
        # The Mermin free energy A = E - T*S_el. Equal to `energy` at the
        # default kt = 0, and the variational quantity (hence the one whose
        # gradient is the force) at any finite electronic temperature. The ASE
        # wrapper reads it for `get_potential_energy(force_consistent=True)`,
        # so NOT forwarding it here made every ASE energy call a KeyError.
        "free_energy": float(result["free_energy"]),
        "electronic_entropy": float(result["electronic_entropy"]),
        "gradient": None if grad is None else np.asarray(grad, dtype=float),
        "charges": None if charges is None else np.asarray(charges, dtype=float),
        "dipole": np.asarray(result["dipole"], dtype=float),
        "energy_breakdown": dict(result["energy_breakdown"]),
        "orbitals": _orbitals_to_arrays(result["orbitals"]),
        "stability_descents": result["stability_descents"],
        "stabilized": result["stabilized"],
        "stability_warnings": result["stability_warnings"],
    }
    # The NN force-mode metadata (mode + size of the (dE/dDp)(dDp/dR)
    # correction): pass it through so programmatic consumers of THIS wrapper
    # see it too, not only readers of the native dict.
    if "nn_force_mode" in result:
        out["nn_force_mode"] = result["nn_force_mode"]
    if "nn_force_correction_max" in result:
        out["nn_force_correction_max"] = result["nn_force_correction_max"]
    # The design §2.2 report keys. This wrapper rebuilds its dict field by field,
    # which is exactly how a report went missing from three other entry points
    # (see test_convergence_report.test_the_report_keys_survive_the_native
    # _wrapper): forward them explicitly. `converged` is None here -- a single
    # point runs no iterative response solve and an unconverged SCF is already
    # a hard error -- and `warnings` carries the orbital report's verdict when
    # orbitals=True (empty on the normal path).
    if "converged" in result:
        out["converged"] = result["converged"]
    if "warnings" in result:
        out["warnings"] = result["warnings"]
    if "max_residual" in result:
        out["max_residual"] = result["max_residual"]
    return out


def periodic_single_point(
    numbers,
    positions,
    cell,
    charge=0,
    uhf=0,
    params=None,
    forces=False,
    stress=False,
    kpoints=None,
    strain_step=1.0e-4,
    scf_max_cycles=None,
    scf_energy_tol=None,
    scf_density_tol=None,
    scf_residual_tol=None,
    mixer=None,
    etemp=None,
    pbc=None,
    nn_model=None,
):
    """Periodic (BvK) g-xTB single point. ATOMIC UNITS.

    NO official oracle exists for periodic g-xTB (the reference code is
    molecular-only); this path is validated by internal machine-precision
    gates only (Madelung, supercell invariance, FD forces/stress, k-folding).

    Parameters
    ----------
    numbers : (N,) int array-like
        Atomic numbers.
    positions : (N, 3) float array-like
        Cartesian coordinates in BOHR.
    cell : (3, 3) float array-like
        Lattice ROW vectors in BOHR (ASE convention).
    pbc : (3,) bool array-like or None
        Per-axis periodicity of the three lattice vectors. None (default)
        and ``[True, True, True]`` are the 3D bulk. ``[True, True, False]``
        is a SLAB, ``[True, False, False]`` a CHAIN: every real-space
        lattice sum then images only the periodic axes (exact), while the
        electrostatics stays on the 3D Ewald sum over the vacuum-padded cell
        and is GATED after the SCF. A slab may have a dipole across it: its
        electrostatics contains the term that removes the field between the
        stacked copies. A charged cell is refused, a chain with a dipole
        across it is refused, and a vacuum too thin for the
        replica-interaction bound to fall under 1e-6 Eh/cell is refused with
        the vacuum that would do.
        ``[False, False, False]`` is refused here: that is a molecule, use
        ``single_point``. With ``kpoints``, the divisions along non-periodic
        axes must be 1. ``stress`` for a slab/chain is the affine-strain
        derivative ``(1/V) dE/deps`` of the computed energy (all nine
        components, FD-gated); the components along a vacuum axis are the
        affine virial there, not a lattice property, and ``V`` includes the
        vacuum.
    charge : int
        Total charge of the cell.
    uhf : int
        Unpaired electrons per primitive cell. With ``kpoints`` each spin
        channel fills the mesh up to its own Fermi level, and the moments of
        all cells are parallel.
    params : str or None
        External parameter directory or TSV file. When omitted, use
        GXTB_PARAMS if set, otherwise use the compiled standard tables.
    forces : bool
        Also compute the analytic forces (Hartree/Bohr).
    stress : bool
        Also compute the stress tensor sigma = (1/V) dE/deps ANALYTICALLY
        (a single converged SCF + per-term strain virials; validated against
        the 12-SCF finite-difference reference to < 5e-5). A finite-difference
        fallback (`strain_step`) is used only for open-shell partial-exchange
        cells.
    kpoints : (3,) int or None
        Γ-centered k-grid [n1, n2, n3]. The k-SCF is the BvK supercell
        engine: the cell is replicated n1*n2*n3 times and every returned
        quantity (energy, forces, charges, cell) refers to that SUPERCELL;
        'energy_per_cell' divides by the replica count.
    strain_step : float
        Strain step for the finite-difference stress FALLBACK (used only for
        open-shell partial-exchange cells); ignored on the analytic path.
    nn_model : str or None
        NN-xTB checkpoint. Energy, forces and stress are then those of the
        NN-xTB energy: the parameter shifts move with the atoms and the cell.
        The forces need a closed-shell cell.

    Returns
    -------
    dict
        'energy'           : float, Hartree (per supercell when kpoints)
        'energy_per_cell'  : float, Hartree per primitive cell
        'free_energy' / 'free_energy_per_cell' : Mermin A = E - T*S_el
        'electronic_entropy' : float, Hartree
        'cells'            : int, replica count (1 without kpoints)
        'nn_force_correction_max' : float, the largest gradient component the
                             moving NN shifts add (Hartree/Bohr), or None
        'forces'           : (N', 3) ndarray in Hartree/Bohr (−dE/dR), or None
        'stress'           : (3, 3) ndarray in Hartree/Bohr**3, or None
        'charges'          : (N',) ndarray in e, or None
        'cell'             : (3, 3) ndarray, the actual cell in Bohr
        'pbc'              : list[bool], the per-axis periodicity computed
        'vacuum_potential_step' : float (Hartree/e) or None, for a slab the
                             electrostatic potential beyond its far face
                             (along the vacuum lattice vector) minus that
                             beyond the near one: the difference of the work
                             functions of the two faces
        'energy_breakdown' : dict[str, float], Hartree
    """
    numbers = np.ascontiguousarray(numbers, dtype=np.int64)
    positions = np.ascontiguousarray(positions, dtype=np.float64)
    cell = np.ascontiguousarray(cell, dtype=np.float64)
    kpoints_arg = None if kpoints is None else [int(n) for n in kpoints]
    pbc_arg = None if pbc is None else [bool(flag) for flag in pbc]
    result = gxtb_rs.periodic_calculate(
        numbers,
        positions,
        cell,
        charge=int(charge),
        uhf=int(uhf),
        params=parameter_argument(params),
        gradient=bool(forces),
        stress=bool(stress),
        kpoints=kpoints_arg,
        strain_step=float(strain_step),
        scf_max_cycles=None if scf_max_cycles is None else int(scf_max_cycles),
        scf_energy_tol=None if scf_energy_tol is None else float(scf_energy_tol),
        scf_density_tol=None if scf_density_tol is None else float(scf_density_tol),
        scf_residual_tol=None if scf_residual_tol is None else float(scf_residual_tol),
        mixer=None if mixer is None else str(mixer),
        etemp=etemp,
        pbc=pbc_arg,
        nn_model=None if nn_model is None else str(nn_model),
    )
    grad = result["gradient"]
    stress_tensor = result["stress"]
    charges = result["charges"]
    return {
        "energy": float(result["energy"]),
        "energy_per_cell": float(result["energy_per_cell"]),
        "pbc": [bool(flag) for flag in result["pbc"]],
        "vacuum_potential_step": result["vacuum_potential_step"],
        # Mermin free energies, per supercell and per primitive cell; the ASE
        # wrapper reports the per-cell one as `free_energy`.
        "free_energy": float(result["free_energy"]),
        "free_energy_per_cell": float(result["free_energy_per_cell"]),
        "electronic_entropy": float(result["electronic_entropy"]),
        "cells": int(result["cells"]),
        "nn_force_correction_max": result["nn_force_correction_max"],
        "forces": None if grad is None else -np.asarray(grad, dtype=float),
        "stress": None
        if stress_tensor is None
        else np.asarray(stress_tensor, dtype=float),
        "charges": None if charges is None else np.asarray(charges, dtype=float),
        "cell": np.asarray(result["cell"], dtype=float),
        "energy_breakdown": dict(result["energy_breakdown"]),
    }


def hessian(
    numbers,
    positions,
    charge=0,
    uhf=0,
    params=None,
    efield=None,
    step_bohr=5.0e-3,
    method="analytic",
    scf_max_cycles=None,
    scf_energy_tol=None,
    scf_density_tol=None,
    scf_residual_tol=None,
    mixer=None,
    keep_degenerate_state=False,
    saddle_check=None,
    descend_saddle=False,
    etemp=None,
    solvent=None,
    solvent_params=None,
    cpcmx=None,
    cpcmx_mode=None,
    nn_model=None,
    cell=None,
    pbc=None,
):
    """Cartesian Hessian d2E/dR_a dR_b in Hartree/Bohr**2.

    positions are in BOHR; returns a (3N, 3N) float ndarray (symmetrized).

    method='analytic' (default) is the fully-analytic relaxed Hessian
    (frozen L + CPHF/UCPHF density response, ONE SCF; ``step_bohr`` is
    ignored). method='numerical' is the central finite difference of the
    analytic gradient (2 * 3N SCF + gradient evaluations; ``step_bohr`` is its
    displacement). Both are expensive relative to a single point -- request
    only when you actually need second derivatives. The
    ``scf_max_cycles``/``scf_energy_tol``/``scf_density_tol``/``scf_residual_tol``
    kwargs override the SCC convergence controls (None keeps the defaults).
    ``nn_model`` (a GXNN checkpoint path) returns the analytic NN-xTB Hessian
    with the network chain (molecular, closed shell; ``method='numerical'`` is
    refused with it).
    """
    numbers = np.ascontiguousarray(numbers, dtype=np.int64)
    positions = np.ascontiguousarray(positions, dtype=np.float64)
    efield_arg = None if efield is None else [float(c) for c in efield]
    matrix = gxtb_rs.hessian(
        numbers,
        positions,
        cell=None if cell is None else np.ascontiguousarray(cell, dtype=np.float64),
        pbc=pbc,
        charge=int(charge),
        uhf=int(uhf),
        params=parameter_argument(params),
        step_bohr=float(step_bohr),
        efield=efield_arg,
        method=str(method),
        scf_max_cycles=None if scf_max_cycles is None else int(scf_max_cycles),
        scf_energy_tol=None if scf_energy_tol is None else float(scf_energy_tol),
        scf_density_tol=None if scf_density_tol is None else float(scf_density_tol),
        scf_residual_tol=None if scf_residual_tol is None else float(scf_residual_tol),
        mixer=None if mixer is None else str(mixer),
        keep_degenerate_state=bool(keep_degenerate_state),
        saddle_check=saddle_check,
        descend_saddle=bool(descend_saddle),
        etemp=etemp,
        cpcmx=cpcmx,
        cpcmx_mode=cpcmx_mode,
        solvent=None if solvent is None else str(solvent),
        solvent_params=(
            None if solvent_params is None else str(solvent_params)
        ),
        nn_model=None if nn_model is None else str(nn_model),
    )
    return np.asarray(matrix, dtype=float)


def hessian_report(numbers, positions, **kwargs):
    """:func:`hessian` WITH its design §2.2 convergence report, as a dict.

    Same arguments, same engine, same matrix — but a dict instead of a bare
    array, so the verdict has somewhere to live. :func:`hessian` cannot carry
    one: an ndarray has no field for it, and the warnings it raises are a
    Python-warning side channel that a programmatic caller has to opt into.

    Returns
    -------
    dict
        'hessian'      : (3N, 3N) float ndarray, Hartree/Bohr**2, symmetrized
        'converged'    : bool -- every CPHF/UCPHF coordinate solve converged
                         (method='analytic'), or every one of the 6N displaced
                         SCFs did (method='numerical')
        'max_residual' : float -- worst relative CG residual (analytic), or
                         worst final SCF residual of the displaced evaluations
                         (numerical). A DIFFERENT quantity per engine;
                         'provenance' says which engine ran
        'antisymmetry' : float -- max |H_ab - H_ba| MEASURED before the engine
                         symmetrized. 'hessian' is symmetric by construction,
                         so this is the only surviving evidence about the
                         assembly; read it against the scale of the matrix
        'provenance'   : str -- 'Analytic', 'FiniteDifference', or
                         'Unconverged { .. }' with the worst residual
        'warnings'     : list[str], also raised as Python UserWarnings
        'messages'     : [] -- this route has no ReportLog; the key is present
                         so every report-carrying entry point has one shape
    """
    result = _feature_call("hessian_report", numbers, positions, **kwargs)
    result["hessian"] = np.asarray(result["hessian"], dtype=float)
    return result


def frequencies_report(numbers, positions, **kwargs):
    """:func:`frequencies` WITH its design §2.2 convergence report, as a dict.

    Same arguments, same Hessian engine, same Eckart projection, same cm^-1
    values. The diagonalization adds no solve of its own, so every report key
    below is the HESSIAN's verdict.

    Returns
    -------
    dict
        'frequencies_cm' : (3N,) float ndarray, ascending; negative =
                           imaginary. The rigid-body rows are EXACT zeros by
                           construction, not small numbers
        'converged', 'max_residual', 'antisymmetry', 'provenance', 'warnings',
        'messages' : as on :func:`hessian_report`
    """
    result = _feature_call("frequencies_report", numbers, positions, **kwargs)
    result["frequencies_cm"] = np.asarray(result["frequencies_cm"], dtype=float)
    return result


def _positive_index(value, name):
    """Accept positive integral indices, including NumPy integers."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError(f"{name} is 1-based and must be a positive integer")
    return int(value)


def excitations(
    numbers,
    positions,
    charge=0,
    uhf=0,
    params=None,
    n_states=5,
    method="tda",
    triplets=False,
    tolerance=None,
    gradient_state=None,
    hessian_state=None,
    efield=None,
    cell=None,
    scf_max_cycles=None,
    scf_energy_tol=None,
    scf_density_tol=None,
    scf_residual_tol=None,
    mixer=None,
    keep_degenerate_state=False,
    saddle_check=None,
    descend_saddle=False,
    etemp=None,
    solvent=None,
    solvent_params=None,
    kpoints=None,
    cpcmx=None,
    cpcmx_mode=None,
    nn_model=None,
    time_odd_exchange=False,
    diffuse=False,
    memory_limit_mib=None,
    excitation_shifts=None,
):
    """TD-g-xTB excited states (adiabatic linear response; TDA or full RPA).

    positions are in BOHR; energies in HARTREE (an ``energies_ev`` array is
    included for convenience). Closed-shell references give spin-adapted
    singlets (default) or triplets (``triplets=True``); open-shell (uhf > 0)
    references give M_s-conserving UHF states. ``gradient_state`` (1-based)
    additionally computes the ANALYTIC excited-state gradient of that state
    and ``hessian_state`` (1-based) its ANALYTIC Hessian d2E/dR2 with
    projected excited-state frequencies. Both take every isolated singlet,
    triplet and open-shell root, TDA and RPA, of a molecule or a cell. The
    lowest restricted TDA doublet has a Cartesian Hessian when one quadratic
    branch stays lowest for all displacements. Other unresolved manifolds
    raise an error. NOTE: g-xTB is ground-state parameterized — treat absolute
    excitation energies as qualitative.

    ``cell`` (a (3, 3) lattice in BOHR) switches to the periodic Γ-BvK TD:
    the excitation energies are physical but intensities use the VELOCITY
    gauge only (``oscillator_strengths_velocity``) — the length-gauge
    transition dipoles / ``oscillator_strengths`` are zero because the
    position operator is ill-defined under PBC, and ``efield`` is rejected for
    cells. ``kpoints=(n1, n2, n3)`` gives the states of the Born-von Karman
    supercell. Its gradient and Hessian then cover all supercell atoms, the
    primitive cell's repeated with the ``a1`` translation slowest.

    ``nn_model`` (a GXNN checkpoint path) takes the excitations of the NN-xTB
    functional. ``gradient_state`` and ``hessian_state`` are refused with it.

    ``time_odd_exchange=True`` keeps the whole electron-hole attraction: the
    exchange then acts on the antisymmetric part of the transition density
    too, and TDA no longer holds one half of the attraction. TDA and RPA,
    closed and open shells. ``gradient_state`` and ``hessian_state``
    are refused with it. The energies have not been compared with reference
    data and are likely wrong; every call warns so.

    ``diffuse=True`` adds diffuse functions to the space of the excited
    electron, without two-electron integrals and with the ground state of
    g-xTB. Isolated closed-shell molecules of H, C, N and O in the gas phase;
    energies and length-gauge strengths of singlets and triplets, TDA and RPA.
    ``memory_limit_mib`` bounds its matrices. ``excitation_shifts`` is a dict
    with any of the lists 'particle', 'hole', 'singlet' and 'triplet' (one
    number per parent shell) and 'added' (one per added shell), in hartree: it
    moves the levels and the interaction of the excitations and leaves the
    ground state as it is. ``gradient_state`` works too, except with
    ``excitation_shifts`` or ``nn_model`` and for a degenerate state.
    ``hessian_state`` is refused. These results are likely wrong, with ``nn_model`` too;
    every call warns so. See docs/diffuse-response.md.

    Returns
    -------
    dict
        'energies', 'energies_ev', 'oscillator_strengths',
        'oscillator_strengths_velocity' : (n,) ndarrays
        'transition_dipoles'            : (n, 3) ndarray (e*Bohr)
        'dominant'  : per state, a list of {'from', 'to', 'amplitude',
                      'channel'} leading single-orbital transitions
        'method', 'spin', 'unrestricted', 'n_occupied', 'n_virtual',
        'n_occupied_beta', 'n_virtual_beta'
        'excited_gradient' : None, or {'state', 'excitation_gradient' (N,3),
                             'total_gradient' (N,3), 'z_residual'}
                             in Hartree/Bohr
        'excited_hessian'  : None, or {'state', 'omega_hessian' (3N,3N),
                             'total_hessian' (3N,3N), 'permutation_asymmetry',
                             'frequencies_cm' (3N,), 'projected_cm',
                             'converged', 'max_residual'}
                             in Hartree/Bohr**2 and cm^-1

    With ``diffuse=True`` 'oscillator_strengths_velocity' and
    'excited_hessian' are None, the channel 'added' marks a 'dominant'
    entry whose 'to' counts the added orbitals, and these keys come on top:
    'added_fraction' (n,), the part of the excitation in the added functions;
    'parent_shells' and 'added_shells', (atom, angular momentum) in the order
    of the shifts; 'shift_derivatives', a dict of (n, shells) ndarrays with the
    derivatives of the energies; 'added_functions' and 'dropped_functions'.
    """
    n_states = _positive_index(n_states, "n_states")
    if gradient_state is not None:
        gradient_state = _positive_index(gradient_state, "gradient_state")
    if hessian_state is not None:
        hessian_state = _positive_index(hessian_state, "hessian_state")
    for name, state in (("gradient_state", gradient_state), ("hessian_state", hessian_state)):
        if state is not None and state > n_states:
            raise ValueError(f"{name}={state} exceeds n_states={n_states}")
    numbers = np.ascontiguousarray(numbers, dtype=np.int64)
    positions = np.ascontiguousarray(positions, dtype=np.float64)
    efield_arg = None if efield is None else [float(c) for c in efield]
    cell_arg = None if cell is None else np.ascontiguousarray(cell, dtype=np.float64)
    result = gxtb_rs.excitations(
        numbers,
        positions,
        charge=int(charge),
        uhf=int(uhf),
        params=parameter_argument(params),
        n_states=int(n_states),
        method=str(method),
        triplets=bool(triplets),
        tolerance=None if tolerance is None else float(tolerance),
        gradient_state=None if gradient_state is None else int(gradient_state),
        hessian_state=None if hessian_state is None else int(hessian_state),
        efield=efield_arg,
        cell=cell_arg,
        scf_max_cycles=None if scf_max_cycles is None else int(scf_max_cycles),
        scf_energy_tol=None if scf_energy_tol is None else float(scf_energy_tol),
        scf_density_tol=None if scf_density_tol is None else float(scf_density_tol),
        scf_residual_tol=None if scf_residual_tol is None else float(scf_residual_tol),
        mixer=None if mixer is None else str(mixer),
        keep_degenerate_state=bool(keep_degenerate_state),
        saddle_check=saddle_check,
        descend_saddle=bool(descend_saddle),
        etemp=etemp,
        solvent=None if solvent is None else str(solvent),
        solvent_params=(
            None if solvent_params is None else str(solvent_params)
        ),
        cpcmx=None if cpcmx is None else str(cpcmx),
        cpcmx_mode=None if cpcmx_mode is None else str(cpcmx_mode),
        kpoints=None if kpoints is None else [int(n) for n in kpoints],
        nn_model=None if nn_model is None else str(nn_model),
        time_odd_exchange=bool(time_odd_exchange),
        diffuse=bool(diffuse),
        memory_limit_mib=None if memory_limit_mib is None else int(memory_limit_mib),
        excitation_shifts=(
            None
            if excitation_shifts is None
            else {
                str(name): [float(value) for value in values]
                for name, values in dict(excitation_shifts).items()
            }
        ),
    )
    excited_gradient = result["excited_gradient"]
    if excited_gradient is not None:
        excited_gradient = {
            "state": int(excited_gradient["state"]),
            "excitation_gradient": np.asarray(
                excited_gradient["excitation_gradient"], dtype=float
            ),
            "total_gradient": np.asarray(excited_gradient["total_gradient"], dtype=float),
            "z_residual": float(excited_gradient["z_residual"]),
        }
    if diffuse:
        return _with_report({
            "energies": np.asarray(result["energies"], dtype=float),
            "energies_ev": np.asarray(result["energies_ev"], dtype=float),
            "oscillator_strengths": np.asarray(result["oscillator_strengths"], dtype=float),
            "oscillator_strengths_velocity": None,
            "transition_dipoles": np.asarray(result["transition_dipoles"], dtype=float),
            "dominant": [
                [dict(entry) for entry in state_entries] for state_entries in result["dominant"]
            ],
            "method": result["method"],
            "spin": result["spin"],
            "unrestricted": False,
            "time_odd_exchange": bool(result["time_odd_exchange"]),
            "n_occupied": int(result["n_occupied"]),
            "n_virtual": int(result["n_virtual"]),
            "n_occupied_beta": None,
            "n_virtual_beta": None,
            "excited_gradient": excited_gradient,
            "excited_hessian": None,
            "added_fraction": np.asarray(result["added_fraction"], dtype=float),
            "added_functions": int(result["added_functions"]),
            "dropped_functions": int(result["dropped_functions"]),
            "parent_shells": [tuple(shell) for shell in result["parent_shells"]],
            "added_shells": [tuple(shell) for shell in result["added_shells"]],
            "shift_derivatives": {
                name: np.asarray(values, dtype=float)
                for name, values in result["shift_derivatives"].items()
            },
        }, result)
    excited_hessian = result["excited_hessian"]
    if excited_hessian is not None:
        excited_hessian = {
            "state": int(excited_hessian["state"]),
            "omega_hessian": np.asarray(excited_hessian["omega_hessian"], dtype=float),
            "total_hessian": np.asarray(excited_hessian["total_hessian"], dtype=float),
            "permutation_asymmetry": float(excited_hessian["permutation_asymmetry"]),
            "frequencies_cm": np.asarray(excited_hessian["frequencies_cm"], dtype=float),
            "projected_cm": np.asarray(excited_hessian["projected_cm"], dtype=float),
            "converged": bool(excited_hessian["converged"]),
            "max_residual": float(excited_hessian["max_residual"]),
        }
    return _with_report({
        "energies": np.asarray(result["energies"], dtype=float),
        "energies_ev": np.asarray(result["energies_ev"], dtype=float),
        "oscillator_strengths": np.asarray(result["oscillator_strengths"], dtype=float),
        "oscillator_strengths_velocity": np.asarray(
            result["oscillator_strengths_velocity"], dtype=float
        ),
        "transition_dipoles": np.asarray(result["transition_dipoles"], dtype=float),
        "dominant": [
            [dict(entry) for entry in state_entries] for state_entries in result["dominant"]
        ],
        "method": result["method"],
        "spin": result["spin"],
        "unrestricted": bool(result["unrestricted"]),
        "time_odd_exchange": bool(result["time_odd_exchange"]),
        "n_occupied": int(result["n_occupied"]),
        "n_virtual": int(result["n_virtual"]),
        "n_occupied_beta": result["n_occupied_beta"],
        "n_virtual_beta": result["n_virtual_beta"],
        "excited_gradient": excited_gradient,
        "excited_hessian": excited_hessian,
    }, result)


def gks(numbers, positions, **kwargs):
    """Evaluate molecular or periodic spinor g-xTB in atomic units.

    Pass order=1 for the analytic gradient or order=2 for the analytic Hessian.
    Optional spin_rotations are (x, y, z, degrees) rows in atom order.
    Pass cell in bohr, pbc and kpoints for a full Gamma-centered Bloch mesh.
    With etemp in kelvin, the derivatives are of the fixed-number electronic
    free energy. Set spin_weights=True to project the determinant or the
    fixed-number Fermi sector onto total-spin multiplets.

    stress=True adds the analytic stress of a cell in Hartree/bohr^3. A
    molecule reports its dipole moment, and its Hessian brings
    frequencies_cm, ir_intensities (km/mol), polarizability (bohr^3) and the
    atomic polar tensors apt (3N, 3). The Hessian of a cell brings
    frequencies_cm. masses (amu) act on the modes only.

    follow_instabilities=True diagonalizes the second variation of the
    converged spinor and follows a negative direction to a lower stationary
    point. The result then has lowest_curvature and instabilities_followed.
    solvent selects ALPB and cpcmx / cpcmx_mode selects CPCM-X. With the
    post-SCF mode the dipole moment comes with the gradient, and the restoring
    part of the Hessian is the analytic Hessian of the self-consistent model
    differentiated in the strength of the free energy.
    """
    return _feature_call("gks", numbers, positions, **kwargs)

def gks_orbital_magnetization(numbers, positions, cell, **kwargs):
    """Projected orbital magnetization of a bulk spinor insulator.

    Positions and cell vectors are in bohr. The moment is normalized by
    primitive volume and reported in atomic units. Optional spin rotations
    choose the initial spin texture. The chemical potential is in Hartree
    inside the global gap and defaults to the midpoint. A full stationary
    spinor mesh at zero electronic temperature is required.
    """
    return _feature_call("gks_orbital_magnetization", numbers, positions, cell, **kwargs)


def roks(numbers, positions, **kwargs):
    """The ROKS reference of an open-shell molecule or cell and its ANALYTIC
    nuclear derivatives (theory sections 31.2, 31.2a, 31.2b, 31.9, 31.10).

    positions in BOHR; energies in HARTREE; gradient in Hartree/Bohr.
    ``uhf`` is the number of unpaired electrons (>= 1; default 2, the
    triplet) of the molecule or of the primitive cell. ``etemp`` selects the
    restricted Mermin functional (the energy is then the free energy).
    Keywords: charge, uhf, params, tolerance (the orbital gradient threshold,
    default 1e-9), the scf_* / mixer / etemp overrides, and

    * hessian: True adds the ANALYTIC Hessian and the harmonic frequencies,
      and for a molecule the IR intensities, the static polarizability and
      the atomic polar tensors. masses (amu) act on the modes only;
    * efield, solvent / solvent_params (ALPB), cpcmx / cpcmx_mode (CPCM-X):
      molecules only. In the post-SCF mode the restoring part of the Hessian
      is the analytic one of the self-consistent model differentiated in the
      strength of the free energy;
    * cell (bohr rows), pbc, kpoints: a reference on the full Gamma-centered
      mesh, normalized per primitive cell. stress=True adds the analytic
      stress, and the Hessian is that of cell-periodic displacements;
    * nn_model: a checkpoint. The gradient follows its parameter shifts. The
      Hessian, the stress and cells are refused with it.

    Returns a dict with 'energy' (total), 'energy_electronic',
    'uhf_energy_electronic', 'uhf_converged', 'entropy_term',
    'gradient' (N, 3), 'n_closed', 'n_open', 'cycles', 'converged',
    'max_residual', 'warnings', 'gradient_max', 'multiplier_asymmetry',
    and 'hessian' (None, or {'hessian' (3N, 3N) Eh/bohr^2 as computed,
    'frozen' (None for a cell), 'asymmetry', 'max_residual'}). A molecule
    adds 'dipole'; a Hessian adds 'frequencies_cm' and for a molecule
    'ir_intensities', 'polarizability' and 'apt'; a cell adds 'kpoint_grid',
    'bvk_replicas', 'translation_residual', 'energy_normalization' and
    'stress' when requested; a model adds 'nn_gradient_correction_max'.
    """
    result = _feature_call("roks", numbers, positions, **kwargs)
    result["gradient"] = _as_array(result["gradient"])
    hessian = result.get("hessian")
    if hessian is not None:
        hessian["hessian"] = _as_array(hessian["hessian"])
        if hessian["frozen"] is not None:
            hessian["frozen"] = _as_array(hessian["frozen"])
    return result


def mrsf(numbers, positions, **kwargs):
    """MRSF-TDA (mixed-reference spin-flip TDA) from the M_s = 1 ROKS triplet
    (theory section 31; MRSF-TDA, MRSF transition dipoles, the MRSF gradient, the ROKS/MRSF Hessians).

    ``uhf=0`` (the default) takes a SINGLET input -- a closed-shell molecule,
    or an open-shell singlet -- and runs it on the ROKS TRIPLET of the same
    electron count: its ground state is the S0 root (not the RHF), and the
    triplet roots are those of the same molecule. ``uhf=2`` takes the triplet
    itself; both inputs give the same states ('input_multiplicity' records
    which one was given, 'reference_multiplicity' is always 3). An odd
    electron count (a doublet, a quartet) has no triplet reference and is
    refused: doublets are outside MRSF.

    Keywords: charge, uhf, params, n_states (roots per channel, default 3), kernel
    ("covariant", the default with the exact Goldstone identity, or
    "exchange"), coupling ("mrsf", the published MRSF and the default, or
    "ci", the union-space CI coupling), gradient_state (None, or "S<k>" /
    "T<k>", 0-based within the channel: S0 is the lowest singlet),
    hessian_state (None, or a state label: its analytic Hessian, theory
    section 31.10), tolerance (the Davidson residual), the scf_* / mixer
    overrides, efield, solvent / solvent_params (ALPB), cpcmx / cpcmx_mode
    (CPCM-X), and cell with pbc for the states of a cell at Gamma.

    Returns a dict with 'channel', 'root', 'omega' / 'omega_ev' /
    'energy_electronic' / 'spin_squared' /
    'omega_without_antisymmetric_exchange' (n,), 'oscillator_strength' and
    'transition_dipole' (None for S0 and triplets), 'goldstone',
    'reference_energy_electronic', 'input_multiplicity',
    'reference_multiplicity', 'converged', 'messages', and 'gradient'
    (None, or {'state', 'energy', 'omega', 'gradient' (N, 3),
    'reference_gradient' (N, 3), 'z_iterations', 'z_residual', 'gap'}), and
    'hessian' (None, or {'state', 'energy', 'omega', 'hessian' (3N, 3N)
    Eh/bohr^2 as computed (not symmetrized), 'reference_hessian',
    'excitation_hessian', 'gradient' (N, 3), 'asymmetry', 'gap',
    'amplitude_residual', 'omega_gradient_mismatch',
    'reference_route_mismatch', 'kernel_frame_mismatch', 'warnings'}).
    A k mesh (use a supercell), divide and conquer, etemp > 0, NN shifts and
    quintets are typed refusals. The Hessian also refuses a root within
    1e-6 Eh of another root of its channel.
    """
    result = _feature_call("mrsf", numbers, positions, **kwargs)
    for key in (
        "omega",
        "omega_ev",
        "energy_electronic",
        "spin_squared",
        "omega_without_antisymmetric_exchange",
    ):
        result[key] = _as_array(result[key])
    gradient = result.get("gradient")
    if gradient is not None:
        gradient["gradient"] = _as_array(gradient["gradient"])
        gradient["reference_gradient"] = _as_array(gradient["reference_gradient"])
    hessian = result.get("hessian")
    if hessian is not None:
        for key in ("hessian", "reference_hessian", "excitation_hessian", "gradient"):
            hessian[key] = _as_array(hessian[key])
    return result


def nmr_spectrum(shieldings, fwhm_ppm=0.01, references=None, element=None,
                 start=None, stop=None, points=None):
    """Width-resolved Lorentzian spectrum from existing NMR shieldings.

    ``fwhm_ppm`` is the FULL width at half maximum in ppm. The auto grid
    has at least 32 intervals per width; a coarser explicit grid refuses.
    Each computed nucleus contributes one unit-area line. Finite ranges
    truncate tails. No isotope abundance, J splitting or relaxation model.
    ``references`` maps atomic numbers to reference shieldings in ppm;
    supply all selected elements or none. ``element`` selects an atomic number.
    """
    atoms = [a for a in shieldings["atoms"] if element is None or a["atomic_number"] == element]
    numbers = np.ascontiguousarray([a["atomic_number"] for a in atoms], dtype=np.int64)
    references = {} if references is None else {int(z): float(v) for z, v in references.items()}
    if references and any(int(z) not in references for z in numbers):
        raise ValueError("NMR references must cover every selected element")
    positions = np.ascontiguousarray([
        references[a["atomic_number"]] - a["sigma_iso_ppm"] if references
        else a["sigma_iso_ppm"] for a in atoms], dtype=np.float64)
    result = gxtb_rs.nmr_spectrum(positions, numbers, fwhm_ppm=float(fwhm_ppm),
                                  start=start, stop=stop, points=points)
    return {
        **result,
        "axis": "chemical shift" if references else "absolute shielding",
        "converged": shieldings.get("converged"),
        "warnings": list(shieldings.get("warnings", [])),
        "sticks_ppm": positions,
    }


def ecd_spectrum(ecd, fwhm=0.4, start=None, stop=None, points=2001,
                 profile="gaussian", gauge="length"):
    """Broaden an existing ``td_ecd`` result without another electronic solve.

    Grid and FWHM are in eV. Unit-area Gaussian/Lorentzian profiles retain
    signed rotatory strengths. ``delta_epsilon`` is in L/mol/cm and
    ``rotatory_density`` is in 10^-40 esu^2 cm^2 per eV. The companion
    wavelengths are coordinates, not a density per nm. Finite grids truncate
    tails; no renormalization or fit factor is applied.
    """
    if gauge not in ("length", "velocity"):
        raise ValueError("ECD gauge must be length or velocity")
    energy = np.ascontiguousarray(ecd["omega_ev"], dtype=np.float64)
    strength = np.ascontiguousarray(ecd[f"rotatory_{gauge}_cgs"], dtype=np.float64)
    if start is None:
        start = max(0.0, float(energy.min()) - 8.0 * fwhm) if energy.size else 0.0
    if stop is None:
        stop = float(energy.max()) + 8.0 * fwhm if energy.size else 10.0
    result = gxtb_rs.ecd_spectrum(energy, strength, fwhm=float(fwhm), start=float(start),
                                stop=float(stop), points=int(points), profile=profile)
    return {
        **result,
        "gauge": gauge,
        "converged": ecd.get("converged"),
        "max_residual": ecd.get("max_residual"),
        "warnings": list(ecd.get("warnings", [])),
    }


def vcd(numbers, positions, charge=0, uhf=0, params=None, origin=None,
        fwhm=10.0, start=0.0, stop=4000.0, points=2001,
        profile="lorentzian", **scf_conditions):
    """Analytic harmonic VCD sticks and a continuous spectrum (cm^-1).

    Positions and an explicit common origin are in bohr; the default origin
    is the reference centre of mass. The orbital AAT includes the nuclear
    effective-core term and self-consistent restricted or per-spin response.
    It uses a common-origin magnetic model; absolute strengths and finite
    basis origin dependence are experimental. Positive genuine fundamentals
    have ``rotatory_strength_cgs_1e44`` in 10^-44 esu^2 cm^2; rigid/imaginary
    modes have None and do not contribute to the broadened spectrum.
    """
    numbers = np.ascontiguousarray(numbers, dtype=np.int64)
    positions = np.ascontiguousarray(positions, dtype=np.float64)
    return gxtb_rs.vcd(numbers, positions, charge=int(charge), uhf=int(uhf),
                       params=parameter_argument(params), origin=origin,
                       fwhm=float(fwhm), start=float(start), stop=float(stop),
                       points=int(points), profile=profile, **scf_conditions)


def td_ecd(
    numbers,
    positions,
    charge=0,
    uhf=0,
    params=None,
    n_states=5,
    method="tda",
    triplets=False,
    tolerance=None,
    origin=None,
    efield=None,
    scf_max_cycles=None,
    scf_energy_tol=None,
    scf_density_tol=None,
    scf_residual_tol=None,
    mixer=None,
    keep_degenerate_state=False,
    saddle_check=None,
    descend_saddle=False,
    etemp=None,
    solvent=None,
    solvent_params=None,
    cpcmx=None,
    cpcmx_mode=None,
    nn_model=None,
    time_odd_exchange=False,
):
    """ECD rotatory strengths of the TD excited states, in BOTH gauges.

    ``R = Im(<0|mu|n>.<n|m|0>)`` with ``mu = -r`` and ``m = -L/2c``, referred
    to ONE global gauge origin (``origin``, in BOHR, default the coordinate
    origin). Positions are in BOHR. Molecules only: a crystal has no such
    origin. ``td_ecd_giao`` with ``cell`` and ``kpoints`` serves it.

    ``rotatory_velocity*`` is INDEPENDENT of ``origin``; ``rotatory_length*``
    is not, and shifts by ``+(1/2c) d.(e x w)`` for a shift ``e``. The
    ``gauge_ratio`` column (velocity/length) is a BASIS diagnostic --
    the two gauges agree only in a complete basis -- and is
    ``[experimental]``, never a gate.

    ``nn_model`` (a GXNN checkpoint path) takes the states of the NN-xTB
    functional.

    ``time_odd_exchange=True`` takes the states of :func:`excitations` with
    the same option.

    Returns
    -------
    dict
        'omega' (Hartree), 'omega_ev', 'wavelength_nm',
        'rotatory_length', 'rotatory_velocity'            : (n,) atomic units
        'rotatory_length_cgs', 'rotatory_velocity_cgs'    : (n,) 1e-40 esu^2 cm^2
        'oscillator_strength', 'oscillator_strength_velocity' : (n,)
        'electric_dipole', 'magnetic_dipole', 'velocity_dipole' : (n, 3) a.u.
                      ('magnetic_dipole' is the IMAGINARY part of <n|m|0>)
        'gauge_ratio' : list of float or None (None below the spectrum floor)
        'origin' (3,), 'au_to_cgs_1e40', 'method', 'spin', 'unrestricted',
        'excitation_space_dim', 'manifold_complete',
        'sum_rotatory_length', 'max_abs_rotatory_length', 'messages'
        plus the design §2.2 report: 'converged', 'max_residual', 'warnings'
    """
    numbers = np.ascontiguousarray(numbers, dtype=np.int64)
    positions = np.ascontiguousarray(positions, dtype=np.float64)
    efield_arg = None if efield is None else [float(c) for c in efield]
    origin_arg = None if origin is None else [float(c) for c in origin]
    result = gxtb_rs.td_ecd(
        numbers,
        positions,
        charge=int(charge),
        uhf=int(uhf),
        params=parameter_argument(params),
        n_states=int(n_states),
        method=str(method),
        triplets=bool(triplets),
        tolerance=None if tolerance is None else float(tolerance),
        origin=origin_arg,
        efield=efield_arg,
        scf_max_cycles=None if scf_max_cycles is None else int(scf_max_cycles),
        scf_energy_tol=None if scf_energy_tol is None else float(scf_energy_tol),
        scf_density_tol=None if scf_density_tol is None else float(scf_density_tol),
        scf_residual_tol=None if scf_residual_tol is None else float(scf_residual_tol),
        mixer=None if mixer is None else str(mixer),
        keep_degenerate_state=bool(keep_degenerate_state),
        saddle_check=saddle_check,
        descend_saddle=bool(descend_saddle),
        etemp=etemp,
        solvent=None if solvent is None else str(solvent),
        solvent_params=(
            None if solvent_params is None else str(solvent_params)
        ),
        cpcmx=None if cpcmx is None else str(cpcmx),
        cpcmx_mode=None if cpcmx_mode is None else str(cpcmx_mode),
        nn_model=None if nn_model is None else str(nn_model),
        time_odd_exchange=bool(time_odd_exchange),
    )
    out = {
        "omega": np.asarray(result["omega"], dtype=np.float64),
        "omega_ev": np.asarray(result["omega_ev"], dtype=np.float64),
        "wavelength_nm": np.asarray(result["wavelength_nm"], dtype=np.float64),
        "rotatory_length": np.asarray(result["rotatory_length"], dtype=np.float64),
        "rotatory_velocity": np.asarray(result["rotatory_velocity"], dtype=np.float64),
        "rotatory_length_cgs": np.asarray(result["rotatory_length_cgs"], dtype=np.float64),
        "rotatory_velocity_cgs": np.asarray(result["rotatory_velocity_cgs"], dtype=np.float64),
        "oscillator_strength": np.asarray(result["oscillator_strength"], dtype=np.float64),
        "oscillator_strength_velocity": np.asarray(result["oscillator_strength_velocity"], dtype=np.float64),
        "electric_dipole": np.asarray(result["electric_dipole"], dtype=np.float64),
        "magnetic_dipole": np.asarray(result["magnetic_dipole"], dtype=np.float64),
        "velocity_dipole": np.asarray(result["velocity_dipole"], dtype=np.float64),
        "origin": np.asarray(result["origin"], dtype=np.float64),
        "gauge_ratio": [
            None if value is None else float(value) for value in result["gauge_ratio"]
        ],
        "au_to_cgs_1e40": float(result["au_to_cgs_1e40"]),
        "method": result["method"],
        "spin": result["spin"],
        "unrestricted": bool(result["unrestricted"]),
        "time_odd_exchange": bool(result["time_odd_exchange"]),
        "excitation_space_dim": int(result["excitation_space_dim"]),
        "manifold_complete": bool(result["manifold_complete"]),
        "sum_rotatory_length": float(result["sum_rotatory_length"]),
        "max_abs_rotatory_length": float(result["max_abs_rotatory_length"]),
        "messages": list(result["messages"]),
    }
    return _with_report(out, result)


def polarizability(
    numbers,
    positions,
    charge=0,
    uhf=0,
    params=None,
    efield=None,
    scf_max_cycles=None,
    scf_energy_tol=None,
    scf_density_tol=None,
    scf_residual_tol=None,
    mixer=None,
    keep_degenerate_state=False,
    saddle_check=None,
    descend_saddle=False,
    etemp=None,
    solvent=None,
    solvent_params=None,
    response_max_iterations=None,
    response_tolerance=None,
    response_accept_residual=None,
    response_divergence_factor=None,
    response_min_denominator=None,
    response_preconditioner_floor=None,
    magnetic_field=None,
    cpcmx=None,
    cpcmx_mode=None,
    nn_model=None,
    *,
    diffuse=False,
    memory_limit_mib=None,
):
    """Static dipole polarizability via CPHF/UCPHF linear response.

    positions are in BOHR; the tensor is in atomic units (Bohr**3). Returns a
    dict with 'tensor' (3, 3), 'isotropic' and the design §2.2 convergence report:
    'converged', 'max_residual' (worst relative CG residual over the three
    field solves) and 'warnings'. A three-component magnetic_field in Gaussian
    atomic units selects the complex finite-field SCF reference.
    Static post-SCF CPCM-X includes the restoring response for real collinear
    references with integer or thermal occupations.

    ``diffuse=True`` takes the response from added diffuse functions, without
    two-electron integrals, on the unchanged g-xTB ground state (isolated
    closed-shell molecules of H, C, N and O in the gas phase). The result then
    also has 'added_functions' and 'dropped_functions'. ``memory_limit_mib``
    bounds its matrices; the default is the memory that the system reports as
    available. See docs/diffuse-response.md.

    ``nn_model`` (a GXNN checkpoint path) takes the response of the NN-xTB
    functional.

    The six ``response_*`` keywords are the design §2.2 solver controls -- cap
    (500), CG stop ``tolerance`` (1e-10), ``accept_residual`` (1e-6, the
    largest relative residual a caller will USE rather than refuse),
    ``divergence_factor`` (1e6, the non-SPD guard), ``min_denominator``
    (1e-3 Eh, the degeneracy screen) and ``preconditioner_floor`` (1e-10 Eh,
    the Jacobi floor and the propagator's degenerate-pair cutoff). See
    "The response-solver keywords" in docs/interfaces.md for the full table.
    Omitting one keeps its default BIT-FOR-BIT.
    ``response_max_iterations`` caps the CG loop (default 500) and
    exists so the convergence-report policy is testable from Python: at 1 the
    tensor is still returned, 'converged' is False, and every
    ``WARNING [cpscf]`` line is in 'warnings' AND raised as a Python warning.
    Lower a threshold only for that.
    """
    numbers = np.ascontiguousarray(numbers, dtype=np.int64)
    positions = np.ascontiguousarray(positions, dtype=np.float64)
    efield_arg = None if efield is None else [float(c) for c in efield]
    if cpcmx is not None:
        warnings.warn(CPCMX_PROVENANCE, stacklevel=2)
    result = gxtb_rs.polarizability(
        numbers,
        positions,
        charge=int(charge),
        uhf=int(uhf),
        params=parameter_argument(params),
        efield=efield_arg,
        magnetic_field=(None if magnetic_field is None else [float(c) for c in magnetic_field]),
        scf_max_cycles=None if scf_max_cycles is None else int(scf_max_cycles),
        scf_energy_tol=None if scf_energy_tol is None else float(scf_energy_tol),
        scf_density_tol=None if scf_density_tol is None else float(scf_density_tol),
        scf_residual_tol=None if scf_residual_tol is None else float(scf_residual_tol),
        mixer=None if mixer is None else str(mixer),
        keep_degenerate_state=bool(keep_degenerate_state),
        saddle_check=saddle_check,
        descend_saddle=bool(descend_saddle),
        etemp=etemp,
        solvent=None if solvent is None else str(solvent),
        solvent_params=(
            None if solvent_params is None else str(solvent_params)
        ),
        cpcmx=None if cpcmx is None else str(cpcmx),
        cpcmx_mode=None if cpcmx_mode is None else str(cpcmx_mode),
        diffuse=bool(diffuse),
        memory_limit_mib=None if memory_limit_mib is None else int(memory_limit_mib),
        response_max_iterations=(
            None if response_max_iterations is None else int(response_max_iterations)
        ),
        response_tolerance=(
            None if response_tolerance is None else float(response_tolerance)
        ),
        response_accept_residual=(
            None if response_accept_residual is None else float(response_accept_residual)
        ),
        response_divergence_factor=(
            None
            if response_divergence_factor is None
            else float(response_divergence_factor)
        ),
        response_min_denominator=(
            None if response_min_denominator is None else float(response_min_denominator)
        ),
        response_preconditioner_floor=(
            None
            if response_preconditioner_floor is None
            else float(response_preconditioner_floor)
        ),
        nn_model=None if nn_model is None else str(nn_model),
    )
    out = {
        "tensor": np.asarray(result["tensor"], dtype=float),
        "isotropic": float(result["isotropic"]),
    }
    if diffuse:
        out["added_functions"] = result["added_functions"]
        out["dropped_functions"] = result["dropped_functions"]
    return _with_report(out, result)


def frequencies(
    numbers,
    positions,
    charge=0,
    uhf=0,
    params=None,
    efield=None,
    step_bohr=5.0e-3,
    method="analytic",
    scf_max_cycles=None,
    scf_energy_tol=None,
    scf_density_tol=None,
    scf_residual_tol=None,
    mixer=None,
    keep_degenerate_state=False,
    saddle_check=None,
    descend_saddle=False,
    etemp=None,
    solvent=None,
    solvent_params=None,
    cpcmx=None,
    cpcmx_mode=None,
    cell=None,
    pbc=None,
    masses=None,
    nn_model=None,
):
    """Harmonic vibrational frequencies in cm^-1 (mass-weighted diagonalization
    of the Hessian; ``method`` selects 'numerical' or 'analytic' exactly as in
    :func:`hessian`).

    positions are in BOHR. Returns a (3N,) float ndarray, ascending; negative
    entries are imaginary modes (reported, never dropped). The translations/
    rotations are projected out (Eckart) and appear as EXACT zeros -- six for a
    nonlinear molecule, five linear, three for a single atom -- never identified
    by being small; :func:`vibrational_spectra` returns the per-mode
    ``rigid_body`` flag when you need to tell them apart. cm^-1 is
    unit-system independent, so the
    same values come out of the native and ASE interfaces. Expensive (builds the
    Hessian) -- request only when needed. The
    ``scf_max_cycles``/``scf_energy_tol``/``scf_density_tol``/``scf_residual_tol``
    kwargs override the SCC convergence controls (None keeps the defaults).
    """
    numbers = np.ascontiguousarray(numbers, dtype=np.int64)
    positions = np.ascontiguousarray(positions, dtype=np.float64)
    efield_arg = None if efield is None else [float(c) for c in efield]
    freqs = gxtb_rs.frequencies(
        numbers,
        positions,
        cell=None if cell is None else np.ascontiguousarray(cell, dtype=np.float64),
        pbc=pbc,
        masses=masses,
        nn_model=nn_model,
        charge=int(charge),
        uhf=int(uhf),
        params=parameter_argument(params),
        step_bohr=float(step_bohr),
        efield=efield_arg,
        method=str(method),
        scf_max_cycles=None if scf_max_cycles is None else int(scf_max_cycles),
        scf_energy_tol=None if scf_energy_tol is None else float(scf_energy_tol),
        scf_density_tol=None if scf_density_tol is None else float(scf_density_tol),
        scf_residual_tol=None if scf_residual_tol is None else float(scf_residual_tol),
        mixer=None if mixer is None else str(mixer),
        keep_degenerate_state=bool(keep_degenerate_state),
        saddle_check=saddle_check,
        descend_saddle=bool(descend_saddle),
        etemp=etemp,
        cpcmx=cpcmx,
        cpcmx_mode=cpcmx_mode,
        solvent=None if solvent is None else str(solvent),
        solvent_params=(
            None if solvent_params is None else str(solvent_params)
        ),
    )
    return np.asarray(freqs, dtype=float)


def vibrational_spectra(
    numbers,
    positions,
    charge=0,
    uhf=0,
    params=None,
    ir=True,
    raman=False,
    step_bohr=5.0e-3,
    field_step=2.0e-3,
    efield=None,
    method="analytic",
    scf_max_cycles=None,
    scf_energy_tol=None,
    scf_density_tol=None,
    scf_residual_tol=None,
    mixer=None,
    keep_degenerate_state=False,
    saddle_check=None,
    descend_saddle=False,
    etemp=None,
    solvent=None,
    solvent_params=None,
    masses=None,
    *,
    nn_model=None,
    response_max_iterations=None,
    response_tolerance=None,
    response_accept_residual=None,
    response_divergence_factor=None,
    response_min_denominator=None,
    response_preconditioner_floor=None,
    cpcmx=None,
    cpcmx_mode=None,
    diffuse=False,
    memory_limit_mib=None,
):
    """Harmonic normal modes with IR intensities and/or Raman activities.

    Positions are in bohr. ``method`` selects the Hessian engine ('analytic'
    by default, or 'numerical'). ``ir=True`` returns the atomic polar tensor
    and IR intensities in km/mol. The analytic tensor includes molecular
    occupation response at positive ``etemp``. ``field_step`` is the electric
    displacement in atomic units for the field-difference APT.

    ``raman=True`` returns dalpha/dR, Raman activities in A^4/amu, and
    depolarization ratios. The fixed-basis analytic route includes a static
    electric bias and isothermal occupation response. It uses nine solves
    for closed-shell gas phase or ALPB and for thermal gas-phase open shells.
    Integer-occupation gas-phase open shells use 3N+3 coupled solves.
    When the geometry-difference route applies, ``step_bohr`` sets its
    displacement and ``warnings`` records the reason.

    ``diffuse=True`` takes dalpha/dR from a response with added diffuse
    functions, without two-electron integrals; the modes and the IR
    intensities do not change. It needs ``raman=True`` and an isolated
    closed-shell molecule of H, C, N and O in the gas phase.
    ``memory_limit_mib`` bounds its matrices. See docs/diffuse-response.md.

    ``nn_model`` (a GXNN checkpoint path) puts everything on the NN-xTB
    energy: its analytic Hessian, and dmu/dR and dalpha/dR as differences over
    geometries displaced by ``step_bohr``, the parameter shifts predicted again
    at each. Closed shell, gas phase, no field.

    Returns
    -------
    dict
        'frequencies_cm'       : (3N,) cm^-1 ascending (negative = imaginary).
                                 The rigid-body rows are EXACTLY 0.0 (Eckart
                                 projection) and flagged by 'rigid_body';
                                 they are never identified by being small
        'rigid_body'           : (3N,) bool, True on the projected
                                 translation/rotation rows
        'rigid_body_rank'      : 3 translations plus rotations permitted by
                                 the geometry and the applied field
        'rigid_body_rank_gap'  : sigma(kept)/sigma(dropped) behind that rank
        'projected_norm'       : ||P A P||_F removed by the projection
        'coupling_norm'        : ||(1-P) A P||_F, Weyl bound on any genuine
                                 frequency shift the projection could cause
        'hessian_asr_residual' : translational sum-rule residual of the raw
                                 Cartesian Hessian
        'hessian_antisymmetry' : max |H_ab - H_ba| MEASURED before the engine
                                 symmetrized, or None when built from a bare
                                 matrix. None is UNKNOWN, not zero
        'modes'                : (3N, 3N) mass-weighted orthonormal
                                 eigenvectors, row k = mode k
        'ir_intensities'       : (3N,) km/mol, or None
        'raman_activities'     : (3N,) A^4/amu, or None
        'raman_depolarization' : (3N,), or None
        'apt'                  : (3N, 3) dmu/dR in a.u. (e), or None
        'dalpha_dr'            : (3N, 3, 3) in a.u. (Bohr**2), or None
        'hessian'              : (3N, 3N) Eh/Bohr**2
        'apt_provenance'       : route of the dipole geometry derivative,
                                 including analytic finite-temperature response
        'dalpha_dr_provenance' : route of the polarizability geometry derivative
    """
    numbers = np.ascontiguousarray(numbers, dtype=np.int64)
    positions = np.ascontiguousarray(positions, dtype=np.float64)
    efield_arg = None if efield is None else [float(c) for c in efield]
    result = gxtb_rs.vibrational_spectra(
        numbers,
        positions,
        masses=masses,
        nn_model=None if nn_model is None else str(nn_model),
        charge=int(charge),
        uhf=int(uhf),
        params=parameter_argument(params),
        ir=bool(ir),
        raman=bool(raman),
        step_bohr=float(step_bohr),
        field_step=float(field_step),
        response_max_iterations=response_max_iterations,
        response_tolerance=response_tolerance,
        response_accept_residual=response_accept_residual,
        response_divergence_factor=response_divergence_factor,
        response_min_denominator=response_min_denominator,
        response_preconditioner_floor=response_preconditioner_floor,
        efield=efield_arg,
        method=str(method),
        scf_max_cycles=None if scf_max_cycles is None else int(scf_max_cycles),
        scf_energy_tol=None if scf_energy_tol is None else float(scf_energy_tol),
        scf_density_tol=None if scf_density_tol is None else float(scf_density_tol),
        scf_residual_tol=None if scf_residual_tol is None else float(scf_residual_tol),
        mixer=None if mixer is None else str(mixer),
        keep_degenerate_state=bool(keep_degenerate_state),
        saddle_check=saddle_check,
        descend_saddle=bool(descend_saddle),
        etemp=etemp,
        solvent=None if solvent is None else str(solvent),
        solvent_params=(
            None if solvent_params is None else str(solvent_params)
        ),
        cpcmx=None if cpcmx is None else str(cpcmx),
        cpcmx_mode=None if cpcmx_mode is None else str(cpcmx_mode),
        diffuse=bool(diffuse),
        memory_limit_mib=None if memory_limit_mib is None else int(memory_limit_mib),
    )
    return _with_report(
        {
            **result,
            "frequencies_cm": np.asarray(result["frequencies_cm"], dtype=float),
            "modes": np.asarray(result["modes"], dtype=float),
            "ir_intensities": _as_array(result["ir_intensities"]),
            "raman_activities": _as_array(result["raman_activities"]),
            "raman_depolarization": _as_array(result["raman_depolarization"]),
            "apt": _as_array(result["apt"]),
            "dalpha_dr": _as_array(result["dalpha_dr"]),
            "hessian": np.asarray(result["hessian"], dtype=float),
        },
        result,
    )

# ===========================================================================
# the design notes 11c the surface-wiring backlog -- one native wrapper per implemented feature.
#
# These are thin: they normalise the array arguments, resolve the parameter
# directory the same way the rest of this module does, and convert the nested
# lists the extension returns for rank-3/4 tensors into numpy arrays. The
# physics, the thresholds and the warnings all live in the Rust library, so the
# CLI, these functions and the ASE calculator cannot disagree.
#
# EVERY dict that comes back from a feature backed by a library report carries
# 'messages' (what the CLI prints, in order) and 'warnings' (the subset that
# crossed a threshold). READ 'warnings'. They are not decoration: the phonon
# band report can WITHHOLD the Gamma LO-TO term, TOEC can tell you the analytic
# stress is not integrable, and VPT2 can tell you the fundamentals it just
# printed are invalid.
# ===========================================================================


def hyperpolarizability(numbers, positions, **kwargs):
    """Molecular first hyperpolarizability beta (a.u.).

    For a frequency-dependent process, omega and omega_2 are in Hartree.
    A positive damping width per incident field selects causal response.
    The absorptive components are returned in tensor_imaginary.
    At finite electronic temperature, an undamped static request refills
    occupations at fixed electron count. Off resonance, the undamped
    collisionless route preserves the density eigenvalues, including at zero
    signed frequency sums.

    The ordinary integer-occupation static route uses symmetric 2n+1
    assembly. This molecular calculation supports collinear open shells,
    a static bias, fixed neural-network parameters and self-consistent CPCM-X.
    The undamped static post-SCF CPCM-X route uses analytic Taylor derivatives
    of the restoring free energy for real collinear references with integer
    or thermal occupations.
    A finite frequency or damping selects the derivative of the time-averaged
    restoring free energy.
    ``field_step`` is still validated and 'route' is still reported, because
    both are part of the contract. Keywords: charge, uhf, params, field_step,
    efield, nn_model, the scf_* / mixer / etemp overrides, solvent /
    solvent_params and cpcmx / cpcmx_mode. ``nn_model`` is EXACT here: beta is a pure field
    derivative and the NN parameter shifts do not depend on the field, so
    d(shift)/dF = 0. ``time_odd_exchange=True`` adds the time-odd exchange
    kernel (A-B) = Delta + K^- (undamped, zero electronic temperature, off by
    default); the static process then uses the dynamic driver.

    Returns a dict with 'tensor' (3, 3, 3), 'max_abs', 'vector_z',
    'permutation_asymmetry' (beta is exactly index-symmetric, so this IS the
    error bar -- ~1e-16 analytic, the truncation error on the fallback),
    'max_cg_residual', 'field_step' (0.0 on the analytic route), 'route',
    'solve_count', 'provenance' and the design §2.2 report
    'converged' / 'warnings'.
    """
    result = _feature_call("hyperpolarizability", numbers, positions, **kwargs)
    result["tensor"] = _as_array(result["tensor"])
    if "tensor_imaginary" in result:
        result["tensor_imaginary"] = _as_array(result["tensor_imaginary"])
    return result


def second_hyperpolarizability(numbers, positions, **kwargs):
    """Second hyperpolarizability gamma(-w_sigma; w1, w2, w3) (a.u.). Molecular.

    ONE object at four sets of arguments, which is why there is one function:
    ``process="static"`` (the default) is gamma(0; 0, 0, 0), ``"thg"`` is
    third-harmonic generation gamma(-3w; w, w, w), ``"kerr"`` is the optical
    Kerr effect gamma(-w; w, w, -w) and ``"dc-kerr"`` is the electro-optical
    gamma(-w; w, 0, 0). The static arguments reproduce the static route BIT
    FOR BIT. ``omega`` is a MAGNITUDE in Hartree (the
    process fixes the signs) and is required for every process but
    ``"static"``, which refuses one.

    ACCURACY: the static limit is EXACT (bit-identical to the static route);
    at finite frequency every leg enters through its SIGNED response
    U(+-w) = Z +- w Delta^-1 Z and every pair with its odd sector (theory
    24.10, signed dynamic-response legs), and the tensor agrees with an independent alpha(w)
    field-difference oracle to the same floor as the static one on water
    (before signed dynamic-response legs it drifted as w**2: 2.9e-3 relative at w = 0.04 Eh).

    Without damping, the solver checks the legs and pairs against the lowest
    excitation. A positive damping width in Hartree selects causal response.
    The real and imaginary components are returned in tensor and
    tensor_imaginary, with the width in damping.
    At finite electronic temperature, an undamped static request refills
    occupations at fixed electron count. Off resonance, the undamped
    collisionless route preserves the density eigenvalues, including at zero
    signed frequency sums.
    Self-consistent CPCM-X includes its nonlinear restoring density kernels.
    The undamped static post-SCF CPCM-X route adds analytic Taylor derivatives
    of the restoring free energy for real collinear references, including
    thermal occupations at fixed spin particle numbers.
    A finite frequency or damping selects the derivative of the time-averaged
    restoring free energy.

    Keywords: charge, uhf, params, process, omega, damping, efield, the scf_*
    / mixer / etemp overrides, solvent / solvent_params, cpcmx / cpcmx_mode
    and time_odd_exchange (adds the time-odd exchange kernel
    (A-B) = Delta + K^-; undamped, zero electronic temperature, off by
    default).

    Returns a dict with 'tensor' (3, 3, 3, 3), 'process', 'label' (the
    standard notation with the numbers in it), 'input_frequencies',
    'omega_sigma', 'leg_frequencies', 'pair_frequencies', 'max_abs',
    'isotropic_average', 'solve_count', 'lowest_excitation',
    'resonance_margin', 'intrinsic_asymmetry' (a GATE: the three INPUT legs
    permuted with their frequencies, which the assembly imposes),
    'overall_permutation_residual' (the LOSSLESS overall permutation symmetry,
    which the assembly does NOT impose -- MEASURED, not gated, an exact zero
    when the arguments give nothing to compare, and an OPEN QUESTION on the
    Kerr arguments where it grows as w**2), 'kleinman_dispersion' (NOT an
    error at finite frequency -- it measures how much the tensor depends on
    which leg carries which frequency), 'provenance' and the design §2.2 report
    'converged' / 'warnings'.
    """
    result = _feature_call("second_hyperpolarizability", numbers, positions, **kwargs)
    result["tensor"] = _as_array(result["tensor"])
    if "tensor_imaginary" in result:
        result["tensor_imaginary"] = _as_array(result["tensor_imaginary"])
    return result


def anharmonic(numbers, positions, **kwargs):
    """Molecular cubic force constants and VPT2 fundamentals (EXPERIMENTAL).

    Includes the equilibrium J=0 Coriolis contribution in the force-field
    mode basis. ``coriolis_x_matrix`` and ``coriolis_zero_point_cm`` retain it
    separately. For a nonlinear molecule, ``watson_zero_point_cm`` is the
    equilibrium quantum kinetic contribution to the ZPE, in cm⁻¹. For a
    linear molecule the field is ``None``. ``excluded_frequencies_cm``
    lists genuine modes removed by the requested floor. The ZPE includes
    the potential ground-state constant. ``polyads`` reports vibrational
    levels relative to the ground state. ``resonant_quartic`` lists the
    additional fourth derivatives used by the Fermi and Darling–Dennison
    treatment. Each entry has four zero-based mode indices and a value in
    Eh/(amu²·bohr⁴).

    Keywords: charge, uhf, params, mode_step, richardson,
    minimum_frequency_cm, include_quartic, route, efield, the scf_* overrides
    and solvent / solvent_params / cpcmx / cpcmx_mode.

    'route' selects 'analytic' (the default) or 'mode-differenced'; the
    returned 'route' is the one that RAN. It is also the statement of which
    fourth derivative VPT2 consumed. On 'analytic', 'route_label' names the
    analytic method, including spin-coupled nuclear Taylor polarization for
    open-shell self-consistent CPCM-X. On 'mode-differenced' the quartic
    input is a second difference of the analytic Hessian.

    'resonances' names the selected near-degenerate transfers. 'polyads'
    gives the corresponding eigenvalues in cm^-1 and occupation amplitudes.
    'permutation_asymmetry' measures the cubic tensor's permutation residual.
    At finite field a linear molecule must be aligned at an internal
    minimum. The modes include the two librations and 'coriolis_applied'
    is false because the kinetic model uses field-fixed Cartesian coordinates.
    """
    result = _feature_call("anharmonic", numbers, positions, **kwargs)
    for key in ("frequencies_cm", "cubic", "quartic", "harmonic_cm", "fundamental_cm",
                "x_matrix"):
        result[key] = _as_array(result[key])
    return result


def optimize_periodic(numbers, positions, cell, **kwargs):
    """Relax a periodic structure (the design notes 11c). Periodic.

    ``relax_cell=False`` (the default) moves the atoms inside the input cell
    and converges on ``max|F| <= max_force`` (Eh/bohr, default 1e-4);
    ``relax_cell=True`` relaxes atoms AND cell through the unit-cell filter and
    additionally requires ``max|sigma| <= max_stress`` (Eh/bohr**3, default
    1e-5). A finite ``etemp`` is refused: the occupation response of a smeared
    reference is in neither the force nor the stress.

    Keywords: charge, uhf, params, relax_cell, max_force, max_stress,
    max_iterations, initial_step, cell_factor, strain_step, pbc, nn_model (relax
    on the NN-xTB energy of that checkpoint) and the scf_* overrides. Returns 'positions' and 'cell' in BOHR, 'gradient', 'stress',
    'energy', 'converged', 'iterations', 'max_force', 'max_stress',
    'relax_cell' and the per-iteration 'history'.

    ``kpoints=(n1, n2, n3)`` (0.4.1): the property on that Gamma-centred k grid,
    computed as the n1 x n2 x n3 Born-von-Karman supercell at Gamma (the folding
    identity); extensive results are per primitive cell, and 'kpoints' / 'cells'
    in the result say what ran.
    """
    result = _feature_call("optimize_periodic", numbers, positions, cell, **kwargs)
    for key in ("positions", "cell", "gradient", "stress"):
        result[key] = _as_array(result[key])
    return result


def phonons(numbers, positions, cell, **kwargs):
    """Phonon frequencies at every commensurate q of a BvK torus. Periodic.

    ONE analytic supercell Hessian, exact on that grid. Keywords: replication
    (n1, n2, n3), charge, uhf, params and the scf_* overrides. Returns
    'q_points' (nq, 3), 'frequencies_cm' (nq, 3*nat), 'eigenvectors'
    (nq, 3*nat, 3*nat, 2) and the ASR / translation-invariance residuals.

    'eigenvectors[i][m]' is the complex MASS-WEIGHTED polarization vector of
    mode m at q_points[i], last axis (re, im), normalized to sum |e|^2 = 1.
    The overall PHASE IS ARBITRARY and within a DEGENERATE multiplet only the
    span is defined -- compare such a set by projection, never vector against
    vector. 'vectors_table' carries the same data as self-describing text.
    """
    result = _feature_call("phonons", numbers, positions, cell, **kwargs)
    for key in ("q_points", "frequencies_cm", "eigenvectors"):
        result[key] = _as_array(result[key])
    return result


def phonon_band(numbers, positions, cell, path, **kwargs):
    """Interpolated phonon dispersion along a q path (Gonze-Lee split).

    ``path`` is a fractional-coordinate spec, ``"0,0,0:0.5,0,0"``, or any
    sequence of (q1, q2, q3) triples. Keywords: replication,
    points_per_segment, nac ('report' / 'approx-mulliken' / 'replace:FILE'),
    epsilon, charge, uhf, params and the scf_* overrides.

    A non-positive 'fitted_amplitude' withholds the Gamma LO-TO term in
    'approx-mulliken' mode. In 'replace:FILE' mode, the supplied correction
    sets the Gamma limit and the fit diagnoses the off-site dipole model.
    Read 'warnings' and 'dipole_r_squared' when judging the interpolation.

    'path_breaks' contains zero-based starts of new lines at directional
    Gamma limits. A break keeps both frequencies at the shared distance
    and separates the two lines in 'table' with a blank row.
    """
    if not isinstance(path, str):
        path = ":".join(",".join(repr(float(c)) for c in vertex) for vertex in path)
    result = _feature_call(
        "phonon_band", numbers, positions, cell, path=path, **kwargs
    )
    for key in (
        "distances",
        "q_points",
        "frequencies_cm",
        "eigenvectors",
        "born_charges",
        "dielectric",
    ):
        result[key] = _as_array(result[key])
    for key in ("q_points", "frequencies_cm", "eigenvectors"):
        result["grid"][key] = _as_array(result["grid"][key])
    return result


def born_charges(numbers, positions, cell, **kwargs):
    """Born effective charges of the primitive cell (nat, 3, 3), in e. Periodic.

    ``source`` selects WHICH Z*, and the two are DIFFERENT OBJECTS rather than
    two estimates of one number:

    * ``source='model'`` (the DEFAULT, and what this function has always
      returned): Z_model = static Mulliken + the supercell-CPHF charge-flow
      term. This is what ``--nac`` and ASE's ``born_effective_charges``
      property consume. Keys: 'born' (the acoustic-sum-rule projected set),
      'raw_tensors' (before projection), 'asr_removed' (the difference),
      'static_charges', 'charge_conservation_residual'.
    * ``source='dfpt'``: the FIRST-PRINCIPLES d/dk response of design section 6 --
      one response solve per primitive degree of freedom, contracted with the
      field operator. Keys: 'tensors', 'frozen' (the same with the solved
      orbital response zeroed -- the distance between the two is what an
      implementation without a response would silently omit), 'ionic',
      'sum_rule_residual', 'grid_residue', 'response_size', 'iterations',
      'provenance', 'messages'.

    Both carry 'source', 'replication', 'converged', 'max_residual' and
    'warnings'. Other keywords: replication, charge, uhf, params, the scf_*
    overrides and (dfpt only) response_max_iterations.

    A converged DFPT calculation reports 'Analytic' provenance, including
    the periodic AES contribution. The DIAG_PERIODIC_AES_FR_FD diagnostic
    reports 'FiniteDifference' when it uses cell-preserving differences for
    the AES part of the F_R columns.
    """
    result = _feature_call("born_charges", numbers, positions, cell, **kwargs)
    for key in ("born", "raw_tensors", "static_charges", "tensors", "frozen", "ionic"):
        if key in result:
            result[key] = _as_array(result[key])
    return result


def dielectric_tensor(numbers, positions, cell, **kwargs):
    """FIRST-PRINCIPLES high-frequency dielectric tensor eps_inf (3, 3). Periodic.

    The d/dk-DFPT route of design section 6: three field response solves give the
    cell polarizability alpha^cell (bohr**3), and
    eps_inf = 1 + (4*pi/V) alpha^cell.

    NOT the phonon band path's eps_inf. ``phonon_band(epsilon=...)`` / the
    CLI's ``--nac-epsilon`` take eps_inf as an INPUT from you and do NOT
    consume this tensor; the two are unrelated in v0.4.0.

    eps_inf converges to its dense-k limit in ``replication``, not in the SCF's
    own k grid (measured on NaCl: 95 at [1,1,1], 12 at [3,1,1]), so
    'replication' travels with the result.

    Keys: 'epsilon_infinity', 'polarizability', 'volume', 'replication',
    'asymmetry' (|eps - eps^T|), 'minimum_eigenvalue' (of the symmetrized
    tensor), 'operator_hermiticity', 'real_space_imaginary', 'boundary',
    'iterations', 'provenance', 'converged', 'max_residual', 'messages',
    'warnings'. Keywords: replication, charge, uhf, params,
    response_max_iterations and the scf_* overrides.
    """
    result = _feature_call("dielectric_tensor", numbers, positions, cell, **kwargs)
    for key in ("epsilon_infinity", "polarizability"):
        result[key] = _as_array(result[key])
    return result


def dielectric_at_q(numbers, positions, cell, q, **kwargs):
    """Macroscopic test-charge dielectric function at finite commensurate q.
    
    The self-consistent shell response gives chi per unit external potential.
    epsilon_inverse = 1 + (4 pi / |q|^2) chi is the inverse dielectric head.
    epsilon is its reciprocal. polarizability_total is chi * epsilon.
    model_induced_potential is the separately projected induced shell field.
    Complex entries are (real, imaginary) pairs in atomic units.
    Use a 3D cell and a non-Gamma q on the replication grid. A collinear
    reference must retain primitive-cell symmetry. With an electronic
    temperature, the response conserves each spin population separately.
    """
    return _feature_call(
        "dielectric_at_q", numbers, positions, cell, q=[float(x) for x in q], **kwargs
    )


def periodic_hyperpolarizability(numbers, positions, cell, **kwargs):
    """PERIODIC first hyperpolarizability beta^cell (3, 3, 3) per primitive
    cell, atomic units. Periodic; closed or collinear open shell (the
    reference decides the route: per-spin k stack and coupled UCPHF kernels
    for an open shell, open-shell periodic β).

    The symmetric 2n+1 form on the Bloch k stack (theory section 23, Periodic β): the three d/dk field legs of ``dielectric_tensor``, the
    crystal-only covariant i d/dk leg in closed form, six third-kernel
    evaluations on the supercell, no second-order solve. The molecular beta
    is ``hyperpolarizability``.

    beta^cell converges to its dense-k limit in ``replication``; the
    'interchange_residue' (theory 23.15) is the exact difference between this
    tensor and its Hellmann-Feynman partner on THIS grid -- a quadrature
    residue of the BvK torus, zero on every diagonal component and in the
    dense-k limit -- and is the number that says whether the replication is
    converged (a WARNING above 1e-2 of max |beta|).

    Keys: 'tensor' (3, 3, 3), 'covariant' (3, 3, 3), 'polarizability' (3, 3),
    'volume', 'replication', 'max_abs', 'covariant_max_abs',
    'kleinman_asymmetry', 'interchange_residue', 'covariant_imaginary',
    'real_space_imaginary', 'operator_hermiticity', 'interpolant_defect',
    'boundary', 'iterations', 'provenance', 'converged', 'max_residual',
    'messages', 'warnings'. Keywords as ``dielectric_tensor``.
    """
    result = _feature_call("periodic_hyperpolarizability", numbers, positions, cell, **kwargs)
    for key in ("tensor", "covariant", "polarizability"):
        result[key] = _as_array(result[key])
    return result


def periodic_raman(numbers, positions, cell, **kwargs):
    """PERIODIC Raman tensor d alpha^cell_ab / d u_(atom,gamma) per primitive
    cell, bohr^2, as (3N, 3, 3) indexed [3 atom + gamma][a][b]; every image of
    the atom moves. Periodic; closed or collinear open shell (the reference
    decides the route).

    The displacement is the Hellmann-Feynman index of the d/dk field response
    (theory section 30, periodic Raman): the three field legs of
    ``dielectric_tensor`` and the six second-order pair solves, 9 solves for
    any atom count, every displacement through frozen contractions. The
    tensor is ANALYTIC ('provenance' 'Analytic' for a converged run).

    The tensor converges to its dense-k limit in ``replication``: it is the
    trapezoidal discretization of the dense-k identity and differs from the
    displacement derivative of alpha^cell on THIS grid by a grid sum of total
    k derivatives (theory 30.13). 'metric_grid_residue' (theory 30.6*) is the
    production measure of that quadrature error (a WARNING above 1e-2 of max
    |d alpha/du|).

    ``modes=True`` adds the Gamma modes of the folded supercell analytic
    Hessian: 'frequencies_cm', 'raman_activities' (A^4/amu per primitive
    cell), 'depolarization_ratios', 'rigid_body', 'dynamical_matrix_asymmetry'
    and 'modes_provenance' -- FiniteDifference, the periodic Hessian's frozen
    FdRows (the periodic finite-difference rows).

    Keys: 'tensor', 'covariant' (3N, 3, 3), 'polarizability' (3, 3), 'volume',
    'replication', 'max_abs', 'metric_grid_residue', 'interchange_residue',
    'asymmetry', 'sum_rule_residual', 'multiplier_antihermiticity',
    'imaginary_residue', 'operator_identity_defect', 'real_space_imaginary',
    'operator_hermiticity', 'interpolant_defect', 'open_shell', 'solve_count',
    'boundary', 'iterations', 'provenance', 'converged', 'max_residual',
    'messages', 'warnings' (+ the mode keys). Keywords as
    ``dielectric_tensor`` plus ``modes``.
    """
    result = _feature_call("periodic_raman", numbers, positions, cell, **kwargs)
    for key in ("tensor", "covariant", "polarizability"):
        result[key] = _as_array(result[key])
    for key in ("frequencies_cm", "raman_activities", "depolarization_ratios"):
        if key in result:
            result[key] = _as_array(result[key])
    return result


def berry_polarization(numbers, positions, cell, **kwargs):
    """Berry-phase macroscopic polarization P (3,), atomic units. Periodic.

    P IS DEFINED ONLY MODULO THE POLARIZATION QUANTUM a_alpha/V: its absolute
    value is meaningful only as a DIFFERENCE along an adiabatic path, reduced
    to the nearest quantum. A single P is one branch of a multivalued quantity
    -- adding any lattice vector over the volume gives an equally valid answer
    -- so 'total' is never returned without 'quantum' (3, 3), 'sampled' (which
    LATTICE directions carried a Wilson-loop string at all; a direction with
    fewer than three BvK divisions carries none) and 'determined' (which
    CARTESIAN components are complete). There is deliberately no "reduce to the
    first branch" convenience here: it would hide the multivaluedness behind a
    plausible number.

    Electronic (Wilson loop) + valence-ion term + the AES atomic-dipole
    channel. No linear-response solve is involved, so 'converged' is the SCC
    fixed point's.

    Keys: 'total', 'electronic', 'ionic', 'atomic_dipole', 'quantum', 'phase'
    (radians), 'string_length', 'sampled', 'determined',
    'worst_link_deficit', 'volume', 'replication', 'provenance', 'converged',
    'max_residual', 'messages', 'warnings'. Keywords: replication, charge, uhf,
    params and the scf_* overrides.
    """
    result = _feature_call("berry_polarization", numbers, positions, cell, **kwargs)
    for key in ("total", "electronic", "ionic", "atomic_dipole", "quantum", "phase"):
        result[key] = _as_array(result[key])
    return result


def quantum_hall(numbers, positions, cell, field=None, flux=None, **kwargs):
    """Quantized Hall conductance at a finite B under PBC. Periodic.

    design section 8.8 the commensurate-flux magnetic supercell + section 8.9 the Hall conductance. A uniform B
    breaks lattice translation at a general flux, so the field is admitted ONLY
    at a COMMENSURATE flux Phi_cell/Phi_0 = p/q with p, q coprime; at such a
    field a supercell of q primitive cells is an ordinary Bloch problem
    carrying the same Peierls/London pair phase the molecular route applies.
    An INCOMMENSURATE ``field`` RAISES, and the message names the nearest
    admissible fields and the q each one costs -- nothing is snapped silently.

    Name the field EITHER as ``flux=(p, q)`` -- the exact fraction of the flux
    quantum, which cannot be incommensurate by construction -- OR as ``field``,
    the component of B normal to ``plane`` in ATOMIC UNITS. Exactly one of the
    two is required; there is no default.
    ``plane`` is a pair of distinct lattice axes (default [0, 1]); ``max_q`` is
    the magnetic-supercell budget (default 64); ``mesh`` is the number of k
    divisions along each plane axis (default 12, minimum 3).

    THE BANDS ARE THE PEIERLS SPECTRUM OF THE CONVERGED ZERO-FIELD
    HAMILTONIAN: the density is not re-converged in the field, which is a
    separate stage and is refused by name in the library.

    Keys: 'flux' (dict), 'plateaus' (list of dicts with 'filling',
    'indirect_gap', 'chern' -- None when there is no isolated manifold --
    'sigma_xy_si', 'deviation', 'worst_plaquette_phase_over_pi',
    'worst_link_deficit', 'refusal'), 'full_manifold_chern' (the TKNN sum rule,
    measured), 'bands', 'mesh', 'plane', 'replication', 'open_shell',
    'zeeman_shift', 'channel', 'messages', 'warnings'. Keywords: replication,
    plane, max_q, mesh, spin ('alpha' or 'beta' -- the two channels of a
    collinear open shell have DIFFERENT Fock blocks and therefore different
    magnetic spectra and different Chern numbers, and the result says which
    one it is), charge, uhf, params and the scf_* overrides.
    """
    return _feature_call(
        "quantum_hall", numbers, positions, cell, field=field, flux=flux, **kwargs
    )


def effective_mass(numbers, positions, cell, **kwargs):
    """Band group velocities and the effective mass tensor at one k. Periodic.

    design section 18.2 band-derived quantities. Atomic units: hbar = m_e = 1, so d2E/dk2 IS an
    inverse mass and m* is its reciprocal, in electron masses.

    A DEGENERATE multiplet has no per-band 3x3 mass tensor: the mass matrices
    M^ab do not generally commute, so no basis inside the multiplet
    diagonalizes the mass along every direction at once. Such a multiplet
    reports 'axial_mass' -- the |D| eigenvalues of M^aa along each Cartesian
    axis, DIAGONALIZED WITHIN the multiplet -- plus 'commutator_defect', which
    is at round-off exactly when the three axes do share an eigenbasis. An
    axis along which the multiplet splits at FIRST order has no second-order
    mass and its entry is None, with the splitting in 'linear_splitting'.

    Bands interpolate the symmetric orthogonal Hamiltonian from the SCF grid
    and use an unfolded Gaussian AO metric. Analytic k derivatives include
    the metric square roots. Resolution is set by ``replication``; a denser
    evaluation mesh does not establish convergence of the SCF grid.

    Keys: 'k_fractional', 'k_cartesian', 'replication', 'occupied_bands',
    'degeneracy_tolerance', 'open_shell', 'channel',
    'worst_gradient_imaginary', 'worst_hermiticity_defect', 'multiplets' (a
    list of dicts with 'bands', 'degeneracy', 'energy', 'energy_spread',
    'occupied', 'velocity', 'linear_splitting', 'curvature' -- None for a
    degenerate multiplet -- 'principal_curvature', 'principal_axes',
    'axial_curvature', 'axial_mass', 'commutator_defect', 'warnings'),
    'messages', 'warnings'. Keywords: replication, k (FRACTIONAL, default
    Gamma), tolerance (the degeneracy grouping window in Eh, default 1e-6),
    spin ('alpha' or 'beta'), charge, uhf, params and the scf_* overrides.
    """
    return _feature_call("effective_mass", numbers, positions, cell, **kwargs)


def boltzmann_transport(numbers, positions, cell, temperatures, **kwargs):
    """Electronic Boltzmann transport in CRTA. Periodic.

    electronic Boltzmann transport. NOT the phonon Boltzmann solver, which design section 18.1
    Quasi-harmonic expansion and thermal transport puts out of scope by name: this is the closed-form ELECTRONIC
    transport integral over the analytic band velocities of band-derived quantities.

    'sigma_over_tau' and 'kappa_over_tau' are DIVIDED BY the relaxation time.
    CRTA makes tau an input and no ground-state calculation determines one, so
    returning a sigma would mean inventing one. The Seebeck coefficient and
    the Lorenz number are tau-independent. Their tensor entries are NaN when
    no conductivity direction is resolved above propagated arithmetic error.
    Raw conductivity and its componentwise error estimate remain available;
    this estimate excludes SCF, interpolation and mesh error.
    Open-circuit electronic thermal conductivity uses the same resolved
    subspace and is NaN if no direction is resolved.

    ``temperatures`` is REQUIRED (a list, in kelvin): every tensor here is a
    function OF temperature, so there is no default. ``doping`` adds electrons
    per primitive cell; ``mu`` replaces the carrier-count solve outright, and
    the two are mutually exclusive. On an OPEN-SHELL reference both spin
    channels are summed under ONE chemical potential, so there is no channel
    to select.

    Keys: 'replication', 'mesh', 'volume', 'open_shell', 'electrons_per_cell',
    'doping_per_cell', 'rows' (one dict per temperature with 'temperature',
    'kt', 'chemical_potential', 'carriers_per_cell', 'carrier_residual',
    'sigma_over_tau', 'sigma_roundoff_bound', 'kappa_over_tau',
    'seebeck_microvolt_per_kelvin', 'lorenz',
    'lorenz_average' -- None when conductivity is unresolved --
    'sigma_principal', 'conducting_directions', 'onsager_defect',
    'range_defect', 'dos_at_mu', 'degenerate_fraction', 'warnings'),
    'messages', 'warnings'. Keywords: replication, mesh, doping, mu, charge,
    uhf, params and the scf_* overrides.
    """
    # `_feature_call` takes (name, numbers, positions, cell=None, params=None,
    # **kwargs): a fifth POSITIONAL argument landed in `params` and the
    # extension raised "multiple values for params" (found by the parity
    # gate,). Named arguments only.
    return _feature_call(
        "boltzmann_transport", numbers, positions, cell,
        temperatures=[float(value) for value in temperatures], **kwargs
    )


def wannier_flow(numbers, positions, cell, **kwargs):
    """Hybrid Wannier charge centres and their flow. Periodic.

    Wannier charge centres. The eigenphases of the Wilson loop of the occupied manifold
    along ``loop_axis``, as a function of ``flow_axis``. Centres are in [0, 1),
    in units of the lattice vector along the loop axis, in the SAME sign
    convention the polarization uses.

    The winding of their sum is the CHERN NUMBER, and the result carries that
    integer computed independently through the Fukui-Hatsugai-Suzuki
    plaquette sum. The report requires both routes to resolve and agree.
    Occupied-block degeneracy is allowed; gap closure across the occupation
    boundary and ambiguous half-quantum phases raise an input error.

    The Chern number is MINUS the forward winding of 'total_phase': that sign
    is lattice Stokes (the plaquette sum telescopes to a BACKWARD difference),
    not a convention choice, and 'total_phase_winding' carries the raw value.

    Keys: 'replication', 'loop_axis', 'flow_axis', 'offset', 'loop_divisions',
    'flow_divisions', 'bands', 'centres', 'total_phase', 'chern_winding',
    'total_phase_winding', 'plaquette_chern', 'worst_phase_step',
    'worst_unitarity_defect', 'worst_sum_defect', 'open_shell', 'channel',
    'messages', 'warnings'. Keywords: replication, loop_axis, flow_axis,
    offset, loop_divisions, flow_points, spin, charge, uhf, params and the
    scf_* overrides.
    """
    return _feature_call("wannier_flow", numbers, positions, cell, **kwargs)


def berry_curvature_dipole(numbers, positions, cell, temperature, **kwargs):
    """The Berry curvature dipole D_ab (the Berry curvature dipole), dimensionless in 3D. Periodic.

    The intrinsic, time-reversal-even second-order Hall coefficient
    D_ab = sum_n int [dk] f_0 d_a Omega^n_b in its Fermi-surface form: the
    analytic velocities of the matched interpolant times per-band Fukui-Hatsugai-Suzuki
    plaquette curvature, under the same Fermi window and chemical potential
    ``boltzmann_transport`` uses. A PSEUDOTENSOR -- zero in a centrosymmetric
    crystal, only D_xy = -D_yx in a polar C_4v one -- and a FERMI-SURFACE
    quantity: zero in a gapped crystal at T -> 0, so ``temperature`` (kelvin)
    is REQUIRED and the neutral filling of an insulator comes back zero with
    ``active_states == 0`` and a warning saying why. Dope it (``doping``,
    electrons per cell) or place ``mu`` inside a band. The sign follows the
    Chern-number convention of ``quantum_hall``; the second-order Hall
    conductivity needs a relaxation time, so D is returned and chi_abc is
    not.

    Off-grid bands and velocities use the same matched orthogonal Hamiltonian
    and unfolded AO metric as band and Wannier reports. Unresolved flux above
    the finite-step resolution criterion raises an error; a general nodal-metal
    response is not supplied by this estimator.

    Keys: ``replication``, ``mesh``, ``shifted``, ``volume``, ``open_shell``,
    ``electrons_per_cell``, ``doping_per_cell``, ``temperature``, ``kt``,
    ``chemical_potential``, ``carriers_per_cell``, ``carrier_residual``,
    ``dipole`` (3x3; row = velocity index, column = curvature index),
    ``antisymmetric_vector``, ``symmetric_traceless``, ``trace``,
    ``active_states``, ``worst_link_deficit``,
    ``worst_plaquette_phase_over_pi``, ``worst_velocity_imaginary``,
    ``messages``, ``warnings``. Keywords: replication, mesh (default 12 12
    12, half-shifted off Gamma), doping, mu, shifted, charge, uhf, params and
    the scf_* overrides.
    """
    return _feature_call(
        "berry_curvature_dipole", numbers, positions, cell,
        temperature=float(temperature), **kwargs
    )


def cubic_force_constants(numbers, positions, cell, **kwargs):
    """Periodic third-order force constants on a BvK supercell (EXPERIMENTAL).

    Keywords: replication, route ('analytic', the default 2n+1 tensor, or
    'hessian-differences', the cross-gate route), step (hessian-differences
    only), threshold, return_tensor, charge, uhf, params and the scf_*
    overrides. CHECK 'provenance' and 'warnings': the result states its
    provenance rather than hides it (the legs are analytic under PBC too
    since the periodic AES F_R ledger item closed).
    """
    result = _feature_call("cubic_force_constants", numbers, positions, cell, **kwargs)
    result["constants"] = _as_array(result["constants"])
    return result


def cubic_force_constants_along(numbers, positions, cell, probes, **kwargs):
    """Phi3 contracted on its first index with each probe. Periodic.

    TWO analytic supercell Hessians per probe, against the full tensor's
    2*3*nat_primitive, and the entries returned are the same numbers the full
    tensor carries -- restricting the request is exact, not approximate.

    ``probes``: a list whose entries are each an integer home-cell coordinate
    (3*atom + axis) or a sequence of 3*N_super floats (an arbitrary
    displacement pattern -- pass a phonon eigenvector for that mode's
    coupling). Keywords: replication, step, charge, uhf, params and the scf_*
    overrides.

    CHECK 'integrability_residual': it is ``None`` when the request could not
    check the mixed-partial identity at all, because an unchecked residual and
    a clean one are not the same thing.
    """
    result = _feature_call(
        "cubic_force_constants_along", numbers, positions, cell, probes=probes, **kwargs
    )
    result["blocks"] = _as_array(result["blocks"])
    return result


def quartic_force_constants_along(numbers, positions, cell, pairs, **kwargs):
    """Phi4 contracted on its first two indices with each probe pair. Periodic.

    FOUR analytic supercell Hessians per pair of distinct probes, or two plus
    one shared centre per pair of equal ones. ``pairs`` is a list of
    two-element sequences, each entry decoded as in
    ``cubic_force_constants_along``. Keywords as there.

    CHECK 'integrability_residual': it is ``None`` when the request could not
    check it, and ``None`` is NOT the same as ``0.0``. The identity
    ``Phi4(c,c';c'',j) = Phi4(c,c'';c',j)`` needs TWO entries sharing a first
    coordinate, so a lone pair cross-checks nothing and an unchecked residual
    must not read as a clean one. 'integrability_checked' counts the comparisons
    actually made.
    """
    result = _feature_call(
        "quartic_force_constants_along", numbers, positions, cell, pairs=pairs, **kwargs
    )
    result["blocks"] = _as_array(result["blocks"])
    return result


def magnetic_field(numbers, positions, field, **kwargs):
    """An SCF converged IN a finite uniform MAGNETIC field. Molecular.

    ``field`` is (Bx, By, Bz) in atomic units; 1 a.u. = 1715.3 T on this
    track's Gaussian convention, so a laboratory 10 T field is 5.8e-3 a.u.

    Keywords: full_phase (operator-valued London phase instead of the
    pair-midpoint one -- 31 % apart on water at B=0.5), tmag (the DECLARED
    model extension; set False to measure what it contributes),
    zero_field_reference, spin_zeeman, charge, uhf, params and the scf_*
    overrides.

    The GEOMETRY GRADIENT at finite B is :func:`magnetic_field_gradient`; this
    entry converges the state and reports its energy breakdown only.
    """
    return _feature_call("magnetic_field", numbers, positions, field=field, **kwargs)


def magnetic_field_gradient(numbers, positions, field, **kwargs):
    """dE(B)/dR of a state converged IN a finite uniform MAGNETIC field.
    Molecular. RESTRICTED and collinear OPEN-SHELL (pass ``uhf >= 1``).

    ``field`` is (Bx, By, Bz) in atomic units; 1 a.u. = 1715.3 T on this
    track's Gaussian convention.

    Returns ``gradient`` (Hartree/bohr) and ``forces`` (its negation) together
    with every finite-B-only LEG, because those legs are the whole content of
    the difference from a field-free gradient: ``exchange_correction``,
    ``acp_correction``, ``phase_leg``, ``acp_phase_leg``, ``tmag_leg`` (with
    ``tmag_midpoint_channel``), and -- OPEN SHELL ONLY -- the three
    ``zeeman_*_leg`` vectors. The spin-Zeeman block is a multiple of the PHASED
    METRIC, so it has an explicit leg and a Pulay leg that cancel; both are
    reported because keeping only one half is wrong by the full size of the
    other while passing every symmetry check.

    Keywords: full_phase, tmag, spin_zeeman, charge, uhf, params and the scf_*
    overrides. There is no ``zero_field_reference`` keyword -- the gradient
    does not read that second solve, and ``zero_field_reference`` in the result
    is the gradient BEFORE the finite-B corrections, not a second SCF.
    """
    result = _feature_call(
        "magnetic_field_gradient", numbers, positions, field=field, **kwargs
    )
    for key in (
        "gradient",
        "forces",
        "zero_field_reference",
        "exchange_correction",
        "acp_correction",
        "phase_leg",
        "acp_phase_leg",
        "tmag_leg",
        "tmag_midpoint_channel",
        "zeeman_integral_leg",
        "zeeman_phase_leg",
        "zeeman_pulay_leg",
    ):
        result[key] = _as_array(result[key])
    return result


def conceptual_dft(numbers, positions, **kwargs):
    """Conceptual-DFT descriptors (property items 51-70). Molecular.

    Keywords: route ('grand-canonical' | 'finite-difference' |
    'frozen-orbital'), cation_multiplicity, anion_multiplicity, charge, uhf,
    params, solvent(_params) and the scf_* overrides.

    The three routes are DIFFERENT OBJECTS, not three spellings of one, and
    the result says which was taken: 'grand-canonical' is analytic and needs
    etemp>0 (its hardness 1/D_F diverges as the temperature falls on a gapped
    molecule), 'finite-difference' runs two extra SCFs, and 'frozen-orbital'
    is a Koopmans APPROXIMATION to the finite-difference one -- on water the
    two disagree by 47 % on the electron affinity and the chemical potential
    changes sign, because the anion is unbound.

    CHECK 'sum_rules': ``sum_A f_A = 1`` is measured and reported, never
    imposed by normalising.
    """
    return _feature_call("conceptual_dft", numbers, positions, **kwargs)


def spin_conceptual_dft(numbers, positions, **kwargs):
    """SPIN-channel conceptual-DFT descriptors (items 57 spin, 65, 66, 67).

    Molecular. Keywords: route ('grand-canonical' | 'finite-difference' |
    'frozen-orbital'), kernel_coupling ('self-consistent' |
    'independent-particle'), charge, uhf, params, solvent(_params) and the
    scf_* overrides.

    CONVENTION: ``M = N_alpha - N_beta``, NOT ``M/2`` and not ``S_z``. A source
    that uses ``S_z`` reports a spin chemical potential twice this one and
    second derivatives four times this one, and no sum rule would notice.

    A CLOSED-SHELL reference makes every spin descriptor identically zero --
    ``result["open_shell"]`` says so and a warning repeats it. ``uhf`` still
    defaults to 0, like every other entry point here and like the ASE
    calculator: a default that silently changed the STATE would be a worse
    failure than a report of honest zeros, and on an even-electron system
    ``uhf=1`` is not a representable state at all. Pass ``uhf`` (or a charge
    that makes the electron count odd) to get numbers that mean something.

    ``kernel_coupling='independent-particle'`` is a FALSIFIER SWITCH: it drops
    the coupled kernel, after which the spin hardness collapses onto the charge
    hardness EXACTLY (they are degenerate at that level of theory). It is there
    so a caller can reproduce the gate that shows the kernel matters, not as an
    approximation to use.

    ``hardness`` (eta_NN) is None on the finite-difference route: N and M share
    parity, so the integer lattice has no dN step at fixed M, and the number is
    reported ABSENT rather than as a contaminated combination.

    CHECK ``sum_rules``: the four sums are 1, 0, 0, 1, measured and never
    imposed. CHECK ``identities['maxwell_residual']``: item 67 is built TWICE,
    from two separate solves, and this is their difference.
    """
    return _feature_call("spin_conceptual_dft", numbers, positions, **kwargs)


def gruneisen(numbers, positions, cell, **kwargs):
    """Mode Grueneisen parameters on the commensurate q grid. Periodic.

    Keywords: replication, bulk_modulus_gpa (adds the QHA linear thermal
    expansion table), charge, uhf, params and the scf_* overrides. Modes the
    eigenvector tracker cannot follow come back with ``gruneisen=None`` and a
    'skip_reason' rather than a made-up number.
    """
    return _feature_call("gruneisen", numbers, positions, cell, **kwargs)


def phonon_thermodynamics(numbers, positions, cell, **kwargs):
    """Harmonic phonon thermodynamics and the phonon DOS. Periodic.

    Keywords: replication, temperatures (K), imaginary ('refuse' default /
    'exclude'), dos, dos_bins, dos_smearing_cm, charge, uhf, params and the
    scf_* overrides. Per PRIMITIVE CELL, energies in Eh and S/C_v in Eh/K.

    The Gamma acoustic branches are removed by PROJECTION onto the rigid
    translations, not by a frequency cut -- the acoustic sum rule leaves them
    small but not zero. An IMAGINARY mode is refused unless you ask for
    'exclude', because an unstable structure has no harmonic free energy;
    every excluded frequency is then named in 'warnings'.
    """
    result = _feature_call("phonon_thermodynamics", numbers, positions, cell, **kwargs)
    for key in ("temperatures", "free_energy", "internal_energy", "entropy",
                "heat_capacity", "q_points", "frequencies_cm"):
        result[key] = _as_array(result[key])
    if result.get("dos") is not None:
        for key in ("frequencies_cm", "density"):
            result["dos"][key] = _as_array(result["dos"][key])
    return result


def crystal_ir(numbers, positions, cell, epsilon_infinity, damping_cm, **kwargs):
    """Crystal lattice IR: eps(omega), reflectivity and the mode strengths.

    Keywords: replication, born_source ('model' or 'dfpt'), declaration
    ('transverse' or 'lo-split'), points, stop_cm, charge, uhf, params and the
    scf_* overrides. Periodic.

    'damping_cm' is an INPUT and is NEVER modelled: it stands for anharmonic
    decay, isotope and defect scattering and instrumental width. It is
    required, echoed in 'source', and a non-positive value is refused.

    The spectrum must be the TRANSVERSE one; the module cannot check that, so
    'declaration' states it and 'lo-split' is a typed refusal. Two gates run
    and REFUSE rather than report: the Lyddane-Sachs-Teller identity and the
    acoustic branches carrying zero oscillator strength.
    """
    return _feature_call(
        "crystal_ir", numbers, positions, cell,
        epsilon_infinity=float(epsilon_infinity),
        damping_cm=float(damping_cm),
        **kwargs,
    )

def electron_phonon(numbers, positions, cell, fermi_smearing, phonon_smearing,
                    mu_star, **kwargs):
    """Electron-phonon coupling: g_mn(k,q), alpha^2 F(w), lambda, Allen-Dynes T_c.

    Keywords: replication, q_mesh, smearing_ladder, points,
    acoustic_cutoff_cm, charge, uhf, params and the scf_* overrides.
    Periodic and METALLIC: pass etemp (or scf electronic_kt) so the ground
    state has a Fermi surface -- an integer-filled state is refused, because
    the Fermi-surface double delta would have nothing to sit on.

    For a collinear reference, 'spin_channels' reports each Fermi level and
    spectrum. The aggregate uses the total spin DOS per primitive cell.
    'fermi_level' is then the first partially filled spin's level, and
    no Allen–Dynes pairing temperature is assigned to the aggregate.

    g-xTB is semiempirical and minimal-valence and its parameters never saw a
    deformation potential. The lambda returned here is INTERNALLY CONSISTENT
    with the bands and phonons this package reports, NOT a predicted material
    lambda, and the T_c built on it is a number about the model. The sentence
    is returned as 'caveat'.

    'fermi_smearing' (sigma_F) and 'phonon_smearing' (sigma_ph) are SEPARATE
    inputs in Hartree on separate energy scales, and 'mu_star' is an input of
    the Allen-Dynes FIT FORMULA -- a fit to numerical solutions of the
    isotropic Eliashberg equations, not a solution of them. None is defaulted.

    Any q of the mesh the DFPT route refuses leaves 'coupling_lambda',
    'omega_log' and 'tc_kelvin' as None with 'blocked' saying why: a
    Brillouin-zone average with a hole in it is a wrong average, not a smaller
    one. Read 'q_points' and 'sweep' before reading the coupling. (The key is
    'coupling_lambda' and not 'lambda' only because 'lambda' is a Python
    keyword and could not be a typed field.)
    """
    return _feature_call(
        "electron_phonon", numbers, positions, cell,
        fermi_smearing=float(fermi_smearing),
        phonon_smearing=float(phonon_smearing),
        mu_star=float(mu_star),
        **kwargs,
    )

def quartic_force_constants(numbers, positions, cell, **kwargs):
    """Periodic fourth-order force constants -- the four-phonon material.

    Keywords: replication, route ('analytic', the default 2n+2 tensor on the
    BvK supercell, or 'hessian-differences', the cross-gate route), step
    (hessian-differences only), threshold, save (write the self-describing
    export), charge, uhf, params and the scf_* overrides.

    EXPENSIVE on both routes. The hessian-differences route takes
    1 + 2n + 2n(n-1) analytic supercell Hessians for n = 3*N_primitive (73 for
    a two-atom cell), and its second difference amplifies the Hessian's own
    floor by 1/h^2 -- a STRUCTURAL-level tensor. CHECK 'provenance' and
    'warnings' (the analytic legs are analytic under PBC too since the periodic AES F_R ledger item
    closed). Read 'permutation_residual' and
    'acoustic_residual' before the numbers.
    """
    return _feature_call("quartic_force_constants", numbers, positions, cell, **kwargs)


def static_dielectric(numbers, positions, cell, epsilon_infinity, **kwargs):
    """Static dielectric tensor from the Gamma spectrum and the Born charges.

    ``epsilon_infinity`` is an INPUT scalar (broadened to eps*I); the
    first-principles tensor is ``dielectric_tensor(...)``. Keywords:
    replication, born ('model' default / 'dfpt'), charge, uhf, params and the
    scf_* overrides.

    An imaginary or sub-1 cm^-1 optical mode is REFUSED: eps_0 sums S/omega^2
    over the optical branches, so such a structure has no static dielectric
    constant and a finite number would be an artefact of the floor.
    """
    result = _feature_call(
        "static_dielectric",
        numbers,
        positions,
        cell,
        epsilon_infinity=epsilon_infinity,
        **kwargs,
    )
    for key in ("epsilon_static", "epsilon_infinity", "ionic", "lst_ratio"):
        result[key] = _as_array(result[key])
    return result


def electronic_structure(numbers, positions, **kwargs):
    """exposing existing quantities: the electronic-structure quantities a run holds (items 11-22).

    Keywords: charge, uhf, params, efield, the scf_* overrides, mixer, etemp,
    solvent, solvent_params, cpcmx, cpcmx_mode. Molecular. Matrices are (nao, nao) in the internal
    AO basis; 'orbital_energies', 'occupations' and 'fermi_level' are dicts
    keyed 'restricted' or 'alpha'/'beta'. 'identities' are MEASURED residuals
    (Tr(PS)-N, the population sums) and 'converged' is False when any misses.
    'reference_valence_electrons' is the model's neutral valence count from
    the parameter tables -- for water it is 7.99999999995, not 8.
    """
    result = _feature_call("electronic_structure", numbers, positions, **kwargs)
    for key in ("overlap", "core_hamiltonian", "density", "alpha_density",
                "beta_density", "eeq_charges", "reference_shell_populations"):
        result[key] = _as_array(result[key])
    for key in ("orbital_energies", "occupations"):
        result[key] = {name: _as_array(value) for name, value in result[key].items()}
    for key in ("ao", "shell", "shell_charges", "atomic_charges"):
        result["mulliken"][key] = _as_array(result["mulliken"][key])
    return result


def molecular_multipole(numbers, positions, order, **kwargs):
    """molecular multipoles: the rank-``order`` molecular multipole (items 45-47). Molecular.

    Keywords: convention ('detraced' default / 'cartesian' / 'buckingham'),
    origin (3,), charge, uhf, params, efield, the scf_* overrides, solvent.
    The three conventions differ by a factor and a trace; the choice is
    explicit because mixing them is the classic error. 'tensor' has shape
    (3,)*order. 'metric_regularizer_leak' is the electron count the SCF's
    overlap regularizer leaks into Mulliken-partitioned quantities (6.8e-8 e
    on water) -- the bound to expect against the production dipole.
    """
    result = _feature_call(
        "molecular_multipole", numbers, positions, order=int(order), **kwargs
    )
    for key in ("tensor", "nuclear", "electronic", "origin"):
        result[key] = _as_array(result[key])
    return result


def multipole_gradient(numbers, positions, order, **kwargs):
    """molecular multipoles item 49: analytic dM^(n)/dR of the molecular multipole. Molecular.

    Closed shell, no field, no solvation, no NN shifts (the restrictions of
    the underlying analytic dP/dR); anything else is a typed refusal naming
    its stage. Rank 1 is the APT. 'derivatives' has shape (3N,) + (3,)*order.
    """
    result = _feature_call(
        "multipole_gradient", numbers, positions, order=int(order), **kwargs
    )
    result["derivatives"] = _as_array(result["derivatives"])
    result["origin"] = _as_array(result["origin"])
    return result


def orbital_energy_gradients(numbers, positions, **kwargs):
    """orbital-energy response items 77/78: d(eps_n)/dR for every MO, and the U^R amplitudes.

    Molecular, closed shell. READ 'has_degeneracy' FIRST: inside a degenerate
    block the per-orbital derivative is not defined and
    'degenerate_block_derivatives' (the block's ascending eigen-derivatives)
    is the well-defined object. 'gradients' is (norb, 3N); 'amplitudes' is
    (3N, norb, norb) in the solver's native U[(virtual, occupied)] layout.
    """
    result = _feature_call("orbital_energy_gradients", numbers, positions, **kwargs)
    for key in ("orbital_energies", "gradients", "amplitudes"):
        result[key] = _as_array(result[key])
    return result


def frontier_gap_gradient(numbers, positions, **kwargs):
    """orbital-energy response item 69: d(eps_LUMO - eps_HOMO)/dR. Molecular, closed shell.

    'frontier_degenerate' is True when either edge sits in a degenerate
    block; the gradient is then the difference of the block-resolved
    derivatives at the edges and is reported WITH that flag.
    """
    result = _feature_call("frontier_gap_gradient", numbers, positions, **kwargs)
    for key in ("gradient", "homo_gradient", "lumo_gradient"):
        result[key] = _as_array(result[key])
    return result


def hyperfine(numbers, positions, **kwargs):
    """Hyperfine couplings: isotropic Fermi-contact A_iso per nucleus (MHz).

    ``A_iso = (8pi/3) g_e mu_B g_N mu_N rho_spin(R_N) / (2<Sz>)`` from the
    UHF spin density ``rho_alpha - rho_beta`` evaluated AT the nucleus,
    divided by ``2<Sz> = N_alpha - N_beta``. Pass ``uhf >= 1`` (a closed
    shell returns exact zeros). Molecular only.

    Each entry of 'atoms' names the ISOTOPE and the nuclear g-factor
    ``g_N = mu/(I mu_N)`` the number refers to (the most abundant magnetic
    isotope per element, or the EPR-active minor one -- 13C, 17O, 29Si,
    33S -- where the abundant isotope has I = 0). Atoms with no tabulated
    magnetic isotope get ``isotope=None``, ``a_iso_mhz=None`` and only a spin
    density: a typed skip, never a zero.

    The DIPOLAR part is reported explicitly: 'dipolar' (one traceless
    spin-dipole tensor and its ``a_dip_mhz`` per atom, same isotope and
    g_N, NMR integral families) for molecular input; for a periodic cell it is deferred
    and 'dipolar_deferred_reason' says why.

    [experimental], known bias NOT corrected: the cuspless valence-only
    q-vSZP basis OVERSHOOTS the contact density by ~1.5x (H atom: 2162 MHz
    here vs 1420.4 MHz exact); no core polarization, no relativistic terms.
    """
    return _feature_call("hyperfine", numbers, positions, **kwargs)


def magnetizability(numbers, positions, **kwargs):
    """Static magnetizability chi = -d2E/dB2 (a.u.).

    ``cell`` (3x3, bohr) and ``kpoints`` select a periodic insulator, whose
    response is reported per primitive cell.

    The imaginary CPSCF on the pair-midpoint London Hamiltonian with the
    declared ``T^mag`` extension -- the same Hamiltonian ``magnetic_field``
    converges (design §8.2 (the imaginary response and magnetizability)). Closed shell, or a collinear open shell
    (``uhf >= 1``): there the CPSCF is solved per spin channel and the
    spin-Zeeman block is excluded (a permanent moment linear in |B|, not a
    susceptibility); 'reference' names which. Pass ``tmag=False`` for pure
    phase inheritance (the paramagnetic and Langevin couplings then vanish,
    which is what the one-centre non-vacuity gate measures).

    Set efield to the electric field in atomic units for the
    molecular reference SCF.

    Returns 'chi' (3x3, a.u.), 'chi_isotropic', 'chi_isotropic_cgs'
    (cm^3/mol), 'gauge_origin', 'symmetry_residual', 'reference',
    'converged', 'warnings'.

    [experimental]: g-xTB is not parameterized for magnetic response; the
    functional form is verified by identities, the absolute numbers are not
    claimed to reproduce experiment.
    """
    return _feature_call("magnetizability", numbers, positions, **kwargs)


def magnetizability_gradient(numbers, positions, **kwargs):
    """Analytic nuclear derivative dchi/dR of ``magnetizability`` (a.u./bohr).

    Takes the keywords of ``magnetizability``. ``cell`` (3x3, bohr) and
    ``kpoints`` select a periodic insulator: the value is per primitive cell,
    and an atom moves together with its lattice images.

    Returns 'derivative' (N,3,3,3) with atom and axis first, 'isotropic'
    (N,3), 'translation_residual', 'stationarity_residual', 'solve_count',
    'model', 'reference', 'route', 'converged', 'max_residual', 'warnings'.
    """
    return _feature_call("magnetizability_gradient", numbers, positions, **kwargs)


def hypermagnetizability(numbers, positions, **kwargs):
    """Analytic pure magnetic X(B,B,B,B) = -d^4E/dB^4.

    Returns ``tensor`` (3,3,3,3) in Gaussian magnetic atomic units,
    ``isotropic_average`` = sum(X_aabb)/5, ``max_abs``, the matching
    ``magnetizability`` (3,3), ``reconstruction_residual``,
    ``max_cg_residual``, ``solve_count``, ``reference``, ``model``, ``route``,
    ``units``, ``converged`` and ``warnings``. The stationary Taylor energy
    uses imaginary first-order and real second-order CPSCF; no field
    differences are used to compute the result. Distinct from the mixed
    Cotton-Mouton eta(B,B,F,F).

    Restricted or collinear open shell (``uhf``); spin-Zeeman is excluded.
    ``cell`` (3x3, bohr) and ``kpoints`` select a periodic insulator, reported
    per primitive cell. ``tmag=False`` selects phase inheritance only.
    Fractional occupations are refused. Absolute magnetic accuracy
    remains experimental for the g-xTB Hamiltonian.
    """
    return _feature_call("hypermagnetizability", numbers, positions, **kwargs)


def cotton_mouton(numbers, positions, **kwargs):
    """The Cotton-Mouton hypermagnetizability eta(B,B,F,F), a.u. (the Cotton-Mouton hypermagnetizability,
    design §13, theory 33).

    Returns a dict: ``eta`` (3, 3, 3, 3 nested lists), ``anisotropy``
    (the (1/15)-contraction), and the identities the assembly measures on
    itself -- ``pairing_asymmetry``, ``index_symmetry_magnetic``,
    ``index_symmetry_field``, ``charge_chain_nonlinearity`` -- plus the
    design §2.2 report. Closed shell, or a collinear open shell (``uhf``)
    assembled per spin channel (open-shell Cotton-Mouton). ``temperature=T`` (kelvin) adds
    ``constant``: the molar Cotton-Mouton CONSTANT ``_mC = (2 pi N_A/27)
    [Delta eta + (2/(15 kT)) Delta(alpha chi)]`` (Buckingham-Pople) with its
    pieces -- ``delta_eta``, ``delta_alpha_chi``, ``langevin``, ``bracket``
    (a.u.), ``molar_constant_cgs`` (cm^3 G^-2 mol^-1), ``polarizability``
    and ``magnetizability`` of the same state; ``None`` without a
    temperature.
    """
    return _feature_call("cotton_mouton", numbers, positions, **kwargs)


def pauli_susceptibility(numbers, positions, **kwargs):
    """The uniform (Pauli) spin susceptibility of a RESTRICTED reference
    (design §19.3): the longitudinal spin response to a uniform Zeeman field,
    at the gapped / smeared occupation response. An unrestricted reference
    is refused (it is not stationary in the magnetization); a k-point stack
    raises ``NotImplementedError`` naming metallic DFPT.
    """
    return _feature_call("pauli_susceptibility", numbers, positions, **kwargs)


def spin_orbit(numbers, positions, **kwargs):
    """Spin-orbit coupling IN the spinor Fock (spin-orbit coupling in the spinor Fock, design §8.7 / 9.3):
    ``H_SO = sum_A sum_l zeta(Z_A, l) L.S`` on the AO x spin basis, the
    spin-orbit energy as ``E_el(zeta) - E_el(0)`` between two spinor SCFs on
    one code path.

    ``zeta`` is a REQUIRED input with no default: ``zeta={(Z, l): zeta_Eh}``
    with ``provenance="..."``, or ``model="unscreened-hydrogenic"`` selected
    by name. A missing ``(Z, l)`` for a shell that is present raises
    ``NotImplementedError`` per element (the angular spin-orbit operator); both or neither
    source is a ``ValueError`` before any SCF.
    """
    return _feature_call("spin_orbit", numbers, positions, **kwargs)


def g_tensor(numbers, positions, **kwargs):
    """The electronic g-tensor (the g-tensor): ``g = g_e 1 + Delta g`` with
    ``Delta g_lk = E^(B_l, lambda_k)/(mu_B S)``, the COUPLED orbital-Zeeman /
    spin-orbit cross term of a collinear open-shell reference (2n+1: the
    per-spin London first-order density of the magnetizability contracted
    with ``Im(zeta L_k/2)`` of ``H_SO``). This route is first order in zeta. NOT
    included: the relativistic mass and diamagnetic gauge corrections.

    ``zeta`` is REQUIRED as for ``spin_orbit`` (a table with ``provenance``,
    or ``model="unscreened-hydrogenic"``); ``uhf`` must give a net spin -- a
    closed shell raises ``ValueError`` (there is no spin to define g on).

    Degenerate molecular doublets use a frozen active-space SOC/Zeeman
    projection when there is one active electron or hole and an isolated
    lowest Kramers pair. That route returns a symmetric positive splitting
    tensor with effective pseudospin columns; its magnetizability is NaN.
    ``method``, ``manifold_dimension`` and ``manifold_gap`` identify the route.

    Returns a dict: ``g``, ``delta_g`` (3x3; row = field, column = spin
    axis), ``delta_g_isotropic``, ``principal`` (the square roots of the
    eigenvalues of ``g g^T``), ``asymmetry`` (measured), ``spin``,
    ``alpha_electrons``, ``beta_electrons``, ``magnetizability``,
    ``shells``, ``zeta_provenance``, ``zeta_limitation``,
    ``magnetic_model``, and the design §2.2 report. Keywords: zeta, provenance,
    model, tmag, charge, uhf, params and the scf_* overrides. [experimental]
    """
    return _feature_call("g_tensor", numbers, positions, **kwargs)


def magnetoelectric(numbers, positions, **kwargs):
    """The linear MAGNETOELECTRIC response (the magnetoelectric response): ``alpha^ME_ab,k =
    d mu_a / d B_b = -E^(F_a, B_b, lambda_k)``, the electric dipole a
    magnetic field induces on a collinear open-shell reference, to first
    order in the spin-orbit coupling (2n+1: the per-spin MIXED magnetic x
    electric second-order density of the open-shell Cotton-Mouton assembly,
    open-shell Cotton-Mouton, contracted with ``Im(zeta L_k/2)`` of ``H_SO``). EXACTLY
    linear in zeta; a centrosymmetric radical gives a structural zero. NOT
    included: the relativistic mass and diamagnetic gauge corrections and
    every nuclear contribution.

    ``zeta`` is REQUIRED as for ``spin_orbit``; ``uhf`` must give a net spin
    -- a closed shell raises ``ValueError``.

    Returns a dict: ``tensor`` (3x3x3 nested lists, ``[F axis][B axis][spin
    axis]``), ``along_spin_axis`` (3x3, the ``k = z`` slice), ``scale``,
    ``spin``, ``alpha_electrons``, ``beta_electrons``,
    ``multiplier_form_gap`` and ``energy_weighted_gap`` (the mixed pairs'
    identities, measured), ``shells``, ``zeta_provenance``,
    ``zeta_limitation``, ``magnetic_model``, and the design §2.2 report.
    Keywords as ``g_tensor``. [experimental]
    """
    return _feature_call("magnetoelectric", numbers, positions, **kwargs)


def optical_activity(numbers, positions, omegas, **kwargs):
    """The optical-activity tensor G'(omega) (optical activity): the electric-
    dipole--magnetic-dipole polarizability G'_ab = -2 omega sum_n
    Im(<0|mu_a|n><n|m_b|0>)/(omega_n^2 - omega^2) at each frequency in
    HARTREE, computed WITHOUT eigenstates from the paired Casida response
    (the odd half D = omega Delta^-1 Z contracted with L about the gauge
    origin) and cross-gated against the complete-manifold sum over states.
    Length gauge about ``origin`` (bohr, default the coordinate origin):
    origin dependent in a finite basis, as the ECD rotatory strengths are.
    Restricted or collinear UHF molecules at integer occupations. Each
    frequency is validated against the lowest RPA excitation. Returns a list of dicts, one per
    frequency: 'omega', 'g_prime' (3x3, [electric][magnetic]), 'isotropic'
    (the optical rotation of a fluid), 'isotropic_over_omega', 'alpha_length'
    (3x3), 'dipole_quadrupole' (3x3x3, the electric-dipole--quadrupole
    tensor A about the same origin), 'origin', 'lowest_excitation' and the
    design §2.2 report. ROA intensities are ``roa``. [experimental]
    """
    return _feature_call("optical_activity", numbers, positions, omegas, **kwargs)


def roa(numbers, positions, omega, **kwargs):
    """Raman optical activity (theory 27) at the laser frequency
    ``omega`` in HARTREE: dalpha/dR, dG'/dR and the electric-dipole--
    quadrupole dA/dR from the (R, F(omega)) second order WITH its odd
    sector, contracted with the exact r at the coordinate origin and the
    traceless quadrupole and L about ``origin`` (bohr), then projected on the
    analytic Hessian's Eckart-projected modes. Returns a dict: 'omega',
    'origin', 'lowest_excitation', 'modes' (one dict per mode, ascending
    frequency: 'frequency_cm', 'rigid_body', 'alpha_q', 'g_prime_q',
    'dipole_quadrupole_q', the Barron invariants 'alpha_squared',
    'beta_alpha_squared', 'alpha_g', 'beta_g_squared', 'beta_a_squared',
    'raman_activity' (45 alpha^2 + 7 beta(alpha)^2, a.u.), 'roa_backward'
    (8[3 beta(G')^2 + beta(A)^2]/c) and the CIDs 'cid_forward',
    'cid_backward', 'cid_polarized_90', 'cid_depolarized_90'), the reference
    tensors 'alpha', 'g_prime', 'dipole_quadrupole', the Cartesian
    derivatives 'dalpha_dr', 'dg_prime_dr', 'ddipole_quadrupole_dr',
    'hessian_converged' and the design §2.2 report. Length gauge (origin
    dependent in a finite basis) for molecular restricted and collinear
    unrestricted references. ``omega`` must be below the lowest RPA excitation.
    [experimental]
    """
    return _feature_call("roa", numbers, positions, omega=float(omega), **kwargs)


def magneto_optical(numbers, positions, omegas, **kwargs):
    """The MAGNETO-OPTICAL response (the magneto-optical response): ``alpha^MO_ab,k(omega)``,
    the a<->b-odd part of ``d alpha_ab(omega)/d lambda_k`` on a collinear
    open-shell reference -- the antisymmetric dynamic polarizability behind
    the Faraday rotation and the magneto-optical Kerr effect, to first
    order in the spin-orbit coupling (``1/2 [alpha_ab - alpha_ba] = i
    alpha^MO``). Built from the paired Casida legs of both channels and the
    ODD half ``D = omega Delta^-1 Z`` of the response (theory 33.7);
    algebraic under the TD convention ``A - B = Delta``. ORACLE-GATED by
    the spinor dynamic polarizability (the Richardson zeta-difference of
    ``spinor_dynamic_polarizability``'s antisymmetric part reproduces it to
    5.2e-10 on 2.665e-3 on the water cation); its structural gates --
    zero at omega = 0, odd in a<->b, zero on a closed shell, linear in
    zeta, covariant, the O(omega) law -- are measured.

    ``omegas`` are non-negative frequencies in HARTREE, each validated
    against the lowest UHF-RPA excitation BEFORE any solve. ``zeta`` is
    REQUIRED as for ``spin_orbit``; ``uhf`` must give a net spin. Returns a
    LIST of dicts, one per frequency: ``omega``, ``tensor`` (3x3x3 nested
    lists, ``[F axis][F axis][spin axis]``), ``vector`` (3x3, the
    Faraday/Kerr pseudo-vector per spin axis), ``scale``,
    ``antisymmetry_defect`` (measured), ``lowest_excitation``, ``spin``,
    ``alpha_electrons``, ``beta_electrons``, ``zeta_provenance``,
    ``zeta_limitation`` and the design §2.2 report. [experimental]
    """
    return _feature_call("magneto_optical", numbers, positions, omegas, **kwargs)


def spinor_dynamic_polarizability(numbers, positions, omegas, **kwargs):
    """The dynamic polarizability of the SPIN-ORBIT SPINOR state (The spinor dynamic polarizability, theory 32): the spinor SCF of the TD-convention functional
    ``E[Pi_s P]`` with ``H_SO`` in its Fock, then ``alpha_ab(omega)`` of its
    2N spinors (complex X, Y). Its antisymmetric part ``alpha^A = (alpha -
    alpha^T)/2 = i Im alpha^A`` is the Faraday/Kerr tensor at FINITE zeta.
    On a magnetized state the response operator has one precession root
    below every other root, so the solve is MINRES and every request carries
    an inertia certificate at ``max|omega| + near_resonance_window``.

    ``omegas`` in HARTREE (negative allowed: ``alpha(-omega) =
    alpha(omega)*``); ``zeta`` is REQUIRED as for ``spin_orbit``. Returns a
    LIST of dicts, one per frequency: ``omega``, ``real``, ``imaginary``,
    ``antisymmetric`` (3x3 nested lists, ``[observable axis][field axis]``),
    ``hermiticity_defect`` (measured), ``iterations``, ``magnetization``,
    ``precession_roots``, ``precession_frequency``, ``guard_frequency``,
    ``guard_eigenvalues``, ``min_gap``, ``reference_energy``,
    ``reference_cycles``, ``zeta_provenance``, ``zeta_limitation`` and the
    design §2.2 report. [experimental]
    Each frequency carries the reference SCF, its response solve and the
    whole sweep verdict. The per-frequency 'converged' flag requires both
    the reference and that response. Optional 'spinor_scf_max_cycles',
    'response_max_iterations' and 'response_tolerance' control the stages.
    """
    return _feature_call(
        "spinor_dynamic_polarizability",
        numbers,
        positions,
        omegas=[float(w) for w in omegas],
        **kwargs,
    )


def broken_symmetry_exchange(numbers, positions, site_a, site_b, uhf, **kwargs):
    """The BROKEN-SYMMETRY exchange coupling ``J`` between two spin sites
    (broken-symmetry exchange coupling, theory 28), ``H = -2 J S_A.S_B`` (``J < 0``
    antiferromagnetic). ``site_a`` / ``site_b`` are 0-based atom indices;
    ``uhf`` is the HIGH-SPIN unpaired count (at least 2), the multiplicity of
    the HS determinant. The broken-symmetry determinant flips the site with
    fewer unpaired electrons, from a guess built on the HS spin densities.
    ``unpaired=(nA, nB)`` states the site counts (default: read off the HS
    site spin populations, refused when they do not round unambiguously).

    Returns a dict: ``j_yamaguchi`` (Eh, the headline: right in both
    overlap limits), ``j_noodleman`` (weak overlap, a localized BS only),
    ``j_bencini`` (strong overlap), each also in ``*_cm`` (cm^-1),
    ``convention``, ``site_a``, ``site_b``, ``unpaired``,
    ``unpaired_source``, ``flipped_site``, ``localized`` (the BS SCF kept the
    flip), ``high_spin`` / ``broken_symmetry`` (``multiplicity``,
    ``energy``, ``spin_squared``, ``site_spin``), ``messages`` and
    ``warnings``. Molecules only (a cell is refused, periodic broken-symmetry exchange). An
    interpretation of two g-xTB SCF energies (theory 28.7).
    """
    return _feature_call(
        "broken_symmetry_exchange",
        numbers,
        positions,
        site_a=[int(atom) for atom in site_a],
        site_b=[int(atom) for atom in site_b],
        uhf=int(uhf),
        **kwargs,
    )


def spin_spiral(numbers, positions, cell, q_fractional, factors, **kwargs):
    """E(q_s) of a COMMENSURATE lab-frame spin spiral on the Born-von-Karman
    torus (design §9.3 (the commensurate lab-frame spin spiral), the symmetry-projected spinor SCF). ``cell`` is
    the PRIMITIVE cell, ``factors`` its replication, ``q_fractional`` the
    wavevector as fractions of the primitive reciprocal lattice; ``uhf`` is
    the primitive cell's unpaired count. ``projected=False`` runs the
    unconstrained SCF and reports whether it left the sector.
    [experimental].
    """
    return _feature_call(
        "spin_spiral",
        numbers,
        positions,
        cell=cell,
        q_fractional=[float(v) for v in q_fractional],
        factors=[int(v) for v in factors],
        **kwargs,
    )


def dmi(numbers, positions, cell, q_fractional, factors, **kwargs):
    """The Dzyaloshinskii-Moriya energy (the Dzyaloshinskii-Moriya interaction): the ODD-in-q_s part of
    the spin-orbit energy of the spiral ``spin_spiral`` describes, per cell,
    first order (``d_first_order``, exactly linear in zeta -- the
    deliverable) and self-consistently (``d_self_consistent``, with
    ``self_consistent_in_sector`` saying whether the unconstrained SCF stayed
    in the spiral sector). ``zeta`` / ``provenance`` / ``model`` are
    ``spin_orbit``'s. [experimental].
    """
    return _feature_call(
        "dmi",
        numbers,
        positions,
        cell=cell,
        q_fractional=[float(v) for v in q_fractional],
        factors=[int(v) for v in factors],
        **kwargs,
    )


def magnetic_anisotropy(numbers, positions, axes, **kwargs):
    """The magnetic anisotropy energy under H_SO (magnetic anisotropy): the
    unconstrained self-consistent spinor SCF (the deliverable where the
    reported moment deviation is small) beside the force theorem (one spinor
    diagonalization per axis on the rotated collinear reference -- the
    non-self-consistent second order; on NH a third of the self-consistent
    value). Anisotropies are relative to the FIRST axis. ``zeta`` /
    ``provenance`` / ``model`` are ``spin_orbit``'s. [experimental].
    """
    return _feature_call(
        "magnetic_anisotropy",
        numbers,
        positions,
        axes=[[float(c) for c in axis] for axis in axes],
        **kwargs,
    )


def td_ecd_giao(numbers, positions, **kwargs):
    """London length-gauge ECD for spin-conserving RPA or TDA.

    The field-free gas-phase reference uses integer occupations.
    The even and odd response kernels and the London basis connection enter
    the RPA solve. Rotatory strengths are in atomic units and in
    10^-40 esu^2 cm^2. Coordinates are in bohr.

    ``cell`` (3x3, bohr) and ``kpoints`` select the vertical excitations of a
    periodic insulator, reported per primitive cell as orientational
    averages. ``rotatory_derivative`` is the coefficient of the negative
    energy derivative of the line shape, for degenerate levels that a wave
    vector splits. It is zero in a molecule.
    """
    return _feature_call("td_ecd_giao", numbers, positions, **kwargs)


def magnon(numbers, positions, **kwargs):
    """Transverse (spin-flip) magnon susceptibility chi+-(q = 0), molecular.

    design §9.3 magnon DFPT, the molecular magnon steps: the response of the shell
    magnetization ``m+ = m_x + i m_y`` on shell l to a transverse shell field
    on shell l' (``E = -h.m_x``), from the spin-flip operator ``D + K`` (the
    transverse W plus the spin-flip exchange; the charge legs are silent),
    solved DEFLATED against the Goldstone mode: a uniform rotation costs
    nothing, so ``chi+-(0)`` diverges along it and the divergent component is
    NAMED in 'goldstone_note', never regularized. Closed shell (the triplet
    response; equal to ``-spin_susceptibility`` by rotational invariance) or
    ``uhf >= 1``. A periodic cell raises ``NotImplementedError`` naming The commensurate lab-frame spin spiral (the commensurate-q magnon step: commensurate q on the Born-von-Karman torus).

    ``zeeman_gap`` (Hartree, default 0) adds a uniform longitudinal Zeeman gap
    to the operator, lifting the Goldstone mode (the finite-field oracle's
    reading of the response).

    Returns 'chi' (shells x shells), 'chi_im', 'chi_atoms', 'shell_atoms',
    'goldstone_residual', 'hermiticity_residual', 'sum_rule_residual'
    (all MEASURED, never imposed), 'max_abs', 'goldstone_note',
    'zeeman_gap', 'q', and 'warnings'. 'converged' requires both stages.
    'reference_converged', 'reference_residual' and 'reference_cycles'
    describe the reference polish. 'response_converged', 'max_residual' and
    'response_iterations' describe the transverse response. Optional
    'polish_max_cycles' and 'response_max_iterations' cap the two stages.

    [experimental]: g-xTB's spin term is a mean-field quadratic form; any
    magnon interpretation of chi+- is an interpretation of that form.
    """
    return _feature_call("magnon", numbers, positions, **kwargs)


def mcd(numbers, positions, **kwargs):
    """Isotropic Faraday coefficients of a spin-conserving response.

    ``cell`` (3x3, bohr) and ``kpoints`` select the vertical excitations of a
    periodic insulator, reported per primitive cell.

    Choose ``method="tda"`` (default) or ``method="rpa"``.
    Positions are in bohr. Each entry in ``states`` gives ``omega`` in
    hartree, ``degeneracy``, and ``faraday_a``, ``faraday_b``, ``faraday_c``.
    Choose ``n_states`` to include complete bands through that root. A is
    ``None`` for an isolated excited state. The orbital model holds collinear
    spin populations fixed and gives a zero population C term. The circular
    strength derivative is ``-A f' + B f`` with the field in Gaussian atomic
    units. The result carries the convergence residual and model diagnostics.
    """
    return _feature_call("mcd", numbers, positions, **kwargs)


def bands(numbers, positions, cell, path, **kwargs):
    """Band structure along a k path, from a k-point SCF. Periodic.

    ``path`` is a ``--bands`` spec such as ``"G:0.5,0,0"``; ``G``/``GAMMA`` is
    the one label resolved for you (conventional names like X or L are refused
    because their coordinates depend on the Bravais lattice and cell setting).
    Each segment defaults to 41 points including both endpoints. Adjacent
    segments share their common vertex. Set points_per_segment=20 to recover
    the previous Python default.
    Paths interpolate the symmetric orthogonal Hamiltonian and reconstruct
    the AO Fock using an unfolded Gaussian metric. The original SCF pencil
    is retained on its grid. Path density does not establish k convergence.

    band_character distinguishes insulators, metals, touching bands, empty or
    filled band spaces and indeterminate spectra. direct_band_gap contains the
    k index and gap in Hartree. valence_band_maximum and conduction_band_minimum
    contain k indices and energies in Hartree. The matching band indices are
    valence_band_index and conduction_band_index. All indices are zero-based.
    The excitation band_gap is zero for a metal. Negative signed_indirect_gap quantifies band overlap.
    """
    result = _feature_call("bands", numbers, positions, cell, path=path, **kwargs)
    result["kpoints_fractional"] = _as_array(result["kpoints_fractional"])
    result["scf_band_energies"] = _as_array(result["scf_band_energies"])
    if result["band_path"] is not None:
        for key in ("distances", "kpoints_cartesian", "kpoints_fractional", "energies"):
            result["band_path"][key] = _as_array(result["band_path"][key])
    return result


def dos(numbers, positions, cell, **kwargs):
    """Density of states over the SCF k grid (states/Eh per primitive cell).

    Keywords: kpoints, broadening_ev, points, save, charge, uhf, params and the
    scf_* overrides. Broadened from the SCF k points ONLY, so a broadening
    below the level spacing resolves the SAMPLED LEVELS, not the true band
    structure.
    """
    result = _feature_call("dos", numbers, positions, cell, **kwargs)
    result["kpoints_fractional"] = _as_array(result["kpoints_fractional"])
    result["scf_band_energies"] = _as_array(result["scf_band_energies"])
    return result


def write_molden(numbers, positions, path, **kwargs):
    """Write a Molden wavefunction file for one geometry. Molecular.

    Runs one SCF, builds the orbital REPORT at that run's OWN electronic
    temperature and SCF density tolerance, and writes ``path`` from the
    converged state; returns the path written. At a finite ``etemp`` that
    distinction is the whole point: an aufbau occupation column carries the
    right electron count while describing a different density, and the report
    route refills at the run's kt and REFUSES to export a column that does not
    reproduce the SCF density. A periodic cell is refused: the format has no
    Bloch wavefunction section this writer supports.
    """
    return _feature_call("write_molden", numbers, positions, path=path, **kwargs)


def response_derivatives(numbers, positions, **kwargs):
    """Raw response derivatives U^F, dP/dF and (when available) dP/dR.

    Molecular only. Keywords: save_prefix (writes the same text exports as
    ``--response-save``), nn_model, charge, uhf, params, efield and the scf_*
    overrides.

    'dp_dr' is None -- WITHHELD, with the reason in 'messages' -- for open
    shells (the UCPHF geometry response export is deferred). With nn_model it
    carries the derivative of the network's shifts.
    """
    result = _feature_call("response_derivatives", numbers, positions, **kwargs)
    for key in ("polarizability", "dp_dfield", "u_restricted", "u_alpha", "u_beta",
                "dp_alpha", "dp_beta", "dp_dr"):
        result[key] = _as_array(result[key])
    return result


def divide_conquer(numbers, positions, **kwargs):
    """DC-g-xTB (divide-and-conquer SCF), EXPERIMENTAL. Molecular.

    The reported 'free_energy' A = E - T*S_el is THE DC energy (the quantity
    the method is stationary in); 'energy' is the internal total. Keywords:
    preset ('conservative' / 'delocalized'), central_angstrom,
    buffer_angstrom, smooth ('becke:K' / 'erf:SIGMA'), charge, uhf, params and
    the scf_* overrides.

    READ 'warnings': smooth partitioning carries an over-binding bias that does
    NOT cancel between a complex and its fragments, and the DC gradient is
    approximate because the Yang-Lee DC energy is not variational.
    """
    result = _feature_call("divide_conquer", numbers, positions, **kwargs)
    result["gradient"] = _as_array(result["gradient"])
    return result


def spin_susceptibility(numbers, positions, **kwargs):
    """Local spin susceptibility chi(A,A') = dm_A/dh_A' (design section 9.1).
    Molecular, kT = 0.

    'chi' is (nshell, nshell) in atomic units, 'chi_atoms' its contraction to
    (nat, nat), and 'shell_atoms' the shell->atom map so a caller can redo the
    contraction rather than re-derive it. 'reference' is 'rhf-triplet' (a
    closed shell has a degenerate triplet, so one s_z solve supplies the whole
    response) or 'uhf' (the two spin channels are solved independently).

    Two identities come back as MEASURED numbers. 'sum_rule_residual' is
    max_A |sum_A' chi(A,A')|: summing the local perturbations rebuilds the
    UNIFORM spin field, whose occupied-virtual block vanishes, so it is exactly
    zero in exact arithmetic -- read it against 'max_abs', the scale of the
    matrix. 'symmetry_residual' is max |chi(A,A') - chi(A',A)|; chi is built
    ASYMMETRICALLY (row from the density response, column from the solve) and
    the Maxwell relation is asserted, never imposed. The diagonal is NEGATIVE.

    Keywords: charge, uhf, params, efield, the scf_* overrides, solvent /
    solvent_params and response_max_iterations (the design §2.2 cap, for testing
    the convergence report only).
    """
    result = _feature_call("spin_susceptibility", numbers, positions, **kwargs)
    for key in ("chi", "chi_atoms"):
        result[key] = _as_array(result[key])
    return result


def fermi_contact_couplings(numbers, positions, **kwargs):
    """The FERMI-CONTACT CHANNEL of the indirect nuclear spin-spin coupling
    (design section 9.2), per ordered nucleus pair. Molecular, kT = 0.

    THIS IS NOT J. K^FC is one of four channels; SD, PSO and DSO are typed as
    DEFERRED (each pair carries 'sd_deferred' / 'pso_deferred' / 'dso_deferred'
    naming the stage and what is missing), so 'is_complete' is False and 'j_hz'
    is None for EVERY pair. The honest partial number is 'fc_j_hz' -- the
    Fermi-contact channel ALONE in hertz -- which is None unless both nuclei
    have a tabulated magnetic isotope. Summing a deferred channel as zero is
    the failure the typed absence exists to prevent.

    'fc' is the reduced coupling K^FC in atomic units.
    'fermi_contact_symmetry_residual' is max |K^FC_NN' - K^FC_N'N| over the
    pairs present in both orders -- a Maxwell relation asserted, not imposed,
    because the matrix is built asymmetrically -- and is None rather than 0.0
    when fewer than two ordered pairs carry a value; read it against
    'fermi_contact_scale'.

    Keywords: as ``spin_susceptibility``. The full four-channel tensor is
    available through ``spin_spin_couplings``.
    """
    return _feature_call("fermi_contact_couplings", numbers, positions, **kwargs)


def spin_spin_couplings(numbers, positions, **kwargs):
    """Molecular indirect nuclear spin-spin coupling per ordered distinct pair.

    The FOUR CHANNELS ARE REPORTED SEPARATELY as well as summed: 'fc' and 'sd'
    (triplet responses), 'pso' (the imaginary/anti-Hermitian response) and
    'dso' (a frozen Tr[P0 h] by Becke quadrature), each an ISOTROPIC reduced
    coupling in atomic units, with 'k_total' also including the FC-SD cross
    term and 'j_hz' the coupling
    in HERTZ (None unless both nuclei have a tabulated magnetic isotope).
    'k_tensors_au' carries the per-channel 3x3 reduced tensors K_ab =
    d2E/dm_Na dm_N'b, including 'fc_sd_cross' and 'antisymmetry', the size
    of K_ab - K_ba.
    'j_tensor_hz' and 'j_anisotropy_hz' are the total tensor and its anisotropy
    in hertz. 'symmetry_residual' is max |J_NN' - J_N'N| in Hz, both orders
    computed from independent arithmetic. 'dso_grid' reports the quadrature's
    convergence over its three grid levels, with an electron-count check per
    level.

    Collinear UHF uses fixed spin populations and total spin direction
    along Cartesian z. The FC-SD cross term can contribute to the isotropic
    UHF result. [experimental] 'warnings' always carries a
    'MODEL [j fc]' line stating that the minimal valence basis has no core s
    shell and no nuclear cusp, so the Fermi-contact density is a model
    surrogate for |psi(0)|^2; the operator normalization itself is arbitrated
    against a Richardson-ladder finite-FC-field oracle.

    Keywords: as ``fermi_contact_couplings``.
    """
    return _feature_call("spin_spin_couplings", numbers, positions, **kwargs)


def nmr_shieldings(numbers, positions, **kwargs):
    """Orbital shielding tensors sigma_ab = d2E/dB_a dm_b in ppm per nucleus.

    Supports restricted and collinear UHF molecules at zero electronic
    temperature. The UHF result uses fixed spin populations and describes
    orbital shielding. The temperature-dependent spin shift requires a
    separate paramagnetic NMR model.

    The non-stationary 2n+1 on the field response U^B (the three solves
    ``magnetizability`` uses) with the PSO, pair-midpoint DSO and GIAO cross
    terms, on the pair-midpoint London Hamiltonian with the declared ``T^mag``
    extension. ``tmag=False`` is refused: without ``T^mag`` a nuclear moment
    couples to nothing. Each atom carries 'sigma_ppm' (3x3), 'sigma_iso_ppm',
    'anisotropy_ppm' and the three (gauge-dependent) pieces 'diamagnetic_ppm',
    'giao_cross_ppm', 'paramagnetic_ppm'.

    ``cell`` (3x3, bohr) and ``kpoints`` select a bulk insulator. The response
    to a uniform field then gives the nuclei of one primitive cell, without
    the gauge-dependent pieces.

    [experimental]: gated by identities (the interchange route, translation
    invariance, the one-centre closed form, a finite-B oracle); no core shells,
    so heavy nuclei miss their core shielding.

    Keywords: the SCF and ``response_*`` keywords of ``fermi_contact_couplings``
    plus ``tmag``.
    """
    return _feature_call("nmr_shieldings", numbers, positions, **kwargs)


def stability(numbers, positions, **kwargs):
    """Wavefunction stability analysis (design section 17 STAB): the lowest
    electronic-Hessian eigenvalues per channel with verdicts, plus the
    opt-in follow-into-the-basin mechanism.

    Report-only by default: internal-real, external-spin and
    external-complex channels on a restricted reference;
    unrestricted-internal, external-complex and external-generalized (spin
    flip, UHF to GHF) on UHF. ``follow_unstable=True`` descends every
    unstable INTERNAL channel (internal-real on RHF, unrestricted-internal on
    UHF; rotated guess + re-converged SCF, energy drop enforced) up to
    ``max_descents`` (default 3) with ``step_angle`` (default 0.3 rad) and
    reports the trajectory. The reference class is never switched: an
    external instability is reported in the warnings and not followed unless
    ``follow_external=True``, which includes ``follow_unstable`` and then
    minimizes the complex noncollinear spinor energy from the lowest external
    eigenvector. That solution is returned as 'generalized', beside the
    collinear reference the rest of the result describes. The broken-symmetry UHF is an explicit
    choice (``single_point(..., unrestricted=True, stabilize=True)`` or the
    CLI's ``--unrestricted --stab-follow``). Molecular and Gamma-point cells
    (``cell=``). The descent is REPORTED here, not
    applied to other calls: ``single_point(..., stabilize=True)`` returns the
    energy, gradient, charges and dipole of the stabilized reference, and the
    CLI's ``--stab-follow`` computes every property on it.

    Returns a dict: 'stable', 'unrestricted', 'stabilized', 'channels'
    (list of {'channel', 'lowest', 'verdict', 'resolution', 'dominant',
    'rotation_residual', 'converged', 'max_residual', 'warnings'}), 'descents'
    (list of {'channel', 'eigenvalue', 'theta', 'energy_before',
    'energy_after'}), 'generalized' (None, or {'channel', 'eigenvalue',
    'theta', 'energy_before', 'energy_after', 'spin_squared',
    'atomic_moments', 'imaginary_density_max_abs', 'orbital_energies',
    'cycles', 'converged'}), plus the design §2.2 report 'converged' / 'max_residual' / 'warnings'.

    Keywords: the SCF keywords plus ``follow_unstable``, ``max_descents``,
    ``step_angle``, ``tolerance`` (Davidson residual threshold),
    ``follow_external``.

    ``kpoints=(n1, n2, n3)`` (0.4.1): the property on that Gamma-centred k grid,
    computed as the n1 x n2 x n3 Born-von-Karman supercell at Gamma (the folding
    identity); extensive results are per primitive cell, and 'kpoints' / 'cells'
    in the result say what ran.
    """
    return _feature_call("stability", numbers, positions, **kwargs)


def lanczos_spectrum(numbers, positions, omegas, **kwargs):
    """Coupled dipole response of a molecule at every frequency from one
    Lanczos space, atomic units.

    ``omegas`` (Eh) are evaluated at ``omega + i width`` (``width`` in Eh,
    default 0.01). The recursion starts from the three dipole operators and
    applies the coupled response operator once per vector, up to ``vectors``
    (default 600) or until the relative residual of every frequency is below
    ``tolerance`` (default 1e-6). It needs no sum over unoccupied states and
    no solve per frequency.

    Keys: 'omegas', 'width', 'tensor' and 'tensor_imaginary' (n, 3, 3, bohr^3),
    'cross_section' (n, orientational average, bohr^2), 'residuals' (n),
    'poles' (m, Eh) and 'weights' (m, 3) with alpha(z) = sum_k w_k w_k^T /
    (poles_k^2 - z^2), 'static_polarizability', 'oscillator_strength_sum' (3, 3,
    exact for the basis; not the number of electrons), 'vectors', 'dimension',
    'converged', 'max_residual', 'warnings'. Keywords: ``time_odd_exchange``,
    charge, uhf, params, efield, solvent, solvent_params, nn_model and the
    scf_* overrides. Molecules only.
    """
    result = _feature_call(
        "lanczos_spectrum", numbers, positions, omegas=[float(w) for w in omegas], **kwargs
    )
    for key in (
        "omegas", "tensor", "tensor_imaginary", "cross_section", "residuals", "poles",
        "weights", "static_polarizability", "oscillator_strength_sum",
    ):
        result[key] = _as_array(result[key])
    return result


def quantum_metric(numbers, positions, cell, replication, **kwargs):
    """Quantum metric of the occupied bands of an insulator, atomic units.

    g_ab(k) = Re sum_{occupied v, empty c} Omega^a_cv(k)* Omega^b_cv(k) with the
    position matrix elements of the periodic field response, averaged over the
    k grid ``replication``. Its zone average is the spread of the electrons and
    fixes int_0^inf Re sigma_ab(w)/w dw = pi g_ab / V of independent particles
    (Souza, Wilkens and Martin 2000).

    Keys: 'metric' (3, 3, summed over the electrons of the cell), 'covariant'
    (without the atomic dipoles), 'spread' (metric per electron) in bohr^2,
    'conductivity_moment' (3, 3), 'k_points' (fractional), 'k_metric',
    'k_curvature', 'k_gap', 'conductivity' (n, 3, 3) at the frequencies
    ``omegas`` with the half width ``width`` (Eh), 'electrons', 'volume',
    'direct_gap', 'operator_hermiticity', 'messages', 'warnings'. Keywords:
    charge, uhf, params, nn_model and the scf_* overrides. Bulk cells only.
    """
    result = _feature_call(
        "quantum_metric", numbers, positions, cell, replication=list(replication), **kwargs
    )
    for key in (
        "metric", "covariant", "spread", "conductivity_moment", "k_points", "k_metric",
        "k_curvature", "k_gap", "omegas", "conductivity",
    ):
        result[key] = _as_array(result[key])
    return result


def dynamic_polarizability(numbers, positions, omegas, **kwargs):
    """Molecular dipole polarizability in bohr³ for closed or open shells.

    Each nonnegative frequency in ``omegas`` is in Hartree. Without damping,
    zero gives the isothermal derivative at fixed particle number. Positive
    frequencies hold the converged occupations fixed and must lie below the
    lowest pole by at least ``near_resonance_window`` (default 0.01 Eh).
    Optional positive ``damping`` gives the retarded response at omega+i*damping,
    including at zero real frequency. It uses the same reference ensemble.
    Post-SCF CPCM-X includes the restoring free energy at every frequency and
    width for real collinear references.
    ``time_odd_exchange=True`` adds the time-odd exchange kernel
    (A-B) = Delta + K^- (undamped, zero electronic temperature, off by
    default).

    Each entry contains ``tensor`` (3×3, real), ``regime``, ``omega`` and the
    lowest excitation in Eh and eV. With a positive width it also contains
    ``tensor_imaginary`` (3×3, bohr³) and ``damping`` (Eh).
    ``converged``, ``max_residual``, ``provenance`` and ``warnings`` report
    the status of the response solves.
    """
    results = _feature_call(
        "dynamic_polarizability", numbers, positions, omegas=list(omegas), **kwargs
    )
    for entry in results:
        entry["tensor"] = _as_array(entry["tensor"])
        if "tensor_imaginary" in entry:
            entry["tensor_imaginary"] = _as_array(entry["tensor_imaginary"])
    return results


def save_orbitals(numbers, positions, path, **kwargs):
    """Write the temperature-aware ORBITAL REPORT as JSON -- the CLI's
    ``--orbitals-save``, through the SAME writer. Molecular.

    Runs one SCF, builds the report at that run's OWN electronic temperature
    and SCF density tolerance, and writes ``path``; returns the path written.

    This is NOT "serialise what ``single_point(orbitals=True)`` returned". The
    file additionally carries the per-channel FERMI LEVEL, the kt the
    occupations were filled at, the frontier indices and the MEASURED deviation
    between the report's density and the SCF's -- and the writer REFUSES to
    create the file at all when that deviation exceeds the run's tolerance,
    because a mismatched occupation column drawn by a viewer is worse than no
    file. A caller re-serialising the arrays gets neither the provenance nor
    the refusal.

    Keywords: charge, uhf, params, efield, the scf_* overrides and solvent /
    solvent_params.
    """
    return _feature_call("save_orbitals", numbers, positions, path=path, **kwargs)


# ---------------------------------------------------------------------------
# surface wiring (design section 11c): periodic DC at Gamma, the DC
# stress, and the three MOLECULAR ANALYTIC response tensors.
#
# NAMING. ``cubic_force_constants`` / ``quartic_force_constants`` above are the
# PERIODIC PHONON tensors -- finite differences of the analytic supercell
# Hessian on a BvK torus. The two below are the MOLECULAR ANALYTIC ones (2n+1 /
# 2n+2 assemblies: no step, no truncation error) and refuse a cell. They are
# different objects, so they carry the ``analytic_`` prefix instead of
# shadowing a name that already means something else.
# ---------------------------------------------------------------------------


def periodic_dc(numbers, positions, cell, **kwargs):
    """DC-g-xTB on a periodic CELL at Gamma (the divide-and-conquer track), EXPERIMENTAL.

    The molecular ``divide_conquer`` under a cell: the partition is built on
    the TORUS (minimum-image distances) and the local eigenproblems see the
    folded Gamma Fock, so nothing about the DC reduction changes. An explicit
    k-point grid is REFUSED with the remedy -- DC on the Born-von-Karman
    supercell at Gamma is the same calculation by the folding identity.

    'free_energy' (A = E - T*S_el) is THE DC energy; 'energy' is the internal
    total. Keywords: preset ('conservative' / 'delocalized'), central_angstrom,
    buffer_angstrom, smooth ('becke:K' / 'erf:SIGMA'), charge, uhf, params and
    the scf_* overrides (no solvation: ALPB/CPCM are cluster constructions).

    READ 'warnings': smooth partitioning carries an over-binding bias that does
    NOT cancel between a complex and its fragments, and the DC gradient is
    approximate because the Yang-Lee DC energy is not variational.

    The STRESS of this run is ``dc_stress`` -- a separate call, because it
    needs this run's own partition and resolved electronic temperature.

    ``kpoints=(n1, n2, n3)`` (0.4.1): the property on that Gamma-centred k grid,
    computed as the n1 x n2 x n3 Born-von-Karman supercell at Gamma (the folding
    identity); extensive results are per primitive cell, and 'kpoints' / 'cells'
    in the result say what ran.
    """
    result = _feature_call("periodic_dc", numbers, positions, cell, **kwargs)
    result["gradient"] = _as_array(result["gradient"])
    return result


def dc_stress(numbers, positions, cell, **kwargs):
    """Stress tensor (Eh/bohr**3) of a periodic DC-g-xTB run. EXPERIMENTAL.

    The production strain path with the DC solver installed, so every strain
    leg reads the DC density and the DC energy-weighted density. EXACT in the
    single-subsystem limit (gated against the production Gamma stress); on a
    real partition it carries the same Yang-Lee residual the DC gradient does,
    and 'warnings' says which case this run is.

    The DC run happens HERE rather than being taken from ``periodic_dc``: the
    stress needs that run's partition and resolved electronic temperature, and
    two separate calls could disagree about the partition.

    'strain_step' is used only by the finite-difference fallback (the
    standalone-OFX diagnostic configuration); the production unified-exchange
    path is the analytic single-SCF tensor and ignores it.

    Keys: 'stress' (3, 3), 'pressure' (-tr(sigma)/3), 'volume', 'strain_step',
    'free_energy', 'energy', 'subsystems', 'electronic_kt', 'converged',
    'messages', 'warnings'. Keywords as ``periodic_dc`` plus strain_step.

    ``kpoints=(n1, n2, n3)`` (0.4.1): the property on that Gamma-centred k grid,
    computed as the n1 x n2 x n3 Born-von-Karman supercell at Gamma (the folding
    identity); extensive results are per primitive cell, and 'kpoints' / 'cells'
    in the result say what ran.
    """
    result = _feature_call("dc_stress", numbers, positions, cell, **kwargs)
    result["stress"] = _as_array(result["stress"])
    return result


def hyper_raman(numbers, positions, **kwargs):
    """Analytic hyper-Raman derivatives dbeta/dR (a.u. per bohr). Molecular,
    closed shell.

    The mixed 2n+2 engine on ONE nuclear slot and THREE field slots:
    dbeta_{abg}/dR_a = -Phi(R_a, F_a, F_b, F_g), with beta = -d3E/dF3 (the
    crate's sign). No finite differences anywhere.

    EXPENSIVE: all 27 field-index orders are assembled in their OWN slot order,
    per requested coordinate. ``coordinates=None`` asks for all 3N of them;
    pass a list of ``3*atom + axis`` integers to restrict it.

    Nothing is symmetrized, so 'field_permutation_asymmetry' is the assembly's
    OWN residual -- Kleinman symmetry is exact for the static tensor, so a
    large value is a defect of the assembly, not a property of the molecule.
    The report warns above 1e-8 relative to the largest element.

    ``response_max_iterations`` caps the CPHF and ``allow_unconverged=True``
    returns the tensor from an unconverged response (with 'converged' False and
    the WARNING [cpscf] lines) instead of refusing.

    Keys: 'coordinates', 'dbeta_dr' (n, 3, 3, 3), 'max_abs',
    'field_permutation_asymmetry', 'leg_solves', 'pair_solves', 'max_residual',
    'provenance', 'converged', 'messages', 'warnings'.
    """
    result = _feature_call("hyper_raman", numbers, positions, **kwargs)
    result["dbeta_dr"] = _as_array(result["dbeta_dr"])
    return result


def analytic_quartic_force_constants(numbers, positions, quadruples, **kwargs):
    """Molecular analytic quartic force constants Phi_abcd.

    NOT ``quartic_force_constants`` above: that one is the PERIODIC tensor
    (second finite differences of the analytic supercell Hessian on a BvK
    torus). This one is molecular and fully analytic, and refuses a cell.

    ``quadruples`` is a list of four-element index sequences. With
    ``patterns=None`` they are CARTESIAN coordinates (3*atom + axis) and the
    values are Eh/bohr**4; with ``patterns`` given -- a list of (nat, 3)
    displacement patterns -- they index that table and the values are Eh per
    unit**4 of the pattern variables (a mass-weighted normal mode L/sqrt(m)
    gives the constant in the normal-coordinate units VPT2 uses).
    'along_patterns' in the result says which.

    Integer-occupied self-consistent CPCM-X uses nuclear Taylor polarization
    for both closed and collinear open shells.

    EXPENSIVE: 3N first-order legs, one second-order pair solve per distinct
    unordered coordinate pair the request touches, and ~30 frozen-functional
    evaluations per quadruple.

    Every value is assembled in the SLOT ORDER given and nothing is
    symmetrized: ask for a quadruple twice in two orders to MEASURE the
    permutation asymmetry.

    Keys: 'quadruples', 'values' (n,), 'along_patterns', 'max_abs',
    'leg_solves', 'pair_solves', 'max_residual', 'provenance', 'converged',
    'messages', 'warnings'.
    """
    result = _feature_call(
        "analytic_quartic_force_constants",
        numbers,
        positions,
        quadruples=[list(q) for q in quadruples],
        **kwargs,
    )
    result["values"] = _as_array(result["values"])
    return result


def analytic_mixed_derivatives(numbers, positions, tuples, **kwargs):
    """Mixed analytic third or fourth derivatives over pattern, strain and
    field slots (v0.6.0), on a molecule (``cell=None``) or a periodic cell.

    ``tuples`` is text: tuples separated by ``;``, slots by ``,``. A slot is
    ``c<i>`` (Cartesian coordinate 3*atom + axis), ``p<i>`` (row i of
    ``patterns``; use c or p, not both), ``e<v>`` (engineering Voigt strain,
    v in 0..6 = xx yy zz yz xz xy, the ``elastic_constants`` convention) or
    ``f<a>`` (unit electric field along axis a). Three slots per tuple give
    third derivatives, four give fourth; one order per call. Values are Eh
    per unit of each slot variable, assembled in the slot order given and not
    symmetrized.

    On an unrestricted (open-shell) cell up to two strain slots per tuple are
    carried, and a warning names the strains whose values have not been
    compared with finite differences; field slots on a cell are refused, as is
    anything else the engines refuse, by name.

    Keys: 'tuples', 'values' (n,), 'leg_solves', 'pair_solves',
    'max_residual', 'provenance', 'converged', 'messages', 'warnings'.
    """
    result = _feature_call(
        "analytic_mixed_derivatives",
        numbers,
        positions,
        tuples=str(tuples),
        **kwargs,
    )
    result["values"] = _as_array(result["values"])
    return result


def analytic_quartic_force_constants_tensor(numbers, positions, **kwargs):
    """The FULL MOLECULAR analytic quartic tensor Phi_abcd (Eh/bohr**4, 2n+2).

    Every unordered quadruple a <= b <= c <= d of the 3N coordinates is
    assembled once and written into all its orderings. Closed and open shell
    (``uhf=``); a cell is refused. EXPENSIVE: C(3N + 3, 4) quadruples (126 for
    H2, 495 for water), each ~30 frozen-functional evaluations of orders 3-4.
    The selective forms are ``analytic_quartic_force_constants`` (explicit
    quadruples or patterns) and ``analytic_quartic_force_constants_block``.

    READ THE TWO RESIDUALS FIRST: 'permutation_asymmetry' (the
    ``permutation_samples`` quadruples, default 2, re-assembled in two further
    slot orders; 0 samples means NOT MEASURED) and 'translation_residual'.

    Keys: 'cartesian' (3N, 3N, 3N, 3N), 'max_abs', 'permutation_asymmetry',
    'permutation_samples', 'translation_residual', 'evaluations',
    'leg_solves', 'pair_solves', 'open_shell', 'provenance', 'converged',
    'messages', 'warnings'.
    """
    result = _feature_call("analytic_quartic_force_constants_tensor", numbers, positions, **kwargs)
    result["cartesian"] = _as_array(result["cartesian"])
    return result


def analytic_cubic_force_constants(numbers, positions, **kwargs):
    """MOLECULAR analytic cubic force constants Phi_abc (Eh/bohr**3, 2n+1).
    CLOSED and OPEN shell.

    NOT ``cubic_force_constants`` above: that one is the PERIODIC tensor
    (finite differences of the analytic supercell Hessian on a BvK torus).
    This one is molecular and fully analytic, and a cell is a typed refusal
    (the periodic Jet seed).

    The open-shell frozen-kernel engine branch -- per-spin legs on the coupled UCPHF and the
    unrestricted 2n+1 assembly -- is selected inside the library from the
    converged reference, so ``uhf=`` is the whole interface; 'open_shell' in
    the result says which branch ran.

    The full 3N x 3N x 3N tensor, filled from the a <= b <= c evaluations:
    (3N)**3/6 frozen-functional evaluations plus 3N CPHF solves.

    READ THE TWO RESIDUALS FIRST. 'translation_residual' is the sum rule
    Sum_kappa Phi_{ab,(kappa beta)} = 0 and 'permutation_asymmetry' is the
    disagreement between two slot orders of one triple; both are IDENTITIES of
    the exact tensor, so they measure the assembly and nothing else.
    ``permutation_samples`` defaults to 0, and the reported 0.0 then means NOT
    MEASURED -- 'permutation_samples' in the result says how many triples were
    sampled.

    Keys: 'cartesian' (3N, 3N, 3N), 'max_abs', 'permutation_asymmetry',
    'permutation_samples', 'translation_residual', 'evaluations',
    'solve_count', 'open_shell', 'provenance', 'converged', 'messages',
    'warnings'.
    """
    result = _feature_call("analytic_cubic_force_constants", numbers, positions, **kwargs)
    result["cartesian"] = _as_array(result["cartesian"])
    return result


def analytic_cubic_force_constants_along(numbers, positions, patterns, triples, **kwargs):
    """MOLECULAR analytic cubic force constants on caller displacement patterns
    (directional 3rd order, Eh per unit**3 of the pattern variables).

    Uses the same analytic methods as ``analytic_cubic_force_constants``.
    Integer-occupied open-shell self-consistent CPCM-X uses coupled spin
    nuclear Taylor polarization. ``patterns`` is a list of (nat, 3)
    displacement tables and ``triples`` names pattern indices.

    Keys: 'triples', 'values' (n,), 'max_abs', 'permutation_asymmetry',
    'evaluations', 'solve_count', 'provenance', 'converged', 'messages',
    'warnings'.
    """
    result = _feature_call(
        "analytic_cubic_force_constants_along",
        numbers,
        positions,
        patterns=patterns,
        triples=[list(t) for t in triples],
        **kwargs,
    )
    result["values"] = _as_array(result["values"])
    return result


def analytic_cubic_force_constants_block(numbers, positions, coordinates, **kwargs):
    """MOLECULAR analytic cubic force constants on a coordinate block
    (Eh/bohr**3): the sub-tensor over ``coordinates`` (3*atom + axis) through
    unit patterns, so a block entry is bit-near-identical to the same
    full-tensor entry.

    Keys: same as ``analytic_cubic_force_constants_along``, with 'triples'
    as coordinates.
    """
    result = _feature_call(
        "analytic_cubic_force_constants_block",
        numbers,
        positions,
        coordinates=list(coordinates),
        **kwargs,
    )
    result["values"] = _as_array(result["values"])
    return result


def anharmonic_intensities(numbers, positions, **kwargs):
    """Anharmonic IR (and optionally Raman) intensities. Molecular.

    Beyond the double-harmonic approximation in BOTH senses, reported
    separately and named on every band: MECHANICAL anharmonicity (the
    first-order vibrational wavefunction in the cubic force field) and
    ELECTRICAL anharmonicity (the second property derivative with respect to
    the normal coordinates). Fundamentals, OVERTONES and COMBINATION bands
    are all reported, each beside its double-harmonic value -- exactly 0.0
    for the two forbidden kinds, which is what makes the correction visible.

    Keywords: charge, uhf, params, raman, mechanical, electrical,
    third_dipole_derivative, overtones, combinations, mode_step, richardson,
    minimum_frequency_cm, route, the scf_* overrides, solvent /
    solvent_params / cpcmx / cpcmx_mode.

    'route' is the FORCE-FIELD route and the returned 'route' is the one that
    RAN: an intensity whose mechanical anharmonicity came from a
    mode-differenced force field does not report itself as analytic.

    TRUNCATION: first order in the wavefunction, property surface at 2nd
    order (3rd for mu on request). NOT the complete VPT2 intensity term list;
    'messages' says so on every run. d3(alpha)/dq^3 is a fifth energy
    derivative and asking for it is a typed refusal, never a dropped term.
    """
    result = _feature_call("anharmonic_intensities", numbers, positions, **kwargs)
    return result


def optimize_excited_state(numbers, positions, **kwargs):
    """Excited-state geometry optimization of a molecule, or of the atoms of
    a fixed ``cell`` ((3, 3) in bohr).

    The root is selected by the normalized overlap of spin-resolved AO
    transition densities across geometries. The gradient is evaluated for
    the selected root, and 'root_changes' reports crossings. An overlap
    below tracking_threshold is reported or refused according to
    refuse_on_lost_tracking.

    Keywords: state (1-based), charge, uhf, params, n_states, td_method,
    td_triplet, td_tolerance, tracking_threshold, refuse_on_lost_tracking,
    ground_state_minimum, max_iterations, gradient_tolerance, the scf_*
    overrides, solvent / solvent_params, cell and kpoints. kpoints=(n1, n2, n3)
    relaxes all atoms of the Born-von Karman supercell, which 'positions' and
    'gradient' then list with the a1 translation slowest.

    The adiabatic excitation energy requires the ground-state minimum energy
    in Hartree and convergence of the excited optimization and its electronic
    response. The emission-side vertical gap is evaluated at the final
    excited geometry.
    """
    result = _feature_call("optimize_excited_state", numbers, positions, **kwargs)
    for key in ("positions", "gradient"):
        result[key] = _as_array(result[key])
    return result


def franck_condon(numbers, positions, positions_excited, **kwargs):
    """Franck-Condon vibronic band from two geometries. Molecular.

    'positions' is the optimized GROUND geometry, 'positions_excited' the
    optimized EXCITED one; 'state' (1-based) names the root whose ANALYTIC
    excited-state Hessian is taken there. The excited geometry is
    Eckart-aligned onto the ground one and the Duschinsky rotation's
    ORTHOGONALITY is measured, not imposed ('orthogonality_residual').

    'sum_rule_fraction' is what fraction of the band the truncation
    ('max_quanta_per_mode', 'max_total_quanta') captured -- 1 in the complete
    limit. Read every intensity against it.

    The intensity IS the Franck-Condon factor (scaled by
    'oscillator_strength'); it is NOT a cross-section -- no frequency factor,
    no Herzberg-Teller term, no temperature. 'converged' covers both Hessians.
    The ground Hessian's own status and provenance are in 'ground_hessian'.
    """
    result = _feature_call(
        "franck_condon",
        numbers,
        positions,
        positions_excited=np.ascontiguousarray(positions_excited, dtype=np.float64),
        **kwargs,
    )
    for key in ("huang_rhys", "ground_frequencies_cm", "excited_frequencies_cm"):
        result[key] = _as_array(result[key])
    return result


def analytic_quartic_force_constants_block(numbers, positions, coordinates, **kwargs):
    """MOLECULAR analytic quartic force constants on a coordinate block
    (Eh/bohr**4): every a<=b<=c<=d quadruple within ``coordinates``
    (3*atom + axis), through the same 2n+2 engine the full Cartesian request
    uses, so a block entry is bit-identical to the same entry there.

    Closed AND open shell (the open-shell frozen-kernel engine branch is chosen inside the library).
    The quadruple count grows as n(n+1)(n+2)(n+3)/24 in the block size.

    Keys: same as ``analytic_quartic_force_constants``, with 'quadruples' as
    coordinates and 'along_patterns' always False.

    Solvation: ALPB via solvent=, and CPCM-X via cpcmx= / cpcmx_mode= (scf,
    post-scf, electrostatic). CPCM-X PARAMETER PROVENANCE -- no constant of
    the restoring term was fitted to g-xTB; the COSMO-RS constants, the
    solvent sigma-surfaces and the SMD tensions are CPCM-X's own gtb/xtb
    sets, transferred as they ship (docs/solvation.md).
    """
    result = _feature_call(
        "analytic_quartic_force_constants_block",
        numbers,
        positions,
        coordinates=list(coordinates),
        **kwargs,
    )
    result["values"] = _as_array(result["values"])
    return result


# ---------------------------------------------------------------------------
# Attribute access on every returned dict (`res.energy` == `res["energy"]`).
#
# Applied HERE, ONCE, over `__all__` -- not at the ~45 `return` statements
# above. A wrapper added later is covered the moment its name joins `__all__`,
# so this cannot go out of date the way a per-return-site convention does, and the
# conversion is the LAST thing that happens to a result, after every wrapper
# has finished mutating its dict in place.
#
# Classes are skipped: `ResultDict` is exported as a type, not as a callable
# that returns results.
# ---------------------------------------------------------------------------
for _name in __all__:
    _exported = globals()[_name]
    if callable(_exported) and not isinstance(_exported, type):
        globals()[_name] = _attribute_results(_exported)
del _name, _exported
