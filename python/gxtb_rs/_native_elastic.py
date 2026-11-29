# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of gxtb-rs.
"""Elasticity, strain response and equations of state for periodic structures."""

import numpy as np

from ._native_inputs import _as_array, _feature_call


def elastic_constants(numbers, positions, cell, **kwargs):
    """Second-order elastic constants (Voigt 6x6). Periodic.

    Two routes, and 'route' says which one ran. The DEFAULT is the ANALYTIC
    2n+1 tensor of design §7 (strain response) -- six Voigt strain CPHF solves, no finite
    difference in the value, so 'strain_step' is inert on it. It serves
    closed-shell cells in the gas phase with the cold EEQ-BC basis, no
    external field and no electronic temperature; any other configuration
    falls back to the finite-difference cross gate with the reason in
    'route_reason'. ``finite_difference=True`` selects that cross gate
    explicitly.

    Keywords: charge, uhf, params, relax_ions, strain_step,
    finite_difference and the scf_* overrides. Returns 'voigt' (Eh/bohr**3)
    and 'voigt_gpa', the Voigt bulk modulus in both units, the reference
    'base_stress', the 'symmetry_deviation' / 'cauchy_violation' /
    'zener_ratio' diagnostics, and 'route' / 'route_reason' / 'converged' /
    'warnings' / 'provenance'. The analytic route adds the MEASURED
    'interchange_asymmetry', the 'clamped' / 'frozen' / 'response' blocks and,
    under relax_ions, 'internal_strain', 'internal_strain_correction',
    'internal_strain_acoustic_residual', 'hessian_acoustic_residual' and
    'modes_kept'.

    ``kpoints=(n1, n2, n3)`` (0.4.1): the property on that Gamma-centred k grid,
    computed as the n1 x n2 x n3 Born-von-Karman supercell at Gamma (the folding
    identity); extensive results are per primitive cell, and 'kpoints' / 'cells'
    in the result say what ran.
    """
    result = _feature_call("elastic_constants", numbers, positions, cell, **kwargs)
    for key in ("voigt", "voigt_gpa", "base_stress"):
        result[key] = _as_array(result[key])
    for key in ("clamped", "frozen", "response", "internal_strain",
                "internal_strain_correction"):
        if key in result:
            result[key] = _as_array(result[key])
    return result


def third_order_elastic_constants(numbers, positions, cell, **kwargs):
    """Third-order elastic constants C3_abc (EXPERIMENTAL). Periodic.

    73 stress SCFs, ENGINEERING strain -- NOT Brugger constants. CHECK
    'warnings': a permutation asymmetry above 3e-3 Eh/bohr**3 is an
    integrability (Maxwell) violation of the analytic stress, not FD noise.

    ``kpoints=(n1, n2, n3)`` (0.4.1): the property on that Gamma-centred k grid,
    computed as the n1 x n2 x n3 Born-von-Karman supercell at Gamma (the folding
    identity); extensive results are per primitive cell, and 'kpoints' / 'cells'
    in the result say what ran.
    """
    result = _feature_call(
        "third_order_elastic_constants", numbers, positions, cell, **kwargs
    )
    for key in ("voigt", "voigt_gpa"):
        result[key] = _as_array(result[key])
    return result


def fourth_order_elastic_constants(numbers, positions, cell, **kwargs):
    """Fourth-order elastic constants C4_abcd (EXPERIMENTAL). Periodic.

    The default stress-difference route uses 244 stress calculations, with
    a third difference that amplifies numerical noise by 1/h**3.
    ``route="analytic"`` evaluates the pure-strain tensor from the restricted
    electronic response. The reported Voigt tensor is in Hartree/bohr**3.

    ``kpoints=(n1, n2, n3)`` (0.4.1): the property on that Gamma-centred k grid,
    computed as the n1 x n2 x n3 Born-von-Karman supercell at Gamma (the folding
    identity); extensive results are per primitive cell, and 'kpoints' / 'cells'
    in the result say what ran.
    """
    result = _feature_call(
        "fourth_order_elastic_constants", numbers, positions, cell, **kwargs
    )
    result["voigt"] = _as_array(result["voigt"])
    return result


def elastic_moduli(numbers, positions, cell, **kwargs):
    """Born stability, Voigt/Reuss/Hill moduli and sound velocities. Periodic.

    Keywords: relax_ions, strain_step, charge, uhf, params and the scf_*
    overrides.

    CHECK 'stable' FIRST. When the Born criteria fail, 'moduli' and 'acoustic'
    are None rather than numbers: an unstable cell lowers its energy under some
    strain, so a bulk modulus for it has no referent.

    ``kpoints=(n1, n2, n3)`` (0.4.1): the property on that Gamma-centred k grid,
    computed as the n1 x n2 x n3 Born-von-Karman supercell at Gamma (the folding
    identity); extensive results are per primitive cell, and 'kpoints' / 'cells'
    in the result say what ran.
    """
    result = _feature_call("elastic_moduli", numbers, positions, cell, **kwargs)
    for key in ("voigt", "stability_eigenvalues"):
        result[key] = _as_array(result[key])
    return result


def christoffel_velocities(numbers, positions, cell, **kwargs):
    """Direction-resolved acoustic changes and the anisotropic Debye temperature.

    Keywords: relax_ions, strain_step, finite_difference, polar_samples,
    directions (a list of [x, y, z]), strain, charge, uhf, params and the
    scf_* overrides. Periodic.

    The source records the elastic route, ion treatment and stress scale.
    The current-cell wave operator includes the reference Cauchy stress.
    The optional strain deforms the cell before evaluation.

    Quasi-longitudinal is MEASURED: each branch carries
    'longitudinal_projection' = |p.n| and the largest one is labelled quasi-L.
    A branch whose Christoffel eigenvalue is not positive has
    'velocity_m_per_s' None and the whole sphere's 'averages' is None -- an
    unstable direction is reported, never clamped.

    ``kpoints=(n1, n2, n3)`` (0.4.1): the property on that Gamma-centred k grid,
    computed as the n1 x n2 x n3 Born-von-Karman supercell at Gamma (the folding
    identity); extensive results are per primitive cell, and 'kpoints' / 'cells'
    in the result say what ran.
    """
    result = _feature_call("christoffel_velocities", numbers, positions, cell, **kwargs)
    return result


def quasi_harmonic(numbers, positions, cell, **kwargs):
    """Quasi-harmonic thermal expansion: V(T), alpha_V(T), B_T(T), C_p - C_v.

    Keywords: replication, scales, temperatures, form ('vinet' or
    'birch-murnaghan'), charge, uhf, params and the scf_* overrides. Periodic.

    COST: one analytic supercell Hessian PER SAMPLED VOLUME.

    alpha_V is the identity (dS/dV)_T / B_T, not a temperature difference of
    V(T). Each entry in volume_diagnostics carries the solver verdict, warnings
    and any refusal reason. Only stable, converged volumes enter the fit.
    refused_volumes lists imaginary frequencies and refused_temperatures
    describes unsuccessful fits. Requires three-dimensional periodicity.
    """
    return _feature_call("quasi_harmonic", numbers, positions, cell, **kwargs)


def electrostriction(numbers, positions, cell, **kwargs):
    """Electrostriction M_ijkl = (1/4pi) d eps_inf_ij / d eps_kl. Periodic.

    Keywords: replication, route ('strain-differences' or 'analytic'),
    strain_step, columns, rotation_probe ('yz', 'xz' or 'xy'), charge, uhf,
    params and the scf_* overrides.

    This is a LABELLED finite difference: the analytic (eps, F, F) assembly is
    a typed refusal (route='analytic') naming what is missing, because the
    analytic field slot is molecular-only under PBC while the strain slot
    needs a cell. Read 'provenance'.

    Conventions, each a way to publish a wrong number under a right name: the
    affine strain A -> A(1+eps)^T with FRACTIONAL coordinates fixed;
    CONV-VOIGT engineering shears; eps_inf and never eps_0; and the
    (1/4pi) d eps / d eps convention rather than the fixed-volume
    polarizability one -- 'polarizability_convention' is the exact conversion
    and differs by a pure trace term.

    'minor_symmetry' is EXACTLY zero by construction (a symmetric strain probe
    cannot resolve the antisymmetric part), so it is reported and not
    asserted; pass 'rotation_probe' for the measurement that makes it
    non-vacuous.
    """
    return _feature_call("electrostriction", numbers, positions, cell, **kwargs)


def piezo_higher(numbers, positions, cell, **kwargs):
    """d e / d eps, and d e / d F when an electrostriction grid is given.

    Keywords: replication, route, inner_step, outer_step, columns,
    directions, relax_ions, electrostriction_replication, charge, uhf, params
    and the scf_* overrides. Periodic.

    CLAMPED and RELAXED ion are separate keys and are never summed: the
    relaxed-ion value is the measurable one, the clamped-ion value is what a
    calculation that forgets the internal relaxation returns. With
    relax_ions=True every strained corner is relaxed at FIXED CELL first,
    because du/dv = -Phi^+ Lambda is an equilibrium identity.

    'outer_step' defaults to 6.4e-2, an order of magnitude coarser than every
    other strain step here, and the reason is measured: this stencil
    differences a quantity that is itself a central difference, so e carries a
    step-like floor that the outer difference divides by 2h. Read
    'status_census' and 'ratio_windows' before reading the tensor.

    Passing 'electrostriction_replication' also fills 'field_derivative'
    at fixed Cartesian electric field. The tensor includes the reported
    electrostriction, volume and signed polarization transport terms.
    """
    return _feature_call("piezo_higher", numbers, positions, cell, **kwargs)


def equation_of_state(numbers, positions, cell, **kwargs):
    """E(V) fitted to Birch-Murnaghan and Vinet. Periodic.

    Keywords: scales (linear lattice scale factors), charge, uhf, params and
    the scf_* overrides. Energies only, so this is the cheapest periodic route
    and an INDEPENDENT second opinion on the elastic bulk modulus.

    Quote 'b0_spread_gpa' as the error bar, not either fit's residual: the two
    forms extrapolate differently and their disagreement is the honest one,
    while a residual only measures the fit to the points it was given.

    ``kpoints=(n1, n2, n3)`` (0.4.1): the property on that Gamma-centred k grid,
    computed as the n1 x n2 x n3 Born-von-Karman supercell at Gamma (the folding
    identity); extensive results are per primitive cell, and 'kpoints' / 'cells'
    in the result say what ran.
    """
    result = _feature_call("equation_of_state", numbers, positions, cell, **kwargs)
    for key in ("volumes", "energies", "scales"):
        result[key] = _as_array(result[key])
    return result


def piezoelectric_tensor(numbers, positions, cell, **kwargs):
    """PROPER piezoelectric tensor e (the piezoelectric response, theory section 19). Periodic.

    ``e[alpha][I]`` in e/bohr**2: polarization rows ``alpha = x, y, z``, Voigt
    strain columns ``I = xx, yy, zz, yz, xz, xy`` in the ENGINEERING amplitude
    convention. 'clamped_c_per_m2' is the same tensor in C/m**2.

    The route is the strain finite difference of the REDUCED Berry phase with
    the prefactor held at the unstrained cell, PLUS the AES atomic-dipole leg.
    Both legs come back separately ('phase_leg', 'aes_leg') on purpose: a route
    that DROPS the AES leg still passes every symmetry gate. 'improper' is what
    differentiating P(eps) naively gives, 'convective' is the term between the
    two, and 'route_deviation' is max |clamped - (improper - convective)| --
    the algebra of section 19.3 as a measured number.

    READ 'column_determined' (3, 6). P is a Wilson-loop phase, so a lattice
    direction with fewer than three BvK divisions carries NO string and the
    Cartesian components depending on it are UNDETERMINED; such entries are
    left at ZERO and named in 'warnings', which a caller reading 'clamped'
    alone cannot distinguish from a symmetry zero. A column not selected by
    ``columns`` is likewise False there, so "not asked for" and "not
    determined" are one typed statement rather than two different zeros.

    Keywords: replication (default (3, 3, 3)), strain_step, relax_ions,
    strain_charge, columns (6 bools), charge, uhf, params and the scf_*
    overrides. ``relax_ions=True`` REFUSES a geometry that is not at internal
    equilibrium; ``strain_charge=True`` also builds d = e*C^-1
    ('strain_charge_pc_per_n' in pC/N).
    """
    result = _feature_call("piezoelectric_tensor", numbers, positions, cell, **kwargs)
    for key in (
        "clamped",
        "clamped_c_per_m2",
        "phase_leg",
        "aes_leg",
        "improper",
        "convective",
        "relaxed",
        "relaxed_c_per_m2",
        "relaxed_correction",
        "strain_charge",
        "strain_charge_pc_per_n",
        "elastic_constants",
        "polarization",
        "polarization_quantum",
    ):
        result[key] = _as_array(result[key])
    # NOT `_as_array`: these are boolean masks, and a float view of a
    # determination flag is exactly the shape of thing that gets summed.
    for key in ("determined", "column_determined"):
        result[key] = np.asarray(result[key], dtype=bool)
    return result
