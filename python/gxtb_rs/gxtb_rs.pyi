# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of gxtb-rs.
"""Type stubs for the compiled ``gxtb_rs`` PyO3 extension.

ATOMIC UNITS throughout: positions Bohr, energies Hartree, gradients
Hartree/Bohr, dipole e*Bohr, Hessian Hartree/Bohr**2. The eV / Angstrom
conversions live in the ASE wrapper, not here.

Return values are plain ``dict``s; the keys are documented on the
corresponding ``gxtb_rs.gxtb_native`` wrapper, which is the supported API.

Every feature entry point backed by a library ``…Report`` (design §11c (the surface-wiring backlog))
returns ``messages`` (what the CLI prints, in order) and ``warnings`` (the
subset that crossed a threshold) alongside its arrays. The warnings are
load-bearing: they carry the withheld-Γ-term, integrability and VPT2-validity
verdicts that decide whether the numbers beside them mean anything.
"""

from typing import Any, List, Literal, Mapping, Optional, Sequence, TypedDict

import numpy as np
import numpy.typing as npt

__version__: str

class MagneticGammaSpinResult(TypedDict):
    alpha_electrons_per_magnetic_cell: float
    beta_electrons_per_magnetic_cell: float
    alpha_density: list[list[list[float]]]
    beta_density: list[list[list[float]]]

_DiagnosticKind = Literal[
    "magnetic-gamma-scf", "converse-nmr", "projected-direct-nmr",
    "spectral-polarizability", "taylor", "third-field-derivative",
    "streamed-gradient", "occupation", "spectral", "screened", "synthetic-magnetism",
]

class _DiagnosticTag(TypedDict):
    kind: _DiagnosticKind

class DiagnosticTaylorCoefficient(TypedDict):
    alpha: list[int]
    energy_coefficient: float
    energy_derivative: float
    stationarity_defect_hartree: float
    normalization_energy_hartree: float

class ResponseDiagnosticResult(_DiagnosticTag, total=False):
    model: str
    flux_numerator: int
    flux_denominator: int
    plane: list[int]
    lattice_transform: list[list[int]]
    momentum_mesh: list[int]
    magnetic_replication: list[int]
    primitive_plane_area_bohr2: float
    magnetic_field_atomic_units: list[float]
    electronic_energy_hartree_per_magnetic_cell: float
    electronic_energy_hartree_per_primitive_cell: float
    reference_electronic_energy_hartree_per_magnetic_cell: float
    electrons_per_magnetic_cell: float
    density: list[list[list[float]]]
    overlap: list[list[list[float]]]
    spin: MagneticGammaSpinResult
    converged: bool
    reference_cycles: int
    scf_cycles: int
    residual: float
    occupation_residual: float
    zero_field_metric_difference: float
    zero_field_core_difference_hartree: float
    acp_included: bool
    multipoles_included: bool
    zero_field_acp_projector_difference: float
    warnings: list[str]
    sigma_ppm: list[list[list[float]]]
    cell_volume_bohr_cubed: float
    kpoints: list[int]
    relative_residual: float
    operator_applications: int | list[int]
    provenance: str
    bare_tensor_bohr_cubed: list[list[float]]
    screened_tensor_bohr_cubed: list[list[float]]
    delta_particles_per_atomic_field: list[float]
    relative_residuals: list[float]
    coefficients: list[DiagnosticTaylorCoefficient]
    direction_units: str
    solve_count: int
    derivative_atomic_units: list[list[list[float]]]
    max_response_residual: float
    energy_hartree: float
    free_energy_hartree: float
    gradient_hartree_per_bohr: list[list[float]]
    adjoint_legs: list[str]
    derivative_families: list[str]
    delta_mu_hartree: list[float]
    delta_f: list[list[list[float]]]
    delta_particles: list[float]
    fermi_dos_inverse_hartree: list[float]
    transfer_fractional: list[float]
    delta_density: list[list[list[float]]]
    iterations: int
    magnetization_au: list[float]
    dm_dmu_au_per_hartree: list[float]
    chern: float
    minimum_gap_hartree: float
    chemical_potential_margin_hartree: float
    k_points: int

def simd_instruction_set() -> str: ...
def response_diagnostic(request: str) -> ResponseDiagnosticResult: ...

class _MagneticGammaOptional(TypedDict, total=False):
    zero_field_acp_projector_difference: float
    spin: MagneticGammaSpinResult

class MagneticGammaScfResult(_MagneticGammaOptional):
    kind: Literal["magnetic-gamma-scf"]
    model: Literal[
        "restricted-gamma-pair-midpoint-orbital-scc",
        "unrestricted-gamma-pair-midpoint-orbital-scc",
    ]
    flux_numerator: int
    flux_denominator: int
    plane: list[int]
    lattice_transform: list[list[int]]
    momentum_mesh: list[int]
    magnetic_replication: list[int]
    primitive_plane_area_bohr2: float
    magnetic_field_atomic_units: list[float]
    electronic_energy_hartree_per_magnetic_cell: float
    electronic_energy_hartree_per_primitive_cell: float
    reference_electronic_energy_hartree_per_magnetic_cell: float
    electrons_per_magnetic_cell: float
    density: list[list[list[float]]]
    overlap: list[list[list[float]]]
    converged: bool
    reference_cycles: int
    scf_cycles: int
    residual: float
    occupation_residual: float
    zero_field_metric_difference: float
    zero_field_core_difference_hartree: float
    acp_included: bool
    multipoles_included: bool
    warnings: list[str]

def periodic_magnetic_gamma_scf(
    numbers: npt.NDArray[np.int64],
    positions: npt.NDArray[np.float64],
    cell: npt.NDArray[np.float64],
    flux_numerator: int | Sequence[int],
    flux_denominator: int,
    plane: Sequence[int],
    *,
    mesh: Sequence[int] = ...,
    include_acp: bool = ...,
    include_multipoles: bool = ...,
    charge: int = ...,
    uhf: int = ...,
    params: str | None = ...,
    scf_max_cycles: int | None = ...,
    scf_energy_tol: float | None = ...,
    scf_density_tol: float | None = ...,
    scf_residual_tol: float | None = ...,
    mixer: str | None = ...,
    etemp: float | None = ...,
) -> MagneticGammaScfResult: ...

class ConverseNmrResult(TypedDict):
    kind: Literal["converse-nmr"]
    sigma_ppm: list[list[list[float]]]
    cell_volume_bohr_cubed: float
    kpoints: list[int]
    converged: bool
    relative_residual: float
    operator_applications: int
    provenance: str
    warnings: list[str]

def converse_nmr_shieldings(
    numbers: npt.NDArray[np.int64],
    positions: npt.NDArray[np.float64],
    cell: npt.NDArray[np.float64],
    *,
    kpoints: Sequence[int] | None = ...,
    real_cutoff_bohr: float | None = ...,
    reciprocal_cutoff_inverse_bohr: float | None = ...,
    charge: int = ...,
    uhf: int = ...,
    params: str | None = ...,
    scf_max_cycles: int | None = ...,
    scf_energy_tol: float | None = ...,
    scf_density_tol: float | None = ...,
    scf_residual_tol: float | None = ...,
    mixer: str | None = ...,
    etemp: float | None = ...,
    response_max_iterations: int | None = ...,
    response_tolerance: float | None = ...,
    response_accept_residual: float | None = ...,
    response_divergence_factor: float | None = ...,
    response_min_denominator: float | None = ...,
    response_preconditioner_floor: float | None = ...,
) -> ConverseNmrResult: ...

class ProjectedDirectNmrResult(TypedDict):
    kind: Literal["projected-direct-nmr"]
    model: Literal["scf-grid-projected-valence-adjoint"]
    sigma_ppm: list[list[list[float]]]
    cell_volume_bohr_cubed: float
    kpoints: list[int]
    converged: bool
    relative_residual: float
    operator_applications: int
    provenance: str
    warnings: list[str]

def projected_direct_nmr_shieldings(
    numbers: npt.NDArray[np.int64],
    positions: npt.NDArray[np.float64],
    cell: npt.NDArray[np.float64],
    *,
    kpoints: Sequence[int] | None = ...,
    real_cutoff_bohr: float | None = ...,
    reciprocal_cutoff_inverse_bohr: float | None = ...,
    charge: int = ...,
    uhf: int = ...,
    params: str | None = ...,
    scf_max_cycles: int | None = ...,
    scf_energy_tol: float | None = ...,
    scf_density_tol: float | None = ...,
    scf_residual_tol: float | None = ...,
    mixer: str | None = ...,
    etemp: float | None = ...,
    response_max_iterations: int | None = ...,
    response_tolerance: float | None = ...,
    response_accept_residual: float | None = ...,
    response_divergence_factor: float | None = ...,
    response_min_denominator: float | None = ...,
    response_preconditioner_floor: float | None = ...,
) -> ProjectedDirectNmrResult: ...

#: Angstrom -> bohr, ``1 / a_0`` with ``a_0 = 0.529177210903 A`` (CODATA 2018).
#: THE project's conversion factor, from ``molecule::BOHR_PER_ANGSTROM``.
#: Use this rather than ``ase.units.Bohr``, which is an older CODATA and
#: differs by 6.41e-10 relative -- a geometry disagreement between surfaces.
BOHR_PER_ANGSTROM: float

_Numbers = npt.NDArray[np.int64]
_Positions = npt.NDArray[np.float64]
#: A 1-D float array. Same runtime type as `_Positions` (numpy typing carries
#: no shape); the two names say which rank the entry point produces.
_Vector = npt.NDArray[np.float64]

# ---------------------------------------------------------------------------
# Result types.
#
# Every dict-returning entry point below is annotated with its OWN `TypedDict`
# instead of a blanket `dict[str, Any]`, so a type checker catches a mistyped
# KEY (`result["tensro"]`) rather than accepting every string.
#
# THE DRIFT GATE IS THE POINT. These key lists are a parallel copy of the
# `set_item("...")` literals in `src/python.rs`, which is exactly the shape of
# thing that goes out of date. `python/tests/test_result_stubs.py` parses those literals
# back out of the Rust source, resolves each `def`'s return annotation to the
# class below, and FAILS if a key was renamed, added or dropped on one side
# only. Two mechanical facts it has to know about, both asserted there rather
# than assumed:
#
#   * several entry points build their dict through a SHARED HELPER rather
#     than inline `set_item`s -- `set_solve_report` (converged / max_residual /
#     warnings), `set_report_log` (messages / warnings), `set_report_and_solve`
#     (both), `set_dc_calculation_items` (the DC energy block),
#     `phonon_grid_into_dict` (`phonons`) and `run_bands_dos` (`bands` / `dos`).
#     The test adds each helper's keys to the function that calls it.
#   * only the TOP-LEVEL dict is typed. Nested dicts (`excitations`'
#     `dominant` entries, `fermi_contact_couplings`' `pairs`, the `identities`
#     / `sum_rules` sub-dicts) are `Any`, and the gate compares only the keys
#     set on the dict the function RETURNS.
#
# Annotations are deliberately CONSERVATIVE: a value is typed only where the
# Rust expression makes its Python type unambiguous (a `PyArray1`/`PyArray2`
# construction, a `format!("{:?}")` string, the report keys). Everything else
# is `Any` -- a wrong annotation would be worse than an absent one, and the
# units and meanings live in the `gxtb_rs.gxtb_native` wrapper docstrings,
# which are the supported API.
#
# Every class is `total=False`. These dicts are assembled key by key in Rust
# and several entry points set DISJOINT key sets per route:
# `born_charges(source="model")` sets `born`/`raw_tensors`/`static_charges`
# and `source="dfpt"` sets `tensors`/`frozen`/`ionic` -- never both;
# `calculate` adds `nn_force_mode` only under `nn_model=`;
# `piezoelectric_tensor` omits the relaxed-ion block when the internal-strain
# solve is withheld. A `total=True` stub would promise a type checker that
# every key is always present, which is false on the route that does not
# produce it. Each class names the keys that are set inside a branch rather
# than unconditionally.
# ---------------------------------------------------------------------------

class CalculateResult(TypedDict, total=False):
    # Set only on some branch/route: nn_force_mode, nn_force_correction_max, gradient, charges, orbitals
    energy: Any
    free_energy: Any
    electronic_entropy: Any
    nn_force_mode: str
    nn_force_correction_max: Any
    gradient: Any
    charges: _Vector
    dipole: _Vector | None
    energy_breakdown: Any
    orbitals: Any
    converged: bool | None
    max_residual: float | None
    warnings: list[str]
    stability_descents: int | None
    stabilized: bool | None
    stability_warnings: list[str] | None

class PeriodicCalculateResult(TypedDict, total=False):
    # Set only on some branch/route: gradient, stress, charges
    energy: Any
    free_energy: Any
    electronic_entropy: Any
    energy_per_cell: Any
    free_energy_per_cell: Any
    cells: Any
    nn_force_correction_max: float | None
    gradient: Any
    stress: Any
    charges: _Vector
    pbc: Any
    vacuum_potential_step: float | None
    cell: _Positions
    energy_breakdown: Any

class OptimizePeriodicResult(TypedDict, total=False):
    energy: Any
    converged: bool | None
    iterations: Any
    max_force: Any
    max_stress: Any
    relax_cell: Any
    positions: _Positions
    cell: _Positions
    gradient: _Positions
    stress: _Positions
    history: Any
    kpoints: list[int] | None
    cells: int
    image_spread: float

class HessianReport(TypedDict, total=False):
    hessian: _Positions
    antisymmetry: Any
    provenance: str
    messages: list[str]
    converged: bool | None
    max_residual: float | None
    warnings: list[str]

class FrequenciesReport(TypedDict, total=False):
    frequencies_cm: _Vector
    antisymmetry: Any
    provenance: str
    messages: list[str]
    converged: bool | None
    max_residual: float | None
    warnings: list[str]

class VibrationalSpectraResult(TypedDict, total=False):
    # Set only on some branch/route: hessian_antisymmetry, ir_intensities, raman_activities, raman_depolarization, apt, dalpha_dr
    frequencies_cm: _Vector
    rigid_body: Any
    rigid_body_rank: Any
    rigid_body_rank_gap: Any
    projected_norm: Any
    coupling_norm: Any
    hessian_asr_residual: Any
    hessian_antisymmetry: Any
    modes: _Positions
    ir_intensities: _Vector
    raman_activities: _Vector
    raman_depolarization: _Vector
    apt: _Positions
    apt_provenance: str | None
    dalpha_dr: Any
    dalpha_dr_provenance: str | None
    hessian: _Positions
    converged: bool | None
    max_residual: float | None
    warnings: list[str]

class ExcitationsResult(TypedDict, total=False):
    # Set only on some branch/route: excited_gradient, excited_hessian,
    # and with diffuse=True: added_fraction, added_functions, dropped_functions,
    # parent_shells, added_shells, shift_derivatives
    energies: _Vector
    energies_ev: _Vector
    oscillator_strengths: _Vector
    oscillator_strengths_velocity: _Vector
    transition_dipoles: _Positions
    dominant: Any
    method: Any
    spin: Any
    unrestricted: Any
    time_odd_exchange: bool
    n_occupied: Any
    n_virtual: Any
    n_occupied_beta: Any
    n_virtual_beta: Any
    excited_gradient: Any
    excited_hessian: Any
    added_fraction: _Vector
    added_functions: int
    dropped_functions: int
    parent_shells: list[tuple[int, int]]
    added_shells: list[tuple[int, int]]
    shift_derivatives: dict[str, _Positions]
    converged: bool | None
    max_residual: float | None
    warnings: list[str]

class RoksResult(TypedDict, total=False):
    # Set only on some branch/route: hessian (None unless hessian=True),
    # dipole (molecules), frequencies_cm (hessian=True), ir_intensities,
    # polarizability and apt (hessian=True, molecules), stress, kpoint_grid,
    # bvk_replicas, translation_residual and energy_normalization (cells),
    # nn_gradient_correction_max (nn_model=)
    energy: float
    energy_electronic: float
    uhf_energy_electronic: float
    gradient: _Positions
    n_closed: int
    n_open: int
    cycles: int
    converged: bool
    gradient_max: float
    multiplier_asymmetry: float
    hessian: Any
    uhf_converged: bool
    entropy_term: float
    max_residual: float | None
    warnings: list[str]
    dipole: _Vector
    frequencies_cm: _Vector
    ir_intensities: _Vector
    polarizability: _Positions
    apt: _Positions
    stress: _Positions
    kpoint_grid: list[int]
    bvk_replicas: int
    translation_residual: float
    energy_normalization: str
    nn_gradient_correction_max: float

class GksSpinWeight(TypedDict):
    two_s: int
    multiplicity: int
    weight: float

class _GksDeterminantSpinAnalysis(TypedDict, total=False):
    determinant_spin_squared: float

class GksSpinAnalysis(_GksDeterminantSpinAnalysis):
    spin_squared: float
    independent_spin_squared: float
    spin_squared_residual: float
    normalization_residual: float
    imaginary_residual: float
    minimum_raw_weight: float
    quadrature_points: int
    occupied_metric_residual: float
    conditional_electron_count: int | None
    sector_probability: float | None

class GksSpinOrbit(TypedDict):
    energy: float
    provenance: str
    limitation: str
    max_abs: float
    hermiticity_residual: float

class GksResult(TypedDict, total=False):
    energy: float
    free_energy: float
    electronic_entropy: float
    electronic_kt: float
    chemical_potential: float | None
    orbital_occupations: list[float]
    orbital_energies: list[float]
    energy_units: str
    provenance: str
    scf_cycles: int
    shell_magnetization: _Positions
    converged: bool
    max_residual: float | None
    warnings: list[str]
    gradient: _Positions
    gradient_units: str
    hessian: _Positions
    hessian_units: str
    hessian_provenance: str
    hessian_asymmetry: float
    spin_rotation_nullity: int | None
    smallest_orbital_curvature: float | None
    thermal_stability_floor: float | None
    response_residual_units: str
    spin_weights: list[GksSpinWeight]
    spin_analysis: GksSpinAnalysis
    spin_orbit: GksSpinOrbit
    periodic_axes: list[bool]
    kpoint_grid: list[int]
    bvk_replicas: int
    energy_normalization: str
    kpoints_fractional: _Positions
    kpoint_weights: list[float]
    band_energies: list[list[float]]
    band_occupations: list[list[float]]
    spin_projection_scope: str
    stress: _Positions
    stress_units: str
    dipole: _Vector
    frequencies_cm: _Vector
    ir_intensities: _Vector
    polarizability: _Positions
    apt: _Positions
    lowest_curvature: float
    instabilities_followed: int

class GksOrbitalMagnetization(TypedDict):
    magnetization: list[float]
    units: str
    chemical_potential_hartree: float
    cell_volume_bohr3: float
    kpoint_grid: list[int]
    method: str
    provenance: str
    converged: bool
    max_residual: float | None
    warnings: list[str]

class MrsfResult(TypedDict, total=False):
    # Set only on some branch/route: gradient (None unless gradient_state),
    # hessian (None unless hessian_state)
    reference_energy_electronic: float
    input_multiplicity: int
    reference_multiplicity: int
    channel: list[str]
    root: list[int]
    omega: _Vector
    omega_ev: _Vector
    energy_electronic: _Vector
    spin_squared: _Vector
    omega_without_antisymmetric_exchange: _Vector
    oscillator_strength: list[float | None]
    transition_dipole: list[list[float] | None]
    goldstone: Any
    converged: bool
    messages: list[str]
    gradient: Any
    hessian: Any

class TdEcdResult(TypedDict, total=False):
    omega: _Vector
    omega_ev: _Vector
    wavelength_nm: _Vector
    rotatory_length: _Vector
    rotatory_velocity: _Vector
    rotatory_length_cgs: _Vector
    rotatory_velocity_cgs: _Vector
    oscillator_strength: _Vector
    oscillator_strength_velocity: _Vector
    electric_dipole: _Positions
    magnetic_dipole: _Positions
    velocity_dipole: _Positions
    gauge_ratio: list[float | None]
    origin: _Vector
    au_to_cgs_1e40: float
    method: Literal["tda", "rpa"]
    spin: Literal["singlet", "triplet"]
    unrestricted: bool
    time_odd_exchange: bool
    excitation_space_dim: int
    manifold_complete: bool
    sum_rotatory_length: float
    max_abs_rotatory_length: float
    messages: list[str]
    warnings: list[str]
    converged: bool | None
    max_residual: float | None

class PolarizabilityResult(TypedDict, total=False):
    # Set only on some branch/route: added_functions, dropped_functions
    tensor: _Positions
    isotropic: Any
    converged: bool | None
    max_residual: float | None
    warnings: list[str]
    added_functions: int
    dropped_functions: int

class FeatureRow(TypedDict, total=False):
    # Set only on some branch/route: status, reason
    id: Any
    rust_entry: Any
    python_name: Any
    ase_name: Any
    status: str
    reason: Any

class HyperpolarizabilityResult(TypedDict, total=False):
    vector_z_imaginary: float
    tensor_imaginary: list[list[list[float]]]
    damping: float
    # Set only on some branch/route: permutation_asymmetry (the static
    # arguments, where the full permutation residual is an error bar);
    # intrinsic_asymmetry, intrinsic_comparisons, overall_permutation_residual,
    # overall_comparisons (a finite-frequency process).
    tensor: Any
    process: str
    time_odd_exchange: bool
    label: str
    input_frequencies: list[float]
    omega_sigma: float
    leg_frequencies: list[float]
    max_abs: Any
    vector_z: Any
    permutation_asymmetry: Any
    kleinman_dispersion: float
    intrinsic_asymmetry: float
    intrinsic_comparisons: int
    overall_permutation_residual: float
    overall_comparisons: int
    lowest_excitation: float | None
    resonance_margin: float | None
    max_cg_residual: Any
    field_step: Any
    route: str
    solve_count: Any
    provenance: str
    converged: bool | None
    max_residual: float | None
    warnings: list[str]

class CottonMoutonConstantResult(TypedDict, total=False):
    temperature: float
    kt: float
    delta_eta: float
    delta_alpha_chi: float
    langevin: float
    bracket: float
    molar_constant_cgs: float
    eta_au_to_cm3_per_gauss2: float
    polarizability: Any
    magnetizability: Any

class CottonMoutonResult(TypedDict, total=False):
    eta: Any
    anisotropy: float
    constant: CottonMoutonConstantResult | None
    pairing_asymmetry: float
    index_symmetry_magnetic: float
    index_symmetry_field: float
    charge_chain_nonlinearity: float
    messages: list[str]
    converged: bool | None
    max_residual: float | None
    warnings: list[str]

class SecondHyperpolarizabilityResult(TypedDict, total=False):
    route: str
    isotropic_average_imaginary: float
    tensor_imaginary: list[list[list[list[float]]]]
    damping: float
    tensor: Any
    process: str
    time_odd_exchange: bool
    label: str
    input_frequencies: list[float]
    omega_sigma: float
    leg_frequencies: list[float]
    pair_frequencies: list[float]
    max_abs: float
    isotropic_average: float
    solve_count: Any
    lowest_excitation: float | None
    resonance_margin: float | None
    intrinsic_asymmetry: float
    overall_permutation_residual: float
    kleinman_dispersion: float
    provenance: str
    converged: bool | None
    max_residual: float | None
    warnings: list[str]

class AnharmonicResult(TypedDict, total=False):
    provenance: str
    # Set only on some branch/route: quartic
    frequencies_cm: _Vector
    cubic: Any
    quartic: Any
    mode_step: Any
    route: str
    route_label: str
    modes: Any
    max_abs_cubic: Any
    permutation_asymmetry: Any
    harmonic_cm: _Vector
    fundamental_cm: _Vector
    x_matrix: Any
    polyads: Any
    resonant_quartic: list[dict[str, list[int] | float]]
    zero_point_cm: Any
    coriolis_x_matrix: list[list[float]]
    coriolis_zero_point_cm: float
    coriolis_applied: bool
    watson_zero_point_cm: float | None
    excluded_frequencies_cm: list[float]
    resonances: Any
    messages: list[str]
    warnings: list[str]
    converged: bool | None
    max_residual: float | None

class ElasticConstantsResult(TypedDict, total=False):
    # Set only on some branch/route: zener_ratio; and everything from
    # `interchange_asymmetry` down, which the ANALYTIC 2n+1 route sets and the
    # finite-difference cross gate does not (the relaxed-ion block only under
    # relax_ions=True).
    voigt: _Positions
    voigt_gpa: _Positions
    bulk_modulus: Any
    bulk_modulus_gpa: Any
    base_stress: Any
    relaxed_ions: Any
    strain_step: Any
    symmetry_deviation: Any
    cauchy_violation: Any
    zener_ratio: Any
    route: Any
    route_reason: Any
    converged: Any
    warnings: list[str]
    provenance: Any
    interchange_asymmetry: Any
    clamped: _Positions
    frozen: _Positions
    response: _Positions
    internal_strain: _Positions
    internal_strain_correction: _Positions
    internal_strain_acoustic_residual: Any
    hessian_acoustic_residual: Any
    modes_kept: Any
    kpoints: list[int] | None
    cells: int

class ThirdOrderElasticResult(TypedDict, total=False):
    voigt: Any
    voigt_gpa: Any
    permutation_asymmetry: Any
    rotational_residual: Any
    stress_evaluations: Any
    frozen_evaluations: Any
    solve_count: Any
    converged: Any
    strain_step: Any
    route: Any
    provenance: Any
    table: Any
    messages: list[str]
    warnings: list[str]
    kpoints: list[int] | None
    cells: int

class FourthOrderElasticResult(TypedDict, total=False):
    voigt: Any
    permutation_asymmetry: Any
    rotational_residual: Any
    stress_evaluations: Any
    strain_step: Any
    route: Any
    provenance: Any
    table: Any
    messages: list[str]
    warnings: list[str]
    kpoints: list[int] | None
    cells: int

class PhononsResult(TypedDict, total=False):
    # Set only on some branch/route: translation_invariance
    replication: Any
    q_points: Any
    frequencies_cm: Any
    translation_invariance: Any
    asr_removed: Any
    table: Any
    eigenvectors: Any
    vectors_table: Any
    messages: list[str]
    warnings: list[str]
    converged: bool | None
    max_residual: float | None

class PhononBandResult(TypedDict, total=False):
    # Set only on some branch/route: charge_conservation_residual
    grid: Any
    z_source: Any
    mode_label: Any
    born_charges: Any
    distances: _Vector
    q_points: Any
    gamma_points: Any
    path_breaks: list[int]
    frequencies_cm: Any
    eigenvectors: Any
    dipole_r_squared: Any
    fitted_amplitude: Any
    nonanalytic_added: Any
    born_asr_removed: Any
    imaginary_residue: Any
    charge_conservation_residual: Any
    damping: Any
    dielectric: Any
    table: Any
    messages: list[str]
    warnings: list[str]
    converged: bool | None
    max_residual: float | None

class BornChargesResult(TypedDict, total=False):
    # Set only on some branch/route: born, raw_tensors, static_charges, charge_conservation_residual, asr_removed, tensors, frozen, ionic, sum_rule_residual, grid_residue, response_size, iterations, provenance
    source: str
    replication: Any
    born: Any
    raw_tensors: Any
    static_charges: _Vector
    charge_conservation_residual: Any
    asr_removed: Any
    tensors: Any
    frozen: Any
    ionic: _Vector
    sum_rule_residual: Any
    grid_residue: Any
    response_size: Any
    iterations: Any
    provenance: str
    messages: list[str]
    warnings: list[str]
    converged: bool | None
    max_residual: float | None

class DielectricAtQResult(TypedDict, total=False):
    q_fractional: Any
    q_cartesian: Any
    q_norm: float
    replication: Any
    volume: float
    epsilon: Any
    epsilon_inverse: Any
    test_charge_epsilon_inverse: Any
    model_induced_potential: Any
    polarizability_total: Any
    kernel_head: Any
    coulomb_head: float
    chi: Any
    induced_charges: Any
    induced_shell_charges: Any
    induced_shell_potentials: Any
    imaginary_fraction: float
    iterations: Any
    provenance: str
    messages: list[str]
    warnings: list[str]
    converged: bool | None
    max_residual: float | None

class PeriodicHyperpolarizabilityResult(TypedDict, total=False):
    tensor: Any
    covariant: Any
    polarizability: Any
    volume: Any
    replication: Any
    max_abs: float
    covariant_max_abs: float
    kleinman_asymmetry: float
    interchange_residue: float
    covariant_imaginary: float
    real_space_imaginary: float
    operator_hermiticity: float
    interpolant_defect: float
    boundary: str
    iterations: Any
    provenance: str
    messages: list[str]
    warnings: list[str]
    converged: bool | None
    max_residual: float | None

class PeriodicRamanResult(TypedDict, total=False):
    tensor: Any
    covariant: Any
    polarizability: Any
    volume: Any
    replication: Any
    max_abs: float
    metric_grid_residue: float
    interchange_residue: float
    asymmetry: float
    sum_rule_residual: float
    multiplier_antihermiticity: float
    imaginary_residue: float
    operator_identity_defect: float
    real_space_imaginary: float
    operator_hermiticity: float
    interpolant_defect: float
    open_shell: bool
    solve_count: int
    boundary: str
    iterations: Any
    provenance: str
    frequencies_cm: Any
    raman_activities: Any
    depolarization_ratios: Any
    rigid_body: list[bool]
    dynamical_matrix_asymmetry: float
    modes_provenance: str
    messages: list[str]
    warnings: list[str]
    converged: bool | None
    max_residual: float | None

class DielectricTensorResult(TypedDict, total=False):
    epsilon_infinity: Any
    polarizability: Any
    volume: Any
    replication: Any
    asymmetry: Any
    minimum_eigenvalue: Any
    operator_hermiticity: Any
    real_space_imaginary: Any
    boundary: str
    iterations: Any
    provenance: str
    messages: list[str]
    warnings: list[str]
    converged: bool | None
    max_residual: float | None

class BerryPolarizationResult(TypedDict, total=False):
    total: Any
    electronic: Any
    ionic: Any
    atomic_dipole: Any
    quantum: Any
    phase: Any
    string_length: Any
    sampled: Any
    determined: Any
    worst_link_deficit: Any
    volume: Any
    replication: Any
    provenance: str
    messages: list[str]
    warnings: list[str]
    converged: bool | None
    max_residual: float | None

class HallPlateauResult(TypedDict, total=False):
    filling: int
    indirect_gap: float
    chern: int | None
    manifold_chern: int | None
    sigma_xy_si: float | None
    deviation: float
    worst_plaquette_phase_over_pi: float
    worst_link_deficit: float
    refusal: str | None

class QuantumHallFlux(TypedDict, total=False):
    numerator: int
    denominator: int
    flux_quanta: float
    field_au: float
    field_tesla: float
    requested_field_au: float
    cell_area_bohr2: float

class WannierFlowResult(TypedDict, total=False):
    replication: list[int]
    loop_axis: int
    flow_axis: int
    offset: float
    loop_divisions: int
    flow_divisions: int
    bands: int
    centres: list[list[float]]
    total_phase: list[float]
    chern_winding: int
    total_phase_winding: float
    plaquette_chern: int | None
    worst_phase_step: float
    worst_unitarity_defect: float
    worst_sum_defect: float
    open_shell: bool
    channel: str
    messages: list[str]
    warnings: list[str]


class TransportRow(TypedDict, total=False):
    temperature: float
    kt: float
    chemical_potential: float
    carriers_per_cell: float
    carrier_residual: float
    sigma_over_tau: list[list[float]]
    sigma_roundoff_bound: list[list[float]]
    kappa_over_tau: list[list[float]]
    seebeck_microvolt_per_kelvin: list[list[float]]
    lorenz: list[list[float]]
    lorenz_average: float | None
    sigma_principal: list[float]
    conducting_directions: int
    onsager_defect: float
    range_defect: float
    dos_at_mu: float
    degenerate_fraction: float
    warnings: list[str]


class BerryDipoleResult(TypedDict, total=False):
    replication: Any
    mesh: Any
    shifted: bool
    volume: float
    open_shell: bool
    electrons_per_cell: float
    doping_per_cell: float
    temperature: float
    kt: float
    chemical_potential: float
    carriers_per_cell: float
    carrier_residual: float
    dipole: Any
    antisymmetric_vector: list[float]
    symmetric_traceless: Any
    trace: float
    active_states: int
    worst_link_deficit: float
    worst_plaquette_phase_over_pi: float
    worst_velocity_imaginary: float
    messages: list[str]
    warnings: list[str]

class TransportResult(TypedDict, total=False):
    replication: list[int]
    mesh: list[int]
    volume: float
    open_shell: bool
    electrons_per_cell: float
    doping_per_cell: float
    rows: list[TransportRow]
    messages: list[str]
    warnings: list[str]


class EffectiveMassMultiplet(TypedDict, total=False):
    bands: list[int]
    degeneracy: int
    energy: float
    energy_spread: float
    occupied: bool
    velocity: list[list[float]]
    linear_splitting: list[float]
    curvature: list[list[float]] | None
    principal_curvature: list[float] | None
    principal_axes: list[list[float]] | None
    axial_curvature: list[list[float] | None]
    axial_mass: list[list[float] | None]
    commutator_defect: float
    warnings: list[str]


class EffectiveMassResult(TypedDict, total=False):
    k_fractional: list[float]
    k_cartesian: list[float]
    replication: list[int]
    occupied_bands: int
    degeneracy_tolerance: float
    open_shell: bool
    channel: str
    worst_gradient_imaginary: float
    worst_hermiticity_defect: float
    multiplets: list[EffectiveMassMultiplet]
    messages: list[str]
    warnings: list[str]


class QuantumHallResult(TypedDict, total=False):
    flux: QuantumHallFlux
    plateaus: list[HallPlateauResult]
    full_manifold_chern: int
    bands: int
    mesh: Any
    plane: Any
    replication: Any
    open_shell: bool
    zeeman_shift: Any
    channel: str
    messages: list[str]
    warnings: list[str]

class CubicForceConstantsResult(TypedDict, total=False):
    # Set only on some branch/route: constants
    constants: Any
    primitive_atoms: Any
    replication: Any
    route: Any
    step: Any
    provenance: Any
    permutation_residual: Any
    acoustic_residual: Any
    table: Any
    messages: list[str]
    warnings: list[str]
    converged: bool | None
    max_residual: float | None

class CubicForceConstantsAlongResult(TypedDict, total=False):
    # Set only on some branch/route: integrability_residual
    blocks: Any
    probes: Any
    primitive_atoms: Any
    replication: Any
    step: Any
    integrability_residual: Any
    integrability_checked: Any
    acoustic_residual: Any
    hessian_evaluations: Any
    converged: bool | None
    max_residual: float | None
    warnings: list[str]

class QuarticForceConstantsAlongResult(TypedDict, total=False):
    # Set only on some branch/route: integrability_residual
    blocks: Any
    pairs: Any
    primitive_atoms: Any
    replication: Any
    step: Any
    integrability_residual: Any
    integrability_checked: Any
    acoustic_residual: Any
    hessian_evaluations: Any
    converged: bool | None
    max_residual: float | None
    warnings: list[str]

class MagneticFieldResult(TypedDict, total=False):
    # Set only on some branch/route: zero_field_total, magnetic
    field: Any
    field_tesla: Any
    model: str
    phase_model: str
    total: Any
    zero_field_total: Any
    magnetic: Any
    h0: Any
    acp: Any
    exchange: Any
    tmag: Any
    spin: Any
    spin_zeeman: Any
    charge_terms: Any
    orbital_energies: Any
    cycles: Any
    residual: Any
    energy_delta: Any
    hermiticity_defect: Any
    peierls_defect: Any
    converged: bool | None
    max_residual: float | None
    warnings: list[str]

class MagneticFieldGradientResult(TypedDict, total=False):
    # Set only on some branch/route: spin_energy, exchange_energy, acp_energy
    field: Any
    field_tesla: Any
    model: str
    phase_model: str
    open_shell: Any
    energy: Any
    energy_breakdown: Any
    gradient: Any
    forces: Any
    zero_field_reference: Any
    exchange_correction: Any
    acp_correction: Any
    phase_leg: Any
    acp_phase_leg: Any
    tmag_leg: Any
    tmag_midpoint_channel: Any
    zeeman_integral_leg: Any
    zeeman_phase_leg: Any
    zeeman_pulay_leg: Any
    tmag_energy: Any
    spin_zeeman_energy: Any
    spin_energy: Any
    exchange_energy: Any
    acp_energy: Any
    cycles: Any
    residual: Any
    energy_delta: Any
    hermiticity_defect: Any
    provenance: str
    converged: bool | None
    max_residual: float | None
    warnings: list[str]

class ConceptualDftResult(TypedDict, total=False):
    # Set only on some branch/route: total, local_softness_plus, local_softness_minus, local_softness_zero
    route: Any
    route_approximates_finite_difference: Any
    chemical_potential: Any
    electronegativity: Any
    hardness: Any
    f_plus: Any
    f_minus: Any
    f_zero: Any
    dual: Any
    total: Any
    local_softness_plus: Any
    local_softness_minus: Any
    local_softness_zero: Any
    sum_rules: Any
    identities: Any
    electron_count: Any
    provenance: str
    converged: bool | None
    max_residual: float | None
    warnings: list[str]

class SpinConceptualDftResult(TypedDict, total=False):
    # Set only on some branch/route: local_spin_softness, occupation
    route: Any
    route_approximates_finite_difference: Any
    chemical_potential_alpha: Any
    chemical_potential_beta: Any
    chemical_potential: Any
    spin_chemical_potential: Any
    charge_fukui: Any
    spin_fukui: Any
    charge_response_to_spin: Any
    magnetization_fukui: Any
    local_spin_softness: Any
    sum_rules: Any
    identities: Any
    occupation: Any
    electron_count: Any
    magnetization: Any
    open_shell: Any
    provenance: str
    converged: bool | None
    max_residual: float | None
    warnings: list[str]

class GruneisenResult(TypedDict, total=False):
    # Set only on some branch/route: thermal_expansion
    q_points: Any
    volume: Any
    volume_strain_step: Any
    thermal_expansion: Any
    messages: list[str]
    warnings: list[str]

class PhononThermodynamicsResult(TypedDict, total=False):
    # Set only on some branch/route: dos
    replication: Any
    temperatures: Any
    zero_point_energy: Any
    free_energy: Any
    internal_energy: Any
    entropy: Any
    heat_capacity: Any
    modes_total: Any
    weighted_modes_used: float
    modes_used: Any
    acoustic_excluded: Any
    imaginary_excluded: Any
    q_points: Any
    frequencies_cm: Any
    dos: Any
    messages: list[str]
    warnings: list[str]
    converged: bool | None
    max_residual: float | None

class ElasticModuliResult(TypedDict, total=False):
    provenance: str
    converged: bool
    # Set only on some branch/route: moduli, zener_anisotropy, universal_anisotropy, pugh_ratio, acoustic
    stable: Any
    stability_eigenvalues: Any
    symmetry_deviation: Any
    route: str
    voigt: Any
    moduli: Any
    zener_anisotropy: Any
    universal_anisotropy: Any
    pugh_ratio: Any
    acoustic: Any
    messages: list[str]
    warnings: list[str]
    kpoints: list[int] | None
    cells: int

class CrystalIrResult(TypedDict, total=False):
    source: Any
    modes: Any
    frequencies_cm: Any
    epsilon_real: Any
    epsilon_imaginary: Any
    reflectivity: Any
    worst_cancellation: Any
    off_diagonal_axes: Any
    off_diagonal_frequency_cm: Any
    off_diagonal_fraction: Any
    epsilon_static: Any
    epsilon_infinity: Any
    lst_left: Any
    lst_right: Any
    lst_residual: Any
    acoustic_strength_fraction: Any
    converged: Any
    spectrum_text: Any
    messages: list[str]
    warnings: list[str]

class ElectronPhononChannel(TypedDict):
    spin: Literal["restricted", "alpha", "beta"]
    fermi_level: float | None
    fermi_dos: float
    alpha2f: list[float] | None
    coupling_lambda: float | None
    omega_log: float | None

class ElectronPhononResult(TypedDict, total=False):
    replication: Any
    q_mesh: Any
    fermi_level: Any
    fermi_dos: Any
    dos_normalization: str
    spin_channels: list[ElectronPhononChannel]
    nearest_band_offset: Any
    q_points: Any
    # None when any q of the mesh was refused (see "blocked")
    coupling_lambda: Any
    omega_log: Any
    area: Any
    phonon_resolution: Any
    frequencies: Any
    alpha2f: Any
    sweep: Any
    tc_kelvin: Any
    mu_star: Any
    fermi_smearing: Any
    phonon_smearing: Any
    blocked: Any
    caveat: Any
    converged: Any
    residual: Any
    provenance: Any
    spectrum_text: Any
    messages: list[str]
    warnings: list[str]

class ElectrostrictionResult(TypedDict, total=False):
    tensor: Any
    polarizability_convention: Any
    voigt: Any
    reference_epsilon: Any
    reference_asymmetry: Any
    probe_asymmetry: Any
    pair_symmetry: Any
    minor_symmetry: Any
    rotation_residual: Any
    max_abs: Any
    probed: Any
    route: Any
    volume: Any
    replication: Any
    strain_step: Any
    resolution_floor: Any
    ratio_windows: Any
    status_census: Any
    converged: Any
    provenance: Any
    messages: list[str]
    warnings: list[str]

class PiezoHigherResult(TypedDict, total=False):
    clamped: Any
    improper_route: Any
    route_deviation: Any
    maxwell_residual: Any
    relaxed: Any
    field_derivative: Any
    max_abs: Any
    columns: Any
    directions: Any
    route: Any
    replication: Any
    inner_step: Any
    outer_step: Any
    volume: Any
    status_census: Any
    ratio_windows: Any
    converged: Any
    provenance: Any
    messages: list[str]
    warnings: list[str]

class QuasiHarmonicResult(TypedDict, total=False):
    form: Any
    volume_range: Any
    converged: bool
    volume_diagnostics: list[dict[str, Any]]
    volumes: Any
    temperatures: Any
    refused_volumes: Any
    refused_temperatures: Any
    messages: list[str]
    warnings: list[str]

class ChristoffelResult(TypedDict, total=False):
    provenance: str
    converged: bool
    # Set only on some branch/route: averages
    source: Any
    directions: Any
    averages: Any
    unstable_directions: Any
    messages: list[str]
    warnings: list[str]
    kpoints: list[int] | None
    cells: int

class EquationOfStateResult(TypedDict, total=False):
    volumes: Any
    energies: Any
    scales: Any
    birch_murnaghan: Any
    vinet: Any
    b0_spread: Any
    b0_spread_gpa: Any
    messages: list[str]
    warnings: list[str]
    kpoints: list[int] | None
    cells: int

class QuarticForceConstantsResult(TypedDict, total=False):
    coverage: Literal["all-cell-quartets"]
    home_coordinates: int
    supercell_coordinates: int
    replication: Any
    primitive_atoms: Any
    route: Any
    step: Any
    provenance: Any
    hessian_evaluations: Any
    quadruple_evaluations: Any
    magnitude: Any
    permutation_residual: Any
    acoustic_residual: Any
    export: Any
    messages: list[str]
    warnings: list[str]
    converged: bool | None
    max_residual: float | None

class StaticDielectricResult(TypedDict, total=False):
    epsilon_static: Any
    epsilon_infinity: Any
    ionic: Any
    born_source: str
    born_charges: Any
    replication: Any
    acoustic_modes: Any
    acoustic_capture: Any
    modes: Any
    lst_ratio: Any
    messages: list[str]
    warnings: list[str]
    converged: bool | None
    max_residual: float | None

class ElectronicStructureResult(TypedDict, total=False):
    # Set only on some branch/route: alpha_density, beta_density
    overlap: _Positions
    core_hamiltonian: _Positions
    density: _Positions
    alpha_density: _Positions
    beta_density: _Positions
    orbital_energies: Any
    occupations: Any
    fermi_level: Any
    electronic_kt: Any
    eeq_charges: Any
    eeq_charges_are_seeded: Any
    mulliken: Any
    reference_valence_electrons: Any
    reference_shell_populations: Any
    molecular_charge: Any
    electron_count: Any
    identities: Any
    converged: bool | None
    warnings: list[str]
    messages: list[str]

class MolecularMultipoleResult(TypedDict, total=False):
    order: Any
    convention: str
    origin: Any
    tensor: Any
    nuclear: Any
    electronic: Any
    net_charge: Any
    metric_regularizer_leak: Any
    symmetry_deviation: Any
    converged: bool | None
    warnings: list[str]
    messages: list[str]

class MultipoleGradientResult(TypedDict, total=False):
    order: Any
    convention: str
    origin: Any
    derivatives: Any
    converged: bool | None
    provenance: str
    warnings: list[str]
    messages: list[str]

class OrbitalEnergyGradientsResult(TypedDict, total=False):
    orbital_energies: Any
    gradients: Any
    occupied: Any
    virtuals: Any
    degenerate_blocks: Any
    degenerate_block_derivatives: Any
    has_degeneracy: Any
    amplitudes: Any
    converged: bool | None
    provenance: str
    warnings: list[str]
    messages: list[str]

class FrontierGapGradientResult(TypedDict, total=False):
    homo: Any
    lumo: Any
    gap: Any
    gradient: Any
    homo_gradient: Any
    lumo_gradient: Any
    frontier_degenerate: Any
    converged: bool | None
    provenance: str
    warnings: list[str]
    messages: list[str]

class HyperfineResult(TypedDict, total=False):
    # Set only on some branch/route: dipolar, dipolar_deferred_reason
    two_s_z: Any
    atoms: Any
    dipolar: Any
    dipolar_deferred_reason: Any

class GTensorResult(TypedDict, total=False):
    method: str
    manifold_dimension: int
    manifold_gap: float | None
    g: Any
    delta_g: Any
    delta_g_isotropic: float
    principal: list[float]
    asymmetry: float
    spin: float
    alpha_electrons: int
    beta_electrons: int
    magnetizability: Any
    shells: Any
    zeta_provenance: str
    zeta_limitation: str
    magnetic_model: str
    messages: list[str]
    converged: bool | None
    max_residual: float | None
    warnings: list[str]

class MagnetoelectricResult(TypedDict, total=False):
    tensor: Any
    along_spin_axis: Any
    scale: float
    spin: float
    alpha_electrons: int
    beta_electrons: int
    multiplier_form_gap: float
    energy_weighted_gap: float
    shells: Any
    zeta_provenance: str
    zeta_limitation: str
    magnetic_model: str
    messages: list[str]
    converged: bool | None
    max_residual: float | None
    warnings: list[str]

class OpticalActivityResult(TypedDict, total=False):
    omega: float
    g_prime: Any
    isotropic: float
    isotropic_over_omega: float
    alpha_length: Any
    dipole_quadrupole: Any
    origin: Any
    lowest_excitation: float
    messages: list[str]
    converged: bool | None
    max_residual: float | None
    warnings: list[str]

class RoaModeResult(TypedDict, total=False):
    frequency_cm: float
    rigid_body: bool
    alpha_q: Any
    g_prime_q: Any
    dipole_quadrupole_q: Any
    alpha_squared: float
    beta_alpha_squared: float
    alpha_g: float
    beta_g_squared: float
    beta_a_squared: float
    raman_activity: float
    roa_backward: float
    cid_forward: float
    cid_backward: float
    cid_polarized_90: float
    cid_depolarized_90: float

class RoaResult(TypedDict, total=False):
    omega: float
    origin: Any
    lowest_excitation: float
    modes: list[RoaModeResult]
    alpha: Any
    g_prime: Any
    dipole_quadrupole: Any
    dalpha_dr: Any
    dg_prime_dr: Any
    ddipole_quadrupole_dr: Any
    hessian_converged: bool
    messages: list[str]
    converged: bool | None
    max_residual: float | None
    warnings: list[str]

class MagnetoOpticalResult(TypedDict, total=False):
    omega: float
    tensor: Any
    vector: Any
    scale: float
    antisymmetry_defect: float
    lowest_excitation: float
    spin: float
    alpha_electrons: int
    beta_electrons: int
    zeta_provenance: str
    zeta_limitation: str
    messages: list[str]
    converged: bool | None
    max_residual: float | None
    warnings: list[str]

class SpinorPolarizabilityResult(TypedDict, total=False):
    omega: float
    real: Any
    imaginary: Any
    antisymmetric: Any
    hermiticity_defect: float
    iterations: int
    magnetization: list[float]
    precession_roots: int
    precession_frequency: float
    guard_frequency: float
    guard_eigenvalues: list[float]
    precession_guard_frequency: float
    precession_guard_eigenvalues: list[float]
    min_gap: float
    reference_energy: float
    reference_cycles: int
    zeta_provenance: str
    zeta_limitation: str
    messages: list[str]
    reference_converged: bool
    response_converged: bool
    overall_converged: bool
    converged: bool | None
    max_residual: float | None
    warnings: list[str]

class SpinOrbitResult(TypedDict, total=False):
    energy_shift: float
    first_order: float
    relaxation: float
    expectation: float
    energy_reference: float
    energy_with_soc: float
    orbital_energies: list[float]
    orbital_energies_reference: list[float]
    magnetization: Any
    shells: Any
    zeta_provenance: str
    zeta_limitation: str
    hermiticity_residual: float
    max_abs: float
    cycles: int
    cycles_reference: int
    messages: list[str]
    converged: bool | None
    max_residual: float | None
    warnings: list[str]

class SpinSpiralResult(TypedDict, total=False):
    energy: float
    energy_per_cell: float
    cells: int
    q_cartesian: list[float]
    q_fractional: list[float]
    cone_angle: float
    projected: bool
    moment_magnitude: float
    spiral_residual: float
    atom_magnetization: Any
    transverse_density_max_abs: float
    collinear_branch: bool
    cycles: int
    provenance: str
    converged: bool | None
    max_residual: float | None
    warnings: list[str]

class DmiResult(TypedDict, total=False):
    q_cartesian: list[float]
    q_fractional: list[float]
    cells: int
    d_first_order: float
    first_order_plus: float
    first_order_minus: float
    symmetric_first_order: float
    reference_odd_part: float
    reference_energy_plus: float
    reference_energy_minus: float
    d_self_consistent: float
    self_consistent_energy_plus: float
    self_consistent_energy_minus: float
    self_consistent_in_sector: bool
    spiral_residual_plus: float
    spiral_residual_minus: float
    moment_magnitude: float
    zeta_provenance: str
    zeta_limitation: str
    converged: bool | None
    max_residual: float | None
    warnings: list[str]

class MagneticAnisotropyResult(TypedDict, total=False):
    axes: Any
    band_energy_reference: list[float]
    band_energy: list[float]
    force_theorem_shift: list[float]
    force_theorem_anisotropy: list[float]
    self_consistent_energy: list[float]
    self_consistent_shift: list[float]
    self_consistent_anisotropy: list[float]
    moment: Any
    moment_deviation: list[float | None]
    cycles: list[int]
    reference_energy: float
    reference_band_spread: float
    zeta_provenance: str
    zeta_limitation: str
    converged: bool | None
    max_residual: float | None
    warnings: list[str]

class MagnonResult(TypedDict, total=False):
    chi: Any
    chi_im: Any
    chi_atoms: Any
    shell_atoms: Any
    goldstone_residual: Any
    hermiticity_residual: Any
    sum_rule_residual: Any
    max_abs: Any
    goldstone_note: str
    zeeman_gap: Any
    q: Any
    provenance: str
    messages: list[str]
    reference_converged: bool
    reference_residual: float
    reference_cycles: int
    response_converged: bool
    response_iterations: int
    converged: bool | None
    max_residual: float | None
    warnings: list[str]

class StabilityResult(TypedDict, total=False):
    stable: bool
    unrestricted: bool
    stabilized: bool
    channels: Any
    descents: Any
    generalized: Any
    converged: bool | None
    max_residual: float | None
    warnings: list[str]
    kpoints: list[int] | None
    cells: int

class MagnetizabilityResult(TypedDict, total=False):
    chi: Any
    chi_isotropic: Any
    chi_isotropic_cgs: Any
    gauge_origin: Any
    symmetry_residual: Any
    model: str
    exchange_antisym: str
    reference: str
    converged: bool | None
    max_residual: float | None
    warnings: list[str]

class MagnetizabilityGradientResult(TypedDict, total=False):
    derivative: Any
    isotropic: Any
    translation_residual: float
    stationarity_residual: float
    solve_count: int
    model: str
    reference: str
    route: str
    converged: bool | None
    max_residual: float | None
    warnings: list[str]

class HypermagnetizabilityResult(TypedDict, total=False):
    tensor: Any
    isotropic_average: float
    max_abs: float
    magnetizability: Any
    reconstruction_residual: float
    max_cg_residual: float
    solve_count: int
    model: str
    reference: str
    route: str
    units: str
    converged: bool | None
    max_residual: float | None
    warnings: list[str]

class BandsResult(TypedDict, total=False):
    band_character: str
    direct_band_gap: tuple[int, float] | None
    valence_band_maximum: tuple[int, float] | None
    conduction_band_minimum: tuple[int, float] | None
    valence_band_index: int | None
    conduction_band_index: int | None
    # Set only on some branch/route: band_gap, band_path, dos
    kpoint_grid: Any
    fermi_level: Any
    band_gap: float | None
    signed_indirect_gap: float | None
    kpoints_fractional: Any
    kpoint_weights: _Vector
    scf_band_energies: Any
    band_path: Any
    dos: Any
    beta: dict[str, Any] | None
    messages: list[str]
    warnings: list[str]

class DosResult(TypedDict, total=False):
    band_character: str
    direct_band_gap: tuple[int, float] | None
    valence_band_maximum: tuple[int, float] | None
    conduction_band_minimum: tuple[int, float] | None
    valence_band_index: int | None
    conduction_band_index: int | None
    # Set only on some branch/route: band_gap, band_path, dos
    kpoint_grid: Any
    fermi_level: Any
    band_gap: float | None
    signed_indirect_gap: float | None
    kpoints_fractional: Any
    kpoint_weights: _Vector
    scf_band_energies: Any
    band_path: Any
    dos: Any
    beta: dict[str, Any] | None
    messages: list[str]
    warnings: list[str]

class ResponseDerivativesResult(TypedDict, total=False):
    # Set only on some branch/route: dp_dr
    polarizability: _Positions
    isotropic: Any
    dp_dfield: Any
    dp_dr: Any
    written: Any
    messages: list[str]
    warnings: list[str]
    converged: bool | None
    max_residual: float | None

class DivideConquerResult(TypedDict, total=False):
    energy: Any
    free_energy: Any
    entropy_term: Any
    fermi_level: Any
    gradient: _Positions
    subsystems: Any
    subsystem_orbital_counts: Any
    ao_count: Any
    electronic_kt: Any
    central_radius_angstrom: Any
    buffer_radius_angstrom: Any
    messages: list[str]
    warnings: list[str]
    converged: bool | None
    max_residual: float | None

class PiezoelectricTensorResult(TypedDict, total=False):
    # Set only on some branch/route: relaxed, relaxed_correction, relaxed_c_per_m2, relaxed_diagnostics
    clamped: Any
    clamped_c_per_m2: Any
    phase_leg: Any
    aes_leg: Any
    improper: Any
    convective: Any
    route_deviation: Any
    ionic_phase_drift: Any
    relaxed: Any
    relaxed_correction: Any
    relaxed_c_per_m2: Any
    relaxed_diagnostics: Any
    strain_charge: Any
    strain_charge_pc_per_n: Any
    strain_charge_kind: Any
    strain_charge_residual: Any
    elastic_constants: Any
    determined: Any
    column_determined: Any
    polarization: Any
    polarization_quantum: Any
    replication: Any
    volume: Any
    strain_step: Any
    basis: str
    frame: str
    provenance: str
    messages: list[str]
    warnings: list[str]
    converged: bool | None
    max_residual: float | None

class SpinSusceptibilityResult(TypedDict, total=False):
    chi: _Positions
    chi_atoms: _Positions
    shell_atoms: Any
    reference: Any
    sum_rule_residual: Any
    symmetry_residual: Any
    max_abs: Any
    provenance: str
    messages: list[str]
    converged: bool | None
    max_residual: float | None
    warnings: list[str]

class PauliSusceptibilityResult(TypedDict, total=False):
    chi: float
    independent_particle: float
    delta_mu: float
    delta_n_alpha: float
    delta_n_beta: float
    fermi_dos_alpha: float
    fermi_dos_beta: float
    diagonal_unknowns: int
    kt: float
    residual: float
    iterations: int
    provenance: str
    messages: list[str]
    converged: bool | None
    max_residual: float | None
    warnings: list[str]

class FermiContactCouplingsResult(TypedDict, total=False):
    pairs: Any
    reference: Any
    fermi_contact_symmetry_residual: Any
    fermi_contact_scale: Any
    symmetry_residual: Any
    provenance: str
    messages: list[str]
    converged: bool | None
    max_residual: float | None
    warnings: list[str]

class SpinSpinCouplingsResult(TypedDict, total=False):
    pairs: Any
    reference: Any
    symmetry_residual: Any
    dso_grid: Any
    provenance: str
    messages: list[str]
    converged: bool | None
    max_residual: float | None
    warnings: list[str]

class NmrShieldingsResult(TypedDict, total=False):
    atoms: Any
    model: str
    gauge_origin: Any
    provenance: str
    converged: bool | None
    max_residual: float | None
    warnings: list[str]

class DynamicPolarizabilityEntry(TypedDict, total=False):
    omega: Any
    time_odd_exchange: bool
    tensor: _Positions
    tensor_imaginary: _Positions
    damping: float
    regime: Literal["Isothermal", "Collisionless"]
    isotropic: Any
    lowest_excitation: Any
    lowest_excitation_ev: Any
    iterations: Any
    provenance: str
    messages: list[str]
    converged: bool | None
    max_residual: float | None
    warnings: list[str]

class PeriodicDcResult(TypedDict, total=False):
    volume: Any
    messages: list[str]
    warnings: list[str]
    converged: bool | None
    max_residual: float | None
    energy: Any
    free_energy: Any
    entropy_term: Any
    fermi_level: Any
    gradient: _Positions
    subsystems: Any
    subsystem_orbital_counts: Any
    ao_count: Any
    electronic_kt: Any
    central_radius_angstrom: Any
    buffer_radius_angstrom: Any
    kpoints: list[int] | None
    cells: int

class DcStressResult(TypedDict, total=False):
    stress: Any
    pressure: Any
    volume: Any
    strain_step: Any
    free_energy: Any
    energy: Any
    subsystems: Any
    electronic_kt: Any
    messages: list[str]
    warnings: list[str]
    converged: bool | None
    max_residual: float | None
    kpoints: list[int] | None
    cells: int

class HyperRamanResult(TypedDict, total=False):
    coordinates: Any
    dbeta_dr: Any
    max_abs: Any
    field_permutation_asymmetry: Any
    leg_solves: Any
    pair_solves: Any
    provenance: str
    messages: list[str]
    warnings: list[str]
    converged: bool | None
    max_residual: float | None

class AnharmonicIntensitiesResult(TypedDict, total=False):
    bands: Any
    route: str
    route_label: str
    resonances: Any
    messages: list[str]
    warnings: list[str]
    converged: bool | None
    max_residual: float | None

class ExcitedOptimizationResult(TypedDict, total=False):
    positions: _Positions
    total_energy: Any
    ground_energy: Any
    excitation_energy: Any
    adiabatic_excitation_energy: Any
    gradient: _Positions
    final_root: Any
    iterations: Any
    history: Any
    root_changes: Any
    messages: list[str]
    warnings: list[str]
    converged: bool | None
    max_residual: float | None

class FloquetScc(TypedDict):
    max_residual: float
    total_quasienergy: float
    reference_total_energy: float
    nuclear_gradient: list[list[float]] | None
    nuclear_hessian: list[list[float]] | None
    nuclear_response_residual: float | None
    nuclear_response_nullity: int | None
    model: str
    kernel: str
    rt_harmonics_real: list[list[float]] | None
    rt_harmonics_imag: list[list[float]] | None
    quasienergies: list[float]
    harmonics_real: list[list[float]]
    harmonics_imag: list[list[float]]
    virtual_population: float
    max_charge_error: float
    max_fock_change: float
    equation_residual: float
    iterations: list[int]
    min_continuation_overlap: float
    rt_periodicity_error: float | None
    rt_harmonic_error: float | None
    converged: bool
    warnings: list[str]

def floquet_scc(
    numbers: _Numbers, positions: _Positions, omega: float, field: float,
    polarization: Sequence[float] = ..., *, cutoff: int = ..., harmonic_order: int = ...,
    phase: float = ..., ramp_steps: int = ..., samples: int = ..., max_iterations: int = ...,
    tolerance: float = ..., mixing: float = ..., rt_steps: int = ..., kernel: str = ...,
    nuclear_gradient: bool = ..., nuclear_hessian: bool = ...,
    charge: int = ..., uhf: int = ..., params: str | None = ..., scf_max_cycles: int | None = ...,
    scf_energy_tol: float | None = ..., scf_density_tol: float | None = ..., scf_residual_tol: float | None = ...,
    mixer: str | None = ..., etemp: float | None = ..., solvent: str | None = ...,
    solvent_params: str | None = ...,
    cpcmx: str | None = ...,
    cpcmx_mode: str | None = ...,
    keep_degenerate_state: bool = ...,
    saddle_check: str | None = None,
    descend_saddle: bool = False,
) -> FloquetScc: ...

class FloquetBranchOverlap(TypedDict):
    max_residual: None
    indices: list[int]
    photon_shifts: list[int]
    overlaps: list[float]
    minimum_subspace_overlap: float
    quasienergies: list[float]
    converged: bool
    warnings: list[str]

def floquet_branch_overlap(
    numbers: _Numbers, previous_positions: _Positions, positions: _Positions,
    omega: float, field: float, polarization: Sequence[float] = ..., *,
    cutoff: int = ..., ramp_steps: int = ..., kernel: str | None = ..., samples: int = ...,
    max_iterations: int = ..., tolerance: float = ..., mixing: float = ..., phase: float = ...,
    charge: int = ..., uhf: int = ...,
    params: str | None = ..., scf_max_cycles: int | None = ...,
    scf_energy_tol: float | None = ..., scf_density_tol: float | None = ...,
    scf_residual_tol: float | None = ..., mixer: str | None = ...,
    etemp: float | None = ..., solvent: str | None = ..., solvent_params: str | None = ...,
    cpcmx: str | None = ...,
    cpcmx_mode: str | None = ...,
    keep_degenerate_state: bool = ...,
    saddle_check: str | None = None,
    descend_saddle: bool = False,
) -> FloquetBranchOverlap: ...

class FloquetSurfaceDirection(TypedDict):
    quasienergies: list[float]
    energy: float
    gradient: float
    curvature: float
    converged: bool
    max_residual: None
    warnings: list[str]

def floquet_surface_direction(
    numbers: _Numbers, positions: _Positions, pattern: _Positions, omega: float, field: float,
    polarization: Sequence[float] = ..., *, orbital: int | None = ...,
    cutoff: int = ..., ramp_steps: int = ..., charge: int = ..., uhf: int = ...,
    params: str | None = ..., scf_max_cycles: int | None = ..., scf_energy_tol: float | None = ...,
    scf_density_tol: float | None = ..., scf_residual_tol: float | None = ..., mixer: str | None = ...,
    etemp: float | None = ..., solvent: str | None = ..., solvent_params: str | None = ...,
    cpcmx: str | None = ...,
    cpcmx_mode: str | None = ...,
    keep_degenerate_state: bool = ...,
    saddle_check: str | None = None,
    descend_saddle: bool = False,
) -> FloquetSurfaceDirection: ...

class FloquetGeometry(TypedDict):
    model: str
    max_residual: None
    quasienergies: list[float]
    frozen_surface_energy: float
    frozen_surface_gradient: float
    frozen_surface_curvature: float
    quasienergy_gradient: list[float]
    quasienergy_curvature: list[float]
    alpha_gradient: list[float]
    beta_shg_gradient: list[float]
    gamma_thg_gradient: list[float]
    reference_energy_gradient: float
    reference_energy_curvature: float
    warnings: list[str]
    converged: bool | None

def floquet_geometry(
    numbers: _Numbers, positions: _Positions, pattern: _Positions, omega: float, field: float,
    polarization: Sequence[float] = ..., *, cutoff: int = ..., ramp_steps: int = ...,
    charge: int = ..., uhf: int = ..., params: str | None = ..., scf_max_cycles: int | None = ...,
    scf_energy_tol: float | None = ..., scf_density_tol: float | None = ..., scf_residual_tol: float | None = ...,
    mixer: str | None = ..., etemp: float | None = ..., solvent: str | None = ...,
    solvent_params: str | None = ...,
    cpcmx: str | None = ...,
    cpcmx_mode: str | None = ...,
    keep_degenerate_state: bool = ...,
    saddle_check: str | None = None,
    descend_saddle: bool = False,
) -> FloquetGeometry: ...

class FloquetDynamics(TypedDict):
    model: str
    max_residual: None
    times: list[float]
    orbital_populations: list[list[float]]
    virtual_population: list[float]
    dipoles: list[list[float]]
    analysis_frequencies: list[float]
    harmonics_real: list[list[float]]
    harmonics_imag: list[list[float]]
    max_charge_error: float
    warnings: list[str]
    converged: bool | None

def floquet_dynamics(
    numbers: _Numbers, positions: _Positions,
    frequencies: Sequence[float], fields: Sequence[float], polarizations: Sequence[Sequence[float]], *,
    duration: float, steps: int, phases: Sequence[float] | None = ..., dc_field: Sequence[float] = ...,
    envelopes: Sequence[str] | None = ..., initial_orbitals: Sequence[int] | None = ...,
    analysis_frequencies: Sequence[float] | None = ..., relaxation_time: float | None = ...,
    dephasing_time: float | None = ..., charge: int = ..., uhf: int = ...,
    params: str | None = ..., scf_max_cycles: int | None = ..., scf_energy_tol: float | None = ...,
    scf_density_tol: float | None = ..., scf_residual_tol: float | None = ...,
    mixer: str | None = ..., etemp: float | None = ..., solvent: str | None = ...,
    solvent_params: str | None = ...,
    cpcmx: str | None = ...,
    cpcmx_mode: str | None = ...,
    keep_degenerate_state: bool = ...,
    saddle_check: str | None = None,
    descend_saddle: bool = False,
) -> FloquetDynamics: ...

class FloquetSpectrum(TypedDict, total=False):
    max_residual: float
    model: str
    spin: Literal["restricted", "unrestricted"]
    alpha: dict[str, Any] | None
    beta: dict[str, Any] | None
    quasienergies: list[float]
    quasienergy_shifts: list[float]
    all_quasienergies: list[float]
    field_free_energies: list[float]
    photon_indices: list[int]
    sideband_weights: list[list[float]]
    orbital_weights: list[list[float]]
    virtual_population: float
    harmonics_real: list[list[float]]
    harmonics_imag: list[list[float]]
    rectified_dipole: list[float]
    residual: float
    boundary_weight: float
    max_charge_error: float
    min_continuation_overlap: float
    electron_count: int
    converged: bool
    warnings: list[str]

def floquet_multitone(
    numbers: _Numbers, positions: _Positions, fundamental: float,
    frequencies: Sequence[float], fields: Sequence[float], polarizations: Sequence[Sequence[float]], *,
    phases: Sequence[float] | None = ..., dc_field: Sequence[float] = ...,
    cutoff: int = ..., harmonic_order: int = ..., ramp_steps: int = ...,
    charge: int = ..., uhf: int = ..., params: str | None = ..., scf_max_cycles: int | None = ...,
    scf_energy_tol: float | None = ..., scf_density_tol: float | None = ..., scf_residual_tol: float | None = ...,
    mixer: str | None = ..., etemp: float | None = ..., solvent: str | None = ...,
    solvent_params: str | None = ...,
    cpcmx: str | None = ...,
    cpcmx_mode: str | None = ...,
    keep_degenerate_state: bool = ...,
    saddle_check: str | None = None,
    descend_saddle: bool = False,
) -> FloquetSpectrum: ...

def floquet_spectrum(
    numbers: npt.NDArray[np.int64], positions: npt.NDArray[np.float64],
    omega: float, field: float, polarization: Sequence[float] = ..., *,
    cutoff: int = ..., harmonic_order: int = ..., phase: float = ..., ramp_steps: int = ...,
    charge: int = ..., uhf: int = ..., params: str | None = ...,
    scf_max_cycles: int | None = ..., scf_energy_tol: float | None = ...,
    scf_density_tol: float | None = ..., scf_residual_tol: float | None = ...,
    mixer: str | None = ..., etemp: float | None = ..., solvent: str | None = ...,
    solvent_params: str | None = ...,
    cpcmx: str | None = ...,
    cpcmx_mode: str | None = ...,
    keep_degenerate_state: bool = ...,
    saddle_check: str | None = None,
    descend_saddle: bool = False,
) -> FloquetSpectrum: ...

class NexafsLine(TypedDict):
    absorber: int
    element: int
    energy_ev: float
    relative_ev: float
    strength_xyz: Sequence[float]
    strength: float
    transition_dipole: Sequence[float]
    spin: str
    spin_weight: float

class NexafsResult(TypedDict, total=False):
    lines: list[NexafsLine]
    energy_ev: _Vector
    intensity: _Vector
    spectrum_text: str
    replication: Sequence[int]
    k_weight: float
    model: str
    energy_reference: str
    fwhm_ev: float
    scf_cycles: int
    scc_cycles: int
    converged: bool
    max_residual: float
    warnings: list[str]

class LanczosSpectrumResult(TypedDict):
    omegas: _Vector
    width: float
    tensor: Any
    tensor_imaginary: Any
    cross_section: _Vector
    residuals: _Vector
    poles: _Vector
    weights: Sequence[Sequence[float]]
    static_polarizability: Any
    oscillator_strength_sum: Any
    vectors: int
    dimension: int
    converged: bool
    max_residual: float
    warnings: list[str]

class QuantumMetricResult(TypedDict):
    metric: Any
    covariant: Any
    spread: Any
    conductivity_moment: Any
    k_points: Sequence[Sequence[float]]
    k_metric: Any
    k_curvature: Sequence[Sequence[float]]
    k_gap: _Vector
    omegas: _Vector
    width: float
    conductivity: Any
    electrons: float
    volume: float
    direct_gap: float
    operator_hermiticity: float
    replication: Sequence[int]
    messages: list[str]
    warnings: list[str]

class HessianSolveStatus(TypedDict):
    converged: bool
    max_cg_residual: float
    provenance: str

class ExafsResult(TypedDict, total=False):
    hessian: HessianSolveStatus | None
    paths: Any
    debye_waller_source: Any
    k: _Vector
    chi: _Vector
    window: _Vector
    r: _Vector
    chi_r_magnitude: _Vector
    chi_r_real: _Vector
    chi_r_imaginary: _Vector
    k_outside_table: Any
    scattering_provenance: Any
    spectrum_text: str
    messages: list[str]
    warnings: list[str]
    converged: bool | None
    max_residual: float | None

class VibronicAbsorptionLine(TypedDict):
    initial_quanta: list[int]
    final_quanta: list[int]
    wavenumber_cm: float
    thermal_population: float
    overlap: float
    transition_dipole_au: list[float]
    oscillator_strength: float
    integrated_cross_section_cm: float

class HallChannelResult(TypedDict):
    channel: str
    spin_weight: float
    occupied_bands: int
    chern: int
    chern_raw: float
    check_chern: int | None
    link_deficit: float | None
    max_phase_over_pi: float | None

class HallConductivityResult(TypedDict, total=False):
    replication: list[int]
    plane: list[int]
    offset: float
    check_offset: float
    mesh: list[int]
    repeat_distance_bohr: float
    sheet_conductance_siemens: float
    stack_conductivity_siemens_per_metre: float | None
    channels: list[HallChannelResult]
    warnings: list[str]
    converged: bool
    max_residual: float | None

class VibronicAbsorptionResult(TypedDict, total=False):
    origin_cm: float
    temperature_kelvin: float
    ground_frequencies_cm: list[float]
    excited_frequencies_cm: list[float]
    orthogonality_residual: float
    alignment_rmsd: float
    initial_quanta_per_mode: int
    initial_total_quanta: int
    final_quanta_per_mode: int
    final_total_quanta: int
    zero_point_difference_cm: float
    electronic_transition_dipole_au: list[float]
    dipole_derivatives_au_per_q: list[list[float]] | None
    dipole_surface: str
    retained_population: float
    captured_overlap_probability: float
    lines: list[VibronicAbsorptionLine]
    grid_cm: list[float]
    cross_section_cm2: list[float]
    broadening_cm: float
    warnings: list[str]
    converged: bool
    max_residual: float

class FranckCondonResult(TypedDict, total=False):
    ground_hessian: HessianSolveStatus
    excited_hessian_converged: bool
    lines: Any
    sum_rule_fraction: Any
    origin_franck_condon: Any
    states_enumerated: Any
    orthogonality_residual: Any
    alignment_rmsd: Any
    huang_rhys: _Vector
    ground_frequencies_cm: _Vector
    excited_frequencies_cm: _Vector
    spectrum_text: str
    messages: list[str]
    warnings: list[str]
    converged: bool | None
    max_residual: float | None

class AnalyticQuarticForceConstantsResult(TypedDict, total=False):
    quadruples: Any
    values: _Vector
    along_patterns: Any
    max_abs: Any
    leg_solves: Any
    pair_solves: Any
    provenance: str
    messages: list[str]
    warnings: list[str]
    converged: bool | None
    max_residual: float | None

class AnalyticMixedDerivativesResult(TypedDict, total=False):
    tuples: Any
    values: _Vector
    leg_solves: Any
    pair_solves: Any
    provenance: str
    messages: list[str]
    warnings: list[str]
    converged: bool | None
    max_residual: float | None

class AnalyticCubicForceConstantsResult(TypedDict, total=False):
    cartesian: Any
    max_abs: Any
    permutation_asymmetry: Any
    permutation_samples: Any
    translation_residual: Any
    evaluations: Any
    solve_count: Any
    open_shell: Any
    provenance: str
    messages: list[str]
    warnings: list[str]
    converged: bool | None
    max_residual: float | None

class AnalyticQuarticTensorResult(TypedDict, total=False):
    cartesian: Any
    max_abs: float
    permutation_asymmetry: float
    permutation_samples: int
    translation_residual: float
    evaluations: int
    leg_solves: int
    pair_solves: int
    open_shell: bool
    provenance: str
    converged: bool
    max_residual: float
    messages: list[str]
    warnings: list[str]

class AnalyticCubicForceConstantsAlongResult(TypedDict, total=False):
    triples: Any
    values: _Vector
    max_abs: Any
    permutation_asymmetry: Any
    evaluations: Any
    solve_count: Any
    provenance: str
    messages: list[str]
    warnings: list[str]
    converged: bool | None
    max_residual: float | None

def calculate(
    numbers: _Numbers,
    positions: _Positions,
    charge: int = ...,
    uhf: int = ...,
    params: str | None = ...,
    gradient: bool = ...,
    efield: Sequence[float] | None = ...,
    orbitals: bool = ...,
    scf_max_cycles: int | None = ...,
    scf_energy_tol: float | None = ...,
    scf_density_tol: float | None = ...,
    scf_residual_tol: float | None = ...,
    mixer: str | None = ...,
    etemp: float | None = ...,
    unrestricted: bool = ...,
    solvent: str | None = ...,
    solvent_params: str | None = ...,
    cpcmx: str | None = ...,
    cpcmx_mode: str | None = ...,
    nn_model: str | None = ...,
    stabilize: bool = ...,
    keep_degenerate_state: bool = ...,
    saddle_check: str | None = None,
    descend_saddle: bool = False,
) -> CalculateResult: ...
def periodic_calculate(
    numbers: _Numbers,
    positions: _Positions,
    cell: _Positions,
    charge: int = ...,
    uhf: int = ...,
    params: str | None = ...,
    gradient: bool = ...,
    stress: bool = ...,
    kpoints: Sequence[int] | None = ...,
    strain_step: float = ...,
    scf_max_cycles: int | None = ...,
    scf_energy_tol: float | None = ...,
    scf_density_tol: float | None = ...,
    scf_residual_tol: float | None = ...,
    mixer: str | None = ...,
    etemp: float | None = ...,
    pbc: Sequence[bool] | None = ...,
    nn_model: str | None = ...,
) -> PeriodicCalculateResult: ...
def optimize_periodic(
    numbers: _Numbers,
    positions: _Positions,
    cell: _Positions,
    charge: int = ...,
    uhf: int = ...,
    params: str | None = ...,
    relax_cell: bool = ...,
    max_force: float = ...,
    max_stress: float = ...,
    max_iterations: int = ...,
    initial_step: float = ...,
    cell_factor: float | None = ...,
    strain_step: float = ...,
    scf_max_cycles: int | None = ...,
    scf_energy_tol: float | None = ...,
    scf_density_tol: float | None = ...,
    scf_residual_tol: float | None = ...,
    mixer: str | None = ...,
    etemp: float | None = ...,
    pbc: Sequence[bool] | None = ...,
    kpoints: Sequence[int] | None = ...,
    nn_model: str | None = ...,
) -> OptimizePeriodicResult: ...
def hessian(
    numbers: _Numbers,
    positions: _Positions,
    charge: int = ...,
    uhf: int = ...,
    params: str | None = ...,
    step_bohr: float = ...,
    efield: Sequence[float] | None = ...,
    method: str | None = ...,
    scf_max_cycles: int | None = ...,
    scf_energy_tol: float | None = ...,
    scf_density_tol: float | None = ...,
    scf_residual_tol: float | None = ...,
    mixer: str | None = ...,
    etemp: float | None = ...,
    solvent: str | None = ...,
    solvent_params: str | None = ...,
    cpcmx: str | None = ...,
    cpcmx_mode: str | None = ...,
    nn_model: str | None = ...,
    cell: _Positions | None = ...,
    pbc: Sequence[bool] | None = ...,
    keep_degenerate_state: bool = ...,
    saddle_check: str | None = None,
    descend_saddle: bool = False,
) -> _Positions: ...
def frequencies(
    numbers: _Numbers,
    positions: _Positions,
    charge: int = ...,
    uhf: int = ...,
    params: str | None = ...,
    step_bohr: float = ...,
    efield: Sequence[float] | None = ...,
    method: str | None = ...,
    scf_max_cycles: int | None = ...,
    scf_energy_tol: float | None = ...,
    scf_density_tol: float | None = ...,
    scf_residual_tol: float | None = ...,
    mixer: str | None = ...,
    etemp: float | None = ...,
    solvent: str | None = ...,
    solvent_params: str | None = ...,
    cpcmx: str | None = ...,
    cpcmx_mode: str | None = ...,
    cell: _Positions | None = ...,
    pbc: Sequence[bool] | None = ...,
    masses: Sequence[float] | None = ...,
    nn_model: str | None = ...,
    keep_degenerate_state: bool = ...,
    saddle_check: str | None = None,
    descend_saddle: bool = False,
) -> _Positions: ...
def hessian_report(
    numbers: _Numbers,
    positions: _Positions,
    charge: int = ...,
    uhf: int = ...,
    params: str | None = ...,
    step_bohr: float = ...,
    efield: Sequence[float] | None = ...,
    method: str | None = ...,
    scf_max_cycles: int | None = ...,
    scf_energy_tol: float | None = ...,
    scf_density_tol: float | None = ...,
    scf_residual_tol: float | None = ...,
    mixer: str | None = ...,
    etemp: float | None = ...,
    solvent: str | None = ...,
    solvent_params: str | None = ...,
    cpcmx: str | None = ...,
    cpcmx_mode: str | None = ...,
    response_max_iterations: int | None = ...,
    response_tolerance: float | None = ...,
    response_accept_residual: float | None = ...,
    response_divergence_factor: float | None = ...,
    response_min_denominator: float | None = ...,
    response_preconditioner_floor: float | None = ...,
    nn_model: str | None = ...,
    cell: _Positions | None = ...,
    pbc: Sequence[bool] | None = ...,
    keep_degenerate_state: bool = ...,
    saddle_check: str | None = None,
    descend_saddle: bool = False,
) -> HessianReport: ...
def frequencies_report(
    numbers: _Numbers,
    positions: _Positions,
    charge: int = ...,
    uhf: int = ...,
    params: str | None = ...,
    step_bohr: float = ...,
    efield: Sequence[float] | None = ...,
    method: str | None = ...,
    scf_max_cycles: int | None = ...,
    scf_energy_tol: float | None = ...,
    scf_density_tol: float | None = ...,
    scf_residual_tol: float | None = ...,
    mixer: str | None = ...,
    etemp: float | None = ...,
    solvent: str | None = ...,
    solvent_params: str | None = ...,
    cpcmx: str | None = ...,
    cpcmx_mode: str | None = ...,
    response_max_iterations: int | None = ...,
    response_tolerance: float | None = ...,
    response_accept_residual: float | None = ...,
    response_divergence_factor: float | None = ...,
    response_min_denominator: float | None = ...,
    response_preconditioner_floor: float | None = ...,
    cell: _Positions | None = ...,
    pbc: Sequence[bool] | None = ...,
    masses: Sequence[float] | None = ...,
    nn_model: str | None = ...,
    keep_degenerate_state: bool = ...,
    saddle_check: str | None = None,
    descend_saddle: bool = False,
) -> FrequenciesReport: ...
def excitations(
    numbers: _Numbers,
    positions: _Positions,
    charge: int = ...,
    uhf: int = ...,
    params: str | None = ...,
    n_states: int = ...,
    method: str | None = ...,
    triplets: bool = ...,
    tolerance: float | None = ...,
    gradient_state: int | None = ...,
    hessian_state: int | None = ...,
    efield: Sequence[float] | None = ...,
    cell: _Positions | None = ...,
    scf_max_cycles: int | None = ...,
    scf_energy_tol: float | None = ...,
    scf_density_tol: float | None = ...,
    scf_residual_tol: float | None = ...,
    mixer: str | None = ...,
    etemp: float | None = ...,
    solvent: str | None = ...,
    solvent_params: str | None = ...,
    kpoints: Sequence[int] | None = ...,
    cpcmx: str | None = ...,
    cpcmx_mode: str | None = ...,
    nn_model: str | None = ...,
    keep_degenerate_state: bool = ...,
    saddle_check: str | None = None,
    descend_saddle: bool = False,
    time_odd_exchange: bool = ...,
    diffuse: bool = ...,
    memory_limit_mib: int | None = ...,
    excitation_shifts: dict[str, Sequence[float]] | None = ...,
) -> ExcitationsResult: ...
def roks(
    numbers: _Numbers,
    positions: _Positions,
    charge: int = ...,
    uhf: int = ...,
    params: str | None = ...,
    tolerance: float = ...,
    scf_max_cycles: int | None = ...,
    scf_energy_tol: float | None = ...,
    scf_density_tol: float | None = ...,
    scf_residual_tol: float | None = ...,
    mixer: str | None = ...,
    etemp: float | None = ...,
    solvent: str | None = ...,
    solvent_params: str | None = ...,
    hessian: bool = ...,
    *,
    stress: bool = ...,
    cell: _Positions | None = ...,
    pbc: Sequence[bool] | None = ...,
    kpoints: Sequence[int] | None = ...,
    efield: Sequence[float] | None = ...,
    cpcmx: str | None = ...,
    cpcmx_mode: str | None = ...,
    nn_model: str | None = ...,
    masses: Sequence[float] | None = ...,
    keep_degenerate_state: bool = ...,
    saddle_check: str | None = None,
    descend_saddle: bool = False,
) -> RoksResult: ...
def mrsf(
    numbers: _Numbers,
    positions: _Positions,
    charge: int = ...,
    uhf: int = ...,
    params: str | None = ...,
    n_states: int = ...,
    kernel: str | None = ...,
    coupling: str | None = ...,
    gradient_state: str | None = ...,
    tolerance: float | None = ...,
    hessian_state: str | None = ...,
    *,
    cell: _Positions | None = ...,
    pbc: Sequence[bool] | None = ...,
    efield: Sequence[float] | None = ...,
    scf_max_cycles: int | None = ...,
    scf_energy_tol: float | None = ...,
    scf_density_tol: float | None = ...,
    scf_residual_tol: float | None = ...,
    mixer: str | None = ...,
    solvent: str | None = ...,
    solvent_params: str | None = ...,
    cpcmx: str | None = ...,
    cpcmx_mode: str | None = ...,
    keep_degenerate_state: bool = ...,
    saddle_check: str | None = None,
    descend_saddle: bool = False,
) -> MrsfResult: ...
class CdSpectrum(TypedDict):
    grid: npt.NDArray[np.float64]
    rotatory_density: npt.NDArray[np.float64]
    delta_epsilon: npt.NDArray[np.float64]
    axis_unit: str
    rotatory_density_unit: str
    delta_epsilon_unit: str
    profile: str
    fwhm: float
    converged: Optional[bool]
    warnings: List[str]
    convention: str

class ContinuousCdResult(CdSpectrum):
    wavelength_nm: npt.NDArray[np.float64]

class NmrSpectrumResult(TypedDict):
    grid_ppm: npt.NDArray[np.float64]
    elements: list[int]
    intensity: npt.NDArray[np.float64]
    fwhm_ppm: float
    spacing_ppm: float
    profile: str
    intensity_unit: str
    converged: None
    warnings: list[str]

class VcdResult(TypedDict):
    frequencies_cm: npt.NDArray[np.float64]
    rigid_body: list[bool]
    displacements: list[list[list[float]]]
    ir_intensities_km_mol: npt.NDArray[np.float64]
    rotatory_strength: list[float | None]
    rotatory_strength_cgs_1e44: list[float | None]
    electric_transition: list[list[float] | None]
    magnetic_transition_imag: list[list[float] | None]
    apt: npt.NDArray[np.float64]
    aat: npt.NDArray[np.float64]
    aat_electronic: npt.NDArray[np.float64]
    aat_nuclear: npt.NDArray[np.float64]
    origin: list[float]
    unrestricted: bool
    hessian_antisymmetry: float
    geometry_response_solved: int
    geometry_response_reused: int
    magnetic_solve_count: int
    aat_unit: str
    rotatory_strength_unit: str
    spectrum: CdSpectrum
    converged: bool
    max_residual: float
    warnings: list[str]

def nmr_spectrum(
    positions_ppm: npt.NDArray[np.float64], atomic_numbers: npt.NDArray[np.int64],
    fwhm_ppm: float = 0.01, start: Optional[float] = None,
    stop: Optional[float] = None, points: Optional[int] = None,
) -> NmrSpectrumResult: ...

def ecd_spectrum(
    energies_ev: npt.NDArray[np.float64], rotatory_cgs: npt.NDArray[np.float64],
    fwhm: float = 0.4, start: float = 0.0, stop: float = 10.0,
    points: int = 2001, profile: str = "gaussian",
) -> ContinuousCdResult: ...

def vcd(
    numbers: npt.NDArray[np.int64], positions: npt.NDArray[np.float64],
    charge: int = 0, uhf: int = 0, params: Optional[str] = None,
    origin: Optional[Sequence[float]] = None,
    fwhm: float = 10.0, start: float = 0.0, stop: float = 4000.0,
    points: int = 2001, profile: str = "lorentzian",
    scf_max_cycles: Optional[int] = None, scf_energy_tol: Optional[float] = None,
    scf_density_tol: Optional[float] = None, scf_residual_tol: Optional[float] = None,
    mixer: Optional[str] = None, etemp: Optional[float] = None,
    solvent: Optional[str] = None, solvent_params: Optional[str] = None,
    cpcmx: str | None = ...,
    cpcmx_mode: str | None = ...,
    keep_degenerate_state: bool = ...,
    saddle_check: str | None = None,
    descend_saddle: bool = False,
) -> VcdResult: ...

def td_ecd(
    numbers: _Numbers,
    positions: _Positions,
    charge: int = ...,
    uhf: int = ...,
    params: str | None = ...,
    n_states: int = ...,
    method: str | None = ...,
    triplets: bool = ...,
    tolerance: float | None = ...,
    origin: Sequence[float] | None = ...,
    efield: Sequence[float] | None = ...,
    scf_max_cycles: int | None = ...,
    scf_energy_tol: float | None = ...,
    scf_density_tol: float | None = ...,
    scf_residual_tol: float | None = ...,
    mixer: str | None = ...,
    etemp: float | None = ...,
    solvent: str | None = ...,
    solvent_params: str | None = ...,
    cpcmx: str | None = ...,
    cpcmx_mode: str | None = ...,
    nn_model: str | None = ...,
    keep_degenerate_state: bool = ...,
    saddle_check: str | None = None,
    descend_saddle: bool = False,
    time_odd_exchange: bool = ...,
) -> TdEcdResult: ...
def polarizability(
    numbers: _Numbers,
    positions: _Positions,
    charge: int = ...,
    uhf: int = ...,
    params: str | None = ...,
    efield: Sequence[float] | None = ...,
    scf_max_cycles: int | None = ...,
    scf_energy_tol: float | None = ...,
    scf_density_tol: float | None = ...,
    scf_residual_tol: float | None = ...,
    mixer: str | None = ...,
    etemp: float | None = ...,
    solvent: str | None = ...,
    solvent_params: str | None = ...,
    response_max_iterations: int | None = ...,
    response_tolerance: float | None = ...,
    response_accept_residual: float | None = ...,
    response_divergence_factor: float | None = ...,
    response_min_denominator: float | None = ...,
    response_preconditioner_floor: float | None = ...,
    magnetic_field: Sequence[float] | None = ...,
    cpcmx: str | None = ...,
    cpcmx_mode: str | None = ...,
    *,
    diffuse: bool = ...,
    memory_limit_mib: int | None = ...,
    nn_model: str | None = ...,
    keep_degenerate_state: bool = ...,
    saddle_check: str | None = None,
    descend_saddle: bool = False,
) -> PolarizabilityResult: ...
def vibrational_spectra(
    numbers: _Numbers,
    positions: _Positions,
    charge: int = ...,
    uhf: int = ...,
    params: str | None = ...,
    ir: bool = ...,
    raman: bool = ...,
    step_bohr: float = ...,
    field_step: float = ...,
    efield: Sequence[float] | None = ...,
    method: str | None = ...,
    scf_max_cycles: int | None = ...,
    scf_energy_tol: float | None = ...,
    scf_density_tol: float | None = ...,
    scf_residual_tol: float | None = ...,
    mixer: str | None = ...,
    etemp: float | None = ...,
    solvent: str | None = ...,
    solvent_params: str | None = ...,
    masses: Sequence[float] | None = ...,
    *,
    nn_model: str | None = ...,
    response_max_iterations: int | None = ...,
    response_tolerance: float | None = ...,
    response_accept_residual: float | None = ...,
    response_divergence_factor: float | None = ...,
    response_min_denominator: float | None = ...,
    response_preconditioner_floor: float | None = ...,
    cpcmx: str | None = ...,
    cpcmx_mode: str | None = ...,
    diffuse: bool = ...,
    memory_limit_mib: int | None = ...,
    keep_degenerate_state: bool = ...,
    saddle_check: str | None = None,
    descend_saddle: bool = False,
) -> VibrationalSpectraResult: ...
def cli_main(args: list[str]) -> int: ...

# The `gxtb-rs-train` console script. Present ONLY when the extension was built
# with both the `python` and `train` features; `gxtb_rs._train_cli` checks for
# it and says what to build when it is absent, so a caller must not assume it
# exists. Stubbed here because a registered `#[pyfunction]` missing from this
# file is invisible to the parity gate (a review, F8).
def train_cli_main(args: list[str]) -> int: ...

# The three-surface feature registry (`gxtb_rs::features::feature_registry`),
# as a list of rows: id / rust_entry / python_name / ase_name / status /
# reason. `python/tests` iterates THESE rows rather than a hand-kept copy of
# the name lists, so the Rust registry is the single source of truth for what
# every surface must expose (design §11c (surface completion)).
def feature_registry() -> list[FeatureRow]: ...

# --------------------------------------------------------------------------
# design §11c (the surface-wiring backlog): one entry point per implemented feature.
# --------------------------------------------------------------------------

def hyperpolarizability(
    numbers: _Numbers,
    positions: _Positions,
    charge: int = ...,
    uhf: int = ...,
    params: str | None = ...,
    field_step: float = ...,
    process: str = ...,
    omega: float | None = ...,
    omega_2: float | None = ...,
    damping: float | None = ...,
    efield: Sequence[float] | None = ...,
    nn_model: str | None = ...,
    scf_max_cycles: int | None = ...,
    scf_energy_tol: float | None = ...,
    scf_density_tol: float | None = ...,
    scf_residual_tol: float | None = ...,
    mixer: str | None = ...,
    etemp: float | None = ...,
    solvent: str | None = ...,
    solvent_params: str | None = ...,
    cpcmx: str | None = ...,
    cpcmx_mode: str | None = ...,
    time_odd_exchange: bool = ...,
    keep_degenerate_state: bool = ...,
    saddle_check: str | None = None,
    descend_saddle: bool = False,
) -> HyperpolarizabilityResult: ...
def second_hyperpolarizability(
    numbers: _Numbers,
    positions: _Positions,
    charge: int = ...,
    uhf: int = ...,
    params: str | None = ...,
    process: str = ...,
    omega: float | None = ...,
    damping: float | None = ...,
    efield: Sequence[float] | None = ...,
    scf_max_cycles: int | None = ...,
    scf_energy_tol: float | None = ...,
    scf_density_tol: float | None = ...,
    scf_residual_tol: float | None = ...,
    mixer: str | None = ...,
    etemp: float | None = ...,
    solvent: str | None = ...,
    solvent_params: str | None = ...,
    nn_model: str | None = ...,
    cpcmx: str | None = ...,
    cpcmx_mode: str | None = ...,
    time_odd_exchange: bool = ...,
    keep_degenerate_state: bool = ...,
    saddle_check: str | None = None,
    descend_saddle: bool = False,
) -> SecondHyperpolarizabilityResult: ...
def anharmonic(
    numbers: _Numbers,
    positions: _Positions,
    charge: int = ...,
    uhf: int = ...,
    params: str | None = ...,
    mode_step: float = ...,
    richardson: bool = ...,
    minimum_frequency_cm: float | None = ...,
    include_quartic: bool | None = ...,
    route: str | None = ...,
    efield: Sequence[float] | None = ...,
    scf_max_cycles: int | None = ...,
    scf_energy_tol: float | None = ...,
    scf_density_tol: float | None = ...,
    scf_residual_tol: float | None = ...,
    mixer: str | None = ...,
    etemp: float | None = ...,
    solvent: str | None = ...,
    solvent_params: str | None = ...,
    cpcmx: str | None = ...,
    cpcmx_mode: str | None = ...,
    nn_model: str | None = ...,
    keep_degenerate_state: bool = ...,
    saddle_check: str | None = None,
    descend_saddle: bool = False,
) -> AnharmonicResult: ...
def elastic_constants(
    numbers: _Numbers,
    positions: _Positions,
    cell: _Positions,
    charge: int = ...,
    uhf: int = ...,
    params: str | None = ...,
    relax_ions: bool = ...,
    strain_step: float | None = ...,
    finite_difference: bool = ...,
    scf_max_cycles: int | None = ...,
    scf_energy_tol: float | None = ...,
    scf_density_tol: float | None = ...,
    scf_residual_tol: float | None = ...,
    mixer: str | None = ...,
    etemp: float | None = ...,
    kpoints: Sequence[int] | None = ...,
    response_max_iterations: int | None = ...,
    response_tolerance: float | None = ...,
    response_accept_residual: float | None = ...,
    response_divergence_factor: float | None = ...,
    response_min_denominator: float | None = ...,
    response_preconditioner_floor: float | None = ...,
    nn_model: str | None = ...,
) -> ElasticConstantsResult: ...
def third_order_elastic_constants(
    numbers: _Numbers,
    positions: _Positions,
    cell: _Positions,
    charge: int = ...,
    uhf: int = ...,
    params: str | None = ...,
    strain_step: float | None = ...,
    route: str | None = ...,
    scf_max_cycles: int | None = ...,
    scf_energy_tol: float | None = ...,
    scf_density_tol: float | None = ...,
    scf_residual_tol: float | None = ...,
    mixer: str | None = ...,
    etemp: float | None = ...,
    kpoints: Sequence[int] | None = ...,
    nn_model: str | None = ...,
) -> ThirdOrderElasticResult: ...
def fourth_order_elastic_constants(
    numbers: _Numbers,
    positions: _Positions,
    cell: _Positions,
    charge: int = ...,
    uhf: int = ...,
    params: str | None = ...,
    strain_step: float | None = ...,
    route: str | None = ...,
    scf_max_cycles: int | None = ...,
    scf_energy_tol: float | None = ...,
    scf_density_tol: float | None = ...,
    scf_residual_tol: float | None = ...,
    mixer: str | None = ...,
    etemp: float | None = ...,
    kpoints: Sequence[int] | None = ...,
    nn_model: str | None = ...,
) -> FourthOrderElasticResult: ...
def phonons(
    numbers: _Numbers,
    positions: _Positions,
    cell: _Positions,
    replication: Sequence[int] = ...,
    charge: int = ...,
    uhf: int = ...,
    params: str | None = ...,
    scf_max_cycles: int | None = ...,
    scf_energy_tol: float | None = ...,
    scf_density_tol: float | None = ...,
    scf_residual_tol: float | None = ...,
    mixer: str | None = ...,
    etemp: float | None = ...,
    nn_model: str | None = ...,
) -> PhononsResult: ...
def phonon_band(
    numbers: _Numbers,
    positions: _Positions,
    cell: _Positions,
    path: str,
    replication: Sequence[int] = ...,
    points_per_segment: int = ...,
    nac: str | None = ...,
    epsilon: float | None = ...,
    charge: int = ...,
    uhf: int = ...,
    params: str | None = ...,
    scf_max_cycles: int | None = ...,
    scf_energy_tol: float | None = ...,
    scf_density_tol: float | None = ...,
    scf_residual_tol: float | None = ...,
    mixer: str | None = ...,
    etemp: float | None = ...,
    nn_model: str | None = ...,
) -> PhononBandResult: ...
def born_charges(
    numbers: _Numbers,
    positions: _Positions,
    cell: _Positions,
    replication: Sequence[int] = ...,
    charge: int = ...,
    uhf: int = ...,
    params: str | None = ...,
    scf_max_cycles: int | None = ...,
    scf_energy_tol: float | None = ...,
    scf_density_tol: float | None = ...,
    scf_residual_tol: float | None = ...,
    mixer: str | None = ...,
    etemp: float | None = ...,
    source: str = ...,
    response_max_iterations: int | None = ...,
    response_tolerance: float | None = ...,
    response_accept_residual: float | None = ...,
    response_divergence_factor: float | None = ...,
    response_min_denominator: float | None = ...,
    response_preconditioner_floor: float | None = ...,
    nn_model: str | None = ...,
) -> BornChargesResult: ...
def lanczos_spectrum(
    numbers: _Numbers,
    positions: _Positions,
    omegas: Sequence[float],
    width: float = ...,
    vectors: int = ...,
    tolerance: float = ...,
    time_odd_exchange: bool = ...,
    charge: int = ...,
    uhf: int = ...,
    params: str | None = ...,
    efield: Sequence[float] | None = ...,
    scf_max_cycles: int | None = ...,
    scf_energy_tol: float | None = ...,
    scf_density_tol: float | None = ...,
    scf_residual_tol: float | None = ...,
    mixer: str | None = ...,
    etemp: float | None = ...,
    solvent: str | None = ...,
    solvent_params: str | None = ...,
    nn_model: str | None = ...,
    keep_degenerate_state: bool = ...,
    saddle_check: str | None = None,
    descend_saddle: bool = False,
) -> LanczosSpectrumResult: ...
def quantum_metric(
    numbers: _Numbers,
    positions: _Positions,
    cell: _Positions,
    replication: Sequence[int],
    omegas: Sequence[float] = ...,
    width: float = ...,
    charge: int = ...,
    uhf: int = ...,
    params: str | None = ...,
    scf_max_cycles: int | None = ...,
    scf_energy_tol: float | None = ...,
    scf_density_tol: float | None = ...,
    scf_residual_tol: float | None = ...,
    mixer: str | None = ...,
    etemp: float | None = ...,
    nn_model: str | None = ...,
) -> QuantumMetricResult: ...
def dielectric_tensor(
    numbers: _Numbers,
    positions: _Positions,
    cell: _Positions,
    replication: Sequence[int] = ...,
    charge: int = ...,
    uhf: int = ...,
    params: str | None = ...,
    scf_max_cycles: int | None = ...,
    scf_energy_tol: float | None = ...,
    scf_density_tol: float | None = ...,
    scf_residual_tol: float | None = ...,
    mixer: str | None = ...,
    etemp: float | None = ...,
    response_max_iterations: int | None = ...,
    response_tolerance: float | None = ...,
    response_accept_residual: float | None = ...,
    response_divergence_factor: float | None = ...,
    response_min_denominator: float | None = ...,
    response_preconditioner_floor: float | None = ...,
    nn_model: str | None = ...,
) -> DielectricTensorResult: ...
def dielectric_at_q(
    numbers: _Numbers,
    positions: _Positions,
    cell: _Positions,
    q: Sequence[float],
    replication: Sequence[int] = ...,
    charge: int = ...,
    uhf: int = ...,
    params: str | None = ...,
    scf_max_cycles: int | None = ...,
    scf_energy_tol: float | None = ...,
    scf_density_tol: float | None = ...,
    scf_residual_tol: float | None = ...,
    mixer: str | None = ...,
    etemp: float | None = ...,
    response_max_iterations: int | None = ...,
    response_tolerance: float | None = ...,
    response_accept_residual: float | None = ...,
    response_divergence_factor: float | None = ...,
    response_min_denominator: float | None = ...,
    response_preconditioner_floor: float | None = ...,
    nn_model: str | None = ...,
) -> DielectricAtQResult: ...
def periodic_hyperpolarizability(
    numbers: _Numbers,
    positions: _Positions,
    cell: _Positions,
    replication: Sequence[int] = ...,
    charge: int = ...,
    uhf: int = ...,
    params: str | None = ...,
    scf_max_cycles: int | None = ...,
    scf_energy_tol: float | None = ...,
    scf_density_tol: float | None = ...,
    scf_residual_tol: float | None = ...,
    mixer: str | None = ...,
    etemp: float | None = ...,
    response_max_iterations: int | None = ...,
    response_tolerance: float | None = ...,
    response_accept_residual: float | None = ...,
    response_divergence_factor: float | None = ...,
    response_min_denominator: float | None = ...,
    response_preconditioner_floor: float | None = ...,
    nn_model: str | None = ...,
) -> PeriodicHyperpolarizabilityResult: ...
def periodic_raman(
    numbers: _Numbers,
    positions: _Positions,
    cell: _Positions,
    replication: Sequence[int] = ...,
    modes: bool = ...,
    charge: int = ...,
    uhf: int = ...,
    params: str | None = ...,
    scf_max_cycles: int | None = ...,
    scf_energy_tol: float | None = ...,
    scf_density_tol: float | None = ...,
    scf_residual_tol: float | None = ...,
    mixer: str | None = ...,
    etemp: float | None = ...,
    response_max_iterations: int | None = ...,
    response_tolerance: float | None = ...,
    response_accept_residual: float | None = ...,
    response_divergence_factor: float | None = ...,
    response_min_denominator: float | None = ...,
    response_preconditioner_floor: float | None = ...,
) -> PeriodicRamanResult: ...
def berry_polarization(
    numbers: _Numbers,
    positions: _Positions,
    cell: _Positions,
    replication: Sequence[int] = ...,
    charge: int = ...,
    uhf: int = ...,
    params: str | None = ...,
    scf_max_cycles: int | None = ...,
    scf_energy_tol: float | None = ...,
    scf_density_tol: float | None = ...,
    scf_residual_tol: float | None = ...,
    mixer: str | None = ...,
    etemp: float | None = ...,
    nn_model: str | None = ...,
) -> BerryPolarizationResult: ...
def quantum_hall(
    numbers: _Numbers,
    positions: _Positions,
    cell: _Positions,
    field: float | None = ...,
    flux: tuple[int, int] | None = ...,
    replication: Sequence[int] = ...,
    plane: Sequence[int] = ...,
    max_q: int = ...,
    mesh: int = ...,
    spin: str | None = ...,
    charge: int = ...,
    uhf: int = ...,
    params: str | None = ...,
    scf_max_cycles: int | None = ...,
    scf_energy_tol: float | None = ...,
    scf_density_tol: float | None = ...,
    scf_residual_tol: float | None = ...,
    mixer: str | None = ...,
    etemp: float | None = ...,
) -> QuantumHallResult: ...
def effective_mass(
    numbers: _Numbers,
    positions: _Positions,
    cell: _Positions,
    replication: Sequence[int] = ...,
    k: Sequence[float] = ...,
    tolerance: float | None = ...,
    spin: str | None = ...,
    charge: int = ...,
    uhf: int = ...,
    params: str | None = ...,
    scf_max_cycles: int | None = ...,
    scf_energy_tol: float | None = ...,
    scf_density_tol: float | None = ...,
    scf_residual_tol: float | None = ...,
    mixer: str | None = ...,
    etemp: float | None = ...,
) -> EffectiveMassResult: ...
def boltzmann_transport(
    numbers: _Numbers,
    positions: _Positions,
    cell: _Positions,
    temperatures: Sequence[float],
    replication: Sequence[int] = ...,
    mesh: Sequence[int] = ...,
    doping: float = ...,
    mu: float | None = ...,
    charge: int = ...,
    uhf: int = ...,
    params: str | None = ...,
    scf_max_cycles: int | None = ...,
    scf_energy_tol: float | None = ...,
    scf_density_tol: float | None = ...,
    scf_residual_tol: float | None = ...,
    mixer: str | None = ...,
    etemp: float | None = ...,
) -> TransportResult: ...
def berry_curvature_dipole(
    numbers: _Numbers,
    positions: _Positions,
    cell: _Positions,
    temperature: float,
    replication: Sequence[int] = ...,
    mesh: Sequence[int] = ...,
    doping: float = ...,
    mu: float | None = ...,
    shifted: bool = ...,
    charge: int = ...,
    uhf: int = ...,
    params: str | None = ...,
    scf_max_cycles: int | None = ...,
    scf_energy_tol: float | None = ...,
    scf_density_tol: float | None = ...,
    scf_residual_tol: float | None = ...,
    mixer: str | None = ...,
    etemp: float | None = ...,
) -> BerryDipoleResult: ...
def wannier_flow(
    numbers: _Numbers,
    positions: _Positions,
    cell: _Positions,
    replication: Sequence[int] = ...,
    loop_axis: int = ...,
    flow_axis: int = ...,
    offset: float = ...,
    loop_divisions: int = ...,
    flow_points: int = ...,
    spin: str | None = ...,
    charge: int = ...,
    uhf: int = ...,
    params: str | None = ...,
    scf_max_cycles: int | None = ...,
    scf_energy_tol: float | None = ...,
    scf_density_tol: float | None = ...,
    scf_residual_tol: float | None = ...,
    mixer: str | None = ...,
    etemp: float | None = ...,
) -> WannierFlowResult: ...
def cubic_force_constants(
    numbers: _Numbers,
    positions: _Positions,
    cell: _Positions,
    replication: Sequence[int] = ...,
    step: float | None = ...,
    route: str | None = ...,
    threshold: float = ...,
    return_tensor: bool = ...,
    charge: int = ...,
    uhf: int = ...,
    params: str | None = ...,
    scf_max_cycles: int | None = ...,
    scf_energy_tol: float | None = ...,
    scf_density_tol: float | None = ...,
    scf_residual_tol: float | None = ...,
    mixer: str | None = ...,
    etemp: float | None = ...,
    nn_model: str | None = ...,
) -> CubicForceConstantsResult: ...
def cubic_force_constants_along(
    numbers: _Numbers,
    positions: _Positions,
    cell: _Positions,
    probes: Sequence[int | Sequence[float]],
    replication: Sequence[int] = ...,
    step: float = ...,
    charge: int = ...,
    uhf: int = ...,
    params: str | None = ...,
    scf_max_cycles: int | None = ...,
    scf_energy_tol: float | None = ...,
    scf_density_tol: float | None = ...,
    scf_residual_tol: float | None = ...,
    mixer: str | None = ...,
    etemp: float | None = ...,
    nn_model: str | None = ...,
) -> CubicForceConstantsAlongResult: ...
def quartic_force_constants_along(
    numbers: _Numbers,
    positions: _Positions,
    cell: _Positions,
    pairs: Sequence[Sequence[int | Sequence[float]]],
    replication: Sequence[int] = ...,
    step: float = ...,
    charge: int = ...,
    uhf: int = ...,
    params: str | None = ...,
    scf_max_cycles: int | None = ...,
    scf_energy_tol: float | None = ...,
    scf_density_tol: float | None = ...,
    scf_residual_tol: float | None = ...,
    mixer: str | None = ...,
    etemp: float | None = ...,
    nn_model: str | None = ...,
) -> QuarticForceConstantsAlongResult: ...
def magnetic_field(
    numbers: _Numbers,
    positions: _Positions,
    field: Sequence[float],
    full_phase: bool = ...,
    tmag: bool = ...,
    zero_field_reference: bool = ...,
    spin_zeeman: bool = ...,
    charge: int = ...,
    uhf: int = ...,
    params: str | None = ...,
    scf_max_cycles: int | None = ...,
    scf_energy_tol: float | None = ...,
    scf_density_tol: float | None = ...,
    scf_residual_tol: float | None = ...,
    mixer: str | None = ...,
    etemp: float | None = ...,
    keep_degenerate_state: bool = ...,
    saddle_check: str | None = None,
    descend_saddle: bool = False,
) -> MagneticFieldResult: ...
def magnetic_field_gradient(
    numbers: _Numbers,
    positions: _Positions,
    field: Sequence[float],
    full_phase: bool = ...,
    tmag: bool = ...,
    spin_zeeman: bool = ...,
    charge: int = ...,
    uhf: int = ...,
    params: str | None = ...,
    scf_max_cycles: int | None = ...,
    scf_energy_tol: float | None = ...,
    scf_density_tol: float | None = ...,
    scf_residual_tol: float | None = ...,
    mixer: str | None = ...,
    etemp: float | None = ...,
    keep_degenerate_state: bool = ...,
    saddle_check: str | None = None,
    descend_saddle: bool = False,
) -> MagneticFieldGradientResult: ...
def conceptual_dft(
    numbers: _Numbers,
    positions: _Positions,
    route: str = ...,
    cation_multiplicity: int = ...,
    anion_multiplicity: int = ...,
    charge: int = ...,
    uhf: int = ...,
    params: str | None = ...,
    scf_max_cycles: int | None = ...,
    scf_energy_tol: float | None = ...,
    scf_density_tol: float | None = ...,
    scf_residual_tol: float | None = ...,
    mixer: str | None = ...,
    etemp: float | None = ...,
    solvent: str | None = ...,
    solvent_params: str | None = ...,
    cpcmx: str | None = ...,
    cpcmx_mode: str | None = ...,
    keep_degenerate_state: bool = ...,
    saddle_check: str | None = None,
    descend_saddle: bool = False,
) -> ConceptualDftResult:
    """Conceptual descriptors for the selected route.

    The frozen-orbital route neglects ion relaxation and uses normalized
    equal-weight projectors within degenerate frontier blocks.
    """
    ...
def spin_conceptual_dft(
    numbers: _Numbers,
    positions: _Positions,
    route: str = ...,
    kernel_coupling: str = ...,
    charge: int = ...,
    uhf: int = ...,
    params: str | None = ...,
    scf_max_cycles: int | None = ...,
    scf_energy_tol: float | None = ...,
    scf_density_tol: float | None = ...,
    scf_residual_tol: float | None = ...,
    mixer: str | None = ...,
    etemp: float | None = ...,
    solvent: str | None = ...,
    solvent_params: str | None = ...,
    cpcmx: str | None = ...,
    cpcmx_mode: str | None = ...,
    keep_degenerate_state: bool = ...,
    saddle_check: str | None = None,
    descend_saddle: bool = False,
) -> SpinConceptualDftResult:
    """Spin-resolved descriptors; frozen degenerate frontiers use block ensembles."""
    ...
def gruneisen(
    numbers: _Numbers,
    positions: _Positions,
    cell: _Positions,
    replication: Sequence[int] = ...,
    bulk_modulus_gpa: float | None = ...,
    charge: int = ...,
    uhf: int = ...,
    params: str | None = ...,
    scf_max_cycles: int | None = ...,
    scf_energy_tol: float | None = ...,
    scf_density_tol: float | None = ...,
    scf_residual_tol: float | None = ...,
    mixer: str | None = ...,
    etemp: float | None = ...,
    nn_model: str | None = ...,
) -> GruneisenResult: ...
def phonon_thermodynamics(
    numbers: _Numbers,
    positions: _Positions,
    cell: _Positions,
    replication: Sequence[int] = ...,
    temperatures: Sequence[float] | None = ...,
    imaginary: str | None = ...,
    dos: bool = ...,
    dos_bins: int | None = ...,
    dos_smearing_cm: float | None = ...,
    charge: int = ...,
    uhf: int = ...,
    params: str | None = ...,
    scf_max_cycles: int | None = ...,
    scf_energy_tol: float | None = ...,
    scf_density_tol: float | None = ...,
    scf_residual_tol: float | None = ...,
    mixer: str | None = ...,
    etemp: float | None = ...,
    nn_model: str | None = ...,
) -> PhononThermodynamicsResult: ...
def elastic_moduli(
    numbers: _Numbers,
    positions: _Positions,
    cell: _Positions,
    charge: int = ...,
    uhf: int = ...,
    params: str | None = ...,
    relax_ions: bool = ...,
    strain_step: float | None = ...,
    finite_difference: bool = ...,
    scf_max_cycles: int | None = ...,
    scf_energy_tol: float | None = ...,
    scf_density_tol: float | None = ...,
    scf_residual_tol: float | None = ...,
    mixer: str | None = ...,
    etemp: float | None = ...,
    kpoints: Sequence[int] | None = ...,
    response_max_iterations: int | None = ...,
    response_tolerance: float | None = ...,
    response_accept_residual: float | None = ...,
    response_divergence_factor: float | None = ...,
    response_min_denominator: float | None = ...,
    response_preconditioner_floor: float | None = ...,
    nn_model: str | None = ...,
) -> ElasticModuliResult: ...
def crystal_ir(
    numbers: _Numbers,
    positions: _Positions,
    cell: _Positions,
    epsilon_infinity: float,
    damping_cm: float,
    replication: Sequence[int] = ...,
    charge: int = ...,
    uhf: int = ...,
    params: str | None = ...,
    born_source: str | None = ...,
    declaration: str | None = ...,
    points: int | None = ...,
    stop_cm: float | None = ...,
    scf_max_cycles: int | None = ...,
    scf_energy_tol: float | None = ...,
    scf_density_tol: float | None = ...,
    scf_residual_tol: float | None = ...,
    mixer: str | None = ...,
    etemp: float | None = ...,
    nn_model: str | None = ...,
) -> CrystalIrResult: ...
def electron_phonon(
    numbers: _Numbers,
    positions: _Positions,
    cell: _Positions,
    fermi_smearing: float,
    phonon_smearing: float,
    mu_star: float,
    replication: Sequence[int] = ...,
    q_mesh: Sequence[int] | None = ...,
    smearing_ladder: Sequence[float] | None = ...,
    points: int | None = ...,
    acoustic_cutoff_cm: float | None = ...,
    charge: int = ...,
    uhf: int = ...,
    params: str | None = ...,
    scf_max_cycles: int | None = ...,
    scf_energy_tol: float | None = ...,
    scf_density_tol: float | None = ...,
    scf_residual_tol: float | None = ...,
    mixer: str | None = ...,
    etemp: float | None = ...,
) -> ElectronPhononResult: ...
def electrostriction(
    numbers: _Numbers,
    positions: _Positions,
    cell: _Positions,
    replication: Sequence[int] = ...,
    route: str | None = ...,
    strain_step: float | None = ...,
    columns: Sequence[str] | None = ...,
    rotation_probe: str | None = ...,
    charge: int = ...,
    uhf: int = ...,
    params: str | None = ...,
    scf_max_cycles: int | None = ...,
    scf_energy_tol: float | None = ...,
    scf_density_tol: float | None = ...,
    scf_residual_tol: float | None = ...,
    mixer: str | None = ...,
    etemp: float | None = ...,
    nn_model: str | None = ...,
) -> ElectrostrictionResult: ...
def piezo_higher(
    numbers: _Numbers,
    positions: _Positions,
    cell: _Positions,
    replication: Sequence[int] = ...,
    route: str | None = ...,
    inner_step: float | None = ...,
    outer_step: float | None = ...,
    columns: Sequence[str] | None = ...,
    directions: Sequence[str] | None = ...,
    relax_ions: bool = ...,
    electrostriction_replication: Sequence[int] | None = ...,
    charge: int = ...,
    uhf: int = ...,
    params: str | None = ...,
    scf_max_cycles: int | None = ...,
    scf_energy_tol: float | None = ...,
    scf_density_tol: float | None = ...,
    scf_residual_tol: float | None = ...,
    mixer: str | None = ...,
    etemp: float | None = ...,
    nn_model: str | None = ...,
) -> PiezoHigherResult: ...
def quasi_harmonic(
    numbers: _Numbers,
    positions: _Positions,
    cell: _Positions,
    replication: Sequence[int] = ...,
    charge: int = ...,
    uhf: int = ...,
    params: str | None = ...,
    scales: Sequence[float] | None = ...,
    temperatures: Sequence[float] | None = ...,
    form: str | None = ...,
    scf_max_cycles: int | None = ...,
    scf_energy_tol: float | None = ...,
    scf_density_tol: float | None = ...,
    scf_residual_tol: float | None = ...,
    mixer: str | None = ...,
    etemp: float | None = ...,
    nn_model: str | None = ...,
) -> QuasiHarmonicResult: ...
def christoffel_velocities(
    numbers: _Numbers,
    positions: _Positions,
    cell: _Positions,
    charge: int = ...,
    uhf: int = ...,
    params: str | None = ...,
    relax_ions: bool = ...,
    strain_step: float | None = ...,
    finite_difference: bool = ...,
    polar_samples: int | None = ...,
    directions: Sequence[Sequence[float]] | None = ...,
    strain: Sequence[float] | None = ...,
    scf_max_cycles: int | None = ...,
    scf_energy_tol: float | None = ...,
    scf_density_tol: float | None = ...,
    scf_residual_tol: float | None = ...,
    mixer: str | None = ...,
    etemp: float | None = ...,
    kpoints: Sequence[int] | None = ...,
    response_max_iterations: int | None = ...,
    response_tolerance: float | None = ...,
    response_accept_residual: float | None = ...,
    response_divergence_factor: float | None = ...,
    response_min_denominator: float | None = ...,
    response_preconditioner_floor: float | None = ...,
    nn_model: str | None = ...,
) -> ChristoffelResult: ...
def equation_of_state(
    numbers: _Numbers,
    positions: _Positions,
    cell: _Positions,
    scales: Sequence[float] | None = ...,
    charge: int = ...,
    uhf: int = ...,
    params: str | None = ...,
    scf_max_cycles: int | None = ...,
    scf_energy_tol: float | None = ...,
    scf_density_tol: float | None = ...,
    scf_residual_tol: float | None = ...,
    mixer: str | None = ...,
    etemp: float | None = ...,
    kpoints: Sequence[int] | None = ...,
    nn_model: str | None = ...,
) -> EquationOfStateResult: ...
def quartic_force_constants(
    numbers: _Numbers,
    positions: _Positions,
    cell: _Positions,
    replication: Sequence[int] = ...,
    step: float | None = ...,
    route: str | None = ...,
    threshold: float = ...,
    save: str | None = ...,
    charge: int = ...,
    uhf: int = ...,
    params: str | None = ...,
    scf_max_cycles: int | None = ...,
    scf_energy_tol: float | None = ...,
    scf_density_tol: float | None = ...,
    scf_residual_tol: float | None = ...,
    mixer: str | None = ...,
    etemp: float | None = ...,
    nn_model: str | None = ...,
) -> QuarticForceConstantsResult: ...
def static_dielectric(
    numbers: _Numbers,
    positions: _Positions,
    cell: _Positions,
    epsilon_infinity: float,
    replication: Sequence[int] = ...,
    born: str | None = ...,
    charge: int = ...,
    uhf: int = ...,
    params: str | None = ...,
    scf_max_cycles: int | None = ...,
    scf_energy_tol: float | None = ...,
    scf_density_tol: float | None = ...,
    scf_residual_tol: float | None = ...,
    mixer: str | None = ...,
    etemp: float | None = ...,
    nn_model: str | None = ...,
) -> StaticDielectricResult: ...
def electronic_structure(
    numbers: _Numbers,
    positions: _Positions,
    charge: int = ...,
    uhf: int = ...,
    params: str | None = ...,
    efield: Sequence[float] | None = ...,
    scf_max_cycles: int | None = ...,
    scf_energy_tol: float | None = ...,
    scf_density_tol: float | None = ...,
    scf_residual_tol: float | None = ...,
    mixer: str | None = ...,
    etemp: float | None = ...,
    solvent: str | None = ...,
    solvent_params: str | None = ...,
    cpcmx: str | None = ...,
    cpcmx_mode: str | None = ...,
    nn_model: str | None = ...,
    keep_degenerate_state: bool = ...,
    saddle_check: str | None = None,
    descend_saddle: bool = False,
) -> ElectronicStructureResult: ...
def molecular_multipole(
    numbers: _Numbers,
    positions: _Positions,
    order: int,
    convention: str = ...,
    origin: Sequence[float] | None = ...,
    charge: int = ...,
    uhf: int = ...,
    params: str | None = ...,
    efield: Sequence[float] | None = ...,
    scf_max_cycles: int | None = ...,
    scf_energy_tol: float | None = ...,
    scf_density_tol: float | None = ...,
    scf_residual_tol: float | None = ...,
    mixer: str | None = ...,
    etemp: float | None = ...,
    solvent: str | None = ...,
    solvent_params: str | None = ...,
    cpcmx: str | None = ...,
    cpcmx_mode: str | None = ...,
    nn_model: str | None = ...,
    keep_degenerate_state: bool = ...,
    saddle_check: str | None = None,
    descend_saddle: bool = False,
) -> MolecularMultipoleResult: ...
def multipole_gradient(
    numbers: _Numbers,
    positions: _Positions,
    order: int,
    convention: str = ...,
    origin: Sequence[float] | None = ...,
    charge: int = ...,
    uhf: int = ...,
    params: str | None = ...,
    scf_max_cycles: int | None = ...,
    scf_energy_tol: float | None = ...,
    scf_density_tol: float | None = ...,
    scf_residual_tol: float | None = ...,
    mixer: str | None = ...,
    etemp: float | None = ...,
    keep_degenerate_state: bool = ...,
    saddle_check: str | None = None,
    descend_saddle: bool = False,
) -> MultipoleGradientResult: ...
def orbital_energy_gradients(
    numbers: _Numbers,
    positions: _Positions,
    charge: int = ...,
    uhf: int = ...,
    params: str | None = ...,
    scf_max_cycles: int | None = ...,
    scf_energy_tol: float | None = ...,
    scf_density_tol: float | None = ...,
    scf_residual_tol: float | None = ...,
    mixer: str | None = ...,
    etemp: float | None = ...,
    response_max_iterations: int | None = ...,
    response_tolerance: float | None = ...,
    response_accept_residual: float | None = ...,
    response_divergence_factor: float | None = ...,
    response_min_denominator: float | None = ...,
    response_preconditioner_floor: float | None = ...,
    keep_degenerate_state: bool = ...,
    saddle_check: str | None = None,
    descend_saddle: bool = False,
) -> OrbitalEnergyGradientsResult: ...
def frontier_gap_gradient(
    numbers: _Numbers,
    positions: _Positions,
    charge: int = ...,
    uhf: int = ...,
    params: str | None = ...,
    scf_max_cycles: int | None = ...,
    scf_energy_tol: float | None = ...,
    scf_density_tol: float | None = ...,
    scf_residual_tol: float | None = ...,
    mixer: str | None = ...,
    etemp: float | None = ...,
    keep_degenerate_state: bool = ...,
    saddle_check: str | None = None,
    descend_saddle: bool = False,
) -> FrontierGapGradientResult: ...
def hyperfine(
    numbers: _Numbers,
    positions: _Positions,
    charge: int = ...,
    uhf: int = ...,
    params: str | None = ...,
    efield: Sequence[float] | None = ...,
    scf_max_cycles: int | None = ...,
    scf_energy_tol: float | None = ...,
    scf_density_tol: float | None = ...,
    scf_residual_tol: float | None = ...,
    mixer: str | None = ...,
    etemp: float | None = ...,
    solvent: str | None = ...,
    solvent_params: str | None = ...,
    cpcmx: str | None = ...,
    cpcmx_mode: str | None = ...,
    nn_model: str | None = ...,
    keep_degenerate_state: bool = ...,
    saddle_check: str | None = None,
    descend_saddle: bool = False,
) -> HyperfineResult: ...
def magnetizability(
    numbers: _Numbers,
    positions: _Positions,
    charge: int = ...,
    uhf: int = ...,
    params: str | None = ...,
    tmag: bool = ...,
    scf_max_cycles: int | None = ...,
    scf_energy_tol: float | None = ...,
    scf_density_tol: float | None = ...,
    scf_residual_tol: float | None = ...,
    mixer: str | None = ...,
    etemp: float | None = ...,
    solvent: str | None = ...,
    solvent_params: str | None = ...,
    efield: Sequence[float] | None = ...,
    cell: _Positions | None = ...,
    kpoints: Sequence[int] | None = ...,
    cpcmx: str | None = ...,
    cpcmx_mode: str | None = ...,
    nn_model: str | None = ...,
    keep_degenerate_state: bool = ...,
    saddle_check: str | None = None,
    descend_saddle: bool = False,
) -> MagnetizabilityResult: ...
def magnetizability_gradient(
    numbers: _Numbers,
    positions: _Positions,
    charge: int = ...,
    uhf: int = ...,
    params: str | None = ...,
    tmag: bool = ...,
    scf_max_cycles: int | None = ...,
    scf_energy_tol: float | None = ...,
    scf_density_tol: float | None = ...,
    scf_residual_tol: float | None = ...,
    mixer: str | None = ...,
    etemp: float | None = ...,
    solvent: str | None = ...,
    solvent_params: str | None = ...,
    efield: Sequence[float] | None = ...,
    cell: _Positions | None = ...,
    kpoints: Sequence[int] | None = ...,
    cpcmx: str | None = ...,
    cpcmx_mode: str | None = ...,
    keep_degenerate_state: bool = ...,
    saddle_check: str | None = None,
    descend_saddle: bool = False,
) -> MagnetizabilityGradientResult: ...
def hypermagnetizability(
    numbers: _Numbers,
    positions: _Positions,
    charge: int = ...,
    uhf: int = ...,
    params: str | None = ...,
    tmag: bool = ...,
    scf_max_cycles: int | None = ...,
    scf_energy_tol: float | None = ...,
    scf_density_tol: float | None = ...,
    scf_residual_tol: float | None = ...,
    mixer: str | None = ...,
    etemp: float | None = ...,
    solvent: str | None = ...,
    solvent_params: str | None = ...,
    cell: _Positions | None = ...,
    kpoints: Sequence[int] | None = ...,
    cpcmx: str | None = ...,
    cpcmx_mode: str | None = ...,
    nn_model: str | None = ...,
    keep_degenerate_state: bool = ...,
    saddle_check: str | None = None,
    descend_saddle: bool = False,
) -> HypermagnetizabilityResult: ...

def cotton_mouton(
    numbers: _Numbers,
    positions: _Positions,
    charge: int = ...,
    uhf: int = ...,
    params: str | None = ...,
    tmag: bool = ...,
    temperature: float | None = ...,
    response_max_iterations: int | None = ...,
    response_tolerance: float | None = ...,
    response_accept_residual: float | None = ...,
    response_divergence_factor: float | None = ...,
    response_min_denominator: float | None = ...,
    response_preconditioner_floor: float | None = ...,
    efield: Sequence[float] | None = ...,
    scf_max_cycles: int | None = ...,
    scf_energy_tol: float | None = ...,
    scf_density_tol: float | None = ...,
    scf_residual_tol: float | None = ...,
    mixer: str | None = ...,
    etemp: float | None = ...,
    solvent: str | None = ...,
    solvent_params: str | None = ...,
    cpcmx: str | None = ...,
    cpcmx_mode: str | None = ...,
    nn_model: str | None = ...,
    keep_degenerate_state: bool = ...,
    saddle_check: str | None = None,
    descend_saddle: bool = False,
) -> CottonMoutonResult: ...
class McdBand(TypedDict):
    omega: float
    degeneracy: int
    faraday_a: float | None
    faraday_b: float
    faraday_c: float

class McdSpectrumResult(TypedDict):
    states: list[McdBand]
    converged: bool
    max_residual: float
    warnings: list[str]

def mcd(
    numbers: _Numbers,
    positions: _Positions,
    n_states: int = ...,
    charge: int = ...,
    uhf: int = ...,
    params: str | None = ...,
    scf_max_cycles: int | None = ...,
    scf_energy_tol: float | None = ...,
    scf_density_tol: float | None = ...,
    scf_residual_tol: float | None = ...,
    mixer: str | None = ...,
    etemp: float | None = ...,
    solvent: str | None = ...,
    solvent_params: str | None = ...,
    method: str | None = ...,
    tolerance: float = ...,
    efield: Sequence[float] | None = ...,
    unrestricted: bool = ...,
    cell: _Positions | None = ...,
    kpoints: Sequence[int] | None = ...,
    cpcmx: str | None = ...,
    cpcmx_mode: str | None = ...,
    nn_model: str | None = ...,
    keep_degenerate_state: bool = ...,
    saddle_check: str | None = None,
    descend_saddle: bool = False,
) -> McdSpectrumResult: ...

class MolecularCurieBand(TypedDict):
    omega: float
    degeneracy: int
    axis_faraday_c: list[float]
    faraday_c: float
    population_slope: float
    equilibrium_ground_slope: float

class MolecularCurieResult(TypedDict):
    model: str
    guide_charge: int
    frozen_orbitals: int
    active_orbitals: int
    active_electrons: int
    determinants: int
    temperature_kelvin: float
    kbt_hartree: float
    ground_degeneracy: int
    ground_gap_hartree: float
    ground_population: float
    magnetic_origin_bohr: list[float]
    time_reversal_residual: float
    max_scf_residual: float
    max_ci_residual_hartree: float
    zeta_provenance: str
    zeta_limitation: str
    converged: bool
    states: list[MolecularCurieBand]

def molecular_mcd_curie(
    numbers: _Numbers,
    positions: _Positions,
    *,
    guide_charge: int,
    active_orbitals: int,
    frozen_orbitals: int = ...,
    bands: int = ...,
    temperature_kelvin: float = ...,
    zeta: dict[tuple[int, int], float] | None = ...,
    provenance: str | None = ...,
    model: str | None = ...,
    charge: int = ...,
    params: str | None = ...,
    efield: Sequence[float] | None = ...,
    scf_max_cycles: int | None = ...,
    scf_energy_tol: float | None = ...,
    scf_density_tol: float | None = ...,
    scf_residual_tol: float | None = ...,
    mixer: str | None = ...,
    etemp: float | None = ...,
    solvent: str | None = ...,
    solvent_params: str | None = ...,
    cpcmx: str | None = ...,
    cpcmx_mode: str | None = ...,
    keep_degenerate_state: bool = ...,
    saddle_check: str | None = None,
    descend_saddle: bool = False,
) -> MolecularCurieResult: ...

class GiaoEcdLine(TypedDict):
    omega: float
    omega_ev: float
    oscillator_strength: float
    electric_dipole: list[float]
    magnetic_vertex: list[float]
    rotatory_length_giao: float
    rotatory_length_giao_cgs: float
    rotatory_derivative: float

class GiaoEcdSpectrum(TypedDict):
    reference: str
    phase_model: str
    states: list[GiaoEcdLine]
    excitation_space_dim: int
    converged: bool
    max_residual: float
    warnings: list[str]

def td_ecd_giao(
    numbers: _Numbers,
    positions: _Positions,
    n_states: int = ...,
    method: str | None = ...,
    charge: int = ...,
    uhf: int = ...,
    params: str | None = ...,
    scf_max_cycles: int | None = ...,
    scf_energy_tol: float | None = ...,
    scf_density_tol: float | None = ...,
    scf_residual_tol: float | None = ...,
    mixer: str | None = ...,
    etemp: float | None = ...,
    solvent: str | None = ...,
    solvent_params: str | None = ...,
    tolerance: float = ...,
    efield: Sequence[float] | None = ...,
    unrestricted: bool = ...,
    phase_model: Literal["pair-midpoint", "full-operator"] = ...,
    cell: _Positions | None = ...,
    kpoints: Sequence[int] | None = ...,
    cpcmx: str | None = ...,
    cpcmx_mode: str | None = ...,
    nn_model: str | None = ...,
    keep_degenerate_state: bool = ...,
    saddle_check: str | None = None,
    descend_saddle: bool = False,
) -> GiaoEcdSpectrum: ...
def g_tensor(
    numbers: _Numbers,
    positions: _Positions,
    charge: int = ...,
    uhf: int = ...,
    params: str | None = ...,
    zeta: Mapping[tuple[int, int], float] | None = ...,
    provenance: str | None = ...,
    model: str | None = ...,
    tmag: bool = ...,
    scf_max_cycles: int | None = ...,
    scf_energy_tol: float | None = ...,
    scf_density_tol: float | None = ...,
    scf_residual_tol: float | None = ...,
    mixer: str | None = ...,
    etemp: float | None = ...,
    solvent: str | None = ...,
    solvent_params: str | None = ...,
    cpcmx: str | None = ...,
    cpcmx_mode: str | None = ...,
    keep_degenerate_state: bool = ...,
    saddle_check: str | None = None,
    descend_saddle: bool = False,
) -> GTensorResult: ...
def magnetoelectric(
    numbers: _Numbers,
    positions: _Positions,
    charge: int = ...,
    uhf: int = ...,
    params: str | None = ...,
    zeta: Mapping[tuple[int, int], float] | None = ...,
    provenance: str | None = ...,
    model: str | None = ...,
    tmag: bool = ...,
    scf_max_cycles: int | None = ...,
    scf_energy_tol: float | None = ...,
    scf_density_tol: float | None = ...,
    scf_residual_tol: float | None = ...,
    mixer: str | None = ...,
    etemp: float | None = ...,
    solvent: str | None = ...,
    solvent_params: str | None = ...,
    cpcmx: str | None = ...,
    cpcmx_mode: str | None = ...,
    nn_model: str | None = ...,
    keep_degenerate_state: bool = ...,
    saddle_check: str | None = None,
    descend_saddle: bool = False,
) -> MagnetoelectricResult: ...
def optical_activity(
    numbers: _Numbers,
    positions: _Positions,
    omegas: Sequence[float],
    origin: Sequence[float] | None = ...,
    near_resonance_window: float = ...,
    charge: int = ...,
    uhf: int = ...,
    params: str | None = ...,
    scf_max_cycles: int | None = ...,
    scf_energy_tol: float | None = ...,
    scf_density_tol: float | None = ...,
    scf_residual_tol: float | None = ...,
    mixer: str | None = ...,
    etemp: float | None = ...,
    solvent: str | None = ...,
    solvent_params: str | None = ...,
    cpcmx: str | None = ...,
    cpcmx_mode: str | None = ...,
    nn_model: str | None = ...,
    keep_degenerate_state: bool = ...,
    saddle_check: str | None = None,
    descend_saddle: bool = False,
) -> list[OpticalActivityResult]: ...
def roa(
    numbers: _Numbers,
    positions: _Positions,
    omega: float,
    origin: Sequence[float] | None = ...,
    near_resonance_window: float = ...,
    charge: int = ...,
    uhf: int = ...,
    params: str | None = ...,
    scf_max_cycles: int | None = ...,
    scf_energy_tol: float | None = ...,
    scf_density_tol: float | None = ...,
    scf_residual_tol: float | None = ...,
    mixer: str | None = ...,
    etemp: float | None = ...,
    solvent: str | None = ...,
    solvent_params: str | None = ...,
    cpcmx: str | None = ...,
    cpcmx_mode: str | None = ...,
    keep_degenerate_state: bool = ...,
    saddle_check: str | None = None,
    descend_saddle: bool = False,
) -> RoaResult: ...
def magneto_optical(
    numbers: _Numbers,
    positions: _Positions,
    omegas: Sequence[float],
    near_resonance_window: float = ...,
    charge: int = ...,
    uhf: int = ...,
    params: str | None = ...,
    zeta: Mapping[tuple[int, int], float] | None = ...,
    provenance: str | None = ...,
    model: str | None = ...,
    scf_max_cycles: int | None = ...,
    scf_energy_tol: float | None = ...,
    scf_density_tol: float | None = ...,
    scf_residual_tol: float | None = ...,
    mixer: str | None = ...,
    etemp: float | None = ...,
    solvent: str | None = ...,
    solvent_params: str | None = ...,
    cpcmx: str | None = ...,
    cpcmx_mode: str | None = ...,
    keep_degenerate_state: bool = ...,
    saddle_check: str | None = None,
    descend_saddle: bool = False,
) -> list[MagnetoOpticalResult]: ...
def spinor_dynamic_polarizability(
    numbers: _Numbers,
    positions: _Positions,
    omegas: Sequence[float],
    near_resonance_window: float = ...,
    charge: int = ...,
    uhf: int = ...,
    params: str | None = ...,
    zeta: Mapping[tuple[int, int], float] | None = ...,
    provenance: str | None = ...,
    model: str | None = ...,
    scf_max_cycles: int | None = ...,
    scf_energy_tol: float | None = ...,
    scf_density_tol: float | None = ...,
    scf_residual_tol: float | None = ...,
    mixer: str | None = ...,
    etemp: float | None = ...,
    solvent: str | None = ...,
    solvent_params: str | None = ...,
    spinor_scf_max_cycles: int | None = ...,
    response_max_iterations: int | None = ...,
    response_tolerance: float | None = ...,
    cpcmx: str | None = ...,
    cpcmx_mode: str | None = ...,
    keep_degenerate_state: bool = ...,
    saddle_check: str | None = None,
    descend_saddle: bool = False,
) -> list[SpinorPolarizabilityResult]: ...

class BrokenSymmetryDeterminant(TypedDict, total=False):
    multiplicity: int
    energy: float
    spin_squared: float
    site_spin: list[float]

class BrokenSymmetryExchangeResult(TypedDict, total=False):
    j_yamaguchi: float
    j_yamaguchi_cm: float
    j_noodleman: float
    j_noodleman_cm: float
    j_bencini: float
    j_bencini_cm: float
    convention: str
    site_a: list[int]
    site_b: list[int]
    unpaired: list[int]
    unpaired_source: str
    flipped_site: str
    localized: bool
    high_spin: BrokenSymmetryDeterminant
    broken_symmetry: BrokenSymmetryDeterminant
    messages: list[str]
    warnings: list[str]

def broken_symmetry_exchange(
    numbers: _Numbers,
    positions: _Positions,
    site_a: Sequence[int],
    site_b: Sequence[int],
    uhf: int,
    unpaired: tuple[int, int] | None = ...,
    charge: int = ...,
    params: str | None = ...,
    scf_max_cycles: int | None = ...,
    scf_energy_tol: float | None = ...,
    scf_density_tol: float | None = ...,
    scf_residual_tol: float | None = ...,
    mixer: str | None = ...,
    etemp: float | None = ...,
    solvent: str | None = ...,
    solvent_params: str | None = ...,
    cpcmx: str | None = ...,
    cpcmx_mode: str | None = ...,
    keep_degenerate_state: bool = ...,
    saddle_check: str | None = None,
    descend_saddle: bool = False,
) -> BrokenSymmetryExchangeResult: ...
def spin_orbit(
    numbers: _Numbers,
    positions: _Positions,
    charge: int = ...,
    uhf: int = ...,
    params: str | None = ...,
    zeta: Mapping[tuple[int, int], float] | None = ...,
    provenance: str | None = ...,
    model: str | None = ...,
    efield: Sequence[float] | None = ...,
    scf_max_cycles: int | None = ...,
    scf_energy_tol: float | None = ...,
    scf_density_tol: float | None = ...,
    scf_residual_tol: float | None = ...,
    mixer: str | None = ...,
    etemp: float | None = ...,
    solvent: str | None = ...,
    solvent_params: str | None = ...,
    cpcmx: str | None = ...,
    cpcmx_mode: str | None = ...,
    keep_degenerate_state: bool = ...,
    saddle_check: str | None = None,
    descend_saddle: bool = False,
) -> SpinOrbitResult: ...
def spin_spiral(
    numbers: _Numbers,
    positions: _Positions,
    cell: _Positions,
    q_fractional: Sequence[float],
    factors: Sequence[int],
    charge: int = ...,
    uhf: int = ...,
    params: str | None = ...,
    cone_angle: float = ...,
    projected: bool = ...,
    scf_max_cycles: int | None = ...,
    scf_energy_tol: float | None = ...,
    scf_density_tol: float | None = ...,
    scf_residual_tol: float | None = ...,
    mixer: str | None = ...,
    etemp: float | None = ...,
) -> SpinSpiralResult: ...
def dmi(
    numbers: _Numbers,
    positions: _Positions,
    cell: _Positions,
    q_fractional: Sequence[float],
    factors: Sequence[int],
    charge: int = ...,
    uhf: int = ...,
    params: str | None = ...,
    cone_angle: float = ...,
    zeta: Mapping[tuple[int, int], float] | None = ...,
    provenance: str | None = ...,
    model: str | None = ...,
    scf_max_cycles: int | None = ...,
    scf_energy_tol: float | None = ...,
    scf_density_tol: float | None = ...,
    scf_residual_tol: float | None = ...,
    mixer: str | None = ...,
    etemp: float | None = ...,
) -> DmiResult: ...
def magnetic_anisotropy(
    numbers: _Numbers,
    positions: _Positions,
    axes: Sequence[Sequence[float]],
    charge: int = ...,
    uhf: int = ...,
    params: str | None = ...,
    zeta: Mapping[tuple[int, int], float] | None = ...,
    provenance: str | None = ...,
    model: str | None = ...,
    efield: Sequence[float] | None = ...,
    scf_max_cycles: int | None = ...,
    scf_energy_tol: float | None = ...,
    scf_density_tol: float | None = ...,
    scf_residual_tol: float | None = ...,
    mixer: str | None = ...,
    etemp: float | None = ...,
    solvent: str | None = ...,
    solvent_params: str | None = ...,
    cpcmx: str | None = ...,
    cpcmx_mode: str | None = ...,
    keep_degenerate_state: bool = ...,
    saddle_check: str | None = None,
    descend_saddle: bool = False,
) -> MagneticAnisotropyResult: ...
def magnon(
    numbers: _Numbers,
    positions: _Positions,
    charge: int = ...,
    uhf: int = ...,
    params: str | None = ...,
    efield: Sequence[float] | None = ...,
    scf_max_cycles: int | None = ...,
    scf_energy_tol: float | None = ...,
    scf_density_tol: float | None = ...,
    scf_residual_tol: float | None = ...,
    mixer: str | None = ...,
    etemp: float | None = ...,
    solvent: str | None = ...,
    solvent_params: str | None = ...,
    zeeman_gap: float = ...,
    polish_max_cycles: int | None = ...,
    response_max_iterations: int | None = ...,
    cpcmx: str | None = ...,
    cpcmx_mode: str | None = ...,
    keep_degenerate_state: bool = ...,
    saddle_check: str | None = None,
    descend_saddle: bool = False,
) -> MagnonResult: ...
def stability(
    numbers: _Numbers,
    positions: _Positions,
    charge: int = ...,
    uhf: int = ...,
    params: str | None = ...,
    efield: Sequence[float] | None = ...,
    cell: _Positions | None = ...,
    scf_max_cycles: int | None = ...,
    scf_energy_tol: float | None = ...,
    scf_density_tol: float | None = ...,
    scf_residual_tol: float | None = ...,
    mixer: str | None = ...,
    etemp: float | None = ...,
    solvent: str | None = ...,
    solvent_params: str | None = ...,
    follow_unstable: bool = ...,
    max_descents: int | None = ...,
    step_angle: float | None = ...,
    tolerance: float | None = ...,
    kpoints: Sequence[int] | None = ...,
    follow_external: bool = ...,
    cpcmx: str | None = ...,
    cpcmx_mode: str | None = ...,
    nn_model: str | None = ...,
    keep_degenerate_state: bool = ...,
    saddle_check: str | None = None,
    descend_saddle: bool = False,
) -> StabilityResult: ...
def bands(
    numbers: _Numbers,
    positions: _Positions,
    cell: _Positions,
    path: str,
    kpoints: Sequence[int] = ...,
    points_per_segment: int | None = ...,
    save: str | None = ...,
    charge: int = ...,
    uhf: int = ...,
    params: str | None = ...,
    scf_max_cycles: int | None = ...,
    scf_energy_tol: float | None = ...,
    scf_density_tol: float | None = ...,
    scf_residual_tol: float | None = ...,
    mixer: str | None = ...,
    etemp: float | None = ...,
) -> BandsResult: ...
def dos(
    numbers: _Numbers,
    positions: _Positions,
    cell: _Positions,
    kpoints: Sequence[int] = ...,
    broadening_ev: float = ...,
    points: int = ...,
    save: str | None = ...,
    charge: int = ...,
    uhf: int = ...,
    params: str | None = ...,
    scf_max_cycles: int | None = ...,
    scf_energy_tol: float | None = ...,
    scf_density_tol: float | None = ...,
    scf_residual_tol: float | None = ...,
    mixer: str | None = ...,
    etemp: float | None = ...,
) -> DosResult: ...
def write_molden(
    numbers: _Numbers,
    positions: _Positions,
    path: str,
    charge: int = ...,
    uhf: int = ...,
    params: str | None = ...,
    efield: Sequence[float] | None = ...,
    scf_max_cycles: int | None = ...,
    scf_energy_tol: float | None = ...,
    scf_density_tol: float | None = ...,
    scf_residual_tol: float | None = ...,
    mixer: str | None = ...,
    etemp: float | None = ...,
    solvent: str | None = ...,
    solvent_params: str | None = ...,
    cpcmx: str | None = ...,
    cpcmx_mode: str | None = ...,
    keep_degenerate_state: bool = ...,
    saddle_check: str | None = None,
    descend_saddle: bool = False,
) -> str: ...
def response_derivatives(
    numbers: _Numbers,
    positions: _Positions,
    charge: int = ...,
    uhf: int = ...,
    params: str | None = ...,
    save_prefix: str | None = ...,
    nn_model: str | None = ...,
    efield: Sequence[float] | None = ...,
    scf_max_cycles: int | None = ...,
    scf_energy_tol: float | None = ...,
    scf_density_tol: float | None = ...,
    scf_residual_tol: float | None = ...,
    mixer: str | None = ...,
    etemp: float | None = ...,
    solvent: str | None = ...,
    solvent_params: str | None = ...,
    cpcmx: str | None = ...,
    cpcmx_mode: str | None = ...,
    keep_degenerate_state: bool = ...,
    saddle_check: str | None = None,
    descend_saddle: bool = False,
) -> ResponseDerivativesResult: ...
def divide_conquer(
    numbers: _Numbers,
    positions: _Positions,
    charge: int = ...,
    uhf: int = ...,
    params: str | None = ...,
    preset: str | None = ...,
    central_angstrom: float | None = ...,
    buffer_angstrom: float | None = ...,
    smooth: str | None = ...,
    efield: Sequence[float] | None = ...,
    scf_max_cycles: int | None = ...,
    scf_energy_tol: float | None = ...,
    scf_density_tol: float | None = ...,
    scf_residual_tol: float | None = ...,
    mixer: str | None = ...,
    etemp: float | None = ...,
    solvent: str | None = ...,
    solvent_params: str | None = ...,
    cpcmx: str | None = ...,
    cpcmx_mode: str | None = ...,
    keep_degenerate_state: bool = ...,
    saddle_check: str | None = None,
    descend_saddle: bool = False,
) -> DivideConquerResult: ...
def piezoelectric_tensor(
    numbers: _Numbers,
    positions: _Positions,
    cell: _Positions,
    replication: Sequence[int] = ...,
    strain_step: float = ...,
    relax_ions: bool = ...,
    strain_charge: bool = ...,
    columns: Sequence[bool] | None = ...,
    charge: int = ...,
    uhf: int = ...,
    params: str | None = ...,
    scf_max_cycles: int | None = ...,
    scf_energy_tol: float | None = ...,
    scf_density_tol: float | None = ...,
    scf_residual_tol: float | None = ...,
    mixer: str | None = ...,
    etemp: float | None = ...,
    nn_model: str | None = ...,
) -> PiezoelectricTensorResult: ...
def spin_susceptibility(
    numbers: _Numbers,
    positions: _Positions,
    charge: int = ...,
    uhf: int = ...,
    params: str | None = ...,
    efield: Sequence[float] | None = ...,
    scf_max_cycles: int | None = ...,
    scf_energy_tol: float | None = ...,
    scf_density_tol: float | None = ...,
    scf_residual_tol: float | None = ...,
    mixer: str | None = ...,
    etemp: float | None = ...,
    solvent: str | None = ...,
    solvent_params: str | None = ...,
    response_max_iterations: int | None = ...,
    response_tolerance: float | None = ...,
    response_accept_residual: float | None = ...,
    response_divergence_factor: float | None = ...,
    response_min_denominator: float | None = ...,
    response_preconditioner_floor: float | None = ...,
    cpcmx: str | None = ...,
    cpcmx_mode: str | None = ...,
    nn_model: str | None = ...,
    keep_degenerate_state: bool = ...,
    saddle_check: str | None = None,
    descend_saddle: bool = False,
) -> SpinSusceptibilityResult: ...
def pauli_susceptibility(
    numbers: _Numbers,
    positions: _Positions,
    charge: int = ...,
    uhf: int = ...,
    params: str | None = ...,
    efield: Sequence[float] | None = ...,
    scf_max_cycles: int | None = ...,
    scf_energy_tol: float | None = ...,
    scf_density_tol: float | None = ...,
    scf_residual_tol: float | None = ...,
    mixer: str | None = ...,
    etemp: float | None = ...,
    solvent: str | None = ...,
    solvent_params: str | None = ...,
    response_max_iterations: int | None = ...,
    response_tolerance: float | None = ...,
    response_accept_residual: float | None = ...,
    response_divergence_factor: float | None = ...,
    response_min_denominator: float | None = ...,
    response_preconditioner_floor: float | None = ...,
    cpcmx: str | None = ...,
    cpcmx_mode: str | None = ...,
    nn_model: str | None = ...,
    keep_degenerate_state: bool = ...,
    saddle_check: str | None = None,
    descend_saddle: bool = False,
) -> PauliSusceptibilityResult: ...
def fermi_contact_couplings(
    numbers: _Numbers,
    positions: _Positions,
    charge: int = ...,
    uhf: int = ...,
    params: str | None = ...,
    efield: Sequence[float] | None = ...,
    scf_max_cycles: int | None = ...,
    scf_energy_tol: float | None = ...,
    scf_density_tol: float | None = ...,
    scf_residual_tol: float | None = ...,
    mixer: str | None = ...,
    etemp: float | None = ...,
    solvent: str | None = ...,
    solvent_params: str | None = ...,
    response_max_iterations: int | None = ...,
    response_tolerance: float | None = ...,
    response_accept_residual: float | None = ...,
    response_divergence_factor: float | None = ...,
    response_min_denominator: float | None = ...,
    response_preconditioner_floor: float | None = ...,
    cpcmx: str | None = ...,
    cpcmx_mode: str | None = ...,
    nn_model: str | None = ...,
    keep_degenerate_state: bool = ...,
    saddle_check: str | None = None,
    descend_saddle: bool = False,
) -> FermiContactCouplingsResult: ...
def spin_spin_couplings(
    numbers: _Numbers,
    positions: _Positions,
    charge: int = ...,
    uhf: int = ...,
    params: str | None = ...,
    efield: Sequence[float] | None = ...,
    scf_max_cycles: int | None = ...,
    scf_energy_tol: float | None = ...,
    scf_density_tol: float | None = ...,
    scf_residual_tol: float | None = ...,
    mixer: str | None = ...,
    etemp: float | None = ...,
    solvent: str | None = ...,
    solvent_params: str | None = ...,
    response_max_iterations: int | None = ...,
    response_tolerance: float | None = ...,
    response_accept_residual: float | None = ...,
    response_divergence_factor: float | None = ...,
    response_min_denominator: float | None = ...,
    response_preconditioner_floor: float | None = ...,
    cpcmx: str | None = ...,
    cpcmx_mode: str | None = ...,
    nn_model: str | None = ...,
    keep_degenerate_state: bool = ...,
    saddle_check: str | None = None,
    descend_saddle: bool = False,
) -> SpinSpinCouplingsResult: ...
def nmr_shieldings(
    numbers: _Numbers,
    positions: _Positions,
    charge: int = ...,
    uhf: int = ...,
    params: str | None = ...,
    tmag: bool = ...,
    scf_max_cycles: int | None = ...,
    scf_energy_tol: float | None = ...,
    scf_density_tol: float | None = ...,
    scf_residual_tol: float | None = ...,
    mixer: str | None = ...,
    etemp: float | None = ...,
    solvent: str | None = ...,
    solvent_params: str | None = ...,
    response_max_iterations: int | None = ...,
    response_tolerance: float | None = ...,
    response_accept_residual: float | None = ...,
    response_divergence_factor: float | None = ...,
    response_min_denominator: float | None = ...,
    response_preconditioner_floor: float | None = ...,
    cell: _Positions | None = ...,
    kpoints: Sequence[int] | None = ...,
    cpcmx: str | None = ...,
    cpcmx_mode: str | None = ...,
    nn_model: str | None = ...,
    keep_degenerate_state: bool = ...,
    saddle_check: str | None = None,
    descend_saddle: bool = False,
) -> NmrShieldingsResult: ...
def dynamic_polarizability(
    numbers: _Numbers,
    positions: _Positions,
    omegas: Sequence[float],
    near_resonance_window: float = ...,
    charge: int = ...,
    uhf: int = ...,
    params: str | None = ...,
    efield: Sequence[float] | None = ...,
    scf_max_cycles: int | None = ...,
    scf_energy_tol: float | None = ...,
    scf_density_tol: float | None = ...,
    scf_residual_tol: float | None = ...,
    mixer: str | None = ...,
    etemp: float | None = ...,
    solvent: str | None = ...,
    solvent_params: str | None = ...,
    response_max_iterations: int | None = ...,
    response_tolerance: float | None = ...,
    response_accept_residual: float | None = ...,
    response_divergence_factor: float | None = ...,
    response_min_denominator: float | None = ...,
    response_preconditioner_floor: float | None = ...,
    damping: float | None = ...,
    cpcmx: str | None = ...,
    cpcmx_mode: str | None = ...,
    time_odd_exchange: bool = ...,
    nn_model: str | None = ...,
    keep_degenerate_state: bool = ...,
    saddle_check: str | None = None,
    descend_saddle: bool = False,
) -> list[DynamicPolarizabilityEntry]: ...
def save_orbitals(
    numbers: _Numbers,
    positions: _Positions,
    path: str,
    charge: int = ...,
    uhf: int = ...,
    params: str | None = ...,
    efield: Sequence[float] | None = ...,
    scf_max_cycles: int | None = ...,
    scf_energy_tol: float | None = ...,
    scf_density_tol: float | None = ...,
    scf_residual_tol: float | None = ...,
    mixer: str | None = ...,
    etemp: float | None = ...,
    solvent: str | None = ...,
    solvent_params: str | None = ...,
    cpcmx: str | None = ...,
    cpcmx_mode: str | None = ...,
    nn_model: str | None = ...,
    keep_degenerate_state: bool = ...,
    saddle_check: str | None = None,
    descend_saddle: bool = False,
) -> str: ...

# surface wiring: periodic DC at Gamma, the DC stress, and the three
# MOLECULAR ANALYTIC response tensors. `analytic_cubic_force_constants` /
# `analytic_quartic_force_constants` are NOT the periodic
# `cubic_force_constants` / `quartic_force_constants` above -- different
# objects (periodic finite differences of the supercell Hessian against
# molecular 2n+1 / 2n+2 assemblies), hence the prefix.
def periodic_dc(
    numbers: _Numbers,
    positions: _Positions,
    cell: _Positions,
    charge: int = ...,
    uhf: int = ...,
    params: str | None = ...,
    preset: str | None = ...,
    central_angstrom: float | None = ...,
    buffer_angstrom: float | None = ...,
    smooth: str | None = ...,
    scf_max_cycles: int | None = ...,
    scf_energy_tol: float | None = ...,
    scf_density_tol: float | None = ...,
    scf_residual_tol: float | None = ...,
    mixer: str | None = ...,
    etemp: float | None = ...,
    kpoints: Sequence[int] | None = ...,
) -> PeriodicDcResult: ...
def dc_stress(
    numbers: _Numbers,
    positions: _Positions,
    cell: _Positions,
    strain_step: float = ...,
    charge: int = ...,
    uhf: int = ...,
    params: str | None = ...,
    preset: str | None = ...,
    central_angstrom: float | None = ...,
    buffer_angstrom: float | None = ...,
    smooth: str | None = ...,
    scf_max_cycles: int | None = ...,
    scf_energy_tol: float | None = ...,
    scf_density_tol: float | None = ...,
    scf_residual_tol: float | None = ...,
    mixer: str | None = ...,
    etemp: float | None = ...,
    kpoints: Sequence[int] | None = ...,
) -> DcStressResult: ...
def hyper_raman(
    numbers: _Numbers,
    positions: _Positions,
    coordinates: Sequence[int] | None = ...,
    charge: int = ...,
    uhf: int = ...,
    params: str | None = ...,
    efield: Sequence[float] | None = ...,
    response_max_iterations: int | None = ...,
    response_tolerance: float | None = ...,
    response_accept_residual: float | None = ...,
    response_divergence_factor: float | None = ...,
    response_min_denominator: float | None = ...,
    response_preconditioner_floor: float | None = ...,
    allow_unconverged: bool = ...,
    scf_max_cycles: int | None = ...,
    scf_energy_tol: float | None = ...,
    scf_density_tol: float | None = ...,
    scf_residual_tol: float | None = ...,
    mixer: str | None = ...,
    etemp: float | None = ...,
    nn_model: str | None = ...,
    keep_degenerate_state: bool = ...,
    saddle_check: str | None = None,
    descend_saddle: bool = False,
) -> HyperRamanResult: ...
def analytic_quartic_force_constants(
    numbers: _Numbers,
    positions: _Positions,
    quadruples: Sequence[Sequence[int]],
    patterns: Sequence[Sequence[Sequence[float]]] | None = ...,
    charge: int = ...,
    uhf: int = ...,
    params: str | None = ...,
    response_max_iterations: int | None = ...,
    response_tolerance: float | None = ...,
    response_accept_residual: float | None = ...,
    response_divergence_factor: float | None = ...,
    response_min_denominator: float | None = ...,
    response_preconditioner_floor: float | None = ...,
    allow_unconverged: bool = ...,
    scf_max_cycles: int | None = ...,
    scf_energy_tol: float | None = ...,
    scf_density_tol: float | None = ...,
    scf_residual_tol: float | None = ...,
    mixer: str | None = ...,
    etemp: float | None = ...,
    solvent: str | None = ...,
    solvent_params: str | None = ...,
    cpcmx: str | None = ...,
    cpcmx_mode: str | None = ...,
    nn_model: str | None = ...,
    keep_degenerate_state: bool = ...,
    saddle_check: str | None = None,
    descend_saddle: bool = False,
) -> AnalyticQuarticForceConstantsResult: ...
def analytic_mixed_derivatives(
    numbers: _Numbers,
    positions: _Positions,
    tuples: str,
    cell: _Positions | None = ...,
    patterns: Sequence[Sequence[Sequence[float]]] | None = ...,
    charge: int = ...,
    uhf: int = ...,
    params: str | None = ...,
    response_max_iterations: int | None = ...,
    response_tolerance: float | None = ...,
    response_accept_residual: float | None = ...,
    response_divergence_factor: float | None = ...,
    response_min_denominator: float | None = ...,
    response_preconditioner_floor: float | None = ...,
    allow_unconverged: bool = ...,
    scf_max_cycles: int | None = ...,
    scf_energy_tol: float | None = ...,
    scf_density_tol: float | None = ...,
    scf_residual_tol: float | None = ...,
    mixer: str | None = ...,
    etemp: float | None = ...,
    keep_degenerate_state: bool = ...,
    saddle_check: str | None = None,
    descend_saddle: bool = False,
) -> AnalyticMixedDerivativesResult: ...
def analytic_cubic_force_constants(
    numbers: _Numbers,
    positions: _Positions,
    charge: int = ...,
    uhf: int = ...,
    params: str | None = ...,
    permutation_samples: int = ...,
    response_max_iterations: int | None = ...,
    response_tolerance: float | None = ...,
    response_accept_residual: float | None = ...,
    response_divergence_factor: float | None = ...,
    response_min_denominator: float | None = ...,
    response_preconditioner_floor: float | None = ...,
    allow_unconverged: bool = ...,
    scf_max_cycles: int | None = ...,
    scf_energy_tol: float | None = ...,
    scf_density_tol: float | None = ...,
    scf_residual_tol: float | None = ...,
    mixer: str | None = ...,
    etemp: float | None = ...,
    solvent: str | None = ...,
    solvent_params: str | None = ...,
    cpcmx: str | None = ...,
    cpcmx_mode: str | None = ...,
    nn_model: str | None = ...,
    keep_degenerate_state: bool = ...,
    saddle_check: str | None = None,
    descend_saddle: bool = False,
) -> AnalyticCubicForceConstantsResult: ...
def analytic_quartic_force_constants_tensor(
    numbers: _Numbers,
    positions: _Positions,
    charge: int = ...,
    uhf: int = ...,
    params: str | None = ...,
    permutation_samples: int = ...,
    response_max_iterations: int | None = ...,
    response_tolerance: float | None = ...,
    response_accept_residual: float | None = ...,
    response_divergence_factor: float | None = ...,
    response_min_denominator: float | None = ...,
    response_preconditioner_floor: float | None = ...,
    allow_unconverged: bool = ...,
    scf_max_cycles: int | None = ...,
    scf_energy_tol: float | None = ...,
    scf_density_tol: float | None = ...,
    scf_residual_tol: float | None = ...,
    mixer: str | None = ...,
    etemp: float | None = ...,
    solvent: str | None = ...,
    solvent_params: str | None = ...,
    cpcmx: str | None = ...,
    cpcmx_mode: str | None = ...,
    nn_model: str | None = ...,
    keep_degenerate_state: bool = ...,
    saddle_check: str | None = None,
    descend_saddle: bool = False,
) -> AnalyticQuarticTensorResult: ...
def analytic_cubic_force_constants_along(
    numbers: _Numbers,
    positions: _Positions,
    patterns: Sequence[Sequence[Sequence[float]]],
    triples: Sequence[Sequence[int]],
    charge: int = ...,
    uhf: int = ...,
    params: str | None = ...,
    permutation_samples: int = ...,
    response_max_iterations: int | None = ...,
    response_tolerance: float | None = ...,
    response_accept_residual: float | None = ...,
    response_divergence_factor: float | None = ...,
    response_min_denominator: float | None = ...,
    response_preconditioner_floor: float | None = ...,
    allow_unconverged: bool = ...,
    scf_max_cycles: int | None = ...,
    scf_energy_tol: float | None = ...,
    scf_density_tol: float | None = ...,
    scf_residual_tol: float | None = ...,
    mixer: str | None = ...,
    etemp: float | None = ...,
    solvent: str | None = ...,
    solvent_params: str | None = ...,
    cpcmx: str | None = ...,
    cpcmx_mode: str | None = ...,
    nn_model: str | None = ...,
    keep_degenerate_state: bool = ...,
    saddle_check: str | None = None,
    descend_saddle: bool = False,
) -> AnalyticCubicForceConstantsAlongResult: ...
def anharmonic_intensities(
    numbers: _Numbers,
    positions: _Positions,
    charge: int = ...,
    uhf: int = ...,
    params: str | None = ...,
    raman: bool = ...,
    mechanical: bool = ...,
    electrical: bool = ...,
    third_dipole_derivative: bool = ...,
    overtones: bool = ...,
    combinations: bool = ...,
    mode_step: float = ...,
    richardson: bool = ...,
    minimum_frequency_cm: float | None = ...,
    route: str | None = ...,
    scf_max_cycles: int | None = ...,
    scf_energy_tol: float | None = ...,
    scf_density_tol: float | None = ...,
    scf_residual_tol: float | None = ...,
    mixer: str | None = ...,
    etemp: float | None = ...,
    solvent: str | None = ...,
    solvent_params: str | None = ...,
    cpcmx: str | None = ...,
    cpcmx_mode: str | None = ...,
    efield: Sequence[float] | None = ...,
    nn_model: str | None = ...,
    keep_degenerate_state: bool = ...,
    saddle_check: str | None = None,
    descend_saddle: bool = False,
) -> AnharmonicIntensitiesResult: ...
def optimize_excited_state(
    numbers: _Numbers,
    positions: _Positions,
    state: int = ...,
    charge: int = ...,
    uhf: int = ...,
    params: str | None = ...,
    n_states: int = ...,
    td_method: str | None = ...,
    td_triplet: bool = ...,
    td_tolerance: float | None = ...,
    tracking_threshold: float = ...,
    refuse_on_lost_tracking: bool = ...,
    ground_state_minimum: float | None = ...,
    max_iterations: int | None = ...,
    gradient_tolerance: float | None = ...,
    scf_max_cycles: int | None = ...,
    scf_energy_tol: float | None = ...,
    scf_density_tol: float | None = ...,
    scf_residual_tol: float | None = ...,
    mixer: str | None = ...,
    etemp: float | None = ...,
    solvent: str | None = ...,
    solvent_params: str | None = ...,
    efield: Sequence[float] | None = ...,
    cell: _Positions | None = ...,
    kpoints: Sequence[int] | None = ...,
    cpcmx: str | None = ...,
    cpcmx_mode: str | None = ...,
    keep_degenerate_state: bool = ...,
    saddle_check: str | None = None,
    descend_saddle: bool = False,
) -> ExcitedOptimizationResult: ...
def hall_conductivity(
    numbers: _Numbers,
    positions: _Positions,
    cell: _Positions,
    *,
    replication: Sequence[int],
    plane: Sequence[int],
    offset: float,
    mesh: Sequence[int],
    repeat_distance_bohr: float,
    spin: str | None = ...,
    charge: int = ...,
    uhf: int = ...,
    params: str | None = ...,
    scf_max_cycles: int | None = ...,
    scf_energy_tol: float | None = ...,
    scf_density_tol: float | None = ...,
    scf_residual_tol: float | None = ...,
    mixer: str | None = ...,
    etemp: float | None = ...,
) -> HallConductivityResult: ...

def vibronic_absorption(
    numbers: _Numbers,
    positions: _Positions,
    positions_excited: _Positions,
    origin_cm: float,
    *,
    state: int = ...,
    excited_state: int | None = ...,
    n_states: int = ...,
    td_method: str = ...,
    td_triplet: bool = ...,
    temperature_kelvin: float = ...,
    herzberg_teller: bool = ...,
    initial_quanta_per_mode: int = ...,
    initial_total_quanta: int = ...,
    final_quanta_per_mode: int = ...,
    final_total_quanta: int = ...,
    minimum_frequency_cm: float | None = ...,
    grid_cm: Sequence[float] | None = ...,
    broadening_cm: float = ...,
    charge: int = ...,
    uhf: int = ...,
    params: str | None = ...,
    scf_max_cycles: int | None = ...,
    scf_energy_tol: float | None = ...,
    scf_density_tol: float | None = ...,
    scf_residual_tol: float | None = ...,
    mixer: str | None = ...,
    etemp: float | None = ...,
    solvent: str | None = ...,
    solvent_params: str | None = ...,
    cpcmx: str | None = ...,
    cpcmx_mode: str | None = ...,
    keep_degenerate_state: bool = ...,
    saddle_check: str | None = None,
    descend_saddle: bool = False,
) -> VibronicAbsorptionResult: ...
def franck_condon(
    numbers: _Numbers,
    positions: _Positions,
    positions_excited: _Positions,
    state: int = ...,
    charge: int = ...,
    uhf: int = ...,
    params: str | None = ...,
    n_states: int = ...,
    td_method: str | None = ...,
    td_triplet: bool = ...,
    origin_cm: float = ...,
    max_quanta_per_mode: int = ...,
    max_total_quanta: int = ...,
    broadening_cm: float = ...,
    minimum_frequency_cm: float | None = ...,
    oscillator_strength: float = ...,
    scf_max_cycles: int | None = ...,
    scf_energy_tol: float | None = ...,
    scf_density_tol: float | None = ...,
    scf_residual_tol: float | None = ...,
    mixer: str | None = ...,
    etemp: float | None = ...,
    solvent: str | None = ...,
    solvent_params: str | None = ...,
    ground_response_max_iterations: int | None = ...,
    ground_response_tolerance: float | None = ...,
    ground_response_accept_residual: float | None = ...,
    ground_response_divergence_factor: float | None = ...,
    ground_response_min_denominator: float | None = ...,
    ground_response_preconditioner_floor: float | None = ...,
    efield: Sequence[float] | None = ...,
    cpcmx: str | None = ...,
    cpcmx_mode: str | None = ...,
    keep_degenerate_state: bool = ...,
    saddle_check: str | None = None,
    descend_saddle: bool = False,
) -> FranckCondonResult: ...
class IonicVirtualShell(TypedDict):
    angular_momentum: int
    center_bohr: list[float]
    exponents_bohr_minus2: list[float]
    coefficients: list[float]
    ao_offset: int

class IonicVirtualResult(TypedDict):
    model: str
    basis: list[IonicVirtualShell]
    original_ao_count: int
    frozen_core_orbitals: int
    discarded_metric_directions: int
    parent_energy_hartree: float
    ion_energy_hartree: float
    ionization_hartree: float
    ion_multiplicity: int
    attachment_spin: str
    core_electrons: list[int]
    parent_scf_cycles: int
    ion_scf_cycles: int
    parent_scf_residual: float
    ion_scf_residual: float
    orbital_energies_hartree: _Vector
    excitation_energies_hartree: _Vector
    coefficients: _Positions
    orthonormality_error: float
    core_overlap_error: float
    projected_residual_hartree: float
    converged: bool
    max_residual: float
    warnings: list[str]

def ionic_virtual_orbitals(
    numbers: _Numbers, positions: _Positions, *, charge: int = ..., uhf: int = ...,
    shells: int = ..., largest_exponent: float = ..., ratio: float = ..., max_l: int = ...,
    ion_multiplicity: int | None = ..., metric_cutoff: float = ..., memory_limit_mib: int | None = ..., params: str | None = ...,
    scf_max_cycles: int | None = ..., scf_energy_tol: float | None = ...,
    scf_density_tol: float | None = ..., scf_residual_tol: float | None = ...,
    mixer: str | None = ..., etemp: float | None = ...,
    keep_degenerate_state: bool = ...,
    saddle_check: str | None = None,
    descend_saddle: bool = False,
) -> IonicVirtualResult: ...

class IonicParentExcitations(TypedDict):
    excitation_energies_hartree: _Vector
    orbital_energies_hartree: _Vector
    ionization_hartree: float
    parent_overlap_error: float
    transition_dipoles_e_bohr: npt.NDArray[np.float64]
    oscillator_strengths: _Vector
    attachment_spin: str
    converged: bool
    max_residual: float
    warnings: list[str]

def ionic_parent_excitations(
    numbers: _Numbers, positions: _Positions, *, n_states: int = ..., charge: int = ..., uhf: int = ...,
    shells: int = ..., largest_exponent: float = ..., ratio: float = ..., max_l: int = ...,
    ion_multiplicity: int | None = ..., metric_cutoff: float = ..., memory_limit_mib: int | None = ..., params: str | None = ...,
    scf_max_cycles: int | None = ..., scf_energy_tol: float | None = ...,
    scf_density_tol: float | None = ..., scf_residual_tol: float | None = ...,
    mixer: str | None = ..., etemp: float | None = ...,
    keep_degenerate_state: bool = ...,
    saddle_check: str | None = None,
    descend_saddle: bool = False,
) -> IonicParentExcitations: ...

class IonicAttachmentExcitations(TypedDict):
    initial_energies_hartree: _Vector
    final_energies_hartree: _Vector
    energy_gaps_hartree: _Positions
    transition_dipoles_e_bohr: npt.NDArray[np.float64]
    oscillator_strengths: _Vector
    attachment_spin: str
    converged: bool
    max_residual: float
    warnings: list[str]

def ionic_attachment_excitations(
    numbers: _Numbers, positions: _Positions, *, n_states: int = ..., charge: int = ..., uhf: int = ...,
    shells: int = ..., largest_exponent: float = ..., ratio: float = ..., max_l: int = ...,
    ion_multiplicity: int | None = ..., metric_cutoff: float = ..., memory_limit_mib: int | None = ..., params: str | None = ...,
    scf_max_cycles: int | None = ..., scf_energy_tol: float | None = ...,
    scf_density_tol: float | None = ..., scf_residual_tol: float | None = ...,
    mixer: str | None = ..., etemp: float | None = ...,
    keep_degenerate_state: bool = ...,
    saddle_check: str | None = None,
    descend_saddle: bool = False,
) -> IonicAttachmentExcitations: ...

ExtendedStateCharacter = TypedDict(
    "ExtendedStateCharacter",
    {
        "spin_channel": str,
        "from": int,
        "to": int,
        "pair_weight": float,
        "diffuse_particle_weight": float,
    },
)

class IonicEnergyGradient(TypedDict):
    root: int
    parent_orthogonal: bool
    coordinates: list[int]
    orbital_energy_hartree: float
    final_energy_hartree: float
    excitation_energy_hartree: float
    parent_gradient_eh_per_bohr: _Vector
    ion_gradient_eh_per_bohr: _Vector
    attachment_gradient_eh_per_bohr: _Vector
    final_gradient_eh_per_bohr: _Vector
    excitation_gradient_eh_per_bohr: _Vector
    discarded_metric_directions: int
    metric_cutoff_margin: float
    provenance: str
    converged: bool
    max_residual: float
    warnings: list[str]

def ionic_energy_gradient(
    numbers: _Numbers, positions: _Positions, *, root: int = ...,
    parent_orthogonal: bool = ..., coordinates: Sequence[int] | None = ...,
    charge: int = ..., uhf: int = ..., shells: int = ..., largest_exponent: float = ...,
    ratio: float = ..., max_l: int = ..., ion_multiplicity: int | None = ...,
    metric_cutoff: float = ..., memory_limit_mib: int | None = ..., params: str | None = ...,
    scf_max_cycles: int | None = ..., scf_energy_tol: float | None = ...,
    scf_density_tol: float | None = ..., scf_residual_tol: float | None = ...,
    mixer: str | None = ..., etemp: float | None = ...,
    response_max_iterations: int | None = ..., response_tolerance: float | None = ...,
    keep_degenerate_state: bool = ...,
    saddle_check: str | None = None,
    descend_saddle: bool = False,
) -> IonicEnergyGradient: ...

class IonicEnergyHessian(TypedDict):
    root: int
    parent_orthogonal: bool
    coordinates: list[int]
    orbital_energy_hartree: float
    final_energy_hartree: float
    excitation_energy_hartree: float
    parent_hessian_eh_per_bohr2: npt.NDArray[np.float64]
    ion_hessian_eh_per_bohr2: npt.NDArray[np.float64]
    attachment_hessian_eh_per_bohr2: npt.NDArray[np.float64]
    final_hessian_eh_per_bohr2: npt.NDArray[np.float64]
    excitation_hessian_eh_per_bohr2: npt.NDArray[np.float64]
    antisymmetry_eh_per_bohr2: float
    excitation_acoustic_sum_residual_eh_per_bohr2: float | None
    provenance: str
    converged: bool
    max_residual: float
    warnings: list[str]

def ionic_energy_hessian(
    numbers: _Numbers, positions: _Positions, *, root: int = ...,
    parent_orthogonal: bool = ..., coordinates: Sequence[int] | None = ...,
    charge: int = ..., uhf: int = ..., shells: int = ..., largest_exponent: float = ...,
    ratio: float = ..., max_l: int = ..., ion_multiplicity: int | None = ...,
    metric_cutoff: float = ..., memory_limit_mib: int | None = ..., params: str | None = ...,
    scf_max_cycles: int | None = ..., scf_energy_tol: float | None = ...,
    scf_density_tol: float | None = ..., scf_residual_tol: float | None = ...,
    mixer: str | None = ..., etemp: float | None = ...,
    response_max_iterations: int | None = ..., response_tolerance: float | None = ...,
    keep_degenerate_state: bool = ...,
    saddle_check: str | None = None,
    descend_saddle: bool = False,
) -> IonicEnergyHessian: ...

class ExtendedExcitations(TypedDict):
    method: str
    parent_energy_hartree: float
    ground_energy_hartree: float
    ground_scf_cycles: int
    ground_scf_residual_hartree: float
    original_ao_count: int
    frozen_core_orbitals: int
    augmented_ao_count: int
    retained_active_orbitals: int
    excitation_space_size: int
    excitation_energies_hartree: _Vector
    transition_dipoles_e_bohr: npt.NDArray[np.float64]
    oscillator_strengths: _Vector
    state_characters: list[ExtendedStateCharacter]
    polarizability_frequencies_hartree: _Vector
    polarizabilities_au: npt.NDArray[np.float64]
    max_response_residual_hartree: float
    max_response_norm_error: float
    converged: bool
    max_residual: float
    warnings: list[str]

class ExtendedEnergyGradient(TypedDict):
    root: int | None
    method: str | None
    coordinates: list[int]
    parent_energy_hartree: float
    ground_energy_hartree: float
    excitation_energy_hartree: float | None
    total_energy_hartree: float | None
    parent_gradient_eh_per_bohr: _Vector
    correction_gradient_eh_per_bohr: _Vector
    ground_gradient_eh_per_bohr: _Vector
    excitation_gradient_eh_per_bohr: _Vector | None
    total_gradient_eh_per_bohr: _Vector | None
    ground_scf_residual_hartree: float
    response_relative_residual: float | None
    provenance: str
    converged: bool
    max_residual: float
    warnings: list[str]

def extended_energy_gradient(
    numbers: _Numbers, positions: _Positions, *, root: int | None = ...,
    method: str = ..., coordinates: Sequence[int] | None = ...,
    charge: int = ..., uhf: int = ..., shells: int = ..., largest_exponent: float = ...,
    ratio: float = ..., max_l: int = ..., metric_cutoff: float = ..., memory_limit_mib: int | None = ..., params: str | None = ...,
    scf_max_cycles: int | None = ..., scf_energy_tol: float | None = ...,
    scf_density_tol: float | None = ..., scf_residual_tol: float | None = ...,
    mixer: str | None = ..., etemp: float | None = ...,
    keep_degenerate_state: bool = ...,
    saddle_check: str | None = None,
    descend_saddle: bool = False,
) -> ExtendedEnergyGradient: ...

class ExtendedEnergyHessian(TypedDict):
    root: int | None
    method: str | None
    coordinates: list[int]
    parent_energy_hartree: float
    ground_energy_hartree: float
    excitation_energy_hartree: float | None
    total_energy_hartree: float | None
    parent_hessian_eh_per_bohr2: npt.NDArray[np.float64]
    correction_hessian_eh_per_bohr2: npt.NDArray[np.float64]
    ground_hessian_eh_per_bohr2: npt.NDArray[np.float64]
    excitation_hessian_eh_per_bohr2: npt.NDArray[np.float64] | None
    total_hessian_eh_per_bohr2: npt.NDArray[np.float64] | None
    antisymmetry_eh_per_bohr2: float
    ground_acoustic_sum_residual_eh_per_bohr2: float | None
    excitation_acoustic_sum_residual_eh_per_bohr2: float | None
    total_acoustic_sum_residual_eh_per_bohr2: float | None
    provenance: str
    converged: bool
    max_residual: float
    warnings: list[str]

def extended_energy_hessian(
    numbers: _Numbers, positions: _Positions, *, root: int | None = ...,
    method: str = ..., coordinates: Sequence[int] | None = ...,
    charge: int = ..., uhf: int = ..., shells: int = ..., largest_exponent: float = ...,
    ratio: float = ..., max_l: int = ..., metric_cutoff: float = ..., memory_limit_mib: int | None = ..., params: str | None = ...,
    scf_max_cycles: int | None = ..., scf_energy_tol: float | None = ...,
    scf_density_tol: float | None = ..., scf_residual_tol: float | None = ...,
    mixer: str | None = ..., etemp: float | None = ...,
    response_max_iterations: int | None = ..., response_tolerance: float | None = ...,
    keep_degenerate_state: bool = ...,
    saddle_check: str | None = None,
    descend_saddle: bool = False,
) -> ExtendedEnergyHessian: ...

def extended_excitations(
    numbers: _Numbers, positions: _Positions, *, n_states: int = ..., method: str = ...,
    charge: int = ..., uhf: int = ..., shells: int = ..., largest_exponent: float = ...,
    ratio: float = ..., max_l: int = ..., metric_cutoff: float = ..., memory_limit_mib: int | None = ..., params: str | None = ...,
    scf_max_cycles: int | None = ..., scf_energy_tol: float | None = ...,
    scf_density_tol: float | None = ..., scf_residual_tol: float | None = ...,
    mixer: str | None = ..., etemp: float | None = ...,
    frequencies_hartree: Sequence[float] | None = ...,
    keep_degenerate_state: bool = ...,
    saddle_check: str | None = None,
    descend_saddle: bool = False,
) -> ExtendedExcitations: ...

class IonicSpinOrbitLine(TypedDict):
    angular_momentum: int
    twice_total_angular_momentum: int
    multiplicity: int
    final_orbital_energy_hartree: float
    excitation_energy_hartree: float
    oscillator_strength: float
    line_strength_e2_bohr2: list[list[float]]

class IonicSpinOrbitExcitations(TypedDict):
    initial_orbital_energy_hartree: float
    initial_angular_momentum: int
    initial_twice_total_angular_momentum: int
    lines: list[IonicSpinOrbitLine]
    converged: bool
    max_residual: float
    warnings: list[str]

def ionic_spin_orbit_excitations(
    numbers: _Numbers, positions: _Positions, *, n_multiplets: int = ...,
    charge: int = ..., uhf: int = ..., shells: int = ..., largest_exponent: float = ...,
    ratio: float = ..., max_l: int = ..., metric_cutoff: float = ..., memory_limit_mib: int | None = ..., params: str | None = ...,
    scf_max_cycles: int | None = ..., scf_energy_tol: float | None = ...,
    scf_density_tol: float | None = ..., scf_residual_tol: float | None = ...,
    mixer: str | None = ..., etemp: float | None = ...,
    keep_degenerate_state: bool = ...,
    saddle_check: str | None = None,
    descend_saddle: bool = False,
) -> IonicSpinOrbitExcitations: ...

class IonicTwoComponentLevel(TypedDict):
    energy_hartree: float
    degeneracy: int
    dominant_scalar_root: int
    dominant_scalar_weight: float

class IonicTwoComponentLine(TypedDict):
    final_level: int
    excitation_energy_hartree: float
    oscillator_strength: float
    line_strength_e2_bohr2: list[list[float]]

class IonicTwoComponentExcitations(TypedDict):
    ionization_hartree: float
    scalar_orbital_energies_hartree: list[float]
    levels: list[IonicTwoComponentLevel]
    lines: list[IonicTwoComponentLine]
    spin_orbit_atoms: list[int]
    max_level_spread_hartree: float
    max_eigen_residual_hartree: float
    discarded_metric_directions: int
    converged: bool
    max_residual: float
    warnings: list[str]

def ionic_two_component_excitations(
    numbers: _Numbers, positions: _Positions, *, n_levels: int = ...,
    charge: int = ..., uhf: int = ..., shells: int = ..., largest_exponent: float = ...,
    ratio: float = ..., max_l: int = ..., metric_cutoff: float = ..., memory_limit_mib: int | None = ..., params: str | None = ...,
    scf_max_cycles: int | None = ..., scf_energy_tol: float | None = ...,
    scf_density_tol: float | None = ..., scf_residual_tol: float | None = ...,
    mixer: str | None = ..., etemp: float | None = ...,
    keep_degenerate_state: bool = ...,
    saddle_check: str | None = None,
    descend_saddle: bool = False,
) -> IonicTwoComponentExcitations: ...

class IonicMcdCurieLine(TypedDict):
    omega: float
    angular_momentum: int
    twice_total_angular_momentum: int
    degeneracy: int
    faraday_c: float
    population_slope: float

class IonicMcdCurieSpectrum(TypedDict):
    model: str
    temperature_kelvin: float
    kbt_hartree: float
    initial_orbital_energy_hartree: float
    initial_angular_momentum: int
    initial_twice_total_angular_momentum: int
    states: list[IonicMcdCurieLine]
    converged: bool
    max_residual: float
    warnings: list[str]

def ionic_mcd_curie(
    numbers: _Numbers, positions: _Positions, *, n_multiplets: int = ...,
    temperature_kelvin: float = ..., charge: int = ..., uhf: int = ..., shells: int = ...,
    largest_exponent: float = ..., ratio: float = ..., max_l: int = ...,
    metric_cutoff: float = ..., memory_limit_mib: int | None = ..., params: str | None = ..., scf_max_cycles: int | None = ...,
    scf_energy_tol: float | None = ..., scf_density_tol: float | None = ...,
    scf_residual_tol: float | None = ..., mixer: str | None = ..., etemp: float | None = ...,
    keep_degenerate_state: bool = ...,
    saddle_check: str | None = None,
    descend_saddle: bool = False,
) -> IonicMcdCurieSpectrum: ...

def nexafs(
    numbers: _Numbers,
    positions: _Positions,
    absorber: int | None = ...,
    element: int | None = ...,
    polarization: Sequence[float] | None = ...,
    energy_range: Sequence[float] | None = ...,
    width: float = ...,
    step: float = ...,
    replication: Sequence[int] = ...,
    cell: _Positions | None = ...,
    charge: int = ...,
    uhf: int = ...,
    params: str | None = ...,
    scf_max_cycles: int | None = ...,
    scf_energy_tol: float | None = ...,
    scf_density_tol: float | None = ...,
    scf_residual_tol: float | None = ...,
    mixer: str | None = ...,
    etemp: float | None = ...,
    solvent: str | None = ...,
    solvent_params: str | None = ...,
    cpcmx: str | None = ...,
    cpcmx_mode: str | None = ...,
    keep_degenerate_state: bool = ...,
    saddle_check: str | None = None,
    descend_saddle: bool = False,
) -> NexafsResult: ...
def exafs(
    numbers: _Numbers,
    positions: _Positions,
    absorber: int,
    s02: float,
    mean_free_path: float,
    scattering: str | None = ...,
    scattering_path: str | None = ...,
    sigma_squared: Sequence[float] | None = ...,
    cell: _Positions | None = ...,
    charge: int = ...,
    uhf: int = ...,
    params: str | None = ...,
    path_cutoff: float = ...,
    path_merge_tolerance: float = ...,
    k_min: float = ...,
    k_max: float = ...,
    k_step: float = ...,
    k_weight: int = ...,
    window_taper: float = ...,
    r_max: float = ...,
    r_step: float = ...,
    temperature: float = ...,
    minimum_frequency_cm: float = ...,
    scf_max_cycles: int | None = ...,
    scf_energy_tol: float | None = ...,
    scf_density_tol: float | None = ...,
    scf_residual_tol: float | None = ...,
    mixer: str | None = ...,
    etemp: float | None = ...,
    solvent: str | None = ...,
    solvent_params: str | None = ...,
    response_max_iterations: int | None = ...,
    response_tolerance: float | None = ...,
    response_accept_residual: float | None = ...,
    response_divergence_factor: float | None = ...,
    response_min_denominator: float | None = ...,
    response_preconditioner_floor: float | None = ...,
    qgrid: Sequence[int] | None = ...,
    cpcmx: str | None = ...,
    cpcmx_mode: str | None = ...,
    keep_degenerate_state: bool = ...,
    saddle_check: str | None = None,
    descend_saddle: bool = False,
) -> ExafsResult: ...
def xanes() -> None: ...
def analytic_quartic_force_constants_block(
    numbers: _Numbers,
    positions: _Positions,
    coordinates: Sequence[int],
    charge: int = ...,
    uhf: int = ...,
    params: str | None = ...,
    response_max_iterations: int | None = ...,
    response_tolerance: float | None = ...,
    response_accept_residual: float | None = ...,
    response_divergence_factor: float | None = ...,
    response_min_denominator: float | None = ...,
    response_preconditioner_floor: float | None = ...,
    allow_unconverged: bool = ...,
    scf_max_cycles: int | None = ...,
    scf_energy_tol: float | None = ...,
    scf_density_tol: float | None = ...,
    scf_residual_tol: float | None = ...,
    mixer: str | None = ...,
    etemp: float | None = ...,
    solvent: str | None = ...,
    solvent_params: str | None = ...,
    cpcmx: str | None = ...,
    cpcmx_mode: str | None = ...,
    nn_model: str | None = ...,
    keep_degenerate_state: bool = ...,
    saddle_check: str | None = None,
    descend_saddle: bool = False,
) -> AnalyticQuarticForceConstantsResult: ...
def analytic_cubic_force_constants_block(
    numbers: _Numbers,
    positions: _Positions,
    coordinates: Sequence[int],
    charge: int = ...,
    uhf: int = ...,
    params: str | None = ...,
    permutation_samples: int = ...,
    response_max_iterations: int | None = ...,
    response_tolerance: float | None = ...,
    response_accept_residual: float | None = ...,
    response_divergence_factor: float | None = ...,
    response_min_denominator: float | None = ...,
    response_preconditioner_floor: float | None = ...,
    allow_unconverged: bool = ...,
    scf_max_cycles: int | None = ...,
    scf_energy_tol: float | None = ...,
    scf_density_tol: float | None = ...,
    scf_residual_tol: float | None = ...,
    mixer: str | None = ...,
    etemp: float | None = ...,
    solvent: str | None = ...,
    solvent_params: str | None = ...,
    cpcmx: str | None = ...,
    cpcmx_mode: str | None = ...,
    nn_model: str | None = ...,
    keep_degenerate_state: bool = ...,
    saddle_check: str | None = None,
    descend_saddle: bool = False,
) -> AnalyticCubicForceConstantsAlongResult: ...

# Internal profiling hooks: (label, calls, inclusive seconds) per profiled scope;
# enable with RUST_GXTB_PROFILE=1 before import.
def _profile_snapshot() -> list[tuple[str, int, float]]: ...
def _profile_reset() -> None: ...

def gks(
    numbers: _Numbers,
    positions: _Positions,
    cell: _Positions | None = ...,
    *,
    pbc: Sequence[bool] | None = ...,
    kpoints: Sequence[int] | None = ...,
    order: int = ...,
    spin_rotations: Sequence[Sequence[float]] | None = ...,
    spin_weights: bool = ...,
    soc_zeta: Mapping[tuple[int, int], float] | None = ...,
    soc_provenance: str | None = ...,
    soc_model: str | None = ...,
    charge: int = ...,
    uhf: int = ...,
    params: str | None = ...,
    efield: Sequence[float] | None = ...,
    scf_max_cycles: int | None = ...,
    scf_energy_tol: float | None = ...,
    scf_density_tol: float | None = ...,
    scf_residual_tol: float | None = ...,
    mixer: str | None = ...,
    etemp: float | None = ...,
    solvent: str | None = ...,
    solvent_params: str | None = ...,
    stress: bool = ...,
    follow_instabilities: bool = ...,
    cpcmx: str | None = ...,
    cpcmx_mode: str | None = ...,
    masses: Sequence[float] | None = ...,
    keep_degenerate_state: bool = ...,
    saddle_check: str | None = None,
    descend_saddle: bool = False,
) -> GksResult: ...

def gks_orbital_magnetization(
    numbers: _Numbers,
    positions: _Positions,
    cell: _Positions,
    *,
    kpoints: Sequence[int] | None = ...,
    spin_rotations: Sequence[Sequence[float]] | None = ...,
    soc_zeta: Mapping[tuple[int, int], float] | None = ...,
    soc_provenance: str | None = ...,
    soc_model: str | None = ...,
    chemical_potential: float | None = ...,
    charge: int = ...,
    uhf: int = ...,
    params: str | None = ...,
    scf_max_cycles: int | None = ...,
    scf_energy_tol: float | None = ...,
    scf_density_tol: float | None = ...,
    scf_residual_tol: float | None = ...,
    mixer: str | None = ...,
    etemp: float | None = ...,
) -> GksOrbitalMagnetization: ...
