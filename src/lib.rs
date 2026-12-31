// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2025-2026 ss0832 and contributors.
// This file is part of gxtb-rs.
//
// This program is free software: you can redistribute it and/or modify it under
// the terms of the GNU General Public License as published by the Free Software
// Foundation, either version 3 of the License, or (at your option) any later
// version. See the LICENSE file distributed with this program.

//! # Development history and sources
//!
//! This crate implements Grimme's **g-xTB** general tight-binding method in
//! Rust. Development used published descriptions, public source references,
//! independent binary analysis and numerical comparisons. The documented
//! history includes observations of intermediate quantities and exchange
//! helper stages, as well as comparisons of final reference outputs.
//!
//! These records identify the information used and the scope of verification.
//! They do not establish a clean-room history or certify the absence of copied
//! program expression. See `docs/license-and-code-provenance-review.md` for the
//! evidence and limits of the 0.4.10 review.
//!
//! ## What the model and its numbers come from
//! - **Method specification**: the published g-xTB paper and its Supporting
//!   Information. SI equation numbers are cited inline at the terms they define
//!   (e.g. the first-order onsite switch `f^(1)` = SI Eq. 83b in
//!   [`formula::charge`], the AES atomic multipoles = SI Eq. 112b, the offsite
//!   first-order reference = SI Eq. 85/86).
//! - **Baseline parameters**: since 0.4.9, the 21 TSV files are regenerated
//!   from pinned axtb 0.2.0 and DFT-D4 4.3.1 sources, with xtb 6.8.0 as an
//!   additional comparison and six locally defined mathematical tables.
//!   `data/parameters/provenance.json` records all 151 arrays, their source
//!   hashes, transformations and storage padding. The import does not use the
//!   formerly extracted tables as generation inputs or fallbacks. Other
//!   embedded tables and solvation assets are outside this baseline import;
//!   the 0.4.10 review records additional source comparisons and remaining
//!   provenance questions.
//! - **Published source cross-check**: algorithm structure (SCF iterator, mixer,
//!   Fermi filling, diatomic-frame overlap transform, D4 model, Mulliken and
//!   exchange kernels) was compared against the published **tblite** and
//!   **dftd4** sources (LGPL-3.0-or-later). SI equation ↔ routine
//!   correspondences are noted in comments where they matter.
//! - **Reference observations**: source comments and tests record comparisons
//!   against `xtb --gxtb`, including GDB intermediate-value fixtures and
//!   exchange-helper staging. These numerical records document development and
//!   verification; numerical agreement alone does not determine code origin.
//!
//! ## Attribution and licenses
//! Distributed under GPL-3.0-or-later (see the `license` field in `Cargo.toml`).
//! The original g-xTB distribution identifies GPL-3.0. The axtb 0.2.0
//! parameter sources used for this import explicitly specify LGPL-3.0-or-later,
//! with the authors' permission recorded in axtb's retained NOTICE. The
//! reviewed xtb and dftd4 sources also specify LGPL-3.0-or-later. This parameter
//! permission does not relicense the project's entire development history.
//! `PARAMETER_NOTICES.md` records the table-specific scope, retained upstream
//! notices and the LGPLv3-or-later to GPLv3-or-later distribution route.
//! Attribution to g-xTB, axtb, tblite, dftd4, multicharge (Apache-2.0) and other
//! identified sources is retained; see `THIRD_PARTY_NOTICES.md` for Rust dependencies.

// The binding policy is `[lints.rust] unsafe_code = "forbid"` in Cargo.toml
// (every target, not overridable in source); this attribute restates it for
// readers of the crate root and is pinned by tests/unsafe_policy.rs.
#![forbid(unsafe_code)]
#![doc = include_str!("../README.md")]

/// The crate version, taken from the Cargo manifest at compile time.
///
/// Single source for `--version`, the Python `__version__`, and anything else
/// that reports a version: a hand-maintained copy would eventually disagree
/// with the package it shipped in.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

pub mod accel;
pub mod anharmonic;
pub mod calculator;
pub mod cli;
pub mod conceptual;
pub mod coordination;
pub mod dc;
pub mod dfpt;
pub mod diagnostics;
pub mod elastic;
pub mod error;
pub mod features;
pub mod formula;
pub mod gradient;
pub mod hessian;
pub(crate) mod index_maps;
pub mod integrals;
pub mod jet;
pub mod floquet;
pub mod magnetic;
pub mod matrix;
pub mod memory;
pub mod molecule;
pub mod multipole;
pub mod nn;
pub mod optimizer;
pub mod output;
pub mod param_fit;
pub mod parameters;
pub mod periodic;
pub mod phonon;
pub mod profiler;
#[cfg(feature = "python")]
mod python;
pub mod response;
pub mod scf;
pub mod simd;
pub mod solvation;
pub mod spin;
pub mod threads;
pub mod validation;
pub mod validation_cases;
pub mod vibrational;
pub mod vibronic;
pub mod xafs;
pub mod nexafs;
pub mod virtual_orbitals;

pub use calculator::{
    CalculationOptions, CalculationResult, ElectronicState, EnergyBreakdown, GxtbCalculator,
    OrbitalAnalysis, OrbitalSet, StreamedGradientReport, periodic_analytic_stress,
    periodic_numerical_forces, periodic_numerical_stress, periodic_stress, streamed_gradient,
    streamed_periodic_gradient,
};
pub use coordination::{
    CoordinationResult, coordination_numbers, cut_coordination_number, cut_coordination_result,
    d4_covariant_coordination_numbers, d4_erf_coordination_numbers,
    d4_erf_coordination_numbers_with_en_scaling, dcut_coordination_number_dcn,
    gxtb_erf_coordination_numbers,
};
pub use error::{GxtbError, Result};
pub use formula::dispersion_model::{
    D4SRevBundle, DispersionEnergyGradient, DispersionGradients, DispersionModel,
    DispersionScfContribution, DispersionSecondDerivatives, DispersionSpec,
    DispersionThirdDerivatives,
};
pub use gradient::{
    add_pair_radial_derivative, add_scaled_gradient, contract_matrix_derivatives,
    pair_radial_gradient,
};
pub use hessian::analytic::{
    AnalyticHessianOptions, ChargeResponseSystem, DensityResponseSystem, PairHessianTerm,
    add_pair_hessian, add_weighted_coordination_hessian, coordination_number_atom_hessian,
    pair_hessian_block, weighted_pair_hessian,
};
pub use hessian::dynamic_basis::{
    shell_coefficient_second_derivative_component, shell_coefficient_second_derivatives_full,
};
pub use hessian::energy_response::{
    add_descriptor_kernel_hessian, add_spin_polarization_hessian, hessian_energy_weighted_density,
};
pub use hessian::{
    HarmonicAnalysisReport, HarmonicModes, HessianMethod, HessianOptions, HessianReport,
    HessianResult, ProjectedHessian, RigidBodyProjection, RigidBodySubspace, RigidBodyTreatment,
    analytic_hessian, analytic_hessian_report, atomic_mass, harmonic_analysis,
    harmonic_analysis_report, harmonic_modes, mass_weighted_frequencies,
    mass_weighted_frequencies_with, numerical_hessian, numerical_hessian_report,
    project_rigid_body, rigid_body_subspace, translation_sum_rule_residual,
};
pub use integrals::{
    GeneratedAesMultipoleParameters, GeneratedChargeTraceFrame, GeneratedH0AnisotropyInput,
    GeneratedH0AnisotropyPairParameters, GeneratedSccPotential, GeneratedScfOptions,
    GeneratedScfState, build_aes_multipole_parameters, build_h0_anisotropy_pair_parameters,
    generate_qvszp_scf_state,
};
pub use molecule::{Atom, CoordinateUnit, Molecule};
pub use optimizer::{
    GeometryOptimizationResult, LbfgsIteration, LbfgsOptions, LbfgsResult,
    PeriodicOptimizationOptions, PeriodicOptimizationResult, PeriodicRelaxation, lbfgs_minimize,
    lbfgs_minimize_with_criterion, lbfgs_minimize_with_observer, optimize_molecule,
    optimize_molecule_with_observer, optimize_periodic_cell, optimize_periodic_cell_with_observer,
    optimize_periodic_fixed_cell, optimize_periodic_fixed_cell_with_observer,
    optimize_periodic_variable_cell, optimize_periodic_variable_cell_with_observer,
};
pub use param_fit::{
    FitCase, FitConfig, FitIteration, FitOptions, FitParameter, evaluate_loss,
    finite_difference_gradient, fitted_parameters_tsv, parse_fit_config, parse_param_override,
    run_fit,
};
pub use periodic::{Lattice, LatticeImage, lattice_translations_within};
pub use response::{
    ExcitedStateGradient, Hyperpolarizability, Polarizability, SpinChannel, TdMethod, TdOptions,
    TdResult, TdSpin, TdState, TdTransition, excitations, excitations_from_state,
    excited_state_gradient, static_hyperpolarizability, static_polarizability,
    static_polarizability_from_state,
};
pub use vibrational::{
    VibrationalAnalysis, VibrationalMode, VibrationalOptions, vibrational_analysis,
    vibrational_analysis_with_hessian, vibrational_analysis_with_hessian_treated,
};

pub use parameters::{
    AcpProjector, ExchangeGlobalParameters, G_XTB_MAX_SHELLS, GxtbParameterView, H0ShellParameters,
    ParameterArray, ParameterStore, QVSZP_MAX_PRIMITIVES, QvszpScaling,
};
pub use scf::{
    DiisMixer, EigenDecomposition, FixedShellPotential, GXTB_ELECTRONIC_KT, KT_PER_KELVIN,
    NoPotential, SccPackedState, ScfCycleInfo, ScfInput, ScfOptions, ScfPotential, ScfResult,
    UnrestrictedScfInput, UnrestrictedScfPotential, UnrestrictedScfResult,
    add_shell_population_potential_to_ao, add_shell_potential_to_ao, density_from_orbitals,
    density_from_orbitals_fermi, electronic_entropy, fermi_occupations,
    generalized_symmetric_eigen, mulliken_ao_populations, mulliken_atomic_charges,
    mulliken_shell_charges, mulliken_shell_populations, pack_scc_charge_multipole_state, run_scf,
    run_scf_with_potential, run_unrestricted_scf, run_unrestricted_scf_with_potential,
    scc_packed_state_len, scf_electronic_kt, spin_density_from_orbitals_fermi,
    total_magnet_to_updown_matrices, total_magnet_to_updown_values,
    unpack_scc_charge_multipole_state, updown_to_total_magnet_matrices,
    updown_to_total_magnet_values,
};
pub use validation::{
    StructureOptimizationCaseResult, StructureOptimizationSuiteOptions, max_gradient_component,
    max_gradient_norm, optimize_structure_case, run_structure_optimization_suite,
};
pub use validation_cases::{ValidationGeometryCase, structure_optimization_cases};
