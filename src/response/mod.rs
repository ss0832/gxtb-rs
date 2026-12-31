// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Linear-response properties on top of the converged g-xTB SCF: static
//! polarizability and TDA excited states now; full RPA (Casida), open-shell
//! TDA, and excited-state gradients as the module grows.
//!
//! # Design
//!
//! Everything here is the *adiabatic linear response of the g-xTB SCF
//! Hamiltonian itself* — no new excited-state parameters (the TD-DFTB
//! philosophy, arXiv:1603.02571 §III.A). The response kernel `K = dF/dP` is
//! the SAME machine-precision-validated CPSCF kernel the analytic Hessian
//! uses (`crate::hessian::cpscf`); this module adds
//!
//! - the perturbation/observable operators (field coupling, AO dipole and
//!   velocity matrices, [`dipole`]),
//! - the spin-adapted transition-density kernels (`kernel`),
//! - the response solvers: CPHF/UCPHF reuse for the static polarizability
//!   ([`polarizability`]) and a block [`davidson`] eigensolver for the
//!   excitation spectra ([`tda`]),
//! - and [`stability`](mod@stability) (design §17), which puts that same
//!   Davidson on the operator the CPSCF solver already applies — `D + K̃` —
//!   so the positive-definiteness the whole framework ASSUMES about the
//!   reference becomes a measured eigenvalue with its channel.
//!
//! Every sign/factor/normalization convention is executable: the registry
//! [`conventions`] (design §0.4, the `CONV-*` IDs, each pinned by a
//! doctest) is the single owner, and `THEORY.md` next to this file derives
//! them; tests assert against those definitions. The design response
//! framework adds [`solver_config`] (the single `ResponseSolverConfig`),
//! [`strain_frame`] (`StrainBasis`, `MixedDerivativeFrame`), [`scalar`]
//! (`ResponseScalar` over `f64`/`c64`) and [`perturbation`] (the
//! `Perturbation` trait and the `FrozenJet` contract).
//!
//! # Accuracy caveat
//!
//! g-xTB is parameterized for ground-state properties. These excitation
//! energies are its exact adiabatic linear response — internally validated to
//! machine precision — but NOT a spectroscopy-calibrated method (contrast
//! sTDA-xTB, which re-fits a dedicated response kernel). Treat absolute
//! excitation energies as qualitative.

pub mod apt;
pub mod assembly_2np1;
pub mod assembly_2np2;
pub mod axial_null;
pub mod orientation_rules;
pub mod pi_orientation;
pub mod soft_reference;
pub(crate) mod basis_charge_response;
pub mod conventions;
pub mod cubic_force;
pub mod davidson;
pub mod degenerate_shell;
pub mod saddle_reference;
pub(crate) mod mesh_reference;
pub mod derivatives;
pub mod diagnostic;
pub mod diffuse;
pub mod dipole;
pub mod dynamic_beta;
pub mod dynamic_hyperpolarizability;
pub(crate) mod dynamic_open_shell;
pub mod dynamic_polarizability;
pub(crate) mod excited_geometry;
pub mod excited_hessian;
pub mod excited_optimize;
pub(crate) mod fifth_kernel;
pub(crate) mod fourth_kernel;
pub mod generalized_stability;
pub mod geometry_density;
pub mod gradient;
pub mod herzberg_teller;
pub mod hyper_raman;
pub mod hyperpolarizability;
pub(crate) mod kernel;
pub(crate) mod kernel_geometry;
pub mod kernel_jet;
pub(crate) mod metric_davidson;
pub mod lanczos_spectrum;
pub mod mrsf;
pub mod observables;
pub mod orbital_response;
pub mod parallel_transport;
pub mod pauli;
pub mod perturbation;
pub mod polarizability;
pub mod quartic_force;
pub mod quartic_force_uhf;
pub mod slot_spec;
pub mod raman;
pub(crate) mod rpa;
pub mod scalar;
pub mod second_hyperpolarizability;
pub mod second_order;
pub mod solver;
pub mod solver_config;
pub mod solvent_smoothness;
pub mod spinor_polarizability;
pub mod stability;
pub mod strain_frame;
pub mod strain_frozen;
pub mod strain_response;
pub(crate) mod strain_response_uhf;
pub(crate) mod cubic_force_uhf_mixed;
pub mod taylor_fock;
pub mod taylor_nuclear;
pub mod taylor_response;
pub mod td_response;
// Compatibility paths; generalized DFPT implementations live under src/dfpt.
pub use crate::dfpt::{generalized, thermodynamic};
pub mod tda;
pub(crate) mod third_derivative;
pub(crate) mod time_odd_exchange;

use crate::calculator::GxtbCalculator;
use crate::error::{GxtbError, Result};
use crate::hessian::cpscf::{OccVirtResponsePropagator, refuse_smeared_reference};
use crate::integrals::{GeneratedScfOptions, GeneratedScfState};
use crate::matrix::Matrix;
use crate::molecule::Molecule;

pub use assembly_2np1::{
    AssemblyOptions, FrozenFirstOrder, SecondOrderPairObjects, SolveStatus, ThirdOrderFrozen,
    third_derivative, third_derivative_hf,
};
pub use assembly_2np2::{
    FourthOrderFrozen, UuBlock, VariationObjects, fourth_derivative, pairing_term,
};
pub use dynamic_hyperpolarizability::{
    DynamicGammaOptions, DynamicHyperpolarizability, GammaFrequencies, dynamic_gamma_from_state,
    dynamic_second_hyperpolarizability,
};
pub use dynamic_polarizability::{
    DynamicPolarizability, DynamicPolarizabilityOptions, RpaFieldSpectrum, dynamic_polarizability,
    dynamic_polarizability_with_options, rpa_field_spectrum,
};
pub use gradient::{ExcitedStateGradient, excited_state_gradient};
pub use hyperpolarizability::{
    BetaOptions, BetaRoute, DEFAULT_FIELD_STEP, Hyperpolarizability, analytic_beta_applies,
    analytic_hyperpolarizability, field_difference_hyperpolarizability, static_hyperpolarizability,
};
pub use lanczos_spectrum::{LanczosSpectrum, LanczosSpectrumOptions, lanczos_spectrum};
pub use observables::{HfIndexPolicy, ObservableSpec, PerturbationKind};
pub use parallel_transport::ParallelTransport;
pub use polarizability::{Polarizability, static_polarizability, static_polarizability_from_state};
pub use raman::{RamanDerivatives, RamanOptions, analytic_raman_tensor};
pub use second_hyperpolarizability::{
    GammaOptions, SecondHyperpolarizability, analytic_second_hyperpolarizability_applies,
    analytic_second_hyperpolarizability_scope, static_second_hyperpolarizability,
    static_second_hyperpolarizability_with_options,
};
pub use second_order::{
    FieldPairResponse, FieldSecondOrder, FirstOrderLeg, FrozenPair, SecondOrderFieldOptions,
    SecondOrderResponse, SecondOrderRhs, frozen_pair_objects, second_order_field_responses,
    second_order_field_responses_from_state, second_order_pair_response,
    second_order_pair_response_at_frequency,
};
pub use solver_config::ResponseSolverConfig;
pub use generalized_stability::{
    GeneralizedReference, follow_external_instability, rotated_spinor_density,
};
pub use stability::{
    DescentStep, StabilityAnalysis, StabilityChannel, StabilityExcitation, StabilityOptions,
    StabilityReport, StabilityVerdict, StabilizeOptions, StabilizeReport, stability,
    stability_channel, stability_from_state, stabilize,
};
pub use taylor_fock::{MultiIndexTable, TaylorFunctional, TaylorFunctionalValues};
pub use taylor_response::{
    TaylorFrozen, TaylorOrder, TaylorResponse, TaylorResponseOptions, taylor_response,
    taylor_response_from_state, taylor_response_with_frozen,
};

/// Hartree → electronvolt.
pub const HARTREE_TO_EV: f64 = 27.211386245988;
/// Sent with every excitation of [`TdOptions::include_antisym_exchange`].
pub const TIME_ODD_EXCHANGE_WARNING: &str = "WARNING [excitations] RESULT LIKELY WRONG: the \
    parameters of g-xTB were fitted without the exchange of the antisymmetric transition density \
    in excitations, and the energies and strengths with it have not been compared with reference \
    data";

/// `λ(nm) = NM_PER_HARTREE / ω(Eh)`.
pub const NM_PER_HARTREE: f64 = 45.56335252907;

/// Spin symmetry of the excitations from a closed-shell reference.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TdSpin {
    Singlet,
    Triplet,
}

/// Excited-state method level.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TdMethod {
    /// Tamm–Dancoff approximation (`A X = ωX`).
    Tda,
    /// Full RPA/Casida (Hermitian `Ω = Δ^½(A+B)Δ^½` form; THEORY.md §3).
    Rpa,
}

/// User-facing options for an excited-state calculation.
#[derive(Clone, Debug)]
pub struct TdOptions {
    /// Number of lowest excited states to converge.
    pub n_states: usize,
    /// Method level.
    pub method: TdMethod,
    /// Spin symmetry (closed-shell reference).
    pub spin: TdSpin,
    /// Davidson residual threshold.
    pub tolerance: f64,
    /// Davidson iteration cap.
    pub max_iterations: usize,
    /// Let the exchange act on the antisymmetric part of the transition
    /// density too, in the index order of the g-xTB exchange (THEORY.md §2):
    /// `A` then holds the whole electron–hole attraction and `A − B` is no
    /// longer diagonal. TDA and RPA, closed and open shell. The accuracy of
    /// the resulting energies has not been assessed, and each run warns that they
    /// are likely wrong. Default `false`, the
    /// TD-DFTB convention of zero antisymmetric exchange.
    pub include_antisym_exchange: bool,
}

impl Default for TdOptions {
    fn default() -> Self {
        Self {
            n_states: 5,
            method: TdMethod::Tda,
            spin: TdSpin::Singlet,
            tolerance: 1.0e-6,
            max_iterations: 100,
            include_antisym_exchange: false,
        }
    }
}

/// Internal engine controls derived from [`TdOptions`].
#[derive(Clone, Debug)]
pub(crate) struct TdaEngineOptions {
    pub n_states: usize,
    pub tolerance: f64,
    pub max_iterations: usize,
    pub max_subspace: usize,
    pub block_buffer: usize,
    pub include_antisym_exchange: bool,
}

impl TdaEngineOptions {
    fn from_options(options: &TdOptions) -> Self {
        Self {
            n_states: options.n_states,
            tolerance: options.tolerance,
            max_iterations: options.max_iterations,
            max_subspace: options.n_states.max(4).saturating_mul(8).max(48),
            block_buffer: 3,
            include_antisym_exchange: options.include_antisym_exchange,
        }
    }
}

/// Which spin manifold a single-orbital transition belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpinChannel {
    /// Closed-shell (restricted) reference — spatial orbitals.
    Restricted,
    Alpha,
    Beta,
}

/// One single-orbital contribution `i → a` to an excited state.
#[derive(Clone, Debug)]
pub struct TdTransition {
    /// Occupied MO index (0-based, energy-ordered within its spin channel;
    /// HOMO = `n_occupied − 1`).
    pub from: usize,
    /// Virtual MO index (0-based global; LUMO = `n_occupied`).
    pub to: usize,
    /// Amplitude `X_ai` (normalized `Σ X² = 1` over the full excitation space).
    pub amplitude: f64,
    /// Spin manifold of this transition.
    pub channel: SpinChannel,
}

/// One excited state.
#[derive(Clone, Debug)]
pub struct TdState {
    /// Vertical excitation energy (Eh).
    pub omega: f64,
    /// Length-gauge transition dipole `√2·Σ X_ai ⟨i|r|a⟩` (a.u.); zero for
    /// triplets (spin-forbidden).
    pub transition_dipole: [f64; 3],
    /// Length-gauge oscillator strength `f = ⅔ ω |μ|²`.
    pub oscillator_strength: f64,
    /// Velocity-gauge oscillator strength (diagnostic; agrees with the length
    /// gauge only in a complete basis).
    pub oscillator_strength_velocity: f64,
    /// Leading single-orbital transitions (|amplitude| ≥ 0.1, largest first).
    pub dominant: Vec<TdTransition>,
    /// Full amplitude vector in the THEORY.md §1 flat layout
    /// (`k = i_pos·n_virt + a_pos`; open shell: α block then β block) —
    /// consumed by downstream analyses. TDA: `X`. RPA: `X+Y`.
    pub amplitudes: Vec<f64>,
    /// The vector that contracts with anti-Hermitian operators, in the layout
    /// of [`Self::amplitudes`]. TDA: `X`. RPA: `X−Y = ω·(A−B)⁻¹·(X+Y)`, with
    /// `⟨X+Y|X−Y⟩ = 1`.
    pub velocity_amplitudes: Vec<f64>,
}

impl TdState {
    /// Excitation energy in eV.
    pub fn omega_ev(&self) -> f64 {
        self.omega * HARTREE_TO_EV
    }

    /// Excitation wavelength in nm.
    pub fn wavelength_nm(&self) -> f64 {
        NM_PER_HARTREE / self.omega
    }
}

/// The excited-state spectrum of one calculation.
#[derive(Clone, Debug)]
pub struct TdResult {
    pub method: TdMethod,
    /// Spin symmetry of the states. For OPEN-SHELL references this is the
    /// requested `Singlet` placeholder: UHF-TDA states conserve `M_s` but are
    /// not spin-adapted (they mix multiplicities).
    pub spin: TdSpin,
    /// `true` when the reference was unrestricted (UHF-TDA).
    pub unrestricted: bool,
    /// States sorted by energy, lowest first.
    pub states: Vec<TdState>,
    pub iterations: usize,
    pub max_residual: f64,
    /// Operator applications (one ≈ one Fock-kernel build) — the cost metric.
    pub matvec_count: usize,
    /// Occupied/virtual counts (α channel for open shell).
    pub n_occupied: usize,
    pub n_virtual: usize,
    /// β-channel counts (open shell only).
    pub n_occupied_beta: Option<usize>,
    pub n_virtual_beta: Option<usize>,
}

/// Run an SCF and compute TDA excited states (closed-shell reference).
/// Mirrors [`crate::hessian::analytic_hessian`].
pub fn excitations(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    scf_options: &GeneratedScfOptions,
    td: &TdOptions,
) -> Result<TdResult> {
    let mut options = crate::nn::path::fitted(scf_options, molecule)?;
    options.include_derivative_buffers = false;
    let mut generated = calculator.generate_scf_state(molecule, options.clone())?;
    excitations_from_state(&mut generated, &options, td)
}

/// TDA excited states from an already-converged state. Closed-shell
/// references produce spin-adapted singlets or triplets per `td.spin`;
/// open-shell (UHF) references produce `M_s`-conserving spin-orbital
/// excitations (`td.spin` must be `Singlet`, the placeholder).
pub fn excitations_from_state(
    generated: &mut GeneratedScfState,
    options: &GeneratedScfOptions,
    td: &TdOptions,
) -> Result<TdResult> {
    excitations_from_state_impl(generated, options, td, None)
}

/// Compute the AO transition densities while the Ritz vectors and their
/// actual orbital basis are together. Each root has one matrix per spin.
pub(super) fn excitations_with_ao_transitions(
    generated: &mut GeneratedScfState,
    options: &GeneratedScfOptions,
    td: &TdOptions,
) -> Result<(TdResult, Vec<Vec<Matrix>>)> {
    let mut transitions = Vec::new();
    let result = excitations_from_state_impl(generated, options, td, Some(&mut transitions))?;
    Ok((result, transitions))
}

fn excitations_from_state_impl(
    generated: &mut GeneratedScfState,
    options: &GeneratedScfOptions,
    td: &TdOptions,
    mut transitions: Option<&mut Vec<Vec<Matrix>>>,
) -> Result<TdResult> {
    // design §2.2 / §15: guarded BEFORE the unrestricted delegation, so both
    // spin paths refuse rather than only the closed-shell one. The Davidson
    // space is spanned by aufbau occupied-virtual pairs, so a smeared
    // reference would diagonalise the wrong occupation structure.
    refuse_smeared_reference(&generated.electronic_state, "the TD excitation spectrum")?;
    if td.include_antisym_exchange {
        crate::diagnostics::warning_sink::emit(TIME_ODD_EXCHANGE_WARNING);
    }
    if generated.electronic_state.alpha_density.is_some() {
        return excitations_from_state_unrestricted(generated, options, td, transitions);
    }
    let (fock, overlap, electrons) = {
        let state = &generated.electronic_state;
        (
            state
                .fock
                .as_ref()
                .ok_or_else(|| missing("converged Fock"))?
                .clone(),
            state
                .overlap
                .as_ref()
                .ok_or_else(|| missing("overlap"))?
                .clone(),
            state
                .electron_count
                .ok_or_else(|| missing("electron count"))?,
        )
    };
    if electrons % 2 != 0 {
        return Err(GxtbError::InvalidInput(
            "excitations: odd electron count on the restricted path".to_string(),
        ));
    }
    let propagator =
        OccVirtResponsePropagator::from_converged_restricted(&fock, &overlap, electrons)?;
    let engine = TdaEngineOptions::from_options(td);
    // Unified root representation: (ω, property vector, velocity vector) =
    // (θ, X, X) for TDA and (ω, X+Y, X−Y) for RPA (THEORY.md §4).
    let (roots, space, iterations, max_residual, matvec_count) = match td.method {
        TdMethod::Tda => {
            let (davidson, space) = {
                let state = &generated.electronic_state;
                tda::tda_excitations_engine(
                    state,
                    &mut generated.scc_potential,
                    options,
                    &propagator,
                    td.spin,
                    &engine,
                )?
            };
            let roots: Vec<(f64, Vec<f64>, Vec<f64>)> = davidson
                .eigenvalues
                .iter()
                .zip(davidson.eigenvectors.iter())
                .map(|(omega, x)| (*omega, x.clone(), x.clone()))
                .collect();
            (
                roots,
                space,
                davidson.iterations,
                davidson.max_residual,
                davidson.matvec_count,
            )
        }
        TdMethod::Rpa => {
            let (solution, space) = {
                let state = &generated.electronic_state;
                rpa::rpa_excitations_engine(
                    state,
                    &mut generated.scc_potential,
                    options,
                    &propagator,
                    td.spin,
                    &engine,
                )?
            };
            let iterations = solution.iterations;
            let max_residual = solution.max_residual;
            let matvec_count = solution.matvec_count;
            let roots: Vec<(f64, Vec<f64>, Vec<f64>)> = solution
                .roots
                .into_iter()
                .map(|root| (root.omega, root.xpy, root.xmy))
                .collect();
            (roots, space, iterations, max_residual, matvec_count)
        }
    };

    // Transition moments in the ov block. Under PBC the length-gauge dipole
    // (position operator) is ILL-DEFINED, so cells report the VELOCITY gauge
    // only (periodic/THEORY.md §6; the velocity operator ⟨μ|∇|ν⟩ is the
    // lattice-periodic, gauge-safe transition operator) — the length-gauge
    // moments are zeroed rather than filled with home-only values.
    let velocity_ao = dipole::ao_velocity_matrices(&generated.scc_potential)?;
    let mut dipole_ov = Vec::with_capacity(3);
    let mut velocity_ov = Vec::with_capacity(3);
    if let Some(dipole_ao) = dipole::transition_dipole_matrices(&generated.scc_potential, &overlap)? {
        for operator in &dipole_ao {
            dipole_ov.push(space.flatten(&kernel::project_occ_virt(&propagator, operator)?));
        }
    } else {
        dipole_ov.resize(3, vec![0.0; space.dim()]);
    }
    for axis in 0..3 {
        velocity_ov
            .push(space.flatten(&kernel::project_occ_virt(&propagator, &velocity_ao[axis])?));
    }

    let dim = space.dim();
    let mut states = Vec::with_capacity(roots.len());
    for (omega, property_flat, velocity_flat) in &roots {
        if let Some(output) = transitions.as_deref_mut() {
            let amplitudes = space.unflatten(property_flat, propagator.num_orbitals());
            output.push(vec![kernel::transition_density_from_amplitudes(
                &propagator,
                &amplitudes,
            )?]);
        }
        let mut transition_dipole = [0.0; 3];
        let mut transition_velocity = [0.0; 3];
        if td.spin == TdSpin::Singlet {
            for axis in 0..3 {
                let mut mu = 0.0;
                let mut mv = 0.0;
                for k in 0..dim {
                    mu += property_flat[k] * dipole_ov[axis][k];
                    mv += velocity_flat[k] * velocity_ov[axis][k];
                }
                transition_dipole[axis] = std::f64::consts::SQRT_2 * mu;
                transition_velocity[axis] = std::f64::consts::SQRT_2 * mv;
            }
        }
        let mu2: f64 = transition_dipole.iter().map(|c| c * c).sum();
        let mv2: f64 = transition_velocity.iter().map(|c| c * c).sum();
        let oscillator_strength = 2.0 / 3.0 * omega * mu2;
        let oscillator_strength_velocity = if *omega > 0.0 {
            2.0 / (3.0 * omega) * mv2
        } else {
            0.0
        };

        // Dominant single-orbital transitions (from the property vector).
        let mut entries: Vec<TdTransition> = Vec::new();
        for (pos_i, &i) in space.occupied.iter().enumerate() {
            for (pos_a, &a) in space.virtuals.iter().enumerate() {
                let value = property_flat[pos_i * space.virtuals.len() + pos_a];
                if value.abs() >= 0.1 {
                    entries.push(TdTransition {
                        from: i,
                        to: a,
                        amplitude: value,
                        channel: SpinChannel::Restricted,
                    });
                }
            }
        }
        entries.sort_by(|p, q| {
            q.amplitude
                .abs()
                .partial_cmp(&p.amplitude.abs())
                .expect("finite amplitudes")
        });
        entries.truncate(6);

        states.push(TdState {
            omega: *omega,
            transition_dipole,
            oscillator_strength,
            oscillator_strength_velocity,
            dominant: entries,
            amplitudes: property_flat.clone(),
            velocity_amplitudes: velocity_flat.clone(),
        });
    }
    Ok(TdResult {
        method: td.method,
        spin: td.spin,
        unrestricted: false,
        states,
        iterations,
        max_residual,
        matvec_count,
        n_occupied: space.occupied.len(),
        n_virtual: space.virtuals.len(),
        n_occupied_beta: None,
        n_virtual_beta: None,
    })
}

/// UHF-TDA: spin-conserving excitations over the combined `α ⊕ β` space.
fn excitations_from_state_unrestricted(
    generated: &mut GeneratedScfState,
    options: &GeneratedScfOptions,
    td: &TdOptions,
    mut transitions: Option<&mut Vec<Vec<Matrix>>>,
) -> Result<TdResult> {
    use crate::hessian::cpscf_uhf::UcphfSystem;
    if td.spin != TdSpin::Singlet {
        return Err(GxtbError::InvalidInput(
            "excitations: spin selection applies to closed-shell references; \
             open-shell UHF-TDA returns M_s-conserving spin-orbital excitations \
             (leave spin at the Singlet default)"
                .to_string(),
        ));
    }
    let (alpha_fock, beta_fock, overlap, na, nb, base_alpha, base_beta) = {
        let state = &generated.electronic_state;
        (
            state
                .alpha_fock
                .clone()
                .ok_or_else(|| missing("alpha Fock"))?,
            state
                .beta_fock
                .clone()
                .ok_or_else(|| missing("beta Fock"))?,
            state.overlap.clone().ok_or_else(|| missing("overlap"))?,
            state
                .alpha_electron_count
                .ok_or_else(|| missing("alpha electron count"))?,
            state
                .beta_electron_count
                .ok_or_else(|| missing("beta electron count"))?,
            state
                .alpha_density
                .clone()
                .ok_or_else(|| missing("alpha density"))?,
            state
                .beta_density
                .clone()
                .ok_or_else(|| missing("beta density"))?,
        )
    };
    let system = UcphfSystem::from_converged(&alpha_fock, &beta_fock, &overlap, na, nb)?;
    let engine = TdaEngineOptions::from_options(td);
    let (roots, alpha_space, beta_space, iterations, max_residual, matvec_count) = match td.method {
        TdMethod::Tda => {
            let (davidson, alpha_space, beta_space) = {
                let state = &generated.electronic_state;
                tda::tda_excitations_engine_uhf(
                    state,
                    &mut generated.scc_potential,
                    options,
                    &system,
                    &base_alpha,
                    &base_beta,
                    &engine,
                )?
            };
            let roots: Vec<(f64, Vec<f64>, Vec<f64>)> = davidson
                .eigenvalues
                .iter()
                .zip(davidson.eigenvectors.iter())
                .map(|(omega, x)| (*omega, x.clone(), x.clone()))
                .collect();
            (
                roots,
                alpha_space,
                beta_space,
                davidson.iterations,
                davidson.max_residual,
                davidson.matvec_count,
            )
        }
        TdMethod::Rpa => {
            let (solution, alpha_space, beta_space) = {
                let state = &generated.electronic_state;
                rpa::rpa_excitations_engine_uhf(
                    state,
                    &mut generated.scc_potential,
                    options,
                    &system,
                    &base_alpha,
                    &base_beta,
                    &engine,
                )?
            };
            let iterations = solution.iterations;
            let max_residual = solution.max_residual;
            let matvec_count = solution.matvec_count;
            let roots: Vec<(f64, Vec<f64>, Vec<f64>)> = solution
                .roots
                .into_iter()
                .map(|root| (root.omega, root.xpy, root.xmy))
                .collect();
            (
                roots,
                alpha_space,
                beta_space,
                iterations,
                max_residual,
                matvec_count,
            )
        }
    };

    // Per-spin ov-block transition moments (shared AO operators).
    let dipole_ao = dipole::transition_dipole_matrices(&generated.scc_potential, &overlap)?;
    let velocity_ao = dipole::ao_velocity_matrices(&generated.scc_potential)?;
    let mut moments = Vec::with_capacity(2);
    for propagator in [&system.alpha, &system.beta] {
        let mut dipole_ov = Vec::with_capacity(3);
        let mut velocity_ov = Vec::with_capacity(3);
        for axis in 0..3 {
            if let Some(operators) = &dipole_ao {
                dipole_ov.push(kernel::project_occ_virt(propagator, &operators[axis])?);
            }
            velocity_ov.push(kernel::project_occ_virt(propagator, &velocity_ao[axis])?);
        }
        moments.push((dipole_ov, velocity_ov));
    }

    let alpha_dim = alpha_space.dim();
    let mut states = Vec::with_capacity(roots.len());
    for (omega, property_flat, velocity_flat) in &roots {
        if let Some(output) = transitions.as_deref_mut() {
            let (alpha, beta) = property_flat.split_at(alpha_dim);
            let alpha = alpha_space.unflatten(alpha, system.alpha.num_orbitals());
            let beta = beta_space.unflatten(beta, system.beta.num_orbitals());
            output.push(vec![
                kernel::transition_density_from_amplitudes(&system.alpha, &alpha)?,
                kernel::transition_density_from_amplitudes(&system.beta, &beta)?,
            ]);
        }
        let mut transition_dipole = [0.0; 3];
        let mut transition_velocity = [0.0; 3];
        let mut entries: Vec<TdTransition> = Vec::new();
        for (spin_index, (space, channel)) in [
            (&alpha_space, SpinChannel::Alpha),
            (&beta_space, SpinChannel::Beta),
        ]
        .into_iter()
        .enumerate()
        {
            let offset = if spin_index == 0 { 0 } else { alpha_dim };
            let (dipole_ov, velocity_ov) = &moments[spin_index];
            for (pos_i, &i) in space.occupied.iter().enumerate() {
                for (pos_a, &a) in space.virtuals.iter().enumerate() {
                    let k = offset + pos_i * space.virtuals.len() + pos_a;
                    let value = property_flat[k];
                    for axis in 0..3 {
                        if let Some(operator) = dipole_ov.get(axis) {
                            transition_dipole[axis] += value * operator[(a, i)];
                        }
                        transition_velocity[axis] += velocity_flat[k] * velocity_ov[axis][(a, i)];
                    }
                    if value.abs() >= 0.1 {
                        entries.push(TdTransition {
                            from: i,
                            to: a,
                            amplitude: value,
                            channel,
                        });
                    }
                }
            }
        }
        entries.sort_by(|p, q| {
            q.amplitude
                .abs()
                .partial_cmp(&p.amplitude.abs())
                .expect("finite amplitudes")
        });
        entries.truncate(6);
        let mu2: f64 = transition_dipole.iter().map(|c| c * c).sum();
        let mv2: f64 = transition_velocity.iter().map(|c| c * c).sum();
        states.push(TdState {
            omega: *omega,
            transition_dipole,
            oscillator_strength: 2.0 / 3.0 * omega * mu2,
            oscillator_strength_velocity: if *omega > 0.0 {
                2.0 / (3.0 * omega) * mv2
            } else {
                0.0
            },
            dominant: entries,
            amplitudes: property_flat.clone(),
            velocity_amplitudes: velocity_flat.clone(),
        });
    }
    Ok(TdResult {
        method: td.method,
        spin: td.spin,
        unrestricted: true,
        states,
        iterations,
        max_residual,
        matvec_count,
        n_occupied: alpha_space.occupied.len(),
        n_virtual: alpha_space.virtuals.len(),
        n_occupied_beta: Some(beta_space.occupied.len()),
        n_virtual_beta: Some(beta_space.virtuals.len()),
    })
}

fn missing(what: &str) -> GxtbError {
    GxtbError::InvalidInput(format!(
        "excitations requires the {what} on the converged state"
    ))
}

/// Response-property convenience methods on the core calculator, mirroring
/// `calculate` / `analytic_hessian` (each runs its own SCF).
impl GxtbCalculator {
    /// TD excited states (TDA/RPA, closed or open shell). See [`excitations`].
    pub fn excitations(
        &self,
        molecule: &Molecule,
        scf_options: &GeneratedScfOptions,
        td: &TdOptions,
    ) -> Result<TdResult> {
        excitations(self, molecule, scf_options, td)
    }

    /// Static dipole polarizability via CPHF/UCPHF linear response.
    /// See [`static_polarizability`].
    pub fn static_polarizability(
        &self,
        molecule: &Molecule,
        scf_options: &GeneratedScfOptions,
    ) -> Result<Polarizability> {
        static_polarizability(self, molecule, scf_options)
    }

    /// Analytic excited-state gradient of one converged root: closed-shell
    /// singlet OR triplet TDA/RPA, and open-shell UHF-TDA. See
    /// [`gradient::excited_state_gradient`].
    pub fn excited_state_gradient(
        &self,
        molecule: &Molecule,
        scf_options: &GeneratedScfOptions,
        td: &TdOptions,
        state_index: usize,
    ) -> Result<(TdResult, gradient::ExcitedStateGradient)> {
        gradient::excited_state_gradient(self, molecule, scf_options, td, state_index)
    }
}
