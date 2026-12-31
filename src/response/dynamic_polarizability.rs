// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Off-resonant frequency-dependent dipole polarizability `α(ω)` (design §10
//! Dynamic polarizability), solved in the PAIRED `(A+B)/(A−B)` structure — never as two
//! independent shifted solves.
//!
//! # Why the pair cannot be split (the earlier plan C-11)
//!
//! A field oscillating at `ω` drives the first-order density with BOTH a
//! `+ω` (de-excitation, `Y`) and a `−ω` (excitation, `X`) component, and the
//! response kernel couples them through `B`. The Casida linear-response
//! equations for a real perturbation `V` (the occ–virt block of the field
//! operator) are
//!
//! ```text
//!   (A − ω) X +    B    Y = −V
//!      B    X + (A + ω) Y = −V
//! ```
//!
//! Solving `(A ∓ ω)X = −V` twice — i.e. dropping `B` from the off-diagonal —
//! is a DIFFERENT operator: it is exact only when `B = 0`, and it gets the
//! `ω → 0` limit wrong as well (it would reproduce TDA, not CPSCF). Adding
//! and subtracting the two rows is the correct elimination:
//!
//! ```text
//!   (A+B)(X+Y) − ω (X−Y) = −2V                                        (1)
//!   (A−B)(X−Y) − ω (X+Y) =  0      ⇒  X−Y = ω (A−B)⁻¹ (X+Y)           (2)
//! ```
//!
//! and substituting (2) into (1) gives the contracted pair equation
//!
//! ```text
//!   [ (A−B)(A+B) − ω² ] (X+Y) = −2 (A−B) V.                           (3)
//! ```
//!
//! # The form implemented here, and why it is positive definite below `ω₁`
//!
//! Under this crate's frozen default convention (zero antisymmetric
//! exchange, `THEORY.md` §2 / `response::kernel`) the antisymmetric sector of
//! the kernel vanishes, so
//!
//! ```text
//!   (A−B) = Δ,   Δ_ai = ε_a − ε_i   (DIAGONAL and, for a gapped aufbau
//!                                    reference, strictly positive)
//! ```
//!
//! — exactly the statement `response::rpa` already relies on to reduce Casida
//! to its Hermitian form. `Δ` is therefore invertible elementwise, and
//! multiplying (3) from the left by `Δ⁻¹` yields the SYMMETRIC form this
//! module solves (halved, so that the unknown is the amplitude the STATIC
//! CPSCF route already solves for — `Z = (X+Y)/2`):
//!
//! ```text
//!   [ (A+B) − ω² Δ⁻¹ ] Z = −V.                                        (4)
//! ```
//!
//! **Positive definiteness.** With `Δ^{±1/2}` the (positive) elementwise
//! square roots,
//!
//! ```text
//!   (A+B) − ω²Δ⁻¹ = Δ^{−1/2} [ Δ^{1/2}(A+B)Δ^{1/2} − ω² ] Δ^{−1/2}
//!                 = Δ^{−1/2} [ Ω − ω² ] Δ^{−1/2}
//! ```
//!
//! is a CONGRUENCE (by an invertible diagonal) of `Ω − ω²`, where `Ω` is
//! Casida's Hermitian matrix whose eigenvalues are exactly `ω_I²`
//! (`response::rpa`). By Sylvester's law of inertia the two have the same
//! inertia, so
//!
//! ```text
//!   (A+B) − ω²Δ⁻¹  ≻ 0   ⟺   ω² < ω₁²   (ω below the LOWEST excitation).
//! ```
//!
//! Below `ω₁` the operator is SPD in the signed-occupation metric and the
//! crate's Jacobi-preconditioned CG (`response::solver::solve`) solves it;
//! MINRES is not needed (design §10 (dynamic polarizability) / the positive-definite α(ω) solve). Above `ω₁` the operator is
//! indefinite and [`solver::IndefiniteStrategy::Refuse`] — the `⟨p, Ap⟩_g < 0`
//! curvature check inside that same solver — is what fires. This module
//! additionally refuses `ω ≥ ω₁` and the near-resonant window
//! `|ω − ω₁| < near_resonance_window` UP FRONT, from a cheap lowest-root RPA
//! solve, so that the refusal names the resonance instead of reporting an
//! opaque negative curvature.
//!
//! # `(A+B)` is the operator the CPSCF solver already applies
//!
//! `response::solver::operator_apply` computes `Δ∘U + P_ov[K[δP(U)]]` with
//! `δP(U) = C M Cᵀ`, `M_ai = M_ia = f_i U_ai` (`f_i = 2` restricted, `1` per
//! spin unrestricted), while `response::rpa` builds `(A+B)U = ΔU + 2·𝒦_ov[D]`
//! from the ONE-SIDED transition density `D = C_v U C_oᵀ`. Writing `D_s` for
//! its symmetric part, the two normalizations are
//!
//! ```text
//!   δP(U) = 2 f_i · D_s(U)                     (both spin layouts)
//!   𝒦[D]  = s · K[D_s],  s = 2 (closed-shell spin adaptation,
//!                               `kernel::apply_singlet_kernel`)
//!                        s = 1 (spin-orbital UHF kernel, applied directly)
//! ```
//!
//! and the spin-adaptation factor `s` is in both cases exactly `f_i`, so
//!
//! ```text
//!   2·𝒦_ov[D(U)] = 2 s · P_ov[K[D_s]] = (2 s / 2 f_i) · P_ov[K[δP(U)]]
//!                = P_ov[K[δP(U)]]
//! ```
//!
//! so the CPSCF operator IS `(A+B)`, with no rescaling — which is why the
//! exact RPA sum-over-states identity against the CPHF polarizability holds
//! in `response::rpa`'s unit test. Consequently (4) at `ω = 0` is, operation
//! for operation, the static equation of [`crate::response::polarizability`],
//! and `α(0)` from this module is BIT-IDENTICAL to `Polarizability::tensor`
//! (asserted by `tests/dynamic_polarizability.rs`).
//!
//! # How `−ω²Δ⁻¹` reaches the solver
//!
//! `solve` applies the fixed operator `D + K̃` through a kernel closure that
//! sees the AO density image `δP`, so the extra diagonal term is passed as an
//! AO operator. Both directions are EXACT algebra, not an approximation:
//!
//! ```text
//!   MO image of the density:  M = (S C)ᵀ δP (S C)          (CᵀSC = 1)
//!   the shift in MO ov form:  N_ai = N_ia = −ω² M_ai /(f_i Δ_ai)
//!   AO embedding:             K_ω = (S C) N (S C)ᵀ    ⇒  Cᵀ K_ω C = N
//! ```
//!
//! At `ω = 0` the term is skipped entirely (not "added as zero"), which is
//! what makes the `ω = 0` iteration bit-identical to the static route.
//!
//! # The observable
//!
//! The field operator, its sign convention (`E_field = −F·μ`) and the
//! contraction are the static module's, unchanged:
//! `α_λκ(ω) = −Tr( δP(Z^κ(ω)) · H'^λ )`. In the spectral representation this
//! is the standard off-resonant sum over states
//!
//! ```text
//!   α_λκ(ω) = 2 Σ_I ω_I μ^λ_I μ^κ_I / (ω_I² − ω²),
//!   μ^λ_I = √2 ⟨X+Y|_I V^λ  (closed shell; no √2 on the spin-orbital sum)
//! ```
//!
//! which [`rpa_field_spectrum`] exposes as the independent cross gate (the
//! Davidson eigen route vs. this PCG paired solve).
//!
//! # Convergence report (design §2.2)
//!
//! Every returned [`DynamicPolarizability`] carries `converged`, the worst
//! relative `residual`, the total `iterations`, the verbatim
//! `WARNING [cpscf]` lines (also forwarded to the warning sink) and the
//! matching [`Provenance`]. A non-finite tensor is refused, never returned.
//!
//! Finite-temperature references use the actual converged occupation
//! differences for collisionless response. With no damping, zero frequency
//! is the equilibrium derivative at fixed particle number. A positive
//! width instead gives a retarded response even at zero real frequency.

use crate::error::{GxtbError, Result};
use crate::hessian::cpscf::{
    OccVirtResponsePropagator, cpscf_analytic_kernel_apply, refuse_smeared_reference,
};
use crate::hessian::cpscf_uhf::{SpinPair, UcphfSystem, ucphf_analytic_kernel_apply};
use crate::integrals::{GeneratedScfOptions, GeneratedScfState};
use crate::matrix::Matrix;

use super::kernel::project_occ_virt;
use super::perturbation::{PerturbationId, Provenance};
use super::polarizability::field_coupling_operators;
use super::rpa::{RpaSolution, rpa_excitations_engine, rpa_excitations_engine_uhf};
use super::solver::{self, Amplitude, Density, ResponseReport, ResponseSolution, ResponseSystem};
use super::solver_config::ResponseSolverConfig;
use super::tda::OvSpace;
use super::{HARTREE_TO_EV, TdSpin, TdaEngineOptions};

#[path = "thermal_dynamic_polarizability.rs"]
pub(super) mod ensemble;

/// Controls specific to `α(ω)` (the CG tolerances stay in
/// [`ResponseSolverConfig`], which every response solve shares).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DynamicPolarizabilityOptions {
    /// Half-width (Eh) of the REFUSED window around a resonance: a frequency
    /// with `|ω − ω_I| < near_resonance_window` is rejected with a typed
    /// error. The full response operator is singular at the eigenfrequency.
    /// A pole appears in a dipole tensor component only when the excitation
    /// has nonzero transition weight in that component. The damping-enabled
    /// retarded route evaluates the response away from the real axis.
    pub near_resonance_window: f64,
    /// Davidson residual threshold of the excitation solve that supplies
    /// `ω₁` (and, for [`rpa_field_spectrum`], the whole spectrum).
    pub excitation_tolerance: f64,
    /// Davidson iteration cap of that solve.
    pub excitation_max_iterations: usize,
    /// Include the TIME-ODD exchange kernel (`response::time_odd_exchange`):
    /// `(A−B) = Δ + K⁻` with `K⁻` the antisymmetric-sector response of the
    /// complex unified exchange, i.e. the density functional of the complex
    /// g-xTB Hamiltonian instead of its real-symmetric extension `E(Sym P)`.
    /// `false` (the default) keeps `(A−B) = Δ`. Supported for the undamped
    /// response of a gapped molecular reference at zero electronic
    /// temperature, closed or open shell; every other combination is refused
    /// with the reason.
    pub time_odd_exchange: bool,
}

impl Default for DynamicPolarizabilityOptions {
    fn default() -> Self {
        Self {
            // ≈ 0.27 eV. Wide enough that the linear-response pole is not
            // being probed, narrow enough to leave the usual 589 nm / 1064 nm
            // working frequencies of a typical organic molecule admissible.
            near_resonance_window: 1.0e-2,
            excitation_tolerance: 1.0e-9,
            excitation_max_iterations: 300,
            time_odd_exchange: false,
        }
    }
}

impl DynamicPolarizabilityOptions {
    /// Reject a non-finite or non-positive configuration. NaN-safe: every
    /// check is negated so that a NaN fails it.
    pub fn validate(&self) -> Result<()> {
        if !self.near_resonance_window.is_finite() || !(self.near_resonance_window > 0.0) {
            return Err(GxtbError::InvalidInput(format!(
                "dynamic polarizability: near_resonance_window must be finite and positive, got {}",
                self.near_resonance_window
            )));
        }
        if !self.excitation_tolerance.is_finite() || !(self.excitation_tolerance > 0.0) {
            return Err(GxtbError::InvalidInput(format!(
                "dynamic polarizability: excitation_tolerance must be finite and positive, got {}",
                self.excitation_tolerance
            )));
        }
        if self.excitation_max_iterations == 0 {
            return Err(GxtbError::InvalidInput(
                "dynamic polarizability: excitation_max_iterations must be at least 1".to_string(),
            ));
        }
        Ok(())
    }
}

/// Physical regime of the molecular dipole response.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PolarizabilityRegime {
    /// Equilibrium derivative at fixed particle number and temperature.
    Isothermal,
    /// Retarded response of a fixed reference ensemble.
    Collisionless,
}

impl PolarizabilityRegime {
    /// Stable label for the public reports.
    pub fn label(self) -> &'static str {
        match self {
            Self::Isothermal => "Isothermal",
            Self::Collisionless => "Collisionless",
        }
    }
}

/// `α(ω)` at ONE frequency, with its design §2.2 convergence report.
#[derive(Clone, Debug)]
pub struct DynamicPolarizability {
    /// The frequency (Eh) this tensor belongs to.
    pub omega: f64,
    /// `α_λκ(ω)` in atomic units (bohr³); row = observable axis λ, column =
    /// perturbation axis κ. NOT symmetrized — the symmetry is an identity of
    /// the formulation and is asserted, not imposed.
    pub tensor: [[f64; 3]; 3],
    /// Imaginary tensor (bohr³) for a positive retarded width.
    pub tensor_imaginary: Option<[[f64; 3]; 3]>,
    /// Positive adiabatic damping width (Eh) used for the retarded response.
    pub damping: Option<f64>,
    /// Whether the perturbation can redistribute equilibrium populations.
    pub regime: PolarizabilityRegime,
    /// The lowest RPA excitation `ω₁` (Eh) this frequency was checked
    /// against, from the Davidson solve that gated the real-frequency refusal.
    /// For static post-SCF CPCM-X this describes the conductor reference.
    /// Infinity denotes an ensemble with no active transitions.
    /// Positive infinity when the reference supplies only a static response.
    pub lowest_excitation: f64,
    /// Largest relative CG residual over the three axis solves.
    pub max_cg_residual: f64,
    /// Total operator applications over those solves.
    pub iterations: usize,
    /// Every axis solve converged (design §2.2): `false` means the tensor was
    /// built from RETURNED-but-unconverged amplitudes and `warnings` says
    /// which axis and how far off.
    pub converged: bool,
    /// The `WARNING [cpscf]` lines of the solves, verbatim (also forwarded to
    /// the warning sink at solve time; nothing is swallowed).
    pub warnings: Vec<String>,
    /// [`Provenance::Analytic`], or [`Provenance::Unconverged`] carrying the
    /// residual and iteration count.
    pub provenance: Provenance,
}

impl DynamicPolarizability {
    /// Isotropic polarizability `ᾱ(ω) = Tr(α)/3`.
    pub fn isotropic(&self) -> f64 {
        (self.tensor[0][0] + self.tensor[1][1] + self.tensor[2][2]) / 3.0
    }
}

/// The RPA spectrum with the transition moments taken in the SAME
/// field-coupling operator as `α(ω)` — the sum-over-states reference route
/// (design §15(a): a new analytic route keeps an independent cross gate).
///
/// This is the Davidson/Casida eigen route; `α(ω)` is the PCG paired solve.
/// They share only the SCF state and the field operator, so
///
/// ```text
///   α_λκ(ω) = 2 Σ_I ω_I μ^λ_I μ^κ_I / (ω_I² − ω²)
/// ```
///
/// is a genuine cross gate — and an EXACT identity once `complete` is true.
#[derive(Clone, Debug)]
pub struct RpaFieldSpectrum {
    /// Excitation energies `ω_I` (Eh), ascending.
    pub omegas: Vec<f64>,
    /// `μ_I` per root: `√2 Σ_ai (X+Y)_ai V^λ_ai` for a closed-shell
    /// reference (the spin-adaptation factor), and the plain spin-orbital sum
    /// for an unrestricted one. `V^λ` is the occ–virt block of the g-xTB
    /// field-coupling operator `H'^λ`, NOT the exact AO dipole.
    pub moments: Vec<[f64; 3]>,
    /// Dimension of the occupied–virtual space (the number of roots the
    /// spectrum HAS).
    pub dimension: usize,
    /// `omegas.len() == dimension`: the sum over states is then complete and
    /// the identity above is exact rather than truncated.
    pub complete: bool,
    /// Largest Davidson residual over the converged roots.
    pub max_residual: f64,
}

/// `α(ω)` at each requested frequency, with the design §2.2 defaults for the
/// resonance window and the excitation solve.
///
/// `omegas` are real, non-negative frequencies in Eh. Every one of them is
/// validated against `ω₁` BEFORE any response solve runs, so an inadmissible
/// frequency costs one cheap lowest-root Davidson and nothing else.
/// Post-SCF CPCM-X adds the quasi-energy derivative of its restoring free
/// energy. Its reported RPA energy describes the conductor reference.
pub fn dynamic_polarizability(
    generated: &mut GeneratedScfState,
    scf_options: &GeneratedScfOptions,
    config: &ResponseSolverConfig,
    omegas: &[f64],
) -> Result<Vec<DynamicPolarizability>> {
    dynamic_polarizability_with_options(
        generated,
        scf_options,
        config,
        omegas,
        &DynamicPolarizabilityOptions::default(),
    )
}

/// [`dynamic_polarizability`] with explicit `α(ω)` controls.
pub fn dynamic_polarizability_with_options(
    generated: &mut GeneratedScfState,
    scf_options: &GeneratedScfOptions,
    config: &ResponseSolverConfig,
    omegas: &[f64],
    dynamic: &DynamicPolarizabilityOptions,
) -> Result<Vec<DynamicPolarizability>> {
    dynamic_polarizability_impl(generated, scf_options, config, omegas, dynamic, None)
}

/// Retarded dipole polarizability at `z = omega + i * damping`, in Hartree.
///
/// Each spin channel retains the occupations of the converged SCF state.
/// The width must be positive. It specifies causal broadening while the
/// ensemble remains fixed.
pub fn dynamic_polarizability_with_damping(
    generated: &mut GeneratedScfState,
    scf_options: &GeneratedScfOptions,
    config: &ResponseSolverConfig,
    omegas: &[f64],
    dynamic: &DynamicPolarizabilityOptions,
    damping: f64,
) -> Result<Vec<DynamicPolarizability>> {
    if !(damping.is_finite() && damping > 0.0) {
        return Err(GxtbError::InvalidInput(
            "dynamic polarizability damping must be finite and positive (Hartree)".into(),
        ));
    }
    dynamic_polarizability_impl(
        generated,
        scf_options,
        config,
        omegas,
        dynamic,
        Some(damping),
    )
}

fn dynamic_polarizability_impl(
    generated: &mut GeneratedScfState,
    scf_options: &GeneratedScfOptions,
    config: &ResponseSolverConfig,
    omegas: &[f64],
    dynamic: &DynamicPolarizabilityOptions,
    damping: Option<f64>,
) -> Result<Vec<DynamicPolarizability>> {
    config.validate()?;
    dynamic.validate()?;
    super::polarizability::require_molecular_polarizability(
        &generated.scc_potential.molecule,
        "the frequency-dependent polarizability",
    )?;
    crate::response::degenerate_shell::warn_derivatives(&*generated, "frequency-dependent polarizability");
    for &omega in omegas {
        if !omega.is_finite() || omega < 0.0 {
            return Err(GxtbError::InvalidInput(format!(
                "dynamic polarizability: the frequency {omega} is not a finite non-negative real number (Eh)"
            )));
        }
    }
    let iterated_basis = super::polarizability::has_iterated_basis(generated, scf_options);
    let post_scf_solvent = crate::solvation::cpcmx_post::requested(scf_options);
    if dynamic.time_odd_exchange {
        super::time_odd_exchange::refuse_unsupported(
            generated,
            "the frequency-dependent polarizability",
            iterated_basis,
            post_scf_solvent,
            damping,
        )?;
        return solve_frequencies(generated, scf_options, config, omegas, f64::NAN, Some(dynamic));
    }
    if post_scf_solvent
        && !iterated_basis
        && (damping.is_some() || omegas.iter().any(|&omega| omega != 0.0))
    {
        return post_scf_driven(generated, scf_options, config, omegas, dynamic, damping);
    }
    if iterated_basis || post_scf_solvent {
        use crate::solvation::cpcmx_post::electric;
        if omegas.is_empty() {
            return Ok(Vec::new());
        }
        let all_static = omegas.iter().all(|&omega| omega == 0.0) && damping.is_none();
        if iterated_basis && !all_static {
            return Err(GxtbError::NotImplemented {
                feature: "frequency-dependent polarizability with iterated q-vSZP basis charges"
                    .into(),
                stage: "frequency-dependent response of the basis-charge fixed point".into(),
            });
        }
        if post_scf_solvent {
            electric::require_static_reference(&generated.scc_potential.molecule, scf_options, 2)?;
        }
        let alpha = super::polarizability::static_polarizability_with_config(
            generated,
            scf_options,
            config,
        )?;
        let lowest_excitation = if iterated_basis {
            f64::INFINITY
        } else {
            let conductor = electric::conductor_options(scf_options);
            if generated.electronic_state.electronic_kt.is_some_and(|kt| kt > 0.0) {
                ensemble::lowest_excitation(generated, &conductor, dynamic)?
            } else {
                let spectrum = rpa_field_spectrum(generated, &conductor, 1, dynamic)?;
                spectrum.omegas.first().copied().unwrap_or(f64::INFINITY)
            }
        };
        let status = crate::response::assembly_2np1::SolveStatus {
            converged: alpha.converged,
            max_residual: alpha.max_cg_residual,
            iterations: alpha.iterations,
        };
        let warnings = alpha.warnings;
        return Ok(omegas
            .iter()
            .map(|&omega| DynamicPolarizability {
                omega,
                tensor: alpha.tensor,
                tensor_imaginary: None,
                damping: None,
                regime: PolarizabilityRegime::Isothermal,
                lowest_excitation,
                max_cg_residual: alpha.max_cg_residual,
                iterations: alpha.iterations,
                converged: alpha.converged,
                warnings: warnings.clone(),
                provenance: status.provenance(),
            })
            .collect());
    }
    if damping.is_some()
        || generated
            .electronic_state
            .electronic_kt
            .is_some_and(|kt| kt > 0.0)
    {
        return ensemble::solve(generated, scf_options, config, omegas, dynamic, damping);
    }
    let spectrum = rpa_field_spectrum(generated, scf_options, 1, dynamic)?;
    let omega_1 = *spectrum.omegas.first().ok_or_else(|| {
        GxtbError::InvalidInput(
            "dynamic polarizability: the RPA solve returned no root, so ω₁ is unknown".to_string(),
        )
    })?;
    for &omega in omegas {
        refuse_resonant(omega, omega_1, dynamic.near_resonance_window)?;
    }
    solve_frequencies(generated, scf_options, config, omegas, omega_1, None)
}

/// Post-SCF CPCM-X at a mixed list of frequencies: the conductor response plus
/// the restoring part of the quasi-energy derivative. The static undamped
/// entries keep the isothermal free-energy derivative.
fn post_scf_driven(
    generated: &mut GeneratedScfState,
    scf_options: &GeneratedScfOptions,
    config: &ResponseSolverConfig,
    omegas: &[f64],
    dynamic: &DynamicPolarizabilityOptions,
    damping: Option<f64>,
) -> Result<Vec<DynamicPolarizability>> {
    use crate::solvation::cpcmx_post::electric;
    let (driven, fixed): (Vec<f64>, Vec<f64>) = omegas
        .iter()
        .partition(|&&omega| electric::is_driven(omega == 0.0, damping));
    let conductor = electric::conductor_options(scf_options);
    let mut results =
        dynamic_polarizability_impl(generated, &conductor, config, &driven, dynamic, damping)?;
    let sets: Vec<[f64; 1]> = driven.iter().map(|&omega| [omega]).collect();
    let sets: Vec<&[f64]> = sets.iter().map(|set| set.as_slice()).collect();
    let corrections =
        electric::driven_corrections(generated, scf_options, &sets, damping, config)?;
    for (alpha, correction) in results.iter_mut().zip(corrections) {
        for (index, value) in correction.values.iter().enumerate() {
            alpha.tensor[index / 3][index % 3] += value.re;
            if let Some(imaginary) = alpha.tensor_imaginary.as_mut() {
                imaginary[index / 3][index % 3] += value.im;
            }
        }
        let status = correction.status;
        alpha.converged &= status.converged;
        alpha.max_cg_residual = alpha.max_cg_residual.max(status.max_residual);
        alpha.iterations = alpha.iterations.max(status.iterations);
        alpha.warnings.push(electric::DRIVEN_NOTE.into());
    }
    let mut results = results.into_iter();
    let mut statics =
        dynamic_polarizability_impl(generated, scf_options, config, &fixed, dynamic, None)?
            .into_iter();
    Ok(omegas
        .iter()
        .filter_map(|&omega| {
            if electric::is_driven(omega == 0.0, damping) {
                results.next()
            } else {
                statics.next()
            }
        })
        .collect())
}

/// The `ω ≥ ω₁` / near-resonance gate (design §10 (dynamic polarizability)). Separated from the
/// solve so that the module's own tests can drive the solver INTO the
/// indefinite region and check that the curvature refusal fires there too.
pub(crate) fn refuse_resonant(omega: f64, omega_1: f64, window: f64) -> Result<()> {
    if omega >= omega_1 {
        return Err(GxtbError::InvalidInput(format!(
            "dynamic polarizability: ω = {omega:.6} Eh ({:.4} eV) is AT or ABOVE the lowest RPA \
             excitation ω₁ = {omega_1:.6} Eh ({:.4} eV). There the paired operator \
             (A+B) − ω²(A−B)⁻¹ loses positive definiteness (its inertia is that of Ω − ω²), \
             which is required by the real off-resonant PCG solver. Choose ω < ω₁ − {window:.3e} Eh \
             or request a positive damping width for the retarded response.",
            omega * HARTREE_TO_EV,
            omega_1 * HARTREE_TO_EV
        )));
    }
    if omega_1 - omega < window {
        return Err(GxtbError::InvalidInput(format!(
            "dynamic polarizability: ω = {omega:.6} Eh ({:.4} eV) lies inside the near-resonant \
             window of the lowest RPA excitation ω₁ = {omega_1:.6} Eh ({:.4} eV): \
             |ω − ω₁| = {:.3e} Eh < near_resonance_window {window:.3e} Eh. The full response \
             operator approaches singularity. Only tensor components with nonzero transition \
             dipole weight have a pole. Choose a lower frequency or request a positive damping \
             width for the retarded response.",
            omega * HARTREE_TO_EV,
            omega_1 * HARTREE_TO_EV,
            omega_1 - omega
        )));
    }
    Ok(())
}

/// The solves themselves, with the resonance gate ALREADY applied (or
/// deliberately bypassed by the module's negative-curvature test).
///
/// `time_odd` selects the time-odd exchange kernel. Its resonance gate needs
/// the odd operator, so it is applied inside, from the lowest root of the
/// paired problem with `(A−B) = Δ + K⁻`, and `omega_1` is ignored.
fn solve_frequencies(
    generated: &mut GeneratedScfState,
    scf_options: &GeneratedScfOptions,
    config: &ResponseSolverConfig,
    omegas: &[f64],
    omega_1: f64,
    time_odd: Option<&DynamicPolarizabilityOptions>,
) -> Result<Vec<DynamicPolarizability>> {
    if generated.electronic_state.alpha_density.is_some() {
        unrestricted_frequencies(generated, scf_options, config, omegas, omega_1, time_odd)
    } else {
        restricted_frequencies(generated, scf_options, config, omegas, omega_1, time_odd)
    }
}

/// `−1/(f_i Δ_ai)` on the occ–virt and virt–occ blocks, zero elsewhere: the
/// `ω`-independent part of the MO shift `N = ω² · scale ∘ M` (module docs).
///
/// Built once per state, so the gap positivity that the whole
/// positive-definiteness argument rests on is checked ONCE, by name, instead
/// of inside a CG iteration.
pub(crate) fn frequency_shift_scale(propagator: &OccVirtResponsePropagator) -> Result<Matrix> {
    let norb = propagator.num_orbitals();
    let mut scale = Matrix::zeros(norb, norb);
    for &i in propagator.occupied() {
        let f_i = propagator.occupations[i];
        if !f_i.is_finite() || !(f_i > 0.0) {
            return Err(GxtbError::InvalidInput(format!(
                "dynamic polarizability: occupied orbital {i} carries the occupation {f_i}; the \
                 paired form divides by it"
            )));
        }
        for &a in propagator.virtuals() {
            let gap = propagator.orbital_energies[a] - propagator.orbital_energies[i];
            if !gap.is_finite() || !(gap > 0.0) {
                return Err(GxtbError::InvalidInput(format!(
                    "dynamic polarizability: the orbital-energy gap of the pair {i} → {a} is \
                     {gap} Eh. (A−B) = Δ must be strictly positive for the paired form \
                     [(A+B) − ω²Δ⁻¹] to be a congruence of Ω − ω² (design §10 (dynamic polarizability)); a \
                     non-positive gap means the reference is not a gapped aufbau state"
                )));
            }
            let value = -1.0 / (f_i * gap);
            scale[(a, i)] = value;
            scale[(i, a)] = value;
        }
    }
    Ok(scale)
}

/// `K_ω = (S C) [ ω² · scale ∘ ((S C)ᵀ δP (S C)) ] (S C)ᵀ` — the AO operator
/// whose MO image is the `−ω² Δ⁻¹` term of Eq. (4) (module docs).
///
/// `sc = S C` and `sc_t = (S C)ᵀ` are precomputed by the caller; the round
/// trip is exact algebra because `CᵀSC = 1`.
pub(crate) fn frequency_shift_ao(
    sc: &Matrix,
    sc_t: &Matrix,
    scale: &Matrix,
    omega_squared: f64,
    density: &Matrix,
) -> Result<Matrix> {
    let mo = sc_t.mul(density)?.mul(sc)?;
    let norb = scale.nrows();
    let mut shift = Matrix::zeros(norb, norb);
    for r in 0..norb {
        for c in 0..norb {
            let s = scale[(r, c)];
            if s != 0.0 {
                shift[(r, c)] = omega_squared * s * mo[(r, c)];
            }
        }
    }
    sc.mul(&shift)?.mul(sc_t)
}

/// Closed-shell `α(ω)` over every requested frequency.
fn restricted_frequencies(
    generated: &mut GeneratedScfState,
    scf_options: &GeneratedScfOptions,
    config: &ResponseSolverConfig,
    omegas: &[f64],
    omega_1: f64,
    time_odd: Option<&DynamicPolarizabilityOptions>,
) -> Result<Vec<DynamicPolarizability>> {
    let density_total = generated
        .electronic_state
        .density
        .as_ref()
        .ok_or_else(|| missing("converged density"))?
        .clone();
    let field_ops = field_coupling_operators(&mut generated.scc_potential, &density_total)?;
    let state = &generated.electronic_state;
    let overlap = state.overlap.as_ref().ok_or_else(|| missing("overlap"))?;
    let fock = state.fock.as_ref().ok_or_else(|| missing("Fock"))?;
    let electrons = state
        .electron_count
        .ok_or_else(|| missing("electron count"))?;
    let propagator =
        OccVirtResponsePropagator::from_converged_restricted(fock, overlap, electrons)?;
    let response_system = ResponseSystem::molecular_restricted(&propagator)?;
    let sc = overlap.mul(&propagator.orbital_coefficients)?;
    let sc_t = sc.transpose();
    let scale = frequency_shift_scale(&propagator)?;
    let (odd, omega_1) = match time_odd {
        None => (None, omega_1),
        Some(dynamic) => {
            let odd = super::time_odd_exchange::TimeOddExchange::restricted(generated, &propagator)?;
            let omega_1 = super::time_odd_exchange::restricted_lowest_excitation(
                generated,
                scf_options,
                &propagator,
                &odd,
                dynamic,
            )?;
            for &omega in omegas {
                refuse_resonant(omega, omega_1, dynamic.near_resonance_window)?;
            }
            (Some(odd), omega_1)
        }
    };

    let mut results = Vec::with_capacity(omegas.len());
    for &omega in omegas {
        let omega_squared = omega * omega;
        let mut tensor = [[0.0; 3]; 3];
        let mut report = ResponseReport::new();
        for kappa in 0..3 {
            let rhs = project_occ_virt(&propagator, &field_ops[kappa])?.scaled(-1.0);
            let solution = {
                let state = &generated.electronic_state;
                let potential = &mut generated.scc_potential;
                let mut solver_kernel = |dp: &Density<f64>| -> Result<Density<f64>> {
                    let dp_ao = dp.single()?;
                    let mut image =
                        cpscf_analytic_kernel_apply(state, potential, scf_options, dp_ao)?;
                    // ω = 0 SKIPS the term (rather than adding an exact zero),
                    // which is what makes the static limit bit-identical.
                    if omega_squared != 0.0 {
                        match &odd {
                            Some(odd) => image.add_assign(
                                &odd.frequency_shift_ao(omega_squared, &[dp_ao])?[0],
                            )?,
                            None => image.add_assign(&frequency_shift_ao(
                                &sc,
                                &sc_t,
                                &scale,
                                omega_squared,
                                dp_ao,
                            )?)?,
                        }
                    }
                    Ok(Density::restricted(image))
                };
                solver::solve(
                    &response_system,
                    &mut solver_kernel,
                    &Amplitude::from_ov_matrices(&response_system, &[&rhs])?,
                    &frequency_label(kappa, omega),
                    config,
                )?
            };
            report.absorb(&solution);
            let u = solution
                .amplitudes
                .to_ov_matrices(&response_system)?
                .remove(0);
            let dp = propagator.amplitudes_to_ao_density(&u)?;
            for (lambda, op) in field_ops.iter().enumerate() {
                tensor[lambda][kappa] = -trace_dot(&dp, op);
            }
        }
        report.emit();
        results.push(finish(omega, omega_1, tensor, report)?);
    }
    Ok(results)
}

/// The per-state objects of every OPEN-SHELL paired solve of Eq. (4): the
/// two UCPHF propagators (`f = 1`), the unified response system over the stacked
/// `(α, β)` amplitude, the converged spin densities the coupled kernel is
/// taken about, and each channel's MO scaffolding of the `−ω²Δ⁻¹` shift.
///
/// ONE construction for `α(ω)` ([`dynamic_polarizability`]'s open-shell
/// arm), the per-channel legs of the magneto-optical response
/// (`unrestricted_dynamic_legs`) and the open-shell `β(ω)` / `γ(ω)` legs
/// (`response::dynamic_open_shell`, theory §24.11): three consumers of one
/// solve, so a convention fix cannot land on one copy only.
pub(crate) struct UnrestrictedPaired {
    /// `[α, β]` propagators.
    pub system: UcphfSystem,
    /// The the unified response system over the stacked amplitude.
    pub response_system: ResponseSystem<f64>,
    /// The converged `[P^α, P^β]`.
    pub base: [Matrix; 2],
    /// `S·C^σ`.
    pub sc: [Matrix; 2],
    /// `(S·C^σ)ᵀ`.
    pub sc_t: [Matrix; 2],
    /// [`frequency_shift_scale`] of each channel.
    pub scale: [Matrix; 2],
}

impl UnrestrictedPaired {
    /// Build from a converged UNRESTRICTED state.
    ///
    /// # Errors
    /// A missing per-spin object on the state (a restricted state), or a
    /// non-positive gap in either channel.
    pub(crate) fn from_state(generated: &GeneratedScfState) -> Result<Self> {
        let state = &generated.electronic_state;
        let overlap = state.overlap.as_ref().ok_or_else(|| missing("overlap"))?;
        let base_alpha = state
            .alpha_density
            .as_ref()
            .ok_or_else(|| missing("alpha density"))?
            .clone();
        let base_beta = state
            .beta_density
            .as_ref()
            .ok_or_else(|| missing("beta density"))?
            .clone();
        let system = UcphfSystem::from_converged(
            state
                .alpha_fock
                .as_ref()
                .ok_or_else(|| missing("alpha Fock"))?,
            state
                .beta_fock
                .as_ref()
                .ok_or_else(|| missing("beta Fock"))?,
            overlap,
            state
                .alpha_electron_count
                .ok_or_else(|| missing("alpha electron count"))?,
            state
                .beta_electron_count
                .ok_or_else(|| missing("beta electron count"))?,
        )?;
        let response_system = ResponseSystem::molecular_unrestricted(&system)?;
        let sc_alpha = overlap.mul(&system.alpha.orbital_coefficients)?;
        let sc_beta = overlap.mul(&system.beta.orbital_coefficients)?;
        let sc_alpha_t = sc_alpha.transpose();
        let sc_beta_t = sc_beta.transpose();
        let scale_alpha = frequency_shift_scale(&system.alpha)?;
        let scale_beta = frequency_shift_scale(&system.beta)?;
        Ok(Self {
            system,
            response_system,
            base: [base_alpha, base_beta],
            sc: [sc_alpha, sc_beta],
            sc_t: [sc_alpha_t, sc_beta_t],
            scale: [scale_alpha, scale_beta],
        })
    }

    /// ONE coupled two-spin paired solve `[(A+B) − ω²Δ⁻¹]Z = −V` for the
    /// spin-free AO operator `operator` (`V^σ` its occ–virt block in channel
    /// `σ`'s MO basis), with the shift SKIPPED at `ω = 0` (so the static
    /// solve is the UCPHF one operation for operation). Returns the solution
    /// (for the convergence report) and `[Z^α, Z^β]` in the square MO
    /// layout.
    ///
    /// # Errors
    /// Whatever the kernel or the solver refuses (an `ω` at or above the
    /// lowest excitation makes the operator indefinite and the solver
    /// refuse; the caller owns the resonance test).
    pub(crate) fn solve(
        &self,
        generated: &mut GeneratedScfState,
        scf_options: &GeneratedScfOptions,
        operator: &Matrix,
        omega: f64,
        label: &str,
        config: &ResponseSolverConfig,
    ) -> Result<(ResponseSolution<f64>, [Matrix; 2])> {
        self.solve_with(generated, scf_options, operator, omega, label, config, None)
    }

    /// [`Self::solve`] with an optional time-odd exchange operator: with
    /// `Some(odd)` the shift is `−ω² (Δ + K⁻)⁻¹` instead of `−ω² Δ⁻¹`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn solve_with(
        &self,
        generated: &mut GeneratedScfState,
        scf_options: &GeneratedScfOptions,
        operator: &Matrix,
        omega: f64,
        label: &str,
        config: &ResponseSolverConfig,
        odd: Option<&super::time_odd_exchange::TimeOddExchange>,
    ) -> Result<(ResponseSolution<f64>, [Matrix; 2])> {
        let omega_squared = omega * omega;
        let rhs = SpinPair {
            alpha: project_occ_virt(&self.system.alpha, operator)?,
            beta: project_occ_virt(&self.system.beta, operator)?,
        }
        .scaled(-1.0);
        let solution = {
            let state = &generated.electronic_state;
            let potential = &mut generated.scc_potential;
            let mut solver_kernel = |dp: &Density<f64>| -> Result<Density<f64>> {
                let (da, db) = dp.pair()?;
                let (mut ka, mut kb) = ucphf_analytic_kernel_apply(
                    state,
                    potential,
                    scf_options,
                    &self.base[0],
                    &self.base[1],
                    da,
                    db,
                )?;
                if omega_squared != 0.0 && let Some(odd) = odd {
                    let shift = odd.frequency_shift_ao(omega_squared, &[da, db])?;
                    ka.add_assign(&shift[0])?;
                    kb.add_assign(&shift[1])?;
                } else if omega_squared != 0.0 {
                    ka.add_assign(&frequency_shift_ao(
                        &self.sc[0],
                        &self.sc_t[0],
                        &self.scale[0],
                        omega_squared,
                        da,
                    )?)?;
                    kb.add_assign(&frequency_shift_ao(
                        &self.sc[1],
                        &self.sc_t[1],
                        &self.scale[1],
                        omega_squared,
                        db,
                    )?)?;
                }
                Ok(Density::unrestricted(ka, kb))
            };
            solver::solve(
                &self.response_system,
                &mut solver_kernel,
                &Amplitude::from_ov_matrices(&self.response_system, &[&rhs.alpha, &rhs.beta])?,
                label,
                config,
            )?
        };
        let amplitudes: [Matrix; 2] = solution
            .amplitudes
            .to_ov_matrices(&self.response_system)?
            .try_into()
            .map_err(|_| missing("two spin amplitude blocks"))?;
        Ok((solution, amplitudes))
    }
}

/// Open-shell `α(ω)`: the same Eq. (4), over the coupled `α ⊕ β` amplitude.
///
/// `(A−B) = Δ` stays diagonal (the frozen convention removes the
/// antisymmetric sector in both spin channels), and the UCPHF operator is
/// `(A+B)` of the unrestricted RPA by the same density-normalization argument
/// as the closed-shell case — `δP_σ` carries `f = 1` there, and
/// `rpa::rpa_excitations_engine_uhf` builds `(A+B) = Δ + 2·𝒦_ov` from the
/// half-weighted symmetric transition density.
fn unrestricted_frequencies(
    generated: &mut GeneratedScfState,
    scf_options: &GeneratedScfOptions,
    config: &ResponseSolverConfig,
    omegas: &[f64],
    omega_1: f64,
    time_odd: Option<&DynamicPolarizabilityOptions>,
) -> Result<Vec<DynamicPolarizability>> {
    let density_total = generated
        .electronic_state
        .density
        .as_ref()
        .ok_or_else(|| missing("converged density"))?
        .clone();
    let field_ops = field_coupling_operators(&mut generated.scc_potential, &density_total)?;
    let paired = UnrestrictedPaired::from_state(generated)?;
    let (odd, omega_1) = match time_odd {
        None => (None, omega_1),
        Some(dynamic) => {
            let odd =
                super::time_odd_exchange::TimeOddExchange::unrestricted(generated, &paired.system)?;
            let omega_1 = super::time_odd_exchange::unrestricted_lowest_excitation(
                generated,
                scf_options,
                &paired,
                &odd,
                dynamic,
            )?;
            for &omega in omegas {
                refuse_resonant(omega, omega_1, dynamic.near_resonance_window)?;
            }
            (Some(odd), omega_1)
        }
    };

    let mut results = Vec::with_capacity(omegas.len());
    for &omega in omegas {
        let mut tensor = [[0.0; 3]; 3];
        let mut report = ResponseReport::new();
        for kappa in 0..3 {
            let (solution, [alpha_u, beta_u]) = paired.solve_with(
                generated,
                scf_options,
                &field_ops[kappa],
                omega,
                &frequency_label(kappa, omega),
                config,
                odd.as_ref(),
            )?;
            report.absorb(&solution);
            let dp = paired.system.amplitudes_to_ao_densities(&SpinPair {
                alpha: alpha_u,
                beta: beta_u,
            })?;
            let mut dp_total = dp.alpha.clone();
            dp_total.add_assign(&dp.beta)?;
            for (lambda, op) in field_ops.iter().enumerate() {
                tensor[lambda][kappa] = -trace_dot(&dp_total, op);
            }
        }
        report.emit();
        results.push(finish(omega, omega_1, tensor, report)?);
    }
    Ok(results)
}

/// One spin channel's paired field legs at a frequency (see
/// `unrestricted_dynamic_legs`).
#[derive(Clone, Debug)]
pub struct DynamicChannelLegs {
    /// The channel's MO coefficients `C^σ`.
    pub orbital_coefficients: Matrix,
    /// The channel's orbital energies.
    pub orbital_energies: Vec<f64>,
    /// Occupied and virtual MO indices.
    pub occupied: Vec<usize>,
    pub virtuals: Vec<usize>,
    /// `Z^σ_κ = (X+Y)/2` per field axis, in the square MO layout (`vo` block).
    pub z: [Matrix; 3],
    /// `δP^σ_κ(Z)`, the channel's symmetric first-order AO density.
    pub density: [Matrix; 3],
    /// `𝔉^σ_κ = C^σᵀ(h_κ + K^σ[δP(Z)])C^σ`, the full first-order field Fock
    /// (the coupled kernel of both channels' `Z` densities inside; even in
    /// `ω`, theory §33.7.2).
    pub fock_mo: [Matrix; 3],
}

/// The paired Casida field response of a collinear open shell at one
/// frequency, per channel — the objects an assembly needs beyond `α(ω)`
/// itself (the magneto-optical response, theory §33.7): `Z = (X+Y)/2` per channel from the
/// SAME two-block paired solve `unrestricted_frequencies` runs, and the
/// first-order field Fock per channel. The odd half `D = ωΔ⁻¹Z` is closed
/// form (33.18) and is left to the consumer, which also owns the resonance
/// test (this function solves at whatever `ω` it is given).
#[derive(Clone, Debug)]
pub struct UnrestrictedDynamicLegs {
    /// `[α, β]`.
    pub channels: [DynamicChannelLegs; 2],
    /// `ω` (Eh).
    pub omega: f64,
    /// Every paired solve converged.
    pub converged: bool,
    /// Largest relative residual over the three axis solves.
    pub max_residual: f64,
    /// Every `WARNING [cpscf]` line.
    pub warnings: Vec<String>,
}

/// [`UnrestrictedDynamicLegs`] of `generated` at `omega` (module docs of
/// [`dynamic_polarizability`] for the paired form; per channel `f = 1`).
///
/// # Errors
/// A restricted reference, a missing channel object, a non-positive gap, and
/// whatever the paired solve refuses (an `ω` at or above the lowest
/// excitation makes the operator indefinite and the solver refuse; the
/// consumer is expected to have tested the resonance first).
pub(crate) fn unrestricted_dynamic_legs(
    generated: &mut GeneratedScfState,
    scf_options: &GeneratedScfOptions,
    config: &ResponseSolverConfig,
    omega: f64,
) -> Result<UnrestrictedDynamicLegs> {
    if generated.electronic_state.alpha_density.is_none() {
        return Err(GxtbError::InvalidInput(
            "the unrestricted dynamic field legs need a collinear OPEN-SHELL reference; this \
             state is restricted"
                .to_string(),
        ));
    }
    refuse_smeared_reference(
        &generated.electronic_state,
        "the unrestricted paired field legs at a frequency",
    )?;
    let density_total = generated
        .electronic_state
        .density
        .as_ref()
        .ok_or_else(|| missing("converged density"))?
        .clone();
    let field_ops = field_coupling_operators(&mut generated.scc_potential, &density_total)?;
    let paired = UnrestrictedPaired::from_state(generated)?;
    let UnrestrictedPaired {
        system,
        base: [base_alpha, base_beta],
        ..
    } = &paired;
    let mut report = ResponseReport::new();
    let mut z_alpha: Vec<Matrix> = Vec::with_capacity(3);
    let mut z_beta: Vec<Matrix> = Vec::with_capacity(3);
    let mut dp_alpha: Vec<Matrix> = Vec::with_capacity(3);
    let mut dp_beta: Vec<Matrix> = Vec::with_capacity(3);
    for kappa in 0..3 {
        let (solution, [alpha_u, beta_u]) = paired.solve(
            generated,
            scf_options,
            &field_ops[kappa],
            omega,
            &frequency_label(kappa, omega),
            config,
        )?;
        report.absorb(&solution);
        let dp = system.amplitudes_to_ao_densities(&SpinPair {
            alpha: alpha_u.clone(),
            beta: beta_u.clone(),
        })?;
        z_alpha.push(alpha_u);
        z_beta.push(beta_u);
        dp_alpha.push(dp.alpha);
        dp_beta.push(dp.beta);
    }
    // The first-order field Fock per channel: the coupled kernel of both
    // channels' Z densities (the frequency shift belongs to the operator
    // that was inverted, not to the Fock the assembly contracts).
    let mut fock_alpha: Vec<Matrix> = Vec::with_capacity(3);
    let mut fock_beta: Vec<Matrix> = Vec::with_capacity(3);
    for kappa in 0..3 {
        let (ka, kb) = ucphf_analytic_kernel_apply(
            &generated.electronic_state,
            &mut generated.scc_potential,
            scf_options,
            base_alpha,
            base_beta,
            &dp_alpha[kappa],
            &dp_beta[kappa],
        )?;
        let mut fa = field_ops[kappa].clone();
        fa.add_assign(&ka)?;
        let mut fb = field_ops[kappa].clone();
        fb.add_assign(&kb)?;
        fock_alpha.push(system.alpha.fock_to_mo(&fa)?);
        fock_beta.push(system.beta.fock_to_mo(&fb)?);
    }
    let channel = |prop: &OccVirtResponsePropagator,
                   z: Vec<Matrix>,
                   density: Vec<Matrix>,
                   fock: Vec<Matrix>|
     -> Result<DynamicChannelLegs> {
        let into3 = |v: Vec<Matrix>, what: &str| -> Result<[Matrix; 3]> {
            v.try_into()
                .map_err(|_| missing(&format!("three {what} blocks")))
        };
        Ok(DynamicChannelLegs {
            orbital_coefficients: prop.orbital_coefficients.clone(),
            orbital_energies: prop.orbital_energies.clone(),
            occupied: prop.occupied_indices(),
            virtuals: prop.virtual_indices(),
            z: into3(z, "Z")?,
            density: into3(density, "density")?,
            fock_mo: into3(fock, "Fock")?,
        })
    };
    let alpha = channel(&system.alpha, z_alpha, dp_alpha, fock_alpha)?;
    let beta = channel(&system.beta, z_beta, dp_beta, fock_beta)?;
    Ok(UnrestrictedDynamicLegs {
        channels: [alpha, beta],
        omega,
        converged: report.converged,
        max_residual: report.max_residual,
        warnings: report.warnings,
    })
}

/// Assemble one frequency's result, refusing a non-finite tensor.
fn finish(
    omega: f64,
    omega_1: f64,
    tensor: [[f64; 3]; 3],
    report: ResponseReport,
) -> Result<DynamicPolarizability> {
    for (lambda, row) in tensor.iter().enumerate() {
        for (kappa, value) in row.iter().enumerate() {
            if !value.is_finite() {
                return Err(GxtbError::InvalidInput(format!(
                    "dynamic polarizability at ω = {omega} Eh: α[{lambda}][{kappa}] = {value} is \
                     not finite; refusing to return the tensor"
                )));
            }
        }
    }
    Ok(DynamicPolarizability {
        omega,
        tensor,
        tensor_imaginary: None,
        damping: None,
        regime: if omega == 0.0 {
            PolarizabilityRegime::Isothermal
        } else {
            PolarizabilityRegime::Collisionless
        },
        lowest_excitation: omega_1,
        max_cg_residual: report.max_residual,
        iterations: report.iterations,
        converged: report.converged,
        provenance: report.provenance(),
        warnings: report.warnings,
    })
}

/// The RPA spectrum with field-operator transition moments (the
/// sum-over-states reference route, [`RpaFieldSpectrum`]).
///
/// `n_states` roots are converged; pass `usize::MAX` for the COMPLETE
/// spectrum (it is clamped to the dimension of the occupied–virtual space,
/// and `complete` then reports `true`). Only the singlet channel is
/// available for a closed-shell reference: triplets carry no electric-dipole
/// transition moment, so they are not poles of `α(ω)`.
pub fn rpa_field_spectrum(
    generated: &mut GeneratedScfState,
    scf_options: &GeneratedScfOptions,
    n_states: usize,
    dynamic: &DynamicPolarizabilityOptions,
) -> Result<RpaFieldSpectrum> {
    super::polarizability::require_molecular_polarizability(
        &generated.scc_potential.molecule,
        "the RPA electric-field response used by the dynamic polarizability",
    )?;
    dynamic.validate()?;
    refuse_smeared_reference(
        &generated.electronic_state,
        "the RPA spectrum behind the frequency-dependent polarizability alpha(omega)",
    )?;
    let density_total = generated
        .electronic_state
        .density
        .as_ref()
        .ok_or_else(|| missing("converged density"))?
        .clone();
    let field_ops = field_coupling_operators(&mut generated.scc_potential, &density_total)?;
    if generated.electronic_state.alpha_density.is_some() {
        unrestricted_spectrum(generated, scf_options, n_states, dynamic, &field_ops)
    } else {
        restricted_spectrum(generated, scf_options, n_states, dynamic, &field_ops)
    }
}

/// Davidson controls for a spectrum of `n_states` roots out of `dim`.
fn excitation_engine(
    n_states: usize,
    dim: usize,
    dynamic: &DynamicPolarizabilityOptions,
) -> TdaEngineOptions {
    let wanted = n_states.clamp(1, dim.max(1));
    TdaEngineOptions {
        n_states: wanted,
        tolerance: dynamic.excitation_tolerance,
        max_iterations: dynamic.excitation_max_iterations,
        // The complete-spectrum case needs room for the whole space plus the
        // block buffer, or the subspace collapses before it can span it.
        max_subspace: (8 * wanted.max(4)).max(48).max(dim + 8),
        block_buffer: 3,
        include_antisym_exchange: false,
    }
}

fn restricted_spectrum(
    generated: &mut GeneratedScfState,
    scf_options: &GeneratedScfOptions,
    n_states: usize,
    dynamic: &DynamicPolarizabilityOptions,
    field_ops: &[Matrix; 3],
) -> Result<RpaFieldSpectrum> {
    let state = &generated.electronic_state;
    let overlap = state.overlap.as_ref().ok_or_else(|| missing("overlap"))?;
    let fock = state.fock.as_ref().ok_or_else(|| missing("Fock"))?;
    let electrons = state
        .electron_count
        .ok_or_else(|| missing("electron count"))?;
    let propagator =
        OccVirtResponsePropagator::from_converged_restricted(fock, overlap, electrons)?;
    let space = OvSpace::from_propagator(&propagator);
    let dim = space.dim();
    let engine = excitation_engine(n_states, dim, dynamic);
    let solution = {
        let state = &generated.electronic_state;
        rpa_excitations_engine(
            state,
            &mut generated.scc_potential,
            scf_options,
            &propagator,
            TdSpin::Singlet,
            &engine,
        )?
        .0
    };
    let mut field_ov = Vec::with_capacity(3);
    for op in field_ops.iter() {
        field_ov.push(space.flatten(&project_occ_virt(&propagator, op)?));
    }
    // √2: the spin-adaptation factor of a closed-shell singlet transition
    // moment (the same factor `response::mod` puts on `transition_dipole`).
    Ok(spectrum_from_roots(
        &solution,
        &field_ov,
        std::f64::consts::SQRT_2,
        dim,
    ))
}

fn unrestricted_spectrum(
    generated: &mut GeneratedScfState,
    scf_options: &GeneratedScfOptions,
    n_states: usize,
    dynamic: &DynamicPolarizabilityOptions,
    field_ops: &[Matrix; 3],
) -> Result<RpaFieldSpectrum> {
    let state = &generated.electronic_state;
    let overlap = state.overlap.as_ref().ok_or_else(|| missing("overlap"))?;
    let base_alpha = state
        .alpha_density
        .as_ref()
        .ok_or_else(|| missing("alpha density"))?
        .clone();
    let base_beta = state
        .beta_density
        .as_ref()
        .ok_or_else(|| missing("beta density"))?
        .clone();
    let system = UcphfSystem::from_converged(
        state
            .alpha_fock
            .as_ref()
            .ok_or_else(|| missing("alpha Fock"))?,
        state
            .beta_fock
            .as_ref()
            .ok_or_else(|| missing("beta Fock"))?,
        overlap,
        state
            .alpha_electron_count
            .ok_or_else(|| missing("alpha electron count"))?,
        state
            .beta_electron_count
            .ok_or_else(|| missing("beta electron count"))?,
    )?;
    let alpha_space = OvSpace::from_propagator(&system.alpha);
    let beta_space = OvSpace::from_propagator(&system.beta);
    let dim = alpha_space.dim() + beta_space.dim();
    let engine = excitation_engine(n_states, dim, dynamic);
    let solution = {
        let state = &generated.electronic_state;
        rpa_excitations_engine_uhf(
            state,
            &mut generated.scc_potential,
            scf_options,
            &system,
            &base_alpha,
            &base_beta,
            &engine,
        )?
        .0
    };
    let mut field_ov = Vec::with_capacity(3);
    for op in field_ops.iter() {
        let mut flat = alpha_space.flatten(&project_occ_virt(&system.alpha, op)?);
        flat.extend(beta_space.flatten(&project_occ_virt(&system.beta, op)?));
        field_ov.push(flat);
    }
    // No √2: the spin-orbital sum already runs over both channels.
    Ok(spectrum_from_roots(&solution, &field_ov, 1.0, dim))
}

/// `μ_I = factor · ⟨X+Y|_I V` per root, in the flat ov layout.
fn spectrum_from_roots(
    solution: &RpaSolution,
    field_ov: &[Vec<f64>],
    factor: f64,
    dim: usize,
) -> RpaFieldSpectrum {
    let mut omegas = Vec::with_capacity(solution.roots.len());
    let mut moments = Vec::with_capacity(solution.roots.len());
    for root in &solution.roots {
        let mut moment = [0.0_f64; 3];
        for (axis, operator) in field_ov.iter().enumerate() {
            let mut acc = 0.0;
            for (k, value) in operator.iter().enumerate() {
                acc += root.xpy[k] * value;
            }
            moment[axis] = factor * acc;
        }
        omegas.push(root.omega);
        moments.push(moment);
    }
    RpaFieldSpectrum {
        complete: omegas.len() == dim,
        dimension: dim,
        omegas,
        moments,
        max_residual: solution.max_residual,
    }
}

/// The name a warning of this solve carries: the field axis and the
/// frequency, so a §2.2 warning line says WHICH `α(ω)` component is loose.
fn frequency_label(axis: usize, omega: f64) -> String {
    format!(
        "{} @ ω = {omega:.6} Eh",
        PerturbationId::ElectricField { axis }
    )
}

/// `Tr(A B)` for symmetric AO matrices (elementwise dot) — the static
/// module's contraction, so the two tensors agree operation for operation.
fn trace_dot(a: &Matrix, b: &Matrix) -> f64 {
    let (a, b) = (a.data(), b.data());
    debug_assert_eq!(a.len(), b.len());
    let mut acc = 0.0;
    for i in 0..a.len().min(b.len()) {
        acc += a[i] * b[i];
    }
    acc
}

fn missing(what: &str) -> GxtbError {
    GxtbError::InvalidInput(format!(
        "the frequency-dependent polarizability requires the {what} on the converged state"
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::calculator::GxtbCalculator;
    use crate::molecule::{Atom, Molecule};
    use crate::parameters::ParameterStore;

    fn water() -> Molecule {
        Molecule::new(
            vec![
                Atom {
                    atomic_number: 8,
                    position: [0.0, 0.0, -0.143225],
                },
                Atom {
                    atomic_number: 1,
                    position: [0.0, 1.489554, 1.136548],
                },
                Atom {
                    atomic_number: 1,
                    position: [0.0, -1.489554, 1.136548],
                },
            ],
            0,
        )
        .expect("water molecule")
    }

    fn water_state() -> (GeneratedScfState, GeneratedScfOptions) {
        let calculator =
            GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"));
        let mut options = GeneratedScfOptions::default();
        options.include_derivative_buffers = false;
        let generated = calculator
            .generate_scf_state(&water(), options.clone())
            .expect("water SCF");
        (generated, options)
    }

    /// The refusal gate itself, on pure numbers: at/above `ω₁`, inside the
    /// window, and admissible just outside it.
    #[test]
    fn the_resonance_gate_refuses_at_and_below_the_first_root() {
        let omega_1 = 0.3_f64;
        let window = 1.0e-2;
        for omega in [omega_1, omega_1 + 0.01, 2.0 * omega_1] {
            let message = match refuse_resonant(omega, omega_1, window) {
                Err(GxtbError::InvalidInput(message)) => message,
                other => panic!("expected a typed refusal at ω = {omega}, got {other:?}"),
            };
            assert!(message.contains("0.300000"), "{message}");
        }
        let message = match refuse_resonant(omega_1 - 0.5 * window, omega_1, window) {
            Err(GxtbError::InvalidInput(message)) => message,
            other => panic!("expected a near-resonance refusal, got {other:?}"),
        };
        assert!(message.contains("near-resonant window"), "{message}");
        refuse_resonant(omega_1 - 2.0 * window, omega_1, window).expect("outside the window");
        refuse_resonant(0.0, omega_1, window).expect("the static limit is always admissible");
    }

    /// design §10 (dynamic polarizability) / §2.2 the linear-kernel trait: with the up-front gate BYPASSED, a frequency
    /// above `ω₁` makes `(A+B) − ω²Δ⁻¹` indefinite, and the solver's own
    /// `⟨p, Ap⟩_g < 0` curvature check (`IndefiniteStrategy::Refuse`) is what
    /// refuses — a typed error, never a number of the wrong sign.
    ///
    /// This is the backstop the public entry point can never reach, so it is
    /// tested here rather than in `tests/dynamic_polarizability.rs`.
    #[test]
    fn above_the_first_root_the_curvature_check_refuses() {
        let (mut generated, options) = water_state();
        let dynamic = DynamicPolarizabilityOptions::default();
        let spectrum = rpa_field_spectrum(&mut generated, &options, 1, &dynamic)
            .expect("lowest RPA excitation");
        let omega_1 = spectrum.omegas[0];
        let omega = omega_1 + 0.05;
        // The gate the public entry point applies (asserted so that this test
        // cannot silently become a test of an admissible frequency).
        assert!(refuse_resonant(omega, omega_1, dynamic.near_resonance_window).is_err());
        let error = solve_frequencies(
            &mut generated,
            &options,
            &ResponseSolverConfig::default(),
            &[omega],
            omega_1,
            None,
        )
        .expect_err("an indefinite operator must be refused, not solved");
        let GxtbError::InvalidInput(message) = &error else {
            panic!("expected InvalidInput, got {error:?}");
        };
        assert!(
            message.contains("curvature") || message.contains("diverged"),
            "ω₁ = {omega_1}, ω = {omega}: the refusal names neither the curvature nor a \
             divergence: {message}"
        );
        eprintln!(
            "dynamic polarizability indefinite refusal at ω = {omega:.6} Eh (ω₁ = {omega_1:.6} Eh): {message}"
        );
    }
}
