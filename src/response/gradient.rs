// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Analytic excited-state gradients — closed-shell TDA/RPA (singlet AND
//! triplet) and open-shell UHF-TDA/UHF-RPA — by the Furche–Ahlrichs auxiliary-
//! functional method (DFTBaby App. B structure) composed from EXISTING
//! machinery:
//!
//! - the Z-vector equation `(A+B) Z = −Q/2` is solved with the production
//!   CPHF CG (`crate::hessian::cpscf::solve_cphf`) — the CPHF operator IS
//!   the spin-adapted singlet `(A+B)` (THEORY.md §5),
//! - the geometry contractions reuse the fully-analytic Fock geometry
//!   derivatives `F_R = ∂²E/∂P∂R`
//!   (`crate::hessian::fock_geometry::analytic_fock_geometry_derivatives_all`,
//!   which derives every charge/multipole descriptor from the PASSED density),
//! - the kernel-geometry term `∂⟨D_s,𝒦[D_s]⟩/∂R = 2·⟨∂³E/∂P²∂R[D_s], D_s⟩`
//!   is the density-direction derivative of `F_R`: a central difference of the
//!   analytic `F_R` at `P ± ε·D_s` (exact for the polynomial charge orders,
//!   like every CPSCF kernel gate),
//! - the third-derivative "g term" `g[D_s,D_s] = ∂²F/∂P²[D_s,D_s]` is the
//!   second density-direction difference of the production nonlinear Fock
//!   (exact through the quartic charge terms; D4 error O(ε²)).
//!
//! ## Working equations (frozen conventions; THEORY.md §5)
//!
//! With `V⁺ = X+Y`, `V⁻ = X−Y` (TDA: both `= X`), one-sided AO
//! `D̃ = C_v V⁺ C_oᵀ`, `D_s = Sym D̃`, and `𝒦 = 𝒦^S` (spin-adapted kernel):
//!
//! ```text
//!   ω = Σ_ai Δε_ai (V⁺² + V⁻²)/2 + ⟨D_s, 𝒦[D_s]⟩
//!   T_ab = ½Σ_i (V⁺_ai V⁺_bi + V⁻_ai V⁻_bi),  T_ij = −½Σ_a (V⁺ V⁺ + V⁻ V⁻)
//!   Q_ai = 4[Cᵀ K_rest[T_ao] C]_ai + 2[K̂_vv V⁺ − V⁺ K̂_oo]_ai + 8[Cᵀ G2 C]_ai
//!   (A+B) Z = −Q/2                       (K̂ = 𝒦[D_s] in MO, G2 = g[D_s,D_s])
//!   G_C  = 2 F C T̃ + 2 K_rest[T_ao] C n
//!        + 2 K̂ C (X̃+X̃ᵀ) + 4 G2 C n
//!        + 2 F C (Ẑ+Ẑᵀ) + 4 K_rest[Z_s] C n
//!   W    = ½ Sym(Cᵀ G_C),  W_ao = C W Cᵀ
//!   dω/dR_a = ⟨T_ao + 2 Sym(C Ẑ Cᵀ), F_R,a⟩ − ⟨W_ao, S_R,a⟩
//!           + ⟨∂F_R,a/∂P[D_s], D_s⟩      (analytic: restricted_g_matrix
//!                                          + kernel_geometry — the historic
//!                                          density-direction FD is test-only)
//! ```
//!
//! (`n` = occupation diagonal, `T̃/X̃/Ẑ` = full-MO embeddings of `T`, `V⁺`,
//! `Z`.) Every factor above is pinned by the finite-difference gradient tests.
//!
//! ## The TRIPLET sector (closed-shell reference)
//!
//! Identical bookkeeping with THREE substitutions, and nothing else:
//!
//! ```text
//!   K̂   = 𝒦^T[D_s]                 (kernel::apply_triplet_kernel — the W-spin
//!                                    magnetization leg, present whenever
//!                                    `potential.spin_coupling` is Some, plus
//!                                    the same-spin direct exchange)
//!   G2  = g^T[D_s,D_s] = 2·vsh(D_s) (third_derivative::triplet_g_matrix — the
//!                                    ONLY base-density dependence 𝒦^T has is
//!                                    the exchange λ(q) chain; W is a parameter
//!                                    table and every charge leg is absent)
//!   c_R = ∂⟨D_s,𝒦^T[D_s]⟩/∂R        (kernel_geometry::spin_coupling_geometry_gradient
//!                                    at (P/2,P/2) with (+D_s,−D_s), halved)
//! ```
//!
//! The Z-vector, `K_rest[T_ao]`, `K_rest[Z_s]`, `W` and the `F_R`/`S_R`
//! contractions are the SINGLET ones unchanged: `T` and `Z` are charge-type
//! (spin-symmetric) densities, so the ground-state relaxation of a triplet
//! root is a closed-shell CPHF. (`T^β = T^α` and `Z^β = Z^α` because both are
//! QUADRATIC in the amplitudes, whose triplet spin structure is `X^β = −X^α`.)
//!
//! ## The open-shell sector (UHF-TDA and UHF-RPA)
//!
//! The same Lagrangian at per-spin occupation `n = 1`
//! (`uhf_excitation_gradient_from_state`); with `σ ∈ {α,β}`, `K^σ` the
//! coupled UCPHF kernel and `g^σ` its second density-direction derivative,
//! `V^σ ≡ V⁺^σ` the property vector and `V⁻^σ = V⁺^σ` (TDA) or
//! `V⁻^σ = ω·(Δε^σ)⁻¹·V⁺^σ` (RPA — the UHF Casida driver's own premise,
//! `(A−B) = Δε` diagonal over the combined `α ⊕ β` space, because every
//! kernel channel acts on the SYMMETRIC part of each spin's transition
//! density):
//!
//! ```text
//!   T^σ_ab = ½Σ_i (V⁺^σ_ai V⁺^σ_bi + V⁻^σ_ai V⁻^σ_bi),
//!   T^σ_ij = −½Σ_a (V⁺^σ_ai V⁺^σ_aj + V⁻^σ_ai V⁻^σ_aj)
//!   Q^σ_ai = 2[C^σᵀ(K^σ[T^α,T^β] + g^σ[D,D])C^σ]_ai
//!          + 2[K̂^σ_vv V^σ − V^σ K̂^σ_oo]_ai            (K̂^σ = K^σ[D^α_s,D^β_s])
//!   (A+B)^UHF Z = −Q/2                                  (solver::molecular_unrestricted)
//!   G_C^σ = 2 F^σ C^σ T̃^σ + 2 K^σ[T] C^σ n + 2 K̂^σ C^σ (X̃^σ+X̃^σᵀ)
//!         + 2 g^σ C^σ n + 2 F^σ C^σ (Ẑ^σ+Ẑ^σᵀ) + 4 K^σ[Z_s] C^σ n
//!   dω/dR_a = Σ_σ⟨T^σ_ao + 2Sym(C^σ_v Ẑ^σ C^σᵀ_o), F^σ_R,a⟩ − Σ_σ⟨W^σ_ao, S_R,a⟩
//!           + ∂(Σ_σ⟨D^σ, K^σ[D]⟩)/∂R
//! ```
//!
//! Each factor is the `n`-general form of the closed-shell one: at
//! `P^σ = P/2`, `X^σ = X/√2` (the closed-shell singlet embedding) the two
//! assemblies agree term by term, and the tests assert that numerically
//! against BOTH the singlet and the triplet restricted gradients, for TDA
//! and for RPA. The RPA arm differs from the TDA one ONLY in `T^σ` (the
//! `V⁻V⁻` half); `D^σ_s`, `K̂^σ`, `Q^σ`, `G_C^σ` and the kernel-geometry
//! leg read `V⁺^σ` alone, exactly as the closed-shell RPA assembly does.

use crate::calculator::GxtbCalculator;
use crate::error::{GxtbError, Result};
#[cfg(test)]
use crate::hessian::cpscf::solve_cphf;
use crate::hessian::cpscf::{OccVirtResponsePropagator, cpscf_analytic_kernel_apply};
use crate::hessian::cpscf_uhf::{UcphfSystem, ucphf_analytic_kernel_apply};
use crate::hessian::fock_geometry::{
    analytic_fock_geometry_contractions, analytic_spin_fock_geometry_derivatives,
};
use crate::integrals::{GeneratedScfOptions, GeneratedScfState};
use crate::matrix::Matrix;
use crate::molecule::Molecule;

use super::excited_geometry::{LagrangianDirections, LagrangianFunctional, spin_split_state};
use super::kernel::{apply_singlet_kernel, apply_triplet_kernel, split_symmetric_antisymmetric};
use super::solver::{self, Amplitude, Density, ResponseReport, ResponseSystem};
use super::tda::OvSpace;
use super::third_derivative::SpinDensities;
use super::{ResponseSolverConfig, TdMethod, TdOptions, TdResult, TdSpin, excitations_from_state};

/// Density-direction step for the `F_R`/`G2` differences (polynomial-exact
/// through the quartic charge orders; D4 remainder O(ε²)).
#[cfg(test)]
const DENSITY_DIRECTION_STEP: f64 = 1.0e-4;

/// Excited-state gradient result (atomic units, Eh/bohr).
#[derive(Clone, Debug)]
pub struct ExcitedStateGradient {
    /// `dω/dR` of the selected state.
    pub excitation_gradient: Vec<[f64; 3]>,
    /// Ground-state gradient + `dω/dR` (the excited-state PES force field).
    pub total_gradient: Vec<[f64; 3]>,
    /// Relative CG residual of the Z-vector solve.
    pub z_residual: f64,
    /// The reference SCF, outer SCC and Z-vector solve converged.
    pub converged: bool,
    /// The GROUND-state FREE energy at this geometry (Eh), from the same SCF
    /// the gradient was built on (`A = E − T·S_el`; at `kt = 0` it is the
    /// plain total energy).
    ///
    /// Carried because the excited-state PES is `E₀ + ω` and its optimizer
    /// needs the value, not only the gradient; re-running the SCF outside to
    /// recover it would double the cost of every step and could land on a
    /// different SCF solution.
    pub ground_energy: f64,
    /// `ω` of the selected state (Eh) — the same number as
    /// `td_result.states[state_index].omega`, repeated so the value and its
    /// gradient travel together.
    pub excitation_energy: f64,
    /// `E₀ + ω` (Eh): the excited-state total energy whose derivative is
    /// [`Self::total_gradient`].
    pub total_energy: f64,
    /// Warnings from the reference SCF and Z-vector solve, also sent to the warning sink.
    pub warnings: Vec<String>,
}

/// Run SCF + TD + Z-vector and return the analytic gradient of excited state
/// `state_index` (0-based) together with the TD spectrum.
///
/// Covers the closed-shell singlet AND triplet TDA/RPA sectors and the
/// open-shell UHF-TDA and UHF-RPA sectors, on a molecule and on a periodic
/// cell (the Γ point of the cell it is given; a k mesh is the supercell that
/// carries it). The antisym-exchange research flag has no gradient.
pub fn excited_state_gradient(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    scf_options: &GeneratedScfOptions,
    td: &TdOptions,
    state_index: usize,
) -> Result<(TdResult, ExcitedStateGradient)> {
    solve_excited_state_gradient(calculator, molecule, scf_options, td, state_index, None)
}

pub(super) type TransitionSelector<'a> =
    dyn FnMut(&GeneratedScfState, Vec<Vec<Matrix>>) -> Result<usize> + 'a;

/// Whether the geometry contractions come from [`LagrangianFunctional`]: in a
/// cell, where the streamed ones see home-image pairs only.
fn reads_the_functional(molecule: &Molecule) -> bool {
    #[cfg(test)]
    if tests::MOLECULES_READ_THE_FUNCTIONAL.get() {
        return true;
    }
    molecule.cell().is_some()
}

/// Choose one physical root before constructing its stationary gradient.
pub(super) fn solve_excited_state_gradient(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    scf_options: &GeneratedScfOptions,
    td: &TdOptions,
    default_index: usize,
    selector: Option<&mut TransitionSelector<'_>>,
) -> Result<(TdResult, ExcitedStateGradient)> {
    if td.include_antisym_exchange {
        return Err(GxtbError::InvalidInput(
            "excited_state_gradient: the antisym-exchange research flag has no gradient"
                .to_string(),
        ));
    }
    let mut options = crate::nn::path::fitted(scf_options, molecule)?;
    options.include_derivative_buffers = true;
    let mut generated = calculator.generate_scf_state(molecule, options.clone())?;
    let unrestricted = generated.electronic_state.alpha_density.is_some();
    let mut ground = calculator.calculate(molecule, &generated.electronic_state)?;
    // The reference surface is the total one. The transition stays on the
    // conductor density that the response solves are built on.
    if crate::solvation::cpcmx_post::requested(&options) {
        let correction = crate::solvation::cpcmx_post::correction(
            calculator,
            molecule,
            &options,
            &mut generated,
            false,
            &ResponseSolverConfig::default(),
        )?;
        ground.energy.solvation += correction.energy;
        for (total, extra) in ground.gradient.iter_mut().zip(correction.gradient) {
            for (total, extra) in total.iter_mut().zip(extra) {
                *total += extra;
            }
        }
    }
    let (td_result, state_index) = if let Some(select) = selector {
        let (result, transitions) =
            super::excitations_with_ao_transitions(&mut generated, &options, td)?;
        let index = select(&generated, transitions)?;
        (result, index)
    } else {
        (
            excitations_from_state(&mut generated, &options, td)?,
            default_index,
        )
    };
    let state = td_result.states.get(state_index).ok_or_else(|| {
        GxtbError::InvalidInput(format!(
            "excited_state_gradient: state {state_index} not converged (have {})",
            td_result.states.len()
        ))
    })?;

    let solver_config = ResponseSolverConfig::default();
    let (excitation_gradient, report) = if unrestricted {
        let reference = UhfReference::from_state(&generated.electronic_state)?;
        uhf_excitation_gradient_from_state(
            calculator,
            molecule,
            &options,
            &mut generated,
            &reference,
            td.method,
            state.omega,
            &state.amplitudes,
            &solver_config,
        )?
    } else {
        excitation_gradient_from_state(
            calculator,
            molecule,
            &options,
            &mut generated,
            td.method,
            td.spin,
            state.omega,
            &state.amplitudes,
            &solver_config,
        )?
    };
    // Forward convergence warnings to the sink and retain them on the result.
    report.emit();
    let reference_converged = generated.scc_converged && generated.scf.converged;
    let mut warnings = report.warnings;
    if !reference_converged {
        let warning =
            "WARNING [scf] the electronic reference of the excited-state gradient did not converge";
        crate::diagnostics::warning_sink::emit(warning);
        warnings.push(warning.into());
    }
    let mut total = ground.gradient.clone();
    for (t, dw) in total.iter_mut().zip(excitation_gradient.iter()) {
        t[0] += dw[0];
        t[1] += dw[1];
        t[2] += dw[2];
    }
    let excitation_energy = state.omega;
    // The FREE energy, not `total()`: at a finite electronic temperature the
    // variational quantity — and therefore the one whose derivative is the
    // gradient beside it — is `A = E − T·S_el`. At `kt = 0` the two are the
    // same number.
    let ground_energy = ground.energy.free_energy();
    Ok((
        td_result,
        ExcitedStateGradient {
            excitation_gradient,
            total_gradient: total,
            z_residual: report.max_residual,
            ground_energy,
            excitation_energy,
            total_energy: ground_energy + excitation_energy,
            converged: reference_converged && report.converged,
            warnings,
        },
    ))
}

/// The pieces of the closed-shell excited-state Lagrangian at its stationary
/// point, exactly as the gradient assembly forms them (module header):
/// the difference density `T`, the symmetric transition density `D_s`, the
/// kernel actions `K̂ = 𝒦[D_s]`, `K_t = K_rest[T_ao]`, `G2 = g[D_s, D_s]`,
/// the solved `Z` with `K_z = K_rest[Z_s]`, and the energy-weighted multiplier
/// `W` — shared with the excited-state Hessian (`response::excited_hessian`,
/// The excited-state Hessian), which differentiates these objects rather than rebuilding them.
///
/// MO block objects are `(n_virt × n_occ)` where named so; `*_tilde` are the
/// full `norb × norb` embeddings (`t_tilde` symmetric with its `vv`/`oo`
/// blocks, `x_tilde`/`z_tilde` with their `vo` entries only).
///
/// Only the objects a consumer actually differentiates are carried. The raw MO
/// blocks the builder forms on the way here (`c_occ`, `c_virt`, `vplus`,
/// `t_vv`, `t_oo`, `q_ov`, `z_ov`, `z_vo`) are NOT fields: every one of them is
/// already embedded in a field above, no build read them, and holding a second
/// copy of eight matrices per root is not free.
pub(crate) struct ExcitedLagrangian {
    pub propagator: OccVirtResponsePropagator,
    pub space: OvSpace,
    pub density: Matrix,
    pub vminus: Matrix,
    pub t_ao: Matrix,
    pub t_tilde: Matrix,
    pub x_tilde: Matrix,
    pub d_sym: Matrix,
    pub k_hat: Matrix,
    pub k_t: Matrix,
    pub g2: Matrix,
    pub z_tilde: Matrix,
    pub z_sym: Matrix,
    pub k_z: Matrix,
    pub w_mo: Matrix,
    pub w_ao: Matrix,
    pub report: ResponseReport,
}

/// Build [`ExcitedLagrangian`] for one root of a converged closed-shell
/// state (the Z-vector solve included). `property_amplitudes` is the root in
/// the THEORY.md §1 flat layout (`X` for TDA, `X+Y` for RPA), `omega` its
/// energy.
///
/// # Errors
/// A smeared reference, a layout mismatch, a kernel action that fails, a
/// diverging Z-vector solve.
#[allow(clippy::too_many_arguments)]
pub(crate) fn excited_lagrangian(
    options: &GeneratedScfOptions,
    generated: &mut GeneratedScfState,
    method: TdMethod,
    spin: TdSpin,
    omega: f64,
    property_amplitudes: &[f64],
    solver_config: &ResponseSolverConfig,
) -> Result<ExcitedLagrangian> {
    let (fock, overlap, electrons, density) = {
        let state = &generated.electronic_state;
        (
            state
                .fock
                .clone()
                .ok_or_else(|| missing("converged Fock"))?,
            state.overlap.clone().ok_or_else(|| missing("overlap"))?,
            state
                .electron_count
                .ok_or_else(|| missing("electron count"))?,
            state
                .density
                .clone()
                .ok_or_else(|| missing("converged density"))?,
        )
    };
    crate::hessian::cpscf::refuse_smeared_reference(
        &generated.electronic_state,
        "the excited-state / Z-vector response",
    )?;
    let propagator =
        OccVirtResponsePropagator::from_converged_restricted(&fock, &overlap, electrons)?;
    let space = OvSpace::from_propagator(&propagator);
    let dim = space.dim();
    if property_amplitudes.len() != dim {
        return Err(GxtbError::InvalidInput(
            "excited_state_gradient: amplitude layout mismatch".to_string(),
        ));
    }
    let norb = propagator.num_orbitals();
    let nao = overlap.nrows();
    let n_occ = space.occupied.len();
    let n_virt = space.virtuals.len();

    // V± in (virt × occ) matrix form.
    let mut vplus = Matrix::zeros(n_virt, n_occ);
    let mut vminus = Matrix::zeros(n_virt, n_occ);
    for (pos_i, _) in space.occupied.iter().enumerate() {
        for (pos_a, _) in space.virtuals.iter().enumerate() {
            let k = pos_i * n_virt + pos_a;
            let xpy = property_amplitudes[k];
            let xmy = match method {
                TdMethod::Tda => xpy,
                // (A−B) diagonal ⇒ X−Y = ω·Δε⁻¹·(X+Y).
                TdMethod::Rpa => omega / space.gaps[k] * xpy,
            };
            vplus[(pos_a, pos_i)] = xpy;
            vminus[(pos_a, pos_i)] = xmy;
        }
    }

    // MO coefficient blocks.
    let c_full = &propagator.orbital_coefficients;
    let mut c_occ = Matrix::zeros(nao, n_occ);
    let mut c_virt = Matrix::zeros(nao, n_virt);
    for mu in 0..nao {
        for (col, &i) in space.occupied.iter().enumerate() {
            c_occ[(mu, col)] = c_full[(mu, i)];
        }
        for (col, &a) in space.virtuals.iter().enumerate() {
            c_virt[(mu, col)] = c_full[(mu, a)];
        }
    }

    // Difference density T (MO blocks + AO).
    let mut t_vv = Matrix::zeros(n_virt, n_virt);
    let mut t_oo = Matrix::zeros(n_occ, n_occ);
    for a in 0..n_virt {
        for b in 0..n_virt {
            let mut acc = 0.0;
            for i in 0..n_occ {
                acc += vplus[(a, i)] * vplus[(b, i)] + vminus[(a, i)] * vminus[(b, i)];
            }
            t_vv[(a, b)] = 0.5 * acc;
        }
    }
    for i in 0..n_occ {
        for j in 0..n_occ {
            let mut acc = 0.0;
            for a in 0..n_virt {
                acc += vplus[(a, i)] * vplus[(a, j)] + vminus[(a, i)] * vminus[(a, j)];
            }
            t_oo[(i, j)] = -0.5 * acc;
        }
    }
    let mut t_ao = c_virt.mul(&t_vv)?.mul(&c_virt.transpose())?;
    t_ao.add_assign(&c_occ.mul(&t_oo)?.mul(&c_occ.transpose())?)?;

    // Transition density D̃⁺ and its symmetric part.
    let d_tilde = c_virt.mul(&vplus)?.mul(&c_occ.transpose())?;
    let (d_sym, _) = split_symmetric_antisymmetric(&d_tilde);

    // K̂ = 𝒦^{S/T}[D_s] (AO, symmetric) and its MO blocks.
    let k_hat = {
        let state = &generated.electronic_state;
        match spin {
            TdSpin::Singlet => {
                apply_singlet_kernel(state, &mut generated.scc_potential, options, &d_sym)?
            }
            // The W-spin leg is INSIDE `apply_triplet_kernel` whenever
            // `potential.spin_coupling` is `Some`; on a multiplicity-1 SCF
            // state that table is absent today (`integrals::cycle_build`
            // builds it only for an open-shell molecule), so the closed-shell
            // triplet runs on same-spin exchange alone until that is fixed.
            TdSpin::Triplet => apply_triplet_kernel(state, &generated.scc_potential, &d_sym)?,
        }
    };
    let k_oo = c_occ.transpose().mul(&k_hat)?.mul(&c_occ)?;
    let k_vv = c_virt.transpose().mul(&k_hat)?.mul(&c_virt)?;

    // K_rest[T_ao] (production closed-shell kernel).
    let k_t = {
        let state = &generated.electronic_state;
        cpscf_analytic_kernel_apply(state, &mut generated.scc_potential, options, &t_ao)?
    };

    // g[D_s,D_s] = ∂²F/∂P²[D_s,D_s] — ANALYTIC per-channel third derivative
    // (response::third_derivative; the retired second-difference construction
    // is that module's test reference). The TRIPLET kernel's ONLY base-density
    // dependence is the exchange λ(q) chain, so its `g` is the λ-response
    // (VSH) block alone.
    let g2 = {
        let state = &generated.electronic_state;
        let potential = &generated.scc_potential;
        match spin {
            TdSpin::Singlet => {
                super::third_derivative::restricted_g_matrix(state, potential, options, &d_sym)?
            }
            TdSpin::Triplet => {
                super::third_derivative::triplet_g_matrix(state, potential, options, &d_sym)?
            }
        }
    };

    // Q (ov block, norb×norb layout for solve_cphf).
    let k_t_mo_vo = c_virt.transpose().mul(&k_t)?.mul(&c_occ)?;
    let g2_mo_vo = c_virt.transpose().mul(&g2)?.mul(&c_occ)?;
    let coupling_vo = {
        // 2[K̂_vv V⁺ − V⁺ K̂_oo]
        let mut m = k_vv.mul(&vplus)?;
        m.add_scaled_assign(&vplus.mul(&k_oo)?, -1.0)?;
        m.scaled(2.0)
    };
    let mut q_ov = Matrix::zeros(norb, norb);
    for (pos_a, &a) in space.virtuals.iter().enumerate() {
        for (pos_i, &i) in space.occupied.iter().enumerate() {
            q_ov[(a, i)] = 4.0 * k_t_mo_vo[(pos_a, pos_i)]
                + coupling_vo[(pos_a, pos_i)]
                + 8.0 * g2_mo_vo[(pos_a, pos_i)];
        }
    }

    // Z-vector: (A+B) Z = −Q/2 with the production CPHF operator through the
    // unified solver and the shared solve controls (design §2.2 (the unified response solver): the
    // same Jacobi-PCG loop as the retired `solve_cphf`, bit-identical). An
    // unconverged-but-finite solve is RETURNED with `converged = false` and
    // its warning (convergence-report policy); only a non-finite / diverging
    // solve is an error.
    let rhs = q_ov.scaled(-0.5);
    let mut report = ResponseReport::new();
    let z_ov = {
        let state = &generated.electronic_state;
        let mut kernel = |dp: &Matrix| {
            cpscf_analytic_kernel_apply(state, &mut generated.scc_potential, options, dp)
        };
        let system = ResponseSystem::molecular_restricted(&propagator)?;
        let mut solver_kernel = |dp: &Density<f64>| -> Result<Density<f64>> {
            Ok(Density::restricted(kernel(dp.single()?)?))
        };
        let solution = solver::solve(
            &system,
            &mut solver_kernel,
            &Amplitude::from_ov_matrices(&system, &[&rhs])?,
            &format!("excited-state Z-vector ({spin:?}, ω = {omega:.6} Eh)"),
            solver_config,
        )?;
        report.absorb(&solution);
        solution.amplitudes.to_ov_matrices(&system)?.remove(0)
    };
    // Z in (virt × occ) block form and its symmetric AO density.
    let mut z_vo = Matrix::zeros(n_virt, n_occ);
    for (pos_a, &a) in space.virtuals.iter().enumerate() {
        for (pos_i, &i) in space.occupied.iter().enumerate() {
            z_vo[(pos_a, pos_i)] = z_ov[(a, i)];
        }
    }
    let z_onesided = c_virt.mul(&z_vo)?.mul(&c_occ.transpose())?;
    let (z_sym, _) = split_symmetric_antisymmetric(&z_onesided);
    // K_rest[Z_s] for the W assembly.
    let k_z = {
        let state = &generated.electronic_state;
        cpscf_analytic_kernel_apply(state, &mut generated.scc_potential, options, &z_sym)?
    };

    // G_C and W.
    // Full-MO embeddings.
    let mut t_tilde = Matrix::zeros(norb, norb);
    for (p, &i) in space.occupied.iter().enumerate() {
        for (q, &j) in space.occupied.iter().enumerate() {
            t_tilde[(i, j)] = t_oo[(p, q)];
        }
    }
    for (p, &a) in space.virtuals.iter().enumerate() {
        for (q, &b) in space.virtuals.iter().enumerate() {
            t_tilde[(a, b)] = t_vv[(p, q)];
        }
    }
    let mut x_tilde = Matrix::zeros(norb, norb);
    let mut z_tilde = Matrix::zeros(norb, norb);
    for (pos_a, &a) in space.virtuals.iter().enumerate() {
        for (pos_i, &i) in space.occupied.iter().enumerate() {
            x_tilde[(a, i)] = vplus[(pos_a, pos_i)];
            z_tilde[(a, i)] = z_vo[(pos_a, pos_i)];
        }
    }
    let mut occupation = Matrix::zeros(norb, norb);
    for &i in &space.occupied {
        occupation[(i, i)] = 2.0;
    }
    let sym_full = |m: &Matrix| -> Matrix {
        let mut s = m.clone();
        s.add_assign(&m.transpose()).expect("square");
        s
    };
    let mut g_c = fock.mul(c_full)?.mul(&t_tilde)?.scaled(2.0);
    g_c.add_assign(&k_t.mul(c_full)?.mul(&occupation)?.scaled(2.0))?;
    g_c.add_assign(&k_hat.mul(c_full)?.mul(&sym_full(&x_tilde))?.scaled(2.0))?;
    g_c.add_assign(&g2.mul(c_full)?.mul(&occupation)?.scaled(4.0))?;
    g_c.add_assign(&fock.mul(c_full)?.mul(&sym_full(&z_tilde))?.scaled(2.0))?;
    g_c.add_assign(&k_z.mul(c_full)?.mul(&occupation)?.scaled(4.0))?;
    let mut w_mo = c_full.transpose().mul(&g_c)?.scaled(0.5);
    w_mo.symmetrize();
    let w_ao = c_full.mul(&w_mo)?.mul(&c_full.transpose())?;
    Ok(ExcitedLagrangian {
        propagator,
        space,
        density,
        vminus,
        t_ao,
        t_tilde,
        x_tilde,
        d_sym,
        k_hat,
        k_t,
        g2,
        z_tilde,
        z_sym,
        k_z,
        w_mo,
        w_ao,
        report,
    })
}

/// `dω/dR` for one converged CLOSED-SHELL root given its property amplitudes
/// (`X` for TDA, `X+Y` for RPA, THEORY.md flat layout) and its spin symmetry.
/// Returns the gradient and the Z-vector solve's [`ResponseReport`]
/// (design §2.2).
#[allow(clippy::too_many_arguments)]
fn excitation_gradient_from_state(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    generated: &mut GeneratedScfState,
    method: TdMethod,
    spin: TdSpin,
    omega: f64,
    property_amplitudes: &[f64],
    solver_config: &ResponseSolverConfig,
) -> Result<(Vec<[f64; 3]>, ResponseReport)> {
    options.refuse_moving_shifts("the gradient of an excited state")?;
    let timing = crate::diagnostics::flag("DIAG_TD_TIMING");
    let mut lap = std::time::Instant::now();
    macro_rules! lap {
        ($label:expr) => {
            if timing {
                eprintln!("TD GRADIENT TIMING: {} = {:.2?}", $label, lap.elapsed());
                lap = std::time::Instant::now();
            }
        };
    }
    let ExcitedLagrangian {
        density,
        t_ao,
        d_sym,
        z_sym,
        w_ao,
        report,
        ..
    } = excited_lagrangian(
        options,
        generated,
        method,
        spin,
        omega,
        property_amplitudes,
        solver_config,
    )?;
    // 2·Sym(C_v Z C_oᵀ) — the Z contraction density for F_R.
    let z_contract = z_sym.scaled(2.0);
    lap!("Lagrangian pieces (K_hat, K_t, g2, Z-vector, W)");
    if reads_the_functional(molecule) {
        // The streamed F_R contraction and `kernel_geometry` walk home-image
        // pairs; a cell reads every contraction from the frozen functional.
        let mut y = t_ao;
        y.add_assign(&z_contract)?;
        let split;
        let (state, directions) = match spin {
            TdSpin::Singlet => (
                &*generated,
                LagrangianDirections::Singlet { y: &y, d: &d_sym },
            ),
            TdSpin::Triplet => {
                split = spin_split_state(generated, &density);
                (&split, LagrangianDirections::Triplet { y: &y, d: &d_sym })
            }
        };
        let gradient = LagrangianFunctional::new(
            calculator,
            molecule,
            options,
            state,
            &density,
            w_ao,
            &directions,
        )?
        .gradient()?;
        lap!("frozen functional contractions");
        let _ = lap;
        return Ok((atom_rows(&gradient), report));
    }
    // Geometry contractions. ⟨T + 2Sym(CẐCᵀ), F_R,a⟩ is STREAMED (per
    // coordinate, no O(3N·nao²) F_R buffer; AES via the scalar fast path).
    let mut relaxed = t_ao.clone();
    relaxed.add_assign(&z_contract)?;
    let f_r_contraction = analytic_fock_geometry_contractions(
        calculator, molecule, options, generated, &density, &relaxed,
    )?;
    lap!("F_R contraction");
    // ANALYTIC kernel-geometry term c_R = ∂⟨D,𝒦^{S/T}[D]⟩/∂R (per-channel
    // closed forms; response::kernel_geometry — replaces the F_R
    // density-direction difference, which lives on as that module's test
    // reference). The TRIPLET sector is the spin-resolved arm at the exact
    // spin split `(P/2, P/2)` along `(+D_s, −D_s)`: that direction has a
    // vanishing TOTAL component (so every charge channel drops) and a
    // magnetization `2·D_s`, and the per-spin sum it returns is `2×` the
    // closed-shell triplet coupling, hence the halving.
    let coupling_gradient = match spin {
        TdSpin::Singlet => super::kernel_geometry::coupling_geometry_gradient(
            calculator, molecule, options, generated, &d_sym,
        )?,
        TdSpin::Triplet => {
            let half = density.scaled(0.5);
            let minus = d_sym.scaled(-1.0);
            let mut value = super::kernel_geometry::spin_coupling_geometry_gradient(
                calculator,
                molecule,
                options,
                generated,
                SpinDensities {
                    alpha: &half,
                    beta: &half,
                },
                SpinDensities {
                    alpha: &d_sym,
                    beta: &minus,
                },
            )?;
            for entry in value.iter_mut() {
                *entry *= 0.5;
            }
            value
        }
    };
    lap!("c_R kernel geometry");
    let overlap_derivatives = generated
        .electronic_state
        .overlap_derivatives
        .as_ref()
        .ok_or_else(|| missing("overlap derivatives"))?;

    let nat = molecule.len();
    let mut gradient = vec![[0.0; 3]; nat];
    for coordinate in 0..3 * nat {
        let mut value = f_r_contraction[coordinate];
        value -= frobenius(&w_ao, &overlap_derivatives[coordinate]);
        value += coupling_gradient[coordinate];
        gradient[coordinate / 3][coordinate % 3] = value;
    }
    lap!("assembly");
    let _ = lap;
    Ok((gradient, report))
}

fn atom_rows(flat: &[f64]) -> Vec<[f64; 3]> {
    flat.chunks_exact(3).map(|g| [g[0], g[1], g[2]]).collect()
}

fn frobenius(a: &Matrix, b: &Matrix) -> f64 {
    let (a, b) = (a.data(), b.data());
    let mut acc = 0.0;
    for i in 0..a.len().min(b.len()) {
        acc += a[i] * b[i];
    }
    acc
}

// ---------------------------------------------------------------------------
// The open-shell (UHF-TDA) arm
// ---------------------------------------------------------------------------

/// The converged UNRESTRICTED reference an open-shell excited-state gradient
/// is built on. OWNED (the blocks are cloned off the state), so the gradient
/// can take the generated state by `&mut` for its kernel caches — and so the
/// closed-shell embedding gate can drive the same code with a synthesized
/// `(P/2, P/2)` split of a RESTRICTED state.
pub(crate) struct UhfReference {
    pub alpha_fock: Matrix,
    pub beta_fock: Matrix,
    pub alpha_density: Matrix,
    pub beta_density: Matrix,
    pub alpha_electrons: usize,
    pub beta_electrons: usize,
}

impl UhfReference {
    /// Read the per-spin blocks off a converged open-shell state.
    pub(crate) fn from_state(state: &crate::calculator::ElectronicState) -> Result<Self> {
        Ok(Self {
            alpha_fock: state
                .alpha_fock
                .clone()
                .ok_or_else(|| missing("alpha Fock"))?,
            beta_fock: state
                .beta_fock
                .clone()
                .ok_or_else(|| missing("beta Fock"))?,
            alpha_density: state
                .alpha_density
                .clone()
                .ok_or_else(|| missing("alpha density"))?,
            beta_density: state
                .beta_density
                .clone()
                .ok_or_else(|| missing("beta density"))?,
            alpha_electrons: state
                .alpha_electron_count
                .ok_or_else(|| missing("alpha electron count"))?,
            beta_electrons: state
                .beta_electron_count
                .ok_or_else(|| missing("beta electron count"))?,
        })
    }

    fn densities(&self) -> SpinDensities<'_> {
        SpinDensities {
            alpha: &self.alpha_density,
            beta: &self.beta_density,
        }
    }
}

/// Per-spin scratch of the UHF gradient assembly.
struct SpinBlocks {
    space: OvSpace,
    c_full: Matrix,
    c_occ: Matrix,
    c_virt: Matrix,
    vplus: Matrix,
    t_oo: Matrix,
    t_vv: Matrix,
    t_ao: Matrix,
    d_sym: Matrix,
}

/// The three pieces of the open-shell `dω/dR`, per coordinate, with the AO
/// objects they contract — the shipped gradient's own Lagrangian, exposed so
/// that the open-shell excited-state Hessian can be gated GROUP BY GROUP
/// against the Richardson difference of each piece (theory §20, the
/// open-shell arm; the earlier duplicate of this Lagrangian in a test did not
/// reproduce the shipped gradient, which is why the pieces come from here).
///
/// `dω/dR_a = coupling[a] + fock[a] + pulay[a]`, where
/// `fock[a] = Σ_σ ⟨Y^σ, F^σ_{R,a}⟩` with `Y^σ = T^σ + 2 Z^σ_s` and
/// `pulay[a] = −Σ_σ ⟨W^σ, S_{R,a}⟩`. A periodic cell evaluates the three as
/// one derivative of the frozen functional and reports their sum in `fock`.
pub struct UhfExcitedGradientPieces {
    /// `c_R[a]`: the spin-coupling geometry gradient at `(P, D)`.
    pub coupling: Vec<f64>,
    /// `Σ_σ ⟨Y^σ, F^σ_{R,a}⟩`.
    pub fock: Vec<f64>,
    /// `−Σ_σ ⟨W^σ, S_{R,a}⟩`.
    pub pulay: Vec<f64>,
    /// `Y^σ` (AO), per spin.
    pub y_ao: Vec<Matrix>,
    /// `T^σ` (AO), per spin — the transition-density part of `Y`.
    pub t_ao: Vec<Matrix>,
    /// `Z^σ_s` (AO, symmetrized), per spin — `Y = T + 2 Z_s`.
    pub z_ao: Vec<Matrix>,
    /// `W^σ` (AO), per spin.
    pub w_ao: Vec<Matrix>,
    /// `D^σ_s` (AO), per spin.
    pub d_sym: Vec<Matrix>,
    /// The Z-vector solve report.
    pub report: ResponseReport,
}

/// `dω/dR` for one converged UHF-TDA or UHF-RPA root (module docs, "the
/// open-shell sector"). `property_amplitudes` is the flat `α ⊕ β` layout
/// [`super::excitations_from_state`] returns: `X` for TDA, `X+Y` for RPA.
#[allow(clippy::too_many_arguments)]
pub(crate) fn uhf_excitation_gradient_from_state(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    generated: &mut GeneratedScfState,
    reference: &UhfReference,
    method: TdMethod,
    omega: f64,
    property_amplitudes: &[f64],
    solver_config: &ResponseSolverConfig,
) -> Result<(Vec<[f64; 3]>, ResponseReport)> {
    let pieces = uhf_excitation_gradient_pieces_from_state(
        calculator,
        molecule,
        options,
        generated,
        reference,
        method,
        omega,
        property_amplitudes,
        solver_config,
    )?;
    let nat = molecule.len();
    let mut gradient = vec![[0.0; 3]; nat];
    for coordinate in 0..3 * nat {
        gradient[coordinate / 3][coordinate % 3] =
            pieces.coupling[coordinate] + pieces.fock[coordinate] + pieces.pulay[coordinate];
    }
    Ok((gradient, pieces.report))
}

/// [`uhf_excitation_gradient_from_state`] with its three pieces kept apart.
#[allow(clippy::too_many_arguments)]
pub(crate) fn uhf_excitation_gradient_pieces_from_state(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    generated: &mut GeneratedScfState,
    reference: &UhfReference,
    method: TdMethod,
    omega: f64,
    property_amplitudes: &[f64],
    solver_config: &ResponseSolverConfig,
) -> Result<UhfExcitedGradientPieces> {
    options.refuse_moving_shifts("the gradient of an excited state")?;
    crate::hessian::cpscf::refuse_smeared_reference(
        &generated.electronic_state,
        "the open-shell excited-state / Z-vector response",
    )?;
    let overlap = generated
        .electronic_state
        .overlap
        .clone()
        .ok_or_else(|| missing("overlap"))?;
    let nao = overlap.nrows();
    let system = UcphfSystem::from_converged(
        &reference.alpha_fock,
        &reference.beta_fock,
        &overlap,
        reference.alpha_electrons,
        reference.beta_electrons,
    )?;
    let propagators = [&system.alpha, &system.beta];

    // ---- per-spin amplitudes, difference densities, transition densities ----
    let mut blocks: Vec<SpinBlocks> = Vec::with_capacity(2);
    let mut offset = 0usize;
    for propagator in propagators {
        let space = OvSpace::from_propagator(propagator);
        let (n_occ, n_virt) = (space.occupied.len(), space.virtuals.len());
        if offset + space.dim() > property_amplitudes.len() {
            return Err(GxtbError::InvalidInput(
                "uhf excited_state_gradient: amplitude layout mismatch".to_string(),
            ));
        }
        let c_full = propagator.orbital_coefficients.clone();
        let mut c_occ = Matrix::zeros(nao, n_occ);
        let mut c_virt = Matrix::zeros(nao, n_virt);
        for mu in 0..nao {
            for (col, &i) in space.occupied.iter().enumerate() {
                c_occ[(mu, col)] = c_full[(mu, i)];
            }
            for (col, &a) in space.virtuals.iter().enumerate() {
                c_virt[(mu, col)] = c_full[(mu, a)];
            }
        }
        // V⁺^σ = X^σ (TDA) or (X+Y)^σ (RPA). V⁻^σ = V⁺^σ (TDA) or
        // ω·(Δε^σ)⁻¹·V⁺^σ (RPA: the UHF Casida driver's `(A−B) = Δε`, diagonal
        // over the combined α ⊕ β space).
        let mut vplus = Matrix::zeros(n_virt, n_occ);
        let mut vminus = Matrix::zeros(n_virt, n_occ);
        for pos_i in 0..n_occ {
            for pos_a in 0..n_virt {
                let k = pos_i * n_virt + pos_a;
                let xpy = property_amplitudes[offset + k];
                let xmy = match method {
                    TdMethod::Tda => xpy,
                    TdMethod::Rpa => {
                        let gap = space.gaps[k];
                        if !(gap > 0.0) || !gap.is_finite() {
                            return Err(GxtbError::InvalidInput(format!(
                                "uhf excited_state_gradient: the orbital-energy gap of \
                                 pair {k} is {gap} Eh; the RPA V⁻ = ω·Δε⁻¹·V⁺ divides by it"
                            )));
                        }
                        omega / gap * xpy
                    }
                };
                vplus[(pos_a, pos_i)] = xpy;
                vminus[(pos_a, pos_i)] = xmy;
            }
        }
        offset += space.dim();
        // T^σ with the SAME ½(V⁺V⁺ + V⁻V⁻) convention as the closed shell.
        // For TDA (V⁻ = V⁺) this is bit-identical to the single product: every
        // term is exactly doubled and the ½ exactly undoes it.
        let mut t_vv = Matrix::zeros(n_virt, n_virt);
        let mut t_oo = Matrix::zeros(n_occ, n_occ);
        for a in 0..n_virt {
            for b in 0..n_virt {
                let mut acc = 0.0;
                for i in 0..n_occ {
                    acc += vplus[(a, i)] * vplus[(b, i)] + vminus[(a, i)] * vminus[(b, i)];
                }
                t_vv[(a, b)] = 0.5 * acc;
            }
        }
        for i in 0..n_occ {
            for j in 0..n_occ {
                let mut acc = 0.0;
                for a in 0..n_virt {
                    acc += vplus[(a, i)] * vplus[(a, j)] + vminus[(a, i)] * vminus[(a, j)];
                }
                t_oo[(i, j)] = -0.5 * acc;
            }
        }
        let mut t_ao = c_virt.mul(&t_vv)?.mul(&c_virt.transpose())?;
        t_ao.add_assign(&c_occ.mul(&t_oo)?.mul(&c_occ.transpose())?)?;
        let d_tilde = c_virt.mul(&vplus)?.mul(&c_occ.transpose())?;
        let (d_sym, _) = split_symmetric_antisymmetric(&d_tilde);
        blocks.push(SpinBlocks {
            space,
            c_full,
            c_occ,
            c_virt,
            vplus,
            t_oo,
            t_vv,
            t_ao,
            d_sym,
        });
    }
    if offset != property_amplitudes.len() {
        return Err(GxtbError::InvalidInput(
            "uhf excited_state_gradient: amplitude layout mismatch".to_string(),
        ));
    }

    // ---- coupled kernel images: K̂^σ, K^σ[T], g^σ ---------------------------
    let (k_hat_alpha, k_hat_beta) = {
        let state = &generated.electronic_state;
        ucphf_analytic_kernel_apply(
            state,
            &mut generated.scc_potential,
            options,
            &reference.alpha_density,
            &reference.beta_density,
            &blocks[0].d_sym,
            &blocks[1].d_sym,
        )?
    };
    let (k_t_alpha, k_t_beta) = {
        let state = &generated.electronic_state;
        ucphf_analytic_kernel_apply(
            state,
            &mut generated.scc_potential,
            options,
            &reference.alpha_density,
            &reference.beta_density,
            &blocks[0].t_ao,
            &blocks[1].t_ao,
        )?
    };
    let (g_alpha, g_beta) = {
        let state = &generated.electronic_state;
        super::third_derivative::unrestricted_g_matrix(
            state,
            &generated.scc_potential,
            options,
            reference.densities(),
            SpinDensities {
                alpha: &blocks[0].d_sym,
                beta: &blocks[1].d_sym,
            },
        )?
    };
    let k_hat = [k_hat_alpha, k_hat_beta];
    let k_t = [k_t_alpha, k_t_beta];
    let g2 = [g_alpha, g_beta];

    // ---- Q^σ (per-spin occupation n = 1; module docs) -----------------------
    let mut rhs_blocks: Vec<Matrix> = Vec::with_capacity(2);
    for (s, block) in blocks.iter().enumerate() {
        let norb = propagators[s].num_orbitals();
        let mut relaxation = k_t[s].clone();
        relaxation.add_assign(&g2[s])?;
        let relaxation_vo = block
            .c_virt
            .transpose()
            .mul(&relaxation)?
            .mul(&block.c_occ)?;
        let k_oo = block.c_occ.transpose().mul(&k_hat[s])?.mul(&block.c_occ)?;
        let k_vv = block
            .c_virt
            .transpose()
            .mul(&k_hat[s])?
            .mul(&block.c_virt)?;
        let coupling_vo = {
            let mut m = k_vv.mul(&block.vplus)?;
            m.add_scaled_assign(&block.vplus.mul(&k_oo)?, -1.0)?;
            m.scaled(2.0)
        };
        let mut q_ov = Matrix::zeros(norb, norb);
        for (pos_a, &a) in block.space.virtuals.iter().enumerate() {
            for (pos_i, &i) in block.space.occupied.iter().enumerate() {
                q_ov[(a, i)] = 2.0 * relaxation_vo[(pos_a, pos_i)] + coupling_vo[(pos_a, pos_i)];
            }
        }
        rhs_blocks.push(q_ov.scaled(-0.5));
    }

    // ---- Z-vector: the COUPLED UCPHF system --------------------------------
    let mut report = ResponseReport::new();
    let z_ov = {
        let state = &generated.electronic_state;
        let potential = &mut generated.scc_potential;
        let response_system = ResponseSystem::molecular_unrestricted(&system)?;
        let mut solver_kernel = |dp: &Density<f64>| -> Result<Density<f64>> {
            let (alpha, beta) = dp.pair()?;
            let (ka, kb) = ucphf_analytic_kernel_apply(
                state,
                potential,
                options,
                &reference.alpha_density,
                &reference.beta_density,
                alpha,
                beta,
            )?;
            Ok(Density::unrestricted(ka, kb))
        };
        let solution = solver::solve(
            &response_system,
            &mut solver_kernel,
            &Amplitude::from_ov_matrices(&response_system, &[&rhs_blocks[0], &rhs_blocks[1]])?,
            &format!("UHF-{method:?} excited-state Z-vector (ω = {omega:.6} Eh)"),
            solver_config,
        )?;
        report.absorb(&solution);
        solution.amplitudes.to_ov_matrices(&response_system)?
    };

    // ---- per-spin Z densities and the coupled K^σ[Z_s] ---------------------
    let mut z_vo: Vec<Matrix> = Vec::with_capacity(2);
    let mut z_sym: Vec<Matrix> = Vec::with_capacity(2);
    let mut z_contract: Vec<Matrix> = Vec::with_capacity(2);
    for (s, block) in blocks.iter().enumerate() {
        let (n_occ, n_virt) = (block.space.occupied.len(), block.space.virtuals.len());
        let mut z = Matrix::zeros(n_virt, n_occ);
        for (pos_a, &a) in block.space.virtuals.iter().enumerate() {
            for (pos_i, &i) in block.space.occupied.iter().enumerate() {
                z[(pos_a, pos_i)] = z_ov[s][(a, i)];
            }
        }
        let onesided = block.c_virt.mul(&z)?.mul(&block.c_occ.transpose())?;
        let (sym, _) = split_symmetric_antisymmetric(&onesided);
        z_contract.push(sym.scaled(2.0));
        z_sym.push(sym);
        z_vo.push(z);
    }
    let (k_z_alpha, k_z_beta) = {
        let state = &generated.electronic_state;
        ucphf_analytic_kernel_apply(
            state,
            &mut generated.scc_potential,
            options,
            &reference.alpha_density,
            &reference.beta_density,
            &z_sym[0],
            &z_sym[1],
        )?
    };
    let k_z = [k_z_alpha, k_z_beta];

    // ---- W^σ ---------------------------------------------------------------
    let spin_focks = [&reference.alpha_fock, &reference.beta_fock];
    let sym_full = |m: &Matrix| -> Result<Matrix> {
        let mut s = m.clone();
        s.add_assign(&m.transpose())?;
        Ok(s)
    };
    let mut w_ao: Vec<Matrix> = Vec::with_capacity(2);
    for (s, block) in blocks.iter().enumerate() {
        let norb = propagators[s].num_orbitals();
        let c_full = &block.c_full;
        let mut t_tilde = Matrix::zeros(norb, norb);
        for (p, &i) in block.space.occupied.iter().enumerate() {
            for (q, &j) in block.space.occupied.iter().enumerate() {
                t_tilde[(i, j)] = block.t_oo[(p, q)];
            }
        }
        for (p, &a) in block.space.virtuals.iter().enumerate() {
            for (q, &b) in block.space.virtuals.iter().enumerate() {
                t_tilde[(a, b)] = block.t_vv[(p, q)];
            }
        }
        let mut x_tilde = Matrix::zeros(norb, norb);
        let mut z_tilde = Matrix::zeros(norb, norb);
        for (pos_a, &a) in block.space.virtuals.iter().enumerate() {
            for (pos_i, &i) in block.space.occupied.iter().enumerate() {
                x_tilde[(a, i)] = block.vplus[(pos_a, pos_i)];
                z_tilde[(a, i)] = z_vo[s][(pos_a, pos_i)];
            }
        }
        // Per-spin occupation: n = 1 (contrast the closed-shell n = 2).
        let mut occupation = Matrix::zeros(norb, norb);
        for &i in &block.space.occupied {
            occupation[(i, i)] = 1.0;
        }
        let fock = spin_focks[s];
        let mut g_c = fock.mul(c_full)?.mul(&t_tilde)?.scaled(2.0);
        g_c.add_assign(&k_t[s].mul(c_full)?.mul(&occupation)?.scaled(2.0))?;
        g_c.add_assign(&k_hat[s].mul(c_full)?.mul(&sym_full(&x_tilde)?)?.scaled(2.0))?;
        g_c.add_assign(&g2[s].mul(c_full)?.mul(&occupation)?.scaled(2.0))?;
        g_c.add_assign(&fock.mul(c_full)?.mul(&sym_full(&z_tilde)?)?.scaled(2.0))?;
        g_c.add_assign(&k_z[s].mul(c_full)?.mul(&occupation)?.scaled(4.0))?;
        let mut w_mo = c_full.transpose().mul(&g_c)?.scaled(0.5);
        w_mo.symmetrize();
        w_ao.push(c_full.mul(&w_mo)?.mul(&c_full.transpose())?);
    }

    // ---- geometry assembly --------------------------------------------------
    // Every kernel cache is warm; from here the state is read-only (and must
    // be, to be shared across the rayon coordinate loop).
    let generated = &*generated;
    let relaxed: Vec<Matrix> = blocks
        .iter()
        .zip(z_contract.iter())
        .map(|(block, z)| {
            let mut relaxed = block.t_ao.clone();
            relaxed.add_assign(z)?;
            Ok(relaxed)
        })
        .collect::<Result<Vec<Matrix>>>()?;
    let (coupling, fock, pulay): (Vec<f64>, Vec<f64>, Vec<f64>) = if reads_the_functional(molecule) {
        // `kernel_geometry` walks home-image pairs; a cell reads every
        // contraction from the frozen functional.
        let mut density = reference.alpha_density.clone();
        density.add_assign(&reference.beta_density)?;
        let mut weighted = w_ao[0].clone();
        weighted.add_assign(&w_ao[1])?;
        let directions = LagrangianDirections::Unrestricted {
            y: [&relaxed[0], &relaxed[1]],
            d: [&blocks[0].d_sym, &blocks[1].d_sym],
        };
        let gradient = LagrangianFunctional::new(
            calculator,
            molecule,
            options,
            generated,
            &density,
            weighted,
            &directions,
        )?
        .gradient()?;
        let zero = vec![0.0; gradient.len()];
        (zero.clone(), gradient, zero)
    } else {
        use rayon::prelude::*;
        let coupling = super::kernel_geometry::spin_coupling_geometry_gradient(
            calculator,
            molecule,
            options,
            generated,
            reference.densities(),
            SpinDensities {
                alpha: &blocks[0].d_sym,
                beta: &blocks[1].d_sym,
            },
        )?;
        let overlap_derivatives = generated
            .electronic_state
            .overlap_derivatives
            .as_ref()
            .ok_or_else(|| missing("overlap derivatives"))?;

        let nat = molecule.len();
        let per_coordinate: Vec<(f64, f64)> = (0..3 * nat)
            .into_par_iter()
            .map(|coordinate| -> Result<(f64, f64)> {
                let (f_r_alpha, f_r_beta) = analytic_spin_fock_geometry_derivatives(
                    calculator,
                    molecule,
                    options,
                    generated,
                    &reference.alpha_density,
                    &reference.beta_density,
                    coordinate,
                )?;
                let f_r = [f_r_alpha, f_r_beta];
                let ds = &overlap_derivatives[coordinate];
                let mut fock = 0.0;
                let mut pulay = 0.0;
                for s in 0..2 {
                    fock += frobenius(&relaxed[s], &f_r[s]);
                    pulay -= frobenius(&w_ao[s], ds);
                }
                Ok((fock, pulay))
            })
            .collect::<Result<Vec<(f64, f64)>>>()?;
        let (fock, pulay): (Vec<f64>, Vec<f64>) = per_coordinate.into_iter().unzip();
        (coupling, fock, pulay)
    };
    let t_ao: Vec<Matrix> = blocks.iter().map(|block| block.t_ao.clone()).collect();
    Ok(UhfExcitedGradientPieces {
        coupling,
        fock,
        pulay,
        y_ao: relaxed,
        t_ao,
        z_ao: z_sym,
        w_ao,
        d_sym: blocks.into_iter().map(|block| block.d_sym).collect(),
        report,
    })
}

fn missing(what: &str) -> GxtbError {
    GxtbError::InvalidInput(format!(
        "excited_state_gradient requires the {what} on the converged state"
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hessian::cpscf::frozen_density_fock_at;
    use crate::hessian::fock_geometry::{
        analytic_fock_geometry_derivatives_all, analytic_fock_geometry_derivatives_all_with_aes,
    };
    use crate::molecule::Atom;
    use crate::parameters::ParameterStore;

    /// The decisive assembly diagnostic: geometry-FD of the ALL-FROZEN
    /// Lagrangian `L(R) = ⟨T_ao+2Z_s, F(R;P₀)⟩-form + c(R) − ⟨W,(S(R)−1)⟩`
    /// must equal BOTH the analytic assembly (tests the F_R/c_R/S_R pieces)
    /// AND the FD of the true ω (tests the stationarity bookkeeping Z/W).
    #[test]
    fn frozen_lagrangian_fd_isolates_assembly() {
        let calculator =
            GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"));
        let mut options = GeneratedScfOptions::default();
        options.include_derivative_buffers = true;
        let molecule = water();
        let mut generated = calculator
            .generate_scf_state(&molecule, options.clone())
            .expect("water SCF");
        let td = TdOptions {
            n_states: 1,
            tolerance: 1.0e-10,
            ..TdOptions::default()
        };
        let td_result = excitations_from_state(&mut generated, &options, &td).expect("TDA");
        let omega0 = td_result.states[0].omega;
        let x_flat = td_result.states[0].amplitudes.clone();

        // Analytic gradient (the code under test).
        let (analytic, _) = excitation_gradient_from_state(
            &calculator,
            &molecule,
            &options,
            &mut generated,
            TdMethod::Tda,
            TdSpin::Singlet,
            omega0,
            &x_flat,
            &ResponseSolverConfig::default(),
        )
        .expect("analytic gradient");

        // Rebuild every frozen ingredient exactly as the production path does.
        let fock = generated.electronic_state.fock.clone().expect("fock");
        let overlap = generated.electronic_state.overlap.clone().expect("S");
        let electrons = generated
            .electronic_state
            .electron_count
            .expect("electrons");
        let density = generated.electronic_state.density.clone().expect("density");
        let propagator =
            OccVirtResponsePropagator::from_converged_restricted(&fock, &overlap, electrons)
                .expect("propagator");
        let space = OvSpace::from_propagator(&propagator);
        let (n_occ, n_virt) = (space.occupied.len(), space.virtuals.len());
        let nao = overlap.nrows();
        let c_full = propagator.orbital_coefficients.clone();
        let mut vplus = Matrix::zeros(n_virt, n_occ);
        for pos_i in 0..n_occ {
            for pos_a in 0..n_virt {
                vplus[(pos_a, pos_i)] = x_flat[pos_i * n_virt + pos_a];
            }
        }
        let mut c_occ = Matrix::zeros(nao, n_occ);
        let mut c_virt = Matrix::zeros(nao, n_virt);
        for mu in 0..nao {
            for (col, &i) in space.occupied.iter().enumerate() {
                c_occ[(mu, col)] = c_full[(mu, i)];
            }
            for (col, &a) in space.virtuals.iter().enumerate() {
                c_virt[(mu, col)] = c_full[(mu, a)];
            }
        }
        let d_tilde = c_virt.mul(&vplus).unwrap().mul(&c_occ.transpose()).unwrap();
        let (d_sym, _) = split_symmetric_antisymmetric(&d_tilde);
        // T, K̂, K_t, G2, Q, Z, W — replicate via the production helper by
        // re-running the internals: cheapest is to recompute through the same
        // function pieces used above; here we only need T_mo, Z, W.
        // (Duplicate the minimal assembly.)
        let mut t_vv = Matrix::zeros(n_virt, n_virt);
        let mut t_oo = Matrix::zeros(n_occ, n_occ);
        for a in 0..n_virt {
            for b in 0..n_virt {
                let mut acc = 0.0;
                for i in 0..n_occ {
                    acc += vplus[(a, i)] * vplus[(b, i)];
                }
                t_vv[(a, b)] = acc;
            }
        }
        for i in 0..n_occ {
            for j in 0..n_occ {
                let mut acc = 0.0;
                for a in 0..n_virt {
                    acc += vplus[(a, i)] * vplus[(a, j)];
                }
                t_oo[(i, j)] = -acc;
            }
        }
        let mut t_ao = c_virt.mul(&t_vv).unwrap().mul(&c_virt.transpose()).unwrap();
        t_ao.add_assign(&c_occ.mul(&t_oo).unwrap().mul(&c_occ.transpose()).unwrap())
            .unwrap();
        let k_hat = {
            let state = &generated.electronic_state;
            apply_singlet_kernel(state, &mut generated.scc_potential, &options, &d_sym).unwrap()
        };
        let k_oo = c_occ.transpose().mul(&k_hat).unwrap().mul(&c_occ).unwrap();
        let k_vv = c_virt
            .transpose()
            .mul(&k_hat)
            .unwrap()
            .mul(&c_virt)
            .unwrap();
        let k_t = {
            let state = &generated.electronic_state;
            cpscf_analytic_kernel_apply(state, &mut generated.scc_potential, &options, &t_ao)
                .unwrap()
        };
        let g2 = {
            let eps = DENSITY_DIRECTION_STEP;
            let mut plus = density.clone();
            plus.add_scaled_assign(&d_sym, eps).unwrap();
            let mut minus = density.clone();
            minus.add_scaled_assign(&d_sym, -eps).unwrap();
            let (_, f_plus) = generated
                .scc_potential
                .nonlinear_energy_and_fock(&plus)
                .unwrap();
            let (_, f_zero) = generated
                .scc_potential
                .nonlinear_energy_and_fock(&density)
                .unwrap();
            let (_, f_minus) = generated
                .scc_potential
                .nonlinear_energy_and_fock(&minus)
                .unwrap();
            let mut g2 = f_plus;
            g2.add_scaled_assign(&f_zero, -2.0).unwrap();
            g2.add_assign(&f_minus).unwrap();
            g2.scaled(1.0 / (eps * eps))
        };
        let k_t_vo = c_virt.transpose().mul(&k_t).unwrap().mul(&c_occ).unwrap();
        let g2_vo = c_virt.transpose().mul(&g2).unwrap().mul(&c_occ).unwrap();
        let mut coupling_vo = k_vv.mul(&vplus).unwrap();
        coupling_vo
            .add_scaled_assign(&vplus.mul(&k_oo).unwrap(), -1.0)
            .unwrap();
        let norb = propagator.num_orbitals();
        let mut q_ov = Matrix::zeros(norb, norb);
        for (pos_a, &a) in space.virtuals.iter().enumerate() {
            for (pos_i, &i) in space.occupied.iter().enumerate() {
                q_ov[(a, i)] = 4.0 * k_t_vo[(pos_a, pos_i)]
                    + 2.0 * coupling_vo[(pos_a, pos_i)]
                    + 8.0 * g2_vo[(pos_a, pos_i)];
            }
        }
        let rhs = q_ov.scaled(-0.5);
        let (z_ov, _) = {
            let state = &generated.electronic_state;
            let mut kernel = |dp: &Matrix| {
                cpscf_analytic_kernel_apply(state, &mut generated.scc_potential, &options, dp)
            };
            solve_cphf(&propagator, &mut kernel, &rhs, 500, 1.0e-11).unwrap()
        };
        let mut z_vo = Matrix::zeros(n_virt, n_occ);
        for (pos_a, &a) in space.virtuals.iter().enumerate() {
            for (pos_i, &i) in space.occupied.iter().enumerate() {
                z_vo[(pos_a, pos_i)] = z_ov[(a, i)];
            }
        }
        let z_onesided = c_virt.mul(&z_vo).unwrap().mul(&c_occ.transpose()).unwrap();
        let (z_sym, _) = split_symmetric_antisymmetric(&z_onesided);
        let k_z = {
            let state = &generated.electronic_state;
            cpscf_analytic_kernel_apply(state, &mut generated.scc_potential, &options, &z_sym)
                .unwrap()
        };
        let mut t_tilde = Matrix::zeros(norb, norb);
        for (p, &i) in space.occupied.iter().enumerate() {
            for (q, &j) in space.occupied.iter().enumerate() {
                t_tilde[(i, j)] = t_oo[(p, q)];
            }
        }
        for (p, &a) in space.virtuals.iter().enumerate() {
            for (q, &b) in space.virtuals.iter().enumerate() {
                t_tilde[(a, b)] = t_vv[(p, q)];
            }
        }
        let mut x_tilde = Matrix::zeros(norb, norb);
        let mut z_tilde = Matrix::zeros(norb, norb);
        for (pos_a, &a) in space.virtuals.iter().enumerate() {
            for (pos_i, &i) in space.occupied.iter().enumerate() {
                x_tilde[(a, i)] = vplus[(pos_a, pos_i)];
                z_tilde[(a, i)] = z_vo[(pos_a, pos_i)];
            }
        }
        let mut occupation = Matrix::zeros(norb, norb);
        for &i in &space.occupied {
            occupation[(i, i)] = 2.0;
        }
        let sym_full = |m: &Matrix| -> Matrix {
            let mut s = m.clone();
            s.add_assign(&m.transpose()).unwrap();
            s
        };
        let mut g_c = fock
            .mul(&c_full)
            .unwrap()
            .mul(&t_tilde)
            .unwrap()
            .scaled(2.0);
        g_c.add_assign(
            &k_t.mul(&c_full)
                .unwrap()
                .mul(&occupation)
                .unwrap()
                .scaled(2.0),
        )
        .unwrap();
        g_c.add_assign(
            &k_hat
                .mul(&c_full)
                .unwrap()
                .mul(&sym_full(&x_tilde))
                .unwrap()
                .scaled(2.0),
        )
        .unwrap();
        g_c.add_assign(
            &g2.mul(&c_full)
                .unwrap()
                .mul(&occupation)
                .unwrap()
                .scaled(4.0),
        )
        .unwrap();
        g_c.add_assign(
            &fock
                .mul(&c_full)
                .unwrap()
                .mul(&sym_full(&z_tilde))
                .unwrap()
                .scaled(2.0),
        )
        .unwrap();
        g_c.add_assign(
            &k_z.mul(&c_full)
                .unwrap()
                .mul(&occupation)
                .unwrap()
                .scaled(4.0),
        )
        .unwrap();
        let mut w_mo = c_full.transpose().mul(&g_c).unwrap().scaled(0.5);
        w_mo.symmetrize();

        // Frozen Lagrangian at a displaced geometry — split into the three
        // assembly pieces so a mismatch is localized.
        let coordinate = 2; // atom 0, z — where the discrepancy is largest.
        let evaluate_pieces = |sign: f64, h: f64| -> (f64, f64, f64) {
            let mut atoms = molecule.atoms().to_vec();
            atoms[coordinate / 3].position[coordinate % 3] += sign * h;
            let shifted = Molecule::new(atoms, molecule.total_charge()).expect("geometry");
            let mut displaced = calculator
                .generate_scf_state(&shifted, options.clone())
                .expect("displaced SCF");
            let f_frozen = frozen_density_fock_at(&mut displaced, &density).expect("frozen F");
            let s_frozen = displaced.overlap.clone();
            let f_mo = c_full
                .transpose()
                .mul(&f_frozen)
                .unwrap()
                .mul(&c_full)
                .unwrap();
            let s_mo = c_full
                .transpose()
                .mul(&s_frozen)
                .unwrap()
                .mul(&c_full)
                .unwrap();
            let mut fock_piece = 0.0;
            let mut overlap_piece = 0.0;
            for p in 0..norb {
                for q in 0..norb {
                    fock_piece += (t_tilde[(p, q)] + 2.0 * z_tilde[(p, q)]) * f_mo[(p, q)];
                    let s_shift = s_mo[(p, q)] - if p == q { 1.0 } else { 0.0 };
                    overlap_piece -= w_mo[(p, q)] * s_shift;
                }
            }
            let eps = 1.0e-2;
            let mut plus = density.clone();
            plus.add_scaled_assign(&d_sym, eps).unwrap();
            let mut minus = density.clone();
            minus.add_scaled_assign(&d_sym, -eps).unwrap();
            let (e_plus, _) = displaced
                .scc_potential
                .nonlinear_energy_and_fock(&plus)
                .unwrap();
            let (e_zero, _) = displaced
                .scc_potential
                .nonlinear_energy_and_fock(&density)
                .unwrap();
            let (e_minus, _) = displaced
                .scc_potential
                .nonlinear_energy_and_fock(&minus)
                .unwrap();
            let coupling_piece = 2.0 * (e_plus - 2.0 * e_zero + e_minus) / (eps * eps);
            (fock_piece, overlap_piece, coupling_piece)
        };
        {
            let h = 1.0e-3;
            let plus = evaluate_pieces(1.0, h);
            let minus = evaluate_pieces(-1.0, h);
            // Analytic per-piece values for the same coordinate.
            let f_r = analytic_fock_geometry_derivatives_all(
                &calculator,
                &molecule,
                &options,
                &generated,
                &density,
            )
            .unwrap();
            let eps = DENSITY_DIRECTION_STEP;
            let mut p_plus = density.clone();
            p_plus.add_scaled_assign(&d_sym, eps).unwrap();
            let mut p_minus = density.clone();
            p_minus.add_scaled_assign(&d_sym, -eps).unwrap();
            let aes_p = crate::hessian::frozen_aes_row::aes_frozen_multipoles(
                &calculator,
                &molecule,
                &options,
                &generated,
                &p_plus,
                true,
            )
            .unwrap();
            let aes_m = crate::hessian::frozen_aes_row::aes_frozen_multipoles(
                &calculator,
                &molecule,
                &options,
                &generated,
                &p_minus,
                true,
            )
            .unwrap();
            let f_r_p = analytic_fock_geometry_derivatives_all_with_aes(
                &calculator,
                &molecule,
                &options,
                &generated,
                &p_plus,
                Some((&aes_p.0, aes_p.1.as_ref().unwrap().as_slice())),
            )
            .unwrap();
            let f_r_m = analytic_fock_geometry_derivatives_all_with_aes(
                &calculator,
                &molecule,
                &options,
                &generated,
                &p_minus,
                Some((&aes_m.0, aes_m.1.as_ref().unwrap().as_slice())),
            )
            .unwrap();
            let s_r = generated
                .electronic_state
                .overlap_derivatives
                .as_ref()
                .unwrap();
            let mut relaxed = t_ao.clone();
            relaxed.add_assign(&z_sym.scaled(2.0)).unwrap();
            let w_ao = c_full.mul(&w_mo).unwrap().mul(&c_full.transpose()).unwrap();
            let a_fock = frobenius(&relaxed, &f_r[coordinate]);
            let a_overlap = -frobenius(&w_ao, &s_r[coordinate]);
            let a_coupling = (frobenius(&d_sym, &f_r_p[coordinate])
                - frobenius(&d_sym, &f_r_m[coordinate]))
                / eps;
            let h2 = 2.0 * h;
            println!(
                "PIECES fock: analytic {a_fock:.8} vs FD {:.8}",
                (plus.0 - minus.0) / h2
            );
            println!(
                "PIECES overlap: analytic {a_overlap:.8} vs FD {:.8}",
                (plus.1 - minus.1) / h2
            );
            println!(
                "PIECES coupling: analytic {a_coupling:.8} vs FD {:.8}",
                (plus.2 - minus.2) / h2
            );
        }
        let evaluate_l = |sign: f64, h: f64| -> f64 {
            let mut atoms = molecule.atoms().to_vec();
            atoms[coordinate / 3].position[coordinate % 3] += sign * h;
            let shifted = Molecule::new(atoms, molecule.total_charge()).expect("geometry");
            let mut displaced = calculator
                .generate_scf_state(&shifted, options.clone())
                .expect("displaced SCF");
            let f_frozen = frozen_density_fock_at(&mut displaced, &density).expect("frozen F");
            let s_frozen = displaced.overlap.clone();
            let f_mo = c_full
                .transpose()
                .mul(&f_frozen)
                .unwrap()
                .mul(&c_full)
                .unwrap();
            let s_mo = c_full
                .transpose()
                .mul(&s_frozen)
                .unwrap()
                .mul(&c_full)
                .unwrap();
            // Δε part + Z term.
            let mut value = 0.0;
            for p in 0..norb {
                for q in 0..norb {
                    value += t_tilde[(p, q)] * f_mo[(p, q)];
                    value += 2.0 * z_tilde[(p, q)] * f_mo[(p, q)];
                    let s_shift = s_mo[(p, q)] - if p == q { 1.0 } else { 0.0 };
                    value -= w_mo[(p, q)] * s_shift;
                }
            }
            // Coupling c(R') = 2 ∂²λ E(R'; P₀ + λ D_s) (frozen D_s).
            let eps = 1.0e-2;
            let mut plus = density.clone();
            plus.add_scaled_assign(&d_sym, eps).unwrap();
            let mut minus = density.clone();
            minus.add_scaled_assign(&d_sym, -eps).unwrap();
            let (e_plus, _) = displaced
                .scc_potential
                .nonlinear_energy_and_fock(&plus)
                .unwrap();
            let (e_zero, _) = displaced
                .scc_potential
                .nonlinear_energy_and_fock(&density)
                .unwrap();
            let (e_minus, _) = displaced
                .scc_potential
                .nonlinear_energy_and_fock(&minus)
                .unwrap();
            value += 2.0 * (e_plus - 2.0 * e_zero + e_minus) / (eps * eps);
            value
        };
        let h = 1.0e-3;
        let dl_fd = (evaluate_l(1.0, h) - evaluate_l(-1.0, h)) / (2.0 * h);

        // True dω/dR by full TD finite differences.
        let domega_fd = {
            let displaced_omega = |sign: f64| -> f64 {
                let mut atoms = molecule.atoms().to_vec();
                atoms[coordinate / 3].position[coordinate % 3] += sign * h;
                let shifted = Molecule::new(atoms, molecule.total_charge()).expect("geometry");
                let mut displaced = calculator
                    .generate_scf_state(&shifted, options.clone())
                    .expect("displaced SCF");
                excitations_from_state(&mut displaced, &options, &td)
                    .expect("displaced TD")
                    .states[0]
                    .omega
            };
            (displaced_omega(1.0) - displaced_omega(-1.0)) / (2.0 * h)
        };
        let analytic_value = analytic[coordinate / 3][coordinate % 3];
        println!(
            "coordinate {coordinate}: analytic {analytic_value:.8}, frozen-L FD {dl_fd:.8}, \
             true dω FD {domega_fd:.8}"
        );
        assert!(
            (analytic_value - dl_fd).abs() < 2.0e-5,
            "assembly (F_R/c_R/S_R) mismatch: analytic {analytic_value} vs frozen-L FD {dl_fd}"
        );
        assert!(
            (dl_fd - domega_fd).abs() < 2.0e-5,
            "stationarity (Z/W) incomplete: frozen-L FD {dl_fd} vs true dω FD {domega_fd}"
        );
    }

    thread_local! {
        /// Sends a molecule through the route of a cell.
        pub(super) static MOLECULES_READ_THE_FUNCTIONAL: std::cell::Cell<bool> =
            const { std::cell::Cell::new(false) };
    }

    /// A cell takes the gradient from [`LagrangianFunctional`], a molecule from
    /// the streamed contractions. On a molecule both evaluate the same
    /// functional, so they must agree on every track.
    #[test]
    fn the_frozen_functional_reproduces_the_molecular_gradient() {
        let calculator = parameters();
        let options = GeneratedScfOptions {
            include_derivative_buffers: true,
            ..GeneratedScfOptions::default()
        };
        let radical = Molecule::with_charge_and_multiplicity(water().atoms().to_vec(), 1, 2)
            .expect("the water cation");
        for (label, molecule, spin, method) in [
            ("TDA singlet", water(), TdSpin::Singlet, TdMethod::Tda),
            ("RPA singlet", water(), TdSpin::Singlet, TdMethod::Rpa),
            ("RPA triplet", water(), TdSpin::Triplet, TdMethod::Rpa),
            ("cation RPA", radical, TdSpin::Singlet, TdMethod::Rpa),
        ] {
            let td = TdOptions {
                n_states: 2,
                spin,
                method,
                ..TdOptions::default()
            };
            let gradient = || {
                excited_state_gradient(&calculator, &molecule, &options, &td, 0)
                    .expect("gradient")
                    .1
            };
            let shipped = gradient();
            MOLECULES_READ_THE_FUNCTIONAL.set(true);
            let functional = gradient();
            MOLECULES_READ_THE_FUNCTIONAL.set(false);
            let scale = shipped
                .excitation_gradient
                .iter()
                .flatten()
                .fold(0.0_f64, |top, value| top.max(value.abs()));
            let worst = shipped
                .excitation_gradient
                .iter()
                .flatten()
                .zip(functional.excitation_gradient.iter().flatten())
                .fold(0.0_f64, |top, (a, b)| top.max((a - b).abs()));
            eprintln!("{label}: |functional - shipped| = {worst:.2e} on {scale:.2e}");
            assert!(scale > 1.0e-3 && worst < 1.0e-10, "{label}: {worst:e} on {scale:e}");
        }
    }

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

    /// Slightly distorted planar CH3 radical (bohr), doublet — the shared
    /// open-shell fixture of `hessian::cpscf_uhf` and `response::tda`.
    fn ch3() -> Molecule {
        Molecule::with_charge_and_multiplicity(
            vec![
                Atom {
                    atomic_number: 6,
                    position: [0.02, -0.01, 0.06],
                },
                Atom {
                    atomic_number: 1,
                    position: [2.05, 0.11, -0.04],
                },
                Atom {
                    atomic_number: 1,
                    position: [-1.00, 1.76, 0.02],
                },
                Atom {
                    atomic_number: 1,
                    position: [-1.06, -1.73, -0.01],
                },
            ],
            0,
            2,
        )
        .expect("CH3 radical")
    }

    fn parameters() -> GxtbCalculator {
        GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"))
    }

    fn gradient_options() -> GeneratedScfOptions {
        let mut options = GeneratedScfOptions::default();
        options.include_derivative_buffers = true;
        options
    }

    fn max_gradient_difference(left: &[[f64; 3]], right: &[[f64; 3]]) -> f64 {
        let mut worst = 0.0_f64;
        for (l, r) in left.iter().zip(right.iter()) {
            for axis in 0..3 {
                worst = worst.max((l[axis] - r[axis]).abs());
            }
        }
        worst
    }

    /// **The decisive UHF falsifier.** The exact `(P/2, P/2)` UHF embedding of
    /// a CLOSED-SHELL reference must reproduce the restricted SINGLET and
    /// TRIPLET TDA roots AND their analytic gradients. The two code paths
    /// share nothing but the SCF state: different kernels
    /// (`ucphf_analytic_kernel_apply` vs `cpscf_analytic_kernel_apply` /
    /// `apply_{singlet,triplet}_kernel`), different third-derivative builders,
    /// different kernel-geometry arms, different `F_R` builders, different
    /// occupation factors (`n = 1` vs `n = 2`) and different CG
    /// preconditioners — so any factor error in EITHER assembly shows up here.
    #[test]
    fn uhf_embedding_reproduces_restricted_singlet_and_triplet_gradients() {
        let calculator = parameters();
        let options = gradient_options();
        let molecule = water();
        let mut generated = calculator
            .generate_scf_state(&molecule, options.clone())
            .expect("water SCF");
        let config = ResponseSolverConfig::default();
        // PROVENANCE, recorded rather than asserted: today
        // `integrals::cycle_build` builds the shell spin coupling W only for a
        // molecule with `spin_multiplicity != 1`, so this closed-shell gate
        // exercises the triplet kernel WITHOUT its W-spin leg. The identity
        // below holds either way (both paths read the same
        // `potential.spin_coupling`), so when W starts being built
        // unconditionally this line simply flips and the gate keeps its
        // meaning — and then covers the W leg too.
        println!(
            "closed-shell reference carries W: {}",
            generated.scc_potential.spin_coupling.is_some()
        );

        // The restricted reference answers.
        let mut restricted: Vec<(TdSpin, f64, Vec<f64>, Vec<[f64; 3]>)> = Vec::new();
        for spin in [TdSpin::Singlet, TdSpin::Triplet] {
            let td = TdOptions {
                n_states: 1,
                tolerance: 1.0e-10,
                spin,
                ..TdOptions::default()
            };
            let spectrum =
                excitations_from_state(&mut generated, &options, &td).expect("restricted TDA");
            let omega = spectrum.states[0].omega;
            let amplitudes = spectrum.states[0].amplitudes.clone();
            let (gradient, report) = excitation_gradient_from_state(
                &calculator,
                &molecule,
                &options,
                &mut generated,
                TdMethod::Tda,
                spin,
                omega,
                &amplitudes,
                &config,
            )
            .expect("restricted gradient");
            assert!(
                report.converged,
                "{spin:?} restricted Z-vector unconverged: residual {:.3e}",
                report.max_residual
            );
            restricted.push((spin, omega, amplitudes, gradient));
        }

        // The exact closed-shell UHF embedding.
        let fock = generated.electronic_state.fock.clone().expect("fock");
        let overlap = generated.electronic_state.overlap.clone().expect("overlap");
        let density = generated.electronic_state.density.clone().expect("density");
        let electrons = generated
            .electronic_state
            .electron_count
            .expect("electron count");
        let half = density.scaled(0.5);
        let reference = UhfReference {
            alpha_fock: fock.clone(),
            beta_fock: fock.clone(),
            alpha_density: half.clone(),
            beta_density: half.clone(),
            alpha_electrons: electrons / 2,
            beta_electrons: electrons / 2,
        };
        let system =
            UcphfSystem::from_converged(&fock, &fock, &overlap, electrons / 2, electrons / 2)
                .expect("ucphf system");
        let alpha_space = OvSpace::from_propagator(&system.alpha);
        let beta_space = OvSpace::from_propagator(&system.beta);

        // (i) The UHF-TDA SPECTRUM contains both restricted roots.
        let engine = crate::response::TdaEngineOptions {
            n_states: 8,
            tolerance: 1.0e-10,
            max_iterations: 400,
            max_subspace: 80,
            block_buffer: 4,
            include_antisym_exchange: false,
        };
        let davidson = {
            let state = &generated.electronic_state;
            crate::response::tda::tda_excitations_engine_uhf(
                state,
                &mut generated.scc_potential,
                &options,
                &system,
                &half,
                &half,
                &engine,
            )
            .expect("uhf davidson")
            .0
        };
        for (spin, omega, _, _) in &restricted {
            let closest = davidson
                .eigenvalues
                .iter()
                .map(|value| (value - omega).abs())
                .fold(f64::INFINITY, f64::min);
            println!(
                "UHF-TDA vs restricted {spin:?}: ω = {omega:.12} Eh, closest UHF root differs \
                 by {closest:.3e} Eh"
            );
            assert!(
                closest <= 1.0e-8,
                "no UHF-TDA root reproduces the restricted {spin:?} root ω = {omega}: closest \
                 differs by {closest:.3e} Eh (> 1e-8)"
            );
        }

        // (ii) The GRADIENT identity on the exactly embedded eigenvectors
        //      X^α = X/√2, X^β = ±X/√2 (the eigen-residual below proves these
        //      really are UHF-TDA roots of the per-spin operator).
        let inv_sqrt2 = std::f64::consts::FRAC_1_SQRT_2;
        for (spin, omega, amplitudes, restricted_gradient) in &restricted {
            let sign = match spin {
                TdSpin::Singlet => 1.0,
                TdSpin::Triplet => -1.0,
            };
            let mut flat: Vec<f64> = amplitudes.iter().map(|x| x * inv_sqrt2).collect();
            flat.extend(amplitudes.iter().map(|x| sign * x * inv_sqrt2));
            assert_eq!(
                flat.len(),
                alpha_space.dim() + beta_space.dim(),
                "embedded amplitude layout"
            );
            let sigma = {
                let state = &generated.electronic_state;
                crate::response::tda::tda_sigma_uhf(
                    state,
                    &mut generated.scc_potential,
                    &options,
                    &system,
                    &alpha_space,
                    &beta_space,
                    &half,
                    &half,
                    None,
                    &flat,
                )
                .expect("uhf sigma")
            };
            let mut eigen_residual = 0.0_f64;
            for (value, x) in sigma.iter().zip(flat.iter()) {
                eigen_residual = eigen_residual.max((value - omega * x).abs());
            }
            println!("embedded {spin:?} UHF-TDA eigen-residual: {eigen_residual:.3e} Eh");
            assert!(
                eigen_residual <= 1.0e-8,
                "the embedded {spin:?} vector is not a UHF-TDA eigenvector: \
                 ‖σ − ωx‖_∞ = {eigen_residual:.3e} Eh"
            );

            let (uhf_gradient, report) = uhf_excitation_gradient_from_state(
                &calculator,
                &molecule,
                &options,
                &mut generated,
                &reference,
                TdMethod::Tda,
                *omega,
                &flat,
                &config,
            )
            .expect("uhf gradient");
            assert!(
                report.converged,
                "{spin:?} UHF Z-vector unconverged: residual {:.3e}",
                report.max_residual
            );
            let worst = max_gradient_difference(&uhf_gradient, restricted_gradient);
            println!(
                "UHF embedding vs restricted {spin:?} gradient: max |Δ| = {worst:.3e} Eh/bohr"
            );
            assert!(
                worst <= 1.0e-8,
                "the UHF-TDA gradient does not reproduce the restricted {spin:?} gradient: \
                 max |Δ| = {worst:.3e} Eh/bohr (> 1e-8)"
            );
        }
    }

    /// **The UHF-RPA falsifier.** The exact `(P/2, P/2)` UHF embedding of a
    /// CLOSED-SHELL reference with `(X+Y)^α = (X+Y)/√2`, `(X+Y)^β = ±(X+Y)/√2`
    /// must reproduce the restricted SINGLET and TRIPLET RPA gradients. The
    /// UHF arm forms `V⁻^σ = ω·(Δε^σ)⁻¹·V⁺^σ` itself from the embedded `V⁺^σ`,
    /// so this also pins that its per-spin `V⁻` equals the restricted
    /// `V⁻/√2` (the two share the orbital energies). The spectrum of the UHF
    /// Casida driver on the embedded reference must contain both restricted
    /// roots (so the embedded vector is a UHF-RPA root, not merely a vector).
    #[test]
    fn uhf_embedding_reproduces_restricted_rpa_gradients() {
        let calculator = parameters();
        let options = gradient_options();
        let molecule = water();
        let mut generated = calculator
            .generate_scf_state(&molecule, options.clone())
            .expect("water SCF");
        let config = ResponseSolverConfig::default();
        let mut restricted: Vec<(TdSpin, f64, Vec<f64>, Vec<[f64; 3]>)> = Vec::new();
        for spin in [TdSpin::Singlet, TdSpin::Triplet] {
            let td = TdOptions {
                n_states: 1,
                tolerance: 1.0e-10,
                spin,
                method: TdMethod::Rpa,
                ..TdOptions::default()
            };
            let spectrum =
                excitations_from_state(&mut generated, &options, &td).expect("restricted RPA");
            let omega = spectrum.states[0].omega;
            let amplitudes = spectrum.states[0].amplitudes.clone();
            let (gradient, report) = excitation_gradient_from_state(
                &calculator,
                &molecule,
                &options,
                &mut generated,
                TdMethod::Rpa,
                spin,
                omega,
                &amplitudes,
                &config,
            )
            .expect("restricted RPA gradient");
            assert!(
                report.converged,
                "{spin:?} restricted RPA Z-vector unconverged"
            );
            restricted.push((spin, omega, amplitudes, gradient));
        }
        let fock = generated.electronic_state.fock.clone().expect("fock");
        let overlap = generated.electronic_state.overlap.clone().expect("overlap");
        let density = generated.electronic_state.density.clone().expect("density");
        let electrons = generated
            .electronic_state
            .electron_count
            .expect("electron count");
        let half = density.scaled(0.5);
        let reference = UhfReference {
            alpha_fock: fock.clone(),
            beta_fock: fock.clone(),
            alpha_density: half.clone(),
            beta_density: half.clone(),
            alpha_electrons: electrons / 2,
            beta_electrons: electrons / 2,
        };
        let system =
            UcphfSystem::from_converged(&fock, &fock, &overlap, electrons / 2, electrons / 2)
                .expect("ucphf system");
        let engine = crate::response::TdaEngineOptions {
            n_states: 8,
            tolerance: 1.0e-10,
            max_iterations: 400,
            max_subspace: 80,
            block_buffer: 4,
            include_antisym_exchange: false,
        };
        let (solution, alpha_space, beta_space) = {
            let state = &generated.electronic_state;
            crate::response::rpa::rpa_excitations_engine_uhf(
                state,
                &mut generated.scc_potential,
                &options,
                &system,
                &half,
                &half,
                &engine,
            )
            .expect("embedded UHF-RPA")
        };
        let inv_sqrt2 = std::f64::consts::FRAC_1_SQRT_2;
        for (spin, omega, amplitudes, restricted_gradient) in &restricted {
            let closest = solution
                .roots
                .iter()
                .map(|root| (root.omega - omega).abs())
                .fold(f64::INFINITY, f64::min);
            println!(
                "embedded UHF-RPA spectrum vs restricted {spin:?} ω: closest {closest:.3e} Eh"
            );
            assert!(
                closest <= 1.0e-8,
                "no UHF-RPA root reproduces the restricted {spin:?} root ω = {omega}: closest \
                 differs by {closest:.3e} Eh"
            );
            let sign = match spin {
                TdSpin::Singlet => 1.0,
                TdSpin::Triplet => -1.0,
            };
            let mut flat: Vec<f64> = amplitudes.iter().map(|x| x * inv_sqrt2).collect();
            flat.extend(amplitudes.iter().map(|x| sign * x * inv_sqrt2));
            assert_eq!(flat.len(), alpha_space.dim() + beta_space.dim());
            let (uhf_gradient, report) = uhf_excitation_gradient_from_state(
                &calculator,
                &molecule,
                &options,
                &mut generated,
                &reference,
                TdMethod::Rpa,
                *omega,
                &flat,
                &config,
            )
            .expect("uhf RPA gradient");
            assert!(report.converged, "{spin:?} UHF-RPA Z-vector unconverged");
            let worst = max_gradient_difference(&uhf_gradient, restricted_gradient);
            println!(
                "UHF-RPA embedding vs restricted {spin:?} RPA gradient: max |Δ| = {worst:.3e} \
                 Eh/bohr"
            );
            assert!(
                worst <= 1.0e-8,
                "the UHF-RPA gradient does not reproduce the restricted {spin:?} RPA gradient: \
                 max |Δ| = {worst:.3e} Eh/bohr (> 1e-8)"
            );
        }
    }

    /// **NON-VACUITY of the W-spin leg** on an OPEN-SHELL reference: dropping
    /// `potential.spin_coupling` (the parameter table `W`) must move the
    /// gradient resolvably, and the size is printed. This is the leg the
    /// closed-shell triplet gates CANNOT exercise, because
    /// `integrals::cycle_build` builds `W` only for an open-shell molecule.
    #[test]
    fn open_shell_spin_coupling_leg_moves_the_gradient() {
        let calculator = parameters();
        let options = gradient_options();
        let molecule = ch3();
        let mut generated = calculator
            .generate_scf_state(&molecule, options.clone())
            .expect("CH3 SCF");
        assert!(
            generated.scc_potential.spin_coupling.is_some(),
            "the CH3 doublet must carry the shell spin coupling W"
        );
        let td = TdOptions {
            n_states: 1,
            tolerance: 1.0e-10,
            ..TdOptions::default()
        };
        let spectrum = excitations_from_state(&mut generated, &options, &td).expect("UHF-TDA");
        let omega = spectrum.states[0].omega;
        let amplitudes = spectrum.states[0].amplitudes.clone();
        let reference =
            UhfReference::from_state(&generated.electronic_state).expect("uhf reference");
        let config = ResponseSolverConfig::default();
        let run = |generated: &mut GeneratedScfState| -> Vec<[f64; 3]> {
            uhf_excitation_gradient_from_state(
                &calculator,
                &molecule,
                &options,
                generated,
                &reference,
                TdMethod::Tda,
                omega,
                &amplitudes,
                &config,
            )
            .expect("uhf gradient")
            .0
        };
        let with_w = run(&mut generated);
        let coupling = generated
            .scc_potential
            .spin_coupling
            .take()
            .expect("spin coupling");
        let without_w = run(&mut generated);
        generated.scc_potential.spin_coupling = Some(coupling);

        let mut scale = 0.0_f64;
        for row in &with_w {
            for axis in 0..3 {
                scale = scale.max(row[axis].abs());
            }
        }
        let shift = max_gradient_difference(&with_w, &without_w);
        println!(
            "CH3 UHF-TDA W-spin leg: max |Δ dω/dR| = {shift:.3e} Eh/bohr on a gradient of \
             scale {scale:.3e} Eh/bohr ({:.2} %)",
            100.0 * shift / scale
        );
        assert!(
            shift > 1.0e-5,
            "the W-spin leg is not reaching the open-shell gradient: dropping it moves the \
             gradient by only {shift:.3e} Eh/bohr"
        );
        for row in &with_w {
            for value in row {
                assert!(value.is_finite(), "non-finite UHF gradient entry {value}");
            }
        }
    }

    /// **design §2.2 convergence-report policy.** A Z-vector solve capped at ONE
    /// iteration must come back with `converged = false` AND a warning line —
    /// never an error, never `converged = true`, never silently. Both the
    /// closed-shell triplet path and the open-shell path are checked; the
    /// public `excited_state_gradient` copies exactly these two fields into
    /// `ExcitedStateGradient`.
    #[test]
    fn capped_z_vector_reports_unconverged_instead_of_refusing() {
        let calculator = parameters();
        let options = gradient_options();
        let capped = ResponseSolverConfig {
            max_iterations: 1,
            ..ResponseSolverConfig::default()
        };

        // Closed-shell triplet.
        {
            let molecule = water();
            let mut generated = calculator
                .generate_scf_state(&molecule, options.clone())
                .expect("water SCF");
            let td = TdOptions {
                n_states: 1,
                tolerance: 1.0e-10,
                spin: TdSpin::Triplet,
                ..TdOptions::default()
            };
            let spectrum =
                excitations_from_state(&mut generated, &options, &td).expect("triplet TDA");
            let (gradient, report) = excitation_gradient_from_state(
                &calculator,
                &molecule,
                &options,
                &mut generated,
                TdMethod::Tda,
                TdSpin::Triplet,
                spectrum.states[0].omega,
                &spectrum.states[0].amplitudes,
                &capped,
            )
            .expect("a capped solve must RETURN its amplitudes, not refuse");
            println!(
                "triplet capped Z-vector: converged = {}, residual = {:.3e}, warnings = {}",
                report.converged,
                report.max_residual,
                report.warnings.len()
            );
            assert!(
                !report.converged,
                "a one-iteration Z-vector reported converged = true (residual {:.3e})",
                report.max_residual
            );
            assert!(
                report
                    .warnings
                    .iter()
                    .any(|line| line.contains("did NOT converge")),
                "no unconverged warning line: {:?}",
                report.warnings
            );
            for row in &gradient {
                for value in row {
                    assert!(
                        value.is_finite(),
                        "non-finite capped gradient entry {value}"
                    );
                }
            }
        }

        // Open shell.
        {
            let molecule = ch3();
            let mut generated = calculator
                .generate_scf_state(&molecule, options.clone())
                .expect("CH3 SCF");
            let td = TdOptions {
                n_states: 1,
                tolerance: 1.0e-10,
                ..TdOptions::default()
            };
            let spectrum = excitations_from_state(&mut generated, &options, &td).expect("UHF-TDA");
            let omega = spectrum.states[0].omega;
            let amplitudes = spectrum.states[0].amplitudes.clone();
            let reference =
                UhfReference::from_state(&generated.electronic_state).expect("uhf reference");
            let (gradient, report) = uhf_excitation_gradient_from_state(
                &calculator,
                &molecule,
                &options,
                &mut generated,
                &reference,
                TdMethod::Tda,
                omega,
                &amplitudes,
                &capped,
            )
            .expect("a capped UHF solve must RETURN its amplitudes, not refuse");
            println!(
                "UHF capped Z-vector: converged = {}, residual = {:.3e}, warnings = {}",
                report.converged,
                report.max_residual,
                report.warnings.len()
            );
            assert!(
                !report.converged,
                "a one-iteration UHF Z-vector reported converged = true (residual {:.3e})",
                report.max_residual
            );
            assert!(
                report
                    .warnings
                    .iter()
                    .any(|line| line.contains("did NOT converge")),
                "no unconverged warning line: {:?}",
                report.warnings
            );
            for row in &gradient {
                for value in row {
                    assert!(
                        value.is_finite(),
                        "non-finite capped gradient entry {value}"
                    );
                }
            }
        }
    }

    /// Verify the Z-vector RHS `Q_ai = ∂ω/∂κ_ai` against orbital-rotation
    /// finite differences: rotate `C → C·exp(η G_ai)`, rebuild `P`, `D̃`, the
    /// Fock, and the coupling `⟨D_s, 𝒦_P[D_s]⟩` from PRODUCTION energy
    /// second differences, and difference ω(η). TDA (V⁻ = V⁺ = X).
    #[test]
    fn zvector_rhs_matches_orbital_rotation_fd() {
        let calculator =
            GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"));
        let mut options = GeneratedScfOptions::default();
        options.include_derivative_buffers = false;
        let mut generated = calculator
            .generate_scf_state(&water(), options.clone())
            .expect("water SCF");
        let td = TdOptions {
            n_states: 1,
            tolerance: 1.0e-10,
            ..TdOptions::default()
        };
        let td_result = excitations_from_state(&mut generated, &options, &td).expect("TDA");
        let x_flat = td_result.states[0].amplitudes.clone();

        let fock = generated.electronic_state.fock.clone().expect("fock");
        let overlap = generated.electronic_state.overlap.clone().expect("S");
        let electrons = generated
            .electronic_state
            .electron_count
            .expect("electrons");
        let density = generated.electronic_state.density.clone().expect("density");
        let propagator =
            OccVirtResponsePropagator::from_converged_restricted(&fock, &overlap, electrons)
                .expect("propagator");
        let space = OvSpace::from_propagator(&propagator);
        let n_occ = space.occupied.len();
        let n_virt = space.virtuals.len();
        let norb = propagator.num_orbitals();
        let nao = overlap.nrows();
        let c_full = propagator.orbital_coefficients.clone();

        // Analytic Q (same construction as the production path).
        let mut vplus = Matrix::zeros(n_virt, n_occ);
        for (pos_i, _) in space.occupied.iter().enumerate() {
            for (pos_a, _) in space.virtuals.iter().enumerate() {
                vplus[(pos_a, pos_i)] = x_flat[pos_i * n_virt + pos_a];
            }
        }
        let analytic_q = {
            // Reuse the internals by calling the full gradient path pieces.
            // (Duplicated small assembly for test isolation.)
            let mut c_occ = Matrix::zeros(nao, n_occ);
            let mut c_virt = Matrix::zeros(nao, n_virt);
            for mu in 0..nao {
                for (col, &i) in space.occupied.iter().enumerate() {
                    c_occ[(mu, col)] = c_full[(mu, i)];
                }
                for (col, &a) in space.virtuals.iter().enumerate() {
                    c_virt[(mu, col)] = c_full[(mu, a)];
                }
            }
            let mut t_vv = Matrix::zeros(n_virt, n_virt);
            let mut t_oo = Matrix::zeros(n_occ, n_occ);
            for a in 0..n_virt {
                for b in 0..n_virt {
                    let mut acc = 0.0;
                    for i in 0..n_occ {
                        acc += vplus[(a, i)] * vplus[(b, i)];
                    }
                    t_vv[(a, b)] = acc;
                }
            }
            for i in 0..n_occ {
                for j in 0..n_occ {
                    let mut acc = 0.0;
                    for a in 0..n_virt {
                        acc += vplus[(a, i)] * vplus[(a, j)];
                    }
                    t_oo[(i, j)] = -acc;
                }
            }
            let mut t_ao = c_virt.mul(&t_vv).unwrap().mul(&c_virt.transpose()).unwrap();
            t_ao.add_assign(&c_occ.mul(&t_oo).unwrap().mul(&c_occ.transpose()).unwrap())
                .unwrap();
            let d_tilde = c_virt.mul(&vplus).unwrap().mul(&c_occ.transpose()).unwrap();
            let (d_sym, _) = split_symmetric_antisymmetric(&d_tilde);
            let k_hat = {
                let state = &generated.electronic_state;
                apply_singlet_kernel(state, &mut generated.scc_potential, &options, &d_sym).unwrap()
            };
            let k_oo = c_occ.transpose().mul(&k_hat).unwrap().mul(&c_occ).unwrap();
            let k_vv = c_virt
                .transpose()
                .mul(&k_hat)
                .unwrap()
                .mul(&c_virt)
                .unwrap();
            let k_t = {
                let state = &generated.electronic_state;
                cpscf_analytic_kernel_apply(state, &mut generated.scc_potential, &options, &t_ao)
                    .unwrap()
            };
            let g2 = {
                let eps = DENSITY_DIRECTION_STEP;
                let mut plus = density.clone();
                plus.add_scaled_assign(&d_sym, eps).unwrap();
                let mut minus = density.clone();
                minus.add_scaled_assign(&d_sym, -eps).unwrap();
                let (_, f_plus) = generated
                    .scc_potential
                    .nonlinear_energy_and_fock(&plus)
                    .unwrap();
                let (_, f_zero) = generated
                    .scc_potential
                    .nonlinear_energy_and_fock(&density)
                    .unwrap();
                let (_, f_minus) = generated
                    .scc_potential
                    .nonlinear_energy_and_fock(&minus)
                    .unwrap();
                let mut g2 = f_plus;
                g2.add_scaled_assign(&f_zero, -2.0).unwrap();
                g2.add_assign(&f_minus).unwrap();
                g2.scaled(1.0 / (eps * eps))
            };
            let k_t_vo = c_virt.transpose().mul(&k_t).unwrap().mul(&c_occ).unwrap();
            let g2_vo = c_virt.transpose().mul(&g2).unwrap().mul(&c_occ).unwrap();
            let mut coupling = k_vv.mul(&vplus).unwrap();
            coupling
                .add_scaled_assign(&vplus.mul(&k_oo).unwrap(), -1.0)
                .unwrap();
            let mut q = Matrix::zeros(n_virt, n_occ);
            for a in 0..n_virt {
                for i in 0..n_occ {
                    q[(a, i)] = 4.0 * k_t_vo[(a, i)] + 2.0 * coupling[(a, i)] + 8.0 * g2_vo[(a, i)];
                }
            }
            q
        };

        // FD reference: ω(C·exp(η G)) via production energy evaluations.
        let omega_at =
            |c_rot: &Matrix, potential: &mut crate::integrals::GeneratedSccPotential| -> f64 {
                // Rebuild P, D̃, Fock at the rotated orbitals.
                let mut c_occ = Matrix::zeros(nao, n_occ);
                let mut c_virt = Matrix::zeros(nao, n_virt);
                for mu in 0..nao {
                    for (col, &i) in space.occupied.iter().enumerate() {
                        c_occ[(mu, col)] = c_rot[(mu, i)];
                    }
                    for (col, &a) in space.virtuals.iter().enumerate() {
                        c_virt[(mu, col)] = c_rot[(mu, a)];
                    }
                }
                let p_rot = c_occ.mul(&c_occ.transpose()).unwrap().scaled(2.0);
                let d_tilde = c_virt.mul(&vplus).unwrap().mul(&c_occ.transpose()).unwrap();
                let (d_sym, _) = split_symmetric_antisymmetric(&d_tilde);
                // Δε part: tr(T_mo · C'ᵀ F[P'] C') with T from X.
                let (_, g_fock) = potential.nonlinear_energy_and_fock(&p_rot).unwrap();
                // Full Fock = h_core + G; h_core from the state (fock − G at the
                // reference is wrong at rotated P, so rebuild: F = h + G[P'];
                // h = F_conv − G[P_conv].)
                let (_, g_conv) = potential.nonlinear_energy_and_fock(&density).unwrap();
                let mut h_core = fock.clone();
                h_core.add_scaled_assign(&g_conv, -1.0).unwrap();
                let mut f_rot = h_core.clone();
                f_rot.add_assign(&g_fock).unwrap();
                let f_oo = c_occ.transpose().mul(&f_rot).unwrap().mul(&c_occ).unwrap();
                let f_vv = c_virt
                    .transpose()
                    .mul(&f_rot)
                    .unwrap()
                    .mul(&c_virt)
                    .unwrap();
                let mut delta_eps_part = 0.0;
                for a in 0..n_virt {
                    for b in 0..n_virt {
                        let mut acc = 0.0;
                        for i in 0..n_occ {
                            acc += vplus[(a, i)] * vplus[(b, i)];
                        }
                        delta_eps_part += acc * f_vv[(a, b)];
                    }
                }
                for i in 0..n_occ {
                    for j in 0..n_occ {
                        let mut acc = 0.0;
                        for a in 0..n_virt {
                            acc += vplus[(a, i)] * vplus[(a, j)];
                        }
                        delta_eps_part -= acc * f_oo[(i, j)];
                    }
                }
                // Coupling: 2·∂²λ E(P' + λ D_s'). The second central difference
                // is EXACT through the quartic charge orders, so a large step
                // (1e-2) suppresses the 1/ε² rounding-noise amplification.
                let eps = 1.0e-2;
                let mut plus = p_rot.clone();
                plus.add_scaled_assign(&d_sym, eps).unwrap();
                let mut minus = p_rot.clone();
                minus.add_scaled_assign(&d_sym, -eps).unwrap();
                let (e_plus, _) = potential.nonlinear_energy_and_fock(&plus).unwrap();
                let (e_zero, _) = potential.nonlinear_energy_and_fock(&p_rot).unwrap();
                let (e_minus, _) = potential.nonlinear_energy_and_fock(&minus).unwrap();
                let coupling = 2.0 * (e_plus - 2.0 * e_zero + e_minus) / (eps * eps);
                delta_eps_part + coupling
            };

        // Pick the two largest |Q| elements (symmetry zeros are untestable).
        let mut ranked: Vec<(usize, usize)> = (0..n_virt)
            .flat_map(|a| (0..n_occ).map(move |i| (a, i)))
            .collect();
        ranked.sort_by(|&(a1, i1), &(a2, i2)| {
            analytic_q[(a2, i2)]
                .abs()
                .partial_cmp(&analytic_q[(a1, i1)].abs())
                .expect("finite Q")
        });
        let eta = 1.0e-3;
        for &(pos_a, pos_i) in ranked.iter().take(2) {
            let a = space.virtuals[pos_a];
            let i = space.occupied[pos_i];
            let rotate = |sign: f64| -> Matrix {
                // C·exp(η G) with G = E_ai − E_ia; exact 2×2 Givens rotation.
                let mut c_rot = c_full.clone();
                let (cos, sin) = ((sign * eta).cos(), (sign * eta).sin());
                for mu in 0..nao {
                    let ci = c_full[(mu, i)];
                    let ca = c_full[(mu, a)];
                    c_rot[(mu, i)] = cos * ci + sin * ca;
                    c_rot[(mu, a)] = -sin * ci + cos * ca;
                }
                c_rot
            };
            let omega_plus = omega_at(&rotate(1.0), &mut generated.scc_potential);
            let omega_minus = omega_at(&rotate(-1.0), &mut generated.scc_potential);
            let fd = (omega_plus - omega_minus) / (2.0 * eta);
            let analytic = analytic_q[(pos_a, pos_i)];
            println!(
                "Q[a={a},i={i}]: analytic {analytic:.10} vs rotation-FD {fd:.10} (ratio {})",
                analytic / fd
            );
            assert!(
                (analytic - fd).abs() < 1.0e-4 * fd.abs().max(1.0e-2),
                "Q mismatch at (a={a}, i={i}): analytic {analytic} vs FD {fd}"
            );
        }
        let _ = norb;
    }
}
