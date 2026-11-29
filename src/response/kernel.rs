// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Spin-adapted response kernels on TRANSITION densities (THEORY.md §1–§3).
//!
//! The CPSCF kernels ([`crate::hessian::cpscf`]) are defined on SYMMETRIC
//! density perturbations. A one-sided transition density `D = C_v X C_oᵀ` is
//! not symmetric, so this module adds the missing piece: the exchange kernel
//! on the antisymmetric part.
//!
//! # The antisymmetric exchange channel — a documented modeling choice
//!
//! Every Coulomb-type channel (γ2/3/4, first-order, AES, D4, VSH, exchange
//! charge-response) couples exclusively through symmetrized Mulliken
//! descriptors, which annihilate antisymmetric densities (Niehaus review
//! Eq. 16 convention) — so only the direct exchange could act on `D_a`. But
//! the g-xTB exchange is DEFINED as an energy functional `E[P]` on symmetric
//! densities (`E = −⅛⟨P, stage[P]⟩` with the LINEAR stage map of
//! [`crate::formula::fock::kfock_stage`]; production Fock
//! `finalize_ktrue(stage[P]) = −⅛(stage[P] + stage[P]ᵀ)`), and an energy
//! functional does NOT determine the exchange ERI pairing `(μκ|νλ)` that makes
//! `A ≠ B` in true TD-HF: off-manifold extensions of `E[P]` that agree (with
//! all derivatives projected) on symmetric densities differ in their
//! antisymmetric kernel. The DEFAULT here is therefore the TD-DFTB-consistent
//! choice `Ê(P) = E(Sym P)`, i.e. **zero antisymmetric exchange** — exactly
//! how TD-DFTB treats its γ-kernels, and the unique choice with no
//! sector-mixing and manifest ground-state stationarity.
//!
//! For sensitivity studies the canonical trace-pairing extension
//! `E₁ = −⅛ tr(P·stage[P])` is available (`include_antisym_exchange`):
//!
//! ```text
//!   K₁[D] = −⅛ ( stage[D]ᵀ + M[D] ),   M[D] = ∇_P tr(D · stage[P])
//! ```
//!
//! ([`crate::formula::fock::kfock_stage_density_adjoint`] computes `M`). `K₁`
//! is pair-symmetric and its SYMMETRIC part on symmetric input reproduces the
//! production direct-exchange kernel (asserted by tests). The pairing
//! ambiguity it measures is NOT small where it matters: the TDA diagonal
//! exchange differs between pairings by `½[(ia|ai) − (ii|aa)]`-type terms, so
//! dark (monopole-forbidden) roots shift by ~0.07 Eh (≈2 eV) for water. This
//! is the same physics that makes sTDA carry separate γ_J/γ_K kernels; fixing
//! it properly means reconstructing each exchange term's ERI pairing from the
//! SI — recorded as future work, NOT toggled by this flag.
//!
//! ## Audit: the §8.2 TRANSPOSE, and why it is NOT applied here
//!
//! design §8.2 / theory §15.5 item 16 correct the imaginary-sector exchange
//! operator from `K₁[A]` to `K₁[A]ᵀ`: `K₁` is the FROBENIUS gradient
//! `∂E/∂P_μν`, while the OPERATOR that satisfies `δE = Tr(F δP)` is its
//! transpose. `crate::magnetic::susceptibility` applies that correction, and
//! the finite-`B` complex-SCF oracle of design §8.2 gate (iii) CONFIRMED the
//! sign (measured on water: residual 1.455e-1 for `+K₁[A]ᵀ` against 1.968 for
//! `−K₁[A]ᵀ`). `apply_singlet_kernel(include_antisym_exchange = true)` and
//! [`apply_triplet_kernel`] use the UNtransposed `K₁[D]`, so the same question
//! was audited here. **No change was made**, for three reasons, and the
//! reasons are recorded because "it looked like the same bug" is exactly how
//! a correct convention gets broken:
//!
//! 1. **Different pairing.** The CPSCF needs the Fock RESPONSE as an operator
//!    (`[Cᴴ δF C]_ai`, with `δF` the trace gradient). What a TDA/RPA matrix
//!    element is, is the second derivative of the energy with respect to two
//!    amplitudes, `A_ia,jb = ⟨D_ia, K[D_jb]⟩_F` — a FROBENIUS pairing of two
//!    transition densities, which is the pairing `K₁` is the gradient for.
//! 2. **The property at risk is stronger than the sign.** `A` must be
//!    SYMMETRIC, i.e. `⟨Y, K[X]⟩_F = ⟨X, K[Y]⟩_F`. That is the pair symmetry
//!    `kernels_are_pair_symmetric` asserts, it holds for `K₁`, and it is NOT
//!    implied for `K₁ᵀ` (`⟨Y, K₁[X]ᵀ⟩ = ⟨Yᵀ, K₁[X]⟩`). Transposing here would
//!    trade a possible sign question for a certain loss of the symmetry of
//!    the excitation matrix.
//! 3. **The oracle does not reach this case.** It measured the operator the
//!    finite-`B` Hamiltonian applies to a purely ANTIsymmetric `δP`, under the
//!    `ᵀ → †` slot convention of `crate::magnetic::scf_complex`. A TD
//!    transition density is neither symmetric nor antisymmetric, and the
//!    functional it is paired against is the real one, so the measurement does
//!    not transfer. design §8.2's instruction is to change this only if the
//!    oracle proves the sign; it does not.
//!
//! No production impact either way: `include_antisym_exchange` defaults to
//! `false` (the `Ê(P) = E(Sym P)` reading), and the design notes marks the `true` path a
//! sensitivity study.
//!
//! # Spin adaptation (closed shell, THEORY.md §2)
//!
//! ```text
//!   𝒦^S[D] = 2·[ K_coul[D_s] + (qresp+vsh)[D_s] + K_exch[D] ]   (singlet)
//!   𝒦^T[D] = 2·[ W_spin[D_s]                    + K_exch[D] ]   (triplet)
//! ```
//!
//! with `K_coul` = the production non-exchange analytic kernel and
//! `K_exch[D]` = production `direct(D_s)` by default (or `K₁[D]` with the
//! antisym flag). The factor 2 is the spin summation (`K^αα ± K^αβ`; exchange
//! is spin-diagonal with `K^αα_exch = 2·K_exch`, and for the triplet every
//! charge-coupled leg cancels between the spin channels).

use crate::calculator::ElectronicState;
use crate::error::{GxtbError, Result};
use crate::formula::fock::{kfock_stage, kfock_stage_density_adjoint};
use crate::hessian::cpscf::{OccVirtResponsePropagator, cpscf_analytic_kernel_apply};
use crate::hessian::cpscf_kernel_exchange::analytic_exchange_kernel_action;
use crate::hessian::cpscf_kernel_misc::spin_polarization_kernel;
use crate::integrals::{GeneratedSccPotential, GeneratedScfOptions};
use crate::matrix::Matrix;
use crate::scf::mulliken_shell_charges;

/// Split a general AO matrix into `(symmetric, antisymmetric)` parts.
pub(crate) fn split_symmetric_antisymmetric(d: &Matrix) -> (Matrix, Matrix) {
    let n = d.nrows();
    let mut sym = Matrix::zeros(n, n);
    let mut anti = Matrix::zeros(n, n);
    for r in 0..n {
        for c in 0..n {
            let half_sum = 0.5 * (d[(r, c)] + d[(c, r)]);
            sym[(r, c)] = half_sum;
            anti[(r, c)] = d[(r, c)] - half_sum;
        }
    }
    (sym, anti)
}

/// `K₁[D]` — the pair-symmetric direct-exchange kernel on a GENERAL density
/// (module docs). `None` when the unified exchange is disabled/absent.
pub(crate) fn exchange_direct_kernel_general(
    potential: &GeneratedSccPotential,
    shell_charges: &[f64],
    d: &Matrix,
) -> Result<Option<Matrix>> {
    let Some(inputs) = potential.unified_exchange_kernel_inputs(shell_charges) else {
        return Ok(None);
    };
    let stage = kfock_stage(
        d,
        &potential.overlap,
        &inputs.g_shell,
        &inputs.k_atom,
        &inputs.shell_lambda,
        &inputs.ri,
        &potential.ao_shell,
        &inputs.ao_atom,
    )?;
    let m = kfock_stage_density_adjoint(
        d,
        &potential.overlap,
        &inputs.g_shell,
        &inputs.k_atom,
        &inputs.shell_lambda,
        &inputs.ri,
        &potential.ao_shell,
        &inputs.ao_atom,
    )?;
    let mut kernel = stage.transpose();
    kernel.add_assign(&m)?;
    Ok(Some(kernel.scaled(-0.125)))
}

/// The exchange charge-response + level-shift (vsh) channels on the SYMMETRIC
/// part, exactly as the production CPSCF exchange sector computes them (the
/// direct channel is EXCLUDED here — it is carried by [`K₁`] on the full
/// density instead). Returns zero when exchange is disabled.
fn exchange_charge_vsh_channels(
    state: &ElectronicState,
    potential: &GeneratedSccPotential,
    d_sym: &Matrix,
) -> Result<Matrix> {
    let n = d_sym.nrows();
    let base_density = state.density.as_ref().ok_or_else(|| {
        GxtbError::InvalidInput("response exchange kernel requires the converged density".into())
    })?;
    let overlap = &potential.overlap;
    let ao_shell = &potential.ao_shell;
    let nshell = potential.reference_shell_populations.len();
    let q_base = mulliken_shell_charges(
        &potential.reference_shell_populations,
        base_density,
        overlap,
        ao_shell,
    )?;
    let mut direct = |p_dens: &Matrix, q: &[f64]| -> Result<Matrix> {
        Ok(potential
            .unified_exchange_components(p_dens, q)?
            .map(|c| c.direct_fock)
            .unwrap_or_else(|| Matrix::zeros(n, n)))
    };
    let mut vsh = |p_dens: &Matrix| -> Result<Matrix> {
        let q = mulliken_shell_charges(
            &potential.reference_shell_populations,
            p_dens,
            overlap,
            ao_shell,
        )?;
        Ok(potential
            .unified_exchange_components(p_dens, &q)?
            .map(|c| c.lambda_response_fock)
            .unwrap_or_else(|| Matrix::zeros(n, n)))
    };
    // Full production exchange action on D_s, then remove the direct channel.
    let mut action = analytic_exchange_kernel_action(
        &mut direct,
        Some(&mut vsh),
        overlap,
        ao_shell,
        nshell,
        base_density,
        &q_base,
        d_sym,
        true,
    )?;
    let direct_sym = direct(d_sym, &q_base)?;
    action.add_scaled_assign(&direct_sym, -1.0)?;
    Ok(action)
}

/// Singlet transition-density kernel `𝒦^S[D]` (module docs). `D` may be any
/// AO matrix; symmetric and antisymmetric parts are routed per channel.
/// `include_antisym_exchange = false` (default) is the TD-DFTB-consistent
/// `Ê(P) = E(Sym P)` convention (only `D_s` acts); `true` swaps the direct
/// exchange to the canonical trace-pairing kernel `K₁` on the FULL `D`.
pub(crate) fn apply_singlet_kernel(
    state: &ElectronicState,
    potential: &mut GeneratedSccPotential,
    options: &GeneratedScfOptions,
    d: &Matrix,
    include_antisym_exchange: bool,
) -> Result<Matrix> {
    let (d_sym, _) = split_symmetric_antisymmetric(d);
    if !include_antisym_exchange {
        // Default: every channel (incl. exchange) on D_s — the production
        // closed-shell kernel, spin-adapted.
        let kernel = cpscf_analytic_kernel_apply(state, potential, options, &d_sym)?;
        return Ok(kernel.scaled(2.0));
    }
    // Antisym-exchange study path: non-exchange channels on D_s ...
    let mut options_no_exchange = options.clone();
    options_no_exchange.include_ofx = false;
    let mut kernel = cpscf_analytic_kernel_apply(state, potential, &options_no_exchange, &d_sym)?;
    if options.include_ofx {
        let potential = &*potential;
        // ... exchange charge-response + vsh on D_s ...
        kernel.add_assign(&exchange_charge_vsh_channels(state, potential, &d_sym)?)?;
        // ... and the direct exchange as K₁ on the FULL density.
        let q_base = converged_shell_charges(state, potential)?;
        if let Some(direct) = exchange_direct_kernel_general(potential, &q_base, d)? {
            kernel.add_assign(&direct)?;
        }
    }
    Ok(kernel.scaled(2.0))
}

/// Triplet transition-density kernel `𝒦^T[D]` (module docs): the W-spin
/// magnetization channel on `D_s` plus the spin-diagonal exchange (production
/// `direct(D_s)` by default, `K₁[D]` with the antisym flag); every
/// Coulomb-type channel cancels between the spin channels.
pub(crate) fn apply_triplet_kernel(
    state: &ElectronicState,
    potential: &GeneratedSccPotential,
    d: &Matrix,
    include_antisym_exchange: bool,
) -> Result<Matrix> {
    let (d_sym, _) = split_symmetric_antisymmetric(d);
    let n = d.nrows();
    let mut kernel = Matrix::zeros(n, n);
    if let Some(coupling) = potential.spin_coupling.as_ref() {
        let nshell = potential.reference_shell_populations.len();
        let spin = spin_polarization_kernel(
            coupling,
            &potential.overlap,
            &potential.ao_shell,
            nshell,
            &d_sym,
        )?;
        kernel.add_assign(&spin)?;
    }
    let q_base = converged_shell_charges(state, potential)?;
    if include_antisym_exchange {
        if let Some(direct) = exchange_direct_kernel_general(potential, &q_base, d)? {
            kernel.add_assign(&direct)?;
        }
    } else if let Some(components) = potential.unified_exchange_components(&d_sym, &q_base)? {
        kernel.add_assign(&components.direct_fock)?;
    }
    Ok(kernel.scaled(2.0))
}

/// Converged Mulliken shell charges of the reference state (the dynamic-λ
/// argument of the exchange kernels).
fn converged_shell_charges(
    state: &ElectronicState,
    potential: &GeneratedSccPotential,
) -> Result<Vec<f64>> {
    let density = state.density.as_ref().ok_or_else(|| {
        GxtbError::InvalidInput("response kernel requires the converged density".into())
    })?;
    mulliken_shell_charges(
        &potential.reference_shell_populations,
        density,
        &potential.overlap,
        &potential.ao_shell,
    )
}

/// One-sided AO transition density `D = C_v X C_oᵀ` from occ→virt amplitudes
/// (`amplitudes[(a, i)]`, NO occupation factors — THEORY.md §1).
pub(crate) fn transition_density_from_amplitudes(
    propagator: &OccVirtResponsePropagator,
    amplitudes: &Matrix,
) -> Result<Matrix> {
    let norb = propagator.num_orbitals();
    let mut mo = Matrix::zeros(norb, norb);
    for &i in propagator.occupied() {
        for &a in propagator.virtuals() {
            mo[(a, i)] = amplitudes[(a, i)];
        }
    }
    let c = &propagator.orbital_coefficients;
    c.mul(&mo)?.mul(&c.transpose())
}

/// The (virt, occ) block of `Cᵀ M C` (zero elsewhere).
pub(crate) fn project_occ_virt(
    propagator: &OccVirtResponsePropagator,
    ao_matrix: &Matrix,
) -> Result<Matrix> {
    let mo = propagator.fock_to_mo(ao_matrix)?;
    let norb = propagator.num_orbitals();
    let mut out = Matrix::zeros(norb, norb);
    for &i in propagator.occupied() {
        for &a in propagator.virtuals() {
            out[(a, i)] = mo[(a, i)];
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::calculator::GxtbCalculator;
    use crate::hessian::cpscf_uhf::ucphf_analytic_kernel_apply;
    use crate::integrals::GeneratedScfState;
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

    fn generated_water() -> (GeneratedScfState, GeneratedScfOptions) {
        let calculator =
            GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"));
        let mut options = GeneratedScfOptions::default();
        options.include_derivative_buffers = false;
        let generated = calculator
            .generate_scf_state(&water(), options.clone())
            .expect("water SCF");
        (generated, options)
    }

    /// Deterministic pseudo-random matrix (xorshift, no external crate).
    fn random_matrix(n: usize, seed: u64) -> Matrix {
        let mut state = seed.max(1);
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state as f64 / u64::MAX as f64) - 0.5
        };
        let mut m = Matrix::zeros(n, n);
        for r in 0..n {
            for c in 0..n {
                m[(r, c)] = 0.1 * next();
            }
        }
        m
    }

    fn frobenius_dot(a: &Matrix, b: &Matrix) -> f64 {
        let (a, b) = (a.data(), b.data());
        let mut acc = 0.0;
        for i in 0..a.len().min(b.len()) {
            acc += a[i] * b[i];
        }
        acc
    }

    fn max_abs_diff(a: &Matrix, b: &Matrix) -> f64 {
        let mut worst = 0.0_f64;
        for r in 0..a.nrows() {
            for c in 0..a.ncols() {
                worst = worst.max((a[(r, c)] - b[(r, c)]).abs());
            }
        }
        worst
    }

    /// `M[D]` is the exact Frobenius adjoint of the stage map:
    /// `tr(D · stage[P]) = ⟨M[D], P⟩_F` for random NON-symmetric `D`, `P`.
    #[test]
    fn stage_density_adjoint_is_exact() {
        let (generated, _) = generated_water();
        let potential = &generated.scc_potential;
        let q =
            converged_shell_charges(&generated.electronic_state, potential).expect("shell charges");
        let inputs = potential
            .unified_exchange_kernel_inputs(&q)
            .expect("exchange inputs");
        let n = potential.overlap.nrows();
        for seed in [3u64, 17, 91] {
            let d = random_matrix(n, seed);
            let p = random_matrix(n, seed + 1000);
            let stage_p = kfock_stage(
                &p,
                &potential.overlap,
                &inputs.g_shell,
                &inputs.k_atom,
                &inputs.shell_lambda,
                &inputs.ri,
                &potential.ao_shell,
                &inputs.ao_atom,
            )
            .expect("stage");
            let m_d = kfock_stage_density_adjoint(
                &d,
                &potential.overlap,
                &inputs.g_shell,
                &inputs.k_atom,
                &inputs.shell_lambda,
                &inputs.ri,
                &potential.ao_shell,
                &inputs.ao_atom,
            )
            .expect("adjoint");
            // tr(D·stage[P]) = ⟨Dᵀ, stage[P]⟩_F (trace_product is the
            // FROBENIUS dot, so the matrix trace needs the transpose).
            let lhs = d.transpose().trace_product(&stage_p).expect("trace");
            let rhs = frobenius_dot(&m_d, &p);
            assert!(
                (lhs - rhs).abs() < 1.0e-12 * lhs.abs().max(1.0),
                "seed {seed}: tr(D·stage[P]) = {lhs} vs <M[D],P> = {rhs}"
            );
        }
    }

    /// On SYMMETRIC input the symmetric part of `K₁[D_s]` equals the
    /// production direct-exchange kernel `finalize(stage[D_s])`, and the
    /// antisymmetric remainder is negligible (the stage map is self-adjoint
    /// on the symmetric manifold — the V161 energy/Fock closure).
    #[test]
    fn general_exchange_kernel_matches_production_on_symmetric_input() {
        let (generated, _) = generated_water();
        let potential = &generated.scc_potential;
        let q =
            converged_shell_charges(&generated.electronic_state, potential).expect("shell charges");
        let n = potential.overlap.nrows();
        let (d_sym, _) = split_symmetric_antisymmetric(&random_matrix(n, 7));
        let k1 = exchange_direct_kernel_general(potential, &q, &d_sym)
            .expect("kernel")
            .expect("exchange enabled");
        let production = potential
            .unified_exchange_components(&d_sym, &q)
            .expect("components")
            .expect("exchange enabled")
            .direct_fock;
        let (k1_sym, k1_anti) = split_symmetric_antisymmetric(&k1);
        let delta = max_abs_diff(&k1_sym, &production);
        assert!(delta < 1.0e-12, "sym part vs production: {delta:e}");
        // The antisymmetric block on symmetric input is the sector-mixing of
        // the trace-pairing extension — measured at ~2e-3 for water (the
        // honest scale of the ERI-pairing ambiguity; module docs). The ceiling
        // only guards against blowups.
        let mut anti_norm = 0.0_f64;
        for r in 0..n {
            for c in 0..n {
                anti_norm = anti_norm.max(k1_anti[(r, c)].abs());
            }
        }
        assert!(
            anti_norm < 5.0e-2,
            "antisymmetric sector-mixing unexpectedly large: {anti_norm:e}"
        );
    }

    /// Pair symmetry `⟨Y, 𝒦[X]⟩ = ⟨X, 𝒦[Y]⟩` for random NON-symmetric X, Y —
    /// the global self-adjointness gate over ALL channels, on BOTH exchange
    /// conventions (singlet + triplet).
    #[test]
    fn kernels_are_pair_symmetric() {
        let (mut generated, options) = generated_water();
        let n = generated.overlap.nrows();
        let x = random_matrix(n, 23);
        let y = random_matrix(n, 57);
        for antisym in [false, true] {
            let state = &generated.electronic_state;
            let kx =
                apply_singlet_kernel(state, &mut generated.scc_potential, &options, &x, antisym)
                    .expect("singlet X");
            let ky =
                apply_singlet_kernel(state, &mut generated.scc_potential, &options, &y, antisym)
                    .expect("singlet Y");
            let lhs = frobenius_dot(&y, &kx);
            let rhs = frobenius_dot(&x, &ky);
            assert!(
                (lhs - rhs).abs() < 1.0e-11 * lhs.abs().max(1.0),
                "singlet pair symmetry (antisym {antisym}): {lhs} vs {rhs}"
            );
            let potential = &generated.scc_potential;
            let tx = apply_triplet_kernel(state, potential, &x, antisym).expect("triplet X");
            let ty = apply_triplet_kernel(state, potential, &y, antisym).expect("triplet Y");
            let lhs = frobenius_dot(&y, &tx);
            let rhs = frobenius_dot(&x, &ty);
            assert!(
                (lhs - rhs).abs() < 1.0e-11 * lhs.abs().max(1.0),
                "triplet pair symmetry (antisym {antisym}): {lhs} vs {rhs}"
            );
        }
    }

    /// The singlet kernel reproduces `2 × cpscf_analytic_kernel_apply` (the
    /// production closed-shell kernel, exchange included) on symmetric input:
    /// exactly on the default path, in the symmetric part on the
    /// antisym-exchange path.
    #[test]
    fn singlet_kernel_matches_production_on_symmetric_input() {
        let (mut generated, options) = generated_water();
        let n = generated.overlap.nrows();
        let (d_sym, _) = split_symmetric_antisymmetric(&random_matrix(n, 41));
        let production = {
            let state = &generated.electronic_state;
            cpscf_analytic_kernel_apply(state, &mut generated.scc_potential, &options, &d_sym)
                .expect("production kernel")
                .scaled(2.0)
        };
        for antisym in [false, true] {
            let state = &generated.electronic_state;
            let mine = apply_singlet_kernel(
                state,
                &mut generated.scc_potential,
                &options,
                &d_sym,
                antisym,
            )
            .expect("singlet");
            let (mine_sym, _) = split_symmetric_antisymmetric(&mine);
            let delta = max_abs_diff(&mine_sym, &production);
            assert!(
                delta < 1.0e-11,
                "singlet sym channel vs production (antisym {antisym}): {delta:e}"
            );
        }
    }

    /// The triplet kernel on a SYMMETRIC perturbation equals the UCPHF
    /// spin-difference response `K^αα − K^αβ` at the closed-shell reference
    /// (`δP_α = +D_s, δP_β = −D_s`, α-Fock response) — exactly on the default
    /// path, in the symmetric part on the antisym-exchange path.
    #[test]
    fn triplet_kernel_matches_ucphf_on_symmetric_input() {
        let (mut generated, options) = generated_water();
        let n = generated.overlap.nrows();
        let (d_sym, _) = split_symmetric_antisymmetric(&random_matrix(n, 77));
        let density = generated
            .electronic_state
            .density
            .clone()
            .expect("converged density");
        let half = density.scaled(0.5);
        let minus = d_sym.scaled(-1.0);
        let alpha = {
            let state = &generated.electronic_state;
            ucphf_analytic_kernel_apply(
                state,
                &mut generated.scc_potential,
                &options,
                &half,
                &half,
                &d_sym,
                &minus,
            )
            .expect("ucphf kernel")
            .0
        };
        let state = &generated.electronic_state;
        for antisym in [false, true] {
            let mine = apply_triplet_kernel(state, &generated.scc_potential, &d_sym, antisym)
                .expect("triplet");
            let (mine_sym, _) = split_symmetric_antisymmetric(&mine);
            let delta = max_abs_diff(&mine_sym, &alpha);
            assert!(
                delta < 1.0e-11,
                "triplet sym channel vs UCPHF (antisym {antisym}): {delta:e}"
            );
        }
    }

    /// Documentation-grade convention gate: the symmetrized-Mulliken transition
    /// charge of an ANTISYMMETRIC density vanishes identically (this is what
    /// removes every Coulomb-type channel from the antisymmetric sector). The
    /// raw one-sided `diag(D_a·S)` populations do NOT vanish — which is why the
    /// symmetrized convention (Niehaus review Eq. 16) is part of the frozen
    /// THEORY.md contract rather than an implementation accident.
    #[test]
    fn antisymmetric_density_carries_no_symmetrized_transition_charge() {
        let (generated, _) = generated_water();
        let potential = &generated.scc_potential;
        let n = potential.overlap.nrows();
        let (_, d_anti) = split_symmetric_antisymmetric(&random_matrix(n, 13));
        let nshell = potential.reference_shell_populations.len();
        // Symmetrized convention: q_sh(D) from ½(D·S + S·D) diag — realized by
        // averaging the one-sided populations of D and Dᵀ.
        let zero_ref = vec![0.0; nshell];
        let q_d =
            mulliken_shell_charges(&zero_ref, &d_anti, &potential.overlap, &potential.ao_shell)
                .expect("q(D)");
        let q_dt = mulliken_shell_charges(
            &zero_ref,
            &d_anti.transpose(),
            &potential.overlap,
            &potential.ao_shell,
        )
        .expect("q(Dᵀ)");
        for (a, b) in q_d.iter().zip(q_dt.iter()) {
            assert!(
                (a + b).abs() < 1.0e-13,
                "symmetrized transition charge not zero: {a} + {b}"
            );
        }
    }
}
