// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Spin-adapted response kernels on TRANSITION densities (THEORY.md §1–§3).
//!
//! The CPSCF kernels ([`crate::hessian::cpscf`]) are defined on SYMMETRIC
//! density perturbations. A one-sided transition density `D = C_v X C_oᵀ` is
//! not symmetric, so this module adds the missing piece: the exchange kernel
//! on the antisymmetric part.
//!
//! # The antisymmetric exchange channel
//!
//! Every Coulomb-type channel (γ2/3/4, first-order, AES, D4, VSH, exchange
//! charge-response) reads the density through symmetrized Mulliken
//! descriptors, which annihilate an antisymmetric density (Niehaus review
//! Eq. 16 convention). Only the direct exchange can act on `D_a`.
//!
//! The g-xTB exchange is defined by the energy `E = −⅛⟨P, stage[P]⟩` of
//! symmetric densities, with the LINEAR stage map of
//! [`crate::formula::fock::kfock_stage`]. Its derivatives on that manifold
//! say nothing about `D_a`, so the value there is a choice.
//!
//! **Default: zero.** `Ê(P) = E(Sym P)`, the TD-DFTB treatment of γ-kernels.
//! `A − B` is the diagonal of orbital energy differences and the
//! Tamm–Dancoff matrix holds one half of the electron–hole attraction.
//!
//! **`include_antisym_exchange`: the index order of the stage.** Each term of
//! the stage is an exchange contraction `Σ (μκ|λν) D_κλ` whose two-electron
//! integrals are written in a Mulliken or on-site approximation, so the map
//! is already defined for a one-sided `D`. An exchange operator obeys
//! `F[Dᵀ] = F[D]ᵀ`, which fixes
//!
//! ```text
//!   F[D] = −⅛ ( stage[D] + stage[Dᵀ]ᵀ ),
//!   F[D_s] = −⅛ ( stage[D_s] + stage[D_s]ᵀ )      (the production Fock map)
//!   F[D_a] = −⅛ ( stage[D_a] − stage[D_a]ᵀ )      ([`AntisymmetricExchange`])
//! ```
//!
//! The two sectors do not mix, and `F[D_a]` is the antisymmetric part of the
//! trace gradient `K₁[D_a]ᵀ` of [`exchange_direct_kernel_general`]
//! (`docs/theory.md` (15.15)). With `K_s` and `K_a` the
//! projections of the two halves onto the excitation space,
//!
//! ```text
//!   A = Δε + K_s + K_a,   B = K_s − K_a,
//!   A + B = Δε + 2K_s,    A − B = Δε + 2K_a.
//! ```
//!
//! `A + B`, and with it every static property, is the same in both choices.
//! `A` then contains the whole electron–hole attraction and `B` the small
//! exchange integrals between two transition densities.
//!
//! `K₁` itself, without the transpose, is the FROBENIUS gradient. On `D_a` it
//! has the opposite sign, so using it as the kernel removes the attraction
//! from `A` and puts it into `B`.
//!
//! # Spin adaptation (closed shell, THEORY.md §2)
//!
//! ```text
//!   𝒦^S[D] = 2·[ K_coul[D_s] + (qresp+vsh)[D_s] + K_exch[D] ]   (singlet)
//!   𝒦^T[D] = 2·[ W_spin[D_s]                    + K_exch[D] ]   (triplet)
//! ```
//!
//! with `K_coul` = the production non-exchange analytic kernel and
//! `K_exch[D]` = production `direct(D_s)`. The antisymmetric exchange adds
//! `2·F[D_a]` to either channel. The factor 2 is the spin summation (`K^αα ± K^αβ`; exchange
//! is spin-diagonal with `K^αα_exch = 2·K_exch`, and for the triplet every
//! charge-coupled leg cancels between the spin channels).

use crate::calculator::ElectronicState;
use crate::error::{GxtbError, Result};
use crate::formula::fock::{kfock_stage, kfock_stage_density_adjoint};
use crate::hessian::cpscf::{OccVirtResponsePropagator, cpscf_analytic_kernel_apply};
use crate::hessian::cpscf_kernel_misc::spin_polarization_kernel;
use crate::integrals::{GeneratedSccPotential, GeneratedScfOptions, UnifiedExchangeKernelInputs};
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

/// `K₁[D] = −⅛(stage[D]ᵀ + ∇_P tr(D·stage[P]))`, the Frobenius gradient of
/// the trace form `−⅛ tr(P·stage[P])` on a GENERAL density. Its transpose is
/// the Fock-type operator (module docs). `None` when the unified exchange is disabled/absent.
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

/// The spin-adapted exchange of an antisymmetric transition density,
/// `2·F[D_a] = −¼(stage[D_a] − stage[D_a]ᵀ)` (module docs). The factor 2 is
/// the same-spin exchange `K^αα_exch = 2·K_exch`: it serves a closed-shell
/// singlet, a closed-shell triplet and each spin of an open shell, which do
/// not couple in this sector.
pub(crate) struct AntisymmetricExchange {
    inputs: UnifiedExchangeKernelInputs,
}

impl AntisymmetricExchange {
    /// `None` when the model has no unified exchange.
    pub(crate) fn new(
        state: &ElectronicState,
        potential: &GeneratedSccPotential,
        options: &GeneratedScfOptions,
    ) -> Result<Option<Self>> {
        if !options.include_ofx {
            return Ok(None);
        }
        let charges = converged_shell_charges(state, potential)?;
        Ok(potential
            .unified_exchange_kernel_inputs(&charges)
            .map(|inputs| Self { inputs }))
    }

    /// The image of the antisymmetric part of `d`; the symmetric part of `d`
    /// is not read. `potential` is the one the inputs were taken from.
    pub(crate) fn apply(&self, potential: &GeneratedSccPotential, d: &Matrix) -> Result<Matrix> {
        let (_, antisymmetric) = split_symmetric_antisymmetric(d);
        let stage = kfock_stage(
            &antisymmetric,
            &potential.overlap,
            &self.inputs.g_shell,
            &self.inputs.k_atom,
            &self.inputs.shell_lambda,
            &self.inputs.ri,
            &potential.ao_shell,
            &self.inputs.ao_atom,
        )?;
        Ok(stage.sub(&stage.transpose())?.scaled(-0.25))
    }
}

/// Singlet transition-density kernel `𝒦^S[D]` (module docs): the production
/// closed-shell kernel of the symmetric part of `D`, spin-adapted.
pub(crate) fn apply_singlet_kernel(
    state: &ElectronicState,
    potential: &mut GeneratedSccPotential,
    options: &GeneratedScfOptions,
    d: &Matrix,
) -> Result<Matrix> {
    let (d_sym, _) = split_symmetric_antisymmetric(d);
    Ok(cpscf_analytic_kernel_apply(state, potential, options, &d_sym)?.scaled(2.0))
}

/// Triplet transition-density kernel `𝒦^T[D]` (module docs): the W-spin
/// magnetization channel plus the spin-diagonal exchange, both of the
/// symmetric part of `D`; every Coulomb-type channel cancels between the spin
/// channels.
pub(crate) fn apply_triplet_kernel(
    state: &ElectronicState,
    potential: &GeneratedSccPotential,
    d: &Matrix,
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
    if potential.density_head.is_some() {
        let base = state.density.as_ref().ok_or_else(|| {
            GxtbError::InvalidInput("response kernel requires the converged density".into())
        })?;
        if let Some((_, spin)) = crate::hessian::cpscf_kernel_misc::density_head_kernel(
            potential,
            base,
            None,
            None,
            Some(&d_sym),
        )? {
            kernel.add_assign(&spin)?;
        }
    }
    let q_base = converged_shell_charges(state, potential)?;
    if let Some(components) = potential.unified_exchange_components(&d_sym, &q_base)? {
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

    /// Pair symmetry `⟨Y, 𝒦[X]⟩ = ⟨X, 𝒦[Y]⟩` for random NON-symmetric X, Y:
    /// both spin channels and the antisymmetric exchange.
    #[test]
    fn kernels_are_pair_symmetric() {
        let (mut generated, options) = generated_water();
        let n = generated.overlap.nrows();
        let x = random_matrix(n, 23);
        let y = random_matrix(n, 57);
        let state = &generated.electronic_state;
        let mut images = Vec::new();
        for d in [&x, &y] {
            let singlet = apply_singlet_kernel(state, &mut generated.scc_potential, &options, d)
                .expect("singlet");
            let potential = &generated.scc_potential;
            let triplet = apply_triplet_kernel(state, potential, d).expect("triplet");
            let antisymmetric = AntisymmetricExchange::new(state, potential, &options)
                .expect("exchange inputs")
                .expect("exchange enabled")
                .apply(potential, d)
                .expect("antisymmetric exchange");
            assert!(antisymmetric.max_abs() > 1.0e-4);
            images.push([singlet, triplet, antisymmetric]);
        }
        for (index, name) in ["singlet", "triplet", "antisymmetric"].iter().enumerate() {
            let lhs = frobenius_dot(&y, &images[0][index]);
            let rhs = frobenius_dot(&x, &images[1][index]);
            assert!(
                (lhs - rhs).abs() < 1.0e-11 * lhs.abs().max(1.0),
                "{name} pair symmetry: {lhs} vs {rhs}"
            );
        }
    }

    /// Two-electron integrals of real orbitals do not change when the two
    /// functions of one electron are exchanged. In the exchange map
    /// `F[D]_mn = Σ (mk|ln) D_kl` this moves the row of the image into the
    /// density: `T(mn; kl) = T(kn; ml)`. It ties the antisymmetric sector to
    /// the symmetric one, which the energy fixes, so it decides the sign of
    /// `F[D_a]` without another convention.
    ///
    /// The Mulliken terms and the on-site terms have this symmetry; the
    /// bond-order correction, which acts on one placement of the density
    /// alone, does not, and is left out here.
    #[test]
    fn the_exchange_tensor_has_the_permutation_symmetry_of_real_integrals() {
        let (generated, options) = generated_water();
        let state = &generated.electronic_state;
        let potential = &generated.scc_potential;
        let mut exchange = AntisymmetricExchange::new(state, potential, &options)
            .expect("inputs")
            .expect("exchange enabled");
        let zero = Matrix::zeros(
            exchange.inputs.k_atom.nrows(),
            exchange.inputs.k_atom.ncols(),
        );
        exchange.inputs.k_atom = zero;
        let n = potential.overlap.nrows();
        let inputs = &exchange.inputs;
        let symmetric = |d: &Matrix| -> Matrix {
            let stage = kfock_stage(
                d,
                &potential.overlap,
                &inputs.g_shell,
                &inputs.k_atom,
                &inputs.shell_lambda,
                &inputs.ri,
                &potential.ao_shell,
                &inputs.ao_atom,
            )
            .expect("stage");
            let mut image = stage.transpose();
            image.add_assign(&stage).expect("sum");
            image.scaled(-0.25)
        };
        // Defect of `T(mn; kl) − T(kn; ml)` for `F[D_s] + weight·F[D_a]`.
        let defect = |weight: f64| -> f64 {
            let images: Vec<Matrix> = (0..n * n)
                .map(|index| {
                    let mut d = Matrix::zeros(n, n);
                    d[(index / n, index % n)] = 1.0;
                    let (d_sym, _) = split_symmetric_antisymmetric(&d);
                    let mut image = symmetric(&d_sym);
                    image
                        .add_scaled_assign(&exchange.apply(potential, &d).expect("image"), weight)
                        .expect("sum");
                    image
                })
                .collect();
            let mut worst = 0.0_f64;
            for m in 0..n {
                for nu in 0..n {
                    for k in 0..n {
                        for l in 0..n {
                            let direct = images[k * n + l][(m, nu)];
                            let exchanged = images[m * n + l][(k, nu)];
                            worst = worst.max((direct - exchanged).abs());
                        }
                    }
                }
            }
            worst
        };
        let (kept, absent, reversed) = (defect(1.0), defect(0.0), defect(-1.0));
        println!(
            "permutation defect: {kept:.3e} kept, {absent:.3e} absent, {reversed:.3e} reversed"
        );
        assert!(kept < 1.0e-12, "{kept:e}");
        assert!(absent > 1.0e-2 && reversed > 1.0e-2);
    }

    /// The singlet kernel reproduces `2 × cpscf_analytic_kernel_apply` (the
    /// production closed-shell kernel, exchange included) on symmetric input.
    #[test]
    fn singlet_kernel_matches_production_on_symmetric_input() {
        let (mut generated, options) = generated_water();
        let n = generated.overlap.nrows();
        let (d_sym, _) = split_symmetric_antisymmetric(&random_matrix(n, 41));
        let state = &generated.electronic_state;
        let production =
            cpscf_analytic_kernel_apply(state, &mut generated.scc_potential, &options, &d_sym)
                .expect("production kernel")
                .scaled(2.0);
        let mine = apply_singlet_kernel(state, &mut generated.scc_potential, &options, &d_sym)
            .expect("singlet");
        let delta = max_abs_diff(&mine, &production);
        assert!(delta < 1.0e-11, "singlet vs production: {delta:e}");
    }

    /// The triplet kernel on a SYMMETRIC perturbation equals the UCPHF
    /// spin-difference response `K^αα − K^αβ` at the closed-shell reference
    /// (`δP_α = +D_s, δP_β = −D_s`, α-Fock response).
    #[test]
    fn triplet_kernel_matches_ucphf_on_symmetric_input() {
        let (mut generated, options) = generated_water();
        let n = generated.overlap.nrows();
        let (d_sym, _) = split_symmetric_antisymmetric(&random_matrix(n, 77));
        let state = &generated.electronic_state;
        let half = state
            .density
            .as_ref()
            .expect("converged density")
            .scaled(0.5);
        let minus = d_sym.scaled(-1.0);
        let alpha = ucphf_analytic_kernel_apply(
            state,
            &mut generated.scc_potential,
            &options,
            &half,
            &half,
            &d_sym,
            &minus,
        )
        .expect("ucphf kernel")
        .0;
        let mine = apply_triplet_kernel(state, &generated.scc_potential, &d_sym).expect("triplet");
        let delta = max_abs_diff(&mine, &alpha);
        assert!(delta < 1.0e-11, "triplet vs UCPHF: {delta:e}");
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
