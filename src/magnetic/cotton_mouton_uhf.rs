// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! The Cotton–Mouton hypermagnetizability `η(B,B,F,F)` on a COLLINEAR
//! OPEN-SHELL reference — Open-shell Cotton-Mouton (theory §33.5; design §13).
//!
//! # What this is
//!
//! The closed-shell assembly of [`crate::magnetic::cotton_mouton`] (theory
//! §33.2–33.4) written PER SPIN CHANNEL. Theory §33.5.2 locates the three
//! places — and only three — where that assembly is restricted-specific:
//!
//! 1. **The propagator.** Every `U`, `ε`, `ε_o` and every `C(·)Cᵀ` transform
//!    is the channel's own (`f = 1`), on the two UCPHF propagators the field
//!    legs are solved on. The sector algebra of §33.3 never used `f = 2`.
//! 2. **The kernels.** The pair-local Hermitian kernel COUPLES the channels
//!    (charge and AES on `δP^α + δP^β`, the spin sector on the difference —
//!    `ucphf_analytic_kernel_apply_sectors` with `PairLocalOnly`) and so
//!    does its third order (`unrestricted_g_bilinear_sectors`); the exchange
//!    kernels do NOT: each channel's `K^σ_x`, `K^{anti,σ}_x`, metric-slot
//!    derivatives and second-order slot map run at that channel's own density
//!    with the open-shell weight 2 (the same 2 the finite-`B` UHF Hamiltonian
//!    applies). The OFX `λ(q)` chain depends on the TOTAL Mulliken charges, so
//!    every chain term takes `q[D] = q[D^α] + q[D^β]`.
//! 3. **The trace weights.** Every closed-shell row is `Σ_σ` of the same row
//!    with `f = 1`, and the gauge-invariant energy-weighted density is
//!    `W^σ = P^σF^σP^σ` (no `½`).
//!
//! Nothing else changes: the parity rule of §33.1, the term table of §33.2
//! row by row, the pairing functional of §6.3 with its metric-carrying rows,
//! the four places the charge chain enters, and the assert-not-symmetrize
//! discipline — every identity the closed shell measures is measured here on
//! the channel sums, plus one the closed shell cannot: the CLOSED-SHELL LIMIT
//! (a singlet converged `force_unrestricted` must give the restricted `η`
//! through code that shares no assembly with it).
//!
//! # What is reused, and what is new
//!
//! Reused unchanged: the mixed-pair construction (`magnetic::mixed_pair`,
//! now split into prepare/solve/finish over an `AntiHermitianKernel`),
//! the second-order multiplier, the `_UU` algebra of `assembly_2np1`, the
//! pair-local/exchange sector split, the exact charge chains. New: the
//! two-block anti-Hermitian sector (`UnrestrictedImaginarySector`), the
//! per-channel frozen second-order Fock (`FrozenSecondOrderFock`, one block
//! per channel with the coupled kernel image), the field second order on
//! the unrestricted pair solve with the field zeros in the frozen slot, and
//! this file's channel-summed rows.

use crate::error::{GxtbError, Result};
use crate::hessian::cpscf::{KernelSectors, refuse_smeared_reference};
use crate::hessian::cpscf_uhf::{UcphfSystem, ucphf_analytic_kernel_apply_sectors};
use crate::integrals::{GeneratedScfOptions, GeneratedScfState};
use crate::magnetic::cotton_mouton::FourthOrderGroups;
use crate::magnetic::giao::MagneticModel;
use crate::magnetic::mixed_pair::{
    MixedPairChannel, MixedPairOperators, charge_response, frozen_exchange_charge_chain,
    kernel_charge_chain, metric_slot_charge_chain, mixed_field_magnetic_pair_unrestricted,
};
use crate::magnetic::scf_complex::ComplexMatrix;
use crate::magnetic::susceptibility::{
    AntiHermitianKernel, ExchangeSlots, ImaginaryResponse, MagneticOperators,
    OPEN_SHELL_EXCHANGE_SCALE, ReferenceDensities, UnrestrictedImaginarySector, trace_product,
};
use crate::matrix::Matrix;
use crate::response::assembly_2np1::{
    UnrestrictedFieldParts, density_uu_core, energy_weighted_first_core,
    field_first_order_legs_unrestricted, scale_columns, scale_rows, second_order_multiplier, to_ao,
    trace_ab, unrestricted_system,
};
use crate::response::perturbation::Provenance;
use crate::response::polarizability::{
    field_coupling_operators, static_polarizability_and_response_with_config,
};
use crate::response::second_order::{
    FrozenPairUnrestricted, second_order_pair_response_unrestricted,
};
use crate::response::solver::ResponseSystem;
use crate::response::solver_config::ResponseSolverConfig;
use crate::response::third_derivative::{SpinDensities, unrestricted_g_bilinear_sectors};

/// The caller label every `trace_ab` in this file reports under.
const CM3: &str = "cotton_mouton (open-shell Cotton-Mouton)";

/// One spin channel's objects of the open-shell mixed-pair report.
#[derive(Debug)]
pub struct MixedPairChannelReport {
    /// `A^{(B_αF_γ),σ}` (AO, real antisymmetric), `[B axis][F axis]`.
    pub density: [[Matrix; 3]; 3],
    /// `Ũ^{(B_αF_γ),σ}` (MO), same indexing.
    pub amplitude: [[Matrix; 3]; 3],
    /// `ε̃^{(B_αF_γ),σ}_o` (square MO layout, `oo` block), same indexing.
    pub multiplier: [[Matrix; 3]; 3],
    /// `𝔉̃^{(B_αF_γ),σ}` without the mixed density's own kernel image (AO,
    /// real antisymmetric).
    pub mixed_frozen: [[Matrix; 3]; 3],
    /// `W̃^{(B_αF_γ),σ}` (AO, real antisymmetric).
    pub energy_weighted: [[Matrix; 3]; 3],
    /// `P^{F_γ,σ}` (AO, real symmetric).
    pub field_density: [Matrix; 3],
    /// `P^{(F_γF_δ),σ}` (AO, real symmetric).
    pub field_second_density: [[Matrix; 3]; 3],
}

/// The open-shell mixed pairs, the third derivative and the fourth-order
/// rows of one collinear open-shell reference, with every identity the
/// closed-shell report carries MEASURED on the channel sums (the
/// `MixedPairReport` fields, per channel where they are matrices).
#[derive(Debug)]
pub struct MixedPairReportUnrestricted {
    /// The per-channel objects, `[α, β]`.
    pub channels: [MixedPairChannelReport; 2],
    /// Worst antisymmetry of `ε̃^{(BF),σ}_o` over the pairs and channels.
    pub multiplier_antisymmetry: f64,
    /// Worst disagreement of the two independent forms of `ε̃^{(BF),σ}_o`,
    /// read against the larger of the multiplier and the `oo` block of the
    /// second-order Fock (five β-channel multipliers of the water cation are
    /// symmetry zeros at 1e-18; see `MixedFieldMagneticPair::multiplier_form_gap`).
    pub multiplier_form_gap: f64,
    /// Worst antisymmetry of the mixed energy-weighted core.
    pub energy_weighted_antisymmetry: f64,
    /// Worst disagreement between `W̃^{(BF),σ}` from the multiplier and from
    /// the closed form `P^σ𝔉^σP^σ` (`f = 1`).
    pub energy_weighted_gap: f64,
    /// Worst antisymmetry of the normalization `T̃^σ_oo`.
    pub normalization_antisymmetry: f64,
    /// Worst antisymmetry of the mixed densities.
    pub density_antisymmetry: f64,
    /// `E^{(B_αB_βF_γ)} = −∂χ_{αβ}/∂F_γ` (a.u.), channel-summed.
    pub third_derivative: [[[f64; 3]; 3]; 3],
    /// `max|E^{(αβγ)} − E^{(βαγ)}|`, measured.
    pub third_derivative_symmetry: f64,
    /// `max|E^{(αβγ)}|`.
    pub third_derivative_scale: f64,
    /// `Tr(F_x·P^σ) = 2E_x` on the exchange block of the frozen second-order
    /// Fock, worst over channels and `(α,β)`.
    pub frozen_fock_exchange_homogeneity: f64,
    /// The `(BB|FF)` fourth-order term table, row by row, channel-summed.
    pub fourth_order: FourthOrderGroups,
    /// §6.4 (ii) on the two mixed pairings, measured on the channel sums.
    pub pairing_asymmetry: f64,
    /// `W^{(FF),σ} = W^{δ,σ} + W^{(FF),σ}_UU` against `P^σF^σP^σ` expanded to
    /// second order, worst over pairs and channels, relative.
    pub field_energy_weighted_gap: f64,
    /// `P^{(FF),σ}` of the pair solve against `P^{δ,σ} + P^{(FF),σ}_UU` — the
    /// same density by two routes, worst relative.
    pub field_density_gap: f64,
    /// The exchange charge chain's affinity, worst over every chain.
    pub lambda_chain_nonlinearity: f64,
    /// `max |(ε_a − ε_i)U^{F,σ}_ai + 𝔽^{F,σ}_ai| / max |𝔽^{F,σ}_vo|` over the
    /// field legs and channels — the first-order FIELD equation the row form
    /// of the mixed multiplier and the pair right-hand sides stand on,
    /// MEASURED on the legs as handed in.
    pub field_leg_residual: f64,
    /// `max |(ε_a − ε_i)Ũ^σ_ai + G̃^σ_ai − ε_i Σ̃_ai| / max |G̃^σ_vo|` over the
    /// magnetic legs and channels — the first-order MAGNETIC equation.
    pub magnetic_leg_residual: f64,
    /// The α↔β symmetry of `⟨P^{(FF)}_UU, g[iA_α, iA_β]⟩`, relative.
    pub lambda_chain_symmetry: f64,
    /// `max|E^{(αβγδ)} − E^{(βαγδ)}| / max|E|`.
    pub fourth_order_symmetry_ab: f64,
    /// The same for γ↔δ.
    pub fourth_order_symmetry_gd: f64,
    /// Every CPSCF converged.
    pub converged: bool,
    /// Largest relative residual over every solve.
    pub max_residual: f64,
    /// Most iterations any one solve needed.
    pub max_iterations: usize,
    /// Solver and model warnings, verbatim.
    pub warnings: Vec<String>,
}

type Grid3 = [[Matrix; 3]; 3];

/// Open-shell Cotton-Mouton: the mixed pairs, the third derivative and the fourth-order
/// rows of the Cotton–Mouton hypermagnetizability on a converged COLLINEAR
/// OPEN-SHELL state (theory §33.5). The closed-shell twin is
/// [`crate::magnetic::cotton_mouton::mixed_magnetic_field_pairs`].
///
/// # Errors
/// A restricted reference (the closed-shell driver serves it), a
/// Fermi-smeared reference, a periodic cell (through the field response's own
/// refusal), a missing channel density/Fock/count, a model whose exchange
/// charge chain is not affine in the shell charges, and whatever the solves
/// refuse.
#[allow(clippy::too_many_lines)]
pub fn mixed_magnetic_field_pairs_unrestricted(
    generated: &mut GeneratedScfState,
    options: &GeneratedScfOptions,
    model: MagneticModel,
    config: &ResponseSolverConfig,
) -> Result<MixedPairReportUnrestricted> {
    config.validate()?;
    if generated.unrestricted_scf.is_none() {
        return Err(GxtbError::InvalidInput(
            "the open-shell Cotton-Mouton assembly needs a collinear OPEN-SHELL \
             reference; a closed shell is served by mixed_magnetic_field_pairs"
                .to_string(),
        ));
    }
    refuse_smeared_reference(
        &generated.electronic_state,
        "the open-shell mixed magnetic x field pairs and eta(B,B,F,F) (open-shell Cotton-Mouton)",
    )?;
    let missing = |what: &str| {
        GxtbError::InvalidInput(format!(
            "the open-shell Cotton-Mouton assembly needs the converged {what} on the state"
        ))
    };
    let (p_alpha, p_beta, fock_ao) = {
        let state = &generated.electronic_state;
        (
            state
                .alpha_density
                .clone()
                .ok_or_else(|| missing("alpha density"))?,
            state
                .beta_density
                .clone()
                .ok_or_else(|| missing("beta density"))?,
            [
                state
                    .alpha_fock
                    .clone()
                    .ok_or_else(|| missing("alpha Fock"))?,
                state
                    .beta_fock
                    .clone()
                    .ok_or_else(|| missing("beta Fock"))?,
            ],
        )
    };
    let mut p_total = p_alpha.clone();
    p_total.add_assign(&p_beta)?;
    let n_ao = p_alpha.nrows();
    let channel_density = [&p_alpha, &p_beta];
    // ONE orbital set per channel for both sectors: the field legs are solved
    // on these propagators and the magnetic sector inverts against them.
    let ucphf: UcphfSystem = unrestricted_system(generated)?;
    let propagators = [&ucphf.alpha, &ucphf.beta];
    let response_system = ResponseSystem::molecular_unrestricted(&ucphf)?;
    let zero_ao = || Matrix::zeros(n_ao, n_ao);
    let grid = || -> Grid3 { std::array::from_fn(|_| std::array::from_fn(|_| zero_ao())) };
    let two_grids = || -> [Grid3; 2] { [grid(), grid()] };
    let hadamard = |a: &Matrix, b: &Matrix| -> Matrix {
        let mut out = zero_ao();
        for r in 0..n_ao {
            for c in 0..n_ao {
                out[(r, c)] = a[(r, c)] * b[(r, c)];
            }
        }
        out
    };
    let exchange_scale = OPEN_SHELL_EXCHANGE_SCALE;

    // ---- the field first order, per channel -------------------------------
    let (polarizability, field_response) =
        static_polarizability_and_response_with_config(generated, options, config)?;
    let mut warnings: Vec<String> = polarizability.warnings.clone();
    let mut converged = polarizability.converged;
    let mut max_residual = polarizability.max_cg_residual;
    let mut max_iterations = 0usize;
    let dp_alpha = field_response
        .dp_alpha
        .as_ref()
        .ok_or_else(|| missing("per-spin field density response dP^alpha/dF"))?;
    let dp_beta = field_response
        .dp_beta
        .as_ref()
        .ok_or_else(|| missing("per-spin field density response dP^beta/dF"))?;
    let u_alpha = field_response
        .u_alpha
        .as_ref()
        .ok_or_else(|| missing("alpha field amplitudes U^F"))?;
    let u_beta = field_response
        .u_beta
        .as_ref()
        .ok_or_else(|| missing("beta field amplitudes U^F"))?;
    let field_operators = field_coupling_operators(&mut generated.scc_potential, &p_total)?;
    let legs = field_first_order_legs_unrestricted(
        generated,
        options,
        &ucphf,
        &UnrestrictedFieldParts {
            field_operators: &field_operators,
            dp_alpha,
            dp_beta,
            u_alpha,
            u_beta,
        },
    )?;
    let leg = |s: usize, axis: usize| &legs[s][axis];
    // The first-order field equation on the legs, per channel, MEASURED:
    // `(ε_a − ε_i) U^{F,σ}_ai + 𝔽^{F,σ}_ai = 0` with 𝔽 the full first-order
    // Fock (the coupled kernel included).
    let mut field_leg_residual = 0.0_f64;
    for s in 0..2 {
        let prop = propagators[s];
        let eps = &prop.orbital_energies;
        for axis in 0..3 {
            let l = leg(s, axis);
            let mut worst = 0.0_f64;
            let mut scale = 0.0_f64;
            for &i in prop.occupied() {
                for &a in prop.virtuals() {
                    let residual = (eps[a] - eps[i]) * l.rotation[(a, i)] + l.fock_mo[(a, i)];
                    worst = worst.max(residual.abs());
                    scale = scale.max(l.fock_mo[(a, i)].abs());
                }
            }
            field_leg_residual = field_leg_residual.max(worst / scale.max(1.0e-300));
        }
    }
    // `K^{pl,σ}[P^{F_γ}]` — the coupled pair-local kernel WITHOUT the exchange
    // sector (theory §33.5.2 item 2), and the full `K^σ[P^{F_γ}]` for the
    // closed-form cross-check of `W^{(FF)}` below.
    let mut k_pl_f: [[Matrix; 3]; 2] = [
        std::array::from_fn(|_| zero_ao()),
        std::array::from_fn(|_| zero_ao()),
    ];
    let mut k_full_f: [[Matrix; 3]; 2] = [
        std::array::from_fn(|_| zero_ao()),
        std::array::from_fn(|_| zero_ao()),
    ];
    for axis in 0..3 {
        for (sectors, target) in [
            (KernelSectors::PairLocalOnly, &mut k_pl_f),
            (KernelSectors::All, &mut k_full_f),
        ] {
            let (ka, kb) = ucphf_analytic_kernel_apply_sectors(
                &generated.electronic_state,
                &mut generated.scc_potential,
                options,
                &p_alpha,
                &p_beta,
                &legs[0][axis].density,
                &legs[1][axis].density,
                sectors,
            )?;
            target[0][axis] = ka;
            target[1][axis] = kb;
        }
    }

    // ---- the field second order, per channel ------------------------------
    //
    // Theory §6.1's split, per channel: the `_UU` blocks (products of the
    // channel's first-order amplitudes) in the first-order-only rows, and the
    // SOLVED variation `x^{(FF),σ} = (δU^σ_{·o}, ε^{(FF),σ}_o)` with its
    // `P^{δ,σ}`, `W^{δ,σ}` in the pairing term `ρ^{(BB)}(x^{(FF)})` and nowhere
    // else. The pair solve is the unrestricted the open-shell frozen-kernel engine pair with the field
    // zeros in the frozen slot (`F^{(FF)}_frozen = 0`, `S^{(FF)} = 0`,
    // `F^{(F)}_P = 0`).
    let frozen_zero = FrozenPairUnrestricted {
        fock: None,
        overlap: None,
        fock_p_a: None,
        fock_p_b: None,
        provenance: Provenance::Analytic,
    };
    let f_eps: [Vec<f64>; 2] = [0, 1].map(|s| {
        propagators[s]
            .occupations
            .iter()
            .zip(propagators[s].orbital_energies.iter())
            .map(|(f, e)| f * e)
            .collect()
    });
    let mut g_ff = two_grids();
    let mut p_ff_uu = two_grids();
    let mut w_ff_uu = two_grids();
    let mut k_full_ff_uu = two_grids();
    let mut k_pl_ff_uu = two_grids();
    let mut u_delta_ff = two_grids();
    let mut eps_delta_ff = two_grids();
    let mut p_delta_ff = two_grids();
    let mut w_delta_ff = two_grids();
    let mut k_full_delta_ff = two_grids();
    let mut k_pl_delta_ff = two_grids();
    let mut p_ff = two_grids();
    let mut field_energy_weighted_gap = 0.0_f64;
    let mut field_density_gap = 0.0_f64;
    for gamma in 0..3 {
        for delta in gamma..3 {
            let pair = second_order_pair_response_unrestricted(
                generated,
                options,
                config,
                &ucphf,
                &response_system,
                [leg(0, gamma), leg(1, gamma)],
                [leg(0, delta), leg(1, delta)],
                &frozen_zero,
            )?;
            converged &= pair.report.converged;
            max_residual = max_residual.max(pair.report.max_residual);
            max_iterations = max_iterations.max(pair.report.iterations);
            warnings.extend(pair.report.warnings.iter().cloned());
            let solved = pair.u_vo.to_ov_matrices(&response_system)?;
            if solved.len() != 2 {
                return Err(GxtbError::InvalidInput(format!(
                    "open-shell Cotton-Mouton: the field pair ({gamma}, {delta}) returned {} spin block(s) for 2",
                    solved.len()
                )));
            }
            // `K^σ[P^{(FF)}]` on the FULL second-order densities (coupled).
            let (kf_alpha, kf_beta) = ucphf_analytic_kernel_apply_sectors(
                &generated.electronic_state,
                &mut generated.scc_potential,
                options,
                &p_alpha,
                &p_beta,
                &pair.p_ab[0],
                &pair.p_ab[1],
                KernelSectors::All,
            )?;
            let k_full_pab = [kf_alpha, kf_beta];
            let mut rotation: Vec<Matrix> = Vec::with_capacity(2);
            let mut multiplier: Vec<Matrix> = Vec::with_capacity(2);
            let mut p_delta: Vec<Matrix> = Vec::with_capacity(2);
            let mut w_delta: Vec<Matrix> = Vec::with_capacity(2);
            let mut p_uu: Vec<Matrix> = Vec::with_capacity(2);
            let mut w_uu: Vec<Matrix> = Vec::with_capacity(2);
            let mut fock_ff: Vec<Matrix> = Vec::with_capacity(2);
            for s in 0..2 {
                let prop = propagators[s];
                let norb = prop.num_orbitals();
                let occupied = prop.occupied_indices();
                let virtuals = prop.virtual_indices();
                let occupations = &prop.occupations;
                // `U^{(FF),σ}`: the closed-form `oo` block and the solved `vo`.
                let mut full = Matrix::zeros(norb, norb);
                for (r, &i) in occupied.iter().enumerate() {
                    for (c, &j) in occupied.iter().enumerate() {
                        full[(i, j)] = pair.u_oo[s][(r, c)];
                    }
                }
                for &v in &virtuals {
                    for &i in &occupied {
                        full[(v, i)] = solved[s][(v, i)];
                    }
                }
                // The FULL second-order Fock of the channel, `g^σ + K^σ[P^{(FF)}]`
                // (the field frozen block is zero), and the multiplier
                // evaluated AFTER the `vo` solve from it — the full
                // variational variable rather than its `vo` half (§6.1).
                let mut fock = pair.fock_ab_bilinear_ao[s].clone();
                fock.add_assign(&k_full_pab[s])?;
                let fock_mo = prop.fock_to_mo(&fock)?;
                let eps_o =
                    second_order_multiplier(prop, leg(s, gamma), leg(s, delta), &full, &fock_mo)?;
                // `P^δ = C(δU f + f δUᵀ)Cᵀ`, `W^δ = C(δU fε + fε δUᵀ + f ε^δ_o)Cᵀ`.
                let occupied_cols = scale_columns(&full, occupations);
                let mut p_delta_core = occupied_cols.transpose();
                p_delta_core.add_assign(&occupied_cols)?;
                let pd = to_ao(prop, &p_delta_core)?;
                let wd = to_ao(prop, &energy_weighted_first_core(prop, &full, &eps_o)?)?;
                // The `_UU` blocks (§4): first-order objects only.
                let (ug, ud) = (&leg(s, gamma).rotation, &leg(s, delta).rotation);
                let (eg, ed) = (&leg(s, gamma).multiplier_mo, &leg(s, delta).multiplier_mo);
                let pu = to_ao(prop, &density_uu_core(ug, ud, occupations)?)?;
                let w_uu_core = {
                    let mut core = scale_columns(ug, &f_eps[s]).mul(&ud.transpose())?;
                    core.add_assign(&scale_columns(ud, &f_eps[s]).mul(&ug.transpose())?)?;
                    core.add_assign(&scale_columns(ug, occupations).mul(ed)?)?;
                    core.add_assign(&scale_rows(ed, occupations).mul(&ug.transpose())?)?;
                    core.add_assign(&scale_columns(ud, occupations).mul(eg)?)?;
                    core.add_assign(&scale_rows(eg, occupations).mul(&ud.transpose())?)?;
                    core
                };
                let wu = to_ao(prop, &w_uu_core)?;
                rotation.push(full);
                multiplier.push(eps_o);
                p_delta.push(pd);
                w_delta.push(wd);
                p_uu.push(pu);
                w_uu.push(wu);
                fock_ff.push(fock);
            }
            // The coupled kernel images of the `_UU` and `δ` densities, full
            // and pair-local.
            let mut images =
                |target: &[Matrix; 2], sectors: KernelSectors| -> Result<(Matrix, Matrix)> {
                    ucphf_analytic_kernel_apply_sectors(
                        &generated.electronic_state,
                        &mut generated.scc_potential,
                        options,
                        &p_alpha,
                        &p_beta,
                        &target[0],
                        &target[1],
                        sectors,
                    )
                };
            let p_uu_pair = [p_uu[0].clone(), p_uu[1].clone()];
            let p_delta_pair = [p_delta[0].clone(), p_delta[1].clone()];
            let (kfu_a, kfu_b) = images(&p_uu_pair, KernelSectors::All)?;
            let (kpu_a, kpu_b) = images(&p_uu_pair, KernelSectors::PairLocalOnly)?;
            let (kfd_a, kfd_b) = images(&p_delta_pair, KernelSectors::All)?;
            let (kpd_a, kpd_b) = images(&p_delta_pair, KernelSectors::PairLocalOnly)?;
            let k_full_uu = [kfu_a, kfu_b];
            let k_pl_uu = [kpu_a, kpu_b];
            let k_full_delta = [kfd_a, kfd_b];
            let k_pl_delta = [kpd_a, kpd_b];
            for s in 0..2 {
                // CROSS-CHECK per channel: `W^{(FF),σ} = W^{δ,σ} + W^{(FF),σ}_UU`
                // from the multiplier and the amplitude algebra, against the
                // gauge-invariant `W^σ = P^σF^σP^σ` (`f = 1`, theory §33.5.2
                // item 3) expanded to second order, which never mentions a
                // multiplier. `F^{(γδ),σ} = g^σ + K^σ[P^{(FF)}]` and
                // `F^{γ,σ} = h^γ + K^σ[P^γ]`.
                let mut p_full = p_uu[s].clone();
                p_full.add_assign(&p_delta[s])?;
                let mut route_gap = 0.0_f64;
                for r in 0..n_ao {
                    for c in 0..n_ao {
                        route_gap = route_gap.max((p_full[(r, c)] - pair.p_ab[s][(r, c)]).abs());
                    }
                }
                field_density_gap =
                    field_density_gap.max(route_gap / pair.p_ab[s].max_abs().max(1.0e-300));
                let fock_g = {
                    let mut t = field_operators[gamma].clone();
                    t.add_assign(&k_full_f[s][gamma])?;
                    t
                };
                let fock_d = {
                    let mut t = field_operators[delta].clone();
                    t.add_assign(&k_full_f[s][delta])?;
                    t
                };
                let (pg, pd) = (&leg(s, gamma).density, &leg(s, delta).density);
                let p0 = channel_density[s];
                let f0 = &fock_ao[s];
                let triple =
                    |a: &Matrix, b: &Matrix, c: &Matrix| -> Result<Matrix> { a.mul(b)?.mul(c) };
                let mut w_closed = triple(&p_full, f0, p0)?;
                w_closed.add_assign(&triple(p0, &fock_ff[s], p0)?)?;
                w_closed.add_assign(&triple(p0, f0, &p_full)?)?;
                w_closed.add_assign(&triple(pg, &fock_d, p0)?)?;
                w_closed.add_assign(&triple(pg, f0, pd)?)?;
                w_closed.add_assign(&triple(p0, &fock_g, pd)?)?;
                w_closed.add_assign(&triple(pd, &fock_g, p0)?)?;
                w_closed.add_assign(&triple(pd, f0, pg)?)?;
                w_closed.add_assign(&triple(p0, &fock_d, pg)?)?;
                let mut w_sum = w_delta[s].clone();
                w_sum.add_assign(&w_uu[s])?;
                let mut worst = 0.0_f64;
                for r in 0..n_ao {
                    for c in 0..n_ao {
                        worst = worst.max((w_closed[(r, c)] - w_sum[(r, c)]).abs());
                    }
                }
                field_energy_weighted_gap =
                    field_energy_weighted_gap.max(worst / w_closed.max_abs().max(1.0e-300));
                for (x, y) in [(gamma, delta), (delta, gamma)] {
                    g_ff[s][x][y] = pair.fock_ab_bilinear_ao[s].clone();
                    p_ff_uu[s][x][y] = p_uu[s].clone();
                    w_ff_uu[s][x][y] = w_uu[s].clone();
                    k_full_ff_uu[s][x][y] = k_full_uu[s].clone();
                    k_pl_ff_uu[s][x][y] = k_pl_uu[s].clone();
                    u_delta_ff[s][x][y] = rotation[s].clone();
                    eps_delta_ff[s][x][y] = multiplier[s].clone();
                    p_delta_ff[s][x][y] = p_delta[s].clone();
                    w_delta_ff[s][x][y] = w_delta[s].clone();
                    k_full_delta_ff[s][x][y] = k_full_delta[s].clone();
                    k_pl_delta_ff[s][x][y] = k_pl_delta[s].clone();
                    p_ff[s][x][y] = p_full.clone();
                }
            }
        }
    }
    // The Mulliken shell-charge RESPONSE of every real density the exchange
    // charge chain is contracted with — of the TOTAL density, `q[D^α] +
    // q[D^β]`, because the OFX `λ(q)` chain depends on the total charges.
    // Exact: Mulliken charges are linear in the density.
    let total_of = |a: &Matrix, b: &Matrix| -> Result<Matrix> {
        let mut t = a.clone();
        t.add_assign(b)?;
        Ok(t)
    };
    let dq_f: Vec<Vec<f64>> = (0..3)
        .map(|f| {
            charge_response(
                &generated.scc_potential,
                &p_total,
                &total_of(&legs[0][f].density, &legs[1][f].density)?,
            )
        })
        .collect::<Result<_>>()?;
    let mut dq_uu: [[Vec<f64>; 3]; 3] =
        std::array::from_fn(|_| std::array::from_fn(|_| Vec::new()));
    let mut dq_delta: [[Vec<f64>; 3]; 3] =
        std::array::from_fn(|_| std::array::from_fn(|_| Vec::new()));
    for gamma in 0..3 {
        for delta in 0..3 {
            dq_uu[gamma][delta] = charge_response(
                &generated.scc_potential,
                &p_total,
                &total_of(&p_ff_uu[0][gamma][delta], &p_ff_uu[1][gamma][delta])?,
            )?;
            dq_delta[gamma][delta] = charge_response(
                &generated.scc_potential,
                &p_total,
                &total_of(&p_delta_ff[0][gamma][delta], &p_delta_ff[1][gamma][delta])?,
            )?;
        }
    }

    // ---- the magnetic sector, immutable from here -----------------------
    let state = &*generated;
    let operators = MagneticOperators::build_with_frozen_fock(
        state,
        options,
        model,
        &ReferenceDensities::Unrestricted {
            alpha: &p_alpha,
            beta: &p_beta,
        },
    )?;
    let frozen_fock = operators.frozen_fock.as_ref().ok_or_else(|| {
        GxtbError::InvalidInput(
            "open-shell Cotton-Mouton: build_with_frozen_fock returned no F^(BB)_frozen; the third derivative \
             cannot be assembled without it"
                .to_string(),
        )
    })?;
    if frozen_fock.channels() != 2 || operators.phi.len() != 2 {
        return Err(GxtbError::InvalidInput(format!(
            "open-shell Cotton-Mouton: the magnetic operators carry {} frozen block(s) and {} first-order set(s) \
             for 2 channels",
            frozen_fock.channels(),
            operators.phi.len()
        )));
    }
    let sector =
        UnrestrictedImaginarySector::new(state, &ucphf, operators.shell_charges.clone(), *config)?;
    let mut magnetic: Vec<[ImaginaryResponse; 2]> = Vec::with_capacity(3);
    for axis in 0..3 {
        let solved = sector.solve(
            [&operators.phi[0][axis], &operators.phi[1][axis]],
            Some(&operators.sigma[axis]),
            &format!("B{{{axis}}} (open-shell Cotton-Mouton)"),
        )?;
        for response in &solved {
            converged &= response.converged;
            max_residual = max_residual.max(response.residual);
            max_iterations = max_iterations.max(response.iterations);
        }
        warnings.extend(solved[0].warnings.iter().cloned());
        magnetic.push(solved);
    }
    // The first-order magnetic equation on the legs, per channel, MEASURED:
    // `(ε_a − ε_i) Ũ_ai + G̃_ai − ε_i Σ̃_ai = 0` with G̃ the total first-order
    // magnetic Fock.
    let mut magnetic_leg_residual = 0.0_f64;
    for s in 0..2 {
        let prop = propagators[s];
        let eps = &prop.orbital_energies;
        for axis in 0..3 {
            let m = &magnetic[axis][s];
            let sigma_mo = m.sigma_mo.as_ref().ok_or_else(|| {
                GxtbError::InvalidInput(
                    "open-shell Cotton-Mouton: a magnetic leg without its metric".to_string(),
                )
            })?;
            let mut worst = 0.0_f64;
            let mut scale = 0.0_f64;
            for &i in prop.occupied() {
                for &a in prop.virtuals() {
                    let residual = (eps[a] - eps[i]) * m.amplitude[(a, i)]
                        + m.total_fock_mo[(a, i)]
                        - eps[i] * sigma_mo[(a, i)];
                    worst = worst.max(residual.abs());
                    scale = scale.max(m.total_fock_mo[(a, i)].abs());
                }
            }
            magnetic_leg_residual = magnetic_leg_residual.max(worst / scale.max(1.0e-300));
        }
    }

    // The nine mixed pairs, both channels at once.
    let mut rows = two_grids();
    let mut amplitude_rows = two_grids();
    let mut multiplier_rows = two_grids();
    let mut energy_weighted_rows = two_grids();
    let mut mixed_frozen_rows = two_grids();
    let mut lambda_f = two_grids();
    let mut multiplier_antisymmetry = 0.0_f64;
    let mut multiplier_form_gap = 0.0_f64;
    let mut energy_weighted_antisymmetry = 0.0_f64;
    let mut energy_weighted_gap = 0.0_f64;
    let mut normalization_antisymmetry = 0.0_f64;
    let mut density_antisymmetry = 0.0_f64;
    let mut lambda_chain_nonlinearity = 0.0_f64;
    for b_axis in 0..3 {
        for f_axis in 0..3 {
            let per_channel_operators: [MixedPairOperators<'_>; 2] =
                [0, 1].map(|s| MixedPairOperators {
                    theta: &operators.theta[b_axis],
                    sigma: &operators.sigma[b_axis],
                    field_operator: &field_operators[f_axis],
                    pair_local_kernel_field: &k_pl_f[s][f_axis],
                });
            let channels: [MixedPairChannel<'_>; 2] = [0, 1].map(|s| MixedPairChannel {
                propagator: propagators[s],
                density: channel_density[s],
                magnetic: &magnetic[b_axis][s],
                field: leg(s, f_axis),
                operators: &per_channel_operators[s],
            });
            let pair = mixed_field_magnetic_pair_unrestricted(
                &sector,
                &state.scc_potential,
                [&channels[0], &channels[1]],
                &dq_f[f_axis],
                &format!("U^(B{b_axis}F{f_axis}) (open-shell Cotton-Mouton)"),
            )?;
            for (s, one) in pair.into_iter().enumerate() {
                normalization_antisymmetry =
                    normalization_antisymmetry.max(one.normalization_antisymmetry);
                multiplier_antisymmetry = multiplier_antisymmetry.max(one.multiplier_antisymmetry);
                multiplier_form_gap = multiplier_form_gap.max(one.multiplier_form_gap);
                energy_weighted_antisymmetry =
                    energy_weighted_antisymmetry.max(one.energy_weighted_antisymmetry);
                energy_weighted_gap = energy_weighted_gap.max(one.energy_weighted_gap);
                density_antisymmetry = density_antisymmetry.max(one.density_antisymmetry);
                lambda_chain_nonlinearity =
                    lambda_chain_nonlinearity.max(one.charge_chain_nonlinearity);
                converged &= one.converged;
                max_residual = max_residual.max(one.residual);
                max_iterations = max_iterations.max(one.iterations);
                if s == 0 {
                    warnings.extend(one.warnings.iter().cloned());
                }
                lambda_f[s][b_axis][f_axis] = one.charge_chain;
                energy_weighted_rows[s][b_axis][f_axis] = one.energy_weighted;
                mixed_frozen_rows[s][b_axis][f_axis] = one.frozen_and_first_order;
                rows[s][b_axis][f_axis] = one.density;
                amplitude_rows[s][b_axis][f_axis] = one.amplitude;
                multiplier_rows[s][b_axis][f_axis] = one.multiplier;
            }
        }
    }

    // The mixed pairs split the same way (§6.1), per channel:
    // `A^{(BF),σ} = A^{δ,σ} + A^σ_UU` with
    // `A^σ_UU = C^σ(Ũ^B f U^{Fᵀ} − U^F f Ũ^{Bᵀ})C^{σᵀ}`. The anti-Hermitian
    // kernel is per channel (decoupled) and carries the open-shell weight.
    let mut a_uu = two_grids();
    let mut a_delta = two_grids();
    let mut k_anti_uu = two_grids();
    let mut k_anti_delta = two_grids();
    for s in 0..2 {
        let prop = propagators[s];
        for b_axis in 0..3 {
            for f_axis in 0..3 {
                let ub = &magnetic[b_axis][s].amplitude;
                let uf = &leg(s, f_axis).rotation;
                let mut core = scale_columns(ub, &prop.occupations).mul(&uf.transpose())?;
                core.add_scaled_assign(
                    &scale_columns(uf, &prop.occupations).mul(&ub.transpose())?,
                    -1.0,
                )?;
                let uu = to_ao(prop, &core)?;
                let mut delta = rows[s][b_axis][f_axis].clone();
                delta.add_scaled_assign(&uu, -1.0)?;
                k_anti_uu[s][b_axis][f_axis] = AntiHermitianKernel::kernel(&sector, &uu)?;
                k_anti_delta[s][b_axis][f_axis] = AntiHermitianKernel::kernel(&sector, &delta)?;
                a_uu[s][b_axis][f_axis] = uu;
                a_delta[s][b_axis][f_axis] = delta;
            }
        }
    }

    // ---- the exchange CHARGE CHAIN along `q[P^{(FF)}_UU]` and `q[P^δ]` ----
    // (module docs of `mixed_pair`): per channel's `A^σ_b` in the kernel
    // slot, the TOTAL charge response in the charge slot.
    let mut lambda_uu: [[Grid3; 3]; 2] = [
        std::array::from_fn(|_| grid()),
        std::array::from_fn(|_| grid()),
    ];
    let mut lambda_delta: [[Grid3; 3]; 2] = [
        std::array::from_fn(|_| grid()),
        std::array::from_fn(|_| grid()),
    ];
    for s in 0..2 {
        for b in 0..3 {
            let a = &magnetic[b][s].density;
            for gamma in 0..3 {
                for delta in gamma..3 {
                    let (uu, nl_uu) = kernel_charge_chain(&sector, &dq_uu[gamma][delta], a)?;
                    let (dl, nl_dl) = kernel_charge_chain(&sector, &dq_delta[gamma][delta], a)?;
                    lambda_chain_nonlinearity = lambda_chain_nonlinearity.max(nl_uu).max(nl_dl);
                    lambda_uu[s][b][delta][gamma] = uu.clone();
                    lambda_delta[s][b][delta][gamma] = dl.clone();
                    lambda_uu[s][b][gamma][delta] = uu;
                    lambda_delta[s][b][gamma][delta] = dl;
                }
            }
        }
    }

    // ---- open-shell Cotton-Mouton step 2: the third derivative E^(B_α B_β F_γ) = −∂χ/∂F ------
    //
    // The closed-shell term table (theory §33.4, the Cotton-Mouton hypermagnetizability step 2) summed over the
    // channels: the frozen phase term against the TOTAL density and the
    // spin-free field operator, the pair term, the response term against
    // the channel's own `Φ^σ`, the metric term against the channel's `W̃^σ`,
    // and the frozen second-order Fock traced per channel with the coupled
    // pair-local image. NOTHING symmetrizes this in α ↔ β (see the Cotton-Mouton hypermagnetizability).
    let mut third = [[[0.0_f64; 3]; 3]; 3];
    for alpha in 0..3 {
        for beta in 0..3 {
            let mut phased = zero_ao();
            for r in 0..n_ao {
                for c in 0..n_ao {
                    phased[(r, c)] = p_total[(r, c)]
                        * operators.theta[alpha][(r, c)]
                        * operators.theta[beta][(r, c)];
                }
            }
            for gamma in 0..3 {
                let frozen_term = -trace_product(&phased, &field_operators[gamma]);
                let mut pair_term = 0.0;
                let mut response_term = 0.0;
                let mut metric_term = 0.0;
                for s in 0..2 {
                    pair_term -= trace_product(
                        &magnetic[alpha][s].density,
                        &mixed_frozen_rows[s][beta][gamma],
                    );
                    response_term -= trace_product(&operators.phi[s][beta], &rows[s][alpha][gamma]);
                    metric_term += trace_product(
                        &operators.sigma[beta],
                        &energy_weighted_rows[s][alpha][gamma],
                    );
                }
                let frozen_fock_term = frozen_fock.trace_against(
                    alpha,
                    beta,
                    &[&leg(0, gamma).density, &leg(1, gamma).density],
                    &[&k_pl_f[0][gamma], &k_pl_f[1][gamma]],
                )?;
                third[alpha][beta][gamma] =
                    frozen_term + pair_term + response_term + metric_term + frozen_fock_term;
            }
        }
    }
    let mut third_scale = 0.0_f64;
    let mut third_symmetry = 0.0_f64;
    for alpha in 0..3 {
        for beta in 0..3 {
            for gamma in 0..3 {
                third_scale = third_scale.max(third[alpha][beta][gamma].abs());
                third_symmetry = third_symmetry
                    .max((third[alpha][beta][gamma] - third[beta][alpha][gamma]).abs());
            }
        }
    }
    let frozen_fock_exchange_homogeneity = frozen_fock.exchange_homogeneity_residual;
    let sector_scale = sector.exchange_scale();
    drop(sector);

    // ---- open-shell Cotton-Mouton step 3: the FOURTH order, per channel, in the structure of
    //      theory §6.1 --------------------------------------------------------
    //
    // First the kernel images that need the MUTABLE potential AND the
    // magnetic legs: `K^{pl,σ}[A_β ∘ θ_α]`, the pair-local half of
    // `F^{(B_α),σ}_P[P^{B_β}]` — the coupled pair-local kernel of the two
    // channels' phased magnetic densities (one `B`-derivative turns the
    // imaginary leg into the real symmetric density `A ∘ θ`, §33.1).
    let mut k_pl_phased = two_grids();
    for a in 0..3 {
        for b in 0..3 {
            let phased_alpha = hadamard(&magnetic[b][0].density, &operators.theta[a]);
            let phased_beta = hadamard(&magnetic[b][1].density, &operators.theta[a]);
            let (ka, kb) = ucphf_analytic_kernel_apply_sectors(
                &generated.electronic_state,
                &mut generated.scc_potential,
                options,
                &p_alpha,
                &p_beta,
                &phased_alpha,
                &phased_beta,
                KernelSectors::PairLocalOnly,
            )?;
            k_pl_phased[0][a][b] = ka;
            k_pl_phased[1][a][b] = kb;
        }
    }
    let potential = &generated.scc_potential;
    let electronic = &generated.electronic_state;

    // `P^{(B_αB_β),σ}_UU` (§33.3.6): `Ũ^a f Ũ^{bᵀ}` per channel, real.
    let mut p_bb = two_grids();
    for s in 0..2 {
        for a in 0..3 {
            for b in 0..3 {
                p_bb[s][a][b] = to_ao(
                    propagators[s],
                    &density_uu_core(
                        &magnetic[a][s].amplitude,
                        &magnetic[b][s].amplitude,
                        &propagators[s].occupations,
                    )?,
                )?;
            }
        }
    }
    // `ε̃^{B,σ}_o = [G̃ + εŨ − Ũᵀε]_oo` per channel and axis.
    let eps_tilde_b: [[Matrix; 3]; 2] = [0, 1].map(|s| {
        let prop = propagators[s];
        let occupied = prop.occupied_indices();
        let norb = prop.num_orbitals();
        let eps = &prop.orbital_energies;
        std::array::from_fn(|axis| {
            let g = &magnetic[axis][s].total_fock_mo;
            let u = &magnetic[axis][s].amplitude;
            let mut out = Matrix::zeros(norb, norb);
            for &i in &occupied {
                for &j in &occupied {
                    out[(i, j)] = g[(i, j)] - u[(j, i)] * eps[j] + eps[i] * u[(i, j)];
                }
            }
            out
        })
    });

    // `g^{pl,σ}[P^{F_γ}, P^{F_δ}]`, the coupled PAIR-LOCAL third-order kernel
    // per channel (theory §33.5.4).
    let mut g_pl_ff = two_grids();
    for gamma in 0..3 {
        for delta in gamma..3 {
            let (ga, gb) = unrestricted_g_bilinear_sectors(
                electronic,
                potential,
                options,
                SpinDensities {
                    alpha: &p_alpha,
                    beta: &p_beta,
                },
                SpinDensities {
                    alpha: &leg(0, gamma).density,
                    beta: &leg(1, gamma).density,
                },
                SpinDensities {
                    alpha: &leg(0, delta).density,
                    beta: &leg(1, delta).density,
                },
                KernelSectors::PairLocalOnly,
            )?;
            g_pl_ff[0][delta][gamma] = ga.clone();
            g_pl_ff[0][gamma][delta] = ga;
            g_pl_ff[1][delta][gamma] = gb.clone();
            g_pl_ff[1][gamma][delta] = gb;
        }
    }

    // The exchange slot map at a chosen density, for the metric-slot terms,
    // per channel at the channel's own density with the open-shell weight.
    let exchange_inputs = potential.unified_exchange_kernel_inputs(&operators.shell_charges);
    let metric = ComplexMatrix::from_real(potential.overlap.clone());
    let imaginary_sigma: [ComplexMatrix; 3] = std::array::from_fn(|axis| {
        let mut block = ComplexMatrix::zeros(n_ao, n_ao);
        block.im = operators.sigma[axis].clone();
        block
    });
    let real_part = |block: ComplexMatrix, label: &str| -> Result<Matrix> {
        let leak = block.im.max_abs();
        let scale = block.re.max_abs().max(1.0);
        if !(leak <= 1.0e-10 * scale) {
            return Err(GxtbError::InvalidInput(format!(
                "open-shell Cotton-Mouton: the exchange slot derivative {label} has an IMAGINARY channel of \
                 {leak:e} against a real channel of {:e}; the table says this block is real, \
                 so a metric slot is not the one the derivation assumes",
                block.re.max_abs()
            )));
        }
        Ok(block.re)
    };
    // `s·Re DF^σ_x(S)[iΣ_α][iA^σ_β]`: the exchange half of `F^{(B_α),σ}_P[P^{B_β}]`.
    let mut exchange_bp: [[[Option<Matrix>; 3]; 3]; 2] =
        std::array::from_fn(|_| std::array::from_fn(|_| std::array::from_fn(|_| None)));
    if let Some(inputs) = exchange_inputs.as_ref() {
        for s in 0..2 {
            for a in 0..3 {
                for b in 0..3 {
                    let mut imaginary_density = ComplexMatrix::zeros(n_ao, n_ao);
                    imaginary_density.im = magnetic[b][s].density.clone();
                    let slots = ExchangeSlots {
                        density: &imaginary_density,
                        inputs: inputs.clone(),
                        ao_shell: &potential.ao_shell,
                    };
                    let block = slots.fock_derivative(&metric, &imaginary_sigma[a])?;
                    exchange_bp[s][a][b] =
                        Some(real_part(block, "DF_x(S)[iSigma][iA]")?.scaled(exchange_scale));
                }
            }
        }
    }
    // `F^{(B_α),σ}_P[P^{B_β}]` as one real symmetric AO matrix per channel.
    let mut f_bp_ab = two_grids();
    for s in 0..2 {
        for a in 0..3 {
            for b in 0..3 {
                let mut out = k_pl_phased[s][a][b].clone();
                if let Some(x) = exchange_bp[s][a][b].as_ref() {
                    out.add_assign(x)?;
                }
                f_bp_ab[s][a][b] = out;
            }
        }
    }
    let mul = |a: &Matrix, b: &Matrix| -> Result<Matrix> { a.mul(b) };

    // The two exchange charge-slot chains the field-side rows need, per
    // channel (density slot at the channel's field density / reference
    // density, charge slot the TOTAL response), with the open-shell weight.
    // `msc[s][a][d][c]` and `fec[s][a][b][d]`: one AO matrix per index set.
    let mut msc: [[Grid3; 3]; 2] = [
        std::array::from_fn(|_| grid()),
        std::array::from_fn(|_| grid()),
    ];
    let mut fec: [[Grid3; 3]; 2] = [
        std::array::from_fn(|_| grid()),
        std::array::from_fn(|_| grid()),
    ];
    for s in 0..2 {
        for a in 0..3 {
            for d in 0..3 {
                for c in 0..3 {
                    let (chain, nl) = metric_slot_charge_chain(
                        potential,
                        &operators.shell_charges,
                        &leg(s, d).density,
                        &operators.sigma[a],
                        &dq_f[c],
                    )?;
                    lambda_chain_nonlinearity = lambda_chain_nonlinearity.max(nl);
                    msc[s][a][d][c] = chain.scaled(exchange_scale);
                }
            }
            for b in 0..3 {
                for d in 0..3 {
                    let (chain, nl) = frozen_exchange_charge_chain(
                        potential,
                        &operators.shell_charges,
                        channel_density[s],
                        &operators.sigma[a],
                        &operators.sigma[b],
                        &operators.second_overlap[a][b],
                        &dq_f[d],
                    )?;
                    lambda_chain_nonlinearity = lambda_chain_nonlinearity.max(nl);
                    fec[s][a][b][d] = chain.scaled(exchange_scale);
                }
            }
        }
    }

    // ρ^{(B_αF_γ)}(x^{(B_βF_δ)}) of channel `s` — §6.3 with c = B_a (imaginary),
    // d = F_g (real), the variation the MIXED pair `(b, d')` of that channel.
    // The channel SUM obeys the pairing identity; each is a closure of the
    // indices so the identity can be MEASURED with the roles swapped.
    let rho_mixed = |s: usize, a: usize, g: usize, b: usize, d: usize| -> Result<f64> {
        let prop = propagators[s];
        let f = &prop.occupations;
        let fe = &f_eps[s];
        let ud = &amplitude_rows[s][b][d];
        let edt = &multiplier_rows[s][b][d];
        let ua = &magnetic[a][s].amplitude;
        let ga = &magnetic[a][s].total_fock_mo;
        let ea = &eps_tilde_b[s][a];
        let uf = &leg(s, g).rotation;
        let ff = &leg(s, g).fock_mo;
        let ef = &leg(s, g).multiplier_mo;
        let mut value = 0.0;
        // Tr(F^{(cd)}_frozen P^δ) + ⟨P^δ, F^{(c)}_P[P^d]⟩, `P^δ = iA^δ`.
        value -= trace_product(&mixed_frozen_rows[s][a][g], &a_delta[s][b][d]);
        // Tr(𝐅^c P^{(dδ)}_UU): 𝐅^{B_a} = iG̃_a, P^{(F_g δ)}_UU = i(Ũ^δ f U^{Fᵀ} − U^F f Ũ^{δᵀ}).
        {
            let mut core = mul(&scale_columns(ud, f), &uf.transpose())?;
            core.add_scaled_assign(&mul(&scale_columns(uf, f), &ud.transpose())?, -1.0)?;
            value -= trace_ab(ga, &core, CM3)?;
        }
        // Tr(𝐅^d P^{(cδ)}_UU): 𝐅^{F_g} real, P^{(B_a δ)}_UU = Ũ_a f Ũ^{δᵀ} + Ũ^δ f Ũ_aᵀ.
        value += trace_ab(ff, &density_uu_core(ua, ud, f)?, CM3)?;
        // ⟨K[P^δ], P^{(cd)}_UU⟩ = ⟨iK_anti[A^δ], iA_UU⟩.
        value -= trace_product(&k_anti_delta[s][b][d], &a_uu[s][a][g]);
        // ⟨P^δ, g[P^c, P^d]⟩: the exchange charge chain, two `i`s.
        value -= trace_product(&a_delta[s][b][d], &lambda_f[s][a][g]);
        // −Tr(S^{(c)} W^{(dδ)}_UU): S^{(B_a)} = iΣ_a and W^{(F_g δ)}_UU = i·W̃.
        {
            let mut core = mul(&scale_columns(uf, fe), &ud.transpose())?.scaled(-1.0);
            core.add_assign(&mul(&scale_columns(ud, fe), &uf.transpose())?)?;
            core.add_assign(&mul(&scale_columns(uf, f), edt)?)?;
            core.add_assign(&mul(&scale_rows(edt, f), &uf.transpose())?)?;
            core.add_assign(&mul(&scale_columns(ud, f), ef)?)?;
            core.add_scaled_assign(&mul(&scale_rows(ef, f), &ud.transpose())?, -1.0)?;
            value += trace_product(&operators.sigma[a], &to_ao(prop, &core)?);
        }
        // −Tr(f ε^c_o (U^{d†}δU + δU†U^d)).
        {
            let mut core = mul(&uf.transpose(), ud)?;
            core.add_scaled_assign(&mul(&ud.transpose(), uf)?, -1.0)?;
            value += trace_ab(&scale_rows(ea, f), &core, CM3)?;
        }
        // −Tr(f ε^d_o (U^{c†}δU + δU†U^c)).
        {
            let mut core = mul(&ua.transpose(), ud)?;
            core.add_assign(&mul(&ud.transpose(), ua)?)?;
            value -= trace_ab(&scale_rows(ef, f), &core, CM3)?;
        }
        // −Tr(δΛ (U^{c†}U^d + U^{d†}U^c)).
        {
            let mut core = mul(&uf.transpose(), ua)?;
            core.add_scaled_assign(&mul(&ua.transpose(), uf)?, -1.0)?;
            value += trace_ab(&scale_rows(edt, f), &core, CM3)?;
        }
        Ok(value)
    };

    let mut groups = FourthOrderGroups::default();
    let mut pairing_identity_gap = 0.0_f64;
    let mut pairing_identity_scale = 0.0_f64;
    let mut lambda_chain_symmetry_gap = 0.0_f64;
    let mut lambda_chain_symmetry_scale = 0.0_f64;
    for alpha in 0..3 {
        for beta in 0..3 {
            let theta_ab = hadamard(&operators.theta[alpha], &operators.theta[beta]);
            let p_theta_ab: [Matrix; 2] = [0, 1].map(|s| hadamard(channel_density[s], &theta_ab));
            for gamma in 0..3 {
                for delta in 0..3 {
                    // ---- first-order-only rows (§6.2), _UU blocks, channel sums ----

                    // |Λ|=3: `F^{(BBF_γ)}_frozen = −(θ_αθ_β) ∘ h^{(γ)}` against the
                    // other field leg's TOTAL density, and γ↔δ.
                    let mut l3 = 0.0;
                    for (h_axis, other) in [(gamma, delta), (delta, gamma)] {
                        let op = hadamard(&theta_ab, &field_operators[h_axis]);
                        for s in 0..2 {
                            l3 -= trace_product(&op, &leg(s, other).density);
                        }
                    }
                    groups.lambda3[alpha][beta][gamma][delta] = l3;

                    // |Λ|=2: `Tr(F^{(BB)}_frozen P^{(FF)}_UU)`, per channel with the
                    // coupled pair-local image.
                    groups.bb_frozen_ff[alpha][beta][gamma][delta] = frozen_fock.trace_against(
                        alpha,
                        beta,
                        &[&p_ff_uu[0][gamma][delta], &p_ff_uu[1][gamma][delta]],
                        &[&k_pl_ff_uu[0][gamma][delta], &k_pl_ff_uu[1][gamma][delta]],
                    )?;

                    // |Λ|=2: `⟨P^{F_γ}, F^{(BB)}_P[P^{F_δ}]⟩`, the second P-derivative
                    // of the frozen magnetic energy (theory §33.5.4).
                    let mut ffbb = 0.0;
                    for s in 0..2 {
                        let pg = &leg(s, gamma).density;
                        let pd = &leg(s, delta).density;
                        ffbb -= trace_product(pg, &hadamard(&theta_ab, &k_pl_f[s][delta]));
                        ffbb -= trace_product(&k_pl_f[s][gamma], &hadamard(pd, &theta_ab));
                        ffbb -= trace_product(&g_pl_ff[s][gamma][delta], &p_theta_ab[s]);
                        ffbb += trace_product(pg, &fec[s][alpha][beta][delta])
                            + trace_product(pd, &fec[s][alpha][beta][gamma]);
                        if let Some(inputs) = exchange_inputs.as_ref() {
                            let field_density = ComplexMatrix::from_real(pd.clone());
                            let slots = ExchangeSlots {
                                density: &field_density,
                                inputs: inputs.clone(),
                                ao_shell: &potential.ao_shell,
                            };
                            let mixed = real_part(
                                slots.fock_derivative(
                                    &imaginary_sigma[alpha],
                                    &imaginary_sigma[beta],
                                )?,
                                "2B(Sa,Sb)[P^F]",
                            )?;
                            let mut second = ComplexMatrix::zeros(n_ao, n_ao);
                            second.re = operators.second_overlap[alpha][beta].clone();
                            let pulay = real_part(
                                slots.fock_derivative(&metric, &second)?,
                                "2B(S,Sab)[P^F]",
                            )?;
                            ffbb += exchange_scale
                                * (trace_product(pg, &mixed) + trace_product(pg, &pulay));
                        }
                    }
                    groups.ff_bb_p[alpha][beta][gamma][delta] = ffbb;

                    // |Λ|=2 + |Λ|=1: the four assignments of `Tr(F^{(BF)}_frozen P^{(BF)}_UU)`
                    // and `⟨P^{(BF)}_UU, F^{(B)}_P[P^F]⟩`, summed in `frozen_and_first_order`.
                    let mut mixed = 0.0;
                    for s in 0..2 {
                        for (b1, f1, b2, f2) in [
                            (alpha, gamma, beta, delta),
                            (alpha, delta, beta, gamma),
                            (beta, gamma, alpha, delta),
                            (beta, delta, alpha, gamma),
                        ] {
                            mixed -= trace_product(&mixed_frozen_rows[s][b1][f1], &a_uu[s][b2][f2]);
                        }
                    }
                    groups.mixed_pairs[alpha][beta][gamma][delta] = mixed;

                    // |Λ|=1: `g^{(B_α)}[P^{B_β}, P^F, P^F]` and α↔β — pair-local through
                    // the PHASE (`g^{pl,σ}` against `A^σ ∘ θ`), exchange through the
                    // METRIC SLOT and the charge chain, per channel.
                    let mut g_b = 0.0;
                    for s in 0..2 {
                        let a_beta_theta_alpha =
                            hadamard(&magnetic[beta][s].density, &operators.theta[alpha]);
                        let a_alpha_theta_beta =
                            hadamard(&magnetic[alpha][s].density, &operators.theta[beta]);
                        g_b += trace_product(&g_pl_ff[s][gamma][delta], &a_beta_theta_alpha)
                            + trace_product(&g_pl_ff[s][gamma][delta], &a_alpha_theta_beta)
                            - trace_product(
                                &magnetic[beta][s].density,
                                &msc[s][alpha][delta][gamma],
                            )
                            - trace_product(
                                &magnetic[beta][s].density,
                                &msc[s][alpha][gamma][delta],
                            )
                            - trace_product(
                                &magnetic[alpha][s].density,
                                &msc[s][beta][delta][gamma],
                            )
                            - trace_product(
                                &magnetic[alpha][s].density,
                                &msc[s][beta][gamma][delta],
                            );
                    }
                    groups.g_b[alpha][beta][gamma][delta] = g_b;

                    // |Λ|=1: `⟨P^{(FF)}_UU, F^{(B_α)}_P[P^{B_β}]⟩` and α↔β.
                    let mut ff_b_p = 0.0;
                    for s in 0..2 {
                        ff_b_p +=
                            trace_product(&p_ff_uu[s][gamma][delta], &f_bp_ab[s][alpha][beta])
                                + trace_product(
                                    &p_ff_uu[s][gamma][delta],
                                    &f_bp_ab[s][beta][alpha],
                                );
                    }
                    groups.ff_b_p[alpha][beta][gamma][delta] = ff_b_p;

                    // |Λ|=0: `⟨P^{(BB)}_UU, g[P^F, P^F]⟩` and `⟨P^{(BB)}_UU, K[P^{(FF)}_UU]⟩`.
                    let mut bb_g = 0.0;
                    let mut bb_k = 0.0;
                    for s in 0..2 {
                        bb_g += trace_product(&p_bb[s][alpha][beta], &g_ff[s][gamma][delta]);
                        bb_k +=
                            trace_product(&p_bb[s][alpha][beta], &k_full_ff_uu[s][gamma][delta]);
                    }
                    groups.bb_g_ff[alpha][beta][gamma][delta] = bb_g;
                    groups.bb_k_ff[alpha][beta][gamma][delta] = bb_k;

                    // |Λ|=0: `⟨P^{(BF)}_UU, K[P^{(BF)}_UU]⟩`, both pairings; per channel,
                    // `K = iK_x^anti`, two `i`s.
                    let mut bf_k = 0.0;
                    for s in 0..2 {
                        bf_k -= trace_product(&a_uu[s][alpha][gamma], &k_anti_uu[s][beta][delta])
                            + trace_product(&a_uu[s][alpha][delta], &k_anti_uu[s][beta][gamma]);
                    }
                    groups.bf_k_bf[alpha][beta][gamma][delta] = bf_k;

                    // |Λ|=0, the exchange charge-chain rows of §33.2.
                    let mut chain_bf = 0.0;
                    for s in 0..2 {
                        for (b1, f1, b2, f2) in [
                            (alpha, gamma, beta, delta),
                            (alpha, delta, beta, gamma),
                            (beta, gamma, alpha, delta),
                            (beta, delta, alpha, gamma),
                        ] {
                            chain_bf -= trace_product(&a_uu[s][b2][f2], &lambda_f[s][b1][f1]);
                        }
                    }
                    groups.chain_bf_uu[alpha][beta][gamma][delta] = chain_bf;
                    let mut ff_ab = 0.0;
                    let mut ff_ba = 0.0;
                    for s in 0..2 {
                        ff_ab -= trace_product(
                            &magnetic[alpha][s].density,
                            &lambda_uu[s][beta][gamma][delta],
                        );
                        ff_ba -= trace_product(
                            &magnetic[beta][s].density,
                            &lambda_uu[s][alpha][gamma][delta],
                        );
                    }
                    lambda_chain_symmetry_gap =
                        lambda_chain_symmetry_gap.max((ff_ab - ff_ba).abs());
                    lambda_chain_symmetry_scale = lambda_chain_symmetry_scale
                        .max(ff_ab.abs())
                        .max(ff_ba.abs());
                    groups.chain_ff_uu[alpha][beta][gamma][delta] = ff_ab;

                    // Constraint rows of §6.2: `−Tr(S^{(BB)} W^{(FF)}_UU)` and
                    // `−Σ_4 Tr(S^{(a)} W^{(bcd)}_ΛUU)` for `a = B_α, B_β`, per channel.
                    let mut constraint = 0.0;
                    let mut lambda_uu_constraint = 0.0;
                    for s in 0..2 {
                        let prop = propagators[s];
                        let f = &prop.occupations;
                        constraint -= trace_product(
                            &w_ff_uu[s][gamma][delta],
                            &operators.second_overlap[alpha][beta],
                        );
                        let (ug, ud) = (&leg(s, gamma).rotation, &leg(s, delta).rotation);
                        let (eg, ed) = (&leg(s, gamma).multiplier_mo, &leg(s, delta).multiplier_mo);
                        let (ua, ub) =
                            (&magnetic[alpha][s].amplitude, &magnetic[beta][s].amplitude);
                        let (ea, eb) = (&eps_tilde_b[s][alpha], &eps_tilde_b[s][beta]);
                        let lambda_core = |u_b: &Matrix, e_b: &Matrix| -> Result<Matrix> {
                            let mut core = mul(&mul(&scale_columns(ud, f), eg)?, &u_b.transpose())?
                                .scaled(-1.0);
                            core.add_scaled_assign(
                                &mul(&mul(&scale_columns(ug, f), ed)?, &u_b.transpose())?,
                                -1.0,
                            )?;
                            core.add_assign(&mul(
                                &mul(&scale_columns(ud, f), e_b)?,
                                &ug.transpose(),
                            )?)?;
                            core.add_assign(&mul(
                                &mul(&scale_columns(u_b, f), ed)?,
                                &ug.transpose(),
                            )?)?;
                            core.add_assign(&mul(
                                &mul(&scale_columns(ug, f), e_b)?,
                                &ud.transpose(),
                            )?)?;
                            core.add_assign(&mul(
                                &mul(&scale_columns(u_b, f), eg)?,
                                &ud.transpose(),
                            )?)?;
                            to_ao(prop, &core)
                        };
                        lambda_uu_constraint +=
                            trace_product(&operators.sigma[alpha], &lambda_core(ub, eb)?)
                                + trace_product(&operators.sigma[beta], &lambda_core(ua, ea)?);
                    }
                    groups.constraint[alpha][beta][gamma][delta] = constraint;
                    groups.lambda_uu_constraint[alpha][beta][gamma][delta] = lambda_uu_constraint;

                    // ---- the three pairing terms (§6.3) ----

                    // ρ^{(B_αB_β)}(x^{(F_γF_δ)}): legs c = B_α, d = B_β (imaginary),
                    // variation the REAL field pair, per channel — except the
                    // frozen-Fock trace, which is channel-summed inside.
                    let mut rho_bb = frozen_fock.trace_against(
                        alpha,
                        beta,
                        &[&p_delta_ff[0][gamma][delta], &p_delta_ff[1][gamma][delta]],
                        &[
                            &k_pl_delta_ff[0][gamma][delta],
                            &k_pl_delta_ff[1][gamma][delta],
                        ],
                    )?;
                    for s in 0..2 {
                        let prop = propagators[s];
                        let f = &prop.occupations;
                        let fe = &f_eps[s];
                        let du = &u_delta_ff[s][gamma][delta];
                        let ed = &eps_delta_ff[s][gamma][delta];
                        let p_delta = &p_delta_ff[s][gamma][delta];
                        let (ua, ub) =
                            (&magnetic[alpha][s].amplitude, &magnetic[beta][s].amplitude);
                        let (ga, gb) = (
                            &magnetic[alpha][s].total_fock_mo,
                            &magnetic[beta][s].total_fock_mo,
                        );
                        let (ea, eb) = (&eps_tilde_b[s][alpha], &eps_tilde_b[s][beta]);
                        // ⟨P^δ, F^{(c)}_P[P^d]⟩ + ⟨P^δ, F^{(d)}_P[P^c]⟩, both real.
                        rho_bb += trace_product(p_delta, &f_bp_ab[s][alpha][beta])
                            + trace_product(p_delta, &f_bp_ab[s][beta][alpha]);
                        // Tr(𝐅^c P^{(dδ)}_UU) + Tr(𝐅^d P^{(cδ)}_UU).
                        for (g_mo, u_b) in [(ga, ub), (gb, ua)] {
                            let mut core = mul(&scale_columns(u_b, f), &du.transpose())?;
                            core.add_scaled_assign(
                                &mul(&scale_columns(du, f), &u_b.transpose())?,
                                -1.0,
                            )?;
                            rho_bb -= trace_ab(g_mo, &core, CM3)?;
                        }
                        // ⟨K[P^δ], P^{(cd)}_UU⟩, both real, the coupled image.
                        rho_bb +=
                            trace_product(&k_full_delta_ff[s][gamma][delta], &p_bb[s][alpha][beta]);
                        // ⟨P^δ, g[iA_α, iA_β]⟩: the exchange charge chain, two `i`s.
                        rho_bb -= trace_product(
                            &magnetic[alpha][s].density,
                            &lambda_delta[s][beta][gamma][delta],
                        );
                        // −Tr(S^{(cd)} W^δ).
                        rho_bb -= trace_product(
                            &w_delta_ff[s][gamma][delta],
                            &operators.second_overlap[alpha][beta],
                        );
                        // −Tr(S^{(c)} W^{(dδ)}_UU) − Tr(S^{(d)} W^{(cδ)}_UU).
                        for (sigma_axis, u_b, e_b) in [(alpha, ub, eb), (beta, ua, ea)] {
                            let mut core = mul(&scale_columns(u_b, fe), &du.transpose())?;
                            core.add_scaled_assign(
                                &mul(&scale_columns(du, fe), &u_b.transpose())?,
                                -1.0,
                            )?;
                            core.add_assign(&mul(&scale_columns(u_b, f), ed)?)?;
                            core.add_scaled_assign(
                                &mul(&scale_rows(ed, f), &u_b.transpose())?,
                                -1.0,
                            )?;
                            core.add_assign(&mul(&scale_columns(du, f), e_b)?)?;
                            core.add_assign(&mul(&scale_rows(e_b, f), &du.transpose())?)?;
                            rho_bb +=
                                trace_product(&operators.sigma[sigma_axis], &to_ao(prop, &core)?);
                        }
                        // −Tr(f ε^c_o (U^{d†}δU + δU†U^d)) and c↔d.
                        for (e_c, u_d) in [(ea, ub), (eb, ua)] {
                            let mut core = mul(&u_d.transpose(), du)?;
                            core.add_scaled_assign(&mul(&du.transpose(), u_d)?, -1.0)?;
                            rho_bb -= trace_ab(&scale_rows(e_c, f), &core, CM3)?;
                        }
                        // −Tr(δΛ (U^{c†}U^d + U^{d†}U^c)).
                        {
                            let mut core = mul(&ua.transpose(), ub)?;
                            core.add_assign(&mul(&ub.transpose(), ua)?)?;
                            rho_bb -= trace_ab(&scale_rows(ed, f), &core, CM3)?;
                        }
                    }
                    groups.rho_bb_ff[alpha][beta][gamma][delta] = rho_bb;

                    // ρ^{(B_αF_γ)}(x^{(B_βF_δ)}) + ρ^{(B_αF_δ)}(x^{(B_βF_γ)}), the channel
                    // sums, and the pairing identity of §6.4 (ii) MEASURED on them.
                    let sum_over = |a: usize, g: usize, b: usize, d: usize| -> Result<f64> {
                        Ok(rho_mixed(0, a, g, b, d)? + rho_mixed(1, a, g, b, d)?)
                    };
                    let left_1 = sum_over(alpha, gamma, beta, delta)?;
                    let right_1 = sum_over(beta, delta, alpha, gamma)?;
                    let left_2 = sum_over(alpha, delta, beta, gamma)?;
                    let right_2 = sum_over(beta, gamma, alpha, delta)?;
                    for (l, r) in [(left_1, right_1), (left_2, right_2)] {
                        pairing_identity_gap = pairing_identity_gap.max((l - r).abs());
                        pairing_identity_scale = pairing_identity_scale.max(l.abs()).max(r.abs());
                    }
                    groups.rho_bf_bf[alpha][beta][gamma][delta] = left_1 + left_2;
                }
            }
        }
    }
    let pairing_asymmetry = if pairing_identity_scale > 0.0 {
        pairing_identity_gap / pairing_identity_scale
    } else {
        0.0
    };
    let lambda_chain_symmetry = if lambda_chain_symmetry_scale > 0.0 {
        lambda_chain_symmetry_gap / lambda_chain_symmetry_scale
    } else {
        0.0
    };
    let energy_side = groups.energy_fourth_derivative();
    let mut fourth_scale = 0.0_f64;
    let mut asym_ab = 0.0_f64;
    let mut asym_gd = 0.0_f64;
    for a in 0..3 {
        for b in 0..3 {
            for g in 0..3 {
                for d in 0..3 {
                    fourth_scale = fourth_scale.max(energy_side[a][b][g][d].abs());
                    asym_ab =
                        asym_ab.max((energy_side[a][b][g][d] - energy_side[b][a][g][d]).abs());
                    asym_gd =
                        asym_gd.max((energy_side[a][b][g][d] - energy_side[a][b][d][g]).abs());
                }
            }
        }
    }
    let fourth_order_symmetry_ab = asym_ab / fourth_scale.max(1.0e-300);
    let fourth_order_symmetry_gd = asym_gd / fourth_scale.max(1.0e-300);

    warnings.push(format!(
        "MODEL [cm-3] open-shell reference: eta(B,B,F,F) is the closed-shell assembly of \
         theory 33.2 per spin channel (theory 33.5) — per-channel propagators with f = 1, \
         the pair-local kernels COUPLED across the channels and the exchange kernels per \
         channel at that channel's density with weight {sector_scale}, the OFX charge chain on \
         the total Mulliken charges, W^sigma = P^sigma F^sigma P^sigma. The spin-Zeeman block \
         is EXCLUDED as for chi (a permanent moment linear in |B| at fixed N_alpha, N_beta). {}",
        model.declaration()
    ));

    let channel_report = |s: usize| -> MixedPairChannelReport {
        MixedPairChannelReport {
            density: std::array::from_fn(|b| std::array::from_fn(|f| rows[s][b][f].clone())),
            amplitude: std::array::from_fn(|b| {
                std::array::from_fn(|f| amplitude_rows[s][b][f].clone())
            }),
            multiplier: std::array::from_fn(|b| {
                std::array::from_fn(|f| multiplier_rows[s][b][f].clone())
            }),
            mixed_frozen: std::array::from_fn(|b| {
                std::array::from_fn(|f| mixed_frozen_rows[s][b][f].clone())
            }),
            energy_weighted: std::array::from_fn(|b| {
                std::array::from_fn(|f| energy_weighted_rows[s][b][f].clone())
            }),
            field_density: std::array::from_fn(|f| leg(s, f).density.clone()),
            field_second_density: std::array::from_fn(|g| {
                std::array::from_fn(|d| p_ff[s][g][d].clone())
            }),
        }
    };
    Ok(MixedPairReportUnrestricted {
        channels: [channel_report(0), channel_report(1)],
        multiplier_antisymmetry,
        multiplier_form_gap,
        energy_weighted_antisymmetry,
        energy_weighted_gap,
        normalization_antisymmetry,
        density_antisymmetry,
        third_derivative: third,
        third_derivative_symmetry: third_symmetry,
        third_derivative_scale: third_scale,
        frozen_fock_exchange_homogeneity,
        fourth_order: groups,
        pairing_asymmetry,
        field_energy_weighted_gap,
        field_density_gap,
        lambda_chain_nonlinearity,
        field_leg_residual,
        magnetic_leg_residual,
        lambda_chain_symmetry,
        fourth_order_symmetry_ab,
        fourth_order_symmetry_gd,
        converged,
        max_residual,
        max_iterations,
        warnings,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::magnetic::cotton_mouton::oracle::{
        anisotropy_of, chi_at_field, converged_with, second_field_difference_of_chi,
    };
    use crate::magnetic::cotton_mouton::{
        cotton_mouton_hypermagnetizability, mixed_magnetic_field_pairs,
    };
    use crate::molecule::{CoordinateUnit, Molecule};

    fn water() -> Molecule {
        Molecule::from_xyz_file("data/water.xyz", CoordinateUnit::Angstrom).expect("water")
    }

    /// The water CATION, a doublet: every channel object differs between α
    /// and β, so the per-spin rows are exercised rather than duplicated.
    fn water_cation() -> Molecule {
        Molecule::with_charge_and_multiplicity(water().atoms().to_vec(), 1, 2).expect("H2O+")
    }

    fn tensor_scale(eta: &[[[[f64; 3]; 3]; 3]; 3]) -> f64 {
        let mut scale = 0.0_f64;
        for a in 0..3 {
            for b in 0..3 {
                for c in 0..3 {
                    for d in 0..3 {
                        scale = scale.max(eta[a][b][c][d].abs());
                    }
                }
            }
        }
        scale
    }

    /// Worst relative disagreement over the components above `floor` of
    /// the reference's scale, with the number compared.
    fn compare_tensors(
        analytic: &[[[[f64; 3]; 3]; 3]; 3],
        reference: &[[[[f64; 3]; 3]; 3]; 3],
        floor: f64,
    ) -> (f64, usize, (usize, usize, usize, usize)) {
        let scale = tensor_scale(reference);
        let mut compared = 0usize;
        let mut worst = 0.0_f64;
        let mut worst_at = (0, 0, 0, 0);
        for a in 0..3 {
            for b in 0..3 {
                for c in 0..3 {
                    for d in 0..3 {
                        let r = reference[a][b][c][d];
                        if r.abs() < floor * scale {
                            continue;
                        }
                        compared += 1;
                        let rel = (analytic[a][b][c][d] - r).abs() / r.abs();
                        if rel > worst {
                            worst = rel;
                            worst_at = (a, b, c, d);
                        }
                    }
                }
            }
        }
        (worst, compared, worst_at)
    }

    fn assert_identities(report: &MixedPairReportUnrestricted, label: &str) {
        assert!(report.converged, "{label}: {:?}", report.warnings);
        println!(
            "{label}: multiplier antisymmetry {:.3e}, form gap {:.3e}; W antisymmetry {:.3e}, \
             W gap {:.3e}; normalization {:.3e}, density antisymmetry {:.3e}; field W gap \
             {:.3e}, field density gap {:.3e}; pairing {:.3e}; chain nonlinearity {:.3e}, \
             chain symmetry {:.3e}; index symmetry B {:.3e} / F {:.3e}; third-derivative \
             symmetry {:.3e} on {:.3e}; exchange homogeneity {:.3e}; leg residuals field \
             {:.3e} / magnetic {:.3e}",
            report.multiplier_antisymmetry,
            report.multiplier_form_gap,
            report.energy_weighted_antisymmetry,
            report.energy_weighted_gap,
            report.normalization_antisymmetry,
            report.density_antisymmetry,
            report.field_energy_weighted_gap,
            report.field_density_gap,
            report.pairing_asymmetry,
            report.lambda_chain_nonlinearity,
            report.lambda_chain_symmetry,
            report.fourth_order_symmetry_ab,
            report.fourth_order_symmetry_gd,
            report.third_derivative_symmetry,
            report.third_derivative_scale,
            report.frozen_fock_exchange_homogeneity,
            report.field_leg_residual,
            report.magnetic_leg_residual,
        );
        assert!(report.multiplier_antisymmetry < 1.0e-9, "{label}");
        assert!(
            report.multiplier_form_gap < 1.0e-7,
            "{label}: {:.3e}",
            report.multiplier_form_gap
        );
        assert!(report.energy_weighted_antisymmetry < 1.0e-9, "{label}");
        assert!(
            report.energy_weighted_gap < 1.0e-7,
            "{label}: {:.3e}",
            report.energy_weighted_gap
        );
        assert!(report.normalization_antisymmetry < 1.0e-9, "{label}");
        assert!(report.density_antisymmetry < 1.0e-9, "{label}");
        assert!(
            report.field_energy_weighted_gap < 1.0e-7,
            "{label}: {:.3e}",
            report.field_energy_weighted_gap
        );
        assert!(
            report.field_density_gap < 1.0e-10,
            "{label}: {:.3e}",
            report.field_density_gap
        );
        assert!(
            report.pairing_asymmetry < 1.0e-8,
            "{label}: {:.3e}",
            report.pairing_asymmetry
        );
        assert!(report.lambda_chain_nonlinearity < 1.0e-9, "{label}");
        assert!(
            report.lambda_chain_symmetry < 1.0e-8,
            "{label}: {:.3e}",
            report.lambda_chain_symmetry
        );
        assert!(
            report.fourth_order_symmetry_ab < 1.0e-8,
            "{label}: {:.3e}",
            report.fourth_order_symmetry_ab
        );
        assert!(
            report.fourth_order_symmetry_gd < 1.0e-8,
            "{label}: {:.3e}",
            report.fourth_order_symmetry_gd
        );
        assert!(
            report.third_derivative_symmetry
                <= 1.0e-9 * report.third_derivative_scale.max(1.0e-300),
            "{label}: E^(BBF) a<->b {:.3e} on {:.3e}",
            report.third_derivative_symmetry,
            report.third_derivative_scale
        );
        assert!(report.frozen_fock_exchange_homogeneity < 1.0e-9, "{label}");
    }

    /// GATE open-shell Cotton-Mouton(1), theory §33.5.5 item 1 — the CLOSED-SHELL LIMIT: water
    /// converged UNRESTRICTED (`force_unrestricted`, `N_α = N_β`) through the
    /// per-spin assembly against the restricted `η` of the Cotton-Mouton hypermagnetizability — two code paths
    /// that share no assembly code — row by row of the fourth-order table,
    /// on the third derivative, and on `η`. This is the arbiter for the trace
    /// weights (`f = 1` and the channel sum) and for the kernel split of
    /// §33.5.2: a wrong weight or a kernel applied in the wrong channel
    /// changes a row here by its own size.
    #[test]
    fn the_open_shell_assembly_reproduces_the_restricted_eta_in_the_closed_shell_limit() {
        let molecule = water();
        let model = MagneticModel::LondonPhasePlusTmag;
        let config = ResponseSolverConfig::default();
        let (mut restricted_state, options) = converged_with(&molecule, None, false);
        assert!(restricted_state.unrestricted_scf.is_none());
        let restricted =
            mixed_magnetic_field_pairs(&mut restricted_state, &options, model, &config)
                .expect("the restricted assembly");
        assert!(restricted.converged);
        let (mut forced_state, forced_options) = converged_with(&molecule, None, true);
        assert!(
            forced_state.unrestricted_scf.is_some(),
            "force_unrestricted must converge the singlet through the UHF path"
        );
        let report = mixed_magnetic_field_pairs_unrestricted(
            &mut forced_state,
            &forced_options,
            model,
            &config,
        )
        .expect("the per-spin assembly on the forced singlet");
        assert_identities(&report, "open-shell Cotton-Mouton closed-shell limit");

        // The rows, one by one: the same names, the same numbers.
        let mut worst_row = ("", 0.0_f64, 0.0_f64);
        for ((name, open), (_, closed)) in report
            .fourth_order
            .named()
            .iter()
            .zip(restricted.fourth_order.named().iter())
        {
            let scale = tensor_scale(closed);
            let mut gap = 0.0_f64;
            for a in 0..3 {
                for b in 0..3 {
                    for g in 0..3 {
                        for d in 0..3 {
                            gap = gap.max((open[a][b][g][d] - closed[a][b][g][d]).abs());
                        }
                    }
                }
            }
            let relative = gap / scale.max(1.0e-300);
            println!(
                "open-shell Cotton-Mouton closed-shell limit, row {name:<22}: |open - closed| {gap:.3e} on {scale:.3e} ({relative:.3e})"
            );
            if scale > 1.0e-12 && relative > worst_row.1 {
                worst_row = (name, relative, scale);
            }
        }
        let (name, relative, scale) = worst_row;
        assert!(
            relative < 1.0e-7,
            "the per-spin row {name} differs from the restricted row by {relative:.3e} relative \
             on a scale of {scale:.3e} in the closed-shell limit"
        );
        // The third derivative.
        let mut third_gap = 0.0_f64;
        for a in 0..3 {
            for b in 0..3 {
                for g in 0..3 {
                    third_gap = third_gap.max(
                        (report.third_derivative[a][b][g] - restricted.third_derivative[a][b][g])
                            .abs(),
                    );
                }
            }
        }
        println!(
            "open-shell Cotton-Mouton closed-shell limit, E^(BBF): |open - closed| {third_gap:.3e} on {:.3e}",
            restricted.third_derivative_scale
        );
        assert!(third_gap <= 1.0e-8 * restricted.third_derivative_scale.max(1.0e-300));
        // `η` itself, through the dispatching observable.
        let closed_eta =
            cotton_mouton_hypermagnetizability(&mut restricted_state, &options, model, &config)
                .expect("restricted eta");
        let open_eta =
            cotton_mouton_hypermagnetizability(&mut forced_state, &forced_options, model, &config)
                .expect("open-shell eta on the forced singlet");
        assert!(
            open_eta.warnings.iter().any(|w| w.contains("[cm-3]")),
            "the forced singlet must be assembled by the open-shell arm"
        );
        let (worst, compared, at) = compare_tensors(&open_eta.eta, &closed_eta.eta, 1.0e-2);
        println!(
            "open-shell Cotton-Mouton closed-shell limit, eta: {compared} components compared, worst {worst:.3e} at \
             {at:?}; anisotropy open {:.10e} vs closed {:.10e}",
            open_eta.anisotropy, closed_eta.anisotropy
        );
        assert!(compared >= 6, "vacuous: {compared} components");
        assert!(
            worst < 1.0e-7,
            "eta differs by {worst:.3e} relative at {at:?}"
        );
    }

    /// GATE open-shell Cotton-Mouton(2): the open-shell third derivative `E^{(B_αB_βF_γ)} =
    /// −∂χ_{αβ}/∂F_γ` on the water cation against the Richardson-arbitrated
    /// first field difference of the UNRESTRICTED analytic `χ` — the same
    /// oracle the Cotton-Mouton hypermagnetizability step 2 used, on the open-shell `χ`.
    #[test]
    fn the_open_shell_third_derivative_matches_the_field_difference_of_the_unrestricted_chi() {
        let molecule = water_cation();
        let model = MagneticModel::LondonPhasePlusTmag;
        let (mut state, options) = converged_with(&molecule, None, false);
        assert!(
            state.unrestricted_scf.is_some(),
            "the doublet converges unrestricted"
        );
        let report = mixed_magnetic_field_pairs_unrestricted(
            &mut state,
            &options,
            model,
            &ResponseSolverConfig::default(),
        )
        .expect("the per-spin pairs on H2O+");
        assert_identities(&report, "open-shell Cotton-Mouton (3) H2O+");
        assert!(
            report.third_derivative_scale > 1.0e-8,
            "E^(BBF) is at the cancellation floor ({:.3e})",
            report.third_derivative_scale
        );
        let (mut ga, mut gb, mut gg, mut best) = (0usize, 0usize, 0usize, 0.0_f64);
        for a in 0..3 {
            for b in 0..3 {
                for g in 0..3 {
                    if report.third_derivative[a][b][g].abs() > best {
                        best = report.third_derivative[a][b][g].abs();
                        ga = a;
                        gb = b;
                        gg = g;
                    }
                }
            }
        }
        let analytic = report.third_derivative[ga][gb][gg];
        let difference_at = |h: f64| -> f64 {
            let mut plus = [0.0; 3];
            let mut minus = [0.0; 3];
            plus[gg] = h;
            minus[gg] = -h;
            let chi_plus = chi_at_field(&molecule, plus, model);
            let chi_minus = chi_at_field(&molecule, minus, model);
            -(chi_plus[ga][gb] - chi_minus[ga][gb]) * (0.5 / h)
        };
        let h = 2.0e-3;
        let d1 = difference_at(h);
        let d2 = difference_at(h / 2.0);
        let d4 = difference_at(h / 4.0);
        let ratio = (d1 - d2) / (d2 - d4);
        println!(
            "open-shell Cotton-Mouton(3) Richardson on E^(B{ga}B{gb}F{gg}) of H2O+: analytic {analytic:.10e}, D(h) \
             {d1:.10e}, D(h/2) {d2:.10e}, D(h/4) {d4:.10e}, ratio {ratio:.4}"
        );
        assert!(
            (3.5..=4.5).contains(&ratio),
            "the field difference of the unrestricted chi is not in its O(h^2) regime (ratio \
             {ratio:.4}); the comparison is REJECTED rather than believed"
        );
        let gap = (analytic - d4).abs();
        let scale = analytic.abs().max(1.0e-30);
        println!(
            "open-shell Cotton-Mouton(3) gap {gap:.3e} on {scale:.3e} = {:.3e} relative",
            gap / scale
        );
        assert!(
            gap / scale < 5.0e-4,
            "the open-shell 2n+1 third derivative disagrees with -d chi/d F by {:.3e} relative",
            gap / scale
        );
    }

    /// GATE open-shell Cotton-Mouton(4), theory §33.5.5 items 2–4: the full open-shell `η` of the
    /// water cation against the second field difference of the UNRESTRICTED
    /// analytic `χ` Richardson-extrapolated over three steps, with every
    /// identity asserted, and NON-VACUITY — the doublet's `η` is not the
    /// closed shell's, and its two channels carry different objects.
    #[test]
    fn the_open_shell_eta_matches_the_second_field_difference_of_the_unrestricted_chi() {
        let molecule = water_cation();
        let model = MagneticModel::LondonPhasePlusTmag;
        let config = ResponseSolverConfig::default();
        let (mut state, options) = converged_with(&molecule, None, false);
        assert!(state.unrestricted_scf.is_some());
        let report = mixed_magnetic_field_pairs_unrestricted(&mut state, &options, model, &config)
            .expect("the per-spin pairs on H2O+");
        assert_identities(&report, "open-shell Cotton-Mouton (4) H2O+");
        // Non-vacuity of the CHANNELS: the α and β mixed densities differ.
        let mut channel_gap = 0.0_f64;
        let mut channel_scale = 0.0_f64;
        for b in 0..3 {
            for f in 0..3 {
                let (a, bb) = (
                    &report.channels[0].density[b][f],
                    &report.channels[1].density[b][f],
                );
                for r in 0..a.nrows() {
                    for c in 0..a.ncols() {
                        channel_gap = channel_gap.max((a[(r, c)] - bb[(r, c)]).abs());
                        channel_scale = channel_scale.max(a[(r, c)].abs()).max(bb[(r, c)].abs());
                    }
                }
            }
        }
        println!(
            "open-shell Cotton-Mouton(4) |A^(BF),alpha - A^(BF),beta| {channel_gap:.3e} on {channel_scale:.3e}"
        );
        assert!(
            channel_gap > 1.0e-3 * channel_scale,
            "the two channels carry the same mixed densities on a doublet; the per-spin \
             assembly is not being exercised"
        );
        let cm = cotton_mouton_hypermagnetizability(&mut state, &options, model, &config)
            .expect("eta on H2O+");
        assert!(cm.converged, "{:?}", cm.warnings);
        assert!(cm.warnings.iter().any(|w| w.contains("[cm-3]")));
        let eta_open = cm.eta;
        // Non-vacuity of the OBSERVABLE: not the closed shell's tensor.
        let (mut closed_state, closed_options) = converged_with(&water(), None, false);
        let closed =
            cotton_mouton_hypermagnetizability(&mut closed_state, &closed_options, model, &config)
                .expect("eta on H2O");
        let (difference, _, _) = compare_tensors(&eta_open, &closed.eta, 1.0e-2);
        println!(
            "open-shell Cotton-Mouton(4) eta(H2O+) vs eta(H2O): worst relative difference {difference:.3e}; \
             anisotropy {:.10e} vs {:.10e}",
            cm.anisotropy, closed.anisotropy
        );
        assert!(
            difference > 1.0e-2,
            "the doublet's eta is the closed shell's ({difference:.3e})"
        );

        let step = 8.0e-3_f64;
        let coarse = second_field_difference_of_chi(&molecule, step, model);
        let middle = second_field_difference_of_chi(&molecule, step / 2.0, model);
        let fine = second_field_difference_of_chi(&molecule, step / 4.0, model);
        let mut reference = [[[[0.0_f64; 3]; 3]; 3]; 3];
        let mut pivot = (0, 0, 0, 0);
        let mut first = 0.0_f64;
        for a in 0..3 {
            for b in 0..3 {
                for c in 0..3 {
                    for d in 0..3 {
                        reference[a][b][c][d] = (4.0 * fine[a][b][c][d] - middle[a][b][c][d]) / 3.0;
                        let delta = (coarse[a][b][c][d] - middle[a][b][c][d]).abs();
                        if delta > first {
                            first = delta;
                            pivot = (a, b, c, d);
                        }
                    }
                }
            }
        }
        let scale = tensor_scale(&reference);
        assert!(scale > 0.0, "the oracle produced an identically zero eta");
        let (pa, pb, pc, pd) = pivot;
        let second = (middle[pa][pb][pc][pd] - fine[pa][pb][pc][pd]).abs();
        let ratio = first / second;
        println!(
            "open-shell Cotton-Mouton(4) oracle pivot eta[{pa}][{pb}][{pc}][{pd}]: Richardson ratio {ratio:.4}"
        );
        assert!(
            (3.5..=4.5).contains(&ratio),
            "the oracle is not in its O(h^2) regime on its pivot (ratio {ratio:.4}); the \
             comparison is REJECTED rather than believed"
        );
        let (worst, compared, (wa, wb, wc, wd)) = compare_tensors(&eta_open, &reference, 1.0e-2);
        println!(
            "open-shell Cotton-Mouton(4) eta vs oracle on H2O+: {compared} components above 1e-2 of the scale \
             {scale:.4e}, worst {worst:.3e} relative at eta[{wa}][{wb}][{wc}][{wd}] (analytic \
             {:.10e}, oracle {:.10e})",
            eta_open[wa][wb][wc][wd], reference[wa][wb][wc][wd]
        );
        // The row breakdown, printed so a failure names the row.
        for (name, block) in report.fourth_order.named() {
            println!(
                "open-shell Cotton-Mouton(4) row {name:<22}: [{wa}][{wb}][{wc}][{wd}] {:+.6e}",
                block[wa][wb][wc][wd]
            );
        }
        assert!(
            compared >= 6,
            "only {compared} components were compared; the gate is vacuous"
        );
        assert!(
            worst < 1.0e-4,
            "the open-shell eta disagrees with the second field difference of the unrestricted \
             chi by {worst:.3e} relative at eta[{wa}][{wb}][{wc}][{wd}]"
        );
        let oracle_anisotropy = anisotropy_of(&reference);
        let anisotropy_gap = (cm.anisotropy - oracle_anisotropy).abs() / oracle_anisotropy.abs();
        println!(
            "open-shell Cotton-Mouton(4) anisotropy: analytic {:.10e}, oracle {:.10e} ({:.3e} relative)",
            cm.anisotropy, oracle_anisotropy, anisotropy_gap
        );
        assert!(
            anisotropy_gap < 1.0e-4,
            "anisotropy {anisotropy_gap:.3e} relative"
        );
    }
}
