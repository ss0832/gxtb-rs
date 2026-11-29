// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! The Cotton–Mouton hypermagnetizability `η(B,B,F,F)` (design §13
//! "Cotton–Mouton", theory §33).
//!
//! # What it is
//!
//! `η_{αβγδ} = −∂⁴E/∂B_α∂B_β∂F_γ∂F_δ = ∂²χ_αβ/∂F_γ∂F_δ = ∂²α_γδ/∂B_α∂B_β`: the
//! mixed fourth-order response of two magnetic and two electric legs, whose
//! anisotropy `Δη = (1/15)Σ(3η_{αβαβ} − η_{ααββ})` is the field-induced
//! birefringence a Cotton–Mouton experiment measures.
//!
//! # Where the implementation stands
//!
//! **The Cotton-Mouton mixed pair — LANDED here.** [`mixed_magnetic_field_pairs`] builds `U^{(BF)}`,
//! the MIXED anti-Hermitian × Hermitian second-order pair: normalization
//! (33.4) with `S^{(B)}` present and `S^{(F)}` absent, the mixed density
//! (33.5), and the response equation in the crate's fixed-projector form.
//! The derivation is theory §33.3, written out step by step there BEFORE this
//! code existed, because a mixed-sector pair does not reduce to §3.1 with
//! relabelled legs: the constrained and the free halves of the occupied block
//! SWAP (the object is `i` times a real matrix, so `X + Xᴴ = 2i·Anti(X̃)`),
//! the metric terms of §3.3's right-hand side lose their `(a,b)`-symmetric
//! partner because `𝔰^F = 0`, and the operator inverted is the ANTI-Hermitian
//! one. The implementation lives in `magnetic::mixed_pair`.
//!
//! The pair carries its SECOND-ORDER MULTIPLIER `ε̃^{(BF)}_o` (theory §33.3.5,
//! (33.7)–(33.10)), without which `x^{(BF)}` would be the `vo` amplitudes
//! alone — the reduction theory §6.1 forbids and the one the Cotton-Mouton hypermagnetizability's pairing
//! functional would silently make. It is built in two independent forms and
//! cross-checked against the gauge-invariant `W = ½P𝔉P`, which never mentions
//! a multiplier; all three statements are measurements on the report, and the
//! third caught a sign the first two are structurally blind to.
//!
//! **The Cotton-Mouton hypermagnetizability — LANDED.** [`cotton_mouton_hypermagnetizability`]
//! assembles `η = −E^{(BBFF)}` in the structure of theory §6.1 — the
//! first-order-only rows with every second-order density its `_UU` block,
//! plus the three pairing terms `ρ` of §6.3 written out for legs that carry
//! a metric (`S^{(B)} = iΣ`), which `pairing_term` cannot do — with the
//! exchange charge chain included exactly and consistently in the four
//! places it enters. Every row is kept on [`FourthOrderGroups`], so the gate
//! that compares `η` with the second field difference of the analytic `χ`
//! names the row that is wrong when one is. On water the three components
//! the oracle pins agree to `1.5e-7`, `1.8e-7` and `1.1e-9` relative, inside
//! the oracle's own floor, beside five identities at machine precision that
//! share no objects with it (the pairing identity, the field `W` closed form,
//! the charge-chain affinity and self-adjointness, and both index
//! symmetries). The third derivative `E^{(BBF)} = −∂χ/∂F` was taken first,
//! against its own oracle, and is what found theory §33.4 missing a term.
//!
//! **Open-shell Cotton-Mouton — LANDED.** The collinear open shell, per spin channel
//! ([`crate::magnetic::cotton_mouton_uhf`], theory §33.5): the same assembly
//! with per-channel propagators (`f = 1`), the pair-local kernels coupled
//! across the channels and the exchange kernels per channel, the OFX chain
//! on the total charges and `W^σ = P^σF^σP^σ`. [`cotton_mouton_hypermagnetizability`]
//! dispatches on the reference; the open-shell arm is gated in the
//! CLOSED-SHELL LIMIT against this file's assembly and against the second
//! field difference of the unrestricted `χ` on a doublet.

use crate::error::{GxtbError, Result};
use crate::hessian::cpscf::{
    KernelSectors, OccVirtResponsePropagator, cpscf_analytic_kernel_apply,
    cpscf_analytic_kernel_apply_sectors, refuse_smeared_reference,
};
use crate::integrals::{GeneratedScfOptions, GeneratedScfState};
use crate::magnetic::giao::MagneticModel;
use crate::magnetic::mixed_pair::{
    MixedPairOperators, charge_response, frozen_exchange_charge_chain, kernel_charge_chain,
    metric_slot_charge_chain, mixed_field_magnetic_pair,
};
use crate::magnetic::scf_complex::ComplexMatrix;
use crate::magnetic::susceptibility::{
    ExchangeSlots, ImaginarySector, MagneticOperators, Magnetizability, ReferenceDensities,
    trace_product,
};
use crate::matrix::Matrix;
use crate::response::assembly_2np1::{
    density_uu_core, energy_weighted_first_core, scale_columns, scale_rows,
    second_order_pair_objects, to_ao, trace_ab,
};
use crate::response::polarizability::{
    Polarizability, static_polarizability_and_response_with_config,
};
use crate::response::second_order::{
    FieldSecondOrder, field_first_order_legs_from_parts, frozen_pair_objects,
    second_order_field_responses_from_state,
};
use crate::response::solver::ResponseSystem;
use crate::response::solver_config::ResponseSolverConfig;
use crate::response::third_derivative::restricted_g_bilinear_sectors;

/// The caller label every `trace_ab` in this file reports under.
const CM2: &str = "cotton_mouton (the Cotton-Mouton hypermagnetizability)";

/// The Cotton–Mouton hypermagnetizability of one converged closed-shell
/// reference, with the identities that certify it MEASURED beside it.
#[derive(Clone, Debug, PartialEq)]
pub struct CottonMouton {
    /// `η_{αβγδ} = −∂⁴E/∂B_α∂B_β∂F_γ∂F_δ` in atomic units, indexed
    /// `[B_α][B_β][F_γ][F_δ]`.
    pub eta: [[[[f64; 3]; 3]; 3]; 3],
    /// `Δη = (1/15)Σ_αβ(3η_{αβαβ} − η_{ααββ})`, the isotropic anisotropy a
    /// Cotton–Mouton experiment measures.
    pub anisotropy: f64,
    /// §6.4 (ii) on the two mixed pairings, worst
    /// `|ρ^{(cd)}(x^{(ab)}) − ρ^{(ab)}(x^{(cd)})|` over their scale — the one
    /// identity that tests the metric-carrying pairing functional as a whole,
    /// since its two sides contract entirely different objects. Measured,
    /// never imposed; `8.0e-17` on water.
    pub pairing_asymmetry: f64,
    /// `max|η_{αβγδ} − η_{βαγδ}| / max|η|`. `η` is symmetric in the two
    /// magnetic indices as a derivative but NOT row by row — several rows
    /// pick one magnetic leg — so this measures the hand-derived signs in
    /// exactly those rows, and is the only identity that reaches
    /// `ρ^{(BB)}(x^{(FF)})`, whose pairing partner is never solved.
    pub index_symmetry_magnetic: f64,
    /// The same for the two field indices, γ↔δ.
    pub index_symmetry_field: f64,
    /// The exchange charge chain's affinity in the shell charges, measured
    /// at one and at twice the displacement; the chain terms are exact
    /// two-point identities on that assumption, and the assembly refuses
    /// above `1e-9` rather than reporting it.
    pub charge_chain_nonlinearity: f64,
    /// Whether every response solve converged.
    pub converged: bool,
    /// Largest relative response residual used for this observable.
    pub max_residual: f64,
    /// Solver and model warnings, verbatim.
    pub warnings: Vec<String>,
}

impl CottonMouton {
    /// `Δη = (1/15)Σ_αβ(3η_{αβαβ} − η_{ααββ})`.
    pub fn anisotropy_of(eta: &[[[[f64; 3]; 3]; 3]; 3]) -> f64 {
        let mut sum = 0.0;
        for a in 0..3 {
            for b in 0..3 {
                sum += 3.0 * eta[a][b][a][b] - eta[a][a][b][b];
            }
        }
        sum / 15.0
    }
}

/// The surviving rows of theory §33.2's `(B_α, B_β, F_γ, F_δ)` term table in
/// the `(BB|FF)` pairing, each kept as its own tensor.
///
/// Every field is `E`-side (the fourth derivative of the ENERGY), indexed
/// `[α][β][γ][δ]`; `η = −Σ` of them. They are kept apart because the oracle
/// comparison can then name the row that is wrong, which a single sum cannot.
///
/// **Not a partial `η` under the name `η`** (design §16). This is the assembly's
/// breakdown, published for the gate; the observable is
/// [`cotton_mouton_hypermagnetizability`], which refuses until the gate closes.
///
/// # The exchange charge chain, and the one row that is a certified zero
///
/// The three `Λ=0` rows the table marks "small" — `⟨P^{(BF)}, g[iA^B, P^F]⟩`,
/// `⟨P^{(FF)}, g[iA^{B_α}, iA^{B_β}]⟩` and `h[iA, iA, P^F, P^F]` — have
/// pair-local parts that vanish by parity and exchange parts that survive
/// ONLY through the OFX `λ(q)` chain. The first assembly of this section left
/// them out and measured what that cost: `1.4e-4`, `3.6e-4` and `1.5e-3`
/// relative on water's `xxxx`, `zzxx` and `xzxz`, against an oracle floor
/// near `5e-6` — so "small" was true only of the first two components, and
/// the table's estimate was an argument that the measurement corrected.
///
/// They are present now, analytically. The chain is affine in the shell
/// charges (`λ_ij = λ0_ij(1 − ½(q_i kq_i + q_j kq_j))`, and the exchange Fock
/// is linear in `λ`), so its first derivative is an exact two-point identity
/// on the charge slot — the argument `ExchangeSlots` makes on the metric
/// slot — and its SECOND derivative, the `h` row, is identically zero. Both
/// statements are measured, not assumed: the chain block forms the derivative
/// at one and at twice the displacement and refuses the whole assembly if
/// they differ (`MixedPairReport::lambda_chain_nonlinearity`).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct FourthOrderGroups {
    /// `Λ=3`: `Tr(F^{(BBF_γ)}_frozen P^{F_δ})` and γ↔δ.
    pub lambda3: [[[[f64; 3]; 3]; 3]; 3],
    /// `Λ=2`: `Tr(F^{(BB)}_frozen P^{(FF)})`.
    pub bb_frozen_ff: [[[[f64; 3]; 3]; 3]; 3],
    /// `Λ=2`: `⟨P^{F_γ}, F^{(BB)}_P[P^{F_δ}]⟩`.
    pub ff_bb_p: [[[[f64; 3]; 3]; 3]; 3],
    /// `Λ=2` and `Λ=1` together: the four `(B,F)|(B,F)` assignments of
    /// `Tr(F^{(BF)}_frozen P^{(BF)})` plus `⟨P^{(BF)}, F^{(B)}_P[P^F]⟩`.
    pub mixed_pairs: [[[[f64; 3]; 3]; 3]; 3],
    /// `Λ=1`: `g^{(B_α)}[P^{B_β}, P^F, P^F]` and α↔β.
    pub g_b: [[[[f64; 3]; 3]; 3]; 3],
    /// `Λ=1`: `⟨P^{(FF)}, F^{(B_α)}_P[P^{B_β}]⟩` and α↔β.
    pub ff_b_p: [[[[f64; 3]; 3]; 3]; 3],
    /// `Λ=0`: `⟨P^{(BB)}, g[P^F, P^F]⟩`.
    pub bb_g_ff: [[[[f64; 3]; 3]; 3]; 3],
    /// `Λ=0`: `⟨P^{(BB)}, K[P^{(FF)}]⟩`.
    pub bb_k_ff: [[[[f64; 3]; 3]; 3]; 3],
    /// `Λ=0`: `⟨P^{(B_αF_γ)}, K[P^{(B_βF_δ)}]⟩`, both pairings.
    pub bf_k_bf: [[[[f64; 3]; 3]; 3]; 3],
    /// The constraint row `−Tr(S^{(BB)} W^{(FF)}_UU)`.
    pub constraint: [[[[f64; 3]; 3]; 3]; 3],
    /// The constraint row `−Σ Tr(S^{(B)} W^{(B F F)}_ΛUU)` of §6.2, for both
    /// magnetic legs — the row the first assembly of this section had missed
    /// altogether.
    pub lambda_uu_constraint: [[[[f64; 3]; 3]; 3]; 3],
    /// The pairing term `ρ^{(B_αB_β)}(x^{(F_γF_δ)})` of §6.3, through which the
    /// SOLVED field pair enters — the only place it does.
    pub rho_bb_ff: [[[[f64; 3]; 3]; 3]; 3],
    /// `ρ^{(B_αF_γ)}(x^{(B_βF_δ)}) + ρ^{(B_αF_δ)}(x^{(B_βF_γ)})`, through which
    /// the SOLVED mixed pairs enter. Each is also evaluated with the roles
    /// swapped and the difference reported as `MixedPairReport::pairing_asymmetry`.
    pub rho_bf_bf: [[[[f64; 3]; 3]; 3]; 3],
    /// The exchange charge-chain row `⟨P^{(BF)}_UU, g[iA^B, P^F]⟩` over its
    /// four assignments (see the type documentation).
    pub chain_bf_uu: [[[[f64; 3]; 3]; 3]; 3],
    /// The exchange charge-chain row `⟨P^{(FF)}_UU, g[iA^{B_α}, iA^{B_β}]⟩`,
    /// with the real `P^{(FF)}_UU` in the charge slot; its α↔β symmetry is
    /// reported as `MixedPairReport::lambda_chain_symmetry`.
    pub chain_ff_uu: [[[[f64; 3]; 3]; 3]; 3],
}

impl FourthOrderGroups {
    /// The rows in a fixed order with their names, for a breakdown that reads
    /// the same everywhere.
    pub fn named(&self) -> [(&'static str, &[[[[f64; 3]; 3]; 3]; 3]); 15] {
        [
            ("lambda3", &self.lambda3),
            ("bb_frozen_ff", &self.bb_frozen_ff),
            ("ff_bb_p", &self.ff_bb_p),
            ("mixed_pairs", &self.mixed_pairs),
            ("g_b", &self.g_b),
            ("ff_b_p", &self.ff_b_p),
            ("bb_g_ff", &self.bb_g_ff),
            ("bb_k_ff", &self.bb_k_ff),
            ("bf_k_bf", &self.bf_k_bf),
            ("constraint", &self.constraint),
            ("lambda_uu_constraint", &self.lambda_uu_constraint),
            ("rho_bb_ff", &self.rho_bb_ff),
            ("rho_bf_bf", &self.rho_bf_bf),
            ("chain_bf_uu", &self.chain_bf_uu),
            ("chain_ff_uu", &self.chain_ff_uu),
        ]
    }

    /// `E^{(B_αB_βF_γF_δ)}` from the rows present — the energy-side sum,
    /// before the sign that makes it `η`.
    pub fn energy_fourth_derivative(&self) -> [[[[f64; 3]; 3]; 3]; 3] {
        let mut out = [[[[0.0_f64; 3]; 3]; 3]; 3];
        for (_, block) in self.named() {
            for a in 0..3 {
                for b in 0..3 {
                    for g in 0..3 {
                        for d in 0..3 {
                            out[a][b][g][d] += block[a][b][g][d];
                        }
                    }
                }
            }
        }
        out
    }
}

/// The nine mixed pairs `U^{(B_α F_γ)}` of a closed-shell molecule, with the
/// structural identities theory §33.3 predicts MEASURED rather than imposed.
#[derive(Debug)]
pub struct MixedPairReport {
    /// `A^{(B_α F_γ)}` in the AO basis, indexed `[B axis][F axis]`; the mixed
    /// density is `P^{(BF)} = i A^{(BF)}`, real ANTISYMMETRIC.
    pub density: Vec<Vec<Matrix>>,
    /// `Ũ^{(B_α F_γ)}` in the MO basis, same indexing — the object the Cotton-Mouton hypermagnetizability
    /// assembly contracts, kept because a report that returned only the
    /// density would make the pairing term unreachable without re-solving.
    pub amplitude: Vec<Vec<Matrix>>,
    /// `ε̃^{(B_α F_γ)}_o` in the square MO layout (`oo` block), same indexing.
    /// Together with [`Self::amplitude`] this is the FULL variational variable
    /// `x^{(BF)} = (Ũ^{(BF)}_{·o}, fε̃^{(BF)}_o)` that the Cotton-Mouton hypermagnetizability pairing
    /// functional varies; the `vo` amplitudes alone are the reduction theory
    /// §6.1 forbids.
    pub multiplier: Vec<Vec<Matrix>>,
    /// Worst `max|ε̃_oo + ε̃_ooᵀ| / max|ε̃_oo|` over the nine pairs. The mixed
    /// multiplier is ANTISYMMETRIC because `ε^{(BF)} = iε̃` is Hermitian
    /// (theory §33.3.5) — measured, not imposed.
    pub multiplier_antisymmetry: f64,
    /// Worst disagreement between the two INDEPENDENT forms of `ε̃^{(BF)}_o`
    /// (theory §33.3.5): the Hermitian form, from the `λ_Bλ_F` coefficient of
    /// `ε_o = VᴴFV`, and the row form, read off `G^{(BF)} = 0` with the metric
    /// written out. They agree only if the first-order equations hold on the
    /// `vo` rows and the normalization (33.4) is the one the solve used, so
    /// this is an arbiter with no finite difference anywhere in it.
    pub multiplier_form_gap: f64,
    /// Worst antisymmetry of the mixed energy-weighted core over the nine
    /// pairs; `W^{(BF)} = iW̃` is Hermitian.
    pub energy_weighted_antisymmetry: f64,
    /// Worst disagreement between `W̃^{(BF)}` built FROM the multiplier and
    /// the same object built from the gauge-invariant closed form
    /// `W = ½P𝔉P`, which never mentions a multiplier (theory §33.3.5). This
    /// is the third route, and the one that tests the amplitude algebra
    /// connecting `ε̃^{(BF)}_o` to the densities.
    pub energy_weighted_gap: f64,
    /// Worst `max|T̃_oo + T̃_ooᵀ| / max|T̃_oo|` over the nine pairs — the
    /// antisymmetry of the normalization (33.4), which is what makes the
    /// mixed-sector constraint solvable at all.
    pub normalization_antisymmetry: f64,
    /// Worst `max|A + Aᵀ| / max|A|` over the nine pairs (theory §33.3.3).
    pub density_antisymmetry: f64,
    /// `E^{(B_α B_β F_γ)} = −∂χ_{αβ}/∂F_γ` in atomic units — the `2n+1` THIRD
    /// derivative of theory §33.4, indexed `[α][β][γ]`.
    ///
    /// It needs no second-order solve beyond the Cotton-Mouton mixed pair pairs, and it is the
    /// stepping stone the Cotton-Mouton hypermagnetizability takes BEFORE the fourth order: every hard object
    /// of the magnetic sector appears here under an oracle that can name
    /// which one is wrong (the first `F`-difference of the analytic `χ`),
    /// instead of being buried in a fourth-order sum where a failure names
    /// nothing.
    pub third_derivative: [[[f64; 3]; 3]; 3],
    /// `max_{αβγ} |E^{(αβγ)} − E^{(βαγ)}|`, the α↔β symmetry of
    /// [`Self::third_derivative`], MEASURED and never imposed.
    ///
    /// The Hellmann–Feynman arrangement puts the pair on `(B_α, F_γ)` and the
    /// HF index on `B_β`, so the two magnetic axes enter through completely
    /// different objects — α through the first-order density and the solved
    /// mixed pair, β through the phase, the frozen operator and the metric.
    /// Nothing in the assembly symmetrizes them, so agreement is evidence
    /// about the term table rather than about the data layout. Read it
    /// against [`Self::third_derivative_scale`].
    pub third_derivative_symmetry: f64,
    /// `max_{αβγ} |E^{(αβγ)}|` — the scale the residual above is read
    /// against, because a residual quoted without the size of the thing it
    /// bounds says nothing.
    pub third_derivative_scale: f64,
    /// `Tr(F_x·P) = 2E_x` on the EXCHANGE block of `F^{(B_αB_β)}_frozen`,
    /// worst over `(α,β)`, relative.
    ///
    /// Reported rather than only asserted, because it is the ONE identity of
    /// that operator's four blocks that can fail. The other three — the ACP
    /// projector, `T^mag` and the pair-local explicit half — are each built
    /// by deleting the explicit `P` from an energy written as `E = Σ F·P`, so
    /// restoring it by tracing cannot disagree. The exchange block's `F_x`
    /// comes back from production's own slot map beside its `E_x`, which is
    /// what makes this a comparison of two independently produced objects.
    pub frozen_fock_exchange_homogeneity: f64,
    /// The `(BB|FF)` fourth-order term table, row by row. See
    /// [`FourthOrderGroups`] for what is present and what is deliberately
    /// absent; this is the assembly's breakdown for the gate, not `η`.
    pub fourth_order: FourthOrderGroups,
    /// §6.4 (ii) on the two mixed pairings: worst
    /// `|ρ^{(cd)}(x^{(ab)}) − ρ^{(ab)}(x^{(cd)})|` over the scale of the two,
    /// MEASURED. It is the one identity that tests the metric-carrying `ρ` as
    /// a whole, because the two sides contract entirely different objects.
    pub pairing_asymmetry: f64,
    /// `W^{(FF)} = W^δ + W^{(FF)}_UU` from the multiplier and the amplitude
    /// algebra, against the gauge-invariant `½PFP` expanded to second order,
    /// worst over the six pairs, relative. The mixed pair's "third route",
    /// applied to the field pair; it tests `ε^{(FF)}_o` and the `_UU` algebra
    /// the constraint rows stand on.
    pub field_energy_weighted_gap: f64,
    /// Worst relative disagreement between the exchange charge-chain kernel
    /// derivative formed at one and at twice the charge displacement. The
    /// chain is affine in the shell charges, so this is a measurement of an
    /// identity; the assembly REFUSES above `1e-9` rather than reporting it.
    pub lambda_chain_nonlinearity: f64,
    /// The α↔β symmetry of `⟨P^{(FF)}_UU, g[iA_α, iA_β]⟩`, relative — the
    /// self-adjointness of `dK_anti/dq`, measured rather than imposed.
    pub lambda_chain_symmetry: f64,
    /// `max|E^{(αβγδ)} − E^{(βαγδ)}| / max|E|` of the assembled fourth
    /// derivative — symmetric as a derivative, NOT symmetric row by row, so a
    /// measurement of the hand-derived signs in the rows that pick one
    /// magnetic leg; the only identity that reaches `ρ^{(BB)}(x^{(FF)})`.
    pub fourth_order_symmetry_ab: f64,
    /// The same for the two field indices, γ↔δ.
    pub fourth_order_symmetry_gd: f64,
    /// `𝔉̃^{(B_αF_γ)}` without the mixed density's own kernel image, indexed
    /// `[B axis][F axis]` — the AO operator that is two rows of the third and
    /// fourth-order term tables at once (see
    /// `MixedFieldMagneticPair::frozen_and_first_order`). Real ANTISYMMETRIC.
    pub mixed_frozen: [[Matrix; 3]; 3],
    /// `W̃^{(B_αF_γ)}` in the AO basis, `[B axis][F axis]`, real
    /// antisymmetric.
    pub energy_weighted: [[Matrix; 3]; 3],
    /// `P^{F_γ}`, the field first-order AO densities, real symmetric.
    pub field_density: [Matrix; 3],
    /// `P^{(F_γF_δ)}`, the field second-order AO densities, real symmetric.
    pub field_second_density: [[Matrix; 3]; 3],
    /// Every CPSCF converged.
    pub converged: bool,
    /// Largest relative residual over every solve.
    pub max_residual: f64,
    /// Most iterations any one solve needed.
    pub max_iterations: usize,
    /// Solver and model warnings, verbatim.
    pub warnings: Vec<String>,
}

/// The Cotton-Mouton mixed pair: the mixed second-order pairs `U^{(B_α F_γ)}` (theory
/// §33.3) on a converged CLOSED-SHELL state.
///
/// This returns the OBJECT, not the observable. `η` is assembled from it at
/// the Cotton-Mouton hypermagnetizability, and [`cotton_mouton_hypermagnetizability`] still refuses.
///
/// # What is solved
///
/// One anti-Hermitian CPSCF per `(B_α, F_γ)` combination — nine in all —
/// against the SAME operator `D + K̃_anti` the magnetizability inverts, with
/// the right-hand side the `F`-derivative of the magnetic equation. The three
/// magnetic legs and the three field legs are solved once each and shared.
///
/// # Errors
///
/// A collinear open shell — this driver is the RESTRICTED assembly; the
/// open-shell one, per spin channel, is
/// [`crate::magnetic::cotton_mouton_uhf::mixed_magnetic_field_pairs_unrestricted`]
/// and returns per-channel objects ([`GxtbError::InvalidInput`] naming it) —
/// a Fermi-smeared reference, a periodic cell (through the magnetic
/// operators' own refusal), and whatever the response solves refuse.
pub fn mixed_magnetic_field_pairs(
    generated: &mut GeneratedScfState,
    options: &GeneratedScfOptions,
    model: MagneticModel,
    config: &ResponseSolverConfig,
) -> Result<MixedPairReport> {
    config.validate()?;
    refuse_smeared_reference(
        &generated.electronic_state,
        "the mixed magnetic x field second-order pair U^(BF) (theory 33.3, the Cotton-Mouton mixed pair)",
    )?;
    if generated.unrestricted_scf.is_some() {
        return Err(GxtbError::InvalidInput(
            "mixed_magnetic_field_pairs is the RESTRICTED Cotton-Mouton assembly; this state is \
             a collinear open shell, whose per-channel objects come from \
             magnetic::cotton_mouton_uhf::mixed_magnetic_field_pairs_unrestricted (open-shell Cotton-Mouton) \
             — the observable cotton_mouton_hypermagnetizability dispatches on the reference"
                .to_string(),
        ));
    }

    // ---- everything that needs the MUTABLE potential, first --------------
    let field_second_order: FieldSecondOrder =
        second_order_field_responses_from_state(generated, options, config)?;
    let field_response = &field_second_order.first_order;
    let density = generated
        .electronic_state
        .density
        .as_ref()
        .ok_or_else(|| {
            GxtbError::InvalidInput(
                "the mixed pair needs the converged density on the state".to_string(),
            )
        })?
        .clone();
    let field_operators = &field_second_order.field_operators;
    let amplitudes = field_response.u_restricted.clone().ok_or_else(|| {
        GxtbError::InvalidInput(
            "the mixed pair needs the restricted field amplitudes U^F".to_string(),
        )
    })?;
    // The propagator BOTH sectors share: the converged Fock in the production
    // metric. Built once so the magnetic solve and the field legs cannot be
    // transformed with two different orbital sets.
    let fock = generated.electronic_state.fock.as_ref().ok_or_else(|| {
        GxtbError::InvalidInput("the mixed pair needs the converged Fock".to_string())
    })?;
    let electrons = generated.electronic_state.electron_count.ok_or_else(|| {
        GxtbError::InvalidInput("the mixed pair needs the state electron count".to_string())
    })?;
    let propagator = OccVirtResponsePropagator::from_converged_restricted(
        fock,
        &generated.scc_potential.overlap,
        electrons,
    )?;
    let field_legs = field_first_order_legs_from_parts(
        generated,
        options,
        &propagator,
        field_operators,
        &field_response.dp_dfield,
        &amplitudes,
    )?;
    // `K_pl[P^{F_γ}]` — the Hermitian kernel WITHOUT the exchange sector.
    // The split is theory §33.3.4's, and it is the reason
    // `KernelSectors::PairLocalOnly` exists: the two families reach `B`
    // through different chains and must not be applied as one object.
    let mut pair_local_kernel: Vec<Matrix> = Vec::with_capacity(3);
    for leg in &field_legs {
        pair_local_kernel.push(cpscf_analytic_kernel_apply_sectors(
            &generated.electronic_state,
            &mut generated.scc_potential,
            options,
            &leg.density,
            KernelSectors::PairLocalOnly,
        )?);
    }

    // ---- the FIELD second order and everything the fourth order needs from
    //      the MUTABLE potential, before the magnetic sector borrows it ----
    //
    // Theory §6.1 splits the fourth derivative into FIRST-ORDER-ONLY rows, in
    // which every second-order density is its `_UU` block (products of
    // first-order amplitudes, §4), and THREE pairing terms `ρ`, through which
    // the SOLVED second-order responses enter and nowhere else. The objects
    // built here therefore come in two kinds that are never mixed: the `_UU`
    // blocks, and the variation `x^{(FF)} = (U^{(FF)}_{·o}, fε^{(FF)}_o)` of
    // §6.3 with its `P^δ` and `W^δ`. The first assembly of this section used
    // the full `P^{(FF)}` in the explicit rows and had no `ρ` at all; it came
    // out 50–65 % low against the oracle, which is what this split is worth.
    let n_ao = density.nrows();
    // `g_pl[P^{F_γ}, P^{F_δ}]`, the PAIR-LOCAL third-order kernel (theory
    // §33.2's `g_pl`): the rows in which a `B`-derivative acts through the
    // Mulliken PHASE must not carry the exchange arm, whose `B` dependence is
    // the metric slot and is added on its own. The first assembly used the
    // full `g` here and was 9.1e-4 off on `eta_yyzz`, a component the three
    // first gated were blind to by symmetry.
    let mut g_pl_ff: [[Matrix; 3]; 3] =
        std::array::from_fn(|_| std::array::from_fn(|_| Matrix::zeros(n_ao, n_ao)));
    for gamma in 0..3 {
        for delta in gamma..3 {
            let block = restricted_g_bilinear_sectors(
                &generated.electronic_state,
                &generated.scc_potential,
                options,
                &field_legs[gamma].density,
                &field_legs[delta].density,
                KernelSectors::PairLocalOnly,
            )?;
            g_pl_ff[delta][gamma] = block.clone();
            g_pl_ff[gamma][delta] = block;
        }
    }
    let zero_ao = || Matrix::zeros(n_ao, n_ao);
    let occupations = propagator.occupations.to_vec();
    let f_eps: Vec<f64> = occupations
        .iter()
        .zip(propagator.orbital_energies.iter())
        .map(|(f, e)| f * e)
        .collect();
    let system = ResponseSystem::molecular_restricted(&propagator)?;
    let arr =
        || -> [[Matrix; 3]; 3] { std::array::from_fn(|_| std::array::from_fn(|_| zero_ao())) };
    // `g[P^{F_γ}, P^{F_δ}]` is the matrix the pair solve already built.
    let mut g_ff = arr();
    // The `_UU` block of `P^{(FF)}` and of `W^{(FF)}` (§4), and the kernel
    // images the rows contract the former with.
    let mut p_ff_uu = arr();
    let mut w_ff_uu = arr();
    let mut k_full_ff_uu = arr();
    let mut k_pl_ff_uu = arr();
    // The solved variation `x^{(FF)}`: `δU`, `ε^{(FF)}_o`, and `P^δ`, `W^δ`
    // with their kernel images.
    let mut u_delta_ff = arr();
    let mut eps_delta_ff = arr();
    let mut p_delta_ff = arr();
    let mut w_delta_ff = arr();
    let mut k_full_delta_ff = arr();
    let mut k_pl_delta_ff = arr();
    // The FULL `P^{(FF)}`, kept for the report and for one cross-check.
    let mut p_ff = arr();
    // `K[P^{F_γ}]`, for the closed-form cross-check of `W^{(FF)}` below.
    let mut k_full_f: Vec<Matrix> = Vec::with_capacity(3);
    for leg in &field_legs {
        k_full_f.push(cpscf_analytic_kernel_apply(
            &generated.electronic_state,
            &mut generated.scc_potential,
            options,
            &leg.density,
        )?);
    }
    let fock_ao = generated.electronic_state.fock.clone().ok_or_else(|| {
        GxtbError::InvalidInput(
            "the Cotton-Mouton hypermagnetizability needs the converged Fock on the state"
                .to_string(),
        )
    })?;
    let mut field_energy_weighted_gap = 0.0_f64;
    for gamma in 0..3 {
        for delta in gamma..3 {
            let pair = field_second_order
                .pairs
                .iter()
                .find(|pair| pair.axes == (gamma, delta))
                .ok_or_else(|| {
                    GxtbError::InvalidInput(format!(
                        "the Cotton-Mouton hypermagnetizability: the field second order carries no pair for axes ({gamma}, {delta})"
                    ))
                })?;
            // The variation, completed the way the second hyperpolarizability
            // completes its own: the multiplier `ε^{(FF)}_o` is evaluated
            // AFTER the `vo` solve from the oo block of the second-order
            // projected equation, which is what makes `x^{(FF)}` the FULL
            // variational variable rather than its vo half (§6.1).
            let frozen_pair = frozen_pair_objects(
                None,
                field_legs[gamma].id,
                field_legs[delta].id,
                &field_legs[gamma].density,
                &field_legs[delta].density,
            )?;
            let objects = second_order_pair_objects(
                generated,
                options,
                &propagator,
                &system,
                &field_legs[gamma],
                &field_legs[delta],
                &frozen_pair,
                &pair.response,
            )?;
            // `P^δ = C(δU f + f δUᵀ)Cᵀ`, `W^δ = C(δU fε + fε δUᵀ + f ε^δ_o)Cᵀ`.
            let occupied_cols = scale_columns(&objects.rotation, &occupations);
            let mut p_delta_core = occupied_cols.transpose();
            p_delta_core.add_assign(&occupied_cols)?;
            let p_delta = to_ao(&propagator, &p_delta_core)?;
            let w_delta = to_ao(
                &propagator,
                &energy_weighted_first_core(
                    &propagator,
                    &objects.rotation,
                    &objects.multiplier_mo,
                )?,
            )?;
            // `P^{(FF)}_UU` and `W^{(FF)}_UU` (§4): first-order objects only.
            let (ug, ud) = (&field_legs[gamma].rotation, &field_legs[delta].rotation);
            let (eg, ed) = (
                &field_legs[gamma].multiplier_mo,
                &field_legs[delta].multiplier_mo,
            );
            let p_uu = to_ao(&propagator, &density_uu_core(ug, ud, &occupations)?)?;
            let w_uu_core = {
                let mut core = scale_columns(ug, &f_eps).mul(&ud.transpose())?;
                core.add_assign(&scale_columns(ud, &f_eps).mul(&ug.transpose())?)?;
                core.add_assign(&scale_columns(ug, &occupations).mul(ed)?)?;
                core.add_assign(&scale_rows(ed, &occupations).mul(&ug.transpose())?)?;
                core.add_assign(&scale_columns(ud, &occupations).mul(eg)?)?;
                core.add_assign(&scale_rows(eg, &occupations).mul(&ud.transpose())?)?;
                core
            };
            let w_uu = to_ao(&propagator, &w_uu_core)?;
            let k_full_uu = cpscf_analytic_kernel_apply(
                &generated.electronic_state,
                &mut generated.scc_potential,
                options,
                &p_uu,
            )?;
            let k_pl_uu = cpscf_analytic_kernel_apply_sectors(
                &generated.electronic_state,
                &mut generated.scc_potential,
                options,
                &p_uu,
                KernelSectors::PairLocalOnly,
            )?;
            let k_full_delta = cpscf_analytic_kernel_apply(
                &generated.electronic_state,
                &mut generated.scc_potential,
                options,
                &p_delta,
            )?;
            let k_pl_delta = cpscf_analytic_kernel_apply_sectors(
                &generated.electronic_state,
                &mut generated.scc_potential,
                options,
                &p_delta,
                KernelSectors::PairLocalOnly,
            )?;
            // CROSS-CHECK, the mixed pair's "third route" applied to the field
            // pair: `W^{(FF)} = W^δ + W^{(FF)}_UU` from the multiplier and the
            // amplitude algebra, against the gauge-invariant `W = ½PFP`
            // expanded to second order, which never mentions a multiplier.
            // `F^{(γδ)} = g + K[P^{(FF)}]` (the field frozen block is zero) and
            // `F^γ = h^γ + K[P^γ]`; `K` is linear so `K[P^{(FF)}]` is the sum of
            // the two images already in hand.
            let mut p_full = p_uu.clone();
            p_full.add_assign(&p_delta)?;
            let mut fock_ff = pair.response.fock_ab_bilinear_ao.clone();
            fock_ff.add_assign(&k_full_uu)?;
            fock_ff.add_assign(&k_full_delta)?;
            let fock_g = {
                let mut t = field_operators[gamma].clone();
                t.add_assign(&k_full_f[gamma])?;
                t
            };
            let fock_d = {
                let mut t = field_operators[delta].clone();
                t.add_assign(&k_full_f[delta])?;
                t
            };
            let (pg, pd) = (&field_legs[gamma].density, &field_legs[delta].density);
            let triple =
                |a: &Matrix, b: &Matrix, c: &Matrix| -> Result<Matrix> { a.mul(b)?.mul(c) };
            let mut w_closed = triple(&p_full, &fock_ao, &density)?;
            w_closed.add_assign(&triple(&density, &fock_ff, &density)?)?;
            w_closed.add_assign(&triple(&density, &fock_ao, &p_full)?)?;
            w_closed.add_assign(&triple(pg, &fock_d, &density)?)?;
            w_closed.add_assign(&triple(pg, &fock_ao, pd)?)?;
            w_closed.add_assign(&triple(&density, &fock_g, pd)?)?;
            w_closed.add_assign(&triple(pd, &fock_g, &density)?)?;
            w_closed.add_assign(&triple(pd, &fock_ao, pg)?)?;
            w_closed.add_assign(&triple(&density, &fock_d, pg)?)?;
            let w_closed = w_closed.scaled(0.5);
            let mut w_sum = w_delta.clone();
            w_sum.add_assign(&w_uu)?;
            let mut worst = 0.0_f64;
            for r in 0..n_ao {
                for c in 0..n_ao {
                    worst = worst.max((w_closed[(r, c)] - w_sum[(r, c)]).abs());
                }
            }
            field_energy_weighted_gap =
                field_energy_weighted_gap.max(worst / w_closed.max_abs().max(1.0e-300));

            for (x, y) in [(gamma, delta), (delta, gamma)] {
                g_ff[x][y] = pair.response.fock_ab_bilinear_ao.clone();
                p_ff_uu[x][y] = p_uu.clone();
                w_ff_uu[x][y] = w_uu.clone();
                k_full_ff_uu[x][y] = k_full_uu.clone();
                k_pl_ff_uu[x][y] = k_pl_uu.clone();
                u_delta_ff[x][y] = objects.rotation.clone();
                eps_delta_ff[x][y] = objects.multiplier_mo.clone();
                p_delta_ff[x][y] = p_delta.clone();
                w_delta_ff[x][y] = w_delta.clone();
                k_full_delta_ff[x][y] = k_full_delta.clone();
                k_pl_delta_ff[x][y] = k_pl_delta.clone();
                p_ff[x][y] = p_full.clone();
            }
        }
    }
    // The Mulliken shell-charge RESPONSE of every real density the exchange
    // charge chain is contracted with: `q[D] = q(P + D) − q(P)`, EXACT because
    // Mulliken charges are linear in the density (the difference of two
    // evaluations is the response itself, not a quotient). These feed the
    // λ-chain rows built in the magnetic sector below.
    let dq_f: Vec<Vec<f64>> = (0..3)
        .map(|f| charge_response(&generated.scc_potential, &density, &field_legs[f].density))
        .collect::<Result<_>>()?;
    let mut dq_uu: [[Vec<f64>; 3]; 3] =
        std::array::from_fn(|_| std::array::from_fn(|_| Vec::new()));
    let mut dq_delta: [[Vec<f64>; 3]; 3] =
        std::array::from_fn(|_| std::array::from_fn(|_| Vec::new()));
    for gamma in 0..3 {
        for delta in 0..3 {
            dq_uu[gamma][delta] =
                charge_response(&generated.scc_potential, &density, &p_ff_uu[gamma][delta])?;
            dq_delta[gamma][delta] = charge_response(
                &generated.scc_potential,
                &density,
                &p_delta_ff[gamma][delta],
            )?;
        }
    }

    // ---- the magnetic sector, immutable from here ------------------------
    let state = &*generated;
    // `build_with_frozen_fock`, not `build`: the third derivative below needs
    // the P-DERIVATIVE of the frozen second-order magnetic energy and not
    // only its value (theory §33.4).
    let operators = MagneticOperators::build_with_frozen_fock(
        state,
        options,
        model,
        &ReferenceDensities::Restricted(&density),
    )?;
    let frozen_fock = operators.frozen_fock.as_ref().ok_or_else(|| {
        GxtbError::InvalidInput(
            "the Cotton-Mouton hypermagnetizability: build_with_frozen_fock returned no F^(BB)_frozen; the third derivative \
             cannot be assembled without it"
                .to_string(),
        )
    })?;
    let sector = ImaginarySector::new(state, operators.shell_charges.clone(), *config)?;
    let mut magnetic_legs = Vec::with_capacity(3);
    for axis in 0..3 {
        magnetic_legs.push(sector.solve(
            &operators.phi[0][axis],
            Some(&operators.sigma[axis]),
            &format!("B{{{axis}}} (the Cotton-Mouton mixed pair)"),
        )?);
    }

    let mut rows: Vec<Vec<Matrix>> = Vec::with_capacity(3);
    let mut amplitude_rows: Vec<Vec<Matrix>> = Vec::with_capacity(3);
    let mut multiplier_rows: Vec<Vec<Matrix>> = Vec::with_capacity(3);
    // Indexed `[B axis][F axis]`, filled in the loop below and read by the
    // third derivative after it. Fixed 3x3 arrays rather than pushed `Vec`s
    // because the third-derivative assembly indexes them out of order — it
    // needs the `(α, γ)` pair while iterating `β` — and a `Vec` built by
    // pushing would only be safe to index that way by accident of the loop
    // order.
    let zero_ao = || Matrix::zeros(density.nrows(), density.ncols());
    let mut energy_weighted_rows: [[Matrix; 3]; 3] =
        std::array::from_fn(|_| std::array::from_fn(|_| zero_ao()));
    let mut mixed_frozen_rows: [[Matrix; 3]; 3] =
        std::array::from_fn(|_| std::array::from_fn(|_| zero_ao()));
    let mut multiplier_antisymmetry = 0.0_f64;
    let mut multiplier_form_gap = 0.0_f64;
    let mut energy_weighted_antisymmetry = 0.0_f64;
    let mut energy_weighted_gap = 0.0_f64;
    let mut normalization_antisymmetry = 0.0_f64;
    let mut density_antisymmetry = 0.0_f64;
    // The pairs' own charge-chain linearity measurements, folded into the
    // magnetic-sector value below; and the pairs' published `g[P^B, P^F]`
    // chain, reused by the fourth order so there is ONE construction of it.
    let mut pair_chain_nonlinearity = 0.0_f64;
    let mut lambda_f: [[Matrix; 3]; 3] = arr();
    let mut converged = field_second_order.converged;
    let mut max_residual = field_second_order.max_cg_residual;
    let mut max_iterations = field_second_order
        .pairs
        .iter()
        .map(|pair| pair.response.report.iterations)
        .fold(field_second_order.polarizability.iterations, usize::max);
    let mut warnings = field_second_order.warnings.clone();
    for (b_axis, magnetic) in magnetic_legs.iter().enumerate() {
        converged &= magnetic.converged;
        max_residual = max_residual.max(magnetic.residual);
        max_iterations = max_iterations.max(magnetic.iterations);
        warnings.extend(magnetic.warnings.iter().cloned());
        let mut row = Vec::with_capacity(3);
        let mut amplitude_row = Vec::with_capacity(3);
        let mut multiplier_row = Vec::with_capacity(3);
        for (f_axis, field) in field_legs.iter().enumerate() {
            let pair = mixed_field_magnetic_pair(
                &sector,
                &state.scc_potential,
                &density,
                magnetic,
                field,
                &MixedPairOperators {
                    theta: &operators.theta[b_axis],
                    sigma: &operators.sigma[b_axis],
                    field_operator: &field_operators[f_axis],
                    pair_local_kernel_field: &pair_local_kernel[f_axis],
                },
                &format!("U^(B{b_axis}F{f_axis}) (the Cotton-Mouton mixed pair)"),
            )?;
            normalization_antisymmetry =
                normalization_antisymmetry.max(pair.normalization_antisymmetry);
            multiplier_antisymmetry = multiplier_antisymmetry.max(pair.multiplier_antisymmetry);
            multiplier_form_gap = multiplier_form_gap.max(pair.multiplier_form_gap);
            energy_weighted_antisymmetry =
                energy_weighted_antisymmetry.max(pair.energy_weighted_antisymmetry);
            energy_weighted_gap = energy_weighted_gap.max(pair.energy_weighted_gap);
            density_antisymmetry = density_antisymmetry.max(pair.density_antisymmetry);
            pair_chain_nonlinearity = pair_chain_nonlinearity.max(pair.charge_chain_nonlinearity);
            lambda_f[b_axis][f_axis] = pair.charge_chain;
            converged &= pair.converged;
            max_residual = max_residual.max(pair.residual);
            max_iterations = max_iterations.max(pair.iterations);
            warnings.extend(pair.warnings);
            energy_weighted_rows[b_axis][f_axis] = pair.energy_weighted;
            mixed_frozen_rows[b_axis][f_axis] = pair.frozen_and_first_order;
            row.push(pair.density);
            amplitude_row.push(pair.amplitude);
            multiplier_row.push(pair.multiplier);
        }
        rows.push(row);
        amplitude_rows.push(amplitude_row);
        multiplier_rows.push(multiplier_row);
    }

    // The mixed pairs split the same way (§6.1): `A^{(BF)} = A^δ + A_UU`, with
    // `A_UU = C(Ũ^B f U^{Fᵀ} − U^F f Ũ^{Bᵀ})Cᵀ` the first-order block (the `i`
    // of `U^B = iŨ^B` divided out, which is what turns the symmetric `_UU`
    // form of §4 into this antisymmetric one) and `A^δ` the SOLVED variation.
    // On an imaginary antisymmetric density the charge, spin and λ sectors
    // are silent (§8.2) and `K` is `iK_x^anti` alone; both images are taken
    // here, while the sector's borrow of the state is alive.
    let mut a_uu: [[Matrix; 3]; 3] = arr();
    let mut a_delta: [[Matrix; 3]; 3] = arr();
    let mut k_anti_uu: [[Matrix; 3]; 3] = arr();
    let mut k_anti_delta: [[Matrix; 3]; 3] = arr();
    for b_axis in 0..3 {
        for f_axis in 0..3 {
            let ub = &magnetic_legs[b_axis].amplitude;
            let uf = &field_legs[f_axis].rotation;
            let mut core = scale_columns(ub, &occupations).mul(&uf.transpose())?;
            core.add_scaled_assign(&scale_columns(uf, &occupations).mul(&ub.transpose())?, -1.0)?;
            let uu = to_ao(&propagator, &core)?;
            let mut delta = rows[b_axis][f_axis].clone();
            delta.add_scaled_assign(&uu, -1.0)?;
            k_anti_uu[b_axis][f_axis] = sector.kernel(&uu)?;
            k_anti_delta[b_axis][f_axis] = sector.kernel(&delta)?;
            a_uu[b_axis][f_axis] = uu;
            a_delta[b_axis][f_axis] = delta;
        }
    }

    // ---- the exchange CHARGE CHAIN, analytically ----------------------
    //
    // The unified exchange sees the density a second way, through the OFX
    // coupling `λ_ij = λ0_ij (1 − ½(q_i kq_i + q_j kq_j))` and `r_i = λ_ii/const`
    // — the only charge-dependent inputs of `unified_exchange_kernel_inputs`
    // — and both are AFFINE in the Mulliken charges, while the exchange Fock
    // is LINEAR in `λ` and `r` (each enters as a coefficient, `−½λ·x` and
    // `r·(…)`, in the onsite Hadamard). So along a charge displacement the
    // anti-Hermitian kernel is exactly affine, and
    //
    //     dK_anti[A]/dq · dq = ½( K_anti(q + dq)[A] − K_anti(q − dq)[A] )
    //
    // is an IDENTITY, not a difference quotient — the same argument that lets
    // `ExchangeSlots` differentiate the metric slot, made on the charge slot.
    // It is asserted rather than assumed: the same object is formed at twice
    // the displacement and must agree to machine precision, and a model in
    // which λ(q) switched would be refused here by name. The second charge
    // derivative — theory §33.2's `h[iA, iA, P^F, P^F]` row — is then
    // identically zero, which the same measurement certifies.
    //
    // `q[iA] = 0` (an antisymmetric density has no Mulliken population), so
    // every chain term has a REAL density in the charge slot and the
    // imaginary legs in the kernel slot; `g_x[iA, D] = i·(dK_anti/dq·q[D])[A]`.
    // `dK_anti[A_b]/dq · q[P^{F_f}]` came with the pairs (`lambda_f`, the
    // published `charge_chain`, one construction). The two the fourth order
    // needs beyond that — the chain along `q[P^{(FF)}_UU]` and along
    // `q[P^δ_FF]` — are built here by the same exact helper, and the
    // linearity measurement is folded together with the pairs' own.
    let mut lambda_chain_nonlinearity = pair_chain_nonlinearity;
    let mut lambda_uu: [[[Matrix; 3]; 3]; 3] = std::array::from_fn(|_| arr());
    let mut lambda_delta: [[[Matrix; 3]; 3]; 3] = std::array::from_fn(|_| arr());
    for b in 0..3 {
        let a = &magnetic_legs[b].density;
        for gamma in 0..3 {
            for delta in gamma..3 {
                let (uu, nl_uu) = kernel_charge_chain(&sector, &dq_uu[gamma][delta], a)?;
                let (dl, nl_dl) = kernel_charge_chain(&sector, &dq_delta[gamma][delta], a)?;
                lambda_chain_nonlinearity = lambda_chain_nonlinearity.max(nl_uu).max(nl_dl);
                lambda_uu[b][delta][gamma] = uu.clone();
                lambda_delta[b][delta][gamma] = dl.clone();
                lambda_uu[b][gamma][delta] = uu;
                lambda_delta[b][gamma][delta] = dl;
            }
        }
    }

    // ---- the Cotton-Mouton hypermagnetizability step 2: the third derivative E^(B_α B_β F_γ) = −∂χ/∂F ------
    //
    // A `2n+1` third derivative in the Hellmann–Feynman form of §4 with the
    // PAIR on `(B_α, F_γ)` and the HF index `B_β` (theory §33.4). It needs no
    // second-order solve beyond the Cotton-Mouton mixed pair pairs already built above, and every
    // operator it reads is in scope here.
    //
    // The four contributions, with each `i` already divided out — every
    // `B`-carrying factor is `i` times a real one, and each term below pairs
    // exactly two of them, so `i·i = −1` is what produces the signs:
    //
    //   1. E^(BBF)_frozen      = −Tr((P ∘ θ_α ∘ θ_β) h^(γ))
    //   2+4. the pair's own    = −Tr(A_α · 𝔉̃_{βγ}), where 𝔉̃ is
    //        `frozen_and_first_order`: `θ_β∘h^(γ)` (entry 2) plus
    //        `θ_β∘K_pl[P^F] + DF_x(S)[Σ_β]|_{P^F}` (entry 4), summed.
    //   3. S^(FB) = 0, so no metric term with the field leg.
    //   5. Tr(F^(B_β)_frozen P^(B_αF_γ)) = −Tr(Φ_β A^(B_αF_γ))
    //   6. −Tr(S^(B_β) W^(B_αF_γ))       = +Tr(Σ_β W̃^(B_αF_γ))
    //
    // NOTHING SYMMETRIZES THIS IN α ↔ β. The pair sits on `(B_α, F_γ)` and
    // the HF index is `B_β`, so the two magnetic axes enter through entirely
    // different objects — α through the first-order density and the solved
    // pair, β through the phase, the frozen operator and the metric. The
    // third derivative must nevertheless be symmetric in them, which makes
    // that symmetry a MEASUREMENT of the assembly rather than a property of
    // its data layout.
    let mut third = [[[0.0_f64; 3]; 3]; 3];
    for (alpha, magnetic) in magnetic_legs.iter().enumerate() {
        for beta in 0..3 {
            // `P ∘ θ_α ∘ θ_β`, the frozen second-order magnetic density
            // phase, contracted with the field operator.
            let mut phased = Matrix::zeros(density.nrows(), density.ncols());
            for r in 0..density.nrows() {
                for c in 0..density.ncols() {
                    phased[(r, c)] = density[(r, c)]
                        * operators.theta[alpha][(r, c)]
                        * operators.theta[beta][(r, c)];
                }
            }
            for gamma in 0..3 {
                let frozen_term = -trace_product(&phased, &field_operators[gamma]);
                let pair_term = -trace_product(&magnetic.density, &mixed_frozen_rows[beta][gamma]);
                let response_term = -trace_product(&operators.phi[0][beta], &rows[alpha][gamma]);
                let metric_term =
                    trace_product(&operators.sigma[beta], &energy_weighted_rows[alpha][gamma]);
                // `−Tr(F^(B_α B_β)_frozen · P^(F_γ))`, the term theory §33.4's
                // list for this arrangement DID NOT CARRY. It was found by
                // measurement, not by reading: with the other four terms the
                // third derivative was 26.95 % low against an oracle whose
                // Richardson ratio was 4.0007, i.e. against a difference that
                // was unambiguously converged. Three of those four are
                // ASYMMETRIC in α↔β and their sum was symmetric to 3e-16
                // relative, so whatever was missing had to be symmetric in
                // α↔β — and this is the only object of that shape the sector
                // has. Both factors are real (the frozen second-order Fock is
                // real symmetric and so is the field's first-order density),
                // so no `i` is divided out here and the sign is the bare one.
                //
                // `K_pl[P^(F_γ)]` is `pair_local_kernel[gamma]`, which the
                // driver already built for the pair solve — exactly the reuse
                // `FrozenSecondOrderFock` publishes its kernel ARGUMENT for
                // instead of applying the kernel nine times itself.
                let frozen_fock_term = frozen_fock.trace_against(
                    alpha,
                    beta,
                    &[&field_legs[gamma].density],
                    &[&pair_local_kernel[gamma]],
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
    // ---- the Cotton-Mouton hypermagnetizability step 3: the FOURTH order, in the structure of theory §6.1 ----
    //
    //   E^{(BBFF)} = [first-order-only rows, every P^{(2)} its _UU block]
    //              + ρ^{(BB)}(x^{(FF)}) + ρ^{(B_αF_γ)}(x^{(B_βF_δ)}) + ρ^{(B_αF_δ)}(x^{(B_βF_γ)})
    //
    // and `η = −E^{(BBFF)}`. Every row is kept as its OWN tensor so the oracle
    // comparison names the row that is wrong. The three `ρ` are §6.3's pairing
    // functional written out for legs that carry a METRIC (`S^{(B)} = iΣ`),
    // which `response::assembly_2np2::pairing_term` cannot do: it drops every
    // term with an explicit `S^{(…)}` because for four field legs they vanish.
    // Each `i` is tracked and divided out below; every term pairs an EVEN
    // number of them, so every contribution is real and the sign of each is
    // the product of its `i`s, written where it arises.
    //
    // First the one kernel image that needs the mutable potential AND the
    // magnetic sector: `K_pl[A_β ∘ θ_α]`, the pair-local half of
    // `F^{(B_α)}_P[P^{B_β}]` (one `B`-derivative turns the imaginary leg into
    // the real symmetric density `A ∘ θ`, §33.1). Not symmetric in `(α, β)`.
    let mut k_pl_phased: [[Matrix; 3]; 3] = arr();
    for a in 0..3 {
        for b in 0..3 {
            let mut phased = zero_ao();
            for r in 0..n_ao {
                for c in 0..n_ao {
                    phased[(r, c)] = magnetic_legs[b].density[(r, c)] * operators.theta[a][(r, c)];
                }
            }
            k_pl_phased[a][b] = cpscf_analytic_kernel_apply_sectors(
                &generated.electronic_state,
                &mut generated.scc_potential,
                options,
                &phased,
                KernelSectors::PairLocalOnly,
            )?;
        }
    }
    let potential = &generated.scc_potential;

    // `P^{(B_αB_β)}_UU` (§33.3.6): the scoping result removes the `U^{(BB)}`
    // SOLVE, not these rows. With `U^B = iŨ^B`, `U^a f U^{b†} = Ũ^a f Ũ^{bᵀ}`
    // — real, as a second-order density of two imaginary legs must be.
    let mut p_bb: [[Matrix; 3]; 3] = arr();
    for a in 0..3 {
        for b in 0..3 {
            let ua = &magnetic_legs[a].amplitude;
            let ub = &magnetic_legs[b].amplitude;
            p_bb[a][b] = to_ao(&propagator, &density_uu_core(ua, ub, &occupations)?)?;
        }
    }
    // `ε̃^B_o = [G̃ + εŨ − Ũᵀε]_oo`, the magnetic first-order multiplier with
    // its `i` divided out — the same expression `mixed_pair` forms for the
    // right-hand side of the mixed pair, so the two cannot drift.
    let occupied = propagator.occupied_indices();
    let norb = propagator.num_orbitals();
    let eps = &propagator.orbital_energies;
    let eps_tilde_b: [Matrix; 3] = std::array::from_fn(|axis| {
        let g = &magnetic_legs[axis].total_fock_mo;
        let u = &magnetic_legs[axis].amplitude;
        let mut out = Matrix::zeros(norb, norb);
        for &i in &occupied {
            for &j in &occupied {
                out[(i, j)] = g[(i, j)] - u[(j, i)] * eps[j] + eps[i] * u[(i, j)];
            }
        }
        out
    });

    // The exchange slot map at a chosen density, for the metric-slot terms.
    // `None` means the model carries no unified exchange and those terms are
    // zero, exactly as `MagneticOperators` treats it.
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
                "the Cotton-Mouton hypermagnetizability: the exchange slot derivative {label} has an IMAGINARY channel of \
                 {leak:e} against a real channel of {:e}; the table says this block is real, \
                 so a metric slot is not the one the derivation assumes",
                block.re.max_abs()
            )));
        }
        Ok(block.re)
    };
    // `Re DF_x(S)[iΣ_α][iA_β]`: the exchange half of `F^{(B_α)}_P[P^{B_β}]`,
    // real because two imaginary factors meet. All nine, once.
    let mut exchange_bp: [[Option<Matrix>; 3]; 3] =
        std::array::from_fn(|_| std::array::from_fn(|_| None));
    if let Some(inputs) = exchange_inputs.as_ref() {
        for a in 0..3 {
            for b in 0..3 {
                let mut imaginary_density = ComplexMatrix::zeros(n_ao, n_ao);
                imaginary_density.im = magnetic_legs[b].density.clone();
                let slots = ExchangeSlots {
                    density: &imaginary_density,
                    inputs: inputs.clone(),
                    ao_shell: &potential.ao_shell,
                };
                let block = slots.fock_derivative(&metric, &imaginary_sigma[a])?;
                exchange_bp[a][b] = Some(real_part(block, "DF_x(S)[iSigma][iA]")?);
            }
        }
    }
    // `F^{(B_α)}_P[P^{B_β}]` as one real symmetric AO matrix.
    let f_bp = |a: usize, b: usize| -> Result<Matrix> {
        let mut out = k_pl_phased[a][b].clone();
        if let Some(x) = exchange_bp[a][b].as_ref() {
            out.add_assign(x)?;
        }
        Ok(out)
    };
    let f_bp_ab: [[Matrix; 3]; 3] = {
        let mut out = arr();
        for a in 0..3 {
            for b in 0..3 {
                out[a][b] = f_bp(a, b)?;
            }
        }
        out
    };
    let mul = |a: &Matrix, b: &Matrix| -> Result<Matrix> { a.mul(b) };

    // ρ^{(B_αF_γ)}(x^{(B_βF_δ)}) — §6.3 with c = B_a (imaginary, `S^{(c)} = iΣ_a`),
    // d = F_g (real), and the variation the MIXED pair `(b, d')`, itself
    // imaginary: `δU = iŨ^δ`, `δΛ = i f ε̃^δ_o`. Written as a closure of the
    // four indices so the pairing identity `ρ^{(cd)}(x^{(ab)}) = ρ^{(ab)}(x^{(cd)})`
    // can be MEASURED by calling it with the roles swapped.
    let rho_mixed = |a: usize, g: usize, b: usize, d: usize| -> Result<f64> {
        let ud = &amplitude_rows[b][d];
        let edt = &multiplier_rows[b][d];
        let ua = &magnetic_legs[a].amplitude;
        let ga = &magnetic_legs[a].total_fock_mo;
        let ea = &eps_tilde_b[a];
        let uf = &field_legs[g].rotation;
        let ff = &field_legs[g].fock_mo;
        let ef = &field_legs[g].multiplier_mo;
        let f = &occupations;
        let mut value = 0.0;
        // Tr(F^{(cd)}_frozen P^δ) + ⟨P^δ, F^{(c)}_P[P^d]⟩: both operators are
        // `i` times `frozen_and_first_order`'s two halves, `P^δ = iA^δ`.
        value -= trace_product(&mixed_frozen_rows[a][g], &a_delta[b][d]);
        // ⟨P^δ, F^{(d)}_P[P^c]⟩: F^{(F)}_P = 0.
        // Tr(𝐅^c P^{(dδ)}_UU): 𝐅^{B_a} = iG̃_a, P^{(F_g δ)}_UU = i(Ũ^δ f U^{Fᵀ} − U^F f Ũ^{δᵀ}).
        {
            let mut core = mul(&scale_columns(ud, f), &uf.transpose())?;
            core.add_scaled_assign(&mul(&scale_columns(uf, f), &ud.transpose())?, -1.0)?;
            value -= trace_ab(ga, &core, CM2)?;
        }
        // Tr(𝐅^d P^{(cδ)}_UU): 𝐅^{F_g} real, P^{(B_a δ)}_UU = Ũ_a f Ũ^{δᵀ} + Ũ^δ f Ũ_aᵀ (i·(−i) = 1).
        value += trace_ab(ff, &density_uu_core(ua, ud, f)?, CM2)?;
        // ⟨K[P^δ], P^{(cd)}_UU⟩ = ⟨iK_anti[A^δ], iA_UU⟩.
        value -= trace_product(&k_anti_delta[b][d], &a_uu[a][g]);
        // ⟨P^δ, g[P^c, P^d]⟩ = ⟨iA^δ, g[iA_a, P^{F_g}]⟩: pair-local zero by
        // parity, and the exchange charge chain `i·(dK_anti/dq·q[P^F])[A_a]`;
        // two `i`s.
        value -= trace_product(&a_delta[b][d], &lambda_f[a][g]);
        // −Tr(S^{(cd)} W^δ): S^{(BF)} = 0.
        // −Tr(S^{(c)} W^{(dδ)}_UU): S^{(B_a)} = iΣ_a and W^{(F_g δ)}_UU = i·W̃ with
        //   W̃ = −U^F fε Ũ^{δᵀ} + Ũ^δ fε U^{Fᵀ} + U^F f ε̃^δ + f ε̃^δ U^{Fᵀ} + Ũ^δ f ε^F_o − f ε^F_o Ũ^{δᵀ}
        // (each term's sign is the sign of its own `i`: `(iŨ)† = −iŨᵀ`).
        {
            let mut core = mul(&scale_columns(uf, &f_eps), &ud.transpose())?.scaled(-1.0);
            core.add_assign(&mul(&scale_columns(ud, &f_eps), &uf.transpose())?)?;
            core.add_assign(&mul(&scale_columns(uf, f), edt)?)?;
            core.add_assign(&mul(&scale_rows(edt, f), &uf.transpose())?)?;
            core.add_assign(&mul(&scale_columns(ud, f), ef)?)?;
            core.add_scaled_assign(&mul(&scale_rows(ef, f), &ud.transpose())?, -1.0)?;
            value += trace_product(&operators.sigma[a], &to_ao(&propagator, &core)?);
        }
        // −Tr(S^{(d)} W^{(cδ)}_UU): S^{(F)} = 0.
        // −Tr(f ε^c_o (U^{d†}δU + δU†U^d)): iε̃_a · i(U^{Fᵀ}Ũ^δ − Ũ^{δᵀ}U^F), the
        // leading minus and the i·i cancel.
        {
            let mut core = mul(&uf.transpose(), ud)?;
            core.add_scaled_assign(&mul(&ud.transpose(), uf)?, -1.0)?;
            value += trace_ab(&scale_rows(ea, f), &core, CM2)?;
        }
        // −Tr(f ε^d_o (U^{c†}δU + δU†U^c)): (−iŨ_aᵀ)(iŨ^δ) = Ũ_aᵀŨ^δ, real.
        {
            let mut core = mul(&ua.transpose(), ud)?;
            core.add_assign(&mul(&ud.transpose(), ua)?)?;
            value -= trace_ab(&scale_rows(ef, f), &core, CM2)?;
        }
        // −Tr(δΛ (U^{c†}U^d + U^{d†}U^c)): i f ε̃^δ · i(U^{Fᵀ}Ũ_a − Ũ_aᵀU^F).
        {
            let mut core = mul(&uf.transpose(), ua)?;
            core.add_scaled_assign(&mul(&ua.transpose(), uf)?, -1.0)?;
            value += trace_ab(&scale_rows(edt, f), &core, CM2)?;
        }
        Ok(value)
    };

    // The two exchange charge-slot chains the field-side rows need, once
    // each. `msc[α][d][c]` = `∂_q(Im DF_x(S)[iΣ_α]|_{P^{F_d}})·q[P^{F_c}]`, the
    // exchange half of `g^{(B_α)}[iA, P^F, P^F]` (density slot `d`, charge
    // slot `c`); `fec[a][b][d]` = the charge slot of `F^{(BB)}_P[P^{F_d}]`.
    let mut msc: [[[Matrix; 3]; 3]; 3] = std::array::from_fn(|_| arr());
    let mut fec: [[[Matrix; 3]; 3]; 3] = std::array::from_fn(|_| arr());
    for a in 0..3 {
        for d in 0..3 {
            for c in 0..3 {
                let (chain, nl) = metric_slot_charge_chain(
                    potential,
                    &operators.shell_charges,
                    &field_legs[d].density,
                    &operators.sigma[a],
                    &dq_f[c],
                )?;
                lambda_chain_nonlinearity = lambda_chain_nonlinearity.max(nl);
                msc[a][d][c] = chain;
            }
        }
        for b in 0..3 {
            for d in 0..3 {
                let (chain, nl) = frozen_exchange_charge_chain(
                    potential,
                    &operators.shell_charges,
                    &density,
                    &operators.sigma[a],
                    &operators.sigma[b],
                    &operators.second_overlap[a][b],
                    &dq_f[d],
                )?;
                lambda_chain_nonlinearity = lambda_chain_nonlinearity.max(nl);
                fec[a][b][d] = chain;
            }
        }
    }

    let mut groups = FourthOrderGroups::default();
    let mut pairing_identity_gap = 0.0_f64;
    let mut pairing_identity_scale = 0.0_f64;
    let mut lambda_chain_symmetry_gap = 0.0_f64;
    let mut lambda_chain_symmetry_scale = 0.0_f64;
    for alpha in 0..3 {
        for beta in 0..3 {
            let mut theta_ab = zero_ao();
            let mut p_theta_ab = zero_ao();
            for r in 0..n_ao {
                for c in 0..n_ao {
                    let phase = operators.theta[alpha][(r, c)] * operators.theta[beta][(r, c)];
                    theta_ab[(r, c)] = phase;
                    p_theta_ab[(r, c)] = density[(r, c)] * phase;
                }
            }
            let phased_leg = |b_leg: usize, theta_axis: usize| -> Matrix {
                let mut out = zero_ao();
                for r in 0..n_ao {
                    for c in 0..n_ao {
                        out[(r, c)] = magnetic_legs[b_leg].density[(r, c)]
                            * operators.theta[theta_axis][(r, c)];
                    }
                }
                out
            };
            let a_beta_theta_alpha = phased_leg(beta, alpha);
            let a_alpha_theta_beta = phased_leg(alpha, beta);
            let (ua, ub) = (
                &magnetic_legs[alpha].amplitude,
                &magnetic_legs[beta].amplitude,
            );
            let (ga, gb) = (
                &magnetic_legs[alpha].total_fock_mo,
                &magnetic_legs[beta].total_fock_mo,
            );
            let (ea, eb) = (&eps_tilde_b[alpha], &eps_tilde_b[beta]);
            let f = &occupations;
            for gamma in 0..3 {
                for delta in 0..3 {
                    let pg = &field_legs[gamma].density;
                    let pd = &field_legs[delta].density;

                    // ---- first-order-only rows (§6.2), _UU blocks throughout ----

                    // |Λ|=3: `F^{(BBF_γ)}_frozen = −(θ_αθ_β) ∘ h^{(γ)}` against
                    // the other field leg, and γ↔δ.
                    let mut l3 = 0.0;
                    for (h_axis, other) in [(gamma, delta), (delta, gamma)] {
                        let mut op = zero_ao();
                        for r in 0..n_ao {
                            for c in 0..n_ao {
                                op[(r, c)] = theta_ab[(r, c)] * field_operators[h_axis][(r, c)];
                            }
                        }
                        l3 -= trace_product(&op, &field_legs[other].density);
                    }
                    groups.lambda3[alpha][beta][gamma][delta] = l3;

                    // |Λ|=2: `Tr(F^{(BB)}_frozen P^{(FF)}_UU)`.
                    groups.bb_frozen_ff[alpha][beta][gamma][delta] = frozen_fock.trace_against(
                        alpha,
                        beta,
                        &[&p_ff_uu[gamma][delta]],
                        &[&k_pl_ff_uu[gamma][delta]],
                    )?;

                    // |Λ|=2: `⟨P^{F_γ}, F^{(BB)}_P[P^{F_δ}]⟩`, the second
                    // `P`-derivative of the frozen magnetic energy. Its
                    // pair-local pieces use `g_pl` (the exchange sees `B`
                    // through the metric, not the phase); its exchange pieces
                    // are the slot map AT `P^{F_δ}` (density slot) and the
                    // charge chain of the frozen second-order exchange Fock
                    // along `q[P^{F_δ}]` (charge slot), both against `P^{F_γ}`.
                    let mut ffbb = 0.0;
                    {
                        let mut op = zero_ao();
                        for r in 0..n_ao {
                            for c in 0..n_ao {
                                op[(r, c)] = theta_ab[(r, c)] * pair_local_kernel[delta][(r, c)];
                            }
                        }
                        ffbb -= trace_product(pg, &op);
                        let mut pd_phased = zero_ao();
                        for r in 0..n_ao {
                            for c in 0..n_ao {
                                pd_phased[(r, c)] = pd[(r, c)] * theta_ab[(r, c)];
                            }
                        }
                        ffbb -= trace_product(&pair_local_kernel[gamma], &pd_phased);
                        ffbb -= trace_product(&g_pl_ff[gamma][delta], &p_theta_ab);
                    }
                    // Both charge-slot placements: the second P-derivative of
                    // `E^{(BB)}|_P` along `(P^γ, P^δ)` puts the charge on either
                    // leg — `⟨P^γ, ∂_q F^{(BB)}·q[P^δ]⟩ + ⟨P^δ, ∂_q F^{(BB)}·q[P^γ]⟩`
                    // — and the row is γ↔δ symmetric only with both.
                    ffbb += trace_product(pg, &fec[alpha][beta][delta])
                        + trace_product(pd, &fec[alpha][beta][gamma]);
                    if let Some(inputs) = exchange_inputs.as_ref() {
                        let field_density = ComplexMatrix::from_real(pd.clone());
                        let slots = ExchangeSlots {
                            density: &field_density,
                            inputs: inputs.clone(),
                            ao_shell: &potential.ao_shell,
                        };
                        let mixed = real_part(
                            slots
                                .fock_derivative(&imaginary_sigma[alpha], &imaginary_sigma[beta])?,
                            "2B(Sa,Sb)[P^F]",
                        )?;
                        let mut second = ComplexMatrix::zeros(n_ao, n_ao);
                        second.re = operators.second_overlap[alpha][beta].clone();
                        let pulay =
                            real_part(slots.fock_derivative(&metric, &second)?, "2B(S,Sab)[P^F]")?;
                        ffbb += trace_product(pg, &mixed) + trace_product(pg, &pulay);
                    }
                    groups.ff_bb_p[alpha][beta][gamma][delta] = ffbb;

                    // |Λ|=2 + |Λ|=1: `Tr(F^{(BF)}_frozen P^{(BF)}_UU)` and
                    // `⟨P^{(BF)}_UU, F^{(B)}_P[P^F]⟩` over the four assignments,
                    // their operators summed into `frozen_and_first_order`.
                    let mut mixed = 0.0;
                    for (b1, f1, b2, f2) in [
                        (alpha, gamma, beta, delta),
                        (alpha, delta, beta, gamma),
                        (beta, gamma, alpha, delta),
                        (beta, delta, alpha, gamma),
                    ] {
                        mixed -= trace_product(&mixed_frozen_rows[b1][f1], &a_uu[b2][f2]);
                    }
                    groups.mixed_pairs[alpha][beta][gamma][delta] = mixed;

                    // |Λ|=1: `g^{(B_α)}[P^{B_β}, P^F, P^F]` and α↔β. Pair-local
                    // through the PHASE (`g_pl` against `A ∘ θ`); exchange
                    // through the METRIC SLOT — `⟨iA_β, i·∂_q(Im DF_x(S)[iΣ_α]|_{P^{F_d}})·q[P^{F_c}]⟩`
                    // over the two assignments of the field legs, two `i`s.
                    groups.g_b[alpha][beta][gamma][delta] =
                        trace_product(&g_pl_ff[gamma][delta], &a_beta_theta_alpha)
                            + trace_product(&g_pl_ff[gamma][delta], &a_alpha_theta_beta)
                            - trace_product(
                                &magnetic_legs[beta].density,
                                &msc[alpha][delta][gamma],
                            )
                            - trace_product(
                                &magnetic_legs[beta].density,
                                &msc[alpha][gamma][delta],
                            )
                            - trace_product(
                                &magnetic_legs[alpha].density,
                                &msc[beta][delta][gamma],
                            )
                            - trace_product(
                                &magnetic_legs[alpha].density,
                                &msc[beta][gamma][delta],
                            );

                    // |Λ|=1: `⟨P^{(FF)}_UU, F^{(B_α)}_P[P^{B_β}]⟩` and α↔β.
                    groups.ff_b_p[alpha][beta][gamma][delta] =
                        trace_product(&p_ff_uu[gamma][delta], &f_bp_ab[alpha][beta])
                            + trace_product(&p_ff_uu[gamma][delta], &f_bp_ab[beta][alpha]);

                    // |Λ|=0: `⟨P^{(BB)}_UU, g[P^F, P^F]⟩` and `⟨P^{(BB)}_UU, K[P^{(FF)}_UU]⟩`.
                    groups.bb_g_ff[alpha][beta][gamma][delta] =
                        trace_product(&p_bb[alpha][beta], &g_ff[gamma][delta]);
                    groups.bb_k_ff[alpha][beta][gamma][delta] =
                        trace_product(&p_bb[alpha][beta], &k_full_ff_uu[gamma][delta]);

                    // |Λ|=0: `⟨P^{(BF)}_UU, K[P^{(BF)}_UU]⟩`, the two pairings;
                    // `K = iK_x^anti` on an imaginary density, two `i`s.
                    groups.bf_k_bf[alpha][beta][gamma][delta] =
                        -trace_product(&a_uu[alpha][gamma], &k_anti_uu[beta][delta])
                            - trace_product(&a_uu[alpha][delta], &k_anti_uu[beta][gamma]);

                    // |Λ|=0, the exchange CHARGE-CHAIN rows of §33.2, each a
                    // `g` with an imaginary leg — pair-local zero by parity,
                    // exchange through `λ(q)` only, and now analytic (see the
                    // chain block in the magnetic sector).
                    // `⟨P^{(BF)}_UU, g[iA^B, P^F]⟩` over the four assignments.
                    let mut chain_bf = 0.0;
                    for (b1, f1, b2, f2) in [
                        (alpha, gamma, beta, delta),
                        (alpha, delta, beta, gamma),
                        (beta, gamma, alpha, delta),
                        (beta, delta, alpha, gamma),
                    ] {
                        chain_bf -= trace_product(&a_uu[b2][f2], &lambda_f[b1][f1]);
                    }
                    groups.chain_bf_uu[alpha][beta][gamma][delta] = chain_bf;
                    // `⟨P^{(FF)}_UU, g[iA_α, iA_β]⟩` with the real `P^{(FF)}_UU` in
                    // the charge slot. The two orderings of (α, β) must agree —
                    // `dK_anti/dq` is self-adjoint if it is the derivative of a
                    // symmetric kernel — and are MEASURED against each other.
                    let ff_ab = -trace_product(
                        &magnetic_legs[alpha].density,
                        &lambda_uu[beta][gamma][delta],
                    );
                    let ff_ba = -trace_product(
                        &magnetic_legs[beta].density,
                        &lambda_uu[alpha][gamma][delta],
                    );
                    lambda_chain_symmetry_gap =
                        lambda_chain_symmetry_gap.max((ff_ab - ff_ba).abs());
                    lambda_chain_symmetry_scale = lambda_chain_symmetry_scale
                        .max(ff_ab.abs())
                        .max(ff_ba.abs());
                    groups.chain_ff_uu[alpha][beta][gamma][delta] = ff_ab;
                    // `h[iA, iA, P^F, P^F]`: the SECOND charge derivative of the
                    // exchange. Identically zero because the chain is affine in
                    // the charges — a fact the chain block MEASURES (t = 1 against
                    // t = 2) and refuses on if it fails, so this zero is certified
                    // rather than assumed.

                    // Constraint rows of §6.2 that survive: `−Tr(S^{(BB)} W^{(FF)}_UU)`
                    // (the only `S^{(ab)}` that is non-zero), and
                    // `−Σ_4 Tr(S^{(a)} W^{(bcd)}_ΛUU)` for `a = B_α` and `a = B_β`,
                    // the one row the first assembly had missed altogether.
                    groups.constraint[alpha][beta][gamma][delta] = -trace_product(
                        &w_ff_uu[gamma][delta],
                        &operators.second_overlap[alpha][beta],
                    );
                    // W^{(bcd)}_ΛUU = C Σ_{perm(b,c,d)} U^z f ε^y_o U^{x†} Cᵀ with
                    // (b,c,d) = (B, F_γ, F_δ). Exactly one factor of each term is
                    // magnetic and carries `i` (`(iŨ)† = −iŨᵀ`), `S^{(B)} = iΣ`.
                    {
                        let (ug, ud) = (&field_legs[gamma].rotation, &field_legs[delta].rotation);
                        let (eg, ed) = (
                            &field_legs[gamma].multiplier_mo,
                            &field_legs[delta].multiplier_mo,
                        );
                        let lambda_uu = |u_b: &Matrix, e_b: &Matrix| -> Result<Matrix> {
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
                            to_ao(&propagator, &core)
                        };
                        groups.lambda_uu_constraint[alpha][beta][gamma][delta] =
                            trace_product(&operators.sigma[alpha], &lambda_uu(ub, eb)?)
                                + trace_product(&operators.sigma[beta], &lambda_uu(ua, ea)?);
                    }

                    // ---- the three pairing terms (§6.3) ----

                    // ρ^{(B_αB_β)}(x^{(F_γF_δ)}): legs c = B_α, d = B_β (imaginary,
                    // `S^{(B)} = iΣ`), variation the REAL field pair.
                    let mut rho_bb = 0.0;
                    {
                        let du = &u_delta_ff[gamma][delta];
                        let ed = &eps_delta_ff[gamma][delta];
                        let p_delta = &p_delta_ff[gamma][delta];
                        // Tr(F^{(cd)}_frozen P^δ), the published argument completed with K_pl[P^δ].
                        rho_bb += frozen_fock.trace_against(
                            alpha,
                            beta,
                            &[p_delta],
                            &[&k_pl_delta_ff[gamma][delta]],
                        )?;
                        // ⟨P^δ, F^{(c)}_P[P^d]⟩ + ⟨P^δ, F^{(d)}_P[P^c]⟩, both real.
                        rho_bb += trace_product(p_delta, &f_bp_ab[alpha][beta])
                            + trace_product(p_delta, &f_bp_ab[beta][alpha]);
                        // Tr(𝐅^c P^{(dδ)}_UU) + Tr(𝐅^d P^{(cδ)}_UU): iG̃ against i(Ũ f δUᵀ − δU f Ũᵀ).
                        for (g_mo, u_b) in [(ga, ub), (gb, ua)] {
                            let mut core = mul(&scale_columns(u_b, f), &du.transpose())?;
                            core.add_scaled_assign(
                                &mul(&scale_columns(du, f), &u_b.transpose())?,
                                -1.0,
                            )?;
                            rho_bb -= trace_ab(g_mo, &core, CM2)?;
                        }
                        // ⟨K[P^δ], P^{(cd)}_UU⟩, both real.
                        rho_bb += trace_product(&k_full_delta_ff[gamma][delta], &p_bb[alpha][beta]);
                        // ⟨P^δ, g[iA_α, iA_β]⟩: pair-local zero by parity; the
                        // exchange charge chain with the REAL `P^δ` in the charge
                        // slot, `⟨iA_α, i·(dK_anti/dq·q[P^δ])[A_β]⟩`, two `i`s.
                        rho_bb -= trace_product(
                            &magnetic_legs[alpha].density,
                            &lambda_delta[beta][gamma][delta],
                        );
                        // −Tr(S^{(cd)} W^δ): S^{(BB)} real, W^δ real.
                        rho_bb -= trace_product(
                            &w_delta_ff[gamma][delta],
                            &operators.second_overlap[alpha][beta],
                        );
                        // −Tr(S^{(c)} W^{(dδ)}_UU) − Tr(S^{(d)} W^{(cδ)}_UU): iΣ against i·W̃ with
                        //   W̃ = Ũ fε δUᵀ − δU fε Ũᵀ + Ũ f ε^δ_o − f ε^δ_o Ũᵀ + δU f ε̃ + f ε̃ δUᵀ.
                        for (sigma_axis, u_b, e_b) in [(alpha, ub, eb), (beta, ua, ea)] {
                            let mut core = mul(&scale_columns(u_b, &f_eps), &du.transpose())?;
                            core.add_scaled_assign(
                                &mul(&scale_columns(du, &f_eps), &u_b.transpose())?,
                                -1.0,
                            )?;
                            core.add_assign(&mul(&scale_columns(u_b, f), ed)?)?;
                            core.add_scaled_assign(
                                &mul(&scale_rows(ed, f), &u_b.transpose())?,
                                -1.0,
                            )?;
                            core.add_assign(&mul(&scale_columns(du, f), e_b)?)?;
                            core.add_assign(&mul(&scale_rows(e_b, f), &du.transpose())?)?;
                            rho_bb += trace_product(
                                &operators.sigma[sigma_axis],
                                &to_ao(&propagator, &core)?,
                            );
                        }
                        // −Tr(f ε^c_o (U^{d†}δU + δU†U^d)) and c↔d: iε̃ · (−iŨᵀδU + iδUᵀŨ) = ε̃(ŨᵀδU − δUᵀŨ).
                        for (e_c, u_d) in [(ea, ub), (eb, ua)] {
                            let mut core = mul(&u_d.transpose(), du)?;
                            core.add_scaled_assign(&mul(&du.transpose(), u_d)?, -1.0)?;
                            rho_bb -= trace_ab(&scale_rows(e_c, f), &core, CM2)?;
                        }
                        // −Tr(δΛ (U^{c†}U^d + U^{d†}U^c)): (−iŨ_αᵀ)(iŨ_β) = Ũ_αᵀŨ_β.
                        {
                            let mut core = mul(&ua.transpose(), ub)?;
                            core.add_assign(&mul(&ub.transpose(), ua)?)?;
                            rho_bb -= trace_ab(&scale_rows(ed, f), &core, CM2)?;
                        }
                    }
                    groups.rho_bb_ff[alpha][beta][gamma][delta] = rho_bb;

                    // ρ^{(B_αF_γ)}(x^{(B_βF_δ)}) + ρ^{(B_αF_δ)}(x^{(B_βF_γ)}), and the
                    // pairing identity of §6.4 (ii) MEASURED on each.
                    let left_1 = rho_mixed(alpha, gamma, beta, delta)?;
                    let right_1 = rho_mixed(beta, delta, alpha, gamma)?;
                    let left_2 = rho_mixed(alpha, delta, beta, gamma)?;
                    let right_2 = rho_mixed(beta, gamma, alpha, delta)?;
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
    // The index symmetries of the assembled fourth derivative, MEASURED.
    // `E^{(B_αB_βF_γF_δ)}` is symmetric in α↔β and in γ↔δ as a derivative,
    // but several rows are NOT symmetric term by term — `ρ^{(BB)}(x^{(FF)})`
    // pairs `Ũ_β` with `ε̃_α`, the `Λ`-`UU` constraint row picks one magnetic
    // leg per term, the charge-chain row puts one leg in the charge slot —
    // and only their SUM is. So this is a check on the hand-derived signs of
    // exactly those rows, and it is the one identity available for
    // `ρ^{(BB)}(x^{(FF)})`, whose pairing partner `x^{(BB)}` is never solved.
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
        "MODEL [cm-1] the mixed pair U^(BF) is the ANTI-HERMITIAN-sector second order of \
         theory 33.3: its normalization fixes the ANTISYMMETRIC part of the occupied block \
         (33.4), not the symmetric part a same-sector pair fixes, and the metric terms of the \
         right-hand side have no (a,b)-symmetric partner because S^(F) = 0. {}",
        model.declaration()
    ));

    Ok(MixedPairReport {
        density: rows,
        amplitude: amplitude_rows,
        multiplier: multiplier_rows,
        multiplier_antisymmetry,
        multiplier_form_gap,
        energy_weighted_antisymmetry,
        energy_weighted_gap,
        normalization_antisymmetry,
        density_antisymmetry,
        third_derivative: third,
        third_derivative_symmetry: third_symmetry,
        third_derivative_scale: third_scale,
        frozen_fock_exchange_homogeneity: frozen_fock.exchange_homogeneity_residual,
        fourth_order: groups,
        pairing_asymmetry,
        field_energy_weighted_gap,
        lambda_chain_nonlinearity,
        lambda_chain_symmetry,
        fourth_order_symmetry_ab,
        fourth_order_symmetry_gd,
        mixed_frozen: mixed_frozen_rows,
        energy_weighted: energy_weighted_rows,
        field_density: std::array::from_fn(|gamma| field_legs[gamma].density.clone()),
        field_second_density: p_ff,
        converged,
        max_residual,
        max_iterations,
        warnings,
    })
}

/// The Cotton–Mouton hypermagnetizability `η(B,B,F,F)` of a converged
/// closed-shell reference (design §13, theory §33) — the Cotton-Mouton hypermagnetizability, landed.
///
/// `η = −E^{(BBFF)}`, the fourth derivative assembled row by row on
/// [`MixedPairReport::fourth_order`] in the structure of theory §6.1 (see the
/// module docs), with `Δη` formed from it. `model` selects the London-phase
/// Hamiltonian, exactly as for `magnetizability`: the observable is a
/// derivative of the same energy the finite-`B` SCF converges in, which is
/// what lets its oracle be a field difference of that `χ`.
///
/// # The open shell (open-shell Cotton-Mouton, landed)
///
/// A collinear open-shell reference is assembled PER SPIN CHANNEL by
/// [`crate::magnetic::cotton_mouton_uhf::mixed_magnetic_field_pairs_unrestricted`]
/// (theory §33.5) and returns the same object with the same measured
/// identities; the choice is made on the state's reference, not on a flag.
///
/// # Errors
///
/// A periodic cell is refused by the field second order (the
/// position-operator field response has no periodic form here) and a smeared
/// reference by the response sector; every solver failure is passed through.
/// A model whose exchange charge chain is not affine in the shell charges is
/// refused by name rather than assembled with a wrong chain.
pub fn cotton_mouton_hypermagnetizability(
    generated: &mut GeneratedScfState,
    options: &GeneratedScfOptions,
    model: MagneticModel,
    config: &ResponseSolverConfig,
) -> Result<CottonMouton> {
    let (
        energy_side,
        pairing_asymmetry,
        index_symmetry_magnetic,
        index_symmetry_field,
        charge_chain_nonlinearity,
        converged,
        max_residual,
        warnings,
    ) = if generated.unrestricted_scf.is_some() {
        let report = crate::magnetic::cotton_mouton_uhf::mixed_magnetic_field_pairs_unrestricted(
            generated, options, model, config,
        )?;
        (
            report.fourth_order.energy_fourth_derivative(),
            report.pairing_asymmetry,
            report.fourth_order_symmetry_ab,
            report.fourth_order_symmetry_gd,
            report.lambda_chain_nonlinearity,
            report.converged,
            report.max_residual,
            report.warnings,
        )
    } else {
        let report = mixed_magnetic_field_pairs(generated, options, model, config)?;
        (
            report.fourth_order.energy_fourth_derivative(),
            report.pairing_asymmetry,
            report.fourth_order_symmetry_ab,
            report.fourth_order_symmetry_gd,
            report.lambda_chain_nonlinearity,
            report.converged,
            report.max_residual,
            report.warnings,
        )
    };
    let mut eta = [[[[0.0_f64; 3]; 3]; 3]; 3];
    for a in 0..3 {
        for b in 0..3 {
            for g in 0..3 {
                for d in 0..3 {
                    eta[a][b][g][d] = -energy_side[a][b][g][d];
                }
            }
        }
    }
    let anisotropy = CottonMouton::anisotropy_of(&eta);
    Ok(CottonMouton {
        eta,
        anisotropy,
        pairing_asymmetry,
        index_symmetry_magnetic,
        index_symmetry_field,
        charge_chain_nonlinearity,
        converged,
        max_residual,
        warnings,
    })
}

// ---------------------------------------------------------------------------
// The SCALAR: the molar Cotton–Mouton constant
// ---------------------------------------------------------------------------

/// The Bohr radius in centimetres (CODATA 2022).
const BOHR_CM: f64 = 0.529_177_210_544e-8;
/// One internal Gaussian magnetic-field unit in gauss. London/Zeeman
/// operators carry 1/c, so B_internal = c * B_Hartree. The response eta is
/// differentiated with respect to B_internal twice; using the Hartree
/// field unit here would make the reported molar constant too small by c^2.
const B_AU_GAUSS: f64 = super::field::TESLA_PER_ATOMIC_UNIT * 1.0e4;
/// One internal unit of eta in cm^3 G^-2: a0^3 / B_internal_unit^2.
/// Conventional Hartree-field eta is c^2 times this crate's eta.
pub const ETA_AU_TO_CM3_PER_GAUSS2: f64 = BOHR_CM * BOHR_CM * BOHR_CM / (B_AU_GAUSS * B_AU_GAUSS);
/// The Avogadro constant (exact, SI 2019).
pub const AVOGADRO_PER_MOL: f64 = 6.022_140_76e23;
/// `2π N_A / 27` — the Buckingham–Pople prefactor of the molar constant.
pub const MOLAR_COTTON_MOUTON_PREFACTOR: f64 = 2.0 * std::f64::consts::PI * AVOGADRO_PER_MOL / 27.0;

/// The molar Cotton–Mouton constant and the two anisotropies it is built
/// from, at one temperature.
///
/// # Definition (Buckingham & Pople 1956; Rizzo & Coriani 2005)
///
/// ```text
///   _mC(T) = (2π N_A / 27) [ Δη + (2 / (15 kT)) Δ(αχ) ]
///   Δη     = (1/15) Σ_ab (3 η_abab − η_aabb)
///   Δ(αχ)  = ½ Σ_ab (3 α_ab χ_ab − α_aa χ_bb)
/// ```
///
/// The bracket is the orientational Boltzmann average of the field-induced
/// polarizability anisotropy, derived here rather than quoted: with `B`
/// along the laboratory `z`, a molecule at orientation `Ω` has the energy
/// `−½ B² χ_zz(Ω)` and the effective polarizability
/// `α_ij(Ω) + ½ B² η_zzij(Ω)`, so to first order in the Boltzmann weight
///
/// ```text
///   ⟨α_zz − α_xx⟩_B = ½ B² [ ⟨η_zzzz − η_zzxx⟩ + (1/kT) ⟨(α_zz − α_xx) χ_zz⟩ ]
///                   = ½ B² [ Δη + (2/(15 kT)) Δ(αχ) ],
/// ```
///
/// the two isotropic averages being `(1/15)Σ(3η_abab − η_aabb)` and
/// `(1/15)Σ(3α_abχ_ab − α_aaχ_bb) = (2/15)Δ(αχ)` — both MEASURED against
/// an exact `SO(3)` quadrature in this module's tests, so the contraction
/// formulas are checked, not transcribed. For a dilute gas
/// `Δn = 2πN ⟨Δα⟩_B` and Buckingham–Pople's
/// `_mC = 2n V_m Δn / (3 (n²+2)² B²)` gives the prefactor above, and the same
/// chain reproduces the published single-atom gas constant
/// `k_CM = 6.18381e-14 / T` (T⁻² atm⁻¹ per conventional Hartree-field
/// unit of `Δη`) after converting the internal Gaussian-field response.
///
/// The first term is temperature independent (the hypermagnetizability of
/// the electrons), the second is the Langevin (orientational) term and is
/// zero for an atom; on a molecule it dominates by orders of magnitude at
/// room temperature.
#[derive(Clone, Debug, PartialEq)]
pub struct CottonMoutonConstant {
    /// The temperature the Langevin term was evaluated at (K).
    pub temperature_kelvin: f64,
    /// `kT` in Hartree.
    pub kt: f64,
    /// `Δη`, atomic units.
    pub delta_eta: f64,
    /// `Δ(αχ) = ½ Σ_ab (3 α_ab χ_ab − α_aa χ_bb)`, atomic units.
    pub delta_alpha_chi: f64,
    /// `(2/(15 kT)) Δ(αχ)`, atomic units of `η`.
    pub langevin: f64,
    /// `Δη + langevin`, atomic units of `η`: the bracket the constant is
    /// proportional to.
    pub bracket: f64,
    /// `_mC` in `cm³ G⁻² mol⁻¹`.
    pub molar_constant_cgs: f64,
    /// The static polarizability the Langevin term used (a.u.).
    pub polarizability: [[f64; 3]; 3],
    /// The magnetizability the Langevin term used (a.u.).
    pub magnetizability: [[f64; 3]; 3],
    /// The hypermagnetizability the temperature-independent term used.
    pub hypermagnetizability: CottonMouton,
    /// Every response solve behind the three tensors converged.
    pub converged: bool,
    /// Largest relative response residual used for this observable.
    pub max_residual: f64,
    /// Model statements and solver lines, verbatim.
    pub warnings: Vec<String>,
}

/// `Δ(αχ) = ½ Σ_ab (3 α_ab χ_ab − α_aa χ_bb)`.
pub fn delta_alpha_chi_of(alpha: &[[f64; 3]; 3], chi: &[[f64; 3]; 3]) -> f64 {
    let mut sum = 0.0;
    for a in 0..3 {
        for b in 0..3 {
            sum += 3.0 * alpha[a][b] * chi[a][b] - alpha[a][a] * chi[b][b];
        }
    }
    0.5 * sum
}

/// The Cotton–Mouton constant of a converged closed-shell reference at
/// `temperature_kelvin` (see [`CottonMoutonConstant`] for the definition).
///
/// Three response calculations on ONE state: the hypermagnetizability
/// (`cotton_mouton_hypermagnetizability`), the static polarizability and the
/// magnetizability under the same `model`.
///
/// # Errors
/// A non-positive or non-finite temperature ([`GxtbError::InvalidInput`]),
/// and everything the three observables refuse (a collinear open shell runs
/// the per-channel assembly of open-shell Cotton-Mouton for `η` and the per-spin routes
/// for `α` and `χ`).
pub fn cotton_mouton_constant(
    generated: &mut GeneratedScfState,
    options: &GeneratedScfOptions,
    model: MagneticModel,
    config: &ResponseSolverConfig,
    temperature_kelvin: f64,
) -> Result<CottonMoutonConstant> {
    if !(temperature_kelvin.is_finite() && temperature_kelvin > 0.0) {
        return Err(GxtbError::InvalidInput(format!(
            "the Cotton-Mouton constant needs a finite, positive temperature for its Langevin \
             term, got {temperature_kelvin} K"
        )));
    }
    let hypermagnetizability =
        cotton_mouton_hypermagnetizability(generated, options, model, config)?;
    let (polarizability, _) =
        static_polarizability_and_response_with_config(generated, options, config)?;
    let magnetizability = crate::magnetic::susceptibility::magnetizability_with_config(
        generated,
        options,
        model,
        crate::magnetic::susceptibility::ExchangeAntisym::TracePairing,
        config,
    )?;
    Ok(cotton_mouton_constant_from_responses(
        model,
        temperature_kelvin,
        hypermagnetizability,
        &polarizability,
        &magnetizability,
    ))
}

fn cotton_mouton_constant_from_responses(
    model: MagneticModel,
    temperature_kelvin: f64,
    hypermagnetizability: CottonMouton,
    polarizability: &Polarizability,
    magnetizability: &Magnetizability,
) -> CottonMoutonConstant {
    let kt = temperature_kelvin * crate::scf::KT_PER_KELVIN;
    let delta_eta = hypermagnetizability.anisotropy;
    let delta_alpha_chi = delta_alpha_chi_of(&polarizability.tensor, &magnetizability.chi);
    let langevin = 2.0 * delta_alpha_chi / (15.0 * kt);
    let bracket = delta_eta + langevin;
    let molar_constant_cgs = MOLAR_COTTON_MOUTON_PREFACTOR * bracket * ETA_AU_TO_CM3_PER_GAUSS2;
    let mut warnings = vec![format!(
        "MODEL [cotton-mouton] molar constant _mC = (2 pi N_A / 27)[Delta eta + (2/(15 kT)) \
         Delta(alpha chi)] (Buckingham-Pople), Delta(alpha chi) = 1/2 sum_ab (3 alpha_ab \
         chi_ab - alpha_aa chi_bb): the orientational Boltzmann average of the field-induced \
         polarizability anisotropy, its two isotropic contractions gated against an exact \
         SO(3) quadrature. Temperature-independent term {delta_eta:+.6e}, Langevin term \
         {langevin:+.6e} a.u. at {temperature_kelvin} K; 1 a.u. of eta = a0^3/B_au^2 = \
         {ETA_AU_TO_CM3_PER_GAUSS2:.6e} cm^3 G^-2. alpha, chi and eta are this crate's own \
         under {} [experimental]",
        model.declaration()
    )];
    let converged =
        hypermagnetizability.converged && magnetizability.converged && polarizability.converged;
    let max_residual = hypermagnetizability
        .max_residual
        .max(polarizability.max_cg_residual)
        .max(magnetizability.max_residual);
    for line in hypermagnetizability
        .warnings
        .iter()
        .chain(magnetizability.warnings.iter())
        .chain(polarizability.warnings.iter())
    {
        if !warnings.contains(line) {
            warnings.push(line.clone());
        }
    }
    CottonMoutonConstant {
        temperature_kelvin,
        kt,
        delta_eta,
        delta_alpha_chi,
        langevin,
        bracket,
        molar_constant_cgs,
        polarizability: polarizability.tensor,
        magnetizability: magnetizability.chi,
        hypermagnetizability,
        converged,
        max_residual,
        warnings,
    }
}

/// An `SO(3)` product quadrature — `(rotation, weight)` with the weights
/// summing to one — that is EXACT for every polynomial of degree at most
/// four in the entries of the rotation matrix, i.e. for the isotropic
/// average of any product of at most four Cartesian vector indices.
///
/// Euler angles `R = R_z(α) R_y(β) R_z(γ)` with the Haar measure
/// `sinβ dα dβ dγ / 8π²`: eight equispaced points in `α` and in `γ`
/// (exact for trigonometric polynomials up to degree seven) and four
/// Gauss–Legendre nodes in `cosβ`. After the exact `α`, `γ` averages only
/// even powers of `sinβ` survive (every entry that carries one power of
/// `sinβ` also carries one `α`- or `γ`-phase, and an odd count of those
/// averages to zero), so the remaining integrand is a polynomial of degree
/// at most four in `cosβ`, which four Gauss–Legendre nodes integrate
/// exactly.
pub fn so3_product_quadrature() -> Vec<([[f64; 3]; 3], f64)> {
    const N_PHASE: usize = 8;
    const GL_NODES: [f64; 4] = [
        -0.861_136_311_594_052_6,
        -0.339_981_043_584_856_3,
        0.339_981_043_584_856_3,
        0.861_136_311_594_052_6,
    ];
    const GL_WEIGHTS: [f64; 4] = [
        0.347_854_845_137_453_9,
        0.652_145_154_862_546_1,
        0.652_145_154_862_546_1,
        0.347_854_845_137_453_9,
    ];
    let rz = |angle: f64| -> [[f64; 3]; 3] {
        let (s, c) = angle.sin_cos();
        [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]
    };
    let ry = |cos: f64| -> [[f64; 3]; 3] {
        let sin = (1.0 - cos * cos).max(0.0).sqrt();
        [[cos, 0.0, sin], [0.0, 1.0, 0.0], [-sin, 0.0, cos]]
    };
    let product = |a: [[f64; 3]; 3], b: [[f64; 3]; 3]| -> [[f64; 3]; 3] {
        let mut out = [[0.0f64; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                for k in 0..3 {
                    out[i][j] += a[i][k] * b[k][j];
                }
            }
        }
        out
    };
    let mut out = Vec::with_capacity(N_PHASE * N_PHASE * 4);
    let two_pi = 2.0 * std::f64::consts::PI;
    for i in 0..N_PHASE {
        let alpha = two_pi * i as f64 / N_PHASE as f64;
        for (node, weight) in GL_NODES.iter().zip(GL_WEIGHTS.iter()) {
            for k in 0..N_PHASE {
                let gamma = two_pi * k as f64 / N_PHASE as f64;
                let rotation = product(product(rz(alpha), ry(*node)), rz(gamma));
                out.push((rotation, 0.5 * weight / (N_PHASE * N_PHASE) as f64));
            }
        }
    }
    out
}

#[cfg(test)]
mod constant_tests {
    use super::*;

    /// A deterministic pseudo-random stream (no crate dependency).
    fn stream(seed: u64) -> impl FnMut() -> f64 {
        let mut x = seed;
        move || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x % 1_000_000) as f64 / 1_000_000.0 - 0.5
        }
    }

    fn rotate2(r: &[[f64; 3]; 3], t: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
        let mut out = [[0.0f64; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                for a in 0..3 {
                    for b in 0..3 {
                        out[i][j] += r[i][a] * r[j][b] * t[a][b];
                    }
                }
            }
        }
        out
    }

    fn rotate4(r: &[[f64; 3]; 3], t: &[[[[f64; 3]; 3]; 3]; 3]) -> [[[[f64; 3]; 3]; 3]; 3] {
        let mut out = [[[[0.0f64; 3]; 3]; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                for k in 0..3 {
                    for l in 0..3 {
                        let mut acc = 0.0;
                        for a in 0..3 {
                            for b in 0..3 {
                                for c in 0..3 {
                                    for d in 0..3 {
                                        acc +=
                                            r[i][a] * r[j][b] * r[k][c] * r[l][d] * t[a][b][c][d];
                                    }
                                }
                            }
                        }
                        out[i][j][k][l] = acc;
                    }
                }
            }
        }
        out
    }

    /// The quadrature is a partition of unity and its rotations are proper.
    #[test]
    fn the_so3_quadrature_is_a_partition_of_unity_of_proper_rotations() {
        let points = so3_product_quadrature();
        assert_eq!(points.len(), 256);
        let total: f64 = points.iter().map(|(_, w)| w).sum();
        assert!((total - 1.0).abs() < 1e-14, "{total}");
        for (r, _) in &points {
            for i in 0..3 {
                for j in 0..3 {
                    let dot: f64 = (0..3).map(|k| r[i][k] * r[j][k]).sum();
                    let expected = if i == j { 1.0 } else { 0.0 };
                    assert!((dot - expected).abs() < 1e-14);
                }
            }
        }
    }

    /// GATE: the two contractions the constant is built from ARE the
    /// laboratory-frame isotropic averages, on random tensors with the
    /// symmetries of `α`, `χ` and `η`.
    #[test]
    fn the_anisotropy_contractions_are_the_isotropic_averages() {
        let mut next = stream(0x9E37_79B9_7F4A_7C15);
        let mut alpha = [[0.0f64; 3]; 3];
        let mut chi = [[0.0f64; 3]; 3];
        let mut eta = [[[[0.0f64; 3]; 3]; 3]; 3];
        for a in 0..3 {
            for b in a..3 {
                let x = next();
                alpha[a][b] = x;
                alpha[b][a] = x;
                let y = next();
                chi[a][b] = y;
                chi[b][a] = y;
            }
        }
        // `η_abcd = η_bacd = η_abdc` (each pair is one second derivative);
        // no symmetry between the pairs.
        for a in 0..3 {
            for b in a..3 {
                for c in 0..3 {
                    for d in c..3 {
                        let x = next();
                        for (p, q) in [(a, b), (b, a)] {
                            for (r, s) in [(c, d), (d, c)] {
                                eta[p][q][r][s] = x;
                            }
                        }
                    }
                }
            }
        }
        let mut langevin_average = 0.0;
        let mut eta_average = 0.0;
        for (rotation, weight) in so3_product_quadrature() {
            let a = rotate2(&rotation, &alpha);
            let x = rotate2(&rotation, &chi);
            let e = rotate4(&rotation, &eta);
            langevin_average += weight * (a[2][2] - a[0][0]) * x[2][2];
            eta_average += weight * (e[2][2][2][2] - e[2][2][0][0]);
        }
        let langevin_closed = 2.0 / 15.0 * delta_alpha_chi_of(&alpha, &chi);
        let eta_closed = CottonMouton::anisotropy_of(&eta);
        println!(
            "[CM-constant] <(a_zz - a_xx) x_zz> quadrature {langevin_average:+.12e} vs (2/15) \
             Delta(alpha chi) {langevin_closed:+.12e}; <eta_zzzz - eta_zzxx> quadrature \
             {eta_average:+.12e} vs Delta eta {eta_closed:+.12e}"
        );
        assert!(langevin_closed.abs() > 1e-3, "vacuous random tensors");
        assert!(eta_closed.abs() > 1e-3, "vacuous random tensors");
        assert!(
            (langevin_average - langevin_closed).abs() <= 1e-13 * langevin_closed.abs().max(1.0)
        );
        assert!((eta_average - eta_closed).abs() <= 1e-13 * eta_closed.abs().max(1.0));
    }

    /// The unit factor reproduces the published single-atom prefactor:
    /// `Δn/(B² P) = π N(T, 1 atm) Δη` gives `6.18386e-14 / T` in `T⁻² atm⁻¹`
    /// per atomic unit of `Δη` — the `6.18381e-14 / T` of Rizzo et al. to five
    /// digits (the sixth is the CODATA vintage).
    #[test]
    fn magnetic_response_conversion_preserves_a_physical_field() {
        let c = super::super::giao::SPEED_OF_LIGHT_AU;
        let tesla = 2.0;
        let conventional_field = tesla / 2.350_517_570e5;
        let internal_field = tesla / super::super::field::TESLA_PER_ATOMIC_UNIT;
        let eta_hartree = 0.7;
        let eta_internal = eta_hartree / (c * c);
        let conventional_delta_alpha = 0.5 * eta_hartree * conventional_field.powi(2);
        let internal_delta_alpha = 0.5 * eta_internal * internal_field.powi(2);
        assert!((internal_delta_alpha / conventional_delta_alpha - 1.0).abs() < 1e-14);
        let cgs_delta_alpha =
            0.5 * eta_internal * ETA_AU_TO_CM3_PER_GAUSS2 * (tesla * 1.0e4).powi(2);
        assert!(
            (cgs_delta_alpha / (conventional_delta_alpha * BOHR_CM.powi(3)) - 1.0).abs() < 1e-14
        );
    }

    #[test]
    fn the_unit_factor_reproduces_the_published_prefactor_digits() {
        let boltzmann_j_per_k = 1.380_649e-23;
        let atm_pa = 101_325.0;
        let gauss_per_tesla = 1.0e4;
        // N per cm³ at 1 atm, times T.
        let number_density_times_t = atm_pa / boltzmann_j_per_k * 1.0e-6;
        let c = super::super::giao::SPEED_OF_LIGHT_AU;
        // One conventional Hartree-field response unit is 1/c^2 in the
        // internal response convention. Convert the response and its unit.
        let per_t2_atm_times_t =
            std::f64::consts::PI * number_density_times_t * ETA_AU_TO_CM3_PER_GAUSS2 / (c * c)
                * gauss_per_tesla
                * gauss_per_tesla;
        println!("[CM-constant] k_CM * T = {per_t2_atm_times_t:.5e} T^-2 atm^-1 K per a.u.");
        let mantissa = per_t2_atm_times_t / 1.0e-14;
        assert!((mantissa - 6.1838).abs() < 2e-3, "mantissa {mantissa}");
        assert!((ETA_AU_TO_CM3_PER_GAUSS2 / (c * c) / 2.6821e-44 - 1.0).abs() < 1e-4);
    }
}

/// The oracle helpers the Cotton-Mouton hypermagnetizability gates and the open-shell Cotton-Mouton gates share: a state
/// converged at a finite electric field, the analytic `χ` on it, and the
/// field differences of `χ` that arbitrate the third and fourth orders.
#[cfg(test)]
pub(crate) mod oracle {
    use super::*;
    use crate::calculator::GxtbCalculator;
    use crate::magnetic::susceptibility::{ExchangeAntisym, magnetizability};
    use crate::molecule::Molecule;
    use crate::parameters::ParameterStore;

    /// [`converged_at_field`] with the reference chosen: `force_unrestricted`
    /// converges a singlet through the UHF path (the closed-shell LIMIT the
    /// Open-shell Cotton-Mouton gates arbitrate the per-spin assembly in).
    pub(crate) fn converged_with(
        molecule: &Molecule,
        field: Option<[f64; 3]>,
        force_unrestricted: bool,
    ) -> (GeneratedScfState, GeneratedScfOptions) {
        let calculator =
            GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"));
        let mut options = GeneratedScfOptions::default();
        options.electric_field = field;
        options.force_unrestricted = force_unrestricted;
        options.scf.energy_tolerance = options.scf.energy_tolerance.min(1.0e-13);
        options.scf.density_tolerance = options.scf.density_tolerance.min(1.0e-11);
        let state = calculator
            .generate_scf_state(molecule, options.clone())
            .expect("SCF");
        (state, options)
    }

    /// A converged state at a chosen uniform electric field, with the
    /// options it was converged under — restricted for a singlet, collinear
    /// open shell for a higher multiplicity.
    ///
    /// The thresholds are tightened past production for the reason every
    /// differenced oracle in this crate tightens them: the gate differences
    /// two `A^B` matrices whose difference is `O(h)` times their own size,
    /// and a loose density residual would put a floor under exactly that.
    pub(crate) fn converged_at_field(
        molecule: &Molecule,
        field: Option<[f64; 3]>,
    ) -> (GeneratedScfState, GeneratedScfOptions) {
        converged_with(molecule, field, false)
    }

    /// The ANALYTIC first-order magnetic density `A^{B_alpha}` at a finite
    /// electric field — the object the mixed pair claims to differentiate.
    pub(crate) fn magnetic_density_at_field(
        molecule: &Molecule,
        field: [f64; 3],
        b_axis: usize,
        model: MagneticModel,
    ) -> Matrix {
        let (state, options) = converged_at_field(molecule, Some(field));
        let density = state
            .electronic_state
            .density
            .as_ref()
            .expect("density")
            .clone();
        let operators = MagneticOperators::build(
            &state,
            &options,
            model,
            &ReferenceDensities::Restricted(&density),
        )
        .expect("magnetic operators");
        let sector = ImaginarySector::new(
            &state,
            operators.shell_charges.clone(),
            ResponseSolverConfig::default(),
        )
        .expect("imaginary sector");
        let response = sector
            .solve(
                &operators.phi[0][b_axis],
                Some(&operators.sigma[b_axis]),
                "oracle",
            )
            .expect("magnetic solve");
        assert!(
            response.converged,
            "the oracle magnetic CPSCF must converge"
        );
        response.density
    }

    /// `chi_{ab}` at a finite uniform ELECTRIC field — the one ingredient of
    /// the Cotton-Mouton hypermagnetizability oracle.
    ///
    /// Nothing here extends the model. A static electric field leaves the SCF
    /// REAL (it is the magnetic field that makes it complex, which is why
    /// (33.1)'s other reading — the `B`-difference of `alpha` — has no route),
    /// and `magnetizability` is the shipped analytic `chi` on whatever state
    /// it is handed. So `d^2 chi / dF dF` is reachable with the code that
    /// exists, and it is the gate §33.4 names for the Cotton-Mouton hypermagnetizability.
    pub(crate) fn chi_at_field(
        molecule: &Molecule,
        field: [f64; 3],
        model: MagneticModel,
    ) -> [[f64; 3]; 3] {
        let (state, options) =
            converged_at_field(molecule, if field == [0.0; 3] { None } else { Some(field) });
        let chi = magnetizability(&state, &options, model, ExchangeAntisym::TracePairing)
            .expect("analytic chi at a finite electric field");
        assert!(
            chi.converged,
            "the oracle chi at field {field:?} did not converge; the difference would be of \
             unconverged numbers"
        );
        chi.chi
    }

    /// `eta_{abcd} = d^2 chi_{ab} / dF_c dF_d` (33.1) by central differences:
    /// the 3-point stencil on the diagonal `(c == d)` and the 4-point cross
    /// stencil off it. Finite differences, inside a test, as an ORACLE.
    pub(crate) fn second_field_difference_of_chi(
        molecule: &Molecule,
        step: f64,
        model: MagneticModel,
    ) -> [[[[f64; 3]; 3]; 3]; 3] {
        let centre = chi_at_field(molecule, [0.0; 3], model);
        let mut out = [[[[0.0_f64; 3]; 3]; 3]; 3];
        let displaced = |signs: [f64; 3]| -> [[f64; 3]; 3] {
            chi_at_field(
                molecule,
                [signs[0] * step, signs[1] * step, signs[2] * step],
                model,
            )
        };
        for c in 0..3 {
            let mut plus = [0.0; 3];
            plus[c] = 1.0;
            let mut minus = [0.0; 3];
            minus[c] = -1.0;
            let (up, down) = (displaced(plus), displaced(minus));
            for a in 0..3 {
                for b in 0..3 {
                    out[a][b][c][c] = (up[a][b] - 2.0 * centre[a][b] + down[a][b]) / (step * step);
                }
            }
            for d in (c + 1)..3 {
                let mut pp = [0.0; 3];
                pp[c] = 1.0;
                pp[d] = 1.0;
                let mut pm = [0.0; 3];
                pm[c] = 1.0;
                pm[d] = -1.0;
                let mut mp = [0.0; 3];
                mp[c] = -1.0;
                mp[d] = 1.0;
                let mut mm = [0.0; 3];
                mm[c] = -1.0;
                mm[d] = -1.0;
                let (a_pp, a_pm, a_mp, a_mm) =
                    (displaced(pp), displaced(pm), displaced(mp), displaced(mm));
                for a in 0..3 {
                    for b in 0..3 {
                        let mixed = (a_pp[a][b] - a_pm[a][b] - a_mp[a][b] + a_mm[a][b])
                            / (4.0 * step * step);
                        out[a][b][c][d] = mixed;
                        out[a][b][d][c] = mixed;
                    }
                }
            }
        }
        out
    }

    /// The `(1/15) Sum_ab (3 eta_{abab} - eta_{aabb})` anisotropy of (33.1).
    pub(crate) fn anisotropy_of(eta: &[[[[f64; 3]; 3]; 3]; 3]) -> f64 {
        let mut sum = 0.0;
        for a in 0..3 {
            for b in 0..3 {
                sum += 3.0 * eta[a][b][a][b] - eta[a][a][b][b];
            }
        }
        sum / 15.0
    }

    /// The largest `|eta|` over components that are NOT `eta_aaaa`.
    pub(crate) fn mixed_scale_of(eta: &[[[[f64; 3]; 3]; 3]; 3]) -> f64 {
        let mut worst = 0.0_f64;
        for a in 0..3 {
            for b in 0..3 {
                for c in 0..3 {
                    for d in 0..3 {
                        if a == b && b == c && c == d {
                            continue;
                        }
                        worst = worst.max(eta[a][b][c][d].abs());
                    }
                }
            }
        }
        worst
    }
}

#[cfg(test)]
mod tests {
    use super::oracle::*;
    use super::*;
    use crate::molecule::{CoordinateUnit, Molecule};

    #[test]
    fn every_independent_response_controls_the_cotton_mouton_status() {
        let molecule =
            Molecule::from_xyz_file("data/water.xyz", CoordinateUnit::Angstrom).unwrap();
        let (mut state, options) = converged_at_field(&molecule, None);
        let model = MagneticModel::LondonPhasePlusTmag;
        let config = ResponseSolverConfig::default();
        let hyper = cotton_mouton_hypermagnetizability(&mut state, &options, model, &config)
            .unwrap();
        let (polar, _) =
            static_polarizability_and_response_with_config(&mut state, &options, &config).unwrap();
        let mag = crate::magnetic::susceptibility::magnetizability_with_config(
            &state,
            &options,
            model,
            crate::magnetic::susceptibility::ExchangeAntisym::TracePairing,
            &config,
        )
        .unwrap();
        assert!(hyper.converged && polar.converged && mag.converged);
        let control =
            cotton_mouton_constant_from_responses(model, 298.0, hyper.clone(), &polar, &mag);
        assert!(control.converged);
        for (i, component) in ["eta", "electric polarizability", "magnetizability"].iter().enumerate()
        {
            let (mut eta, mut alpha, mut chi) = (hyper.clone(), polar.clone(), mag.clone());
            let line = format!("WARNING [cpscf] {component} residual 0.125");
            let (status, residual, warnings) = match i {
                0 => (&mut eta.converged, &mut eta.max_residual, &mut eta.warnings),
                1 => (&mut alpha.converged, &mut alpha.max_cg_residual, &mut alpha.warnings),
                _ => (&mut chi.converged, &mut chi.max_residual, &mut chi.warnings),
            };
            *status = false;
            *residual = 0.125;
            warnings.push(line.clone());
            let report = cotton_mouton_constant_from_responses(model, 298.0, eta, &alpha, &chi);
            assert!(!report.converged, "{component}");
            assert_eq!(report.max_residual, 0.125, "{component}");
            assert!(report.warnings.contains(&line), "{component}");
            assert_eq!(report.molar_constant_cgs, control.molar_constant_cgs);
        }
    }

    /// GATE the Cotton-Mouton hypermagnetizability(oracle) (theory §33.4): the ARBITER the Cotton-Mouton hypermagnetizability assembly will be
    /// judged against, built and characterised BEFORE the assembly exists.
    ///
    /// §33.1 records that of `eta`'s two readings only one has a route: the
    /// `B`-difference of `alpha` needs `alpha` on a finite-`B` state, and that
    /// SCF is complex while the CPSCF is real. The `F`-difference of `chi` has
    /// no such obstacle — a static electric field leaves the SCF real — so
    /// this is the ONLY end-to-end oracle `eta` will ever have, and it is
    /// worth knowing it converges, at what order, and what it says, before a
    /// single term of §33.2's table is written.
    ///
    /// The arbitration is the one GATE 8 of `response::dynamic_hyperpolarizability`
    /// arrived at the hard way: the difference sequence's OWN self-convergence
    /// `|D(h) - D(h/2)| / |D(h/2) - D(h/4)|` on ONE component held fixed,
    /// never a maximum taken afresh at each step (which is not a smooth
    /// function of `h` and whose ratio, when the arg-max moves, is not the
    /// ratio of any one error).
    ///
    /// **What this gate asserts, and what it only reports.** It asserts that
    /// the oracle is a converging `O(h^2)` rule, that the tensor it produces
    /// is non-vacuous in BOTH its diagonal and its mixed components (the two
    /// stencils are different formulas, and a fixture on which every cross
    /// component were a symmetry zero would exercise only one of them), and
    /// that `eta_{abcd} = eta_{abdc}` holds by construction of the stencil.
    /// It REPORTS the reference tensor, its anisotropy and the `ab` symmetry
    /// residual — the last of which is a real measurement rather than a
    /// construction, because `magnetizability` measures `chi`'s own `ab`
    /// symmetry instead of imposing it, and the oracle inherits that.
    #[test]
    fn the_cm2_oracle_converges_and_reports_the_reference_eta() {
        let molecule =
            Molecule::from_xyz_file("data/water.xyz", CoordinateUnit::Angstrom).expect("water");
        let model = MagneticModel::LondonPhasePlusTmag;
        let step = 8.0e-3_f64;
        let coarse = second_field_difference_of_chi(&molecule, step, model);
        let middle = second_field_difference_of_chi(&molecule, step / 2.0, model);
        let fine = second_field_difference_of_chi(&molecule, step / 4.0, model);

        let mut scale = 0.0_f64;
        for a in 0..3 {
            for b in 0..3 {
                for c in 0..3 {
                    for d in 0..3 {
                        scale = scale.max(fine[a][b][c][d].abs());
                    }
                }
            }
        }
        assert!(
            scale > 0.0,
            "the oracle produced an identically zero eta; there is nothing for the Cotton-Mouton hypermagnetizability to be \
             gated against"
        );
        let mixed = mixed_scale_of(&fine);
        assert!(
            mixed > 1.0e-3 * scale,
            "vacuous fixture: the largest non-eta_aaaa component is {mixed:.3e} against a \
             scale of {scale:.3e}, so the cross stencil has nothing to test"
        );

        // Self-convergence on the component whose truncation coefficient
        // dominates, chosen by the first difference and then HELD FIXED.
        let mut pivot = (0, 0, 0, 0);
        let mut first = 0.0_f64;
        for a in 0..3 {
            for b in 0..3 {
                for c in 0..3 {
                    for d in 0..3 {
                        let delta = (coarse[a][b][c][d] - middle[a][b][c][d]).abs();
                        if delta > first {
                            first = delta;
                            pivot = (a, b, c, d);
                        }
                    }
                }
            }
        }
        let (pa, pb, pc, pd) = pivot;
        let second = (middle[pa][pb][pc][pd] - fine[pa][pb][pc][pd]).abs();
        assert!(
            second > 0.0,
            "the difference sequence stopped moving; there is no order to measure"
        );
        let ratio = first / second;

        // The Richardson extrapolant is the reference the Cotton-Mouton hypermagnetizability will be judged
        // against, so it is what gets printed.
        let mut reference = [[[[0.0_f64; 3]; 3]; 3]; 3];
        for a in 0..3 {
            for b in 0..3 {
                for c in 0..3 {
                    for d in 0..3 {
                        reference[a][b][c][d] = (4.0 * fine[a][b][c][d] - middle[a][b][c][d]) / 3.0;
                    }
                }
            }
        }
        // The `ab` symmetry of (33.1). `magnetizability` MEASURES chi's own
        // symmetry rather than imposing it, so this is inherited as a
        // measurement and is reported, not asserted tight.
        let mut ab_residual = 0.0_f64;
        // The `cd` symmetry, which the stencil DOES impose - asserted as the
        // construction check it is, so a future stencil change cannot quietly
        // break it.
        let mut cd_residual = 0.0_f64;
        for a in 0..3 {
            for b in 0..3 {
                for c in 0..3 {
                    for d in 0..3 {
                        ab_residual =
                            ab_residual.max((reference[a][b][c][d] - reference[b][a][c][d]).abs());
                        cd_residual =
                            cd_residual.max((reference[a][b][c][d] - reference[a][b][d][c]).abs());
                    }
                }
            }
        }
        println!(
            "the Cotton-Mouton hypermagnetizability oracle (water, {}): self-convergence on eta[{pa}][{pb}][{pc}][{pd}] \
             |D(h)-D(h/2)| {first:.3e} / |D(h/2)-D(h/4)| {second:.3e} = ratio {ratio:.4}",
            model.declaration()
        );
        println!(
            "  reference |eta|max {scale:.6e} a.u., largest mixed component {mixed:.6e}, \
             anisotropy (1/15)Sum(3 eta_abab - eta_aabb) = {:.6e}",
            anisotropy_of(&reference)
        );
        println!(
            "  eta_xxxx {:+.6e}, eta_yyyy {:+.6e}, eta_zzzz {:+.6e}, eta_zzxx {:+.6e}, \
             eta_xzxz {:+.6e}",
            reference[0][0][0][0],
            reference[1][1][1][1],
            reference[2][2][2][2],
            reference[2][2][0][0],
            reference[0][2][0][2]
        );
        println!(
            "  index symmetries of (33.1): |eta_abcd - eta_bacd| {:.3e} (chi's own ab \
             symmetry, MEASURED by magnetizability and inherited here), |eta_abcd - \
             eta_abdc| {cd_residual:.3e} (imposed by the stencil)",
            ab_residual
        );
        assert!(
            (3.5..=4.5).contains(&ratio),
            "the Cotton-Mouton hypermagnetizability oracle converges at ratio {ratio:.4}, outside [3.5, 4.5]. It is then \
             not the O(h^2) rule the Cotton-Mouton hypermagnetizability would be judged against, and the assembly must not be \
             written against it until that is understood"
        );
        assert!(
            cd_residual <= 1.0e-10 * scale.max(1.0),
            "the cd symmetry is a property of the STENCIL and must be exact: {cd_residual:.3e}"
        );
    }

    /// GATE the Cotton-Mouton mixed pair (theory 33.4): `P^{(BF)}` against the central `F`-difference
    /// of the ANALYTIC `P^B`, Richardson-arbitrated.
    ///
    /// The oracle is a difference of two ANALYTIC first-order densities, not
    /// a difference of energies: it tests the one thing the mixed pair adds
    /// and nothing else.
    #[test]
    fn the_mixed_pair_matches_the_field_difference_of_the_analytic_magnetic_density() {
        let molecule =
            Molecule::from_xyz_file("data/water.xyz", CoordinateUnit::Angstrom).expect("water");
        let model = MagneticModel::LondonPhasePlusTmag;
        let (mut state, options) = converged_at_field(&molecule, None);
        let report = mixed_magnetic_field_pairs(
            &mut state,
            &options,
            model,
            &ResponseSolverConfig::default(),
        )
        .expect("the mixed pairs");
        assert!(
            report.converged,
            "every the Cotton-Mouton mixed pair solve must converge"
        );
        // The structural identities of theory 33.3, MEASURED.
        assert!(
            report.normalization_antisymmetry < 1.0e-12,
            "T~^(BF)_oo must be ANTISYMMETRIC — that is what makes the mixed-sector \
             normalization solvable at all (theory 33.3.2); measured {:.3e}",
            report.normalization_antisymmetry
        );
        assert!(
            report.density_antisymmetry < 1.0e-12,
            "A^(BF) must be antisymmetric (theory 33.3.3); measured {:.3e}",
            report.density_antisymmetry
        );
        println!(
            "the Cotton-Mouton mixed pair: normalization antisymmetry {:.3e}, density antisymmetry {:.3e}, \
             charge-chain nonlinearity {:.3e}, worst residual {:.3e}, {} iterations",
            report.normalization_antisymmetry,
            report.density_antisymmetry,
            report.lambda_chain_nonlinearity,
            report.max_residual,
            report.max_iterations
        );

        // One (B_alpha, F_gamma) combination carries the gate; the nine share
        // one code path and one operator, so a second would re-measure the
        // solver rather than the formula.
        let (b_axis, f_axis) = (2usize, 0usize);
        let analytic = report.density[b_axis][f_axis].clone();
        // The element the gate is read on: the largest analytic entry, so the
        // comparison is not dominated by a near-zero denominator.
        let (mut row, mut col, mut best) = (0usize, 0usize, 0.0_f64);
        for r in 0..analytic.nrows() {
            for c in 0..analytic.ncols() {
                if analytic[(r, c)].abs() > best {
                    best = analytic[(r, c)].abs();
                    row = r;
                    col = c;
                }
            }
        }
        assert!(
            best > 1.0e-8,
            "the mixed density is numerically zero ({best:.3e}); the gate would be vacuous"
        );

        let difference_at = |h: f64| -> (f64, Matrix) {
            let mut plus_field = [0.0; 3];
            let mut minus_field = [0.0; 3];
            plus_field[f_axis] = h;
            minus_field[f_axis] = -h;
            let plus = magnetic_density_at_field(&molecule, plus_field, b_axis, model);
            let minus = magnetic_density_at_field(&molecule, minus_field, b_axis, model);
            let mut derivative = plus;
            derivative
                .add_assign(&minus.scaled(-1.0))
                .expect("shapes agree");
            let derivative = derivative.scaled(0.5 / h);
            (derivative[(row, col)], derivative)
        };

        let h = 2.0e-3;
        let (d1, _) = difference_at(h);
        let (d2, _) = difference_at(h / 2.0);
        let (d4, finest) = difference_at(h / 4.0);
        let ratio = (d1 - d2) / (d2 - d4);
        println!(
            "the Cotton-Mouton mixed pair Richardson on A^(B{b_axis}F{f_axis})[{row},{col}]: analytic {:.10e}, \
             D(h) {d1:.10e}, D(h/2) {d2:.10e}, D(h/4) {d4:.10e}, ratio {ratio:.4}",
            analytic[(row, col)]
        );
        assert!(
            (3.5..=4.5).contains(&ratio),
            "the finite-field difference is not in its O(h^2) regime (ratio {ratio:.4}); the \
             comparison is REJECTED rather than believed"
        );
        let gap = (analytic[(row, col)] - d4).abs();
        let scale = analytic[(row, col)].abs().max(1.0e-30);
        println!(
            "the Cotton-Mouton mixed pair gap {gap:.3e} on {scale:.3e} = {:.3e} relative",
            gap / scale
        );
        assert!(
            gap / scale < 5.0e-4,
            "P^(BF) disagrees with the field-difference of the analytic P^B by {:.3e} relative",
            gap / scale
        );
        // Element-wise at the finest step, against the matrix own scale: one
        // element agreeing is not the same statement.
        let mut worst = 0.0_f64;
        for r in 0..analytic.nrows() {
            for c in 0..analytic.ncols() {
                worst = worst.max((analytic[(r, c)] - finest[(r, c)]).abs());
            }
        }
        println!(
            "the Cotton-Mouton mixed pair element-wise worst {worst:.3e} on max|A| {best:.3e}"
        );
        assert!(
            worst / best < 5.0e-3,
            "element-wise, P^(BF) is off by {:.3e} of the matrix scale",
            worst / best
        );
    }

    /// GATE the Cotton-Mouton hypermagnetizability(3) (theory §33.4): the `2n+1` THIRD derivative
    /// `E^{(B_αB_βF_γ)}` against the first `F`-difference of the analytic `χ`.
    ///
    /// **Why the third derivative before the fourth.** Every hard object of
    /// the magnetic sector appears here — the mixed pair `U^{(BF)}`, its
    /// energy-weighted density `W̃^{(BF)}`, the phased frozen operator — under
    /// an oracle that can say WHICH of them is wrong, because a first
    /// difference of an analytic second derivative is cheap, converges as
    /// `O(h²)` and is not itself an assembly. Buried in the fourth-order sum
    /// the same objects would produce one number that names nothing.
    ///
    /// **Two independent statements.** The α↔β symmetry is measured, not
    /// imposed: the Hellmann–Feynman arrangement puts the pair on
    /// `(B_α, F_γ)` and the HF index on `B_β`, so the two magnetic axes enter
    /// through completely different objects. And the value is arbitrated
    /// against the difference with the Richardson ratio asserted on the
    /// COMPONENT, never on a maximum over components — a maximum can sit on a
    /// different component at each step and its ratio then means nothing.
    #[test]
    fn the_third_derivative_matches_the_field_difference_of_the_analytic_chi() {
        let molecule =
            Molecule::from_xyz_file("data/water.xyz", CoordinateUnit::Angstrom).expect("water");
        let model = MagneticModel::LondonPhasePlusTmag;
        let (mut state, options) = converged_at_field(&molecule, None);
        let report = mixed_magnetic_field_pairs(
            &mut state,
            &options,
            model,
            &ResponseSolverConfig::default(),
        )
        .expect("the mixed pairs");
        assert!(
            report.converged,
            "every the Cotton-Mouton mixed pair solve must converge"
        );

        // NON-VACUITY FIRST.
        assert!(
            report.third_derivative_scale > 1.0e-8,
            "E^(BBF) is at the cancellation floor ({:.3e}); every comparison below would \
             pass vacuously",
            report.third_derivative_scale
        );
        // The symmetry, measured.
        assert!(
            report.third_derivative_symmetry <= 1.0e-9 * report.third_derivative_scale,
            "E^(B_a B_b F_g) is not symmetric in a <-> b: {:.3e} against a scale of {:.3e}. \
             Nothing in the assembly symmetrizes it — alpha enters through the first-order \
             density and the solved pair, beta through the phase, the frozen operator and \
             the metric — so an asymmetry here is a defect in the TERM TABLE",
            report.third_derivative_symmetry,
            report.third_derivative_scale
        );
        println!(
            "the Cotton-Mouton hypermagnetizability(3): max |E^(BBF)| {:.6e}, a<->b symmetry {:.3e}",
            report.third_derivative_scale, report.third_derivative_symmetry
        );

        // The component the gate is read on: the largest, so the comparison
        // is not dominated by a near-zero denominator.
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

        // `E^(B_a B_b F_g) = -d chi_ab / d F_g`, so the oracle is MINUS the
        // central difference of the analytic second derivative.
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
            "the Cotton-Mouton hypermagnetizability(3) Richardson on E^(B{ga}B{gb}F{gg}): analytic {analytic:.10e}, \
             D(h) {d1:.10e}, D(h/2) {d2:.10e}, D(h/4) {d4:.10e}, ratio {ratio:.4}"
        );
        assert!(
            (3.5..=4.5).contains(&ratio),
            "the field difference of chi is not in its O(h^2) regime (ratio {ratio:.4}); the \
             comparison is REJECTED rather than believed"
        );
        let gap = (analytic - d4).abs();
        let scale = analytic.abs().max(1.0e-30);
        println!(
            "the Cotton-Mouton hypermagnetizability(3) gap {gap:.3e} on {scale:.3e} = {:.3e} relative",
            gap / scale
        );
        assert!(
            gap / scale < 5.0e-4,
            "the 2n+1 third derivative disagrees with -d chi/d F by {:.3e} relative. Every \
             object it reads is gated on its own, so a failure here is the TERM TABLE of \
             theory 33.4 rather than any one of them",
            gap / scale
        );
    }

    /// Water with every coordinate nudged off its symmetric position, so that
    /// no component of any tensor is a symmetry zero. Used by the diagnostic
    /// below to tell a row that vanishes by C2v on `data/water.xyz` from a row
    /// that vanishes because it traces a symmetric matrix against an
    /// antisymmetric one — which is identically zero and would be a defect.
    fn distorted_water() -> Molecule {
        Molecule::new(
            vec![
                crate::molecule::Atom {
                    atomic_number: 8,
                    position: [0.031, -0.017, -0.121],
                },
                crate::molecule::Atom {
                    atomic_number: 1,
                    position: [0.214, 1.711, 1.152],
                },
                crate::molecule::Atom {
                    atomic_number: 1,
                    position: [-0.263, -1.402, 1.310],
                },
            ],
            0,
        )
        .expect("distorted water")
    }

    /// `(max|X − Xᵀ|, max|X + Xᵀ|)` — which of the two is small says the
    /// symmetry class of `X`; if both are large the matrix is neither.
    fn symmetry_class(x: &Matrix) -> (f64, f64) {
        let mut sym = 0.0_f64;
        let mut anti = 0.0_f64;
        for r in 0..x.nrows() {
            for c in 0..x.ncols() {
                sym = sym.max((x[(r, c)] - x[(c, r)]).abs());
                anti = anti.max((x[(r, c)] + x[(c, r)]).abs());
            }
        }
        (sym, anti)
    }

    /// DIAGNOSTIC for the Cotton-Mouton hypermagnetizability step 3, not a value gate: on a molecule with NO
    /// symmetry, print every row of the `(BB|FF)` table on three components,
    /// and print the symmetry class of the AO ingredients each row traces.
    ///
    /// On `data/water.xyz` six of the ten rows came out EXACTLY `0.0` on
    /// `eta[x][x][x][x]`. Two readings: C2v symmetry zeros of that fixture, or
    /// a trace of a symmetric matrix against an antisymmetric one, which
    /// vanishes identically for any molecule and would be a wrong pairing of
    /// objects. This test separates them: a row that is exactly zero HERE is
    /// the second kind.
    #[test]
    fn the_bbff_rows_are_not_structurally_zero_on_a_molecule_without_symmetry() {
        let molecule = distorted_water();
        let model = MagneticModel::LondonPhasePlusTmag;
        let (mut state, options) = converged_at_field(&molecule, None);
        let report = mixed_magnetic_field_pairs(
            &mut state,
            &options,
            model,
            &ResponseSolverConfig::default(),
        )
        .expect("the mixed pairs");
        assert!(report.converged, "every solve must converge");
        let components: [(usize, usize, usize, usize); 3] =
            [(0, 0, 0, 0), (2, 2, 0, 0), (0, 2, 0, 2)];
        let mut exact_zeros: Vec<String> = Vec::new();
        for (a, b, g, d) in components {
            let mut line = format!("distorted water E-side rows on [{a}][{b}][{g}][{d}]:");
            for (name, block) in report.fourth_order.named() {
                let v = block[a][b][g][d];
                line.push_str(&format!(" {name}={v:+.4e}"));
                if v == 0.0 {
                    exact_zeros.push(format!("{name}[{a}][{b}][{g}][{d}]"));
                }
            }
            println!("{line}");
        }
        // The AO ingredients, by symmetry class. `mixed_frozen_rows` and the
        // mixed densities must be ANTIsymmetric; everything field-side and
        // the phased frozen operators must be symmetric.
        println!(
            "symmetry (max|X-Xt|, max|X+Xt|): A^(B0F0) {:?}, W~^(B0F0) {:?}, \
             frozen_and_first_order^(B0F0) {:?}, P^(F0) {:?}, P^(F0F0) {:?}",
            symmetry_class(&report.density[0][0]),
            symmetry_class(&report.energy_weighted[0][0]),
            symmetry_class(&report.mixed_frozen[0][0]),
            symmetry_class(&report.field_density[0]),
            symmetry_class(&report.field_second_density[0][0]),
        );
        assert!(
            exact_zeros.is_empty(),
            "on a molecule with NO symmetry these rows are EXACTLY zero, which only a \
             symmetric-against-antisymmetric trace produces: {exact_zeros:?}"
        );
    }

    /// GATE the Cotton-Mouton hypermagnetizability(4), the `(BB|FF)` pairing against the Cotton-Mouton hypermagnetizability oracle, ROW BY
    /// ROW.
    ///
    /// The oracle is the second `F`-difference of the analytic `χ`, the same
    /// one `the_cm2_oracle_converges_and_reports_the_reference_eta` pins.
    /// This gate prints every surviving row of the term table on the
    /// components it compares, so that when the sum disagrees with the oracle
    /// the failure message carries the breakdown — which row is wrong is the
    /// whole information content of a failure here, and a bare number would
    /// throw it away. The three omitted `λ`-chain rows are what any residual
    /// gap is first attributed to, and the size of that gap is the
    /// measurement the table's "small" has never had.
    #[test]
    fn the_bbff_pairing_matches_the_second_field_difference_of_chi_row_by_row() {
        let molecule =
            Molecule::from_xyz_file("data/water.xyz", CoordinateUnit::Angstrom).expect("water");
        let model = MagneticModel::LondonPhasePlusTmag;
        let (mut state, options) = converged_at_field(&molecule, None);
        let report = mixed_magnetic_field_pairs(
            &mut state,
            &options,
            model,
            &ResponseSolverConfig::default(),
        )
        .expect("the mixed pairs");
        assert!(report.converged, "every solve must converge");
        // Two identities that arbitrate the pairing terms BEFORE the oracle
        // is consulted, because each isolates one thing the oracle cannot.
        println!(
            "pairing identity gap {:.3e} (relative), field W closed-form gap {:.3e} (relative), \
             charge-chain nonlinearity {:.3e}, charge-chain a<->b symmetry {:.3e}",
            report.pairing_asymmetry,
            report.field_energy_weighted_gap,
            report.lambda_chain_nonlinearity,
            report.lambda_chain_symmetry
        );
        assert!(
            report.lambda_chain_symmetry < 1.0e-6,
            "dK_anti/dq is not self-adjoint: <P^(FF)_UU, g[iA_a, iA_b]> differs between its \
             two orderings by {:.3e} relative",
            report.lambda_chain_symmetry
        );
        println!(
            "fourth-order index symmetry: a<->b {:.3e}, g<->d {:.3e} (relative)",
            report.fourth_order_symmetry_ab, report.fourth_order_symmetry_gd
        );
        assert!(
            report.fourth_order_symmetry_gd < 1.0e-8,
            "E^(BBFF) is not symmetric in the two FIELD indices: {:.3e} relative",
            report.fourth_order_symmetry_gd
        );
        assert!(
            report.fourth_order_symmetry_ab < 1.0e-8,
            "E^(BBFF) is not symmetric in the two MAGNETIC indices: {:.3e} relative. The rows \
             that are asymmetric term by term are rho_bb_ff, lambda_uu_constraint and \
             chain_ff_uu; a hand-derived sign in one of them is the first suspect",
            report.fourth_order_symmetry_ab
        );
        assert!(
            report.field_energy_weighted_gap < 1.0e-6,
            "W^(FF) from the multiplier and the amplitude algebra disagrees with the \
             gauge-invariant 1/2 PFP by {:.3e} relative; epsilon^(FF)_o or the _UU algebra \
             the constraint rows stand on is wrong",
            report.field_energy_weighted_gap
        );
        assert!(
            report.pairing_asymmetry < 1.0e-6,
            "the mixed pairing identity rho^(cd)(x^(ab)) = rho^(ab)(x^(cd)) fails by {:.3e} \
             relative; the metric-carrying rho of section 6.3 is wrong in a term that does \
             not survive the swap",
            report.pairing_asymmetry
        );
        let energy_side = report.fourth_order.energy_fourth_derivative();

        // The components compared: the three the oracle test reports, in the
        // `[α][β][γ][δ]` order of the assembly. `η = −E^{(BBFF)}`.
        let components: [(usize, usize, usize, usize); 3] =
            [(0, 0, 0, 0), (2, 2, 0, 0), (0, 2, 0, 2)];

        // `η_{αβγδ} = ∂²χ_{αβ}/∂F_γ∂F_δ` by central differences, Richardson
        // over three steps, the ratio asserted on the COMPONENT.
        let second_difference = |a: usize, b: usize, g: usize, d: usize, h: f64| -> f64 {
            let chi = |fg: f64, fd: f64| -> f64 {
                let mut field = [0.0; 3];
                field[g] += fg;
                field[d] += fd;
                chi_at_field(&molecule, field, model)[a][b]
            };
            if g == d {
                (chi(h, 0.0) - 2.0 * chi(0.0, 0.0) + chi(-h, 0.0)) / (h * h)
            } else {
                (chi(h, h) - chi(h, -h) - chi(-h, h) + chi(-h, -h)) / (4.0 * h * h)
            }
        };

        let mut worst_relative = 0.0_f64;
        let mut lines = Vec::new();
        for (a, b, g, d) in components {
            // 8e-3, the step `the_cm2_oracle_converges_and_reports_the_reference_eta`
            // self-converges at (ratio 3.9997). A SECOND difference amplifies
            // chi's own noise by 1/h^2, so a step chosen for a first
            // difference (2e-3 elsewhere in this file) is too SMALL here:
            // measured ratio 23.0 at 2e-3, i.e. the h/4 rung had already hit
            // the cancellation floor.
            let h = 8.0e-3;
            let d1 = second_difference(a, b, g, d, h);
            let d2 = second_difference(a, b, g, d, h / 2.0);
            let d4 = second_difference(a, b, g, d, h / 4.0);
            let ratio = (d1 - d2) / (d2 - d4);
            let oracle = (4.0 * d4 - d2) / 3.0;
            let analytic = -energy_side[a][b][g][d];
            let gap = (analytic - oracle).abs();
            let scale = oracle.abs().max(1.0e-30);
            worst_relative = worst_relative.max(gap / scale);
            let mut line = format!(
                "eta[{a}][{b}][{g}][{d}]: analytic {analytic:.10e}, oracle {oracle:.10e} \
                 (ratio {ratio:.4}), gap {gap:.3e} = {:.3e} relative; rows (E-side):",
                gap / scale
            );
            for (name, block) in report.fourth_order.named() {
                line.push_str(&format!(" {name}={:+.4e}", block[a][b][g][d]));
            }
            println!("{line}");
            lines.push(line);
            assert!(
                (3.5..=4.5).contains(&ratio),
                "the second field difference of chi on eta[{a}][{b}][{g}][{d}] is not in its \
                 O(h^2) regime (ratio {ratio:.4}); the comparison is REJECTED rather than \
                 believed"
            );
        }
        // Non-vacuity: the rows must carry a scale. An all-zero breakdown
        // would agree with nothing and this message would never print.
        let scale = components
            .iter()
            .map(|&(a, b, g, d)| energy_side[a][b][g][d].abs())
            .fold(0.0_f64, f64::max);
        assert!(
            scale > 1.0e-8,
            "the (BB|FF) assembly is at the cancellation floor ({scale:e})"
        );
        assert!(
            worst_relative < 5.0e-4,
            "the (BB|FF) pairing disagrees with the second field difference of chi by \
             {worst_relative:.3e} relative at worst. Row by row:\n{}",
            lines.join("\n")
        );
    }

    /// GATE the Cotton-Mouton mixed pair(ε) (theory §33.3.5): the MIXED second-order multiplier
    /// `ε̃^{(BF)}_o`, without which the Cotton-Mouton hypermagnetizability pairing functional would be
    /// varied over the `vo` amplitudes alone — the reduction theory §6.1
    /// forbids and the one the first design §5.3 draft was withdrawn for.
    ///
    /// **Two independent statements, neither of them a finite difference.**
    ///
    /// (a) `ε̃^{(BF)}_o` is ANTISYMMETRIC. `ε^{(BF)} = iε̃^{(BF)}` is the
    /// Lagrange multiplier of a REAL constraint and so stays Hermitian, which
    /// for a purely imaginary matrix means its real part is antisymmetric.
    /// Every line of the Hermitian form is a pair `−Mᵀ + M`, so this is a
    /// structural prediction of the sector algebra and is measured here.
    ///
    /// (b) The HERMITIAN form and the ROW form agree. They are two different
    /// contractions of `G^{(BF)} = 0` — the first from the `λ_Bλ_F`
    /// coefficient of `ε_o = VᴴFV`, the second from the `oo` rows with the
    /// metric written out — and they agree only if the first-order equations
    /// hold on the `vo` rows and the mixed normalization (33.4) is the one
    /// the solve used. The row form carries `Σ̃` in three places the Hermitian
    /// form does not, so the agreement is a real statement about the metric
    /// terms of the mixed sector.
    ///
    /// **What this gate is BLIND to, stated so the next one is built.** Both
    /// forms contain `𝔉^{(BF)}` with coefficient `+1`, so an error in the
    /// second-order Fock itself cancels between them and this gate cannot
    /// see it. What covers that is the `W̃` gate below, which reads
    /// `𝔉^{(BF)}_oo` — and nothing else of `𝔉^{(BF)}` — against an
    /// independent finite-field oracle.
    #[test]
    fn the_mixed_second_order_multiplier_is_antisymmetric_and_form_independent() {
        let molecule =
            Molecule::from_xyz_file("data/water.xyz", CoordinateUnit::Angstrom).expect("water");
        let model = MagneticModel::LondonPhasePlusTmag;
        let (mut state, options) = converged_at_field(&molecule, None);
        let report = mixed_magnetic_field_pairs(
            &mut state,
            &options,
            model,
            &ResponseSolverConfig::default(),
        )
        .expect("the mixed pairs");
        assert!(
            report.converged,
            "every the Cotton-Mouton mixed pair solve must converge"
        );

        // Non-vacuity FIRST: an identically zero multiplier would satisfy
        // both statements below and mean nothing.
        let mut scale = 0.0_f64;
        for row in &report.multiplier {
            for block in row {
                scale = scale.max(block.max_abs());
            }
        }
        assert!(
            scale > 1.0e-8,
            "the mixed second-order multiplier is {scale:.3e} — indistinguishable from zero, \
             so neither the antisymmetry nor the two-form agreement below tests anything"
        );
        println!(
            "the Cotton-Mouton mixed pair(eps): max|eps~^(BF)_o| {scale:.6e}, antisymmetry {:.3e}, \
             Hermitian-vs-row form gap {:.3e}",
            report.multiplier_antisymmetry, report.multiplier_form_gap
        );
        println!(
            "the Cotton-Mouton mixed pair(W): W~^(BF) antisymmetry {:.3e}, multiplier-vs-(1/2 P F P) gap {:.3e}",
            report.energy_weighted_antisymmetry, report.energy_weighted_gap
        );
        assert!(
            report.multiplier_antisymmetry < 1.0e-12,
            "eps~^(BF)_o must be ANTISYMMETRIC — that is `eps^(BF) = i eps~` staying \
             HERMITIAN (theory 33.3.5); measured {:.3e}",
            report.multiplier_antisymmetry
        );
        assert!(
            report.multiplier_form_gap < 1.0e-8,
            "the Hermitian and row forms of eps~^(BF)_o disagree by {:.3e} relative. They \
             differ by the first-order equations on the vo rows and by the mixed \
             normalization (33.4), so a gap this size means one of those is wrong, not that \
             the solve is loose",
            report.multiplier_form_gap
        );
        assert!(
            report.energy_weighted_antisymmetry < 1.0e-12,
            "W~^(BF) must be ANTISYMMETRIC — `W^(BF) = i W~` is an energy-weighted density \
             and stays Hermitian; measured {:.3e}",
            report.energy_weighted_antisymmetry
        );
        assert!(
            report.energy_weighted_gap < 1.0e-8,
            "W~^(BF) from the multiplier and W~^(BF) from the gauge-invariant 1/2 P F P \
             disagree by {:.3e} relative. The closed form never mentions a multiplier, so \
             this is the amplitude algebra of 33.3.5 and not the solve",
            report.energy_weighted_gap
        );
    }

    /// GATE the Cotton-Mouton hypermagnetizability: the full `η` tensor against the Cotton-Mouton hypermagnetizability oracle, the second
    /// field difference of the analytic `χ` Richardson-extrapolated over three
    /// steps — the reference `the_cm2_oracle_converges_and_reports_the_reference_eta`
    /// pins — with the anisotropy compared on top and every identity the
    /// result carries asserted.
    ///
    /// The Richardson window is asserted on the oracle's own pivot component
    /// (chosen by the first difference and held fixed, as that test does);
    /// components are then compared wherever they are above `1e-2` of the
    /// tensor's scale, because a relative bound on a symmetry zero says
    /// nothing. Non-vacuity is asserted on the number of components compared.
    #[test]
    fn the_cotton_mouton_hypermagnetizability_matches_the_cm2_oracle_over_the_full_tensor() {
        let molecule =
            Molecule::from_xyz_file("data/water.xyz", CoordinateUnit::Angstrom).expect("water");
        let model = MagneticModel::LondonPhasePlusTmag;
        let (mut state, options) = converged_at_field(&molecule, None);
        let cm = cotton_mouton_hypermagnetizability(
            &mut state,
            &options,
            model,
            &ResponseSolverConfig::default(),
        )
        .expect("eta");
        assert!(cm.converged, "{:?}", cm.warnings);
        println!(
            "the Cotton-Mouton hypermagnetizability eta: anisotropy {:.10e}, pairing identity {:.3e}, index symmetry B {:.3e} / F \
             {:.3e}, charge-chain nonlinearity {:.3e}",
            cm.anisotropy,
            cm.pairing_asymmetry,
            cm.index_symmetry_magnetic,
            cm.index_symmetry_field,
            cm.charge_chain_nonlinearity
        );
        assert!(
            cm.pairing_asymmetry < 1.0e-8,
            "pairing identity {:.3e}",
            cm.pairing_asymmetry
        );
        assert!(
            cm.index_symmetry_magnetic < 1.0e-8,
            "{:.3e}",
            cm.index_symmetry_magnetic
        );
        assert!(
            cm.index_symmetry_field < 1.0e-8,
            "{:.3e}",
            cm.index_symmetry_field
        );
        assert!(
            cm.charge_chain_nonlinearity < 1.0e-9,
            "{:.3e}",
            cm.charge_chain_nonlinearity
        );

        let step = 8.0e-3_f64;
        let coarse = second_field_difference_of_chi(&molecule, step, model);
        let middle = second_field_difference_of_chi(&molecule, step / 2.0, model);
        let fine = second_field_difference_of_chi(&molecule, step / 4.0, model);
        let mut reference = [[[[0.0_f64; 3]; 3]; 3]; 3];
        let mut scale = 0.0_f64;
        let mut pivot = (0, 0, 0, 0);
        let mut first = 0.0_f64;
        for a in 0..3 {
            for b in 0..3 {
                for c in 0..3 {
                    for d in 0..3 {
                        reference[a][b][c][d] = (4.0 * fine[a][b][c][d] - middle[a][b][c][d]) / 3.0;
                        scale = scale.max(reference[a][b][c][d].abs());
                        let delta = (coarse[a][b][c][d] - middle[a][b][c][d]).abs();
                        if delta > first {
                            first = delta;
                            pivot = (a, b, c, d);
                        }
                    }
                }
            }
        }
        assert!(scale > 0.0, "the oracle produced an identically zero eta");
        let (pa, pb, pc, pd) = pivot;
        let second = (middle[pa][pb][pc][pd] - fine[pa][pb][pc][pd]).abs();
        let ratio = first / second;
        println!(
            "the Cotton-Mouton hypermagnetizability oracle pivot eta[{pa}][{pb}][{pc}][{pd}]: Richardson ratio {ratio:.4}"
        );
        assert!(
            (3.5..=4.5).contains(&ratio),
            "the oracle is not in its O(h^2) regime on its pivot (ratio {ratio:.4}); the \
             comparison is REJECTED rather than believed"
        );

        let mut compared = 0usize;
        let mut worst = 0.0_f64;
        let mut worst_at = (0, 0, 0, 0);
        for a in 0..3 {
            for b in 0..3 {
                for c in 0..3 {
                    for d in 0..3 {
                        let r = reference[a][b][c][d];
                        if r.abs() < 1.0e-2 * scale {
                            continue;
                        }
                        compared += 1;
                        let rel = (cm.eta[a][b][c][d] - r).abs() / r.abs();
                        if rel > worst {
                            worst = rel;
                            worst_at = (a, b, c, d);
                        }
                    }
                }
            }
        }
        let (wa, wb, wc, wd) = worst_at;
        println!(
            "the Cotton-Mouton hypermagnetizability eta vs oracle: {compared} components above 1e-2 of the scale {scale:.4e}, worst \
             {worst:.3e} relative at eta[{wa}][{wb}][{wc}][{wd}] (analytic {:.10e}, oracle \
             {:.10e})",
            cm.eta[wa][wb][wc][wd], reference[wa][wb][wc][wd]
        );
        assert!(
            compared >= 6,
            "only {compared} components were compared; the gate is vacuous"
        );
        assert!(
            worst < 1.0e-4,
            "eta disagrees with the second field difference of chi by {worst:.3e} relative at \
             eta[{wa}][{wb}][{wc}][{wd}]"
        );
        let oracle_anisotropy = anisotropy_of(&reference);
        let anisotropy_gap = (cm.anisotropy - oracle_anisotropy).abs() / oracle_anisotropy.abs();
        println!(
            "the Cotton-Mouton hypermagnetizability anisotropy: analytic {:.10e}, oracle {:.10e} ({:.3e} relative); the pinned \
             reference of the oracle test is -8.708559e-5",
            cm.anisotropy, oracle_anisotropy, anisotropy_gap
        );
        assert!(
            anisotropy_gap < 1.0e-4,
            "anisotropy {anisotropy_gap:.3e} relative"
        );
    }
}
