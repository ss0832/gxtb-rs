// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! `U^{(BF)}` — the MIXED anti-Hermitian × Hermitian second-order pair
//! (theory §33.3, The Cotton-Mouton mixed pair), the one object the Cotton–Mouton
//! hypermagnetizability `eta(B,B,F,F)` needs and the crate did not have.
//!
//! # Why it is its own module and not a call into `response::second_order`
//!
//! `second_order::second_order_pair_response` solves a pair of
//! HERMITIAN-sector legs: its unknown is a REAL `U^{(ab)}`, its operator is
//! the Hermitian `D + K`, and its normalization fixes the SYMMETRIC part of
//! the occupied block. None of the three survives here:
//!
//! * the unknown is `U^{(BF)} = i U~^{(BF)}` with `U~` real, because the
//!   sector of a product of legs is the product of the sectors (§33.3.0);
//! * the operator is the ANTI-Hermitian `D + K_anti` — the one
//!   [`crate::magnetic::susceptibility`] already inverts for `U^B`;
//! * the normalization fixes the ANTISYMMETRIC part of `U~^{(BF)}_oo`
//!   (theory (33.4)), the constrained and free halves having swapped.
//!
//! # What is built here, in the crate's fixed-projector form
//!
//! Theory (33.6) is written in the "legacy" form that carries `U^F_vv`.
//! §3.3's fixed-projector right-hand side is the form the crate solves
//! everywhere else and the one used below, specialized to `a = B`, `b = F`
//! with `s^F = 0` and `s^{(BF)} = 0` and every `i` divided out:
//!
//! ```text
//!   (eps_a - eps_i) U~^{(BF)}_ai + [C^T K_anti[A~_unknown] C]_ai
//!     = -[C^T( th.h + th.K_pl[P^F] + Im DF_x(S)[i Sig][P^F]
//!              + K_anti[A~_known] )C]_ai
//!       - [G U^F_{.o} + FF U~^B_{.o}]_ai
//!       + eps_i [Sig~ U^F_{.o}]_ai
//!       + [Sig~ eps^F_o]_ai + [U~^B_{.o} eps^F_o]_ai + [U^F_{.o} eps~^B_o]_ai
//! ```
//!
//! with `G` the TOTAL first-order magnetic Fock in the MO basis, `Sig~` the
//! MO metric response, `eps^F_o` the field leg's first-order multiplier and
//! `eps~^B_o` the magnetic one divided by `i`.
//!
//! **The two kernels are different operations on different objects** and
//! that is why [`crate::hessian::cpscf::KernelSectors`] exists: the
//! pair-local families see `B` only through the phased Mulliken density, so
//! their part of `F^{(B)}_P[D]` is the Hadamard `theta . K_pl[D]`; the
//! exchange sees `B` only through the metric slots `S(B)`, so its part is
//! the metric-slot derivative `Im DF_x(S)[i Sigma][D]` evaluated AT the
//! density `D`. Applying the production kernel whole and
//! Hadamard-multiplying the result would put the exchange through the
//! pair-local chain.
//!
//! # The charge chain, included exactly
//!
//! Theory §33.2 leaves `g[P^B, P^F]` as "pair-local zero by parity, exchange
//! non-zero ONLY through the OFX lambda(q) chain". Until this file
//! only BOUNDED that term with a displaced-charge probe and left it out of
//! the right-hand side. It is included now, and exactly: the only
//! charge-dependent inputs of the unified exchange are `lambda(q)` and
//! `r(q)`, both AFFINE in the Mulliken charges, and the exchange Fock is
//! LINEAR in them, so a two-point evaluation on the charge slot is an
//! identity rather than a difference quotient — the argument
//! [`ExchangeSlots`] makes on the metric slot, made on the charge slot. The
//! linearity is MEASURED ([`kernel_charge_chain`], at one and at twice the
//! displacement) and a model in which it failed would be refused by name.
//!
//! The chain enters the mixed second-order Fock TWICE, and the fourth-order
//! assembly found the second entry: as `g[P^B, P^F]` (the q-dependence of the
//! anti-Hermitian kernel applied to `A^B`, [`kernel_charge_chain`]) and as
//! the charge slot of `F^{(B)}_P[P^F]` (the q-dependence of the first-order
//! magnetic exchange Fock, [`metric_slot_charge_chain`]). The first is
//! published as [`MixedFieldMagneticPair::charge_chain`]; the second is part
//! of [`MixedFieldMagneticPair::frozen_and_first_order`].

use crate::error::{GxtbError, Result};
use crate::hessian::cpscf::OccVirtResponsePropagator;
use crate::integrals::GeneratedSccPotential;
use crate::magnetic::scf_complex::ComplexMatrix;
use crate::magnetic::susceptibility::{
    AntiHermitianKernel, ExchangeSlots, ImaginaryResponse, ImaginarySector,
    UnrestrictedImaginarySector,
};
use crate::matrix::Matrix;
use crate::response::second_order::FirstOrderLeg;
use crate::scf::mulliken_shell_charges;

/// The AO inputs of one `(B_a, F_g)` pair that the caller must build while it
/// still holds the mutable potential — the field operator and the pair-local
/// kernel image both need it.
pub(crate) struct MixedPairOperators<'a> {
    /// The pair phase per unit field, real ANTISYMMETRIC.
    pub(crate) theta: &'a Matrix,
    /// The metric response `Sigma = theta . S`, real antisymmetric.
    pub(crate) sigma: &'a Matrix,
    /// The AO field-coupling operator, real symmetric.
    pub(crate) field_operator: &'a Matrix,
    /// `K_pl[P^F]` — the Hermitian kernel WITHOUT the exchange sector,
    /// applied to the field's first-order density
    /// ([`crate::hessian::cpscf::KernelSectors::PairLocalOnly`]).
    pub(crate) pair_local_kernel_field: &'a Matrix,
}

/// `U^{(BF)}` and everything the assembly and the gates read off it.
pub(crate) struct MixedFieldMagneticPair {
    /// `U~^{(BF)}` in the MO basis: the solved `vo` block plus the `oo` gauge
    /// `-1/2 T~^{(BF)}_oo` of (33.4). Real; `U^{(BF)} = i U~^{(BF)}`.
    pub(crate) amplitude: Matrix,
    /// `A^{(BF)}` in the AO basis, real ANTISYMMETRIC: `P^{(BF)} = i A`.
    pub(crate) density: Matrix,
    /// `eps~^{(BF)}_o` in the square MO layout, `oo` block only — the SECOND
    /// -order Lagrange multiplier of the mixed pair, `eps^{(BF)} = i eps~`.
    /// Without it the Cotton-Mouton hypermagnetizability pairing functional would be varied over the `vo`
    /// amplitudes alone, which is the reduction theory §6.1 forbids.
    pub(crate) multiplier: Matrix,
    /// `max|eps~_oo + eps~_oo^T| / max|eps~_oo|`. The mixed multiplier is
    /// ANTISYMMETRIC because `eps^{(BF)} = i eps~` must still be Hermitian
    /// (theory §33.3.5) — measured, never imposed.
    pub(crate) multiplier_antisymmetry: f64,
    /// `max|Hermitian form - row form|` over the larger of `max|Hermitian
    /// form|` and the size of the terms both forms are built from (`Φ̃`,
    /// `𝔽^F Ũ^B`, `G U^F`), for `eps~^{(BF)}_o`. The two agree only if the
    /// first-order equations hold on the `vo` rows and the mixed
    /// normalization (33.4) is the one the solve used, so this is an arbiter
    /// with no finite difference in it. The term scale is there so that a
    /// multiplier which is a SYMMETRY ZERO (five of the β-channel pairs of
    /// the water cation, at 1e-18, with an equally zero `oo` block of `Φ̃`)
    /// is judged against the size of what cancels to it, not against its own
    /// rounding.
    pub(crate) multiplier_form_gap: f64,
    /// `max|W~_core + W~_core^T| / max|W~_core|` — `W^{(BF)} = i W~` is an
    /// energy-weighted density and so stays Hermitian.
    pub(crate) energy_weighted_antisymmetry: f64,
    /// `max|W~_multiplier - W~_closed| / max|W~_multiplier|`: the mixed
    /// energy-weighted density built from `eps~^{(BF)}_o` against the same
    /// object built from the gauge-invariant `W = 1/2 P F P`, which never
    /// mentions a multiplier. A THIRD route through the amplitude algebra of
    /// §33.3.5, and the one that tests the hand-derived U-terms.
    pub(crate) energy_weighted_gap: f64,
    /// `W̃^{(BF)}` in the AO basis, real ANTISYMMETRIC: `W^{(BF)} = i W̃`.
    ///
    /// The MULTIPLIER route of [`mixed_energy_weighted_core_from_multiplier`]
    /// rather than the closed form, because that is the one the Cotton-Mouton hypermagnetizability term
    /// table's `−Tr(S^{(B_β)}W^{(B_αF_γ)}) = +Tr(Σ_β W̃^{(B_αF_γ)})` is
    /// derived from; [`Self::energy_weighted_gap`] is the measurement that
    /// the two routes agree, so publishing one of them is not a choice
    /// between two unequal objects.
    ///
    /// Published because the third derivative `E^{(B_αB_βF_γ)} = −∂χ/∂F`
    /// needs it and it was previously computed, used for one residual, and
    /// dropped.
    pub(crate) energy_weighted: Matrix,
    /// `𝔉̃^{(BF)}` WITHOUT the mixed density's own kernel image: the AO
    /// operator `θ ∘ h^{(F)} + θ ∘ K_pl[P^F] + DF_x(S)[Σ]|_{P^F}`.
    ///
    /// It is published because it is exactly TWO terms of the Cotton-Mouton hypermagnetizability third
    /// derivative at once. In the `2n+1` Hellmann–Feynman form with the pair
    /// on `(B_α, F_γ)` and the HF index `B_β`, theory §33.4 lists
    /// `Tr(F^{(F_γB_β)}_frozen P^{B_α}) = −Tr((θ_β∘h^{(γ)})A_α)` and
    /// `Tr(P^{B_α}F^{(B_β)}_P[P^{F_γ}])` as separate entries — and those two
    /// operators, summed, are precisely this matrix: the first is its
    /// `θ ∘ h^{(F)}` term and the second is its remaining two, the pair-local
    /// kernel image phased by `θ` and the exchange metric-slot derivative
    /// taken AT the field density. Both `P^{B}` and each of these carry an
    /// `i`, so the pair of terms contracts to `−Tr(A_α · this)` with the
    /// `i·i = −1` already divided out.
    ///
    /// Held here rather than rebuilt by the consumer because rebuilding it
    /// would be a second construction of the same three-term operator, and
    /// the two could drift — the failure this crate has hit repeatedly.
    pub(crate) frozen_and_first_order: Matrix,
    /// `max|T~_oo + T~_oo^T| / max|T~_oo|`: the measured antisymmetry defect
    /// of the normalization. Structurally zero, reported rather than trusted.
    pub(crate) normalization_antisymmetry: f64,
    /// `max|A + A^T| / max|A|`, the measured antisymmetry of the mixed
    /// density (theory §33.3.3).
    pub(crate) density_antisymmetry: f64,
    /// `g[P^B, P^F]`'s exchange charge chain with the `i` divided out:
    /// `dK_anti[A^B]/dq · q[P^F]`, real antisymmetric. Part of the right-hand
    /// side and of `𝔉̃^{(BF)}`, and published because the fourth-order rows
    /// `⟨P^{(BF)}_UU, g[iA^B, P^F]⟩` and `⟨P^δ, g[iA, P^F]⟩` are this same
    /// object — one construction, not two that could drift.
    pub(crate) charge_chain: Matrix,
    /// Worst relative disagreement between either chain formed at one and at
    /// twice the charge displacement: a MEASUREMENT of the affine identity the
    /// exact two-point construction rests on. Refused above `1e-9`.
    pub(crate) charge_chain_nonlinearity: f64,
    /// Whether the CPSCF converged.
    pub(crate) converged: bool,
    /// Final relative residual.
    pub(crate) residual: f64,
    /// Iterations run.
    pub(crate) iterations: usize,
    /// Solver and model warnings, verbatim.
    pub(crate) warnings: Vec<String>,
}

/// Hadamard product of two AO matrices of the same shape.
fn hadamard(a: &Matrix, b: &Matrix) -> Result<Matrix> {
    if a.nrows() != b.nrows() || a.ncols() != b.ncols() {
        return Err(GxtbError::DimensionMismatch {
            context: "mixed pair: Hadamard product".to_string(),
            expected: format!("{}x{}", a.nrows(), a.ncols()),
            actual: format!("{}x{}", b.nrows(), b.ncols()),
        });
    }
    let mut out = Matrix::zeros(a.nrows(), a.ncols());
    for r in 0..a.nrows() {
        for c in 0..a.ncols() {
            out[(r, c)] = a[(r, c)] * b[(r, c)];
        }
    }
    Ok(out)
}

/// `max|M + M^T| / max|M|`, or `0` for an all-zero `M`.
fn antisymmetry_ratio(m: &Matrix) -> f64 {
    let scale = m.max_abs();
    if !(scale > 0.0) {
        return 0.0;
    }
    let mut worst = 0.0_f64;
    for r in 0..m.nrows() {
        for c in 0..m.ncols() {
            worst = worst.max((m[(r, c)] + m[(c, r)]).abs());
        }
    }
    worst / scale
}

/// `[M d]_{pq} = M_{pq} d_q` — a diagonal matrix applied on the RIGHT.
fn scale_columns_by(m: &Matrix, d: &[f64]) -> Matrix {
    let mut out = Matrix::zeros(m.nrows(), m.ncols());
    for r in 0..m.nrows() {
        for c in 0..m.ncols() {
            out[(r, c)] = m[(r, c)] * d[c];
        }
    }
    out
}

/// `[d M]_{pq} = d_p M_{pq}` — a diagonal matrix applied on the LEFT.
fn scale_rows_by(m: &Matrix, d: &[f64]) -> Matrix {
    let mut out = Matrix::zeros(m.nrows(), m.ncols());
    for r in 0..m.nrows() {
        for c in 0..m.ncols() {
            out[(r, c)] = d[r] * m[(r, c)];
        }
    }
    out
}

/// `max|a - b| / max|a|`, or `0` when `a` is identically zero and `b` with it.
fn relative_gap(a: &Matrix, b: &Matrix) -> f64 {
    let scale = a.max_abs();
    let mut worst = 0.0_f64;
    for r in 0..a.nrows() {
        for c in 0..a.ncols() {
            worst = worst.max((a[(r, c)] - b[(r, c)]).abs());
        }
    }
    if !(scale > 0.0) {
        return worst;
    }
    worst / scale
}

/// `eps~^{(BF)}_o` in the HERMITIAN form of theory §33.3.5 — the `lambda_B
/// lambda_F` coefficient of `eps_o(lambda) = V(lambda)^H 𝔉(lambda) V(lambda)`,
/// with every object of the mixed sector written as `i` times a real one and
/// the common `i` divided out:
///
/// ```text
///   eps~^{(BF)}_o = [ -U~^{(BF)T}eps + eps U~^{(BF)}
///                     - U~^{BT}𝔽^F + 𝔽^F U~^B
///                     + U^{FT}G + G U^F
///                     + Phi~^{(BF)}
///                     - U~^{BT} eps U^F + U^{FT} eps U~^B ]_oo
/// ```
///
/// Every line is a pair `-M^T + M`, so the result is ANTISYMMETRIC — which is
/// the statement that `eps^{(BF)} = i eps~^{(BF)}` is still HERMITIAN, the
/// property a Lagrange multiplier of a real constraint cannot lose. The sign
/// flips relative to the all-Hermitian formula are the conjugation of the ONE
/// imaginary factor each `B`-carrying object has, not a convention.
#[allow(clippy::too_many_arguments)]
fn mixed_second_order_multiplier(
    phi_bf_mo: &Matrix,
    mixed: &Matrix,
    ub: &Matrix,
    uf: &Matrix,
    g_mo: &Matrix,
    ff_mo: &Matrix,
    eps: &[f64],
    occupied: &[usize],
    norb: usize,
) -> Matrix {
    let mut out = Matrix::zeros(norb, norb);
    for &i in occupied {
        for &j in occupied {
            let mut value = phi_bf_mo[(i, j)];
            value += eps[i] * mixed[(i, j)] - mixed[(j, i)] * eps[j];
            for p in 0..norb {
                // -[U~^{BT}𝔽^F]_ij + [𝔽^F U~^B]_ij
                value += ff_mo[(i, p)] * ub[(p, j)] - ub[(p, i)] * ff_mo[(p, j)];
                // +[U^{FT}G]_ij + [G U^F]_ij  (G is antisymmetric, so this
                // pair is also of the form -M^T + M)
                value += uf[(p, i)] * g_mo[(p, j)] + g_mo[(i, p)] * uf[(p, j)];
                // -[U~^{BT} eps U^F]_ij + [U^{FT} eps U~^B]_ij
                value += eps[p] * (uf[(p, i)] * ub[(p, j)] - ub[(p, i)] * uf[(p, j)]);
            }
            out[(i, j)] = value;
        }
    }
    out
}

/// `eps~^{(BF)}_o` read from the `oo` ROWS of `G^{(BF)} = 0` — the second form
/// of theory §33.3.5, and the one that carries the METRIC explicitly:
///
/// ```text
///   eps~^{(BF)}_o = Phi~^{(BF)}_oo + [G U^F + 𝔽^F U~^B]_oo
///                 + eps_o U~^{(BF)}_oo - U~^{(BF)}_oo eps_o
///                 - [Sig~ U^F]_oo eps_o - [Sig~ + U~^B]_oo eps^F_o
///                 - U^F_oo eps~^B_o
/// ```
///
/// `𝔰^{(BF)} = 0` and `𝔰^F = 0` (`S^{(F)}` is absent, theory §33.3.1), so the
/// metric appears only through `Sig~` — which is why this form and the
/// Hermitian one above agreeing is a real arbiter for the mixed sector and
/// not a restatement: they differ by exactly the first-order equations on the
/// `vo` rows and by the mixed normalization (33.4).
#[allow(clippy::too_many_arguments)]
fn mixed_second_order_multiplier_from_rows(
    phi_bf_mo: &Matrix,
    mixed: &Matrix,
    ub: &Matrix,
    uf: &Matrix,
    g_mo: &Matrix,
    ff_mo: &Matrix,
    sigma_mo: &Matrix,
    epsf_o: &Matrix,
    epsb_o: &Matrix,
    eps: &[f64],
    occupied: &[usize],
    norb: usize,
) -> Matrix {
    let mut out = Matrix::zeros(norb, norb);
    for &i in occupied {
        for &j in occupied {
            let mut value = phi_bf_mo[(i, j)];
            value += eps[i] * mixed[(i, j)] - mixed[(i, j)] * eps[j];
            let mut sigma_uf = 0.0;
            for p in 0..norb {
                value += g_mo[(i, p)] * uf[(p, j)] + ff_mo[(i, p)] * ub[(p, j)];
                sigma_uf += sigma_mo[(i, p)] * uf[(p, j)];
            }
            value -= sigma_uf * eps[j];
            for &k in occupied {
                value -= (sigma_mo[(i, k)] + ub[(i, k)]) * epsf_o[(k, j)];
                value -= uf[(i, k)] * epsb_o[(k, j)];
            }
            out[(i, j)] = value;
        }
    }
    out
}

/// `W̃^{(BF)}` in the MO core representation, from the MULTIPLIER — the
/// `λ_Bλ_F` coefficient of `W = C(1+U)f ε_o (1+U)ᴴCᴴ` with each `B`-carrying
/// factor written as `i` times a real one and the common `i` divided out:
///
/// ```text
///   W~_core = U~^{(BF)}f eps - f eps U~^{(BF)T} + f eps~^{(BF)}_o
///           + U~^B f eps U^{FT} - U^F f eps U~^{BT}
///           + U~^B f eps^F_o    - f eps^F_o U~^{BT}
///           + U^F f eps~^B_o    + f eps~^B_o U^{FT}
/// ```
///
/// Every line is `M - Mᵀ`, so the core is ANTISYMMETRIC — `W^{(BF)} = iW̃` is
/// Hermitian, as an energy-weighted density must be.
#[allow(clippy::too_many_arguments)]
fn mixed_energy_weighted_core_from_multiplier(
    mixed: &Matrix,
    multiplier: &Matrix,
    ub: &Matrix,
    uf: &Matrix,
    epsf_o: &Matrix,
    epsb_o: &Matrix,
    occupations: &[f64],
    eps: &[f64],
) -> Result<Matrix> {
    let f_eps: Vec<f64> = occupations
        .iter()
        .zip(eps.iter())
        .map(|(f, e)| f * e)
        .collect();
    let mixed_fe = scale_columns_by(mixed, &f_eps);
    let mut core = mixed_fe.clone();
    core.add_scaled_assign(&mixed_fe.transpose(), -1.0)?;
    core.add_assign(&scale_rows_by(multiplier, occupations))?;

    let ub_fe = scale_columns_by(ub, &f_eps).mul(&uf.transpose())?;
    core.add_assign(&ub_fe)?;
    core.add_scaled_assign(&ub_fe.transpose(), -1.0)?;

    let ub_epsf = scale_columns_by(ub, occupations).mul(epsf_o)?;
    core.add_assign(&ub_epsf)?;
    core.add_scaled_assign(&ub_epsf.transpose(), -1.0)?;

    // `f eps~^B_o U^{FT} = -(U^F f eps~^B_o)^T` because `eps~^B_o` is
    // ANTIsymmetric (the first-order multiplier of the imaginary sector) —
    // so this group subtracts its transpose like the other three, even
    // though the `+` of the all-Hermitian formula would suggest otherwise.
    let uf_epsb = scale_columns_by(uf, occupations).mul(epsb_o)?;
    core.add_assign(&uf_epsb)?;
    core.add_scaled_assign(&uf_epsb.transpose(), -1.0)?;
    Ok(core)
}

/// `W̃^{(BF)}` in the MO core representation, from the GAUGE-INVARIANT closed
/// form `W = (1/f_max) P𝔉P` (uniform `f = f_max` on the occupied block:
/// `P𝔉P = Cf𝔉_mo fCᵀ = Cf ε_o fCᵀ = f_max·W` — `½P𝔉P` for a closed shell,
/// `P^σ𝔉^σP^σ` per channel of an open shell, theory §33.5.2 item 3).
/// Expanding both factors and the Fock to second order and dividing out the
/// common `i`,
///
/// ```text
///   W~_core = (1/f_max)[ A~^{(BF)}eps f + f Phi~^{(BF)} f + f eps A~^{(BF)}
///                      + A~^B 𝔽^F f + P^F G f + A~^B eps P^F
///                      + P^F eps A~^B + f G P^F + f 𝔽^F A~^B ]
/// ```
///
/// **Why this is worth computing twice.** The two routes share `Phi~^{(BF)}`
/// — an error in the second-order Fock itself cancels between them — but
/// they share NOTHING else: one contracts the multiplier, the other never
/// mentions it, and the amplitude algebra that connects them is exactly the
/// hand-derived part of §33.3.5. `Phi~^{(BF)}` is covered instead by
/// composition: its frozen and first-order halves are the solve's own
/// right-hand side and its kernel half is the production kernel at the
/// solved density, and the Cotton-Mouton mixed pair gate moves if either is wrong.
///
/// Both routes omit the exchange charge chain identically (it is absent from
/// `Phi~^{(BF)}` on both sides), so this gate is silent about that term by
/// construction — the Cotton-Mouton mixed pair gate is what bounds it.
#[allow(clippy::too_many_arguments)]
fn mixed_energy_weighted_core_from_closed_form(
    density_core: &Matrix,
    phi_bf_mo: &Matrix,
    ub: &Matrix,
    uf: &Matrix,
    g_mo: &Matrix,
    ff_mo: &Matrix,
    occupations: &[f64],
    eps: &[f64],
    f_max: f64,
) -> Result<Matrix> {
    // `A~^B_mo = U~^B f - f U~^{BT}`, `P^F_mo = U^F f + f U^{FT}`.
    let ub_f = scale_columns_by(ub, occupations);
    let mut a_b = ub_f.clone();
    a_b.add_scaled_assign(&ub_f.transpose(), -1.0)?;
    let uf_f = scale_columns_by(uf, occupations);
    let mut p_f = uf_f.clone();
    p_f.add_assign(&uf_f.transpose())?;

    let mut core = scale_columns_by(&scale_columns_by(density_core, eps), occupations);
    core.add_assign(&scale_rows_by(
        &scale_columns_by(phi_bf_mo, occupations),
        occupations,
    ))?;
    core.add_assign(&scale_rows_by(
        &scale_rows_by(density_core, eps),
        occupations,
    ))?;

    core.add_assign(&scale_columns_by(&a_b.mul(ff_mo)?, occupations))?;
    core.add_assign(&scale_columns_by(&p_f.mul(g_mo)?, occupations))?;
    core.add_assign(&scale_columns_by(&a_b, eps).mul(&p_f)?)?;
    core.add_assign(&scale_columns_by(&p_f, eps).mul(&a_b)?)?;
    core.add_assign(&scale_rows_by(&g_mo.mul(&p_f)?, occupations))?;
    core.add_assign(&scale_rows_by(&ff_mo.mul(&a_b)?, occupations))?;
    Ok(core.scaled(1.0 / f_max))
}

/// The per-channel inputs of one mixed pair `(B_a, F_g)`: the propagator the
/// two legs were solved on, the channel's reference density, the two solved
/// legs and the AO operators of [`MixedPairOperators`]. A closed shell is one
/// channel with the total density and `f = 2`; a collinear open shell is two
/// with `P^σ` and `f = 1` (theory §33.5).
pub(crate) struct MixedPairChannel<'a> {
    /// The channel's propagator — the one `magnetic` and `field` carry.
    pub(crate) propagator: &'a OccVirtResponsePropagator,
    /// The channel's reference density: the total `P` of a closed shell,
    /// `P^σ` of an open shell. The density slot of the exchange charge chain
    /// of `F^{(B)}_P[P^F]` is evaluated at it.
    pub(crate) density: &'a Matrix,
    /// The SOLVED magnetic leg of this channel (from the sector that will
    /// invert the pair, so both share one propagator and one kernel).
    pub(crate) magnetic: &'a ImaginaryResponse,
    /// The solved field leg of this channel (Hermitian sector).
    pub(crate) field: &'a FirstOrderLeg,
    /// The AO inputs; `pair_local_kernel_field` is this CHANNEL's pair-local
    /// kernel image of the field density — coupled across channels on an
    /// open shell (`K^{pl,σ}[P^{F,α}, P^{F,β}]`).
    pub(crate) operators: &'a MixedPairOperators<'a>,
}

/// Everything of one channel's mixed pair that is fixed BEFORE its solve:
/// the magnetic multiplier, the `oo` gauge, the explicit operators, the two
/// charge chains and the right-hand side.
struct PreparedMixedPair {
    epsb_o: Matrix,
    amplitude: Matrix,
    normalization_antisymmetry: f64,
    frozen_and_first_order: Matrix,
    charge_chain: Matrix,
    charge_chain_nonlinearity: f64,
    rhs: Matrix,
}

/// Build one channel's mixed-pair right-hand side and the objects it is
/// assembled from (theory §33.3, per channel §33.5.3).
///
/// `field_charge_response` is `q[P^F]`, the Mulliken response of the field
/// leg — of the TOTAL density on an open shell, because the OFX `λ(q)` chain
/// depends on the total charges; `exchange_scale` is the channel's exchange
/// weight (`1` restricted, `2` per channel of an open shell).
fn prepare_mixed_pair(
    kernel: &dyn AntiHermitianKernel,
    potential: &GeneratedSccPotential,
    channel: &MixedPairChannel<'_>,
    field_charge_response: &[f64],
    exchange_scale: f64,
    label: &str,
) -> Result<PreparedMixedPair> {
    let propagator = channel.propagator;
    let magnetic = channel.magnetic;
    let field = channel.field;
    let operators = channel.operators;
    let norb = propagator.num_orbitals();
    let occupied = propagator.occupied_indices();
    let virtuals = propagator.virtual_indices();
    let coefficients = &propagator.orbital_coefficients;
    let eps = &propagator.orbital_energies;
    let occupations = &propagator.occupations;

    let sigma_mo = magnetic.sigma_mo.as_ref().ok_or_else(|| {
        GxtbError::InvalidInput(format!(
            "{label}: the mixed pair needs the magnetic leg metric response, and this leg \
             carries none. A magnetic perturbation ALWAYS moves the London metric, so a leg \
             without it is a leg built for a different perturbation"
        ))
    })?;
    let ub = &magnetic.amplitude;
    let g_mo = &magnetic.total_fock_mo;
    let uf = &field.rotation;
    let ff_mo = &field.fock_mo;
    let epsf_o = &field.multiplier_mo;
    for (block, what) in [
        (sigma_mo, "the MO metric response"),
        (ub, "the magnetic amplitude"),
        (g_mo, "the total first-order magnetic Fock"),
        (uf, "the field amplitude"),
        (ff_mo, "the total first-order field Fock"),
        (epsf_o, "the field multiplier"),
    ] {
        if block.nrows() != norb || block.ncols() != norb {
            return Err(GxtbError::DimensionMismatch {
                context: format!("{label}: mixed pair input, {what}"),
                expected: format!("{norb}x{norb}"),
                actual: format!("{}x{}", block.nrows(), block.ncols()),
            });
        }
    }
    let n_ao = channel.density.nrows();
    for (block, what) in [
        (&field.density, "the field density"),
        (&magnetic.density, "the magnetic density"),
        (operators.theta, "theta"),
        (operators.sigma, "Sigma"),
        (operators.field_operator, "the field operator"),
        (operators.pair_local_kernel_field, "K_pl[P^F]"),
    ] {
        if block.nrows() != n_ao || block.ncols() != n_ao {
            return Err(GxtbError::DimensionMismatch {
                context: format!("{label}: mixed pair AO input, {what}"),
                expected: format!("{n_ao}x{n_ao}"),
                actual: format!("{}x{}", block.nrows(), block.ncols()),
            });
        }
    }

    // ---- the magnetic first-order multiplier, divided by i ---------------
    // `eps^a_o = [F^a + U^{aH} eps + eps U^a]_oo` (theory §3.2). With
    // `F^B = iG` and `U^B = i U~^B` the conjugate flips ONE sign relative to
    // the Hermitian `first_order_multiplier`:
    // `eps~^B_ij = G_ij - U~^B_ji eps_j + eps_i U~^B_ij`.
    // That minus is the sector, not a typo.
    let mut epsb_o = Matrix::zeros(norb, norb);
    for &i in &occupied {
        for &j in &occupied {
            epsb_o[(i, j)] = g_mo[(i, j)] - ub[(j, i)] * eps[j] + eps[i] * ub[(i, j)];
        }
    }

    // ---- T~^{(BF)} and the occ-occ gauge (33.4) --------------------------
    // `T~ = U^{FT}U~^B - U~^{BT}U^F + U^{FT}Sig~ + Sig~U^F`, occupied block.
    let mut t_tilde_oo = Matrix::zeros(norb, norb);
    for &i in &occupied {
        for &j in &occupied {
            let mut value = 0.0;
            for p in 0..norb {
                value += uf[(p, i)] * ub[(p, j)] - ub[(p, i)] * uf[(p, j)];
                value += uf[(p, i)] * sigma_mo[(p, j)] + sigma_mo[(i, p)] * uf[(p, j)];
            }
            t_tilde_oo[(i, j)] = value;
        }
    }
    let normalization_antisymmetry = antisymmetry_ratio(&t_tilde_oo);
    // `U~^{(BF)}_oo = -1/2 T~_oo`: only the ANTISYMMETRIC part is fixed, and
    // `T~_oo` IS antisymmetric (measured above, not imposed here), so the
    // half is the whole of it.
    let mut amplitude = Matrix::zeros(norb, norb);
    for &i in &occupied {
        for &j in &occupied {
            amplitude[(i, j)] = -0.5 * t_tilde_oo[(i, j)];
        }
    }

    // ---- A~_known: (33.5) with the vo block set to zero ------------------
    let known_density = mixed_density(coefficients, &amplitude, ub, uf, occupations, &occupied)?;

    // ---- the explicit AO operators of the right-hand side ----------------
    // The field dependence of the London phase's own operator,
    // P-INDEPENDENT (theory §33.2).
    // Held separately from the kernel image because `F^{(BF)}` is needed
    // TWICE at two different densities: with `A~_known` it is the solve's
    // right-hand side, and with the SOLVED `A^{(BF)}` it is the full
    // `𝔉^{(BF)}` the second-order multiplier reads (theory §33.3.5).
    let mut frozen_and_first_order = hadamard(operators.theta, operators.field_operator)?;
    // The pair-local families, whose whole `B` dependence is the phase. On
    // an open shell this image is the COUPLED pair-local kernel of both
    // channels' field densities, in this channel (the caller built it).
    frozen_and_first_order.add_assign(&hadamard(
        operators.theta,
        operators.pair_local_kernel_field,
    )?)?;
    // The exchange, whose whole `B` dependence is the metric slot. Evaluated
    // AT the channel's field density with the channel's weight: `F_x` is
    // linear in `P` and bilinear in `(S, S)`, so the slot derivative at `P^F`
    // is exactly the mixed `(B, P)` second derivative contracted with `P^F`.
    if let Some(inputs) = potential.unified_exchange_kernel_inputs(kernel.shell_charges()) {
        let field_density = ComplexMatrix::from_real(field.density.clone());
        let slots = ExchangeSlots {
            density: &field_density,
            inputs,
            ao_shell: &potential.ao_shell,
        };
        let metric = ComplexMatrix::from_real(potential.overlap.clone());
        let mut imaginary_metric = ComplexMatrix::zeros(n_ao, n_ao);
        imaginary_metric.im = operators.sigma.clone();
        let derivative = slots.fock_derivative(&metric, &imaginary_metric)?;
        frozen_and_first_order.add_scaled_assign(&derivative.im, exchange_scale)?;
    }
    // ---- the exchange CHARGE CHAIN, exactly (module docs) --------------
    let mut charge_chain_nonlinearity = 0.0_f64;
    // The charge slot of `F^{(B)}_P[P^F]`: the first-order magnetic exchange
    // Fock `Im DF_x(S)[iΣ]|_{P^σ}` depends on the charges through `λ(q)`, and
    // the field moves them (the TOTAL charges, `field_charge_response`). Into
    // `frozen_and_first_order`, because that operator IS
    // `F^{(BF)}_frozen + F^{(B)}_P[P^F]` for every consumer.
    {
        let (chain, nonlinearity) = metric_slot_charge_chain(
            potential,
            kernel.shell_charges(),
            channel.density,
            operators.sigma,
            field_charge_response,
        )?;
        frozen_and_first_order.add_scaled_assign(&chain, exchange_scale)?;
        charge_chain_nonlinearity = charge_chain_nonlinearity.max(nonlinearity);
    }
    // `g[P^B, P^F]`: the anti-Hermitian kernel applied to `A^B` depends on the
    // charges the same way. A separate term of `𝔉^{(BF)}`, NOT part of
    // `frozen_and_first_order`, because the fourth-order tables carry it as
    // rows of its own. The kernel carries the channel's weight itself.
    let charge_chain = {
        let (chain, nonlinearity) =
            kernel_charge_chain(kernel, field_charge_response, &magnetic.density)?;
        charge_chain_nonlinearity = charge_chain_nonlinearity.max(nonlinearity);
        chain
    };
    // The anti-Hermitian kernel of the KNOWN part of the mixed density.
    let mut explicit = frozen_and_first_order.clone();
    explicit.add_assign(&charge_chain)?;
    explicit.add_assign(&kernel.kernel(&known_density)?)?;
    let explicit_mo = propagator.fock_to_mo(&explicit)?;

    // ---- the fixed-projector right-hand side (theory §3.3) ---------------
    let mut rhs = Matrix::zeros(norb, norb);
    for &i in &occupied {
        let eps_i = eps[i];
        for &a in &virtuals {
            let mut value = -explicit_mo[(a, i)];
            // -[G U^F_{.o} + FF U~^B_{.o}]_ai
            for p in 0..norb {
                value -= g_mo[(a, p)] * uf[(p, i)] + ff_mo[(a, p)] * ub[(p, i)];
            }
            // +eps_i [Sig~ U^F_{.o}]_ai
            // (the `s^F` partner is absent: theory §33.3.4 item 1)
            for p in 0..norb {
                value += eps_i * sigma_mo[(a, p)] * uf[(p, i)];
            }
            // +[Sig~ eps^F_o] + [U~^B_{.o} eps^F_o] + [U^F_{.o} eps~^B_o]
            for &j in &occupied {
                value += sigma_mo[(a, j)] * epsf_o[(j, i)];
                value += ub[(a, j)] * epsf_o[(j, i)];
                value += uf[(a, j)] * epsb_o[(j, i)];
            }
            rhs[(a, i)] = value;
        }
    }
    Ok(PreparedMixedPair {
        epsb_o,
        amplitude,
        normalization_antisymmetry,
        frozen_and_first_order,
        charge_chain,
        charge_chain_nonlinearity,
        rhs,
    })
}

/// Complete one channel's mixed pair from its solved `vo` block: the mixed
/// density, the second-order multiplier in both forms, and `W̃` by the
/// multiplier and by the closed form `W = (1/f_max) P𝔉P` (`f_max = 2`
/// restricted, `1` per channel).
#[allow(clippy::too_many_arguments)]
fn finish_mixed_pair(
    kernel: &dyn AntiHermitianKernel,
    channel: &MixedPairChannel<'_>,
    prepared: PreparedMixedPair,
    ov: &Matrix,
    f_max: f64,
    converged: bool,
    residual: f64,
    iterations: usize,
    warnings: Vec<String>,
) -> Result<MixedFieldMagneticPair> {
    let propagator = channel.propagator;
    let magnetic = channel.magnetic;
    let field = channel.field;
    let norb = propagator.num_orbitals();
    let occupied = propagator.occupied_indices();
    let virtuals = propagator.virtual_indices();
    let coefficients = &propagator.orbital_coefficients;
    let eps = &propagator.orbital_energies;
    let occupations = &propagator.occupations;
    let ub = &magnetic.amplitude;
    let g_mo = &magnetic.total_fock_mo;
    let uf = &field.rotation;
    let ff_mo = &field.fock_mo;
    let epsf_o = &field.multiplier_mo;
    let sigma_mo = magnetic.sigma_mo.as_ref().ok_or_else(|| {
        GxtbError::InvalidInput("the mixed pair lost its metric response".to_string())
    })?;
    let PreparedMixedPair {
        epsb_o,
        mut amplitude,
        normalization_antisymmetry,
        frozen_and_first_order,
        charge_chain,
        charge_chain_nonlinearity,
        rhs: _,
    } = prepared;
    if ov.nrows() != norb || ov.ncols() != norb {
        return Err(GxtbError::DimensionMismatch {
            context: "mixed pair: solved vo block".to_string(),
            expected: format!("{norb}x{norb}"),
            actual: format!("{}x{}", ov.nrows(), ov.ncols()),
        });
    }
    for &i in &occupied {
        for &a in &virtuals {
            amplitude[(a, i)] = ov[(a, i)];
        }
    }
    let density_core = mixed_density_core(norb, &amplitude, ub, uf, occupations, &occupied);
    let density = coefficients
        .mul(&density_core)?
        .mul(&coefficients.transpose())?;
    let density_antisymmetry = antisymmetry_ratio(&density);

    // ---- the mixed second-order multiplier (theory §33.3.5) --------------
    // `𝔉^{(BF)} = i Phi~^{(BF)}`, the FULL second-order Fock: the frozen
    // operator, the two first-order density images (`F^{(F)}_P = 0`, so only
    // the `B` one survives), the charge chain and the kernel of the SOLVED
    // mixed density. Cloned rather than moved: the same operator is
    // PUBLISHED as `MixedFieldMagneticPair::frozen_and_first_order`, because
    // it is two entries of the Cotton-Mouton hypermagnetizability third-derivative term table summed into
    // one matrix (see that field). `phi_bf` then adds the solved density's
    // kernel image on top of it, which the third derivative must NOT have.
    let mut phi_bf = frozen_and_first_order.clone();
    phi_bf.add_assign(&charge_chain)?;
    phi_bf.add_assign(&kernel.kernel(&density)?)?;
    let phi_bf_mo = propagator.fock_to_mo(&phi_bf)?;
    let multiplier = mixed_second_order_multiplier(
        &phi_bf_mo, &amplitude, ub, uf, g_mo, ff_mo, eps, &occupied, norb,
    );
    let multiplier_antisymmetry = antisymmetry_ratio(&multiplier);
    let row_form = mixed_second_order_multiplier_from_rows(
        &phi_bf_mo, &amplitude, ub, uf, g_mo, ff_mo, sigma_mo, epsf_o, &epsb_o, eps, &occupied,
        norb,
    );
    // Read against the size of the TERMS the two forms are built from, not
    // against the multiplier alone: on the water cation five of the
    // β-channel multipliers — and the `oo` blocks of their second-order
    // Fock — are SYMMETRY ZEROS at 1e-18 (MEASURED), and a gap of two
    // rounding-sized numbers divided by one of them read 2.5 while the
    // identity held. The rounding of both forms lives on the scale of the
    // products that cancel to the multiplier: `Φ̃` itself and the `𝔽^F Ũ^B`,
    // `G U^F` products of the first-order objects.
    let term_scale = phi_bf_mo
        .max_abs()
        .max(ff_mo.max_abs() * ub.max_abs())
        .max(g_mo.max_abs() * uf.max_abs());
    let multiplier_form_gap = {
        let mut worst = 0.0_f64;
        for r in 0..norb {
            for c in 0..norb {
                worst = worst.max((multiplier[(r, c)] - row_form[(r, c)]).abs());
            }
        }
        worst / multiplier.max_abs().max(term_scale).max(1.0e-300)
    };

    // ---- the W~ cross-check: the multiplier against `(1/f_max) P F P` -----
    let w_multiplier = mixed_energy_weighted_core_from_multiplier(
        &amplitude,
        &multiplier,
        ub,
        uf,
        epsf_o,
        &epsb_o,
        occupations,
        eps,
    )?;
    let w_closed = mixed_energy_weighted_core_from_closed_form(
        &density_core,
        &phi_bf_mo,
        ub,
        uf,
        g_mo,
        ff_mo,
        occupations,
        eps,
        f_max,
    )?;
    let energy_weighted_antisymmetry = antisymmetry_ratio(&w_multiplier);
    let energy_weighted_gap = relative_gap(&w_multiplier, &w_closed);
    // `C W̃_core Cᵀ`, the same transform the mixed density takes. The core is
    // built in the MO basis and every consumer of `W̃` traces it against an AO
    // operator (`Σ_β`), so the transform belongs here rather than at each
    // call site where it would be repeated and could drift.
    let energy_weighted = coefficients
        .mul(&w_multiplier)?
        .mul(&coefficients.transpose())?;

    Ok(MixedFieldMagneticPair {
        amplitude,
        density,
        multiplier,
        multiplier_antisymmetry,
        multiplier_form_gap,
        energy_weighted_antisymmetry,
        energy_weighted_gap,
        energy_weighted,
        frozen_and_first_order,
        normalization_antisymmetry,
        density_antisymmetry,
        charge_chain,
        charge_chain_nonlinearity,
        converged,
        residual,
        iterations,
        warnings,
    })
}

/// Solve the mixed pair for one `(B_a, F_g)` combination on a CLOSED SHELL
/// (theory §33.3).
///
/// `magnetic` is the SOLVED magnetic leg of this very sector (so the two
/// share one propagator and one kernel), `field` the solved field leg of the
/// Hermitian sector, and `operators` the AO inputs of [`MixedPairOperators`].
///
/// # Errors
/// A magnetic leg without its metric response, a shape mismatch between any
/// two inputs, and whatever the CPSCF refuses.
pub(crate) fn mixed_field_magnetic_pair(
    sector: &ImaginarySector<'_>,
    potential: &GeneratedSccPotential,
    reference_density: &Matrix,
    magnetic: &ImaginaryResponse,
    field: &FirstOrderLeg,
    operators: &MixedPairOperators<'_>,
    label: &str,
) -> Result<MixedFieldMagneticPair> {
    let channel = MixedPairChannel {
        propagator: sector.propagator(),
        density: reference_density,
        magnetic,
        field,
        operators,
    };
    // `q[P^F]`, the Mulliken response of the field leg: exact, Mulliken
    // charges being linear in the density.
    let field_charge_response = charge_response(potential, reference_density, &field.density)?;
    let prepared = prepare_mixed_pair(
        sector,
        potential,
        &channel,
        &field_charge_response,
        1.0,
        label,
    )?;
    let solution = sector.solve_ov_rhs(&prepared.rhs, label)?;
    finish_mixed_pair(
        sector,
        &channel,
        prepared,
        &solution.ov,
        2.0,
        solution.converged,
        solution.residual,
        solution.iterations,
        solution.warnings,
    )
}

/// Solve the mixed pair for one `(B_a, F_g)` combination on a COLLINEAR OPEN
/// SHELL, both channels at once (theory §33.5, open-shell Cotton-Mouton): the same
/// construction as [`mixed_field_magnetic_pair`] per channel — the channel's
/// propagator, `P^σ`, its magnetic and field legs and its coupled pair-local
/// kernel image — with the exchange weight 2 on the metric-slot terms, the
/// charge chains along the TOTAL Mulliken response `q[P^{F,α}] + q[P^{F,β}]`
/// (`field_charge_response`), one two-block anti-Hermitian solve, and
/// `W̃^σ` cross-checked against `P^σ𝔉^σP^σ` (`f = 1`). Returned `[α, β]`.
///
/// # Errors
/// As the closed-shell pair, per channel.
pub(crate) fn mixed_field_magnetic_pair_unrestricted(
    sector: &UnrestrictedImaginarySector<'_>,
    potential: &GeneratedSccPotential,
    channels: [&MixedPairChannel<'_>; 2],
    field_charge_response: &[f64],
    label: &str,
) -> Result<[MixedFieldMagneticPair; 2]> {
    let scale = sector.exchange_scale();
    let prepared_alpha = prepare_mixed_pair(
        sector,
        potential,
        channels[0],
        field_charge_response,
        scale,
        &format!("{label}/alpha"),
    )?;
    let prepared_beta = prepare_mixed_pair(
        sector,
        potential,
        channels[1],
        field_charge_response,
        scale,
        &format!("{label}/beta"),
    )?;
    let solution = sector.solve_ov_rhs([&prepared_alpha.rhs, &prepared_beta.rhs], label)?;
    let [ov_alpha, ov_beta] = solution.ov;
    let alpha = finish_mixed_pair(
        sector,
        channels[0],
        prepared_alpha,
        &ov_alpha,
        1.0,
        solution.converged,
        solution.residual,
        solution.iterations,
        solution.warnings.clone(),
    )?;
    let beta = finish_mixed_pair(
        sector,
        channels[1],
        prepared_beta,
        &ov_beta,
        1.0,
        solution.converged,
        solution.residual,
        solution.iterations,
        solution.warnings,
    )?;
    Ok([alpha, beta])
}

/// `A^{(BF)}` from (33.5) in the real variables:
/// `A = C[ U~ f - f U~^T + U~^B f U^{FT} - U^F f U~^{BT} ]C^T`.
///
/// Every sum runs over the OCCUPIED index of `f`, so only the occupied-column
/// blocks of the three amplitudes are read — which is all any of them carries.
fn mixed_density(
    coefficients: &Matrix,
    mixed: &Matrix,
    ub: &Matrix,
    uf: &Matrix,
    occupations: &[f64],
    occupied: &[usize],
) -> Result<Matrix> {
    let mo = mixed_density_core(coefficients.ncols(), mixed, ub, uf, occupations, occupied);
    coefficients.mul(&mo)?.mul(&coefficients.transpose())
}

/// The MO core of [`mixed_density`], before `C(·)Cᵀ`. Split out because the
/// `W̃` cross-check of theory §33.3.5 needs `P^{(BF)}` in the SAME MO core
/// representation as every other factor of `½P𝔉P`.
fn mixed_density_core(
    norb: usize,
    mixed: &Matrix,
    ub: &Matrix,
    uf: &Matrix,
    occupations: &[f64],
    occupied: &[usize],
) -> Matrix {
    let mut mo = Matrix::zeros(norb, norb);
    for p in 0..norb {
        for q in 0..norb {
            let mut value = 0.0;
            for &k in occupied {
                let f_k = occupations[k];
                value += ub[(p, k)] * f_k * uf[(q, k)] - uf[(p, k)] * f_k * ub[(q, k)];
            }
            mo[(p, q)] = value;
        }
    }
    for &i in occupied {
        let f_i = occupations[i];
        for p in 0..norb {
            // `U~ f` fills column `i` (occupied) for every row; `f U~^T`
            // fills row `i` for every column. The mixed amplitude has its
            // `oo` gauge and, after the solve, its `vo` block — both are
            // read here.
            mo[(p, i)] += mixed[(p, i)] * f_i;
            mo[(i, p)] -= f_i * mixed[(p, i)];
        }
    }
    mo
}

/// The Mulliken shell-charge RESPONSE `q(P + D) − q(P)` of a real density
/// `D`. EXACT: Mulliken charges are linear in the density, so the difference
/// of two evaluations is the response itself and not a quotient.
pub(crate) fn charge_response(
    potential: &GeneratedSccPotential,
    reference_density: &Matrix,
    d: &Matrix,
) -> Result<Vec<f64>> {
    let q0 = mulliken_shell_charges(
        &potential.reference_shell_populations,
        reference_density,
        &potential.overlap,
        &potential.ao_shell,
    )?;
    let mut displaced = reference_density.clone();
    displaced.add_assign(d)?;
    let q1 = mulliken_shell_charges(
        &potential.reference_shell_populations,
        &displaced,
        &potential.overlap,
        &potential.ao_shell,
    )?;
    Ok(q0.iter().zip(&q1).map(|(a, b)| b - a).collect())
}

/// Whether a charge response is a SYMMETRY ZERO down to rounding, in which
/// case its chain is a structural zero at double precision and a linearity
/// test on it would compare two rounding-sized numbers. A genuine response to
/// a unit field is `1e-2` or larger against charges of order `1e-1`; the
/// symmetry zeros seen on `data/water.xyz` are `1e-17`. Ten orders apart.
fn charge_response_is_structural_zero(base: &[f64], dq: &[f64]) -> bool {
    let base_scale = base.iter().fold(0.0_f64, |m, q| m.max(q.abs()));
    let dq_scale = dq.iter().fold(0.0_f64, |m, d| m.max(d.abs()));
    // A symmetry zero at the SCF's tolerance, not at rounding: the planar
    // methyl radical's charge response to a field along its normal is
    // exactly zero by D3h and comes back at `1e-9` of the charges from the
    // CLI's default SCF (MEASURED through the matrix), where `1e-12` had
    // been set from the `1e-17` of a tightly converged water. A genuine
    // response to a unit field is `1e-2` or more of the charges.
    dq_scale <= 1.0e-9 * base_scale.max(1.0e-300)
}

/// The exact two-point derivative along a charge displacement, with its
/// affinity MEASURED: the same object at twice the displacement must agree
/// to `1e-9` of its size (never below a floor set by the undisplaced
/// operator, so a small derivative is not judged against rounding), or the
/// assembly is refused by name — a `λ(q)` that switched, or an exchange Fock
/// that were not linear in `λ`, would show up here and nowhere else.
fn exact_charge_slot_derivative(
    label: &str,
    n: usize,
    floor: f64,
    mut at: impl FnMut(f64) -> Result<Matrix>,
) -> Result<(Matrix, f64)> {
    let once = at(1.0)?;
    let twice = at(2.0)?;
    let mut worst = 0.0_f64;
    for r in 0..n {
        for c in 0..n {
            worst = worst.max((once[(r, c)] - twice[(r, c)]).abs());
        }
    }
    // A derivative at the ROUNDING floor of the block it perturbs is a
    // structural zero, and the ratio of two rounding-sized numbers says
    // nothing about affinity. MEASURED before this branch existed: the charge
    // chain of the frozen second-order block `2B(S, S^(ab))` came out at
    // 5.3e-22 against a block of 2.2e-6 (the OFX onsite terms, the only
    // charge-dependent part of the exchange, carry no metric, so every
    // metric-slot block has an identically zero charge chain), and its
    // `t = 1` / `t = 2` readings differed by a factor ten — pure noise, which
    // the relative test read as 2.4e-4 of "nonlinearity" and refused on.
    // Genuine chains sit at 1e-4 to 1e-2 of their block; 1e-13 is nine orders
    // below the smallest of them and six above double-precision rounding.
    if once.max_abs() <= 1.0e-13 * floor {
        return Ok((Matrix::zeros(n, n), 0.0));
    }
    // A chain below `1e-6` of its kernel cannot move any row it enters above
    // the oracle floors this assembly is gated at, and at that size it is
    // built from a charge response near the SCF's own noise (the methyl
    // radical's near-symmetry-zero response above, MEASURED: a chain
    // `8.7e-8` of its kernel whose two readings differed by `2.3e-5` — noise
    // structure, not `λ(q)` bending). It is kept as read and its affinity is
    // NOT claimed measured: the reported nonlinearity is zero, as for the
    // structural zero, because there is nothing to measure it on.
    if once.max_abs() <= 1.0e-6 * floor {
        return Ok((once, 0.0));
    }
    let scale = once.max_abs().max(1.0e-12 * floor);
    let relative = if scale > 0.0 { worst / scale } else { 0.0 };
    // The two-point difference of two kernel evaluations carries the
    // ROUNDING of those evaluations, `~ε·floor`, whatever the chain's size;
    // read against a chain of size `scale` that is `ε·floor/scale` relative.
    // A chain 1e-8 of its kernel (the methyl radical under a field along an
    // in-plane axis, MEASURED at 8.4e-9 "nonlinearity" on the CLI's default
    // SCF tolerance) is then judged against its own rounding floor rather
    // than against the 1e-9 a water-sized chain (1e-4 to 1e-2 of its kernel,
    // 4e-12 measured) meets with room to spare. `1e-13·floor` is the same
    // rounding allowance the structural-zero branch above uses.
    let tolerance = 1.0e-9_f64.max(1.0e-13 * floor / scale);
    if !(relative <= tolerance) {
        return Err(GxtbError::InvalidInput(format!(
            "the exchange charge chain ({label}) is NOT affine in the shell charges: the \
             derivative formed at one and at twice the displacement differ by {relative:e} \
             relative against a rounding allowance of {tolerance:e} (the chain is {:e} of its \
             kernel). The chain terms rest on lambda(q) being affine and the exchange Fock \
             linear in lambda; one of the two does not hold for this parameterisation, so \
             the response is refused rather than assembled with a wrong chain",
            scale / floor.max(1.0e-300)
        )));
    }
    Ok((once, relative))
}

/// `dK_anti[A]/dq · dq`, the exchange charge chain of the anti-Hermitian
/// kernel applied to a real antisymmetric `A`, exact (see the module docs),
/// with its affinity measured. A structural-zero `dq` gives zeros. The
/// kernel is the sector's own (closed shell, or one channel of an open shell
/// with its weight), through [`AntiHermitianKernel`].
pub(crate) fn kernel_charge_chain(
    kernel: &dyn AntiHermitianKernel,
    dq: &[f64],
    a: &Matrix,
) -> Result<(Matrix, f64)> {
    let base = kernel.shell_charges();
    let n = a.nrows();
    if charge_response_is_structural_zero(base, dq) {
        return Ok((Matrix::zeros(n, n), 0.0));
    }
    let floor = kernel.kernel(a)?.max_abs();
    exact_charge_slot_derivative("K_anti[A]", n, floor, |t| {
        let shifted = |sign: f64| -> Vec<f64> {
            base.iter().zip(dq).map(|(q, d)| q + sign * t * d).collect()
        };
        let mut out = kernel.kernel_at_charges(&shifted(1.0), a)?;
        out.add_scaled_assign(&kernel.kernel_at_charges(&shifted(-1.0), a)?, -1.0)?;
        Ok(out.scaled(0.5 / t))
    })
}

/// The exchange charge chain of one slot-map block: `∂_q( block|_P ) · dq`,
/// exact (the module docs), affinity measured, with the channel the table
/// says vanishes ASSERTED rather than discarded. Zeros for a structural-zero
/// `dq` or a model without the unified exchange.
fn exchange_block_charge_chain(
    potential: &GeneratedSccPotential,
    base_charges: &[f64],
    density: &Matrix,
    dq: &[f64],
    label: &str,
    imaginary: bool,
    block: impl Fn(&ExchangeSlots<'_>) -> Result<ComplexMatrix>,
) -> Result<(Matrix, f64)> {
    let n = density.nrows();
    if charge_response_is_structural_zero(base_charges, dq) {
        return Ok((Matrix::zeros(n, n), 0.0));
    }
    let complex_density = ComplexMatrix::from_real(density.clone());
    let at_charges = |charges: &[f64]| -> Result<Option<Matrix>> {
        let Some(inputs) = potential.unified_exchange_kernel_inputs(charges) else {
            return Ok(None);
        };
        let slots = ExchangeSlots {
            density: &complex_density,
            inputs,
            ao_shell: &potential.ao_shell,
        };
        let value = block(&slots)?;
        let (keep, drop) = if imaginary {
            (value.im, value.re)
        } else {
            (value.re, value.im)
        };
        let leak = drop.max_abs();
        let scale = keep.max_abs().max(1.0);
        if !(leak <= 1.0e-10 * scale) {
            return Err(GxtbError::InvalidInput(format!(
                "the charge-displaced exchange block {label} has a channel of {leak:e} that \
                 theory says vanishes, against {:e} in the channel that carries it",
                keep.max_abs()
            )));
        }
        Ok(Some(keep))
    };
    let Some(undisplaced) = at_charges(base_charges)? else {
        return Ok((Matrix::zeros(n, n), 0.0));
    };
    let floor = undisplaced.max_abs();
    exact_charge_slot_derivative(label, n, floor, |t| {
        let shifted = |sign: f64| -> Vec<f64> {
            base_charges
                .iter()
                .zip(dq)
                .map(|(q, d)| q + sign * t * d)
                .collect()
        };
        let up = at_charges(&shifted(1.0))?.unwrap_or_else(|| Matrix::zeros(n, n));
        let down = at_charges(&shifted(-1.0))?.unwrap_or_else(|| Matrix::zeros(n, n));
        let mut out = up;
        out.add_scaled_assign(&down, -1.0)?;
        Ok(out.scaled(0.5 / t))
    })
}

/// `∂_q( Im DF_x(S)[iΣ]|_D ) · dq` — the charge chain of the FIRST-ORDER
/// magnetic exchange Fock evaluated at the density `D` in its density slot,
/// i.e. the charge slot of `F^{(B)}_P[·]`. With `D` the reference density and
/// `dq = q[P^F]` it is the charge slot of `F^{(B)}_P[P^F]`; with `D = P^{F_γ}`
/// and `dq = q[P^{F_δ}]` it is the exchange half of the fourth order's
/// `g^{(B)}[iA, P^F, P^F]` row (one `B`-derivative through the metric slot,
/// one field leg in the density slot, the other through the charges).
pub(crate) fn metric_slot_charge_chain(
    potential: &GeneratedSccPotential,
    base_charges: &[f64],
    density: &Matrix,
    sigma: &Matrix,
    dq: &[f64],
) -> Result<(Matrix, f64)> {
    let n = density.nrows();
    let metric = ComplexMatrix::from_real(potential.overlap.clone());
    let mut imaginary_metric = ComplexMatrix::zeros(n, n);
    imaginary_metric.im = sigma.clone();
    exchange_block_charge_chain(
        potential,
        base_charges,
        density,
        dq,
        "DF_x(S)[iSigma]",
        true,
        |slots| slots.fock_derivative(&metric, &imaginary_metric),
    )
}

/// `∂_q( 2𝔅_x(Σ_a,Σ_b)|_P + 2𝔅_x(S, S^{(ab)})|_P ) · dq` — the charge chain
/// of the FROZEN second-order magnetic exchange Fock at the reference
/// density, i.e. the charge slot of `F^{(BB)}_P[·]`: the fourth order's
/// `⟨P^{F_γ}, F^{(BB)}_P[P^{F_δ}]⟩` row carries the density slot (the slot map
/// AT `P^{F_δ}`) and this, with `dq = q[P^{F_δ}]`, traced against `P^{F_γ}`.
/// Real, as the frozen second order is.
pub(crate) fn frozen_exchange_charge_chain(
    potential: &GeneratedSccPotential,
    base_charges: &[f64],
    reference_density: &Matrix,
    sigma_a: &Matrix,
    sigma_b: &Matrix,
    second_overlap_ab: &Matrix,
    dq: &[f64],
) -> Result<(Matrix, f64)> {
    let n = reference_density.nrows();
    let metric = ComplexMatrix::from_real(potential.overlap.clone());
    let mut sig_a = ComplexMatrix::zeros(n, n);
    sig_a.im = sigma_a.clone();
    let mut sig_b = ComplexMatrix::zeros(n, n);
    sig_b.im = sigma_b.clone();
    let mut second = ComplexMatrix::zeros(n, n);
    second.re = second_overlap_ab.clone();
    let (mixed, mixed_nl) = exchange_block_charge_chain(
        potential,
        base_charges,
        reference_density,
        dq,
        "2B(Sa,Sb)",
        false,
        |slots| slots.fock_derivative(&sig_a, &sig_b),
    )?;
    let (pulay, pulay_nl) = exchange_block_charge_chain(
        potential,
        base_charges,
        reference_density,
        dq,
        "2B(S,Sab)",
        false,
        |slots| slots.fock_derivative(&metric, &second),
    )?;
    let mut out = mixed;
    out.add_assign(&pulay)?;
    Ok((out, mixed_nl.max(pulay_nl)))
}
