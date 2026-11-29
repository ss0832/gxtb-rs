// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! FULLY-ANALYTIC position second derivative of the diatomic-frame SCALED
//! overlap block -- the closed-form replacement for the scaled-PP
//! `pp_step` central difference (the LAST finite difference of the analytic
//! Hessian pipeline).
//!
//! Uses the GAUGE-FREE channel-projector form of the scaled block
//! (`S~ = S + sum_c (k_c - 1) P_c^{lL}(u) S P_c^{lR}(u)` -- see
//! [`crate::formula::diatomic_projectors`] for the projector construction and
//! the equivalence argument): the projector entries carry exact bond
//! value/gradient/Hessian from `Trio2` forward mode, the spherical `S`
//! position first/second derivatives come from the existing primitive
//! machinery ([`cartesian_overlap_block_derivs_wrt_a`] /
//! [`raw_block_deriv2_wrt_centers_from_functions`]), and the pair Hessian is
//! the full 9-term product rule. Everything is closed-form; the projector
//! form is smooth even for axis-parallel bonds (where the production
//! transform's azimuth gauge is singular).

use crate::error::Result;
use crate::formula::DiatomicChannelScales;
use crate::formula::diatomic::spherical_overlap_from_cartesian;
use crate::formula::diatomic_projectors::{channel_projectors, channel_projectors_value};
use crate::integrals::{
    ShellBasis, cartesian_overlap_block_derivs_wrt_a, pair_diatomic_scales,
    raw_block_deriv2_wrt_centers_from_functions,
};
use crate::jet::{LhsOps, Scalar};
use crate::matrix::Matrix;

/// `k_c − 1`, hoisted out of the generic scope (design §1.2 `LhsOps` rule): the
/// channel weights are `f64` model parameters even when the geometry is a Jet.
#[inline(always)]
fn channel_weight(k: f64) -> f64 {
    k - 1.0
}

/// `a · b` for dense row-major blocks over `T`.
///
/// # Bit identity with [`Matrix::mul`]
/// [`Matrix::mul`] takes the naive `i, k, j` path for every dimension below 64
/// (all projector and spherical shell blocks are `<= 5x5`) and SKIPS the inner
/// loop when `a[i][k] == 0.0`. This routine keeps the identical loop order and
/// accumulation but drops that skip, because skipping on the VALUE would
/// discard the derivative coefficients of a Jet entry whose value happens to
/// vanish (exactly what an axis-parallel bond produces). The skip is
/// nevertheless unobservable at `T = f64`: the accumulator starts at `+0.0`
/// and every term is finite, and `x + (±0.0) == x` for finite non-zero `x`
/// while `(+0.0) + (±0.0) == +0.0`, so no accumulated bit pattern — signed zero
/// included — can differ.
fn block_mul<T: Scalar>(a: &[Vec<T>], b: &[Vec<T>]) -> Vec<Vec<T>>
where
    f64: LhsOps<T>,
{
    let rows = a.len();
    let inner = b.len();
    let cols = b.first().map_or(0, Vec::len);
    let mut out = vec![vec![T::from_f64(0.0); cols]; rows];
    for i in 0..rows {
        for k in 0..inner {
            let aik = a[i][k];
            for j in 0..cols {
                out[i][j] += aik * b[k][j];
            }
        }
    }
    out
}

/// `out += w · rhs` — the generic twin of [`Matrix::add_scaled_assign`]
/// (`*lhs += scale * rhs`, same operand order).
fn block_add_scaled_assign<T: Scalar>(out: &mut [Vec<T>], rhs: &[Vec<T>], w: f64)
where
    f64: LhsOps<T>,
{
    for (lhs_row, rhs_row) in out.iter_mut().zip(rhs.iter()) {
        for (lhs, rhs) in lhs_row.iter_mut().zip(rhs_row.iter()) {
            *lhs += w * *rhs;
        }
    }
}

/// The projector-form VALUE of the scaled block, generic over the scalar
/// (design §1.3 (the generic overlap value path)): `S~ = S + sum_c (k_c - 1) P_c^L S P_c^R`.
///
/// `spherical` and the result are dense row-major `(2la+1) x (2lb+1)` blocks.
/// The `w == 0.0` skip is a branch on an `f64` MODEL PARAMETER (the channel
/// scale), not on any `T`, so it drops no derivative information; the `l >= 3`
/// early return is likewise a branch on an integer.
///
/// Promoted out of `#[cfg(test)]` at the Jet matrix builder (design §1.3 (the generic overlap value path)'s deferral
/// ledger): [`crate::jet::builder`]'s `MatrixKind::ScaledOverlap` builds `S̃`
/// through this body with `T = Jet`, so it now has a production consumer.
pub(crate) fn scaled_block_value_projector_form<T: Scalar>(
    spherical: &[Vec<T>],
    la: usize,
    lb: usize,
    bond: [T; 3],
    scales: DiatomicChannelScales,
) -> Vec<Vec<T>>
where
    f64: LhsOps<T>,
{
    let mut out = spherical.to_vec();
    let (Some(pl), Some(pr)) = (
        channel_projectors_value(la, bond),
        channel_projectors_value(lb, bond),
    ) else {
        return out;
    };
    let k = [scales.sigma, scales.pi, scales.delta];
    for c in 0..3 {
        let w = channel_weight(k[c]);
        if w == 0.0 {
            continue;
        }
        let term = block_mul(&block_mul(&pl[c], spherical), &pr[c]);
        block_add_scaled_assign(&mut out, &term, w);
    }
    out
}

/// Row-major `Vec<Vec<f64>>` view of a [`Matrix`] — the container the generic
/// value path uses at `T = f64`.
///
/// Still `#[cfg(test)]` after the Jet matrix builder promotion: the Jet builder never starts
/// from a `Matrix`, it builds the spherical block in `T` from the seeded
/// centers, so this adapter has test consumers only.
#[cfg(test)]
pub(crate) fn matrix_rows(m: &Matrix) -> Vec<Vec<f64>> {
    (0..m.nrows())
        .map(|i| (0..m.ncols()).map(|j| m[(i, j)]).collect())
        .collect()
}

/// the generic overlap value path bit-identity reference (design §1.2 / §1.6(b)): the pre-the generic overlap value path
/// `Matrix`-based projector sandwich, retained **verbatim**. The gate that
/// compares it with `scaled_block_value_projector_form::<f64>` lives in
/// [`crate::jet`]`::overlap_slice`. Delete in retiring the legacy dual numbers.
#[cfg(test)]
pub(crate) mod legacy {
    use super::{DiatomicChannelScales, Matrix, Result, channel_projectors};

    pub(crate) fn scaled_block_value_projector_form(
        spherical: &Matrix,
        la: usize,
        lb: usize,
        bond: [f64; 3],
        scales: DiatomicChannelScales,
    ) -> Result<Matrix> {
        let mut out = spherical.clone();
        let (Some(pl), Some(pr)) = (channel_projectors(la, bond), channel_projectors(lb, bond))
        else {
            return Ok(out);
        };
        let k = [scales.sigma, scales.pi, scales.delta];
        for c in 0..3 {
            let w = k[c] - 1.0;
            if w == 0.0 {
                continue;
            }
            let term = pl[c].value.mul(spherical)?.mul(&pr[c].value)?;
            out.add_scaled_assign(&term, w)?;
        }
        Ok(out)
    }
}

/// FULLY-ANALYTIC `H_AA[alpha][beta] = d^2 S~ / dA_alpha dA_beta` of the
/// scaled/H0 spherical block for an OFF-ATOM shell pair at frozen H0
/// coefficients (the left center `A` moves; `bond = A - B` so the projector
/// bond derivatives ARE the `A` derivatives). By translation invariance
/// `H_BB = H_AA`, `H_AB = H_BA = -H_AA` (applied by the caller).
pub(crate) fn scaled_block_center_hessian(
    left: &ShellBasis,
    right: &ShellBasis,
    cl: &[f64],
    cr: &[f64],
) -> Result<[[Matrix; 3]; 3]> {
    let lf = left.h0_cartesian_functions(cl);
    let rf = right.h0_cartesian_functions(cr);
    let (la, lb) = (left.angular_momentum, right.angular_momentum);
    let (cart, dcart) = cartesian_overlap_block_derivs_wrt_a(&lf, &rf)?;
    let (sph_aa, _) = raw_block_deriv2_wrt_centers_from_functions(&lf, &rf, la, lb)?;
    let s = spherical_overlap_from_cartesian(&cart, la, lb)?;
    let ds = [
        spherical_overlap_from_cartesian(&dcart[0], la, lb)?,
        spherical_overlap_from_cartesian(&dcart[1], la, lb)?,
        spherical_overlap_from_cartesian(&dcart[2], la, lb)?,
    ];

    // Base: the raw spherical position second derivative.
    let mut out: [[Matrix; 3]; 3] =
        std::array::from_fn(|a| std::array::from_fn(|b| sph_aa[3 * a + b].clone()));

    let scales = pair_diatomic_scales(left, right, DiatomicChannelScales::default());
    if scales.is_unit() {
        return Ok(out);
    }
    let bond = [
        left.center[0] - right.center[0],
        left.center[1] - right.center[1],
        left.center[2] - right.center[2],
    ];
    let (Some(pl), Some(pr)) = (channel_projectors(la, bond), channel_projectors(lb, bond)) else {
        return Ok(out);
    };
    let k = [scales.sigma, scales.pi, scales.delta];
    for c in 0..3 {
        let w = k[c] - 1.0;
        if w == 0.0 {
            continue;
        }
        let (l_p, r_p) = (&pl[c], &pr[c]);
        // Precompute the fixed sandwich halves.
        let ls = l_p.value.mul(&s)?; // P_L S
        for alpha in 0..3 {
            for beta in 0..3 {
                let mut term = l_p.hess[alpha][beta].mul(&s)?.mul(&r_p.value)?;
                term.add_assign(&ls.mul(&r_p.hess[alpha][beta])?)?;
                term.add_assign(&l_p.value.mul(&sph_aa[3 * alpha + beta])?.mul(&r_p.value)?)?;
                term.add_assign(&l_p.grad[alpha].mul(&s)?.mul(&r_p.grad[beta])?)?;
                term.add_assign(&l_p.grad[beta].mul(&s)?.mul(&r_p.grad[alpha])?)?;
                term.add_assign(&l_p.grad[alpha].mul(&ds[beta])?.mul(&r_p.value)?)?;
                term.add_assign(&l_p.grad[beta].mul(&ds[alpha])?.mul(&r_p.value)?)?;
                term.add_assign(&l_p.value.mul(&ds[alpha])?.mul(&r_p.grad[beta])?)?;
                term.add_assign(&l_p.value.mul(&ds[beta])?.mul(&r_p.grad[alpha])?)?;
                out[alpha][beta].add_scaled_assign(&term, w)?;
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::formula::diatomic::diatomic_frame_scaled_overlap;
    use crate::formula::diatomic_grad::diatomic_frame_scaled_overlap_derivs;
    use crate::integrals::contracted_functions;

    fn test_scales() -> DiatomicChannelScales {
        DiatomicChannelScales {
            sigma: 1.35,
            pi: 0.72,
            delta: 1.6,
            phi: 1.0,
            gamma: 1.0,
        }
    }

    /// VALUE GATE for the gauge-free projector form: for PHYSICAL two-center
    /// Gaussian blocks (all l-pairs up to d, generic AND axis-aligned bonds)
    /// the projector form must equal the production
    /// `diatomic_frame_scaled_overlap` to roundoff (the two differ only on the
    /// analytically-vanishing m-mismatched local elements).
    #[test]
    fn projector_form_matches_production_scaled_block() {
        let scales = test_scales();
        let bonds = [
            [0.9, -1.3, 0.7],
            [0.0, 0.0, 2.1], // axis-parallel: the production gauge singularity
            [1.7, 0.0, 0.0], // x-axis
            [0.4, 2.2, -0.1],
        ];
        for &bond in &bonds {
            let center_a = [0.3, -0.2, 0.5];
            let center_b = [
                center_a[0] - bond[0],
                center_a[1] - bond[1],
                center_a[2] - bond[2],
            ];
            for la in 0..=2usize {
                for lb in 0..=2usize {
                    let lf = contracted_functions(la, center_a, &[0.9, 0.35], &[0.6, 0.5]);
                    let rf = contracted_functions(lb, center_b, &[1.1, 0.28], &[0.7, 0.4]);
                    let (cart, _) = cartesian_overlap_block_derivs_wrt_a(&lf, &rf).unwrap();
                    let production =
                        diatomic_frame_scaled_overlap(&cart, la, lb, bond, scales).unwrap();
                    let spherical = spherical_overlap_from_cartesian(&cart, la, lb).unwrap();
                    // The generic overlap value path: the value gate now runs through the GENERIC
                    // projector sandwich at `T = f64` (bit-identical to the
                    // pre-the generic overlap value path `Matrix` body, locked by `jet::overlap_slice`).
                    let projector = scaled_block_value_projector_form(
                        &matrix_rows(&spherical),
                        la,
                        lb,
                        bond,
                        scales,
                    );
                    let mut worst = 0.0_f64;
                    for i in 0..production.nrows() {
                        for j in 0..production.ncols() {
                            worst = worst.max((production[(i, j)] - projector[i][j]).abs());
                        }
                    }
                    assert!(
                        worst < 1.0e-11,
                        "projector form vs production (la={la}, lb={lb}, bond {bond:?}): {worst:.3e}"
                    );
                }
            }
        }
    }

    /// Projector algebra invariants at a generic bond: idempotency
    /// `P_c P_c = P_c`, orthogonality `P_c P_c' = 0`, completeness
    /// `sum_c P_c = I` (l = 1, 2).
    #[test]
    fn channel_projectors_are_projectors() {
        let bond = [0.8, -0.45, 1.2];
        for l in 1..=2usize {
            let p = channel_projectors(l, bond).unwrap();
            let n = 2 * l + 1;
            let active = if l == 1 { 2 } else { 3 };
            for c in 0..active {
                let sq = p[c].value.mul(&p[c].value).unwrap();
                for i in 0..n {
                    for j in 0..n {
                        assert!(
                            (sq[(i, j)] - p[c].value[(i, j)]).abs() < 1.0e-12,
                            "P_{c}^2 != P_{c} at l={l}"
                        );
                    }
                }
                for c2 in (c + 1)..active {
                    let cross = p[c].value.mul(&p[c2].value).unwrap();
                    for i in 0..n {
                        for j in 0..n {
                            assert!(cross[(i, j)].abs() < 1.0e-12, "P_{c} P_{c2} != 0 at l={l}");
                        }
                    }
                }
            }
            let mut sum = p[0].value.clone();
            sum.add_assign(&p[1].value).unwrap();
            sum.add_assign(&p[2].value).unwrap();
            for i in 0..n {
                for j in 0..n {
                    let delta = if i == j { 1.0 } else { 0.0 };
                    assert!(
                        (sum[(i, j)] - delta).abs() < 1.0e-12,
                        "sum_c P_c != I at l={l}"
                    );
                }
            }
        }
    }

    /// Gate for the production first derivative's AXIS-PARALLEL branch (now
    /// the exact projector derivative instead of the historical 1e-6 bond FD):
    /// compare against the invariant-block central difference the old branch
    /// computed (value blocks at displaced bonds with linearized Cartesian
    /// overlap), for p x d shells on an exactly z-parallel bond.
    #[test]
    fn axis_parallel_scaled_first_derivative_matches_invariant_fd() {
        let scales = test_scales();
        let bond = [0.0, 0.0, 2.4];
        let center_a = [0.3, -0.2, 0.5];
        let center_b = [center_a[0], center_a[1], center_a[2] - bond[2]];
        for (la, lb) in [(1usize, 2usize), (2, 2), (0, 1), (2, 0)] {
            let lf = contracted_functions(la, center_a, &[0.9, 0.35], &[0.6, 0.5]);
            let rf = contracted_functions(lb, center_b, &[1.1, 0.28], &[0.7, 0.4]);
            let (cart, dcart) = cartesian_overlap_block_derivs_wrt_a(&lf, &rf).unwrap();
            let (_, analytic) =
                diatomic_frame_scaled_overlap_derivs(&cart, &dcart, la, lb, bond, scales).unwrap();
            let step = 1.0e-6 * bond[2].max(1.0);
            let mut worst = 0.0_f64;
            for axis in 0..3 {
                let mut bond_plus = bond;
                bond_plus[axis] += step;
                let mut bond_minus = bond;
                bond_minus[axis] -= step;
                let mut cart_plus = cart.clone();
                cart_plus.add_scaled_assign(&dcart[axis], step).unwrap();
                let mut cart_minus = cart.clone();
                cart_minus.add_scaled_assign(&dcart[axis], -step).unwrap();
                let s_plus =
                    diatomic_frame_scaled_overlap(&cart_plus, la, lb, bond_plus, scales).unwrap();
                let s_minus =
                    diatomic_frame_scaled_overlap(&cart_minus, la, lb, bond_minus, scales).unwrap();
                for i in 0..s_plus.nrows() {
                    for j in 0..s_plus.ncols() {
                        let fd = (s_plus[(i, j)] - s_minus[(i, j)]) / (2.0 * step);
                        worst = worst.max((analytic[axis][(i, j)] - fd).abs());
                    }
                }
            }
            eprintln!(
                "axis-parallel scaled dS~ exact vs invariant FD (la={la}, lb={lb}): {worst:.3e}"
            );
            assert!(
                worst < 1.0e-8,
                "axis-parallel dS~ mismatch (la={la}, lb={lb}): {worst:.3e}"
            );
        }
    }
}
