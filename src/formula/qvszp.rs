// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! q-vSZP dynamic contraction coefficients and their driver response.
//!
//! # Generic value path (the generic q-vSZP value path, design §1.3)
//! The whole value chain
//!
//! ```text
//! q_eff(q, CN)  →  raw_i = c0_i + c1_i·q_eff  →  coeff = raw / √(rawᵀ M raw)
//! ```
//!
//! is generic over [`Scalar`], so its derivatives to any order `≤ 4` in
//! `(q, CN)` come out of a [`Jet`](crate::jet::Jet) by seeding the two drivers
//! ([`qvszp_coefficients_jet`] is the one-call chain the Jet matrix builder matrix
//! builder consumes). The `f64` instantiation is bit-identical to the
//! hand-written original (design §1.2): every genericized body keeps the exact
//! operation sequence, and `mod legacy` holds the pre-the generic q-vSZP value path bodies verbatim for
//! the `to_bits()` gate in [`crate::jet`]`::qvszp_slice`.
//!
//! The hand-written derivative routines ([`qvszp_dqeff_dq`],
//! [`qvszp_dqeff_dcn`], [`qvszp_qeff_second_derivatives`],
//! [`qvszp_dynamic_coefficients`], [`qvszp_dynamic_coefficients_second`],
//! [`qvszp_coefficient_scalar_adjoint`]) are untouched: they stay the
//! production first/second-order path and the gate reference the Jet chain is
//! validated against (design §1.6(c)).

use crate::error::{GxtbError, Result};
use crate::jet::{LhsOps, Scalar};
use crate::matrix::Matrix;

#[derive(Clone, Debug, PartialEq)]
pub struct QvszpCoefficientResponse {
    pub qeff: f64,
    pub dqeff_dq: f64,
    pub dqeff_dcn: f64,
    pub raw: Vec<f64>,
    pub coeff: Vec<f64>,
    pub dcoeff_dqeff: Vec<f64>,
    pub dcoeff_dq: Vec<f64>,
    pub dcoeff_dcn: Vec<f64>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QvszpScalarAdjoint {
    pub d_q: f64,
    pub d_cn: f64,
    pub d_qeff: f64,
}

const GXTB_QVSZP_CN_EPS: f64 = 1.0e-12;
const GXTB_QVSZP_CN_OFFSET: f64 = 1.0e-6;

/// CN channel of the q-vSZP effective charge, `√(max(CN + 1e-12, 0)) − 1e-6`.
///
/// # Kink audit (design §1.2 items 3 and 5)
/// `max(…, 0.0)` here is a **numerical guard**, not a model kink: it floors the
/// argument of a square root whose derivative diverges. The guard is therefore
/// written as an explicit value branch with a **constant return** (derivative
/// zero in every order), which is the same piecewise definition the
/// hand-written [`qvszp_dqeff_dcn`] / [`qvszp_qeff_second_derivatives`] guards
/// implement — and not as [`Scalar::max_f64`], which would hand
/// `Jet::sqrt` a base point of exactly `0` and produce NaN derivative
/// coefficients instead of zeros. Gate fixtures keep a margin from
/// `CN = −1e-12`.
///
/// The two guards do not switch at the same place: the value floors at
/// `CN + 1e-12 ≤ 0` while the hand-written derivatives floor at
/// `CN + 1e-12 ≤ 1e-14`, so on the `1e-14`-wide window in between the Jet
/// reports the (finite, enormous) smooth derivative and the hand-written
/// routine reports zero. That window is unreachable for any physical
/// `CN ≥ 0`.
pub(crate) fn qvszp_cn_channel<T: Scalar>(cn: T) -> T
where
    f64: LhsOps<T>,
{
    let shifted = cn + GXTB_QVSZP_CN_EPS;
    if shifted.value() > 0.0 {
        shifted.sqrt() - GXTB_QVSZP_CN_OFFSET
    } else {
        // `f64::max(shifted, 0.0)` is exactly `0.0` on this side — including
        // for `shifted = -0.0` and for a NaN `shifted`, which `f64::max`
        // discards. The channel is therefore the constant
        // `0.0.sqrt() - 1e-6`, and `0.0 - x` is exactly `-x` for a finite
        // non-zero `x`, so this literal is bit for bit what the pre-the generic q-vSZP value path body
        // returned here.
        //
        // Written as a unary negation on purpose: inside a
        // `where f64: LhsOps<T>` scope an `f64 - f64` expression resolves to
        // the param-env candidate `f64: Sub<T>` and fails to compile (a `let
        // … : f64` ascription does not steer it back).
        T::from_f64(-GXTB_QVSZP_CN_OFFSET)
    }
}

/// The q-vSZP effective charge `q_eff(q, CN)`, generic over [`Scalar`].
pub fn qvszp_qeff_value<T: Scalar>(q: T, cn: T, k0: f64, k1: f64, k2: f64, k3: f64) -> T
where
    f64: LhsOps<T>,
{
    // The q-vSZP effective charge forms the charge channel as `q - k1*q*q`
    // (subtractive), not `q + k1*q*q`. The CN channel is `sqrt(CN + 1e-12) -
    // 1e-6`; it is not the first-order onsite-style `sqrt(1 + CN) - 1` shift.
    //
    // Kink audit (design §1.2 item 3): `DIAG_QVSZP_Q_SCALE` is a diagnostic
    // constant read as `f64` inside the body — it is never a Jet, so it
    // carries no derivative, and its default `1.0` leaves the expression
    // bit-identical to the unscaled one.
    let qs: f64 = crate::diagnostics::env_parse_or("DIAG_QVSZP_Q_SCALE", 1.0);
    qs * (k0 * (q - k1 * q * q) + k3 * cn * q) + k2 * qvszp_cn_channel(cn)
}

pub fn qvszp_dqeff_dq(q: f64, cn: f64, k0: f64, k1: f64, k3: f64) -> f64 {
    k0 * (1.0 - 2.0 * k1 * q) + k3 * cn
}

pub fn qvszp_dqeff_dcn(q: f64, cn: f64, k2: f64, k3: f64) -> f64 {
    let shifted = cn + GXTB_QVSZP_CN_EPS;
    let sqrt_channel = if shifted > 1.0e-14 {
        0.5 * k2 / shifted.sqrt()
    } else {
        0.0
    };
    sqrt_channel + k3 * q
}

/// Second derivatives of the q-vSZP effective charge with respect to the atomic
/// charge `q` and coordination number `CN`, returned as
/// `(d²q_eff/dq², d²q_eff/dq·dCN, d²q_eff/dCN²)`. These are the exact second
/// derivatives of the *same guarded expression* differentiated once by
/// [`qvszp_dqeff_dq`]/[`qvszp_dqeff_dcn`] (qs = 1 convention, matching them), and
/// are only valid in the smooth region of the CN guard:
///   `∂²q_eff/∂q²   = −2·k0·k1`
///   `∂²q_eff/∂q∂CN =  k3`
///   `∂²q_eff/∂CN²  = −0.25·k2·(CN+ε)^(−3/2)`   (guarded like `qvszp_dqeff_dcn`).
pub fn qvszp_qeff_second_derivatives(
    _q: f64,
    cn: f64,
    k0: f64,
    k1: f64,
    k2: f64,
    k3: f64,
) -> (f64, f64, f64) {
    let d2_dq2 = -2.0 * k0 * k1;
    let d2_dqdcn = k3;
    let shifted = cn + GXTB_QVSZP_CN_EPS;
    let d2_dcn2 = if shifted > 1.0e-14 {
        -0.25 * k2 / (shifted * shifted.sqrt())
    } else {
        0.0
    };
    (d2_dq2, d2_dqdcn, d2_dcn2)
}

/// Raw (unnormalized) q-vSZP contraction coefficients `raw_i = c0_i + c1_i·q_eff`,
/// generic over [`Scalar`]; the primitive order is the parameter-table order.
pub fn qvszp_raw_coefficients<T: Scalar>(q_eff: T, c0: &[f64], c1: &[f64]) -> Vec<T>
where
    f64: LhsOps<T>,
{
    c0.iter()
        .zip(c1.iter())
        .map(|(base, slope)| *base + *slope * q_eff)
        .collect()
}

/// `Matrix::mul_vec` with a [`Scalar`] right-hand side: the metric entries stay
/// `f64` (they depend only on the primitive exponents and the shell's angular
/// momentum, never on the drivers — see [`crate::integrals`]'s
/// `primitive_metric` and design §1.4(d)).
///
/// The accumulation order is `Matrix::mul_vec`'s literally (row-major, `out[i]
/// += M[(i,j)]·rhs[j]` from a zero start), so the `f64` instantiation is
/// bit-identical to it.
fn metric_mul_vec<T: Scalar>(metric: &Matrix, rhs: &[T]) -> Result<Vec<T>>
where
    f64: LhsOps<T>,
{
    if metric.ncols() != rhs.len() {
        return Err(GxtbError::DimensionMismatch {
            context: "matrix-vector multiplication".to_string(),
            expected: format!("{} vector entries", metric.ncols()),
            actual: format!("{} vector entries", rhs.len()),
        });
    }
    let mut out = vec![T::from_f64(0.0); metric.nrows()];
    for i in 0..metric.nrows() {
        for j in 0..metric.ncols() {
            out[i] += metric[(i, j)] * rhs[j];
        }
    }
    Ok(out)
}

/// `√(rawᵀ M raw)`, the q-vSZP normalization factor, generic over [`Scalar`].
///
/// The `norm2 ≤ 1e-28` refusal is a **value** guard (design §1.4(d)): it reads
/// `T::value()`, so the branch taken is the same one the `f64` path takes and
/// the derivative structure never depends on it.
fn qvszp_metric_norm<T: Scalar>(raw: &[T], metric: &Matrix) -> Result<T>
where
    f64: LhsOps<T>,
{
    let n = raw.len();
    if metric.nrows() != n || metric.ncols() != n {
        return Err(GxtbError::DimensionMismatch {
            context: "q-vSZP coefficient normalization".to_string(),
            expected: format!("{n} coefficients and {n}x{n} metric"),
            actual: format!("{}x{} metric", metric.nrows(), metric.ncols()),
        });
    }
    let metric_raw = metric_mul_vec(metric, raw)?;
    // `Iterator::sum` for f64 is `fold(0.0, Add::add)`; spelled out here
    // because `Scalar` carries no `Sum` bound. Same left-to-right order, same
    // zero start, so the f64 instantiation is bit-identical.
    let norm2: T = raw
        .iter()
        .zip(metric_raw.iter())
        .map(|(lhs, rhs)| *lhs * *rhs)
        .fold(T::from_f64(0.0), |accumulated, term| accumulated + term);
    if norm2.value() <= 1.0e-28 {
        return Err(GxtbError::InvalidInput(
            "q-vSZP raw coefficient norm is too small".to_string(),
        ));
    }
    Ok(norm2.sqrt())
}

/// `coeff_i = raw_i / norm` for a norm already computed by
/// [`qvszp_metric_norm`]. Single source of the division step shared by the
/// generic entry point and the hand-written response.
fn scale_by_norm<T: Scalar>(raw: &[T], norm: T) -> Vec<T>
where
    f64: LhsOps<T>,
{
    raw.iter().map(|value| *value / norm).collect()
}

/// Metric-normalized q-vSZP coefficients `coeff = raw / √(rawᵀ M raw)`,
/// generic over [`Scalar`] (design §1.4(d): the normalization chain is
/// mechanical, so a Jet-valued `raw` carries every derivative order through it).
///
/// # Errors
/// [`GxtbError::DimensionMismatch`] if `metric` is not `raw.len()` square;
/// [`GxtbError::InvalidInput`] if `rawᵀ M raw ≤ 1e-28`.
pub fn normalize_with_metric<T: Scalar>(raw: &[T], metric: &Matrix) -> Result<Vec<T>>
where
    f64: LhsOps<T>,
{
    let norm = qvszp_metric_norm(raw, metric)?;
    Ok(scale_by_norm(raw, norm))
}

/// [`normalize_with_metric`] over a metric that is itself [`Scalar`]-valued
/// (design §1.3 (the parameter-direction Jet seed) step 1): when the primitive EXPONENTS carry a Jet
/// direction, the metric `M_ij = ⟨g_i|g_j⟩` does too, and the normalization
/// `coeff = raw/√(rawᵀ M raw)` must be differentiated through it. Same
/// operation sequence as the `f64`-metric path (`out_i += M_ij·raw_j` from a
/// zero start, the left-to-right fold, one `sqrt`, one division per
/// coefficient), so a constant metric reproduces [`normalize_with_metric`]
/// bit for bit in the value slot.
///
/// # Errors
/// A metric that is not `raw.len()` square; `rawᵀ M raw ≤ 1e-28` (the same
/// value guard as [`normalize_with_metric`]).
pub(crate) fn normalize_with_jet_metric<T: Scalar>(raw: &[T], metric: &[Vec<T>]) -> Result<Vec<T>>
where
    f64: LhsOps<T>,
{
    let n = raw.len();
    if metric.len() != n || metric.iter().any(|row| row.len() != n) {
        return Err(GxtbError::DimensionMismatch {
            context: "q-vSZP coefficient normalization (Jet metric)".to_string(),
            expected: format!("{n} coefficients and a {n}x{n} metric"),
            actual: format!("{} metric rows", metric.len()),
        });
    }
    let mut metric_raw = vec![T::from_f64(0.0); n];
    for i in 0..n {
        for j in 0..n {
            metric_raw[i] += metric[i][j] * raw[j];
        }
    }
    let norm2: T = raw
        .iter()
        .zip(metric_raw.iter())
        .map(|(lhs, rhs)| *lhs * *rhs)
        .fold(T::from_f64(0.0), |accumulated, term| accumulated + term);
    if norm2.value() <= 1.0e-28 {
        return Err(GxtbError::InvalidInput(
            "q-vSZP raw coefficient norm is too small".to_string(),
        ));
    }
    let norm = norm2.sqrt();
    Ok(scale_by_norm(raw, norm))
}

/// The whole q-vSZP dynamic-coefficient chain in one call, generic over
/// [`Scalar`]: `q_eff(q, CN)` → `raw = c0 + c1·q_eff` → metric normalization.
///
/// Seeding `q` and `cn` as [`Jet`](crate::jet::Jet) variables makes the
/// returned coefficients carry every mixed `(q, CN)` derivative up to the Jet's
/// truncation order; instantiated at `f64` this is exactly
/// [`qvszp_dynamic_coefficients`]'s `coeff` field, bit for bit.
///
/// # Errors
/// [`GxtbError::DimensionMismatch`] if `c0` and `c1` differ in length or the
/// metric is not square of that size; [`GxtbError::InvalidInput`] on a
/// vanishing raw norm.
pub fn qvszp_coefficients_jet<J: Scalar>(
    q: J,
    cn: J,
    c0: &[f64],
    c1: &[f64],
    metric: &Matrix,
    k0: f64,
    k1: f64,
    k2: f64,
    k3: f64,
) -> Result<Vec<J>>
where
    f64: LhsOps<J>,
{
    if c0.len() != c1.len() {
        return Err(GxtbError::DimensionMismatch {
            context: "q-vSZP coefficient arrays".to_string(),
            expected: format!("{} environment coefficients", c0.len()),
            actual: format!("{} environment coefficients", c1.len()),
        });
    }
    let q_eff = qvszp_qeff_value(q, cn, k0, k1, k2, k3);
    let raw = qvszp_raw_coefficients(q_eff, c0, c1);
    normalize_with_metric(&raw, metric)
}

pub fn qvszp_dynamic_coefficients(
    c0: &[f64],
    c1: &[f64],
    metric: &Matrix,
    q: f64,
    cn: f64,
    k0: f64,
    k1: f64,
    k2: f64,
    k3: f64,
) -> Result<QvszpCoefficientResponse> {
    if c0.len() != c1.len() {
        return Err(GxtbError::DimensionMismatch {
            context: "q-vSZP coefficient arrays".to_string(),
            expected: format!("{} environment coefficients", c0.len()),
            actual: format!("{} environment coefficients", c1.len()),
        });
    }
    let qeff = qvszp_qeff_value(q, cn, k0, k1, k2, k3);
    let dqeff_dq = qvszp_dqeff_dq(q, cn, k0, k1, k3);
    let dqeff_dcn = qvszp_dqeff_dcn(q, cn, k2, k3);
    let raw: Vec<f64> = qvszp_raw_coefficients(qeff, c0, c1);
    let normalized = normalize_coefficients_with_metric(&raw, c1, metric)?;
    let dcoeff_dq: Vec<f64> = normalized
        .dcoeff_dqeff
        .iter()
        .map(|value| value * dqeff_dq)
        .collect();
    let dcoeff_dcn: Vec<f64> = normalized
        .dcoeff_dqeff
        .iter()
        .map(|value| value * dqeff_dcn)
        .collect();
    Ok(QvszpCoefficientResponse {
        qeff,
        dqeff_dq,
        dqeff_dcn,
        raw,
        coeff: normalized.coeff,
        dcoeff_dqeff: normalized.dcoeff_dqeff,
        dcoeff_dq,
        dcoeff_dcn,
    })
}

pub fn qvszp_dynamic_coefficients_from_qeff(
    c0: &[f64],
    c1: &[f64],
    metric: &Matrix,
    qeff: f64,
) -> Result<QvszpCoefficientResponse> {
    if c0.len() != c1.len() {
        return Err(GxtbError::DimensionMismatch {
            context: "q-vSZP coefficient arrays".to_string(),
            expected: format!("{} environment coefficients", c0.len()),
            actual: format!("{} environment coefficients", c1.len()),
        });
    }
    let raw: Vec<f64> = qvszp_raw_coefficients(qeff, c0, c1);
    let normalized = normalize_coefficients_with_metric(&raw, c1, metric)?;
    Ok(QvszpCoefficientResponse {
        qeff,
        dqeff_dq: 0.0,
        dqeff_dcn: 0.0,
        raw,
        coeff: normalized.coeff,
        dcoeff_dqeff: normalized.dcoeff_dqeff,
        dcoeff_dq: vec![0.0; c0.len()],
        dcoeff_dcn: vec![0.0; c0.len()],
    })
}

/// Second derivatives of the normalized q-vSZP contraction coefficients with
/// respect to the driver charge `q` and coordination number `CN`. Companion to
/// [`QvszpCoefficientResponse`]; kept separate so the (hot) first-order path is
/// untouched. Every field is one value per primitive coefficient.
#[derive(Clone, Debug, PartialEq)]
pub struct QvszpCoefficientSecondResponse {
    /// `d²coeff/dq_eff²` (the normalization curvature at fixed drivers).
    pub d2coeff_dqeff2: Vec<f64>,
    /// `d²coeff/dq²`.
    pub d2coeff_dq2: Vec<f64>,
    /// `d²coeff/dq·dCN` (the mixed term — `c_tt·q_eff_q·q_eff_cn + c_t·q_eff_{q,cn}`).
    pub d2coeff_dqdcn: Vec<f64>,
    /// `d²coeff/dCN²`.
    pub d2coeff_dcn2: Vec<f64>,
}

/// Second derivatives of the normalized q-vSZP coefficients with respect to the
/// drivers `(q, CN)`, via the full chain rule through `t = q_eff(q, CN)`:
///   `c_qq   = c_tt·t_q²      + c_t·t_qq`
///   `c_{q,cn} = c_tt·t_q·t_cn + c_t·t_{q,cn}`
///   `c_{cn,cn} = c_tt·t_cn²   + c_t·t_{cn,cn}`
/// where `c_t = dcoeff/dq_eff`, `c_tt = d²coeff/dq_eff²` (from the metric
/// normalization) and the `t_*` are [`qvszp_dqeff_dq`]/[`qvszp_dqeff_dcn`]/
/// [`qvszp_qeff_second_derivatives`]. Valid in the CN guard's smooth region.
pub fn qvszp_dynamic_coefficients_second(
    c0: &[f64],
    c1: &[f64],
    metric: &Matrix,
    q: f64,
    cn: f64,
    k0: f64,
    k1: f64,
    k2: f64,
    k3: f64,
) -> Result<QvszpCoefficientSecondResponse> {
    if c0.len() != c1.len() {
        return Err(GxtbError::DimensionMismatch {
            context: "q-vSZP coefficient arrays".to_string(),
            expected: format!("{} environment coefficients", c0.len()),
            actual: format!("{} environment coefficients", c1.len()),
        });
    }
    let qeff = qvszp_qeff_value(q, cn, k0, k1, k2, k3);
    let dqeff_dq = qvszp_dqeff_dq(q, cn, k0, k1, k3);
    let dqeff_dcn = qvszp_dqeff_dcn(q, cn, k2, k3);
    let (d2qeff_dq2, d2qeff_dqdcn, d2qeff_dcn2) =
        qvszp_qeff_second_derivatives(q, cn, k0, k1, k2, k3);
    let raw: Vec<f64> = qvszp_raw_coefficients(qeff, c0, c1);
    let normalized = normalize_coefficients_with_metric(&raw, c1, metric)?;
    let compose = |t2: f64, t_first: f64| -> Vec<f64> {
        normalized
            .d2coeff_dqeff2
            .iter()
            .zip(normalized.dcoeff_dqeff.iter())
            .map(|(c_tt, c_t)| c_tt * t2 + c_t * t_first)
            .collect()
    };
    let d2coeff_dq2 = compose(dqeff_dq * dqeff_dq, d2qeff_dq2);
    let d2coeff_dqdcn = compose(dqeff_dq * dqeff_dcn, d2qeff_dqdcn);
    let d2coeff_dcn2 = compose(dqeff_dcn * dqeff_dcn, d2qeff_dcn2);
    Ok(QvszpCoefficientSecondResponse {
        d2coeff_dqeff2: normalized.d2coeff_dqeff2,
        d2coeff_dq2,
        d2coeff_dqdcn,
        d2coeff_dcn2,
    })
}

pub fn qvszp_coefficient_scalar_adjoint(
    coefficient_adjoint: &[f64],
    response: &QvszpCoefficientResponse,
) -> Result<QvszpScalarAdjoint> {
    if coefficient_adjoint.len() != response.coeff.len() {
        return Err(GxtbError::DimensionMismatch {
            context: "q-vSZP coefficient adjoint".to_string(),
            expected: format!("{} coefficient adjoints", response.coeff.len()),
            actual: format!("{} coefficient adjoints", coefficient_adjoint.len()),
        });
    }
    let d_qeff = coefficient_adjoint
        .iter()
        .zip(response.dcoeff_dqeff.iter())
        .map(|(adjoint, deriv)| adjoint * deriv)
        .sum::<f64>();
    let d_q = coefficient_adjoint
        .iter()
        .zip(response.dcoeff_dq.iter())
        .map(|(adjoint, deriv)| adjoint * deriv)
        .sum::<f64>();
    let d_cn = coefficient_adjoint
        .iter()
        .zip(response.dcoeff_dcn.iter())
        .map(|(adjoint, deriv)| adjoint * deriv)
        .sum::<f64>();
    Ok(QvszpScalarAdjoint { d_q, d_cn, d_qeff })
}

pub fn qvszp_basis_response_gradient(
    coefficient_adjoint: &[f64],
    response: &QvszpCoefficientResponse,
    dq_dxyz: &[[f64; 3]],
    dcn_dxyz: &[[f64; 3]],
) -> Result<Vec<[f64; 3]>> {
    if dq_dxyz.len() != dcn_dxyz.len() {
        return Err(GxtbError::DimensionMismatch {
            context: "q-vSZP basis response Cartesian derivatives".to_string(),
            expected: format!("{} CN derivative rows", dq_dxyz.len()),
            actual: format!("{} CN derivative rows", dcn_dxyz.len()),
        });
    }
    let scalar = qvszp_coefficient_scalar_adjoint(coefficient_adjoint, response)?;
    let mut gradient = vec![[0.0; 3]; dq_dxyz.len()];
    for atom in 0..gradient.len() {
        for axis in 0..3 {
            gradient[atom][axis] =
                scalar.d_q * dq_dxyz[atom][axis] + scalar.d_cn * dcn_dxyz[atom][axis];
        }
    }
    Ok(gradient)
}

#[derive(Clone, Debug, PartialEq)]
struct NormalizedCoefficients {
    coeff: Vec<f64>,
    dcoeff_dqeff: Vec<f64>,
    d2coeff_dqeff2: Vec<f64>,
}

fn normalize_coefficients_with_metric(
    raw: &[f64],
    draw_dqeff: &[f64],
    metric: &Matrix,
) -> Result<NormalizedCoefficients> {
    let n = raw.len();
    if draw_dqeff.len() != n || metric.nrows() != n || metric.ncols() != n {
        return Err(GxtbError::DimensionMismatch {
            context: "q-vSZP coefficient normalization".to_string(),
            expected: format!("{n} coefficients and {n}x{n} metric"),
            actual: format!(
                "{} derivative coefficients and {}x{} metric",
                draw_dqeff.len(),
                metric.nrows(),
                metric.ncols()
            ),
        });
    }
    // Value path (design §1.3 (the generic q-vSZP value path)): shared, generic over `Scalar`, so the
    // Jet chain and this hand-written response consume the same operation
    // sequence. Everything below stays f64 and is the generic q-vSZP value path gate reference.
    let norm = qvszp_metric_norm(raw, metric)?;
    let coeff: Vec<f64> = scale_by_norm(raw, norm);

    let metric_draw = metric.mul_vec(draw_dqeff)?;
    let dnorm_dqeff: f64 = raw
        .iter()
        .zip(metric_draw.iter())
        .map(|(lhs, rhs)| lhs * rhs)
        .sum::<f64>()
        / norm;
    let dcoeff_dqeff: Vec<f64> = draw_dqeff
        .iter()
        .zip(raw.iter())
        .map(|(draw, raw_value)| draw / norm - raw_value * dnorm_dqeff / norm.powi(2))
        .collect();

    // Second derivative of the norm and of the normalized coefficients w.r.t.
    // q_eff. With `raw = c0 + c1·t` (so d²raw/dt² = 0) and a fixed metric `M`,
    // `norm''(t) = (c1·M·c1)/norm − (raw·M·c1)²/norm³`, and since
    // `norm' = (raw·M·c1)/norm`, the second bracket is `norm'²/norm`, giving
    // `norm'' = (c1·M·c1 − norm'²)/norm`. Then
    // `coeff'' = −2·c1·norm'/norm² − raw·norm''/norm² + 2·raw·norm'²/norm³`.
    let c1_metric_c1: f64 = draw_dqeff
        .iter()
        .zip(metric_draw.iter())
        .map(|(lhs, rhs)| lhs * rhs)
        .sum();
    let d2norm_dqeff2 = (c1_metric_c1 - dnorm_dqeff * dnorm_dqeff) / norm;
    let d2coeff_dqeff2: Vec<f64> = draw_dqeff
        .iter()
        .zip(raw.iter())
        .map(|(draw, raw_value)| {
            -2.0 * draw * dnorm_dqeff / norm.powi(2) - raw_value * d2norm_dqeff2 / norm.powi(2)
                + 2.0 * raw_value * dnorm_dqeff * dnorm_dqeff / norm.powi(3)
        })
        .collect();

    Ok(NormalizedCoefficients {
        coeff,
        dcoeff_dqeff,
        d2coeff_dqeff2,
    })
}

/// Pre-the generic q-vSZP value path (`f64`-only) bodies, retained **verbatim** as the reference side of
/// the bit-identity gate (design §1.2 / §1.6(b)).
///
/// Nothing here is production code: every function is the exact text the
/// generic sibling replaced, so `assert_eq!(a.to_bits(), b.to_bits())` on a
/// fixed grid proves the genericization changed no floating-point operation.
/// The gate itself lives in [`crate::jet`]`::qvszp_slice`.
#[cfg(test)]
pub(crate) mod legacy {
    use super::{
        GXTB_QVSZP_CN_EPS, GXTB_QVSZP_CN_OFFSET, GxtbError, Matrix, NormalizedCoefficients, Result,
    };

    pub(crate) fn qvszp_cn_channel(cn: f64) -> f64 {
        (cn + GXTB_QVSZP_CN_EPS).max(0.0).sqrt() - GXTB_QVSZP_CN_OFFSET
    }

    pub(crate) fn qvszp_qeff_value(q: f64, cn: f64, k0: f64, k1: f64, k2: f64, k3: f64) -> f64 {
        let qs = crate::diagnostics::env_parse_or("DIAG_QVSZP_Q_SCALE", 1.0);
        qs * (k0 * (q - k1 * q * q) + k3 * cn * q) + k2 * qvszp_cn_channel(cn)
    }

    pub(crate) fn qvszp_raw_coefficients(qeff: f64, c0: &[f64], c1: &[f64]) -> Vec<f64> {
        c0.iter()
            .zip(c1.iter())
            .map(|(base, slope)| base + slope * qeff)
            .collect()
    }

    // Private on purpose: `NormalizedCoefficients` is module-private, so a
    // `pub(crate)` signature mentioning it trips the `private_interfaces`
    // lint. Out-of-module gates go through `legacy_normalized_coefficients`.
    fn normalize_coefficients_with_metric(
        raw: &[f64],
        draw_dqeff: &[f64],
        metric: &Matrix,
    ) -> Result<NormalizedCoefficients> {
        let n = raw.len();
        if draw_dqeff.len() != n || metric.nrows() != n || metric.ncols() != n {
            return Err(GxtbError::DimensionMismatch {
                context: "q-vSZP coefficient normalization".to_string(),
                expected: format!("{n} coefficients and {n}x{n} metric"),
                actual: format!(
                    "{} derivative coefficients and {}x{} metric",
                    draw_dqeff.len(),
                    metric.nrows(),
                    metric.ncols()
                ),
            });
        }
        let metric_raw = metric.mul_vec(raw)?;
        let norm2: f64 = raw
            .iter()
            .zip(metric_raw.iter())
            .map(|(lhs, rhs)| lhs * rhs)
            .sum();
        if norm2 <= 1.0e-28 {
            return Err(GxtbError::InvalidInput(
                "q-vSZP raw coefficient norm is too small".to_string(),
            ));
        }
        let norm = norm2.sqrt();
        let coeff: Vec<f64> = raw.iter().map(|value| value / norm).collect();

        let metric_draw = metric.mul_vec(draw_dqeff)?;
        let dnorm_dqeff: f64 = raw
            .iter()
            .zip(metric_draw.iter())
            .map(|(lhs, rhs)| lhs * rhs)
            .sum::<f64>()
            / norm;
        let dcoeff_dqeff: Vec<f64> = draw_dqeff
            .iter()
            .zip(raw.iter())
            .map(|(draw, raw_value)| draw / norm - raw_value * dnorm_dqeff / norm.powi(2))
            .collect();

        let c1_metric_c1: f64 = draw_dqeff
            .iter()
            .zip(metric_draw.iter())
            .map(|(lhs, rhs)| lhs * rhs)
            .sum();
        let d2norm_dqeff2 = (c1_metric_c1 - dnorm_dqeff * dnorm_dqeff) / norm;
        let d2coeff_dqeff2: Vec<f64> = draw_dqeff
            .iter()
            .zip(raw.iter())
            .map(|(draw, raw_value)| {
                -2.0 * draw * dnorm_dqeff / norm.powi(2) - raw_value * d2norm_dqeff2 / norm.powi(2)
                    + 2.0 * raw_value * dnorm_dqeff * dnorm_dqeff / norm.powi(3)
            })
            .collect();

        Ok(NormalizedCoefficients {
            coeff,
            dcoeff_dqeff,
            d2coeff_dqeff2,
        })
    }

    /// The legacy **value** path alone (`NormalizedCoefficients` is private to
    /// the parent module, so the out-of-module gate reads the coefficients
    /// through this one-line projection; the body above stays verbatim).
    pub(crate) fn legacy_normalized_coefficients(
        raw: &[f64],
        draw_dqeff: &[f64],
        metric: &Matrix,
    ) -> Result<Vec<f64>> {
        Ok(normalize_coefficients_with_metric(raw, draw_dqeff, metric)?.coeff)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qvszp_qeff_matches_reference_formula() {
        let q = 0.3;
        let cn = 1.7;
        let k0 = 0.8;
        let k1 = 0.2;
        let k2 = 0.1;
        let k3 = 0.05;
        let expected =
            k0 * (q - k1 * q * q) + k2 * ((cn + 1.0e-12_f64).sqrt() - 1.0e-6) + k3 * cn * q;
        assert!((qvszp_qeff_value(q, cn, k0, k1, k2, k3) - expected).abs() < 1.0e-14);
    }

    #[test]
    fn qvszp_qeff_reproduces_direct_get_qeff_trace_water_values() {
        let oxygen = qvszp_qeff_value(
            -0.3334185522771,
            1.04173250620674,
            1.0,
            0.0118176989,
            0.3137107221,
            0.1795566137,
        );
        let hydrogen = qvszp_qeff_value(
            0.16670927613855,
            0.520866253103371,
            1.0,
            0.2272460655,
            0.4237989919,
            -0.1482235383,
        );
        assert!((oxygen - (-0.07690875892375694)).abs() < 5.0e-12);
        assert!((hydrogen - 0.45338274732884165).abs() < 5.0e-12);
    }

    #[test]
    fn qvszp_coefficient_response_matches_finite_difference() {
        let c0 = [1.0, 0.2];
        let c1 = [0.1, -0.05];
        let metric = Matrix::identity(2);
        let response =
            qvszp_dynamic_coefficients(&c0, &c1, &metric, 0.3, 1.7, 0.8, 0.2, 0.1, 0.05).unwrap();
        let h = 1.0e-6;
        let plus = qvszp_dynamic_coefficients(&c0, &c1, &metric, 0.3 + h, 1.7, 0.8, 0.2, 0.1, 0.05)
            .unwrap();
        let minus =
            qvszp_dynamic_coefficients(&c0, &c1, &metric, 0.3 - h, 1.7, 0.8, 0.2, 0.1, 0.05)
                .unwrap();
        for i in 0..2 {
            let finite_difference = (plus.coeff[i] - minus.coeff[i]) / (2.0 * h);
            assert!((finite_difference - response.dcoeff_dq[i]).abs() < 1.0e-7);
        }

        let plus = qvszp_dynamic_coefficients(&c0, &c1, &metric, 0.3, 1.7 + h, 0.8, 0.2, 0.1, 0.05)
            .unwrap();
        let minus =
            qvszp_dynamic_coefficients(&c0, &c1, &metric, 0.3, 1.7 - h, 0.8, 0.2, 0.1, 0.05)
                .unwrap();
        for i in 0..2 {
            let finite_difference = (plus.coeff[i] - minus.coeff[i]) / (2.0 * h);
            assert!((finite_difference - response.dcoeff_dcn[i]).abs() < 1.0e-7);
        }
    }

    fn spd_metric_3() -> Matrix {
        // Diagonally dominant, symmetric -> positive definite.
        Matrix::from_vec(3, 3, vec![1.0, 0.2, 0.1, 0.2, 1.0, 0.3, 0.1, 0.3, 1.0]).unwrap()
    }

    fn metric_dot(metric: &Matrix, a: &[f64], b: &[f64]) -> f64 {
        let mb = metric.mul_vec(b).unwrap();
        a.iter().zip(mb.iter()).map(|(x, y)| x * y).sum()
    }

    #[test]
    fn qvszp_qeff_second_derivatives_match_finite_difference() {
        let (q, cn) = (0.3, 1.7);
        let (k0, k1, k2, k3) = (0.8, 0.2, 0.1, 0.05);
        let (d2q2, d2qcn, d2cn2) = qvszp_qeff_second_derivatives(q, cn, k0, k1, k2, k3);
        let h = 1.0e-6;
        let fd_q2 = (qvszp_dqeff_dq(q + h, cn, k0, k1, k3) - qvszp_dqeff_dq(q - h, cn, k0, k1, k3))
            / (2.0 * h);
        let fd_cn2 =
            (qvszp_dqeff_dcn(q, cn + h, k2, k3) - qvszp_dqeff_dcn(q, cn - h, k2, k3)) / (2.0 * h);
        // mixed: d/dCN of dqeff/dq
        let fd_qcn = (qvszp_dqeff_dq(q, cn + h, k0, k1, k3)
            - qvszp_dqeff_dq(q, cn - h, k0, k1, k3))
            / (2.0 * h);
        assert!((d2q2 - fd_q2).abs() < 1.0e-7, "{d2q2} vs {fd_q2}");
        assert!((d2cn2 - fd_cn2).abs() < 1.0e-7, "{d2cn2} vs {fd_cn2}");
        assert!((d2qcn - fd_qcn).abs() < 1.0e-9, "{d2qcn} vs {fd_qcn}");
    }

    #[test]
    fn qvszp_coefficient_second_response_matches_finite_difference() {
        let c0 = [1.0, 0.2, 0.4];
        let c1 = [0.1, -0.05, 0.07];
        let metric = spd_metric_3();
        let (q, cn) = (0.3, 1.7);
        let (k0, k1, k2, k3) = (0.8, 0.2, 0.1, 0.05);
        let second =
            qvszp_dynamic_coefficients_second(&c0, &c1, &metric, q, cn, k0, k1, k2, k3).unwrap();
        let h = 1.0e-6;
        let first = |qq: f64, cc: f64| {
            qvszp_dynamic_coefficients(&c0, &c1, &metric, qq, cc, k0, k1, k2, k3).unwrap()
        };
        for i in 0..3 {
            // d2coeff/dq2 vs FD of dcoeff/dq
            let fd_q2 = (first(q + h, cn).dcoeff_dq[i] - first(q - h, cn).dcoeff_dq[i]) / (2.0 * h);
            assert!(
                (second.d2coeff_dq2[i] - fd_q2).abs() < 1.0e-7,
                "d2q2[{i}] {} vs {fd_q2}",
                second.d2coeff_dq2[i]
            );
            // d2coeff/dcn2 vs FD of dcoeff/dcn
            let fd_cn2 =
                (first(q, cn + h).dcoeff_dcn[i] - first(q, cn - h).dcoeff_dcn[i]) / (2.0 * h);
            assert!(
                (second.d2coeff_dcn2[i] - fd_cn2).abs() < 1.0e-7,
                "d2cn2[{i}] {} vs {fd_cn2}",
                second.d2coeff_dcn2[i]
            );
            // mixed d2coeff/dq dcn vs FD of dcoeff/dq wrt CN (the easy-to-miss term)
            let fd_qcn =
                (first(q, cn + h).dcoeff_dq[i] - first(q, cn - h).dcoeff_dq[i]) / (2.0 * h);
            assert!(
                (second.d2coeff_dqdcn[i] - fd_qcn).abs() < 1.0e-7,
                "d2qcn[{i}] {} vs {fd_qcn}",
                second.d2coeff_dqdcn[i]
            );
        }
    }

    #[test]
    fn qvszp_normalization_invariants_hold() {
        // From c^T M c = 1: for any driver x, c_x^T M c = 0, and for drivers x,y,
        // c_xy^T M c = - c_x^T M c_y. These are FD-free and catch chain-rule slips.
        let c0 = [1.0, 0.2, 0.4];
        let c1 = [0.1, -0.05, 0.07];
        let metric = spd_metric_3();
        let (q, cn) = (0.3, 1.7);
        let (k0, k1, k2, k3) = (0.8, 0.2, 0.1, 0.05);
        let first = qvszp_dynamic_coefficients(&c0, &c1, &metric, q, cn, k0, k1, k2, k3).unwrap();
        let second =
            qvszp_dynamic_coefficients_second(&c0, &c1, &metric, q, cn, k0, k1, k2, k3).unwrap();
        let c = &first.coeff;
        // normalization itself
        assert!((metric_dot(&metric, c, c) - 1.0).abs() < 1.0e-12);
        // first-order: c_x^T M c = 0 for x in {qeff, q, cn}
        assert!(metric_dot(&metric, &first.dcoeff_dqeff, c).abs() < 1.0e-12);
        assert!(metric_dot(&metric, &first.dcoeff_dq, c).abs() < 1.0e-12);
        assert!(metric_dot(&metric, &first.dcoeff_dcn, c).abs() < 1.0e-12);
        // second-order: c_xy^T M c = - c_x^T M c_y
        let check = |cxy: &[f64], cx: &[f64], cy: &[f64], name: &str| {
            let lhs = metric_dot(&metric, cxy, c);
            let rhs = -metric_dot(&metric, cx, cy);
            assert!((lhs - rhs).abs() < 1.0e-12, "{name}: {lhs} vs {rhs}");
        };
        check(
            &second.d2coeff_dqeff2,
            &first.dcoeff_dqeff,
            &first.dcoeff_dqeff,
            "qeff,qeff",
        );
        check(
            &second.d2coeff_dq2,
            &first.dcoeff_dq,
            &first.dcoeff_dq,
            "q,q",
        );
        check(
            &second.d2coeff_dcn2,
            &first.dcoeff_dcn,
            &first.dcoeff_dcn,
            "cn,cn",
        );
        check(
            &second.d2coeff_dqdcn,
            &first.dcoeff_dq,
            &first.dcoeff_dcn,
            "q,cn",
        );
    }

    #[test]
    fn qvszp_basis_response_gradient_applies_charge_and_cn_chains() {
        let c0 = [1.0, 0.2];
        let c1 = [0.1, -0.05];
        let metric = Matrix::identity(2);
        let response =
            qvszp_dynamic_coefficients(&c0, &c1, &metric, 0.3, 1.7, 0.8, 0.2, 0.1, 0.05).unwrap();
        let adjoint = [0.4, -0.2];
        let scalar = qvszp_coefficient_scalar_adjoint(&adjoint, &response).unwrap();
        let dq = [[0.1, 0.2, 0.0], [-0.1, -0.2, 0.0]];
        let dcn = [[0.0, 0.3, 0.1], [0.0, -0.3, -0.1]];
        let gradient = qvszp_basis_response_gradient(&adjoint, &response, &dq, &dcn).unwrap();
        assert!((gradient[0][0] - scalar.d_q * 0.1).abs() < 1.0e-12);
        assert!((gradient[1][2] + scalar.d_cn * 0.1).abs() < 1.0e-12);
    }
}
