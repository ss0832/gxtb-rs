// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Cartesian Gaussian overlap and moment integrals.
//!
//! # the generic overlap value path genericization (design §1.3 (the generic overlap value path), §1.2)
//! The VALUE path — `overlap_1d`, `moment_1d`, `gaussian_moment`,
//! [`cartesian_primitive_normalization`], `primitive_overlap_raw`,
//! `primitive_moment_raw` and the contracted wrappers over
//! [`ContractedGaussianT`] — is generic over [`Scalar`], so the same bodies
//! run at `T = f64` (every production call site, bit-identical) and at
//! `T = Jet` (analytic derivatives to fourth order in the centers AND the
//! exponents). `mod legacy` holds the pre-the generic overlap value path `f64` bodies verbatim for the
//! `to_bits()` gate in [`crate::jet`]`::overlap_slice`.
//!
//! The hand-written derivative routes ([`primitive_overlap_deriv_center_a`],
//! [`primitive_overlap_deriv2_center`], [`primitive_moment_deriv_center_a`],
//! [`primitive_moment_deriv_center_b`], [`primitive_moment_deriv_origin`],
//! [`primitive_moment_second_derivatives`], [`moment_block_second_derivatives`],
//! [`overlap_grad_cgto`], [`moment_grad_cgto`], [`moment_grad_cgto_multi`]) are
//! untouched: they stay the production first/second-order path and the gate
//! reference the Jet path is validated against (design §1.6(c)). They call the
//! genericized raw kernels at `T = f64`, so their numbers are unchanged.
//!
//! # `LhsOps` hoists (design §1.2)
//! Inside a `where f64: LhsOps<T>` scope a bare `f64 ∘ f64` binary operation
//! fails to resolve, so every such product/sum was moved into a non-generic
//! `#[inline(always)]` helper (`binomial_pair`, `binomial_triple`,
//! `gaussian_moment_numerator`, `gaussian_moment_half_power`,
//! `normalization_denominator`, `normalization_angular_sum`). Each helper
//! evaluates the identical sub-expression in the identical order, so the
//! operation sequence — and therefore the `f64` result — is unchanged.
//!
//! # Guards (constant branches, zero derivative)
//! Two guards live in this file and both are CONSTANT branches in the sense of
//! design §1.2 item 3 — they select a piece, they do not bend one:
//! * `validate_primitive` / `validate_exponent` refuse `exponent <= 0.0` or
//!   non-finite exponents. The test is on `T::value()`, i.e. on the base point,
//!   so a Jet takes the same branch as its value and the refusal is an error
//!   return, never a differentiated quantity. FD gates need every stencil point
//!   to keep the exponent positive; all fixtures here sit at `exponent >= 0.05`
//!   with stencil reach `<= 0.05`, so no displaced sample can reach `0`.
//! * `gaussian_moment` returns exactly `0` for an ODD moment power. This is a
//!   branch on the integer `power`, not on any `T`, so it is a different
//!   (identically zero) function, not a kink: all its derivatives are zero and
//!   FD needs no margin.

use crate::error::{GxtbError, Result};
use crate::jet::{LhsOps, Scalar};

/// One Cartesian Gaussian primitive over the scalar type `T` (the generic overlap value path): `T = f64`
/// on every production path, `T = Jet` when the exponent and/or the centers
/// carry derivative directions.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CartesianGaussianPrimitiveT<T> {
    pub exponent: T,
    pub coefficient: T,
    pub angular: [usize; 3],
}

/// The production (`f64`) primitive.
pub type CartesianGaussianPrimitive = CartesianGaussianPrimitiveT<f64>;

/// A contracted Cartesian Gaussian over the scalar type `T` (design §1.3 (the generic overlap value path)).
#[derive(Clone, Debug, PartialEq)]
pub struct ContractedGaussianT<T> {
    pub center: [T; 3],
    pub primitives: Vec<CartesianGaussianPrimitiveT<T>>,
}

/// The production (`f64`) contracted Gaussian.
pub type ContractedGaussian = ContractedGaussianT<f64>;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OverlapGradient {
    pub overlap: f64,
    pub d_center_a: [f64; 3],
    pub d_center_b: [f64; 3],
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MomentGradient {
    pub moment: f64,
    pub d_center_a: [f64; 3],
    pub d_center_b: [f64; 3],
    pub d_origin: [f64; 3],
}

pub fn primitive_overlap<T: Scalar>(
    primitive_a: CartesianGaussianPrimitiveT<T>,
    center_a: [T; 3],
    primitive_b: CartesianGaussianPrimitiveT<T>,
    center_b: [T; 3],
) -> Result<T>
where
    f64: LhsOps<T>,
{
    validate_primitive(primitive_a)?;
    validate_primitive(primitive_b)?;
    let norm_a = cartesian_primitive_normalization(primitive_a.exponent, primitive_a.angular);
    let norm_b = cartesian_primitive_normalization(primitive_b.exponent, primitive_b.angular);
    Ok(primitive_a.coefficient
        * primitive_b.coefficient
        * norm_a
        * norm_b
        * primitive_overlap_raw(
            primitive_a.exponent,
            primitive_a.angular,
            center_a,
            primitive_b.exponent,
            primitive_b.angular,
            center_b,
        ))
}

pub fn primitive_moment<T: Scalar>(
    primitive_a: CartesianGaussianPrimitiveT<T>,
    center_a: [T; 3],
    primitive_b: CartesianGaussianPrimitiveT<T>,
    center_b: [T; 3],
    moment_origin: [T; 3],
    moment_power: [usize; 3],
) -> Result<T>
where
    f64: LhsOps<T>,
{
    validate_primitive(primitive_a)?;
    validate_primitive(primitive_b)?;
    let norm_a = cartesian_primitive_normalization(primitive_a.exponent, primitive_a.angular);
    let norm_b = cartesian_primitive_normalization(primitive_b.exponent, primitive_b.angular);
    Ok(primitive_a.coefficient
        * primitive_b.coefficient
        * norm_a
        * norm_b
        * primitive_moment_raw(
            primitive_a.exponent,
            primitive_a.angular,
            center_a,
            primitive_b.exponent,
            primitive_b.angular,
            center_b,
            moment_origin,
            moment_power,
        ))
}

/// Contracted moments for MULTIPLE cartesian powers in one pass over the
/// primitive pairs. The per-axis 1D moments are evaluated once per primitive
/// pair (orders 0..=max requested) and shared across all powers; each power's
/// accumulation replicates `moment_cgto` exactly (identical factors and
/// summation order), so the results are bit-identical to per-power calls while
/// avoiding the repeated normalization/validation/1D-integral work (the AES
/// moment-block build evaluates 9 powers per AO pair).
pub fn moment_cgto_multi(
    a: &ContractedGaussian,
    b: &ContractedGaussian,
    moment_origin: [f64; 3],
    moment_powers: &[[usize; 3]],
    out: &mut [f64],
) -> Result<()> {
    if out.len() != moment_powers.len() {
        return Err(GxtbError::DimensionMismatch {
            context: "moment_cgto_multi output length".to_string(),
            expected: format!("{} moments", moment_powers.len()),
            actual: format!("{} outputs", out.len()),
        });
    }
    let mut max_order = [0usize; 3];
    for power in moment_powers {
        for axis in 0..3 {
            max_order[axis] = max_order[axis].max(power[axis]);
        }
    }
    let mut one_d = [
        vec![0.0; max_order[0] + 1],
        vec![0.0; max_order[1] + 1],
        vec![0.0; max_order[2] + 1],
    ];
    out.fill(0.0);
    for &primitive_a in &a.primitives {
        validate_primitive(primitive_a)?;
        let norm_a = cartesian_primitive_normalization(primitive_a.exponent, primitive_a.angular);
        for &primitive_b in &b.primitives {
            validate_primitive(primitive_b)?;
            let norm_b =
                cartesian_primitive_normalization(primitive_b.exponent, primitive_b.angular);
            let scale = primitive_a.coefficient * primitive_b.coefficient * norm_a * norm_b;
            for axis in 0..3 {
                moment_1d_orders(
                    primitive_a.angular[axis],
                    primitive_b.angular[axis],
                    primitive_a.exponent,
                    primitive_b.exponent,
                    a.center[axis],
                    b.center[axis],
                    moment_origin[axis],
                    &mut one_d[axis],
                );
            }
            for (index, power) in moment_powers.iter().enumerate() {
                // Same association as primitive_moment_raw: ((1*Ix)*Iy)*Iz.
                let raw = ((1.0 * one_d[0][power[0]]) * one_d[1][power[1]]) * one_d[2][power[2]];
                out[index] += scale * raw;
            }
        }
    }
    Ok(())
}

/// `moment_cgto_multi` over several coefficient SETS that share the same
/// exponents, angular tuples, and centers: the per-primitive-pair 1D integrals
/// are evaluated once and contracted with each set's coefficient product. The
/// per-set results are bit-identical to independent `moment_cgto_multi` calls
/// (identical factors and summation order). Used to build a shell pair's base
/// moment block together with its q-vSZP coefficient-response blocks (up to 5
/// contractions) in one pass. `out` is set-major: `out[set * n_powers + power]`.
#[allow(clippy::too_many_arguments)]
pub fn moment_cgto_multi_sets(
    center_a: [f64; 3],
    center_b: [f64; 3],
    exponents_a: &[f64],
    exponents_b: &[f64],
    angular_a: [usize; 3],
    angular_b: [usize; 3],
    coefficient_sets: &[(&[f64], &[f64])],
    moment_origin: [f64; 3],
    moment_powers: &[[usize; 3]],
    out: &mut [f64],
) -> Result<()> {
    if out.len() != coefficient_sets.len() * moment_powers.len() {
        return Err(GxtbError::DimensionMismatch {
            context: "moment_cgto_multi_sets output length".to_string(),
            expected: format!("{} moments", coefficient_sets.len() * moment_powers.len()),
            actual: format!("{} outputs", out.len()),
        });
    }
    for (index, (left, right)) in coefficient_sets.iter().enumerate() {
        if left.len() != exponents_a.len() || right.len() != exponents_b.len() {
            return Err(GxtbError::DimensionMismatch {
                context: format!("moment_cgto_multi_sets coefficient set {index}"),
                expected: format!(
                    "{} left and {} right coefficients",
                    exponents_a.len(),
                    exponents_b.len()
                ),
                actual: format!("{} left and {} right coefficients", left.len(), right.len()),
            });
        }
    }
    let mut max_order = [0usize; 3];
    for power in moment_powers {
        for axis in 0..3 {
            max_order[axis] = max_order[axis].max(power[axis]);
        }
    }
    let mut one_d = [
        vec![0.0; max_order[0] + 1],
        vec![0.0; max_order[1] + 1],
        vec![0.0; max_order[2] + 1],
    ];
    let n_powers = moment_powers.len();
    out.fill(0.0);
    for (index_a, &exponent_a) in exponents_a.iter().enumerate() {
        validate_exponent(exponent_a)?;
        let norm_a = cartesian_primitive_normalization(exponent_a, angular_a);
        for (index_b, &exponent_b) in exponents_b.iter().enumerate() {
            validate_exponent(exponent_b)?;
            let norm_b = cartesian_primitive_normalization(exponent_b, angular_b);
            for axis in 0..3 {
                moment_1d_orders(
                    angular_a[axis],
                    angular_b[axis],
                    exponent_a,
                    exponent_b,
                    center_a[axis],
                    center_b[axis],
                    moment_origin[axis],
                    &mut one_d[axis],
                );
            }
            for (set, (left, right)) in coefficient_sets.iter().enumerate() {
                let scale = left[index_a] * right[index_b] * norm_a * norm_b;
                let base = set * n_powers;
                for (index, power) in moment_powers.iter().enumerate() {
                    // Same association as primitive_moment_raw: ((1*Ix)*Iy)*Iz.
                    let raw =
                        ((1.0 * one_d[0][power[0]]) * one_d[1][power[1]]) * one_d[2][power[2]];
                    out[base + index] += scale * raw;
                }
            }
        }
    }
    Ok(())
}

fn validate_exponent(exponent: f64) -> Result<()> {
    if exponent <= 0.0 || !exponent.is_finite() {
        return Err(GxtbError::InvalidInput(format!(
            "Gaussian exponent must be positive and finite, got {exponent}"
        )));
    }
    Ok(())
}

/// Batched `moment_grad_cgto`: moments and center/origin derivatives for
/// MULTIPLE cartesian powers in one pass over the primitive pairs.
#[derive(Clone, Debug)]
pub struct MomentGradBatch {
    pub moment: Vec<f64>,
    pub d_center_a: Vec<[f64; 3]>,
    pub d_center_b: Vec<[f64; 3]>,
    pub d_origin: Vec<[f64; 3]>,
}

/// Per-axis 1D moment tables for one primitive pair: the base angular pair and
/// the four +-1 shifted variants needed by the center derivatives.
struct GradOneDimTables {
    base: [Vec<f64>; 3],
    a_lower: [Vec<f64>; 3],
    a_higher: [Vec<f64>; 3],
    b_lower: [Vec<f64>; 3],
    b_higher: [Vec<f64>; 3],
}

/// `moment_grad_cgto` for many powers in one primitive-pair pass: the per-axis
/// 1D moments (base angulars plus the +-1 shifted variants used by the center
/// derivatives) are evaluated once per primitive pair and shared across all
/// powers. Every output replicates the reference arithmetic exactly (identical
/// factors, products, and summation order), so the results are bit-identical
/// to per-power `moment_grad_cgto` calls (locked by
/// `moment_grad_cgto_multi_matches_per_power_calls`). This kernel carries the
/// geometric (center) derivative sweeps of the AES and H0-multipole gradient
/// builds, which evaluate 9-10 powers per AO pair.
pub fn moment_grad_cgto_multi(
    a: &ContractedGaussian,
    b: &ContractedGaussian,
    moment_origin: [f64; 3],
    moment_powers: &[[usize; 3]],
) -> Result<MomentGradBatch> {
    let n_powers = moment_powers.len();
    let mut out = MomentGradBatch {
        moment: vec![0.0; n_powers],
        d_center_a: vec![[0.0; 3]; n_powers],
        d_center_b: vec![[0.0; 3]; n_powers],
        d_origin: vec![[0.0; 3]; n_powers],
    };
    let mut max_order = [0usize; 3];
    for power in moment_powers {
        for axis in 0..3 {
            max_order[axis] = max_order[axis].max(power[axis]);
        }
    }
    let make = || {
        [
            vec![0.0; max_order[0] + 1],
            vec![0.0; max_order[1] + 1],
            vec![0.0; max_order[2] + 1],
        ]
    };
    let mut tables = GradOneDimTables {
        base: make(),
        a_lower: make(),
        a_higher: make(),
        b_lower: make(),
        b_higher: make(),
    };

    for &primitive_a in &a.primitives {
        validate_primitive(primitive_a)?;
        let norm_a = cartesian_primitive_normalization(primitive_a.exponent, primitive_a.angular);
        for &primitive_b in &b.primitives {
            validate_primitive(primitive_b)?;
            let norm_b =
                cartesian_primitive_normalization(primitive_b.exponent, primitive_b.angular);
            let scale = primitive_a.coefficient * primitive_b.coefficient * norm_a * norm_b;
            let angular_a = primitive_a.angular;
            let angular_b = primitive_b.angular;
            for axis in 0..3 {
                let fill = |ia: usize, ib: usize, slot: &mut Vec<f64>| {
                    moment_1d_orders(
                        ia,
                        ib,
                        primitive_a.exponent,
                        primitive_b.exponent,
                        a.center[axis],
                        b.center[axis],
                        moment_origin[axis],
                        slot,
                    );
                };
                fill(angular_a[axis], angular_b[axis], &mut tables.base[axis]);
                if angular_a[axis] > 0 {
                    fill(
                        angular_a[axis] - 1,
                        angular_b[axis],
                        &mut tables.a_lower[axis],
                    );
                }
                fill(
                    angular_a[axis] + 1,
                    angular_b[axis],
                    &mut tables.a_higher[axis],
                );
                if angular_b[axis] > 0 {
                    fill(
                        angular_a[axis],
                        angular_b[axis] - 1,
                        &mut tables.b_lower[axis],
                    );
                }
                fill(
                    angular_a[axis],
                    angular_b[axis] + 1,
                    &mut tables.b_higher[axis],
                );
            }
            // Product with ONE axis substituted by an alternate 1D table, in
            // the same ((1*Ix)*Iy)*Iz association as primitive_moment_raw.
            let raw_with = |power: &[usize; 3], axis: usize, table: &[Vec<f64>; 3]| -> f64 {
                let mut value = 1.0;
                for component in 0..3 {
                    let source = if component == axis {
                        table
                    } else {
                        &tables.base
                    };
                    value *= source[component][power[component]];
                }
                value
            };
            for (index, power) in moment_powers.iter().enumerate() {
                let raw_base = ((1.0 * tables.base[0][power[0]]) * tables.base[1][power[1]])
                    * tables.base[2][power[2]];
                out.moment[index] += scale * raw_base;
                for axis in 0..3 {
                    let lower_a = if angular_a[axis] == 0 {
                        0.0
                    } else {
                        -(angular_a[axis] as f64) * raw_with(power, axis, &tables.a_lower)
                    };
                    let higher_a =
                        2.0 * primitive_a.exponent * raw_with(power, axis, &tables.a_higher);
                    out.d_center_a[index][axis] += scale * (lower_a + higher_a);

                    let lower_b = if angular_b[axis] == 0 {
                        0.0
                    } else {
                        -(angular_b[axis] as f64) * raw_with(power, axis, &tables.b_lower)
                    };
                    let higher_b =
                        2.0 * primitive_b.exponent * raw_with(power, axis, &tables.b_higher);
                    out.d_center_b[index][axis] += scale * (lower_b + higher_b);

                    if power[axis] > 0 {
                        let mut lower_power = *power;
                        lower_power[axis] -= 1;
                        let raw_lower = ((1.0 * tables.base[0][lower_power[0]])
                            * tables.base[1][lower_power[1]])
                            * tables.base[2][lower_power[2]];
                        out.d_origin[index][axis] += -(power[axis] as f64) * (scale * raw_lower);
                    }
                }
            }
        }
    }
    Ok(out)
}

/// [`moment_grad_cgto_multi`] of every Cartesian function pair of two SHELLS,
/// `[tuple_a · n_b + tuple_b]` — each batch BIT FOR BIT what the per-pair
/// call returns (gated with `to_bits`).
///
/// The per-pair call fills the 1D moment orders of its own `(i, j)` and of
/// the four `±1` neighbours per axis for every primitive pair; those values
/// depend only on the primitive pair, the axis and `(i, j)`, so here each
/// needed `(i, j)` (`i ≤ l_a + 1, j ≤ l_b` or `i ≤ l_a, j ≤ l_b + 1`) is filled
/// once per primitive pair and axis by the same `moment_1d_orders` call, and
/// every Cartesian pair then runs the per-pair power loop unchanged on those
/// tables: `scale = ((c_a·c_b)·N_a)·N_b`, the `((1·I_x)·I_y)·I_z` products
/// with one axis substituted, accumulated from zero in `(a, b)` order.
///
/// # Errors
/// The per-pair route's refusal of a non-positive or non-finite exponent.
pub(crate) fn moment_grad_blocks_shells(
    a: &ShellFunctions<'_, f64>,
    b: &ShellFunctions<'_, f64>,
    moment_origin: [f64; 3],
    moment_powers: &[[usize; 3]],
) -> Result<Vec<MomentGradBatch>> {
    let tuples_a = crate::formula::diatomic::cartesian_angular_tuples(a.angular_momentum);
    let tuples_b = crate::formula::diatomic::cartesian_angular_tuples(b.angular_momentum);
    let n_powers = moment_powers.len();
    let empty = || MomentGradBatch {
        moment: vec![0.0; n_powers],
        d_center_a: vec![[0.0; 3]; n_powers],
        d_center_b: vec![[0.0; 3]; n_powers],
        d_origin: vec![[0.0; 3]; n_powers],
    };
    let mut out: Vec<MomentGradBatch> = (0..tuples_a.len() * tuples_b.len())
        .map(|_| empty())
        .collect();
    let (na, nb) = (a.primitives(), b.primitives());
    if na == 0 || nb == 0 {
        return Ok(out);
    }
    let shared = shell_pair_primitives(a, b, &tuples_a, &tuples_b)?;
    let mut max_order = [0usize; 3];
    for power in moment_powers {
        for axis in 0..3 {
            max_order[axis] = max_order[axis].max(power[axis]);
        }
    }
    // One `moment_1d_table` run per (primitive pair, axis) over `i ≤ l_a + 1`,
    // `j ≤ l_b + 1` and the orders `0..=max_order[axis]`: each entry is the
    // value `moment_1d(i, j, q, …)` returns, which is the value the per-pair
    // route's `moment_1d_orders(i, j, …)[q]` holds (the same terms in the same
    // `(m, n, t)` order, `((C(i,m)·C(j,n))·C(q,t))·s_a^…·s_b^…·s_q^…·G`), so
    // the batches are unchanged while the shift powers and Gaussian moments
    // are formed once per run instead of once per term. `start` records where
    // each run begins (the runs differ in length by axis).
    let (width_a, width_b) = (a.angular_momentum + 2, b.angular_momentum + 2);
    let mut one_d: Vec<f64> = Vec::new();
    let mut start = Vec::with_capacity(na * nb * 3);
    for pa in 0..na {
        for pb in 0..nb {
            for axis in 0..3 {
                start.push(one_d.len());
                moment_1d_table(
                    width_a - 1,
                    width_b - 1,
                    max_order[axis],
                    a.exponents[pa],
                    b.exponents[pb],
                    a.center[axis],
                    b.center[axis],
                    moment_origin[axis],
                    &mut one_d,
                );
            }
        }
    }
    let table = |pair: usize, axis: usize, i: usize, j: usize| -> &[f64] {
        let width_q = max_order[axis] + 1;
        let begin = start[pair * 3 + axis] + (i * width_b + j) * width_q;
        &one_d[begin..begin + width_q]
    };
    for (ia, &angular_a) in tuples_a.iter().enumerate() {
        for (ib, &angular_b) in tuples_b.iter().enumerate() {
            let batch = &mut out[ia * tuples_b.len() + ib];
            for pa in 0..na {
                for pb in 0..nb {
                    let pair = pa * nb + pb;
                    let scale = shared.coefficient_products[pair]
                        * shared.norms_a[pa][ia]
                        * shared.norms_b[pb][ib];
                    let base: [&[f64]; 3] = std::array::from_fn(|axis| {
                        table(pair, axis, angular_a[axis], angular_b[axis])
                    });
                    let raw_with = |power: &[usize; 3], axis: usize, alternate: &[f64]| -> f64 {
                        let mut value = 1.0;
                        for component in 0..3 {
                            let source = if component == axis {
                                alternate
                            } else {
                                base[component]
                            };
                            value *= source[power[component]];
                        }
                        value
                    };
                    for (index, power) in moment_powers.iter().enumerate() {
                        let raw_base =
                            ((1.0 * base[0][power[0]]) * base[1][power[1]]) * base[2][power[2]];
                        batch.moment[index] += scale * raw_base;
                        for axis in 0..3 {
                            let (i, j) = (angular_a[axis], angular_b[axis]);
                            let lower_a = if i == 0 {
                                0.0
                            } else {
                                -(i as f64) * raw_with(power, axis, table(pair, axis, i - 1, j))
                            };
                            let higher_a = 2.0
                                * a.exponents[pa]
                                * raw_with(power, axis, table(pair, axis, i + 1, j));
                            batch.d_center_a[index][axis] += scale * (lower_a + higher_a);

                            let lower_b = if j == 0 {
                                0.0
                            } else {
                                -(j as f64) * raw_with(power, axis, table(pair, axis, i, j - 1))
                            };
                            let higher_b = 2.0
                                * b.exponents[pb]
                                * raw_with(power, axis, table(pair, axis, i, j + 1));
                            batch.d_center_b[index][axis] += scale * (lower_b + higher_b);

                            if power[axis] > 0 {
                                let mut lower_power = *power;
                                lower_power[axis] -= 1;
                                let raw_lower = ((1.0 * base[0][lower_power[0]])
                                    * base[1][lower_power[1]])
                                    * base[2][lower_power[2]];
                                batch.d_origin[index][axis] +=
                                    -(power[axis] as f64) * (scale * raw_lower);
                            }
                        }
                    }
                }
            }
        }
    }
    Ok(out)
}

/// [`moment_cgto_multi_sets`] of every Cartesian function pair of two SHELLS,
/// flat `[((set · n_powers + power) · n_a + tuple_a) · n_b + tuple_b]` — each
/// value BIT FOR BIT what the per-pair call returns (gated with `to_bits`).
/// With the one set `(c_a, c_b)` it is [`moment_cgto_multi`] of the shells'
/// contracted functions, entry for entry.
///
/// The per-pair call fills `moment_1d_orders(i, j, …)` for its own `(i, j)`
/// on every primitive pair and axis; those orders depend only on the
/// primitive pair, the axis and `(i, j)`, so here every `(i ≤ l_a, j ≤ l_b)`
/// is filled once per primitive pair and axis by the same call, and every
/// Cartesian pair then runs the per-pair loop unchanged on those tables:
/// `scale = ((c_a·c_b)·N_a)·N_b` per set, `((1·I_x)·I_y)·I_z` per power,
/// accumulated from zero in `(a, b)` order.
///
/// # Errors
/// The per-pair route's refusals: a coefficient set whose lengths are not
/// the exponent counts, and a non-positive or non-finite exponent (checked
/// in the per-pair order, so the same one is reported first).
pub(crate) fn moment_blocks_shells_sets(
    left: (usize, [f64; 3], &[f64]),
    right: (usize, [f64; 3], &[f64]),
    moment_origin: [f64; 3],
    moment_powers: &[[usize; 3]],
    sets: &[(&[f64], &[f64])],
) -> Result<Vec<f64>> {
    let (angular_a, center_a, exponents_a) = left;
    let (angular_b, center_b, exponents_b) = right;
    let (na, nb) = (exponents_a.len(), exponents_b.len());
    for (index, (left, right)) in sets.iter().enumerate() {
        if left.len() != na || right.len() != nb {
            return Err(GxtbError::DimensionMismatch {
                context: format!("moment_blocks_shells_sets coefficient set {index}"),
                expected: format!("{na} left and {nb} right coefficients"),
                actual: format!("{} left and {} right coefficients", left.len(), right.len()),
            });
        }
    }
    let tuples_a = crate::formula::diatomic::cartesian_angular_tuples(angular_a);
    let tuples_b = crate::formula::diatomic::cartesian_angular_tuples(angular_b);
    let (count_a, count_b) = (tuples_a.len(), tuples_b.len());
    let n_powers = moment_powers.len();
    let mut out = vec![0.0; sets.len() * n_powers * count_a * count_b];
    for &exponent_a in exponents_a {
        validate_exponent(exponent_a)?;
        for &exponent_b in exponents_b {
            validate_exponent(exponent_b)?;
        }
    }
    if out.is_empty() || na == 0 || nb == 0 {
        return Ok(out);
    }
    let mut max_order = [0usize; 3];
    for power in moment_powers {
        for axis in 0..3 {
            max_order[axis] = max_order[axis].max(power[axis]);
        }
    }
    // One `moment_1d_table` run per (primitive pair, axis) over `i ≤ l_a`,
    // `j ≤ l_b` and the orders `0..=max_order[axis]` — each entry the value
    // the per-pair route's `moment_1d_orders(i, j, …)[q]` holds, as in
    // [`moment_grad_blocks_shells`].
    let width_b = angular_b + 1;
    let mut one_d: Vec<f64> = Vec::new();
    let mut start = Vec::with_capacity(na * nb * 3);
    for &exponent_a in exponents_a {
        for &exponent_b in exponents_b {
            for axis in 0..3 {
                start.push(one_d.len());
                moment_1d_table(
                    angular_a,
                    angular_b,
                    max_order[axis],
                    exponent_a,
                    exponent_b,
                    center_a[axis],
                    center_b[axis],
                    moment_origin[axis],
                    &mut one_d,
                );
            }
        }
    }
    let norms_a: Vec<Vec<f64>> = exponents_a
        .iter()
        .map(|&exponent| {
            tuples_a
                .iter()
                .map(|&tuple| cartesian_primitive_normalization(exponent, tuple))
                .collect()
        })
        .collect();
    let norms_b: Vec<Vec<f64>> = exponents_b
        .iter()
        .map(|&exponent| {
            tuples_b
                .iter()
                .map(|&tuple| cartesian_primitive_normalization(exponent, tuple))
                .collect()
        })
        .collect();
    let block = count_a * count_b;
    let mut raw = vec![0.0; n_powers];
    for (ia, &tuple_a) in tuples_a.iter().enumerate() {
        for (ib, &tuple_b) in tuples_b.iter().enumerate() {
            for pa in 0..na {
                for pb in 0..nb {
                    let pair = pa * nb + pb;
                    let axes: [&[f64]; 3] = std::array::from_fn(|axis| {
                        let width_q = max_order[axis] + 1;
                        let begin = start[pair * 3 + axis]
                            + (tuple_a[axis] * width_b + tuple_b[axis]) * width_q;
                        &one_d[begin..begin + width_q]
                    });
                    for (value, power) in raw.iter_mut().zip(moment_powers) {
                        // Same association as primitive_moment_raw: ((1*Ix)*Iy)*Iz.
                        *value =
                            ((1.0 * axes[0][power[0]]) * axes[1][power[1]]) * axes[2][power[2]];
                    }
                    for (set, (left, right)) in sets.iter().enumerate() {
                        let scale = left[pa] * right[pb] * norms_a[pa][ia] * norms_b[pb][ib];
                        for (power, value) in raw.iter().enumerate() {
                            out[(set * n_powers + power) * block + ia * count_b + ib] +=
                                scale * value;
                        }
                    }
                }
            }
        }
    }
    Ok(out)
}

/// [`moment_blocks_shells_sets`] for every set in `sets` PLUS the
/// [`moment_grad_blocks_shells`] batches for the base pair `sets[0]`, from ONE
/// `moment_1d_table` build per (primitive pair, axis).
///
/// A table entry `(i, j, q)` depends only on the primitive pair, the axis and
/// `(i, j, q)` — never on how wide the run is — so the gradient-width table
/// holds the value-width entries bit for bit. Both contraction loops below
/// are the two kernels' loops verbatim (same nesting, same scales, same
/// association), only reading the shared table with the wide stride, hence
/// the flat values are entry for entry what [`moment_blocks_shells_sets`]
/// returns and the batches are what [`moment_grad_blocks_shells`] returns.
///
/// This is the H0-anisotropy pair path: its value pass (base + q-vSZP
/// response sets) and its centre-derivative pass share exponents, centres,
/// origin and powers, so one table serves both. `sets` must be non-empty
/// (`sets[0]` is the base pair the gradient batches contract); the set-dimension
/// and exponent validations run in the value kernel's order, then the
/// primitive validation of the gradient kernel, so the first refusal is the
/// same one the two separate calls report.
pub(crate) fn moment_blocks_and_grad_shells_sets(
    left: (usize, [f64; 3], &[f64]),
    right: (usize, [f64; 3], &[f64]),
    moment_origin: [f64; 3],
    moment_powers: &[[usize; 3]],
    sets: &[(&[f64], &[f64])],
) -> Result<(Vec<f64>, Vec<MomentGradBatch>)> {
    let (angular_a, center_a, exponents_a) = left;
    let (angular_b, center_b, exponents_b) = right;
    let (na, nb) = (exponents_a.len(), exponents_b.len());
    let (base_left, base_right) = sets.first().ok_or_else(|| GxtbError::DimensionMismatch {
        context: "moment_blocks_and_grad_shells_sets coefficient sets".to_string(),
        expected: "at least the base coefficient pair".to_string(),
        actual: "no sets".to_string(),
    })?;
    for (index, (set_left, set_right)) in sets.iter().enumerate() {
        if set_left.len() != na || set_right.len() != nb {
            return Err(GxtbError::DimensionMismatch {
                context: format!("moment_blocks_and_grad_shells_sets coefficient set {index}"),
                expected: format!("{na} left and {nb} right coefficients"),
                actual: format!(
                    "{} left and {} right coefficients",
                    set_left.len(),
                    set_right.len()
                ),
            });
        }
    }
    let tuples_a = crate::formula::diatomic::cartesian_angular_tuples(angular_a);
    let tuples_b = crate::formula::diatomic::cartesian_angular_tuples(angular_b);
    let (count_a, count_b) = (tuples_a.len(), tuples_b.len());
    let n_powers = moment_powers.len();
    for &exponent_a in exponents_a {
        validate_exponent(exponent_a)?;
        for &exponent_b in exponents_b {
            validate_exponent(exponent_b)?;
        }
    }
    // Gradient batches in the all-zero shape the gradient kernel returns
    // before any primitive pair.
    let empty_batch = || MomentGradBatch {
        moment: vec![0.0; n_powers],
        d_center_a: vec![[0.0; 3]; n_powers],
        d_center_b: vec![[0.0; 3]; n_powers],
        d_origin: vec![[0.0; 3]; n_powers],
    };
    let mut batches: Vec<MomentGradBatch> = (0..count_a * count_b).map(|_| empty_batch()).collect();
    if na == 0 || nb == 0 {
        let block = count_a * count_b;
        return Ok((vec![0.0; sets.len() * n_powers * block], batches));
    }
    // The gradient kernel's shared primitive data (validation + norms +
    // base coefficient products), over the base pair.
    let base_a = ShellFunctions {
        angular_momentum: angular_a,
        center: center_a,
        exponents: exponents_a,
        coefficients: base_left,
    };
    let base_b = ShellFunctions {
        angular_momentum: angular_b,
        center: center_b,
        exponents: exponents_b,
        coefficients: base_right,
    };
    let shared = shell_pair_primitives(&base_a, &base_b, &tuples_a, &tuples_b)?;
    let mut max_order = [0usize; 3];
    for power in moment_powers {
        for axis in 0..3 {
            max_order[axis] = max_order[axis].max(power[axis]);
        }
    }
    // The ONE table: gradient widths (`i <= l_a + 1`, `j <= l_b + 1`), which
    // contain the value entries bit for bit (see the module docs above).
    let (width_a, width_b) = (angular_a + 2, angular_b + 2);
    let mut one_d: Vec<f64> = Vec::new();
    let mut start = Vec::with_capacity(na * nb * 3);
    for pa in 0..na {
        for pb in 0..nb {
            for axis in 0..3 {
                start.push(one_d.len());
                moment_1d_table(
                    width_a - 1,
                    width_b - 1,
                    max_order[axis],
                    exponents_a[pa],
                    exponents_b[pb],
                    center_a[axis],
                    center_b[axis],
                    moment_origin[axis],
                    &mut one_d,
                );
            }
        }
    }
    let table = |pair: usize, axis: usize, i: usize, j: usize| -> &[f64] {
        let width_q = max_order[axis] + 1;
        let begin = start[pair * 3 + axis] + (i * width_b + j) * width_q;
        &one_d[begin..begin + width_q]
    };
    // Value contraction over every set (the value kernel's loop on the wide
    // table: same nesting, same scales, same association).
    let norms_a: Vec<Vec<f64>> = exponents_a
        .iter()
        .map(|&exponent| {
            tuples_a
                .iter()
                .map(|&tuple| cartesian_primitive_normalization(exponent, tuple))
                .collect()
        })
        .collect();
    let norms_b: Vec<Vec<f64>> = exponents_b
        .iter()
        .map(|&exponent| {
            tuples_b
                .iter()
                .map(|&tuple| cartesian_primitive_normalization(exponent, tuple))
                .collect()
        })
        .collect();
    let block = count_a * count_b;
    let mut values = vec![0.0; sets.len() * n_powers * block];
    let mut raw = vec![0.0; n_powers];
    for (ia, &tuple_a) in tuples_a.iter().enumerate() {
        for (ib, &tuple_b) in tuples_b.iter().enumerate() {
            for pa in 0..na {
                for pb in 0..nb {
                    let pair = pa * nb + pb;
                    let axes: [&[f64]; 3] =
                        std::array::from_fn(|axis| table(pair, axis, tuple_a[axis], tuple_b[axis]));
                    for (value, power) in raw.iter_mut().zip(moment_powers) {
                        // Same association as primitive_moment_raw: ((1*Ix)*Iy)*Iz.
                        *value =
                            ((1.0 * axes[0][power[0]]) * axes[1][power[1]]) * axes[2][power[2]];
                    }
                    for (set, (set_left, set_right)) in sets.iter().enumerate() {
                        let scale =
                            set_left[pa] * set_right[pb] * norms_a[pa][ia] * norms_b[pb][ib];
                        for (power, value) in raw.iter().enumerate() {
                            values[(set * n_powers + power) * block + ia * count_b + ib] +=
                                scale * value;
                        }
                    }
                }
            }
        }
    }
    // Gradient contraction for the base pair (the gradient kernel's loop
    // verbatim on the same table).
    for (ia, &angular_a_tuple) in tuples_a.iter().enumerate() {
        for (ib, &angular_b_tuple) in tuples_b.iter().enumerate() {
            let batch = &mut batches[ia * tuples_b.len() + ib];
            for pa in 0..na {
                for pb in 0..nb {
                    let pair = pa * nb + pb;
                    let scale = shared.coefficient_products[pair]
                        * shared.norms_a[pa][ia]
                        * shared.norms_b[pb][ib];
                    let base: [&[f64]; 3] = std::array::from_fn(|axis| {
                        table(pair, axis, angular_a_tuple[axis], angular_b_tuple[axis])
                    });
                    let raw_with = |power: &[usize; 3], axis: usize, alternate: &[f64]| -> f64 {
                        let mut value = 1.0;
                        for component in 0..3 {
                            let source = if component == axis {
                                alternate
                            } else {
                                base[component]
                            };
                            value *= source[power[component]];
                        }
                        value
                    };
                    for (index, power) in moment_powers.iter().enumerate() {
                        let raw_base =
                            ((1.0 * base[0][power[0]]) * base[1][power[1]]) * base[2][power[2]];
                        batch.moment[index] += scale * raw_base;
                        for axis in 0..3 {
                            let (i, j) = (angular_a_tuple[axis], angular_b_tuple[axis]);
                            let lower_a = if i == 0 {
                                0.0
                            } else {
                                -(i as f64) * raw_with(power, axis, table(pair, axis, i - 1, j))
                            };
                            let higher_a = 2.0
                                * exponents_a[pa]
                                * raw_with(power, axis, table(pair, axis, i + 1, j));
                            batch.d_center_a[index][axis] += scale * (lower_a + higher_a);

                            let lower_b = if j == 0 {
                                0.0
                            } else {
                                -(j as f64) * raw_with(power, axis, table(pair, axis, i, j - 1))
                            };
                            let higher_b = 2.0
                                * exponents_b[pb]
                                * raw_with(power, axis, table(pair, axis, i, j + 1));
                            batch.d_center_b[index][axis] += scale * (lower_b + higher_b);

                            if power[axis] > 0 {
                                let mut lower_power = *power;
                                lower_power[axis] -= 1;
                                let raw_lower = ((1.0 * base[0][lower_power[0]])
                                    * base[1][lower_power[1]])
                                    * base[2][lower_power[2]];
                                batch.d_origin[index][axis] +=
                                    -(power[axis] as f64) * (scale * raw_lower);
                            }
                        }
                    }
                }
            }
        }
    }
    Ok((values, batches))
}
/// coefficient set's weighted moment block contracted with the Cartesian
/// weight — values, `∂/∂B` and `∂²/∂B∂B`.
#[derive(Clone, Debug, Default)]
pub(crate) struct LeftOriginMomentContraction {
    /// One per value set.
    pub(crate) values: Vec<f64>,
    /// One per gradient set, `[axis]`.
    pub(crate) gradients: Vec<[f64; 3]>,
    /// `[a][b]` of the Hessian set (symmetric).
    pub(crate) hessian: [[f64; 3]; 3],
}

/// The operator `Ω = Σ_p w_p (r − A)^p` between the functions of two shells,
/// with the moment origin ON the left center `A`, contracted with a Cartesian
/// weight `W[ia · n_b + ib]`: for every value set `Σ W ⟨a|Ω|b⟩`, for every
/// gradient set `Σ W ∂⟨a|Ω|b⟩/∂B`, and for the Hessian set
/// `Σ W ∂²⟨a|Ω|b⟩/∂B∂B`.
///
/// With the origin on `A` the integral is a function of `B − A` alone, so the
/// derivatives with respect to the left center MOVING WITH its origin are
/// `−∂/∂B` and `+∂²/∂B∂B` (and the mixed block `−∂²/∂B∂B`): these three
/// objects are every position derivative such a pair has. `∂/∂B` of a
/// Cartesian Gaussian is `2β G_{j+1} − j G_{j−1}` per axis and its second
/// derivative `4β² G_{j+2} − 2β(2j+1) G_j + j(j−1) G_{j−2}`, so one
/// `moment_1d_table` run per (primitive pair, axis) over `i ≤ l_a`,
/// `j ≤ l_b + 2` and the orders `0..=2` serves every power, every set and
/// every derivative; the powers are folded with their weights before the
/// sets are applied.
///
/// # Errors
/// A coefficient set whose lengths are not the exponent counts, a weight of
/// the wrong length, a power above second order, or a non-positive /
/// non-finite exponent.
#[allow(clippy::type_complexity)]
pub(crate) fn left_origin_moment_contractions(
    left: (usize, [f64; 3], &[f64]),
    right: (usize, [f64; 3], &[f64]),
    powers: &[([usize; 3], f64)],
    weight: &[f64],
    value_sets: &[(&[f64], &[f64])],
    gradient_sets: &[(&[f64], &[f64])],
    hessian_set: (&[f64], &[f64]),
) -> Result<LeftOriginMomentContraction> {
    let (angular_a, center_a, exponents_a) = left;
    let (angular_b, center_b, exponents_b) = right;
    let (na, nb) = (exponents_a.len(), exponents_b.len());
    let sets = value_sets
        .iter()
        .chain(gradient_sets)
        .chain(std::iter::once(&hessian_set));
    for (index, (left, right)) in sets.enumerate() {
        if left.len() != na || right.len() != nb {
            return Err(GxtbError::DimensionMismatch {
                context: format!("left_origin_moment_contractions coefficient set {index}"),
                expected: format!("{na} left and {nb} right coefficients"),
                actual: format!("{} left and {} right coefficients", left.len(), right.len()),
            });
        }
    }
    for &exponent in exponents_a.iter().chain(exponents_b) {
        validate_exponent(exponent)?;
    }
    if let Some((power, _)) = powers
        .iter()
        .find(|(power, _)| power.iter().sum::<usize>() > 2)
    {
        return Err(GxtbError::InvalidInput(format!(
            "left_origin_moment_contractions: moment power {power:?} is above second order"
        )));
    }
    let tuples_a = crate::formula::diatomic::cartesian_angular_tuples(angular_a);
    let tuples_b = crate::formula::diatomic::cartesian_angular_tuples(angular_b);
    let (count_a, count_b) = (tuples_a.len(), tuples_b.len());
    if weight.len() != count_a * count_b {
        return Err(GxtbError::DimensionMismatch {
            context: "left_origin_moment_contractions weight".to_string(),
            expected: format!("{} Cartesian entries", count_a * count_b),
            actual: format!("{} entries", weight.len()),
        });
    }
    let mut out = LeftOriginMomentContraction {
        values: vec![0.0; value_sets.len()],
        gradients: vec![[0.0; 3]; gradient_sets.len()],
        hessian: [[0.0; 3]; 3],
    };
    if na == 0 || nb == 0 || weight.iter().all(|&w| w == 0.0) {
        return Ok(out);
    }
    // One table run per (primitive pair, axis): i ≤ l_a, j ≤ l_b + 2, q ≤ 2.
    const MAX_Q: usize = 2;
    let width_b = angular_b + 3;
    let width_q = MAX_Q + 1;
    let run = (angular_a + 1) * width_b * width_q;
    let mut one_d: Vec<f64> = Vec::with_capacity(na * nb * 3 * run);
    for &exponent_a in exponents_a {
        for &exponent_b in exponents_b {
            for axis in 0..3 {
                moment_1d_table(
                    angular_a,
                    angular_b + 2,
                    MAX_Q,
                    exponent_a,
                    exponent_b,
                    center_a[axis],
                    center_b[axis],
                    center_a[axis],
                    &mut one_d,
                );
            }
        }
    }
    let entry = |pair: usize, axis: usize, i: usize, j: usize, q: usize| -> f64 {
        one_d[(pair * 3 + axis) * run + (i * width_b + j) * width_q + q]
    };
    let norm = |exponents: &[f64], tuples: &[[usize; 3]]| -> Vec<Vec<f64>> {
        exponents
            .iter()
            .map(|&exponent| {
                tuples
                    .iter()
                    .map(|&tuple| cartesian_primitive_normalization(exponent, tuple))
                    .collect()
            })
            .collect()
    };
    let (norms_a, norms_b) = (norm(exponents_a, &tuples_a), norm(exponents_b, &tuples_b));
    for (ia, &tuple_a) in tuples_a.iter().enumerate() {
        for (ib, &tuple_b) in tuples_b.iter().enumerate() {
            let w = weight[ia * count_b + ib];
            if w == 0.0 {
                continue;
            }
            for pa in 0..na {
                for pb in 0..nb {
                    let pair = pa * nb + pb;
                    let beta = exponents_b[pb];
                    // Weighted Ω value, ∂/∂B and ∂²/∂B∂B of the raw product.
                    let mut value = 0.0;
                    let mut grad = [0.0f64; 3];
                    let mut hess = [[0.0f64; 3]; 3];
                    for &(power, coefficient) in powers {
                        if coefficient == 0.0 {
                            continue;
                        }
                        let mut f = [0.0f64; 3];
                        let mut d = [0.0f64; 3];
                        let mut dd = [0.0f64; 3];
                        for axis in 0..3 {
                            let (i, j, q) = (tuple_a[axis], tuple_b[axis], power[axis]);
                            let base = entry(pair, axis, i, j, q);
                            let up = entry(pair, axis, i, j + 1, q);
                            let up2 = entry(pair, axis, i, j + 2, q);
                            let down = if j > 0 {
                                entry(pair, axis, i, j - 1, q)
                            } else {
                                0.0
                            };
                            let down2 = if j > 1 {
                                entry(pair, axis, i, j - 2, q)
                            } else {
                                0.0
                            };
                            let jf = j as f64;
                            f[axis] = base;
                            d[axis] = 2.0 * beta * up - jf * down;
                            dd[axis] = 4.0 * beta * beta * up2
                                - 2.0 * beta * (2.0 * jf + 1.0) * base
                                + jf * (jf - 1.0) * down2;
                        }
                        value += coefficient * f[0] * f[1] * f[2];
                        for a in 0..3 {
                            let (b, c) = ((a + 1) % 3, (a + 2) % 3);
                            grad[a] += coefficient * d[a] * f[b] * f[c];
                            hess[a][a] += coefficient * dd[a] * f[b] * f[c];
                            let mixed = coefficient * d[a] * d[b] * f[c];
                            hess[a][b] += mixed;
                            hess[b][a] += mixed;
                        }
                    }
                    let scale = |(left, right): &(&[f64], &[f64])| {
                        w * left[pa] * right[pb] * norms_a[pa][ia] * norms_b[pb][ib]
                    };
                    for (slot, set) in out.values.iter_mut().zip(value_sets) {
                        *slot += scale(set) * value;
                    }
                    for (slot, set) in out.gradients.iter_mut().zip(gradient_sets) {
                        let s = scale(set);
                        for axis in 0..3 {
                            slot[axis] += s * grad[axis];
                        }
                    }
                    let s = scale(&hessian_set);
                    for a in 0..3 {
                        for b in 0..3 {
                            out.hessian[a][b] += s * hess[a][b];
                        }
                    }
                }
            }
        }
    }
    Ok(out)
}

pub fn primitive_moment_deriv_center_a(
    primitive_a: CartesianGaussianPrimitive,
    center_a: [f64; 3],
    primitive_b: CartesianGaussianPrimitive,
    center_b: [f64; 3],
    moment_origin: [f64; 3],
    moment_power: [usize; 3],
) -> Result<[f64; 3]> {
    validate_primitive(primitive_a)?;
    validate_primitive(primitive_b)?;
    let norm_a = cartesian_primitive_normalization(primitive_a.exponent, primitive_a.angular);
    let norm_b = cartesian_primitive_normalization(primitive_b.exponent, primitive_b.angular);
    let scale = primitive_a.coefficient * primitive_b.coefficient * norm_a * norm_b;
    let mut derivative = [0.0; 3];
    for axis in 0..3 {
        let mut lower = primitive_a.angular;
        let lower_term = if lower[axis] == 0 {
            0.0
        } else {
            lower[axis] -= 1;
            -(primitive_a.angular[axis] as f64)
                * primitive_moment_raw(
                    primitive_a.exponent,
                    lower,
                    center_a,
                    primitive_b.exponent,
                    primitive_b.angular,
                    center_b,
                    moment_origin,
                    moment_power,
                )
        };
        let mut higher = primitive_a.angular;
        higher[axis] += 1;
        let higher_term = 2.0
            * primitive_a.exponent
            * primitive_moment_raw(
                primitive_a.exponent,
                higher,
                center_a,
                primitive_b.exponent,
                primitive_b.angular,
                center_b,
                moment_origin,
                moment_power,
            );
        derivative[axis] = scale * (lower_term + higher_term);
    }
    Ok(derivative)
}

pub fn primitive_moment_deriv_center_b(
    primitive_a: CartesianGaussianPrimitive,
    center_a: [f64; 3],
    primitive_b: CartesianGaussianPrimitive,
    center_b: [f64; 3],
    moment_origin: [f64; 3],
    moment_power: [usize; 3],
) -> Result<[f64; 3]> {
    validate_primitive(primitive_a)?;
    validate_primitive(primitive_b)?;
    let norm_a = cartesian_primitive_normalization(primitive_a.exponent, primitive_a.angular);
    let norm_b = cartesian_primitive_normalization(primitive_b.exponent, primitive_b.angular);
    let scale = primitive_a.coefficient * primitive_b.coefficient * norm_a * norm_b;
    let mut derivative = [0.0; 3];
    for axis in 0..3 {
        let mut lower = primitive_b.angular;
        let lower_term = if lower[axis] == 0 {
            0.0
        } else {
            lower[axis] -= 1;
            -(primitive_b.angular[axis] as f64)
                * primitive_moment_raw(
                    primitive_a.exponent,
                    primitive_a.angular,
                    center_a,
                    primitive_b.exponent,
                    lower,
                    center_b,
                    moment_origin,
                    moment_power,
                )
        };
        let mut higher = primitive_b.angular;
        higher[axis] += 1;
        let higher_term = 2.0
            * primitive_b.exponent
            * primitive_moment_raw(
                primitive_a.exponent,
                primitive_a.angular,
                center_a,
                primitive_b.exponent,
                higher,
                center_b,
                moment_origin,
                moment_power,
            );
        derivative[axis] = scale * (lower_term + higher_term);
    }
    Ok(derivative)
}

pub fn primitive_moment_deriv_origin(
    primitive_a: CartesianGaussianPrimitive,
    center_a: [f64; 3],
    primitive_b: CartesianGaussianPrimitive,
    center_b: [f64; 3],
    moment_origin: [f64; 3],
    moment_power: [usize; 3],
) -> Result<[f64; 3]> {
    validate_primitive(primitive_a)?;
    validate_primitive(primitive_b)?;
    let mut derivative = [0.0; 3];
    for axis in 0..3 {
        if moment_power[axis] == 0 {
            continue;
        }
        let mut lower_power = moment_power;
        lower_power[axis] -= 1;
        derivative[axis] = -(moment_power[axis] as f64)
            * primitive_moment(
                primitive_a,
                center_a,
                primitive_b,
                center_b,
                moment_origin,
                lower_power,
            )?;
    }
    Ok(derivative)
}

pub fn primitive_overlap_deriv_center_a(
    primitive_a: CartesianGaussianPrimitive,
    center_a: [f64; 3],
    primitive_b: CartesianGaussianPrimitive,
    center_b: [f64; 3],
) -> Result<[f64; 3]> {
    validate_primitive(primitive_a)?;
    validate_primitive(primitive_b)?;
    let norm_a = cartesian_primitive_normalization(primitive_a.exponent, primitive_a.angular);
    let norm_b = cartesian_primitive_normalization(primitive_b.exponent, primitive_b.angular);
    let scale = primitive_a.coefficient * primitive_b.coefficient * norm_a * norm_b;
    let mut derivative = [0.0; 3];
    for axis in 0..3 {
        let mut lower = primitive_a.angular;
        let lower_term = if lower[axis] == 0 {
            0.0
        } else {
            lower[axis] -= 1;
            -(primitive_a.angular[axis] as f64)
                * primitive_overlap_raw(
                    primitive_a.exponent,
                    lower,
                    center_a,
                    primitive_b.exponent,
                    primitive_b.angular,
                    center_b,
                )
        };
        let mut higher = primitive_a.angular;
        higher[axis] += 1;
        let higher_term = 2.0
            * primitive_a.exponent
            * primitive_overlap_raw(
                primitive_a.exponent,
                higher,
                center_a,
                primitive_b.exponent,
                primitive_b.angular,
                center_b,
            );
        derivative[axis] = scale * (lower_term + higher_term);
    }
    Ok(derivative)
}

/// Second derivatives of a primitive Cartesian Gaussian overlap with respect to
/// the two centers, returned as `(H_AA, H_AB)` where
/// `H_AA[a][b] = ∂²s / ∂A_a ∂A_b` and `H_AB[a][b] = ∂²s / ∂A_a ∂B_b`.
/// Applies the Gaussian center-shift rule (`∂/∂A = −l·lower + 2α·higher`) twice.
///
/// Since a Gaussian overlap depends only on the relative center displacement
/// `A − B`, the remaining blocks follow exactly: `H_BB = H_AA` and
/// `H_BA = H_AB = −H_AA` (used as an invariant in the tests).
pub fn primitive_overlap_deriv2_center(
    primitive_a: CartesianGaussianPrimitive,
    center_a: [f64; 3],
    primitive_b: CartesianGaussianPrimitive,
    center_b: [f64; 3],
) -> Result<([[f64; 3]; 3], [[f64; 3]; 3])> {
    validate_primitive(primitive_a)?;
    validate_primitive(primitive_b)?;
    let norm_a = cartesian_primitive_normalization(primitive_a.exponent, primitive_a.angular);
    let norm_b = cartesian_primitive_normalization(primitive_b.exponent, primitive_b.angular);
    let scale = primitive_a.coefficient * primitive_b.coefficient * norm_a * norm_b;
    let ea = primitive_a.exponent;
    let eb = primitive_b.exponent;
    let la0 = primitive_a.angular;
    let lb0 = primitive_b.angular;

    let raw =
        |la: [usize; 3], lb: [usize; 3]| primitive_overlap_raw(ea, la, center_a, eb, lb, center_b);
    // Unnormalized ∂/∂A_axis of a raw overlap with left angular `la`.
    let d_a = |la: [usize; 3], lb: [usize; 3], axis: usize| -> f64 {
        let lower = if la[axis] == 0 {
            0.0
        } else {
            let mut low = la;
            low[axis] -= 1;
            -(la[axis] as f64) * raw(low, lb)
        };
        let mut high = la;
        high[axis] += 1;
        lower + 2.0 * ea * raw(high, lb)
    };
    // Unnormalized ∂/∂B_axis of a raw overlap with right angular `lb`.
    let d_b = |la: [usize; 3], lb: [usize; 3], axis: usize| -> f64 {
        let lower = if lb[axis] == 0 {
            0.0
        } else {
            let mut low = lb;
            low[axis] -= 1;
            -(lb[axis] as f64) * raw(la, low)
        };
        let mut high = lb;
        high[axis] += 1;
        lower + 2.0 * eb * raw(la, high)
    };

    let mut h_aa = [[0.0; 3]; 3];
    let mut h_ab = [[0.0; 3]; 3];
    for a in 0..3 {
        for b in 0..3 {
            // Outer ∂/∂A_a produces states (la0−e_a, coeff −la0[a]) and (la0+e_a,
            // coeff 2·ea); the inner derivative acts on each.
            let mut acc_aa = 0.0;
            let mut acc_ab = 0.0;
            if la0[a] > 0 {
                let mut low = la0;
                low[a] -= 1;
                let weight = -(la0[a] as f64);
                acc_aa += weight * d_a(low, lb0, b);
                acc_ab += weight * d_b(low, lb0, b);
            }
            let mut high = la0;
            high[a] += 1;
            acc_aa += 2.0 * ea * d_a(high, lb0, b);
            acc_ab += 2.0 * ea * d_b(high, lb0, b);
            h_aa[a][b] = scale * acc_aa;
            h_ab[a][b] = scale * acc_ab;
        }
    }
    Ok((h_aa, h_ab))
}

/// All second derivatives of a primitive Cartesian Gaussian **moment** integral
/// `⟨a|(r−O)^p|b⟩` with respect to the three positions it depends on: the two
/// basis centers `A`, `B` and the moment origin `O`. The six `3×3` blocks are
/// `H_XY[i][j] = ∂²m/∂X_i∂Y_j` for `XY ∈ {AA, AB, AO, BB, BO, OO}` (the remaining
/// `BA/OA/OB` are the transposes). `A`/`B` use the Gaussian center-shift rule
/// (`∂/∂A = −l·lower + 2α·higher`); `O` lowers the moment power (`∂/∂O = −p·(p−1)`).
///
/// Unlike the overlap, a moment is NOT translation-invariant in `(A,B)` alone
/// (the origin `O` breaks it), so `H_BB ≠ H_AA` in general and all six blocks are
/// distinct. This is the primitive building block of the AES atomic-multipole
/// (`μ`, `Θ`) second derivatives; the contracted/spherical assembly and the
/// q-vSZP coefficient (PC/CC) channels are layered on top exactly like the
/// overlap Hessian.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MomentSecondDerivatives {
    pub h_aa: [[f64; 3]; 3],
    pub h_ab: [[f64; 3]; 3],
    pub h_ao: [[f64; 3]; 3],
    pub h_bb: [[f64; 3]; 3],
    pub h_bo: [[f64; 3]; 3],
    pub h_oo: [[f64; 3]; 3],
}

pub fn primitive_moment_second_derivatives(
    primitive_a: CartesianGaussianPrimitive,
    center_a: [f64; 3],
    primitive_b: CartesianGaussianPrimitive,
    center_b: [f64; 3],
    moment_origin: [f64; 3],
    moment_power: [usize; 3],
) -> Result<MomentSecondDerivatives> {
    validate_primitive(primitive_a)?;
    validate_primitive(primitive_b)?;
    let norm_a = cartesian_primitive_normalization(primitive_a.exponent, primitive_a.angular);
    let norm_b = cartesian_primitive_normalization(primitive_b.exponent, primitive_b.angular);
    let scale = primitive_a.coefficient * primitive_b.coefficient * norm_a * norm_b;
    let ea = primitive_a.exponent;
    let eb = primitive_b.exponent;
    let la0 = primitive_a.angular;
    let lb0 = primitive_b.angular;
    let power0 = moment_power;

    // Raw (unnormalized) moment and the three first-derivative operators. Each
    // operator calls `primitive_moment_raw` directly (capturing only Copy values)
    // — a `∂/∂A` center-shift, a `∂/∂B` center-shift, and a `∂/∂O` power-lower.
    let raw = |la: [usize; 3], lb: [usize; 3], power: [usize; 3]| -> f64 {
        primitive_moment_raw(ea, la, center_a, eb, lb, center_b, moment_origin, power)
    };
    let d_a = |la: [usize; 3], lb: [usize; 3], power: [usize; 3], axis: usize| -> f64 {
        let mut value = 0.0;
        if la[axis] > 0 {
            let mut lo = la;
            lo[axis] -= 1;
            value -= (la[axis] as f64)
                * primitive_moment_raw(ea, lo, center_a, eb, lb, center_b, moment_origin, power);
        }
        let mut hi = la;
        hi[axis] += 1;
        value
            + 2.0
                * ea
                * primitive_moment_raw(ea, hi, center_a, eb, lb, center_b, moment_origin, power)
    };
    let d_b = |la: [usize; 3], lb: [usize; 3], power: [usize; 3], axis: usize| -> f64 {
        let mut value = 0.0;
        if lb[axis] > 0 {
            let mut lo = lb;
            lo[axis] -= 1;
            value -= (lb[axis] as f64)
                * primitive_moment_raw(ea, la, center_a, eb, lo, center_b, moment_origin, power);
        }
        let mut hi = lb;
        hi[axis] += 1;
        value
            + 2.0
                * eb
                * primitive_moment_raw(ea, la, center_a, eb, hi, center_b, moment_origin, power)
    };
    let d_o = |la: [usize; 3], lb: [usize; 3], power: [usize; 3], axis: usize| -> f64 {
        if power[axis] == 0 {
            0.0
        } else {
            let mut lo = power;
            lo[axis] -= 1;
            -(power[axis] as f64) * raw(la, lb, lo)
        }
    };

    let mut h = MomentSecondDerivatives {
        h_aa: [[0.0; 3]; 3],
        h_ab: [[0.0; 3]; 3],
        h_ao: [[0.0; 3]; 3],
        h_bb: [[0.0; 3]; 3],
        h_bo: [[0.0; 3]; 3],
        h_oo: [[0.0; 3]; 3],
    };
    for i in 0..3 {
        for j in 0..3 {
            // Outer ∂/∂A_i → states (la0−e_i, −la0[i]) and (la0+e_i, 2ea);
            // apply the inner derivative (A_j, B_j, O_j) to each.
            let mut aa = 0.0;
            let mut ab = 0.0;
            let mut ao = 0.0;
            if la0[i] > 0 {
                let mut low = la0;
                low[i] -= 1;
                let w = -(la0[i] as f64);
                aa += w * d_a(low, lb0, power0, j);
                ab += w * d_b(low, lb0, power0, j);
                ao += w * d_o(low, lb0, power0, j);
            }
            let mut high = la0;
            high[i] += 1;
            aa += 2.0 * ea * d_a(high, lb0, power0, j);
            ab += 2.0 * ea * d_b(high, lb0, power0, j);
            ao += 2.0 * ea * d_o(high, lb0, power0, j);
            h.h_aa[i][j] = scale * aa;
            h.h_ab[i][j] = scale * ab;
            h.h_ao[i][j] = scale * ao;

            // Outer ∂/∂B_i → states on lb; inner ∂/∂B_j and ∂/∂O_j.
            let mut bb = 0.0;
            let mut bo = 0.0;
            if lb0[i] > 0 {
                let mut low = lb0;
                low[i] -= 1;
                let w = -(lb0[i] as f64);
                bb += w * d_b(la0, low, power0, j);
                bo += w * d_o(la0, low, power0, j);
            }
            let mut high_b = lb0;
            high_b[i] += 1;
            bb += 2.0 * eb * d_b(la0, high_b, power0, j);
            bo += 2.0 * eb * d_o(la0, high_b, power0, j);
            h.h_bb[i][j] = scale * bb;
            h.h_bo[i][j] = scale * bo;

            // Outer ∂/∂O_i → −power0[i]·(power0−e_i); inner ∂/∂O_j.
            let oo = if power0[i] == 0 {
                0.0
            } else {
                let mut low = power0;
                low[i] -= 1;
                -(power0[i] as f64) * d_o(la0, lb0, low, j)
            };
            h.h_oo[i][j] = scale * oo;
        }
    }
    Ok(h)
}

/// Second derivatives of a CONTRACTED Gaussian moment `⟨a|(r−O)^p|b⟩` — the
/// primitive [`primitive_moment_second_derivatives`] summed over all primitive
/// pairs (frozen contraction coefficients). Returns the same six position blocks
/// `∂²/∂{A,B,O}²` (over the two basis centers `A`,`B` and the moment origin `O`).
/// This is the contracted position channel of the AES atomic-multipole second
/// derivatives; the spherical transform, the q-vSZP coefficient (PC/CC) channels,
/// and the atomic `P`-contraction (with the origin fixed to the multipole's atom)
/// are layered on top, mirroring the overlap Hessian.
pub fn moment_block_second_derivatives(
    a: &ContractedGaussian,
    b: &ContractedGaussian,
    moment_origin: [f64; 3],
    moment_power: [usize; 3],
) -> Result<MomentSecondDerivatives> {
    let mut out = MomentSecondDerivatives {
        h_aa: [[0.0; 3]; 3],
        h_ab: [[0.0; 3]; 3],
        h_ao: [[0.0; 3]; 3],
        h_bb: [[0.0; 3]; 3],
        h_bo: [[0.0; 3]; 3],
        h_oo: [[0.0; 3]; 3],
    };
    for &primitive_a in &a.primitives {
        for &primitive_b in &b.primitives {
            let block = primitive_moment_second_derivatives(
                primitive_a,
                a.center,
                primitive_b,
                b.center,
                moment_origin,
                moment_power,
            )?;
            for i in 0..3 {
                for j in 0..3 {
                    out.h_aa[i][j] += block.h_aa[i][j];
                    out.h_ab[i][j] += block.h_ab[i][j];
                    out.h_ao[i][j] += block.h_ao[i][j];
                    out.h_bb[i][j] += block.h_bb[i][j];
                    out.h_bo[i][j] += block.h_bo[i][j];
                    out.h_oo[i][j] += block.h_oo[i][j];
                }
            }
        }
    }
    Ok(out)
}

fn cancellation_dominated(sum: f64, magnitude: f64) -> bool {
    sum.abs() < 0.25 * magnitude
}

fn near_identical_radial_shapes(distance_squared: f64, min_exponent: f64, max_exponent: f64) -> bool {
    max_exponent <= 1.25 * min_exponent && distance_squared <= 0.125 / max_exponent
}

fn contraction_weight<T: Scalar>(primitives: impl Iterator<Item = (T, T)>) -> (T, f64)
where
    f64: LhsOps<T>,
{
    primitives.fold(
        (T::from_f64(0.0), 0.0),
        |(sum, magnitude), (_, coefficient)| {
            (
                sum + coefficient,
                std::ops::Add::<f64>::add(magnitude, coefficient.value().abs()),
            )
        },
    )
}

// In nearly dependent s contractions a common unit primitive overlap
// cancels analytically. Accumulate only its small difference from unity.
fn near_dependent_s_overlap<T: Scalar>(
    center_a: [T; 3],
    primitives_a: impl Iterator<Item = (T, T)> + Clone,
    center_b: [T; 3],
    primitives_b: impl Iterator<Item = (T, T)> + Clone,
) -> Option<T>
where
    f64: LhsOps<T>,
{
    let zero = T::from_f64(0.0);
    let (sum_a, magnitude_a) = contraction_weight(primitives_a.clone());
    let (sum_b, magnitude_b) = contraction_weight(primitives_b.clone());
    if !cancellation_dominated(sum_a.value(), magnitude_a)
        && !cancellation_dominated(sum_b.value(), magnitude_b)
    {
        return None;
    }
    let mut min_exponent = f64::INFINITY;
    let mut max_exponent = 0.0_f64;
    for (exponent, _) in primitives_a.clone().chain(primitives_b.clone()) {
        let exponent = exponent.value();
        if !exponent.is_finite() || exponent <= 0.0 {
            return None;
        }
        min_exponent = min_exponent.min(exponent);
        max_exponent = max_exponent.max(exponent);
    }
    let mut distance_squared = zero;
    for axis in 0..3 {
        let difference = center_a[axis] - center_b[axis];
        distance_squared += difference * difference;
    }
    if !near_identical_radial_shapes(distance_squared.value(), min_exponent, max_exponent) {
        return None;
    }
    let mut overlap = sum_a * sum_b;
    for (a, c_a) in primitives_a {
        for (b, c_b) in primitives_b.clone() {
            let half_sum = a * 0.5 + b * 0.5;
            let mismatch = ((a - b) / half_sum) * 0.5;
            let reduced_exponent = ((a / half_sum) * 0.5) * b;
            let log_overlap =
                (-mismatch * mismatch).ln_1p() * 0.75 - reduced_exponent * distance_squared;
            // expm1 evaluated as a polynomial in the small logarithm.
            let mut series = T::from_f64(1.0);
            for denominator in (2..=15).rev() {
                series = 1.0 + log_overlap * series / f64::from(denominator);
            }
            overlap += (c_a * c_b) * (log_overlap * series);
        }
    }
    Some(overlap)
}

fn near_dependent_s_gradient(
    center_a: [f64; 3],
    primitives_a: impl Iterator<Item = (f64, f64)> + Clone,
    center_b: [f64; 3],
    primitives_b: impl Iterator<Item = (f64, f64)> + Clone,
) -> Option<OverlapGradient> {
    type J = crate::jet::Jet<3, 1, 4>;
    let constants = |(exponent, coefficient)| (J::constant(exponent), J::constant(coefficient));
    let overlap = near_dependent_s_overlap(
        std::array::from_fn(|axis| J::variable(center_a[axis], axis)),
        primitives_a.map(constants),
        center_b.map(J::constant),
        primitives_b.map(constants),
    )?;
    let d_center_a = overlap.gradient();
    Some(OverlapGradient {
        overlap: overlap.value(),
        d_center_a,
        d_center_b: d_center_a.map(|entry| -entry),
    })
}

pub fn overlap_cgto<T: Scalar>(a: &ContractedGaussianT<T>, b: &ContractedGaussianT<T>) -> Result<T>
where
    f64: LhsOps<T>,
{
    if a.primitives
        .iter()
        .chain(&b.primitives)
        .all(|primitive| primitive.angular == [0; 3])
    {
        if let Some(overlap) = near_dependent_s_overlap(
            a.center,
            a.primitives.iter().map(|p| (p.exponent, p.coefficient)),
            b.center,
            b.primitives.iter().map(|p| (p.exponent, p.coefficient)),
        ) {
            return Ok(overlap);
        }
    }
    let mut overlap = T::from_f64(0.0);
    for &primitive_a in &a.primitives {
        for &primitive_b in &b.primitives {
            overlap += primitive_overlap(primitive_a, a.center, primitive_b, b.center)?;
        }
    }
    Ok(overlap)
}

pub fn moment_cgto<T: Scalar>(
    a: &ContractedGaussianT<T>,
    b: &ContractedGaussianT<T>,
    moment_origin: [T; 3],
    moment_power: [usize; 3],
) -> Result<T>
where
    f64: LhsOps<T>,
{
    let mut moment = T::from_f64(0.0);
    for &primitive_a in &a.primitives {
        for &primitive_b in &b.primitives {
            moment += primitive_moment(
                primitive_a,
                a.center,
                primitive_b,
                b.center,
                moment_origin,
                moment_power,
            )?;
        }
    }
    Ok(moment)
}

pub fn moment_grad_cgto(
    a: &ContractedGaussian,
    b: &ContractedGaussian,
    moment_origin: [f64; 3],
    moment_power: [usize; 3],
) -> Result<MomentGradient> {
    let mut moment = 0.0;
    let mut d_center_a = [0.0; 3];
    let mut d_center_b = [0.0; 3];
    let mut d_origin = [0.0; 3];
    for &primitive_a in &a.primitives {
        for &primitive_b in &b.primitives {
            moment += primitive_moment(
                primitive_a,
                a.center,
                primitive_b,
                b.center,
                moment_origin,
                moment_power,
            )?;
            let da = primitive_moment_deriv_center_a(
                primitive_a,
                a.center,
                primitive_b,
                b.center,
                moment_origin,
                moment_power,
            )?;
            let db = primitive_moment_deriv_center_b(
                primitive_a,
                a.center,
                primitive_b,
                b.center,
                moment_origin,
                moment_power,
            )?;
            let do_ = primitive_moment_deriv_origin(
                primitive_a,
                a.center,
                primitive_b,
                b.center,
                moment_origin,
                moment_power,
            )?;
            for axis in 0..3 {
                d_center_a[axis] += da[axis];
                d_center_b[axis] += db[axis];
                d_origin[axis] += do_[axis];
            }
        }
    }
    Ok(MomentGradient {
        moment,
        d_center_a,
        d_center_b,
        d_origin,
    })
}

pub fn overlap_grad_cgto(
    a: &ContractedGaussian,
    b: &ContractedGaussian,
) -> Result<OverlapGradient> {
    if a.primitives
        .iter()
        .chain(&b.primitives)
        .all(|primitive| primitive.angular == [0; 3])
    {
        if let Some(overlap) = near_dependent_s_gradient(
            a.center,
            a.primitives.iter().map(|p| (p.exponent, p.coefficient)),
            b.center,
            b.primitives.iter().map(|p| (p.exponent, p.coefficient)),
        ) {
            return Ok(overlap);
        }
    }
    let mut overlap = 0.0;
    let mut d_center_a = [0.0; 3];
    for &primitive_a in &a.primitives {
        for &primitive_b in &b.primitives {
            overlap += primitive_overlap(primitive_a, a.center, primitive_b, b.center)?;
            let derivative =
                primitive_overlap_deriv_center_a(primitive_a, a.center, primitive_b, b.center)?;
            for axis in 0..3 {
                d_center_a[axis] += derivative[axis];
            }
        }
    }
    Ok(OverlapGradient {
        overlap,
        d_center_a,
        d_center_b: [-d_center_a[0], -d_center_a[1], -d_center_a[2]],
    })
}

/// `Σ_axis l_axis`, hoisted out of the generic scope (design §1.2 `LhsOps` rule).
#[inline(always)]
fn normalization_angular_sum(angular: [usize; 3]) -> i32 {
    angular.iter().sum::<usize>() as i32
}

/// `Π_axis (2 l_axis − 1)!!`, hoisted out of the generic scope.
#[inline(always)]
fn normalization_denominator(angular: [usize; 3]) -> f64 {
    angular
        .iter()
        .map(|&l| odd_double_factorial(2 * l as i32 - 1))
        .product::<f64>()
}

pub fn cartesian_primitive_normalization<T: Scalar>(exponent: T, angular: [usize; 3]) -> T
where
    f64: LhsOps<T>,
{
    let lsum = normalization_angular_sum(angular);
    let denominator = normalization_denominator(angular);
    (2.0 * exponent / std::f64::consts::PI).powf(0.75)
        * ((4.0 * exponent).powi(lsum) / denominator).sqrt()
}

pub(crate) fn primitive_overlap_raw<T: Scalar>(
    exponent_a: T,
    angular_a: [usize; 3],
    center_a: [T; 3],
    exponent_b: T,
    angular_b: [usize; 3],
    center_b: [T; 3],
) -> T
where
    f64: LhsOps<T>,
{
    let mut value = T::from_f64(1.0);
    for axis in 0..3 {
        value *= overlap_1d(
            angular_a[axis],
            angular_b[axis],
            exponent_a,
            exponent_b,
            center_a[axis],
            center_b[axis],
        );
    }
    value
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn primitive_moment_raw<T: Scalar>(
    exponent_a: T,
    angular_a: [usize; 3],
    center_a: [T; 3],
    exponent_b: T,
    angular_b: [usize; 3],
    center_b: [T; 3],
    moment_origin: [T; 3],
    moment_power: [usize; 3],
) -> T
where
    f64: LhsOps<T>,
{
    let mut value = T::from_f64(1.0);
    for axis in 0..3 {
        value *= moment_1d(
            angular_a[axis],
            angular_b[axis],
            moment_power[axis],
            exponent_a,
            exponent_b,
            center_a[axis],
            center_b[axis],
            moment_origin[axis],
        );
    }
    value
}

/// `binomial(i, m) * binomial(j, n)` — the leading `f64 * f64` product of
/// [`overlap_1d`], hoisted out of the generic scope (design §1.2 `LhsOps` rule).
/// Same operands, same order, so the accumulated sum is unchanged.
#[inline(always)]
fn binomial_pair(i: usize, m: usize, j: usize, n: usize) -> f64 {
    binomial(i, m) * binomial(j, n)
}

/// `binomial(i, m) * binomial(j, n) * binomial(q, t)` — the leading
/// `((f64 * f64) * f64)` product of [`moment_1d`], hoisted out of the generic
/// scope. Same operands, same left-associated order.
#[inline(always)]
fn binomial_triple(i: usize, m: usize, j: usize, n: usize, q: usize, t: usize) -> f64 {
    binomial(i, m) * binomial(j, n) * binomial(q, t)
}

pub(crate) fn overlap_1d<T: Scalar>(
    i: usize,
    j: usize,
    exponent_a: T,
    exponent_b: T,
    center_a: T,
    center_b: T,
) -> T
where
    f64: LhsOps<T>,
{
    let p = exponent_a + exponent_b;
    let product_center = (exponent_a * center_a + exponent_b * center_b) / p;
    let mu = exponent_a * exponent_b / p;
    let shift_a = product_center - center_a;
    let shift_b = product_center - center_b;
    let mut sum = T::from_f64(0.0);
    for m in 0..=i {
        for n in 0..=j {
            let power = m + n;
            sum += binomial_pair(i, m, j, n)
                * shift_a.powi((i - m) as i32)
                * shift_b.powi((j - n) as i32)
                * gaussian_moment(power, p);
        }
    }
    (-mu * (center_a - center_b).powi(2)).exp() * sum
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn moment_1d<T: Scalar>(
    i: usize,
    j: usize,
    q: usize,
    exponent_a: T,
    exponent_b: T,
    center_a: T,
    center_b: T,
    moment_origin: T,
) -> T
where
    f64: LhsOps<T>,
{
    let p = exponent_a + exponent_b;
    let product_center = (exponent_a * center_a + exponent_b * center_b) / p;
    let mu = exponent_a * exponent_b / p;
    let shift_a = product_center - center_a;
    let shift_b = product_center - center_b;
    let shift_q = product_center - moment_origin;
    let mut sum = T::from_f64(0.0);
    for m in 0..=i {
        for n in 0..=j {
            for t in 0..=q {
                let power = m + n + t;
                sum += binomial_triple(i, m, j, n, q, t)
                    * shift_a.powi((i - m) as i32)
                    * shift_b.powi((j - n) as i32)
                    * shift_q.powi((q - t) as i32)
                    * gaussian_moment(power, p);
            }
        }
    }
    (-mu * (center_a - center_b).powi(2)).exp() * sum
}

/// `moment_1d` for every moment order `q = 0..out.len()` in one pass: the pair
/// quantities (gaussian product center, shifts, exponential prefactor) are
/// computed once and each order's value is the identical `exp * sum` product,
/// so the results are bit-identical to per-order `moment_1d` calls.
#[allow(clippy::too_many_arguments)]
fn moment_1d_orders(
    i: usize,
    j: usize,
    exponent_a: f64,
    exponent_b: f64,
    center_a: f64,
    center_b: f64,
    moment_origin: f64,
    out: &mut [f64],
) {
    let p = exponent_a + exponent_b;
    let product_center = (exponent_a * center_a + exponent_b * center_b) / p;
    let mu = exponent_a * exponent_b / p;
    let shift_a = product_center - center_a;
    let shift_b = product_center - center_b;
    let shift_q = product_center - moment_origin;
    let prefactor = (-mu * (center_a - center_b).powi(2)).exp();
    for (q, slot) in out.iter_mut().enumerate() {
        let mut sum = 0.0;
        for m in 0..=i {
            for n in 0..=j {
                for t in 0..=q {
                    let power = m + n + t;
                    sum += binomial(i, m)
                        * binomial(j, n)
                        * binomial(q, t)
                        * shift_a.powi((i - m) as i32)
                        * shift_b.powi((j - n) as i32)
                        * shift_q.powi((q - t) as i32)
                        * gaussian_moment(power, p);
                }
            }
        }
        *slot = prefactor * sum;
    }
}

/// Every [`overlap_1d`] value of one primitive pair on one axis,
/// `out[i · (max_j + 1) + j]` for `i ≤ max_i`, `j ≤ max_j` — each entry
/// BIT-IDENTICAL to `overlap_1d(i, j, …)` with the same arguments, for `f64`
/// and for every `Jet` (design §12 PERF).
///
/// `overlap_1d` recomputes the pair quantities (`p`, the product centre, `μ`,
/// the two shifts), the exponential prefactor and every `shift^k` / Gaussian
/// moment for each `(i, j)`; all of them depend on the primitive pair and the
/// axis only. Here each is formed ONCE by the identical expression (same
/// operands, same operation, so the same value), and every `(i, j)` entry
/// then repeats the sum of `overlap_1d` term for term,
/// `sum += ((C(i,m)·C(j,n)) · s_a^(i−m)) · s_b^(j−n)) · G(m+n, p)` over the
/// same `(m, n)` loop, and returns the same `prefactor * sum`.
fn overlap_1d_table<T: Scalar>(
    max_i: usize,
    max_j: usize,
    exponent_a: T,
    exponent_b: T,
    center_a: T,
    center_b: T,
    out: &mut Vec<T>,
) where
    f64: LhsOps<T>,
{
    let p = exponent_a + exponent_b;
    let product_center = (exponent_a * center_a + exponent_b * center_b) / p;
    let mu = exponent_a * exponent_b / p;
    let shift_a = product_center - center_a;
    let shift_b = product_center - center_b;
    let powers_a: Vec<T> = (0..=max_i).map(|k| shift_a.powi(k as i32)).collect();
    let powers_b: Vec<T> = (0..=max_j).map(|k| shift_b.powi(k as i32)).collect();
    let moments: Vec<T> = (0..=max_i + max_j)
        .map(|power| gaussian_moment(power, p))
        .collect();
    let prefactor = (-mu * (center_a - center_b).powi(2)).exp();
    for i in 0..=max_i {
        for j in 0..=max_j {
            let mut sum = T::from_f64(0.0);
            for m in 0..=i {
                for n in 0..=j {
                    sum += binomial_pair(i, m, j, n)
                        * powers_a[i - m]
                        * powers_b[j - n]
                        * moments[m + n];
                }
            }
            out.push(prefactor * sum);
        }
    }
}

/// Every [`moment_1d`] value of one primitive pair on one axis about one
/// origin, `out[(i · (max_j + 1) + j) · (max_q + 1) + q]` — each entry
/// BIT-IDENTICAL to `moment_1d(i, j, q, …)` with the same arguments, for the
/// reason [`overlap_1d_table`] gives: the pair quantities, the prefactor, the
/// three shift-power tables and the Gaussian moments are formed once by the
/// expressions of `moment_1d`, and each entry repeats its sum
/// `(((C·s_a^(i−m))·s_b^(j−n))·s_q^(q−t))·G(m+n+t, p)` over the same
/// `(m, n, t)` loop, `C = binomial_triple(i, m, j, n, q, t)`, then
/// `prefactor * sum`.
#[allow(clippy::too_many_arguments)]
fn moment_1d_table<T: Scalar>(
    max_i: usize,
    max_j: usize,
    max_q: usize,
    exponent_a: T,
    exponent_b: T,
    center_a: T,
    center_b: T,
    moment_origin: T,
    out: &mut Vec<T>,
) where
    f64: LhsOps<T>,
{
    let p = exponent_a + exponent_b;
    let product_center = (exponent_a * center_a + exponent_b * center_b) / p;
    let mu = exponent_a * exponent_b / p;
    let shift_a = product_center - center_a;
    let shift_b = product_center - center_b;
    let shift_q = product_center - moment_origin;
    let powers_a: Vec<T> = (0..=max_i).map(|k| shift_a.powi(k as i32)).collect();
    let powers_b: Vec<T> = (0..=max_j).map(|k| shift_b.powi(k as i32)).collect();
    let powers_q: Vec<T> = (0..=max_q).map(|k| shift_q.powi(k as i32)).collect();
    let moments: Vec<T> = (0..=max_i + max_j + max_q)
        .map(|power| gaussian_moment(power, p))
        .collect();
    let prefactor = (-mu * (center_a - center_b).powi(2)).exp();
    for i in 0..=max_i {
        for j in 0..=max_j {
            for q in 0..=max_q {
                let mut sum = T::from_f64(0.0);
                for m in 0..=i {
                    for n in 0..=j {
                        for t in 0..=q {
                            sum += binomial_triple(i, m, j, n, q, t)
                                * powers_a[i - m]
                                * powers_b[j - n]
                                * powers_q[q - t]
                                * moments[m + n + t];
                        }
                    }
                }
                out.push(prefactor * sum);
            }
        }
    }
}

/// One contracted SHELL as the shell-pair kernels below read it: every
/// Cartesian function of the shell sits on `center` and contracts the same
/// `(exponent, coefficient)` primitives, and only the Cartesian tuple differs
/// — exactly what `contracted_functions` / `contracted_functions_jet` build
/// (primitives from `exponents.zip(coefficients)`, tuples in
/// [`cartesian_angular_tuples`] order).
///
/// [`cartesian_angular_tuples`]: crate::formula::diatomic::cartesian_angular_tuples
#[derive(Clone, Copy, Debug)]
pub(crate) struct ShellFunctions<'a, T> {
    pub(crate) angular_momentum: usize,
    pub(crate) center: [T; 3],
    pub(crate) exponents: &'a [T],
    pub(crate) coefficients: &'a [T],
}

impl<T: Copy> ShellFunctions<'_, T> {
    fn radial_primitives(&self) -> impl Iterator<Item = (T, T)> + Clone + '_ {
        self.exponents
            .iter()
            .copied()
            .zip(self.coefficients.iter().copied())
    }

    /// The primitive count `contracted_functions` produces (`zip` stops at
    /// the shorter slice).
    fn primitives(&self) -> usize {
        self.exponents.len().min(self.coefficients.len())
    }

    /// The primitive `index` carrying Cartesian `tuple`, as the per-function
    /// builders form it.
    fn primitive(&self, index: usize, tuple: [usize; 3]) -> CartesianGaussianPrimitiveT<T> {
        CartesianGaussianPrimitiveT {
            exponent: self.exponents[index],
            coefficient: self.coefficients[index],
            angular: tuple,
        }
    }
}

/// The per-primitive-pair data every Cartesian function pair of a shell pair
/// shares, formed ONCE per primitive pair in `(a, b)` order: the validation
/// of both primitives (the per-function route's first check), the product of
/// the two contraction coefficients, and the normalization of every
/// primitive under every Cartesian tuple.
struct ShellPairPrimitives<T> {
    /// `c_a · c_b`, `[pa · nb + pb]`.
    coefficient_products: Vec<T>,
    /// `N(ζ_a, tuple)`, `[pa][tuple_a]`.
    norms_a: Vec<Vec<T>>,
    /// `N(ζ_b, tuple)`, `[pb][tuple_b]`.
    norms_b: Vec<Vec<T>>,
}

fn shell_pair_primitives<T: Scalar>(
    a: &ShellFunctions<'_, T>,
    b: &ShellFunctions<'_, T>,
    tuples_a: &[[usize; 3]],
    tuples_b: &[[usize; 3]],
) -> Result<ShellPairPrimitives<T>>
where
    f64: LhsOps<T>,
{
    let (na, nb) = (a.primitives(), b.primitives());
    // The per-function route validates `a` then `b` inside every primitive
    // pair of its FIRST Cartesian pair before any other work, so walking the
    // pairs in that order reports the same first refusal.
    let first_a = tuples_a[0];
    let first_b = tuples_b[0];
    let mut coefficient_products = Vec::with_capacity(na * nb);
    for pa in 0..na {
        for pb in 0..nb {
            validate_primitive(a.primitive(pa, first_a))?;
            validate_primitive(b.primitive(pb, first_b))?;
            coefficient_products.push(a.coefficients[pa] * b.coefficients[pb]);
        }
    }
    let norms = |shell: &ShellFunctions<'_, T>, count: usize, tuples: &[[usize; 3]]| {
        (0..count)
            .map(|p| {
                tuples
                    .iter()
                    .map(|&tuple| cartesian_primitive_normalization(shell.exponents[p], tuple))
                    .collect::<Vec<T>>()
            })
            .collect::<Vec<Vec<T>>>()
    };
    Ok(ShellPairPrimitives {
        coefficient_products,
        norms_a: norms(a, na, tuples_a),
        norms_b: norms(b, nb, tuples_b),
    })
}

/// The Cartesian overlap block of two SHELLS, `[tuple_a][tuple_b]` — entry
/// for entry `overlap_cgto` of the shells' contracted functions, BIT FOR BIT,
/// for `f64` and for every `Jet` (design §12 PERF).
///
/// The per-function route evaluates `overlap_1d(i, j, …)` once per Cartesian
/// function PAIR per primitive pair per axis, although its value depends only
/// on the primitive pair, the axis and the two axis exponents `(i, j)` — a
/// `d × d` pair recomputed each of its 27 distinct 1D integrals four times,
/// and in Jet arithmetic each one is a reciprocal, a power and an
/// exponential of a Taylor polynomial. Here every distinct 1D integral is
/// formed once per primitive pair and axis ([`overlap_1d_table`], each entry
/// the value `overlap_1d` returns for the same arguments, bit for bit), and
/// each block entry is then assembled exactly as
/// `overlap_cgto` → `primitive_overlap` → `primitive_overlap_raw` assemble
/// it: `raw = ((1·I_x)·I_y)·I_z` from `T::from_f64(1.0)`, the term
/// `(((c_a·c_b)·N_a)·N_b)·raw`, and the primitive pairs summed from zero in
/// `(a, b)` order. `formula::overlap::tests` gates the identity with
/// `to_bits` at `f64` and at a seeded `Jet`.
///
/// # Errors
/// The per-function route's refusal of a non-positive or non-finite
/// exponent, for the same first primitive.
pub(crate) fn overlap_block_shells<T: Scalar>(
    a: &ShellFunctions<'_, T>,
    b: &ShellFunctions<'_, T>,
) -> Result<Vec<Vec<T>>>
where
    f64: LhsOps<T>,
{
    if a.angular_momentum == 0 && b.angular_momentum == 0 {
        if let Some(overlap) = near_dependent_s_overlap(
            a.center,
            a.radial_primitives(),
            b.center,
            b.radial_primitives(),
        ) {
            return Ok(vec![vec![overlap]]);
        }
    }
    let tuples_a = crate::formula::diatomic::cartesian_angular_tuples(a.angular_momentum);
    let tuples_b = crate::formula::diatomic::cartesian_angular_tuples(b.angular_momentum);
    let zero = T::from_f64(0.0);
    let (na, nb) = (a.primitives(), b.primitives());
    if na == 0 || nb == 0 {
        // No primitive pair: every `overlap_cgto` is its `T::from_f64(0.0)`.
        return Ok(vec![vec![zero; tuples_b.len()]; tuples_a.len()]);
    }
    let shared = shell_pair_primitives(a, b, &tuples_a, &tuples_b)?;
    // 1D integrals `[((pa·nb + pb)·3 + axis)·(la+1) + i]·(lb+1) + j`.
    let (width_a, width_b) = (a.angular_momentum + 1, b.angular_momentum + 1);
    let mut one_d = Vec::with_capacity(na * nb * 3 * width_a * width_b);
    for pa in 0..na {
        for pb in 0..nb {
            for axis in 0..3 {
                overlap_1d_table(
                    a.angular_momentum,
                    b.angular_momentum,
                    a.exponents[pa],
                    b.exponents[pb],
                    a.center[axis],
                    b.center[axis],
                    &mut one_d,
                );
            }
        }
    }
    let index = |pair: usize, axis: usize, i: usize, j: usize| {
        ((pair * 3 + axis) * width_a + i) * width_b + j
    };
    let mut block = vec![vec![zero; tuples_b.len()]; tuples_a.len()];
    for (ia, tuple_a) in tuples_a.iter().enumerate() {
        for (ib, tuple_b) in tuples_b.iter().enumerate() {
            let mut overlap = T::from_f64(0.0);
            for pa in 0..na {
                for pb in 0..nb {
                    let pair = pa * nb + pb;
                    let mut raw = T::from_f64(1.0);
                    for axis in 0..3 {
                        raw *= one_d[index(pair, axis, tuple_a[axis], tuple_b[axis])];
                    }
                    overlap += shared.coefficient_products[pair]
                        * shared.norms_a[pa][ia]
                        * shared.norms_b[pb][ib]
                        * raw;
                }
            }
            block[ia][ib] = overlap;
        }
    }
    Ok(block)
}

/// [`overlap_block_shells`] for several coefficient SETS on one shell pair,
/// `[set][tuple_a][tuple_b]` — the sets share the exponents, centres and
/// angular momenta and differ only in the contraction coefficients (a shell
/// pair's base block and its q-vSZP coefficient-response blocks), so the 1D
/// tables, the normalizations and every `raw = ((1·I_x)·I_y)·I_z` are formed
/// once. Each set is assembled exactly as `overlap_block_shells` assembles it
/// — `(((c_a·c_b)·N_a)·N_b)·raw` summed from zero in `(a, b)` order — so each
/// block is BIT-IDENTICAL to `overlap_block_shells` of that set, and through
/// it to the per-function `overlap_cgto` route (gated with `to_bits`).
///
/// A set whose coefficient slices are not as long as the exponent slices
/// (where `contracted_functions` would contract fewer primitives) is built by
/// `overlap_block_shells` itself.
///
/// # Errors
/// The per-function route's refusal of a non-positive or non-finite exponent.
pub(crate) fn overlap_blocks_shells_sets(
    left: (usize, [f64; 3], &[f64]),
    right: (usize, [f64; 3], &[f64]),
    sets: &[(&[f64], &[f64])],
) -> Result<Vec<Vec<Vec<f64>>>> {
    let (angular_a, center_a, exponents_a) = left;
    let (angular_b, center_b, exponents_b) = right;
    let (na, nb) = (exponents_a.len(), exponents_b.len());
    let shell = |angular_momentum, center, exponents, coefficients| ShellFunctions {
        angular_momentum,
        center,
        exponents,
        coefficients,
    };
    let full = |set: &(&[f64], &[f64])| set.0.len() == na && set.1.len() == nb;
    if na == 0 || nb == 0 || !sets.iter().all(full) {
        return sets
            .iter()
            .map(|set| {
                overlap_block_shells(
                    &shell(angular_a, center_a, exponents_a, set.0),
                    &shell(angular_b, center_b, exponents_b, set.1),
                )
            })
            .collect();
    }
    let tuples_a = crate::formula::diatomic::cartesian_angular_tuples(angular_a);
    let tuples_b = crate::formula::diatomic::cartesian_angular_tuples(angular_b);
    // One `ShellPairPrimitives` per set: the validation (exponents only, so
    // the same first refusal) and the per-set coefficient products; the
    // normalizations are the same for every set.
    let shared: Vec<ShellPairPrimitives<f64>> = sets
        .iter()
        .map(|set| {
            shell_pair_primitives(
                &shell(angular_a, center_a, exponents_a, set.0),
                &shell(angular_b, center_b, exponents_b, set.1),
                &tuples_a,
                &tuples_b,
            )
        })
        .collect::<Result<_>>()?;
    let (width_a, width_b) = (angular_a + 1, angular_b + 1);
    let mut one_d = Vec::with_capacity(na * nb * 3 * width_a * width_b);
    for &exponent_a in exponents_a {
        for &exponent_b in exponents_b {
            for axis in 0..3 {
                overlap_1d_table(
                    angular_a,
                    angular_b,
                    exponent_a,
                    exponent_b,
                    center_a[axis],
                    center_b[axis],
                    &mut one_d,
                );
            }
        }
    }
    let index = |pair: usize, axis: usize, i: usize, j: usize| {
        ((pair * 3 + axis) * width_a + i) * width_b + j
    };
    let norms = &shared[0];
    let mut blocks = vec![vec![vec![0.0; tuples_b.len()]; tuples_a.len()]; sets.len()];
    let mut overlap = vec![0.0; sets.len()];
    for (ia, tuple_a) in tuples_a.iter().enumerate() {
        for (ib, tuple_b) in tuples_b.iter().enumerate() {
            overlap.fill(0.0);
            for pa in 0..na {
                for pb in 0..nb {
                    let pair = pa * nb + pb;
                    let mut raw = 1.0;
                    for axis in 0..3 {
                        raw *= one_d[index(pair, axis, tuple_a[axis], tuple_b[axis])];
                    }
                    for (sum, set) in overlap.iter_mut().zip(&shared) {
                        *sum += set.coefficient_products[pair]
                            * norms.norms_a[pa][ia]
                            * norms.norms_b[pb][ib]
                            * raw;
                    }
                }
            }
            for (block, sum) in blocks.iter_mut().zip(&overlap) {
                block[ia][ib] = *sum;
            }
        }
    }
    if angular_a == 0 && angular_b == 0 {
        for (block, &(left_coefficients, right_coefficients)) in blocks.iter_mut().zip(sets) {
            let left = shell(angular_a, center_a, exponents_a, left_coefficients);
            let right = shell(angular_b, center_b, exponents_b, right_coefficients);
            if let Some(overlap) = near_dependent_s_overlap(
                center_a,
                left.radial_primitives(),
                center_b,
                right.radial_primitives(),
            ) {
                block[0][0] = overlap;
            }
        }
    }
    Ok(blocks)
}

/// The value and the centre-`A` gradient of every Cartesian function pair of
/// two shells, `(S[tuple_a][tuple_b], [∂S/∂A_x, ∂S/∂A_y, ∂S/∂A_z])` — entry for
/// entry `overlap_grad_cgto` of the shells' contracted functions, BIT FOR BIT.
///
/// The per-function route forms `overlap_1d` for the function's own tuple and
/// for its `±1` neighbours along each axis, per Cartesian function pair per
/// primitive pair. Here one [`overlap_1d_table`] per primitive pair and axis
/// (orders `0..=l_a + 1` on the left, each entry the value `overlap_1d`
/// returns) serves every function pair, and each term is assembled as
/// `primitive_overlap` and `primitive_overlap_deriv_center_a` assemble it:
/// `(((c_a·c_b)·N_a)·N_b)·raw`, and per axis
/// `scale·(−l·raw(lower) + (2ζ_a)·raw(higher))` with `scale = ((c_a·c_b)·N_a)·N_b`
/// (`lower` absent at `l = 0`), both summed from zero in `(a, b)` order.
///
/// # Errors
/// The per-function route's refusal of a non-positive or non-finite exponent.
pub(crate) fn overlap_grad_blocks_shells(
    a: &ShellFunctions<'_, f64>,
    b: &ShellFunctions<'_, f64>,
) -> Result<(Vec<Vec<f64>>, [Vec<Vec<f64>>; 3])> {
    if a.angular_momentum == 0 && b.angular_momentum == 0 {
        if let Some(overlap) = near_dependent_s_gradient(
            a.center,
            a.radial_primitives(),
            b.center,
            b.radial_primitives(),
        ) {
            return Ok((
                vec![vec![overlap.overlap]],
                overlap.d_center_a.map(|entry| vec![vec![entry]]),
            ));
        }
    }
    let tuples_a = crate::formula::diatomic::cartesian_angular_tuples(a.angular_momentum);
    let tuples_b = crate::formula::diatomic::cartesian_angular_tuples(b.angular_momentum);
    let (na, nb) = (a.primitives(), b.primitives());
    let zeros = || vec![vec![0.0; tuples_b.len()]; tuples_a.len()];
    let mut value = zeros();
    let mut gradient = [zeros(), zeros(), zeros()];
    if na == 0 || nb == 0 {
        return Ok((value, gradient));
    }
    let shared = shell_pair_primitives(a, b, &tuples_a, &tuples_b)?;
    let (width_a, width_b) = (a.angular_momentum + 2, b.angular_momentum + 1);
    let mut one_d = Vec::with_capacity(na * nb * 3 * width_a * width_b);
    for pa in 0..na {
        for pb in 0..nb {
            for axis in 0..3 {
                overlap_1d_table(
                    a.angular_momentum + 1,
                    b.angular_momentum,
                    a.exponents[pa],
                    b.exponents[pb],
                    a.center[axis],
                    b.center[axis],
                    &mut one_d,
                );
            }
        }
    }
    let index = |pair: usize, axis: usize, i: usize, j: usize| {
        ((pair * 3 + axis) * width_a + i) * width_b + j
    };
    let raw = |pair: usize, tuple_a: [usize; 3], tuple_b: [usize; 3]| {
        let mut value = 1.0;
        for axis in 0..3 {
            value *= one_d[index(pair, axis, tuple_a[axis], tuple_b[axis])];
        }
        value
    };
    for (ia, &tuple_a) in tuples_a.iter().enumerate() {
        for (ib, &tuple_b) in tuples_b.iter().enumerate() {
            let mut overlap = 0.0;
            let mut d_center_a = [0.0; 3];
            for pa in 0..na {
                for pb in 0..nb {
                    let pair = pa * nb + pb;
                    let scale = shared.coefficient_products[pair]
                        * shared.norms_a[pa][ia]
                        * shared.norms_b[pb][ib];
                    overlap += scale * raw(pair, tuple_a, tuple_b);
                    for (axis, slot) in d_center_a.iter_mut().enumerate() {
                        let lower_term = if tuple_a[axis] == 0 {
                            0.0
                        } else {
                            let mut lower = tuple_a;
                            lower[axis] -= 1;
                            -(tuple_a[axis] as f64) * raw(pair, lower, tuple_b)
                        };
                        let mut higher = tuple_a;
                        higher[axis] += 1;
                        let higher_term = 2.0 * a.exponents[pa] * raw(pair, higher, tuple_b);
                        *slot += scale * (lower_term + higher_term);
                    }
                }
            }
            value[ia][ib] = overlap;
            for axis in 0..3 {
                gradient[axis][ia][ib] = d_center_a[axis];
            }
        }
    }
    Ok((value, gradient))
}

/// [`overlap_blocks_shells_sets`] values for every set in `sets` (base pair
/// first) PLUS the [`overlap_grad_blocks_shells`] value and centre-`A`
/// gradient for the base pair, from ONE `overlap_1d_table` build per
/// (primitive pair, axis).
///
/// An `overlap_1d_table` entry `(i, j)` depends only on the primitive pair,
/// the axis and `(i, j)` — never on the run widths — so the gradient-width
/// table (`i <= l_a + 1`) holds the value entries bit for bit. The base loop
/// below is the gradient kernel's loop verbatim and each extra set folds like
/// the value kernel (same nesting, same scales, same `raw` association), so
/// the three outputs are entry for entry what the two separate kernels
/// return.
///
/// This is the overlap-gradient pair path: its value, derivative and
/// q-vSZP-response passes share exponents and centres and differ only in
/// coefficients. `extra_sets` are the response pairs (validated full-length
/// like the value kernel); the primitive validation is the gradient kernel's
/// (exponents only, so one shared check covers every set).
pub(crate) fn overlap_grad_blocks_shells_sets(
    a: &ShellFunctions<'_, f64>,
    b: &ShellFunctions<'_, f64>,
    extra_sets: &[(&[f64], &[f64])],
) -> Result<(Vec<Vec<f64>>, [Vec<Vec<f64>>; 3], Vec<Vec<Vec<f64>>>)> {
    let tuples_a = crate::formula::diatomic::cartesian_angular_tuples(a.angular_momentum);
    let tuples_b = crate::formula::diatomic::cartesian_angular_tuples(b.angular_momentum);
    let (na, nb) = (a.primitives(), b.primitives());
    let (ea, eb) = (a.exponents.len(), b.exponents.len());
    for (index, (set_left, set_right)) in extra_sets.iter().enumerate() {
        if set_left.len() != ea || set_right.len() != eb {
            return Err(GxtbError::DimensionMismatch {
                context: format!("overlap_grad_blocks_shells_sets response set {index}"),
                expected: format!("{ea} left and {eb} right coefficients"),
                actual: format!(
                    "{} left and {} right coefficients",
                    set_left.len(),
                    set_right.len()
                ),
            });
        }
    }
    let zeros = || vec![vec![0.0; tuples_b.len()]; tuples_a.len()];
    let mut value = zeros();
    let mut gradient = [zeros(), zeros(), zeros()];
    let mut extra: Vec<Vec<Vec<f64>>> = (0..extra_sets.len()).map(|_| zeros()).collect();
    if na == 0 || nb == 0 {
        return Ok((value, gradient, extra));
    }
    let shared = shell_pair_primitives(a, b, &tuples_a, &tuples_b)?;
    let (width_a, width_b) = (a.angular_momentum + 2, b.angular_momentum + 1);
    let mut one_d = Vec::with_capacity(na * nb * 3 * width_a * width_b);
    for pa in 0..na {
        for pb in 0..nb {
            for axis in 0..3 {
                overlap_1d_table(
                    a.angular_momentum + 1,
                    b.angular_momentum,
                    a.exponents[pa],
                    b.exponents[pb],
                    a.center[axis],
                    b.center[axis],
                    &mut one_d,
                );
            }
        }
    }
    let index = |pair: usize, axis: usize, i: usize, j: usize| {
        ((pair * 3 + axis) * width_a + i) * width_b + j
    };
    let raw = |pair: usize, tuple_a: [usize; 3], tuple_b: [usize; 3]| {
        let mut value = 1.0;
        for axis in 0..3 {
            value *= one_d[index(pair, axis, tuple_a[axis], tuple_b[axis])];
        }
        value
    };
    for (ia, &tuple_a) in tuples_a.iter().enumerate() {
        for (ib, &tuple_b) in tuples_b.iter().enumerate() {
            let mut overlap = 0.0;
            let mut d_center_a = [0.0; 3];
            let mut extra_sums = vec![0.0; extra_sets.len()];
            for pa in 0..na {
                for pb in 0..nb {
                    let pair = pa * nb + pb;
                    let raw_value = raw(pair, tuple_a, tuple_b);
                    let base_scale = shared.coefficient_products[pair]
                        * shared.norms_a[pa][ia]
                        * shared.norms_b[pb][ib];
                    overlap += base_scale * raw_value;
                    for (axis, slot) in d_center_a.iter_mut().enumerate() {
                        let lower_term = if tuple_a[axis] == 0 {
                            0.0
                        } else {
                            let mut lower = tuple_a;
                            lower[axis] -= 1;
                            -(tuple_a[axis] as f64) * raw(pair, lower, tuple_b)
                        };
                        let mut higher = tuple_a;
                        higher[axis] += 1;
                        let higher_term = 2.0 * a.exponents[pa] * raw(pair, higher, tuple_b);
                        *slot += base_scale * (lower_term + higher_term);
                    }
                    for (sum, (set_left, set_right)) in extra_sums.iter_mut().zip(extra_sets.iter())
                    {
                        // Same association as the value kernel:
                        // ((c_a.c_b).N_a).N_b).raw, pairs in (a, b) order.
                        *sum += ((set_left[pa] * set_right[pb]) * shared.norms_a[pa][ia])
                            * shared.norms_b[pb][ib]
                            * raw_value;
                    }
                }
            }
            value[ia][ib] = overlap;
            for axis in 0..3 {
                gradient[axis][ia][ib] = d_center_a[axis];
            }
            for (block, sum) in extra.iter_mut().zip(&extra_sums) {
                block[ia][ib] = *sum;
            }
        }
    }
    if a.angular_momentum == 0 && b.angular_momentum == 0 {
        if let Some(overlap) = near_dependent_s_gradient(
            a.center,
            a.radial_primitives(),
            b.center,
            b.radial_primitives(),
        ) {
            value[0][0] = overlap.overlap;
            gradient = overlap.d_center_a.map(|entry| vec![vec![entry]]);
        }
        for (block, &(left_coefficients, right_coefficients)) in extra.iter_mut().zip(extra_sets) {
            let left = a
                .exponents
                .iter()
                .copied()
                .zip(left_coefficients.iter().copied());
            let right = b
                .exponents
                .iter()
                .copied()
                .zip(right_coefficients.iter().copied());
            if let Some(overlap) = near_dependent_s_overlap(a.center, left, b.center, right) {
                block[0][0] = overlap;
            }
        }
    }
    Ok((value, gradient, extra))
}

/// The Cartesian moment blocks of two SHELLS about one origin for several
/// powers, `[power][tuple_a][tuple_b]` — entry for entry `moment_cgto` of
/// the shells' contracted functions, BIT FOR BIT, for `f64` and every `Jet`.
///
/// [`overlap_block_shells`]'s sharing one level up: per primitive pair and
/// axis, the table of 1D moments over every `(i, j)` and every order
/// `0..=max` the powers need is formed once ([`moment_1d_table`], each entry
/// the value `moment_1d` returns), and every power of every Cartesian function
/// pair is assembled as `moment_cgto` → `primitive_moment` →
/// `primitive_moment_raw` assemble it (`((1·I_x)·I_y)·I_z` from
/// `T::from_f64(1.0)`, `(((c_a·c_b)·N_a)·N_b)·raw`, pairs summed from zero in
/// `(a, b)` order).
///
/// # Errors
/// As [`overlap_block_shells`].
pub(crate) fn moment_blocks_shells<T: Scalar>(
    a: &ShellFunctions<'_, T>,
    b: &ShellFunctions<'_, T>,
    moment_origin: [T; 3],
    moment_powers: &[[usize; 3]],
) -> Result<Vec<Vec<Vec<T>>>>
where
    f64: LhsOps<T>,
{
    let tuples_a = crate::formula::diatomic::cartesian_angular_tuples(a.angular_momentum);
    let tuples_b = crate::formula::diatomic::cartesian_angular_tuples(b.angular_momentum);
    let zero = T::from_f64(0.0);
    let (na, nb) = (a.primitives(), b.primitives());
    let mut blocks = vec![vec![vec![zero; tuples_b.len()]; tuples_a.len()]; moment_powers.len()];
    if na == 0 || nb == 0 || moment_powers.is_empty() {
        return Ok(blocks);
    }
    let shared = shell_pair_primitives(a, b, &tuples_a, &tuples_b)?;
    let mut max_order = [0usize; 3];
    for power in moment_powers {
        for axis in 0..3 {
            max_order[axis] = max_order[axis].max(power[axis]);
        }
    }
    let width_b = b.angular_momentum + 1;
    // Per (pair, axis) one `moment_1d_table` run of
    // `(la + 1) · (lb + 1) · (max_order[axis] + 1)` values; `start` records
    // where each run begins (the runs differ in length by axis).
    let mut one_d: Vec<T> = Vec::new();
    let mut start = Vec::with_capacity(na * nb * 3);
    for pa in 0..na {
        for pb in 0..nb {
            for axis in 0..3 {
                start.push(one_d.len());
                moment_1d_table(
                    a.angular_momentum,
                    b.angular_momentum,
                    max_order[axis],
                    a.exponents[pa],
                    b.exponents[pb],
                    a.center[axis],
                    b.center[axis],
                    moment_origin[axis],
                    &mut one_d,
                );
            }
        }
    }
    let at = |pair: usize, axis: usize, i: usize, j: usize, q: usize| {
        let width_q = max_order[axis] + 1;
        one_d[start[pair * 3 + axis] + (i * width_b + j) * width_q + q]
    };
    let mut values = vec![zero; moment_powers.len()];
    for (ia, tuple_a) in tuples_a.iter().enumerate() {
        for (ib, tuple_b) in tuples_b.iter().enumerate() {
            for value in values.iter_mut() {
                *value = T::from_f64(0.0);
            }
            for pa in 0..na {
                for pb in 0..nb {
                    let pair = pa * nb + pb;
                    let scale = shared.coefficient_products[pair]
                        * shared.norms_a[pa][ia]
                        * shared.norms_b[pb][ib];
                    for (value, power) in values.iter_mut().zip(moment_powers.iter()) {
                        let mut raw = T::from_f64(1.0);
                        for axis in 0..3 {
                            raw *= at(pair, axis, tuple_a[axis], tuple_b[axis], power[axis]);
                        }
                        *value += scale * raw;
                    }
                }
            }
            for (block, value) in blocks.iter_mut().zip(values.iter()) {
                block[ia][ib] = *value;
            }
        }
    }
    Ok(blocks)
}

/// `(2n − 1)!! · √π` — the `f64 * f64` numerator of [`gaussian_moment`],
/// hoisted out of the generic scope. `PI.sqrt()` is kept literally: design §1.2
/// forbids swapping it for `SQRT_PI`.
#[inline(always)]
fn gaussian_moment_numerator(n: usize) -> f64 {
    odd_double_factorial(2 * n as i32 - 1) * std::f64::consts::PI.sqrt()
}

/// `n + 1/2` — the `f64 + f64` exponent of [`gaussian_moment`], hoisted out of
/// the generic scope.
#[inline(always)]
fn gaussian_moment_half_power(n: usize) -> f64 {
    n as f64 + 0.5
}

/// `∫ x^power e^{−p x²} dx`.
///
/// The `power % 2 == 1` branch is on an INTEGER, not on `T`: it selects the
/// identically-zero function, so every derivative of that branch is zero and no
/// finite-difference gate needs a margin around it (design §1.2 item 3).
pub(crate) fn gaussian_moment<T: Scalar>(power: usize, exponent: T) -> T
where
    f64: LhsOps<T>,
{
    if power % 2 == 1 {
        return T::from_f64(0.0);
    }
    let n = power / 2;
    gaussian_moment_numerator(n)
        / (2.0_f64.powi(n as i32) * exponent.powf(gaussian_moment_half_power(n)))
}

fn binomial(n: usize, k: usize) -> f64 {
    if k > n {
        return 0.0;
    }
    let k = k.min(n - k);
    let mut value = 1.0;
    for i in 0..k {
        value *= (n - i) as f64 / (i + 1) as f64;
    }
    value
}

fn odd_double_factorial(n: i32) -> f64 {
    if n <= 0 {
        return 1.0;
    }
    let mut value = 1.0;
    let mut current = n;
    while current > 1 {
        value *= current as f64;
        current -= 2;
    }
    value
}

/// Constant guard (design §1.2 item 3): the test is on the BASE-POINT value, so a
/// Jet takes the same branch as its `f64` value and the refusal is an error
/// return, never a differentiated number. Gate fixtures must keep every stencil
/// point at a positive exponent.
fn validate_primitive<T: Scalar>(primitive: CartesianGaussianPrimitiveT<T>) -> Result<()>
where
    f64: LhsOps<T>,
{
    let exponent = primitive.exponent.value();
    if exponent <= 0.0 || !exponent.is_finite() {
        return Err(GxtbError::InvalidInput(format!(
            "Gaussian exponent must be positive and finite, got {exponent}"
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn s_primitive(exponent: f64, coefficient: f64) -> CartesianGaussianPrimitive {
        CartesianGaussianPrimitive {
            exponent,
            coefficient,
            angular: [0, 0, 0],
        }
    }

    #[test]
    fn nearly_dependent_normalized_s_contractions_retain_their_positive_norm() {
        let coefficients = [1.0, -1.0];
        let extra_coefficients = [0.5, -0.5];
        let mut maximum_relative_error = 0.0_f64;
        let mut former_relative_error = 0.0_f64;
        for rescale in [-100, 0, 100] {
            let alpha = 2.0_f64.powi(rescale);
            for mismatch in [-6, -12, -18, -26, -40] {
                let delta = 2.0_f64.powi(mismatch);
                let beta = alpha * (1.0 + delta);
                let t = (delta / (2.0 + delta)).powi(2);
                // Positive binomial series for 2[1 - (1 - t)^(3/4)].
                let mut reference = 0.0;
                let mut term = 1.5 * t;
                for n in 1..10 {
                    reference += term;
                    term *= t * (f64::from(n) - 0.75) / (f64::from(n) + 1.0);
                }
                for exponents in [[alpha, beta], [beta, alpha]] {
                    let shell = ShellFunctions {
                        angular_momentum: 0,
                        center: [0.0; 3],
                        exponents: &exponents,
                        coefficients: &coefficients,
                    };
                    let contracted = ContractedGaussian {
                        center: shell.center,
                        primitives: (0..2).map(|i| shell.primitive(i, [0; 3])).collect(),
                    };
                    let overlap = overlap_cgto(&contracted, &contracted).unwrap();
                    let block = overlap_block_shells(&shell, &shell).unwrap();
                    let (gradient_value, gradient) =
                        overlap_grad_blocks_shells(&shell, &shell).unwrap();
                    let (combined, combined_gradient, extra) = overlap_grad_blocks_shells_sets(
                        &shell,
                        &shell,
                        &[(&coefficients, &extra_coefficients)],
                    )
                    .unwrap();
                    let blocks = overlap_blocks_shells_sets(
                        (0, shell.center, &exponents),
                        (0, shell.center, &exponents),
                        &[
                            (&coefficients, &coefficients),
                            (&coefficients, &extra_coefficients),
                        ],
                    )
                    .unwrap();
                    assert_eq!(gradient, combined_gradient);
                    assert!(gradient.iter().all(|v| v[0][0] == 0.0));
                    assert_eq!(
                        overlap_grad_cgto(&contracted, &contracted).unwrap().overlap,
                        overlap
                    );
                    for actual in [
                        overlap,
                        block[0][0],
                        gradient_value[0][0],
                        combined[0][0],
                        blocks[0][0][0],
                        2.0 * extra[0][0][0],
                        2.0 * blocks[1][0][0],
                    ] {
                        assert!(actual > 0.0);
                        maximum_relative_error =
                            maximum_relative_error.max((actual / reference - 1.0).abs());
                    }
                    let control = ContractedGaussian {
                        center: shell.center,
                        primitives: vec![CartesianGaussianPrimitive {
                            exponent: exponents[0],
                            coefficient: 1.0,
                            angular: [0; 3],
                        }],
                    };
                    let cross = overlap_cgto(&contracted, &control).unwrap();
                    assert!((2.0 * cross / reference - 1.0).abs() < 3.0e-14);
                    let former = legacy::overlap_cgto(&contracted, &contracted).unwrap();
                    former_relative_error =
                        former_relative_error.max((former / reference - 1.0).abs());
                }
            }
        }
        assert!(maximum_relative_error < 3.0e-14);
        eprintln!(
            "Near-dependent overlap maximum relative error {maximum_relative_error:.3e}; previous {former_relative_error:.3e}"
        );
    }

    #[test]
    fn normalized_s_overlap_is_one_for_identical_primitives() {
        let primitive = s_primitive(0.7, 1.0);
        let overlap = primitive_overlap(primitive, [0.0; 3], primitive, [0.0; 3]).unwrap();
        assert!((overlap - 1.0).abs() < 1.0e-12);
    }

    #[test]
    fn primitive_overlap_second_derivatives_match_finite_difference() {
        // p x s and beyond: verify H_AA vs FD of the analytic first derivative,
        // the exact translational invariant H_AB = -H_AA, and H_AA symmetry.
        let prim_a = CartesianGaussianPrimitive {
            exponent: 1.2,
            coefficient: 0.9,
            angular: [1, 0, 1],
        };
        let prim_b = CartesianGaussianPrimitive {
            exponent: 0.8,
            coefficient: 1.1,
            angular: [0, 1, 0],
        };
        let center_a = [0.13, -0.22, 0.35];
        let center_b = [0.71, 0.44, -0.28];
        let (h_aa, h_ab) =
            primitive_overlap_deriv2_center(prim_a, center_a, prim_b, center_b).unwrap();

        let h = 1.0e-6;
        for a in 0..3 {
            for b in 0..3 {
                // FD of the a-component of dA wrt A_b.
                let mut plus = center_a;
                plus[b] += h;
                let mut minus = center_a;
                minus[b] -= h;
                let dp = primitive_overlap_deriv_center_a(prim_a, plus, prim_b, center_b).unwrap();
                let dm = primitive_overlap_deriv_center_a(prim_a, minus, prim_b, center_b).unwrap();
                let fd = (dp[a] - dm[a]) / (2.0 * h);
                assert!(
                    (h_aa[a][b] - fd).abs() < 1.0e-6,
                    "H_AA[{a}][{b}] {} vs fd {fd}",
                    h_aa[a][b]
                );
                // exact invariants
                assert!(
                    (h_ab[a][b] + h_aa[a][b]).abs() < 1.0e-12,
                    "H_AB[{a}][{b}] != -H_AA"
                );
                assert!(
                    (h_aa[a][b] - h_aa[b][a]).abs() < 1.0e-12,
                    "H_AA not symmetric"
                );
            }
        }
    }

    #[test]
    fn primitive_moment_second_derivatives_match_finite_difference() {
        // All six ∂²/∂{A,B,O}² blocks of a primitive moment vs FD of the analytic
        // first derivatives, plus the exact translational-invariance identities
        // (translating A,B,O together leaves the moment fixed):
        //   H_AA + H_AB + H_AO = 0,  H_ABᵀ + H_BB + H_BO = 0,
        //   H_AOᵀ + H_BOᵀ + H_OO = 0.
        let prim_a = CartesianGaussianPrimitive {
            exponent: 1.2,
            coefficient: 0.9,
            angular: [1, 0, 1],
        };
        let prim_b = CartesianGaussianPrimitive {
            exponent: 0.8,
            coefficient: 1.1,
            angular: [0, 1, 0],
        };
        let ca = [0.13, -0.22, 0.35];
        let cb = [0.71, 0.44, -0.28];
        let origin = [0.05, 0.2, -0.1];
        let power = [2usize, 1, 0];
        let d2 =
            primitive_moment_second_derivatives(prim_a, ca, prim_b, cb, origin, power).unwrap();

        let h = 1.0e-6;
        let fd_wrt = |base: [f64; 3], b: usize, eval: &dyn Fn([f64; 3]) -> [f64; 3], a: usize| {
            let mut plus = base;
            plus[b] += h;
            let mut minus = base;
            minus[b] -= h;
            (eval(plus)[a] - eval(minus)[a]) / (2.0 * h)
        };
        let da = |ca: [f64; 3], cb: [f64; 3], o: [f64; 3]| {
            primitive_moment_deriv_center_a(prim_a, ca, prim_b, cb, o, power).unwrap()
        };
        let db = |ca: [f64; 3], cb: [f64; 3], o: [f64; 3]| {
            primitive_moment_deriv_center_b(prim_a, ca, prim_b, cb, o, power).unwrap()
        };
        let d_o = |ca: [f64; 3], cb: [f64; 3], o: [f64; 3]| {
            primitive_moment_deriv_origin(prim_a, ca, prim_b, cb, o, power).unwrap()
        };
        for a in 0..3 {
            for b in 0..3 {
                let fd_aa = fd_wrt(ca, b, &|x| da(x, cb, origin), a);
                let fd_ab = fd_wrt(cb, b, &|x| da(ca, x, origin), a);
                let fd_ao = fd_wrt(origin, b, &|x| da(ca, cb, x), a);
                let fd_bb = fd_wrt(cb, b, &|x| db(ca, x, origin), a);
                let fd_bo = fd_wrt(origin, b, &|x| db(ca, cb, x), a);
                let fd_oo = fd_wrt(origin, b, &|x| d_o(ca, cb, x), a);
                for (name, an, fd) in [
                    ("AA", d2.h_aa[a][b], fd_aa),
                    ("AB", d2.h_ab[a][b], fd_ab),
                    ("AO", d2.h_ao[a][b], fd_ao),
                    ("BB", d2.h_bb[a][b], fd_bb),
                    ("BO", d2.h_bo[a][b], fd_bo),
                    ("OO", d2.h_oo[a][b], fd_oo),
                ] {
                    assert!(
                        (an - fd).abs() < 1.0e-6,
                        "H_{name}[{a}][{b}] = {an} vs fd {fd}"
                    );
                }
                // Translational-invariance identities (FD-free).
                assert!(
                    (d2.h_aa[a][b] + d2.h_ab[a][b] + d2.h_ao[a][b]).abs() < 1.0e-9,
                    "H_AA+H_AB+H_AO != 0 at [{a}][{b}]"
                );
                assert!(
                    (d2.h_ab[b][a] + d2.h_bb[a][b] + d2.h_bo[a][b]).abs() < 1.0e-9,
                    "H_ABᵀ+H_BB+H_BO != 0 at [{a}][{b}]"
                );
                assert!(
                    (d2.h_ao[b][a] + d2.h_bo[b][a] + d2.h_oo[a][b]).abs() < 1.0e-9,
                    "H_AOᵀ+H_BOᵀ+H_OO != 0 at [{a}][{b}]"
                );
            }
        }
    }

    #[test]
    fn moment_block_second_derivatives_match_finite_difference() {
        // Contracted moment second derivatives: all six ∂²/∂{A,B,O}² blocks vs FD
        // of the contracted first derivatives (moment_grad_cgto), plus the three
        // translational-invariance identities.
        let a = ContractedGaussian {
            center: [0.1, -0.2, 0.3],
            primitives: vec![
                CartesianGaussianPrimitive {
                    exponent: 1.3,
                    coefficient: 0.7,
                    angular: [1, 0, 0],
                },
                CartesianGaussianPrimitive {
                    exponent: 0.6,
                    coefficient: 0.4,
                    angular: [1, 0, 0],
                },
            ],
        };
        let b = ContractedGaussian {
            center: [0.7, 0.4, -0.25],
            primitives: vec![
                CartesianGaussianPrimitive {
                    exponent: 0.9,
                    coefficient: 0.55,
                    angular: [0, 1, 0],
                },
                CartesianGaussianPrimitive {
                    exponent: 0.5,
                    coefficient: 0.35,
                    angular: [0, 1, 0],
                },
            ],
        };
        let origin = [0.05, 0.15, -0.1];
        let power = [2usize, 1, 0];
        let d2 = moment_block_second_derivatives(&a, &b, origin, power).unwrap();

        let grad = |ca: [f64; 3], cb: [f64; 3], o: [f64; 3]| {
            let aa = ContractedGaussian {
                center: ca,
                primitives: a.primitives.clone(),
            };
            let bb = ContractedGaussian {
                center: cb,
                primitives: b.primitives.clone(),
            };
            moment_grad_cgto(&aa, &bb, o, power).unwrap()
        };
        let h = 1.0e-6;
        let fd = |base: [f64; 3], axis: usize, f: &dyn Fn([f64; 3]) -> f64| {
            let mut p = base;
            p[axis] += h;
            let mut m = base;
            m[axis] -= h;
            (f(p) - f(m)) / (2.0 * h)
        };
        for i in 0..3 {
            for j in 0..3 {
                let fd_aa = fd(a.center, j, &|x| grad(x, b.center, origin).d_center_a[i]);
                let fd_ab = fd(b.center, j, &|x| grad(a.center, x, origin).d_center_a[i]);
                let fd_ao = fd(origin, j, &|x| grad(a.center, b.center, x).d_center_a[i]);
                let fd_bb = fd(b.center, j, &|x| grad(a.center, x, origin).d_center_b[i]);
                let fd_bo = fd(origin, j, &|x| grad(a.center, b.center, x).d_center_b[i]);
                let fd_oo = fd(origin, j, &|x| grad(a.center, b.center, x).d_origin[i]);
                for (name, an, num) in [
                    ("AA", d2.h_aa[i][j], fd_aa),
                    ("AB", d2.h_ab[i][j], fd_ab),
                    ("AO", d2.h_ao[i][j], fd_ao),
                    ("BB", d2.h_bb[i][j], fd_bb),
                    ("BO", d2.h_bo[i][j], fd_bo),
                    ("OO", d2.h_oo[i][j], fd_oo),
                ] {
                    assert!(
                        (an - num).abs() < 1.0e-6,
                        "moment H_{name}[{i}][{j}] = {an} vs fd {num}"
                    );
                }
                assert!(
                    (d2.h_aa[i][j] + d2.h_ab[i][j] + d2.h_ao[i][j]).abs() < 1.0e-9,
                    "H_AA+H_AB+H_AO != 0 at [{i}][{j}]"
                );
                assert!(
                    (d2.h_ab[j][i] + d2.h_bb[i][j] + d2.h_bo[i][j]).abs() < 1.0e-9,
                    "H_ABᵀ+H_BB+H_BO != 0 at [{i}][{j}]"
                );
                assert!(
                    (d2.h_ao[j][i] + d2.h_bo[j][i] + d2.h_oo[i][j]).abs() < 1.0e-9,
                    "H_AOᵀ+H_BOᵀ+H_OO != 0 at [{i}][{j}]"
                );
            }
        }
    }

    #[test]
    fn normalized_s_moments_match_gaussian_expectations() {
        let primitive = s_primitive(0.5, 1.0);
        let center = [0.2, -0.3, 0.4];
        let dipole =
            primitive_moment(primitive, center, primitive, center, center, [1, 0, 0]).unwrap();
        let second =
            primitive_moment(primitive, center, primitive, center, center, [2, 0, 0]).unwrap();
        assert!(dipole.abs() < 1.0e-14);
        assert!((second - 0.5).abs() < 1.0e-12);
    }

    /// The batched multi-power / multi-set kernels must be BIT-identical to the
    /// per-power `moment_cgto` reference (same factors and summation order) —
    /// they carry the AES/H0 moment blocks and their q-vSZP response blocks.
    #[test]
    fn moment_cgto_multi_sets_matches_per_set_calls() {
        let powers: [[usize; 3]; 10] = [
            [0, 0, 0],
            [1, 0, 0],
            [0, 1, 0],
            [0, 0, 1],
            [2, 0, 0],
            [1, 1, 0],
            [0, 2, 0],
            [1, 0, 1],
            [0, 1, 1],
            [0, 0, 2],
        ];
        let center_a = [0.1, -0.2, 0.3];
        let center_b = [0.9, 0.4, -0.5];
        let origin = [0.05, 0.0, -0.1];
        let exponents_a = [0.8, 1.7, 0.35];
        let exponents_b = [0.6, 2.1];
        let angular_a = [1, 0, 1];
        let angular_b = [0, 2, 0];
        let coeff_a: [&[f64]; 2] = [&[0.7, 0.3, -0.15], &[0.01, -0.4, 0.9]];
        let coeff_b: [&[f64]; 2] = [&[1.1, -0.2], &[0.55, 0.65]];

        let make = |coeffs: &[f64], exponents: &[f64], angular: [usize; 3], center: [f64; 3]| {
            ContractedGaussian {
                center,
                primitives: exponents
                    .iter()
                    .zip(coeffs.iter())
                    .map(|(&exponent, &coefficient)| CartesianGaussianPrimitive {
                        exponent,
                        coefficient,
                        angular,
                    })
                    .collect(),
            }
        };

        let sets = [
            (coeff_a[0], coeff_b[0]),
            (coeff_a[1], coeff_b[0]),
            (coeff_a[0], coeff_b[1]),
        ];
        let mut batch = vec![0.0; sets.len() * powers.len()];
        moment_cgto_multi_sets(
            center_a,
            center_b,
            &exponents_a,
            &exponents_b,
            angular_a,
            angular_b,
            &sets,
            origin,
            &powers,
            &mut batch,
        )
        .unwrap();

        for (set, (ca, cb)) in sets.iter().enumerate() {
            let a = make(ca, &exponents_a, angular_a, center_a);
            let b = make(cb, &exponents_b, angular_b, center_b);
            let mut multi = vec![0.0; powers.len()];
            moment_cgto_multi(&a, &b, origin, &powers, &mut multi).unwrap();
            for (index, &power) in powers.iter().enumerate() {
                let reference = moment_cgto(&a, &b, origin, power).unwrap();
                assert!(
                    reference.to_bits() == multi[index].to_bits(),
                    "multi[{set}][{index}] {} != reference {}",
                    multi[index],
                    reference
                );
                assert!(
                    reference.to_bits() == batch[set * powers.len() + index].to_bits(),
                    "sets[{set}][{index}] {} != reference {}",
                    batch[set * powers.len() + index],
                    reference
                );
            }
        }
    }

    /// The shell-pair kernels (`overlap_block_shells`, `moment_blocks_shells`
    /// — the Jet folds of the frozen functional) are BIT-identical to the
    /// per-function `overlap_cgto` / per-power `moment_cgto` of the same
    /// contracted functions, at `f64` AND at a `Jet` whose centres and
    /// coefficients carry derivative directions, for every shell pair up to
    /// `d × d` and the AES / H0-multipole powers — so the sharing cannot hide
    /// a changed association in any Taylor coefficient.
    fn assert_shell_kernels_bit_identical<T: Scalar>(
        label: &str,
        center_a: [T; 3],
        center_b: [T; 3],
        origin: [T; 3],
        exponents_a: &[T],
        coefficients_a: &[T],
        exponents_b: &[T],
        coefficients_b: &[T],
        bits: impl Fn(&T) -> Vec<u64>,
    ) -> usize
    where
        f64: LhsOps<T>,
    {
        use crate::formula::diatomic::cartesian_angular_tuples;
        let powers: [[usize; 3]; 10] = [
            [0, 0, 0],
            [1, 0, 0],
            [0, 1, 0],
            [0, 0, 1],
            [2, 0, 0],
            [1, 1, 0],
            [0, 2, 0],
            [1, 0, 1],
            [0, 1, 1],
            [0, 0, 2],
        ];
        let functions = |l: usize, center: [T; 3], exponents: &[T], coefficients: &[T]| {
            cartesian_angular_tuples(l)
                .into_iter()
                .map(|angular| ContractedGaussianT {
                    center,
                    primitives: exponents
                        .iter()
                        .zip(coefficients.iter())
                        .map(|(&exponent, &coefficient)| CartesianGaussianPrimitiveT {
                            exponent,
                            coefficient,
                            angular,
                        })
                        .collect(),
                })
                .collect::<Vec<_>>()
        };
        let mut compared = 0usize;
        for la in 0..=2 {
            for lb in 0..=2 {
                let shell_a = ShellFunctions {
                    angular_momentum: la,
                    center: center_a,
                    exponents: exponents_a,
                    coefficients: coefficients_a,
                };
                let shell_b = ShellFunctions {
                    angular_momentum: lb,
                    center: center_b,
                    exponents: exponents_b,
                    coefficients: coefficients_b,
                };
                let left = functions(la, center_a, exponents_a, coefficients_a);
                let right = functions(lb, center_b, exponents_b, coefficients_b);
                let overlap = overlap_block_shells(&shell_a, &shell_b).unwrap();
                let moments = moment_blocks_shells(&shell_a, &shell_b, origin, &powers).unwrap();
                assert_eq!(overlap.len(), left.len(), "{label}: overlap rows");
                assert_eq!(moments.len(), powers.len(), "{label}: moment powers");
                for (ia, l) in left.iter().enumerate() {
                    assert_eq!(overlap[ia].len(), right.len(), "{label}: overlap columns");
                    for (ib, r) in right.iter().enumerate() {
                        let reference = overlap_cgto(l, r).unwrap();
                        assert_eq!(
                            bits(&reference),
                            bits(&overlap[ia][ib]),
                            "{label}: overlap l={la} l'={lb} [{ia}][{ib}]"
                        );
                        compared += 1;
                        for (k, &power) in powers.iter().enumerate() {
                            let reference = moment_cgto(l, r, origin, power).unwrap();
                            assert_eq!(
                                bits(&reference),
                                bits(&moments[k][ia][ib]),
                                "{label}: moment {power:?} l={la} l'={lb} [{ia}][{ib}]"
                            );
                            compared += 1;
                        }
                    }
                }
            }
        }
        compared
    }

    /// The multi-set and gradient shell kernels (production f64 overlap
    /// builders) against the per-function route, `to_bits`, every entry, for
    /// `l = 0..=3` on both sides, three coefficient sets (one with fewer
    /// coefficients than exponents, which takes the per-set fallback).
    #[test]
    fn the_multi_set_and_gradient_shell_kernels_are_the_per_function_integrals_bit_for_bit() {
        use crate::formula::diatomic::cartesian_angular_tuples;
        let exponents_a = [0.8, 1.7, 0.35];
        let exponents_b = [0.6, 2.1];
        let sets_a: [&[f64]; 3] = [&[0.7, 0.3, -0.15], &[-0.02, 0.11, 0.4], &[0.5, 0.25]];
        let sets_b: [&[f64]; 3] = [&[1.1, -0.2], &[0.03, 0.9], &[-0.6, 0.45]];
        let center_a = [0.1, -0.2, 0.3];
        let center_b = [0.9, 0.4, -0.5];
        let functions = |l: usize, center: [f64; 3], exponents: &[f64], coefficients: &[f64]| {
            cartesian_angular_tuples(l)
                .into_iter()
                .map(|angular| ContractedGaussian {
                    center,
                    primitives: exponents
                        .iter()
                        .zip(coefficients.iter())
                        .map(|(&exponent, &coefficient)| CartesianGaussianPrimitive {
                            exponent,
                            coefficient,
                            angular,
                        })
                        .collect(),
                })
                .collect::<Vec<_>>()
        };
        let mut compared = 0usize;
        for la in 0..=3 {
            for lb in 0..=3 {
                let sets: Vec<(&[f64], &[f64])> =
                    sets_a.iter().copied().zip(sets_b.iter().copied()).collect();
                let blocks = overlap_blocks_shells_sets(
                    (la, center_a, &exponents_a),
                    (lb, center_b, &exponents_b),
                    &sets,
                )
                .unwrap();
                for (set, (ca, cb)) in sets.iter().enumerate() {
                    let left = functions(la, center_a, &exponents_a, ca);
                    let right = functions(lb, center_b, &exponents_b, cb);
                    for (ia, l) in left.iter().enumerate() {
                        for (ib, r) in right.iter().enumerate() {
                            let reference = overlap_cgto(l, r).unwrap();
                            assert_eq!(
                                reference.to_bits(),
                                blocks[set][ia][ib].to_bits(),
                                "set {set} l={la} l'={lb} [{ia}][{ib}]"
                            );
                            compared += 1;
                        }
                    }
                }
                let shell_a = ShellFunctions {
                    angular_momentum: la,
                    center: center_a,
                    exponents: &exponents_a,
                    coefficients: sets_a[0],
                };
                let shell_b = ShellFunctions {
                    angular_momentum: lb,
                    center: center_b,
                    exponents: &exponents_b,
                    coefficients: sets_b[0],
                };
                let (value, gradient) = overlap_grad_blocks_shells(&shell_a, &shell_b).unwrap();
                let left = functions(la, center_a, &exponents_a, sets_a[0]);
                let right = functions(lb, center_b, &exponents_b, sets_b[0]);
                for (ia, l) in left.iter().enumerate() {
                    for (ib, r) in right.iter().enumerate() {
                        let reference = overlap_grad_cgto(l, r).unwrap();
                        assert_eq!(reference.overlap.to_bits(), value[ia][ib].to_bits());
                        for axis in 0..3 {
                            assert_eq!(
                                reference.d_center_a[axis].to_bits(),
                                gradient[axis][ia][ib].to_bits(),
                                "gradient axis {axis} l={la} l'={lb} [{ia}][{ib}]"
                            );
                        }
                        compared += 4;
                    }
                }
                let powers: [[usize; 3]; 10] = [
                    [0, 0, 0],
                    [1, 0, 0],
                    [0, 1, 0],
                    [0, 0, 1],
                    [2, 0, 0],
                    [1, 1, 0],
                    [0, 2, 0],
                    [1, 0, 1],
                    [0, 1, 1],
                    [0, 0, 2],
                ];
                let origin = [0.05, 0.0, -0.1];
                let batches =
                    moment_grad_blocks_shells(&shell_a, &shell_b, origin, &powers).unwrap();
                for (ia, l) in left.iter().enumerate() {
                    for (ib, r) in right.iter().enumerate() {
                        let reference = moment_grad_cgto_multi(l, r, origin, &powers).unwrap();
                        let batch = &batches[ia * right.len() + ib];
                        for k in 0..powers.len() {
                            assert_eq!(reference.moment[k].to_bits(), batch.moment[k].to_bits());
                            for axis in 0..3 {
                                for (name, want, got) in [
                                    (
                                        "a",
                                        reference.d_center_a[k][axis],
                                        batch.d_center_a[k][axis],
                                    ),
                                    (
                                        "b",
                                        reference.d_center_b[k][axis],
                                        batch.d_center_b[k][axis],
                                    ),
                                    ("o", reference.d_origin[k][axis], batch.d_origin[k][axis]),
                                ] {
                                    assert_eq!(
                                        want.to_bits(),
                                        got.to_bits(),
                                        "moment grad {name} power {k} axis {axis} l={la} l'={lb}"
                                    );
                                }
                            }
                            compared += 10;
                        }
                    }
                }
            }
        }
        assert!(compared > 2000, "compared {compared}");
    }

    /// The fused overlap value+gradient+response kernel against the separate
    /// kernels, `to_bits`, every entry: `l = 0..=3` on both sides, base plus
    /// two full response sets (the short-coefficient set the value kernel
    /// falls back on is not a fused input).
    #[test]
    fn the_fused_overlap_grad_sets_kernel_matches_the_separate_kernels_bit_for_bit() {
        let exponents_a = [0.8, 1.7, 0.35];
        let exponents_b = [0.6, 2.1];
        let sets_a: [&[f64]; 3] = [&[0.7, 0.3, -0.15], &[-0.02, 0.11, 0.4], &[0.5, -0.25, 0.1]];
        let sets_b: [&[f64]; 2] = [&[1.1, -0.2], &[0.03, 0.9]];
        let center_a = [0.1, -0.2, 0.3];
        let center_b = [0.9, 0.4, -0.5];
        let mut compared = 0usize;
        for la in 0..=3 {
            for lb in 0..=3 {
                let sets: Vec<(&[f64], &[f64])> = sets_a
                    .iter()
                    .flat_map(|ca| sets_b.iter().map(move |cb| (*ca, *cb)))
                    .collect();
                let shell_a = ShellFunctions {
                    angular_momentum: la,
                    center: center_a,
                    exponents: &exponents_a,
                    coefficients: sets_a[0],
                };
                let shell_b = ShellFunctions {
                    angular_momentum: lb,
                    center: center_b,
                    exponents: &exponents_b,
                    coefficients: sets_b[0],
                };
                let (value, gradient, extra) =
                    overlap_grad_blocks_shells_sets(&shell_a, &shell_b, &sets[1..]).unwrap();
                let expected_values = overlap_blocks_shells_sets(
                    (la, center_a, &exponents_a),
                    (lb, center_b, &exponents_b),
                    &sets,
                )
                .unwrap();
                let (expected_value, expected_gradient) =
                    overlap_grad_blocks_shells(&shell_a, &shell_b).unwrap();
                let check = |what: &str, want: f64, got: f64| {
                    assert_eq!(
                        want.to_bits(),
                        got.to_bits(),
                        "{what} l={la} l'={lb}: {want:.16e} vs {got:.16e}"
                    );
                };
                for (ia, row) in value.iter().enumerate() {
                    for (ib, got) in row.iter().enumerate() {
                        check("value", expected_value[ia][ib], *got);
                        compared += 1;
                        for axis in 0..3 {
                            check(
                                &format!("gradient[{axis}]"),
                                expected_gradient[axis][ia][ib],
                                gradient[axis][ia][ib],
                            );
                            compared += 1;
                        }
                    }
                }
                for (set, block) in extra.iter().enumerate() {
                    for (ia, row) in block.iter().enumerate() {
                        for (ib, got) in row.iter().enumerate() {
                            check(
                                &format!("response set {}", set + 1),
                                expected_values[set + 1][ia][ib],
                                *got,
                            );
                            compared += 1;
                        }
                    }
                }
            }
        }
        assert!(compared > 2000, "compared {compared}");
    }

    /// The tabulated moment kernel is the per-function one, bit for bit:
    /// `moment_cgto_multi_sets` for every set and `moment_cgto_multi` for the
    /// base contraction, on l = 0..3 against l = 0..3, with the powers of the
    /// AES / H0 channels and the rank-3/4 powers of the molecular multipoles,
    /// about an origin off both centres.
    #[test]
    fn the_tabulated_moment_sets_kernel_is_the_per_function_integrals_bit_for_bit() {
        use crate::formula::diatomic::cartesian_angular_tuples;
        let exponents_a = [0.8, 1.7, 0.35];
        let exponents_b = [0.6, 2.1];
        let sets: [(&[f64], &[f64]); 3] = [
            (&[0.7, 0.3, -0.15], &[1.1, -0.2]),
            (&[-0.02, 0.11, 0.4], &[1.1, -0.2]),
            (&[0.7, 0.3, -0.15], &[0.03, 0.9]),
        ];
        let center_a = [0.1, -0.2, 0.3];
        let center_b = [0.9, 0.4, -0.5];
        let origin = [0.05, 0.7, -0.1];
        let powers: [[usize; 3]; 13] = [
            [0, 0, 0],
            [1, 0, 0],
            [0, 1, 0],
            [0, 0, 1],
            [2, 0, 0],
            [1, 1, 0],
            [0, 2, 0],
            [1, 0, 1],
            [0, 1, 1],
            [0, 0, 2],
            [3, 0, 0],
            [1, 1, 1],
            [0, 2, 2],
        ];
        let functions = |l: usize, center: [f64; 3], exponents: &[f64], coefficients: &[f64]| {
            cartesian_angular_tuples(l)
                .into_iter()
                .map(|angular| ContractedGaussian {
                    center,
                    primitives: exponents
                        .iter()
                        .zip(coefficients.iter())
                        .map(|(&exponent, &coefficient)| CartesianGaussianPrimitive {
                            exponent,
                            coefficient,
                            angular,
                        })
                        .collect(),
                })
                .collect::<Vec<_>>()
        };
        let mut compared = 0usize;
        for la in 0..=3 {
            for lb in 0..=3 {
                let tuples_a = cartesian_angular_tuples(la);
                let tuples_b = cartesian_angular_tuples(lb);
                let (count_a, count_b) = (tuples_a.len(), tuples_b.len());
                let table = moment_blocks_shells_sets(
                    (la, center_a, &exponents_a),
                    (lb, center_b, &exponents_b),
                    origin,
                    &powers,
                    &sets,
                )
                .unwrap();
                assert_eq!(table.len(), sets.len() * powers.len() * count_a * count_b);
                let at = |set: usize, power: usize, ia: usize, ib: usize| {
                    table[((set * powers.len() + power) * count_a + ia) * count_b + ib]
                };
                let mut reference = vec![0.0; sets.len() * powers.len()];
                for (ia, &tuple_a) in tuples_a.iter().enumerate() {
                    for (ib, &tuple_b) in tuples_b.iter().enumerate() {
                        moment_cgto_multi_sets(
                            center_a,
                            center_b,
                            &exponents_a,
                            &exponents_b,
                            tuple_a,
                            tuple_b,
                            &sets,
                            origin,
                            &powers,
                            &mut reference,
                        )
                        .unwrap();
                        for set in 0..sets.len() {
                            for power in 0..powers.len() {
                                assert_eq!(
                                    reference[set * powers.len() + power].to_bits(),
                                    at(set, power, ia, ib).to_bits(),
                                    "set {set} power {power} l={la} l'={lb} [{ia}][{ib}]"
                                );
                                compared += 1;
                            }
                        }
                    }
                }
                let left = functions(la, center_a, &exponents_a, sets[0].0);
                let right = functions(lb, center_b, &exponents_b, sets[0].1);
                let mut single = vec![0.0; powers.len()];
                for (ia, l) in left.iter().enumerate() {
                    for (ib, r) in right.iter().enumerate() {
                        moment_cgto_multi(l, r, origin, &powers, &mut single).unwrap();
                        for (power, value) in single.iter().enumerate() {
                            assert_eq!(
                                value.to_bits(),
                                at(0, power, ia, ib).to_bits(),
                                "moment_cgto_multi power {power} l={la} l'={lb} [{ia}][{ib}]"
                            );
                            compared += 1;
                        }
                    }
                }
            }
        }
        assert!(compared > 10_000, "compared {compared}");
        assert!(
            moment_blocks_shells_sets(
                (1, center_a, &exponents_a),
                (1, center_b, &exponents_b),
                origin,
                &powers,
                &[(&[0.5, 0.25], &[1.0, 1.0])],
            )
            .is_err(),
            "a short coefficient set is refused, as the per-function route refuses it"
        );
    }

    #[test]
    fn the_shell_pair_kernels_are_the_per_function_integrals_bit_for_bit() {
        use crate::jet::Jet;
        type J = Jet<3, 3, 20>;
        let exponents_a = [0.8, 1.7, 0.35];
        let exponents_b = [0.6, 2.1];
        let coefficients_a = [0.7, 0.3, -0.15];
        let coefficients_b = [1.1, -0.2];
        let center_a = [0.1, -0.2, 0.3];
        let center_b = [0.9, 0.4, -0.5];
        let origin = [0.05, 0.0, -0.1];
        let compared = assert_shell_kernels_bit_identical(
            "f64",
            center_a,
            center_b,
            origin,
            &exponents_a,
            &coefficients_a,
            &exponents_b,
            &coefficients_b,
            |value: &f64| vec![value.to_bits()],
        );
        // (1 + 3 + 6)² Cartesian pairs, one overlap and ten moments each.
        assert_eq!(compared, 100 * 11, "f64 entry count");

        // The Jet: centre A seeded along all three variables, centre B along
        // two, the coefficients of A along the third, the exponents constant
        // — so constant-by-seeded and seeded-by-seeded products both occur.
        let seed = |value: f64, tangent: [f64; 3]| J::seeded(value, &tangent);
        let jet_center_a = [
            seed(center_a[0], [1.0, 0.0, 0.0]),
            seed(center_a[1], [0.0, 1.0, 0.0]),
            seed(center_a[2], [0.3, 0.0, 1.0]),
        ];
        let jet_center_b = [
            seed(center_b[0], [0.0, -1.0, 0.0]),
            seed(center_b[1], [0.5, 0.0, 0.0]),
            J::constant(center_b[2]),
        ];
        let jet_origin = [
            seed(origin[0], [0.0, 0.2, 0.0]),
            J::constant(origin[1]),
            J::constant(origin[2]),
        ];
        let constant = |values: &[f64]| values.iter().map(|&v| J::constant(v)).collect::<Vec<J>>();
        let jet_coefficients_a: Vec<J> = coefficients_a
            .iter()
            .map(|&c| seed(c, [0.0, 0.0, 0.25 * c]))
            .collect();
        let jet_compared = assert_shell_kernels_bit_identical(
            "Jet<3,3,20>",
            jet_center_a,
            jet_center_b,
            jet_origin,
            &constant(&exponents_a),
            &jet_coefficients_a,
            &constant(&exponents_b),
            &constant(&coefficients_b),
            |value: &J| {
                value
                    .taylor_coefficients()
                    .iter()
                    .map(|c| c.to_bits())
                    .collect()
            },
        );
        assert_eq!(jet_compared, compared, "Jet entry count");
    }

    /// The batched gradient kernel must be BIT-identical to per-power
    /// `moment_grad_cgto` (it carries the AES/H0 geometric derivative sweeps).
    #[test]
    fn moment_grad_cgto_multi_matches_per_power_calls() {
        let powers: [[usize; 3]; 10] = [
            [0, 0, 0],
            [1, 0, 0],
            [0, 1, 0],
            [0, 0, 1],
            [2, 0, 0],
            [1, 1, 0],
            [0, 2, 0],
            [1, 0, 1],
            [0, 1, 1],
            [0, 0, 2],
        ];
        let origin = [0.05, -0.1, 0.2];
        let a = ContractedGaussian {
            center: [0.1, -0.2, 0.3],
            primitives: vec![
                CartesianGaussianPrimitive {
                    exponent: 0.8,
                    coefficient: 0.7,
                    angular: [1, 0, 1],
                },
                CartesianGaussianPrimitive {
                    exponent: 1.9,
                    coefficient: -0.3,
                    angular: [1, 0, 1],
                },
            ],
        };
        let b = ContractedGaussian {
            center: [0.9, 0.4, -0.5],
            primitives: vec![
                CartesianGaussianPrimitive {
                    exponent: 0.6,
                    coefficient: 1.1,
                    angular: [0, 2, 0],
                },
                CartesianGaussianPrimitive {
                    exponent: 2.4,
                    coefficient: 0.45,
                    angular: [0, 2, 0],
                },
            ],
        };
        let batch = moment_grad_cgto_multi(&a, &b, origin, &powers).unwrap();
        for (index, &power) in powers.iter().enumerate() {
            let reference = moment_grad_cgto(&a, &b, origin, power).unwrap();
            assert!(reference.moment.to_bits() == batch.moment[index].to_bits());
            for axis in 0..3 {
                assert!(
                    reference.d_center_a[axis].to_bits() == batch.d_center_a[index][axis].to_bits(),
                    "d_center_a[{index}][{axis}] {} != {}",
                    batch.d_center_a[index][axis],
                    reference.d_center_a[axis]
                );
                assert!(
                    reference.d_center_b[axis].to_bits() == batch.d_center_b[index][axis].to_bits(),
                    "d_center_b[{index}][{axis}] {} != {}",
                    batch.d_center_b[index][axis],
                    reference.d_center_b[axis]
                );
                assert!(
                    reference.d_origin[axis].to_bits() == batch.d_origin[index][axis].to_bits(),
                    "d_origin[{index}][{axis}] {} != {}",
                    batch.d_origin[index][axis],
                    reference.d_origin[axis]
                );
            }
        }
    }

    #[test]
    fn moment_cgto_zero_power_matches_overlap() {
        let a = ContractedGaussian {
            center: [0.1, -0.2, 0.0],
            primitives: vec![s_primitive(0.8, 0.7), s_primitive(1.2, 0.3)],
        };
        let b = ContractedGaussian {
            center: [0.9, 0.1, -0.4],
            primitives: vec![s_primitive(0.6, 1.1)],
        };
        let overlap = overlap_cgto(&a, &b).unwrap();
        let moment = moment_cgto(&a, &b, [0.0; 3], [0, 0, 0]).unwrap();
        assert!((overlap - moment).abs() < 1.0e-12);
    }

    #[test]
    fn s_overlap_gradient_matches_finite_difference() {
        let a = ContractedGaussian {
            center: [0.0, 0.0, 0.0],
            primitives: vec![s_primitive(0.8, 1.0)],
        };
        let mut b = ContractedGaussian {
            center: [1.4, 0.2, -0.1],
            primitives: vec![s_primitive(0.6, 1.0)],
        };
        let gradient = overlap_grad_cgto(&a, &b).unwrap();
        let h = 1.0e-6;
        b.center[0] += h;
        let plus = overlap_cgto(&a, &b).unwrap();
        b.center[0] -= 2.0 * h;
        let minus = overlap_cgto(&a, &b).unwrap();
        let fd_b = (plus - minus) / (2.0 * h);
        assert!((fd_b - gradient.d_center_b[0]).abs() < 1.0e-7);
    }

    #[test]
    fn p_s_overlap_gradient_matches_finite_difference() {
        let mut a = ContractedGaussian {
            center: [0.1, 0.0, 0.0],
            primitives: vec![CartesianGaussianPrimitive {
                exponent: 0.9,
                coefficient: 1.0,
                angular: [1, 0, 0],
            }],
        };
        let b = ContractedGaussian {
            center: [1.0, 0.0, 0.0],
            primitives: vec![s_primitive(0.7, 1.0)],
        };
        let gradient = overlap_grad_cgto(&a, &b).unwrap();
        let h = 1.0e-6;
        a.center[0] += h;
        let plus = overlap_cgto(&a, &b).unwrap();
        a.center[0] -= 2.0 * h;
        let minus = overlap_cgto(&a, &b).unwrap();
        let fd_a = (plus - minus) / (2.0 * h);
        assert!((fd_a - gradient.d_center_a[0]).abs() < 1.0e-7);
    }

    #[test]
    fn f_g_overlap_gradient_matches_finite_difference_and_reports_values() {
        let mut a = ContractedGaussian {
            center: [0.2, -0.1, 0.05],
            primitives: vec![
                CartesianGaussianPrimitive {
                    exponent: 0.75,
                    coefficient: 0.8,
                    angular: [3, 0, 0],
                },
                CartesianGaussianPrimitive {
                    exponent: 1.10,
                    coefficient: -0.2,
                    angular: [2, 1, 0],
                },
            ],
        };
        let b = ContractedGaussian {
            center: [1.1, 0.3, -0.2],
            primitives: vec![
                CartesianGaussianPrimitive {
                    exponent: 0.55,
                    coefficient: 1.1,
                    angular: [2, 1, 1],
                },
                CartesianGaussianPrimitive {
                    exponent: 0.95,
                    coefficient: 0.3,
                    angular: [0, 4, 0],
                },
            ],
        };
        let gradient = overlap_grad_cgto(&a, &b).unwrap();
        let h = 1.0e-6;
        a.center[0] += h;
        let plus = overlap_cgto(&a, &b).unwrap();
        a.center[0] -= 2.0 * h;
        let minus = overlap_cgto(&a, &b).unwrap();
        let finite_difference = (plus - minus) / (2.0 * h);
        println!(
            "fg_overlap_test overlap={:.12} grad_a_x={:.12} fd_a_x={:.12}",
            gradient.overlap, gradient.d_center_a[0], finite_difference
        );
        assert!((finite_difference - gradient.d_center_a[0]).abs() < 1.0e-7);
    }

    #[test]
    fn moment_gradient_matches_finite_difference() {
        let mut a = ContractedGaussian {
            center: [0.2, -0.1, 0.05],
            primitives: vec![CartesianGaussianPrimitive {
                exponent: 0.75,
                coefficient: 0.8,
                angular: [1, 0, 1],
            }],
        };
        let b = ContractedGaussian {
            center: [1.1, 0.3, -0.2],
            primitives: vec![CartesianGaussianPrimitive {
                exponent: 0.55,
                coefficient: 1.1,
                angular: [0, 2, 0],
            }],
        };
        let origin = [0.4, -0.2, 0.1];
        let power = [1, 1, 0];
        let gradient = moment_grad_cgto(&a, &b, origin, power).unwrap();
        let h = 1.0e-6;
        a.center[0] += h;
        let plus = moment_cgto(&a, &b, origin, power).unwrap();
        a.center[0] -= 2.0 * h;
        let minus = moment_cgto(&a, &b, origin, power).unwrap();
        let finite_difference = (plus - minus) / (2.0 * h);
        assert!((finite_difference - gradient.d_center_a[0]).abs() < 1.0e-7);
    }
}

/// the generic overlap value path bit-identity references (design §1.2 / §1.6(b)): the pre-the generic overlap value path `f64`
/// bodies of every value function genericized in this file, retained here
/// **verbatim**.
///
/// Nothing here is production code — each function is the exact text its
/// generic sibling replaced, so `assert_eq!(a.to_bits(), b.to_bits())` on a
/// fixed grid proves the genericization changed no floating-point operation.
/// The gate itself lives in [`crate::jet`]`::overlap_slice`. Delete in retiring the legacy dual numbers.
#[cfg(test)]
pub(crate) mod legacy {
    use super::{CartesianGaussianPrimitive, ContractedGaussian, GxtbError, Result};

    pub(crate) fn cartesian_primitive_normalization(exponent: f64, angular: [usize; 3]) -> f64 {
        let lsum = angular.iter().sum::<usize>() as i32;
        let denominator = angular
            .iter()
            .map(|&l| odd_double_factorial(2 * l as i32 - 1))
            .product::<f64>();
        (2.0 * exponent / std::f64::consts::PI).powf(0.75)
            * ((4.0 * exponent).powi(lsum) / denominator).sqrt()
    }

    pub(crate) fn primitive_overlap_raw(
        exponent_a: f64,
        angular_a: [usize; 3],
        center_a: [f64; 3],
        exponent_b: f64,
        angular_b: [usize; 3],
        center_b: [f64; 3],
    ) -> f64 {
        let mut value = 1.0;
        for axis in 0..3 {
            value *= overlap_1d(
                angular_a[axis],
                angular_b[axis],
                exponent_a,
                exponent_b,
                center_a[axis],
                center_b[axis],
            );
        }
        value
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn primitive_moment_raw(
        exponent_a: f64,
        angular_a: [usize; 3],
        center_a: [f64; 3],
        exponent_b: f64,
        angular_b: [usize; 3],
        center_b: [f64; 3],
        moment_origin: [f64; 3],
        moment_power: [usize; 3],
    ) -> f64 {
        let mut value = 1.0;
        for axis in 0..3 {
            value *= moment_1d(
                angular_a[axis],
                angular_b[axis],
                moment_power[axis],
                exponent_a,
                exponent_b,
                center_a[axis],
                center_b[axis],
                moment_origin[axis],
            );
        }
        value
    }

    pub(crate) fn overlap_1d(
        i: usize,
        j: usize,
        exponent_a: f64,
        exponent_b: f64,
        center_a: f64,
        center_b: f64,
    ) -> f64 {
        let p = exponent_a + exponent_b;
        let product_center = (exponent_a * center_a + exponent_b * center_b) / p;
        let mu = exponent_a * exponent_b / p;
        let shift_a = product_center - center_a;
        let shift_b = product_center - center_b;
        let mut sum = 0.0;
        for m in 0..=i {
            for n in 0..=j {
                let power = m + n;
                sum += binomial(i, m)
                    * binomial(j, n)
                    * shift_a.powi((i - m) as i32)
                    * shift_b.powi((j - n) as i32)
                    * gaussian_moment(power, p);
            }
        }
        (-mu * (center_a - center_b).powi(2)).exp() * sum
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn moment_1d(
        i: usize,
        j: usize,
        q: usize,
        exponent_a: f64,
        exponent_b: f64,
        center_a: f64,
        center_b: f64,
        moment_origin: f64,
    ) -> f64 {
        let p = exponent_a + exponent_b;
        let product_center = (exponent_a * center_a + exponent_b * center_b) / p;
        let mu = exponent_a * exponent_b / p;
        let shift_a = product_center - center_a;
        let shift_b = product_center - center_b;
        let shift_q = product_center - moment_origin;
        let mut sum = 0.0;
        for m in 0..=i {
            for n in 0..=j {
                for t in 0..=q {
                    let power = m + n + t;
                    sum += binomial(i, m)
                        * binomial(j, n)
                        * binomial(q, t)
                        * shift_a.powi((i - m) as i32)
                        * shift_b.powi((j - n) as i32)
                        * shift_q.powi((q - t) as i32)
                        * gaussian_moment(power, p);
                }
            }
        }
        (-mu * (center_a - center_b).powi(2)).exp() * sum
    }

    pub(crate) fn gaussian_moment(power: usize, exponent: f64) -> f64 {
        if power % 2 == 1 {
            return 0.0;
        }
        let n = power / 2;
        odd_double_factorial(2 * n as i32 - 1) * std::f64::consts::PI.sqrt()
            / (2.0_f64.powi(n as i32) * exponent.powf(n as f64 + 0.5))
    }

    fn binomial(n: usize, k: usize) -> f64 {
        if k > n {
            return 0.0;
        }
        let k = k.min(n - k);
        let mut value = 1.0;
        for i in 0..k {
            value *= (n - i) as f64 / (i + 1) as f64;
        }
        value
    }

    fn odd_double_factorial(n: i32) -> f64 {
        if n <= 0 {
            return 1.0;
        }
        let mut value = 1.0;
        let mut current = n;
        while current > 1 {
            value *= current as f64;
            current -= 2;
        }
        value
    }

    fn validate_primitive(primitive: CartesianGaussianPrimitive) -> Result<()> {
        if primitive.exponent <= 0.0 || !primitive.exponent.is_finite() {
            return Err(GxtbError::InvalidInput(format!(
                "Gaussian exponent must be positive and finite, got {}",
                primitive.exponent
            )));
        }
        Ok(())
    }

    pub(crate) fn primitive_overlap(
        primitive_a: CartesianGaussianPrimitive,
        center_a: [f64; 3],
        primitive_b: CartesianGaussianPrimitive,
        center_b: [f64; 3],
    ) -> Result<f64> {
        validate_primitive(primitive_a)?;
        validate_primitive(primitive_b)?;
        let norm_a = cartesian_primitive_normalization(primitive_a.exponent, primitive_a.angular);
        let norm_b = cartesian_primitive_normalization(primitive_b.exponent, primitive_b.angular);
        Ok(primitive_a.coefficient
            * primitive_b.coefficient
            * norm_a
            * norm_b
            * primitive_overlap_raw(
                primitive_a.exponent,
                primitive_a.angular,
                center_a,
                primitive_b.exponent,
                primitive_b.angular,
                center_b,
            ))
    }

    pub(crate) fn primitive_moment(
        primitive_a: CartesianGaussianPrimitive,
        center_a: [f64; 3],
        primitive_b: CartesianGaussianPrimitive,
        center_b: [f64; 3],
        moment_origin: [f64; 3],
        moment_power: [usize; 3],
    ) -> Result<f64> {
        validate_primitive(primitive_a)?;
        validate_primitive(primitive_b)?;
        let norm_a = cartesian_primitive_normalization(primitive_a.exponent, primitive_a.angular);
        let norm_b = cartesian_primitive_normalization(primitive_b.exponent, primitive_b.angular);
        Ok(primitive_a.coefficient
            * primitive_b.coefficient
            * norm_a
            * norm_b
            * primitive_moment_raw(
                primitive_a.exponent,
                primitive_a.angular,
                center_a,
                primitive_b.exponent,
                primitive_b.angular,
                center_b,
                moment_origin,
                moment_power,
            ))
    }

    pub(crate) fn overlap_cgto(a: &ContractedGaussian, b: &ContractedGaussian) -> Result<f64> {
        let mut overlap = 0.0;
        for &primitive_a in &a.primitives {
            for &primitive_b in &b.primitives {
                overlap += primitive_overlap(primitive_a, a.center, primitive_b, b.center)?;
            }
        }
        Ok(overlap)
    }

    pub(crate) fn moment_cgto(
        a: &ContractedGaussian,
        b: &ContractedGaussian,
        moment_origin: [f64; 3],
        moment_power: [usize; 3],
    ) -> Result<f64> {
        let mut moment = 0.0;
        for &primitive_a in &a.primitives {
            for &primitive_b in &b.primitives {
                moment += primitive_moment(
                    primitive_a,
                    a.center,
                    primitive_b,
                    b.center,
                    moment_origin,
                    moment_power,
                )?;
            }
        }
        Ok(moment)
    }
}
