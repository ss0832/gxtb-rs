// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Per-term energy-Hessian assembly (Phase 6): the reusable chain-rule
//! contraction that turns geometry-dependent descriptor derivatives into a
//! Cartesian Hessian block.
//!
//! Every non-overlap g-xTB energy term is a function of a handful of
//! geometry-dependent descriptors — the internuclear distance `r` (pair-local
//! derivatives), the Mulliken charges `q` (dense, via the overlap Hessian) and
//! the coordination numbers `CN` (short-ranged). Given the term's derivatives
//! with respect to those descriptors (`∂E/∂v`, `∂²E/∂v²`) and each descriptor's
//! geometry derivatives (`dv/dR`, `d²v/dR²`), the Cartesian Hessian is the
//! standard multivariate chain rule below. This module is that assembler; the
//! per-term wrappers supply the descriptor derivatives (`r` via
//! [`crate::hessian::analytic::pair_hessian_block`], `q` via the frozen-density
//! Mulliken second derivatives, `CN` via the coordination-number Hessian).

use crate::error::{GxtbError, Result};
use crate::matrix::Matrix;

/// Chain-rule Hessian of a scalar `E(v_1(R), …, v_n(R))` accumulated into
/// `hessian` (`3N x 3N`):
/// `H_ab += Σ_k g_k · (d²v_k/dR_a dR_b) + Σ_{k,l} h_kl · (dv_k/dR_a)(dv_l/dR_b)`,
/// with `g = ∂E/∂v` (length `n`), `h = ∂²E/∂v²` (`n×n`, symmetric), and each
/// descriptor's geometry derivatives `variable_first[k]` (length `3N`) and
/// `variable_second[k]` (`3N×3N`).
///
/// Applied per pair with a small `n` (e.g. repulsion/D4:
/// `v = (r, q_i, q_j, CN_i, CN_j)`) and accumulated, this assembles the full
/// frozen-density term Hessian — the `g·d²v` diagonal-in-variable part and the
/// `h·dv⊗dv` cross part (including the `r–q`, `r–CN`, `q–CN` mixed blocks that a
/// naive sum of single-variable responses would drop).
///
/// Streaming note: for large systems the `variable_second` matrices are the
/// memory hot spot. The frozen-density assembler does not materialize the
/// charge ones: its terms route the `g·d²q` part through `SiteCurvature` and
/// resolve every term's charge coefficients with one overlap-Hessian
/// contraction (`crate::hessian::overlap::ChargeCurvature`).
pub fn add_scalar_chain_rule_hessian(
    hessian: &mut Matrix,
    value_gradient: &[f64],
    value_hessian: &Matrix,
    variable_first: &[Vec<f64>],
    variable_second: &[Matrix],
) -> Result<()> {
    let n = value_gradient.len();
    let ndof = hessian.nrows();
    if hessian.ncols() != ndof {
        return Err(GxtbError::DimensionMismatch {
            context: "chain-rule Hessian matrix".to_string(),
            expected: format!("{ndof}x{ndof}"),
            actual: format!("{}x{}", hessian.nrows(), hessian.ncols()),
        });
    }
    if value_hessian.nrows() != n || value_hessian.ncols() != n {
        return Err(GxtbError::DimensionMismatch {
            context: "chain-rule value Hessian".to_string(),
            expected: format!("{n}x{n}"),
            actual: format!("{}x{}", value_hessian.nrows(), value_hessian.ncols()),
        });
    }
    if variable_first.len() != n || variable_second.len() != n {
        return Err(GxtbError::DimensionMismatch {
            context: "chain-rule variable derivative count".to_string(),
            expected: format!("{n} variables"),
            actual: format!(
                "{} first / {} second",
                variable_first.len(),
                variable_second.len()
            ),
        });
    }

    // Σ_k g_k · d²v_k/dR_a dR_b.
    for (k, second) in variable_second.iter().enumerate() {
        add_chain_rule_second(hessian, value_gradient[k], second, k)?;
    }
    // Σ_{k,l} h_kl · (dv_k/dR_a)(dv_l/dR_b).
    add_chain_rule_first_parts(hessian, value_hessian, variable_first)
}

/// One descriptor's `g · d²v/dR_a dR_b` term of [`add_scalar_chain_rule_hessian`]
/// (nothing for `g == 0`); `variable` labels the error.
pub(crate) fn add_chain_rule_second(
    hessian: &mut Matrix,
    g: f64,
    second: &Matrix,
    variable: usize,
) -> Result<()> {
    let ndof = hessian.nrows();
    if second.nrows() != ndof || second.ncols() != ndof {
        return Err(GxtbError::DimensionMismatch {
            context: format!("chain-rule variable {variable} second derivative"),
            expected: format!("{ndof}x{ndof}"),
            actual: format!("{}x{}", second.nrows(), second.ncols()),
        });
    }
    if g == 0.0 {
        return Ok(());
    }
    for a in 0..ndof {
        for b in 0..ndof {
            hessian[(a, b)] += g * second[(a, b)];
        }
    }
    Ok(())
}

/// The `Σ_{k,l} h_kl · (dv_k/dR_a)(dv_l/dR_b)` part of
/// [`add_scalar_chain_rule_hessian`].
pub(crate) fn add_chain_rule_first_parts<F: AsRef<[f64]>>(
    hessian: &mut Matrix,
    value_hessian: &Matrix,
    variable_first: &[F],
) -> Result<()> {
    let ndof = hessian.nrows();
    for (k, fk) in variable_first.iter().enumerate() {
        let fk = fk.as_ref();
        if fk.len() != ndof {
            return Err(GxtbError::DimensionMismatch {
                context: format!("chain-rule variable {k} first derivative"),
                expected: format!("{ndof} coordinates"),
                actual: format!("{} coordinates", fk.len()),
            });
        }
        for (l, fl) in variable_first.iter().enumerate() {
            let fl = fl.as_ref();
            let h = value_hessian[(k, l)];
            if h == 0.0 {
                continue;
            }
            for a in 0..ndof {
                let ha = h * fk[a];
                if ha == 0.0 {
                    continue;
                }
                for b in 0..ndof {
                    hessian[(a, b)] += ha * fl[b];
                }
            }
        }
    }
    Ok(())
}

/// Where a chain rule puts the `Σ_site v_site · ∂²x_site/∂R_a∂R_b` piece of a
/// per-site descriptor family `x` — the frozen-density Mulliken charges (shell
/// or atomic) and shell magnetizations, whose second derivatives are
/// overlap-Hessian contractions.
pub(crate) enum SiteCurvature<'a> {
    /// The per-site second derivatives, materialized (`3N×3N` each): the
    /// piece is added to the Hessian in place.
    Dense(&'a [Matrix]),
    /// Only the coefficients `v_site` accumulate here; the caller resolves
    /// the sum afterwards, for every term at once
    /// ([`crate::hessian::overlap::ChargeCurvature`]: one overlap-Hessian
    /// contraction instead of one per site).
    Deferred(&'a mut [f64]),
}

impl SiteCurvature<'_> {
    /// Number of sites.
    pub(crate) fn sites(&self) -> usize {
        match self {
            Self::Dense(second) => second.len(),
            Self::Deferred(coefficients) => coefficients.len(),
        }
    }

    /// `hessian += coefficient · ∂²x_site/∂R²` (dense; nothing for a zero
    /// coefficient) or `v_site += coefficient` (deferred).
    pub(crate) fn add(
        &mut self,
        hessian: &mut Matrix,
        site: usize,
        coefficient: f64,
    ) -> Result<()> {
        match self {
            Self::Dense(second) => add_chain_rule_second(hessian, coefficient, &second[site], site),
            Self::Deferred(coefficients) => {
                coefficients[site] += coefficient;
                Ok(())
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::add_scalar_chain_rule_hessian;
    use crate::matrix::Matrix;

    #[test]
    fn scalar_chain_rule_hessian_matches_finite_difference() {
        // E = α v0² + β v0 v1 + γ v1³ with v0,v1 QUADRATIC in R (non-trivial
        // d²v/dR²). Assemble the analytic Hessian from the exact per-variable
        // first/second derivatives and compare to a 4-corner FD of E(v(R)). This
        // exercises both the g·d²v part and the h·dv⊗dv cross part (incl. the
        // off-diagonal v0–v1 kernel).
        let ndof = 3usize;
        let (alpha, beta, gamma) = (0.7f64, -0.4, 0.25);
        // v_k(R) = a_k + Σ p_k[c] R_c + ½ Σ Q_k[c][c'] R_c R_c'.
        let a = [0.5f64, -0.3];
        let p = [[0.3f64, -0.1, 0.2], [0.05, 0.25, -0.15]];
        let q_mats = [
            [
                [0.2f64, 0.05, -0.03],
                [0.05, -0.1, 0.02],
                [-0.03, 0.02, 0.15],
            ],
            [
                [-0.05f64, 0.01, 0.0],
                [0.01, 0.08, -0.04],
                [0.0, -0.04, 0.03],
            ],
        ];

        let v_at = |r: [f64; 3]| -> [f64; 2] {
            let mut v = a;
            for (k, vk) in v.iter_mut().enumerate() {
                for c in 0..ndof {
                    *vk += p[k][c] * r[c];
                    for cp in 0..ndof {
                        *vk += 0.5 * q_mats[k][c][cp] * r[c] * r[cp];
                    }
                }
            }
            v
        };
        let energy = |r: [f64; 3]| -> f64 {
            let v = v_at(r);
            alpha * v[0] * v[0] + beta * v[0] * v[1] + gamma * v[1] * v[1] * v[1]
        };

        // At R=0: v = a; g = ∂E/∂v; h = ∂²E/∂v².
        let (v0, v1) = (a[0], a[1]);
        let grad = vec![
            2.0 * alpha * v0 + beta * v1,
            beta * v0 + 3.0 * gamma * v1 * v1,
        ];
        let hess = Matrix::from_vec(2, 2, vec![2.0 * alpha, beta, beta, 6.0 * gamma * v1]).unwrap();
        let first: Vec<Vec<f64>> = (0..2).map(|k| p[k].to_vec()).collect();
        let second: Vec<Matrix> = (0..2)
            .map(|k| {
                Matrix::from_vec(
                    3,
                    3,
                    q_mats[k]
                        .iter()
                        .flat_map(|row| row.iter().copied())
                        .collect(),
                )
                .unwrap()
            })
            .collect();

        let mut hessian = Matrix::zeros(ndof, ndof);
        add_scalar_chain_rule_hessian(&mut hessian, &grad, &hess, &first, &second).unwrap();

        let h = 1.0e-4;
        for a_idx in 0..ndof {
            for b_idx in 0..ndof {
                let corner = |sa: f64, sb: f64| {
                    let mut r = [0.0; 3];
                    r[a_idx] += sa * h;
                    r[b_idx] += sb * h;
                    energy(r)
                };
                let fd = (corner(1.0, 1.0) - corner(1.0, -1.0) - corner(-1.0, 1.0)
                    + corner(-1.0, -1.0))
                    / (4.0 * h * h);
                assert!(
                    (hessian[(a_idx, b_idx)] - fd).abs() < 1.0e-6,
                    "chain-rule H[{a_idx}][{b_idx}] = {} vs fd {fd}",
                    hessian[(a_idx, b_idx)]
                );
            }
        }
    }
}
