// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Order-by-order implicit-function solve of a `Jet`-valued linear system
//! (design §1.4(c) (the generic EEQ-BC value path)).
//!
//! # The problem
//! A parameter-dependent linear system `A(t) q(t) = b(t)` — the EEQ-BC
//! augmented KKT solve is the motivating one — defines `q(t)` implicitly. The
//! frozen-derivative engine wants every Taylor coefficient of `q` up to
//! `ORDER` in `D` directions, and it already has `A` and `b` as Jets (the
//! genericized assembly produced them).
//!
//! Differentiating a Jet-valued LU factorization would be both wasteful and
//! numerically uninformative. Instead, compare Taylor coefficients on both sides.
//! Because the Jet product is the plain truncated convolution (Taylor
//! normalization, **no binomial factors** — design §1.1, CONV-TAYLOR),
//!
//! ```text
//! (A q)_α = Σ_{β ≤ α} A_{α−β} q_β
//! ```
//!
//! and splitting off the `β = α` term gives the recursion this module
//! implements:
//!
//! ```text
//! A_0 q_α = b_α − Σ_{β ≤ α, β ≠ α} A_{α−β} q_β        (design §1.4(c))
//! ```
//!
//! The sum runs over `β ≤ α` COMPONENTWISE, which forces `|β| < |α|`, so
//! processing the multi-indices in graded order (the [`Jet`] coefficient
//! layout is already graded-lex) means every `q_β` on the right-hand side is
//! known by the time it is needed.
//!
//! # Why there are no binomial coefficients
//! This is the single most tempting place to introduce a wrong factor. In
//! DERIVATIVE normalization the Leibniz rule for `∂^α(Aq)` carries the
//! multinomial `α! / (β!(α−β)!)`; in TAYLOR normalization those factors are
//! exactly absorbed into the coefficients themselves. The `Jet` stores
//! `c_α = ∂^α f / α!`, so the convolution above is binomial-free. The stage
//! gate mutates this recursion to use binomial weights and checks that the
//! order-2+ comparisons then fail.
//!
//! # Cost and the value coefficients
//! One `lu_factor` of the VALUE matrix `A_0` (the same partial-pivot LU the
//! EEQ-BC analytic implicit differentiation uses), then one `lu_solve` per
//! non-zero multi-index — 69 back-solves for a `Jet4x4`. The value
//! coefficients are NOT recomputed: `q0` is the production solution, passed
//! in and copied verbatim, so the degree-0 coefficient of the answer is
//! bit-identical to what the production `solve_dense` returned and the strict
//! bit-parity snapshots cannot drift.
//!
//! # Reusing one factorization across several seeds (design §12 (CPCM-X performance))
//! `A_0` is the degree-0 coefficient of `A`, so it depends on the Jet's BASE
//! POINT and not on which direction was seeded. A caller that evaluates the
//! same problem once per seeded atom — `cpcmx::fixed_gradient` is the measured
//! one, at `nat` calls per gradient — therefore feeds this module `nat`
//! bit-identical matrices and pays `nat` `O(n³)` factorizations for one
//! answer. [`JetLinearSolve::factor`] returns that work as a
//! [`JetValueFactorization`] the caller can hold, and
//! [`JetLinearSolve::solve_with`] consumes it; [`JetLinearSolve::solve`] is
//! exactly the two in sequence, so a caller with nothing to share is
//! unaffected. The back-solves stay per call: the Taylor coefficients of `A`
//! and `b` above degree 0 are what the seed CHANGES, and they are the whole
//! right-hand side of the recursion.
//!
//! Reuse is the caller's assertion that the base point has not moved, and it
//! is deliberately NOT a content-addressed cache: hashing an `n × n` `f64`
//! matrix costs `O(n²)` and would have to answer, for itself, the bitwise
//! question this module refuses to guess at. What `solve_with` does check is
//! the DIMENSION, so a factorization from a differently sized problem is a
//! typed error rather than a wrong value without a message.

use super::Jet;
use crate::error::{GxtbError, Result};
use crate::formula::eeqbc::{lu_factor, lu_solve};

/// Pivot magnitude below which `A_0` is refused as singular — the same
/// threshold the EEQ-BC `solve_dense` / `lu_factor` use.
const SINGULAR_PIVOT: f64 = 1.0e-300;

/// A partial-pivot LU of the VALUE matrix `A_0` of a Jet-valued linear system,
/// held so that several seeds of the SAME base point can share it.
///
/// Produced by [`JetLinearSolve::factor`] and consumed by
/// [`JetLinearSolve::solve_with`]. See the [module
/// documentation](self#reusing-one-factorization-across-several-seeds-spec-12-p-13)
/// for when sharing one is legitimate.
#[derive(Clone)]
pub struct JetValueFactorization {
    /// The combined unit-lower / upper factors, in `lu_factor`'s packed form.
    lu: Vec<Vec<f64>>,
    /// The row permutation `lu_factor` pivoted with.
    piv: Vec<usize>,
}

impl JetValueFactorization {
    /// The dimension `n` of the factorized `A_0`.
    #[must_use]
    pub fn dimension(&self) -> usize {
        self.piv.len()
    }
}

/// Order-by-order solve of a Jet-valued linear system (design §1.4(c)).
///
/// A unit struct rather than a free function so the stage's entry point has a
/// name the gates and the design notes can refer to.
pub struct JetLinearSolve;

impl JetLinearSolve {
    /// Solve `A(t) q(t) = b(t)` for every Taylor coefficient of `q`, given the
    /// production value solution `q0` of `A_0 q0 = b_0`.
    ///
    /// `a` is a row-major `n × n` matrix of Jets, `b` an `n`-vector of Jets,
    /// `q0` the `n` value coefficients (they are copied into the result
    /// verbatim — see the [module documentation](self)).
    ///
    /// This is [`Self::factor`] followed by [`Self::solve_with`], in that
    /// order and with the same arithmetic; a caller that evaluates one base
    /// point under several seeds should call those two directly instead.
    ///
    /// # Errors
    /// - [`GxtbError::DimensionMismatch`] if `a` is not square `n × n` with
    ///   `n = b.len()`, or `q0.len() != n`;
    /// - [`GxtbError::InvalidInput`] if any Taylor coefficient of `a` or `b`,
    ///   or any entry of `q0`, is not finite;
    /// - [`GxtbError::InvalidInput`] if the VALUE matrix `A_0` has a pivot
    ///   smaller than `1e-300` in magnitude (singular).
    pub fn solve<const D: usize, const ORDER: usize, const N: usize>(
        a: &[Vec<Jet<D, ORDER, N>>],
        b: &[Jet<D, ORDER, N>],
        q0: &[f64],
    ) -> Result<Vec<Jet<D, ORDER, N>>> {
        let n = Self::validate(a, b, q0)?;
        if n == 0 {
            return Ok(Vec::new());
        }
        let factorization = Self::factor_validated(a)?;
        Self::solve_validated(&factorization, a, b, q0)
    }

    /// Factorize the VALUE matrix `A_0` of `a` once, for reuse across every
    /// seed of the same base point.
    ///
    /// # Errors
    /// - [`GxtbError::DimensionMismatch`] if `a` is not square;
    /// - [`GxtbError::InvalidInput`] if `A_0` has a pivot smaller than
    ///   `1e-300` in magnitude (singular).
    pub fn factor<const D: usize, const ORDER: usize, const N: usize>(
        a: &[Vec<Jet<D, ORDER, N>>],
    ) -> Result<JetValueFactorization> {
        Self::validate_square(a, a.len())?;
        Self::factor_validated(a)
    }

    /// [`Self::solve`] against a factorization the caller already holds.
    ///
    /// `a` is still needed in full: its coefficients above degree 0 are the
    /// convolution that builds each right-hand side, and they are exactly what
    /// differs between two seeds of one base point. Only the degree-0 block —
    /// the matrix that `factorization` factorizes — is shared, and supplying
    /// `factorization` ASSERTS that it is the same `A_0` this `a` carries.
    ///
    /// # Errors
    /// The dimension and finiteness errors of [`Self::solve`], plus
    /// [`GxtbError::DimensionMismatch`] if `factorization` was built at a
    /// different dimension from `b.len()`.
    pub fn solve_with<const D: usize, const ORDER: usize, const N: usize>(
        factorization: &JetValueFactorization,
        a: &[Vec<Jet<D, ORDER, N>>],
        b: &[Jet<D, ORDER, N>],
        q0: &[f64],
    ) -> Result<Vec<Jet<D, ORDER, N>>> {
        let n = Self::validate(a, b, q0)?;
        if factorization.dimension() != n {
            return Err(GxtbError::DimensionMismatch {
                context: "JetLinearSolve reused value factorization".to_string(),
                expected: format!("{n} rows"),
                actual: format!("{} rows", factorization.dimension()),
            });
        }
        if n == 0 {
            return Ok(Vec::new());
        }
        Self::solve_validated(factorization, a, b, q0)
    }

    /// Every row of `a` has `n` columns.
    fn validate_square<const D: usize, const ORDER: usize, const N: usize>(
        a: &[Vec<Jet<D, ORDER, N>>],
        n: usize,
    ) -> Result<()> {
        if let Some((row, bad)) = a.iter().enumerate().find(|(_, r)| r.len() != n) {
            return Err(GxtbError::DimensionMismatch {
                context: format!("JetLinearSolve matrix row {row}"),
                expected: format!("{n} columns"),
                actual: format!("{} columns", bad.len()),
            });
        }
        Ok(())
    }

    /// Shapes and finiteness of a complete system; returns `n`.
    fn validate<const D: usize, const ORDER: usize, const N: usize>(
        a: &[Vec<Jet<D, ORDER, N>>],
        b: &[Jet<D, ORDER, N>],
        q0: &[f64],
    ) -> Result<usize> {
        let n = b.len();
        if a.len() != n {
            return Err(GxtbError::DimensionMismatch {
                context: "JetLinearSolve".to_string(),
                expected: format!("{n} matrix rows"),
                actual: format!("{} matrix rows", a.len()),
            });
        }
        Self::validate_square(a, n)?;
        if q0.len() != n {
            return Err(GxtbError::DimensionMismatch {
                context: "JetLinearSolve value solution".to_string(),
                expected: format!("{n} entries"),
                actual: format!("{} entries", q0.len()),
            });
        }
        if n == 0 {
            return Ok(0);
        }
        if a.iter()
            .flat_map(|row| row.iter())
            .chain(b.iter())
            .any(|jet| jet.c.iter().any(|value| !value.is_finite()))
            || q0.iter().any(|value| !value.is_finite())
        {
            return Err(GxtbError::InvalidInput(
                "JetLinearSolve: the Jet system carries a non-finite Taylor coefficient"
                    .to_string(),
            ));
        }
        Ok(n)
    }

    /// The factorization proper, on an `a` whose shape is already checked.
    fn factor_validated<const D: usize, const ORDER: usize, const N: usize>(
        a: &[Vec<Jet<D, ORDER, N>>],
    ) -> Result<JetValueFactorization> {
        // design §12 (CPCM-X performance): this `O(n³)` step is the one a caller
        // that seeds `nat` directions at one base point used to pay `nat`
        // times over. The scope name is what prices it, and its CALL COUNT is
        // the load-immune evidence that the hoist happened.
        let _factor = crate::profiler::profile_scope("jet.linear.lu_factor");
        let a0: Vec<Vec<f64>> = a
            .iter()
            .map(|row| row.iter().map(|jet| jet.c[0]).collect())
            .collect();
        let (lu, piv) = lu_factor(a0).ok_or_else(|| {
            GxtbError::InvalidInput(format!(
                "JetLinearSolve: the value matrix A_0 is singular (pivot below \
                 {SINGULAR_PIVOT:e})"
            ))
        })?;
        Ok(JetValueFactorization { lu, piv })
    }

    /// The order-by-order recursion, on a system whose shape is already
    /// checked and against a factorization of its own `A_0`.
    fn solve_validated<const D: usize, const ORDER: usize, const N: usize>(
        factorization: &JetValueFactorization,
        a: &[Vec<Jet<D, ORDER, N>>],
        b: &[Jet<D, ORDER, N>],
        q0: &[f64],
    ) -> Result<Vec<Jet<D, ORDER, N>>> {
        let n = b.len();
        let (lu, piv) = (&factorization.lu, &factorization.piv);

        // Degree-0 coefficients are the production solution, verbatim.
        let mut q = vec![Jet::<D, ORDER, N>::constant(0.0); n];
        for (jet, value) in q.iter_mut().zip(q0.iter()) {
            jet.c[0] = *value;
        }

        // Graded-lex order: index 0 is α = 0, and every β ≤ α with β ≠ α has
        // |β| < |α|, hence a strictly smaller index — already solved.
        let mut accumulator = vec![0.0; n];
        let mut gamma = [0u8; D];
        // The order-by-order back-solves. This half IS genuinely per-seed:
        // the Taylor coefficients of `a` and `b` differ for every seeded atom,
        // so unlike the factorization above it cannot be shared.
        let _back = crate::profiler::profile_scope("jet.linear.back_solve");
        for ia in 1..N {
            let alpha = Jet::<D, ORDER, N>::MULTI_INDEX[ia];
            accumulator.iter_mut().for_each(|value| *value = 0.0);
            for (ib, beta) in Jet::<D, ORDER, N>::MULTI_INDEX.iter().enumerate() {
                if ib == ia {
                    continue;
                }
                // gamma = alpha − beta, skipping every beta that is not
                // componentwise ≤ alpha.
                let mut inside = true;
                for d in 0..D {
                    if beta[d] > alpha[d] {
                        inside = false;
                        break;
                    }
                    gamma[d] = alpha[d] - beta[d];
                }
                if !inside {
                    continue;
                }
                let Some(ig) = Jet::<D, ORDER, N>::index_of(&gamma) else {
                    continue;
                };
                for (i, acc) in accumulator.iter_mut().enumerate() {
                    let mut sum = 0.0;
                    for j in 0..n {
                        // Taylor normalization: the convolution weight is 1.
                        sum += a[i][j].c[ig] * q[j].c[ib];
                    }
                    *acc += sum;
                }
            }
            let rhs: Vec<f64> = (0..n).map(|i| b[i].c[ia] - accumulator[i]).collect();
            let solution = lu_solve(lu, piv, &rhs);
            for (jet, value) in q.iter_mut().zip(solution.iter()) {
                jet.c[ia] = *value;
            }
        }
        Ok(q)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_nearby_rational_pole_preserves_all_taylor_coefficients_under_pivoting() {
        type J = Jet<1, 4, 5>;
        let t = J::variable(0.0, 0);
        let mut residual = 0.0_f64;
        let mut forward = 0.0_f64;
        let mut growth = 0.0_f64;
        for delta in [1.0_f64, 256.0, 65536.0] {
            // Independent geometric series for -1/(1 - delta*t - t^2).
            let inverse = [
                -1.0,
                -delta,
                -(delta.powi(2) + 1.0),
                -(delta.powi(3) + 2.0 * delta),
                -(delta.powi(4) + 3.0 * delta.powi(2) + 1.0),
            ];
            let known: [[f64; 5]; 2] = std::array::from_fn(|orbital| {
                std::array::from_fn(|order| {
                    let (constant, linear) = if orbital == 0 {
                        (delta - 0.3, 1.0)
                    } else {
                        (-1.0, 0.3)
                    };
                    constant * inverse[order]
                        + if order == 0 {
                            0.0
                        } else {
                            linear * inverse[order - 1]
                        }
                })
            });
            growth = growth.max(known[0][4].abs());
            let base = [[t, J::constant(1.0)], [J::constant(1.0), t + delta]];
            for scale in [2.0_f64.powi(-100), 1.0, 2.0_f64.powi(100)] {
                for (rows, columns) in [
                    ([0, 1], [0, 1]),
                    ([1, 0], [0, 1]),
                    ([0, 1], [1, 0]),
                    ([1, 0], [1, 0]),
                ] {
                    let a: Vec<Vec<J>> = rows
                        .iter()
                        .map(|&i| columns.iter().map(|&j| base[i][j] * scale).collect())
                        .collect();
                    let b = rows.map(|i| J::constant([1.0, 0.3][i] * scale));
                    let q0 = columns.map(|i| known[i][0]);
                    let factor = JetLinearSolve::factor(&a).unwrap();
                    let actual = JetLinearSolve::solve_with(&factor, &a, &b, &q0).unwrap();
                    assert_eq!(actual, JetLinearSolve::solve(&a, &b, &q0).unwrap());
                    assert_eq!([actual[0].value(), actual[1].value()], q0);
                    let mut found = [[0.0; 5]; 2];
                    for (j, orbital) in columns.into_iter().enumerate() {
                        for (order, factorial) in [1.0, 1.0, 2.0, 6.0, 24.0].into_iter().enumerate()
                        {
                            let coefficient =
                                actual[j].derivative(&[order as u8]).unwrap() / factorial;
                            found[orbital][order] = coefficient;
                            let expected = known[orbital][order];
                            let error = (coefficient / expected - 1.0).abs();
                            forward = forward.max(error);
                            assert!(error <= 64.0 * f64::EPSILON * (delta + 1.0).powi(2));
                        }
                    }
                    for order in 0..=4 {
                        let rhs = if order == 0 { [1.0_f64, 0.3] } else { [0.0; 2] };
                        for (row, terms) in [
                            [
                                found[1][order],
                                0.0,
                                if order > 0 { found[0][order - 1] } else { 0.0 },
                            ],
                            [
                                found[0][order],
                                delta * found[1][order],
                                if order > 0 { found[1][order - 1] } else { 0.0 },
                            ],
                        ]
                        .into_iter()
                        .enumerate()
                        {
                            let magnitude =
                                terms.iter().map(|v| v.abs()).sum::<f64>() + rhs[row].abs();
                            let error = (terms.iter().sum::<f64>() - rhs[row]).abs() / magnitude;
                            residual = residual.max(error);
                        }
                    }
                }
            }
        }
        assert!(residual <= 1.0e-11 && growth > 1.0e24);
        eprintln!(
            "Rational implicit solve maximum forward {forward:.3e}, backward {residual:.3e}, fourth Taylor coefficient {growth:.3e}"
        );
    }

    use crate::jet::{Jet1x4, Jet2x4};

    /// Worst absolute-or-relative error of a comparison set.
    fn record(worst: &mut f64, actual: f64, reference: f64) {
        assert!(
            actual.is_finite() && reference.is_finite(),
            "non-finite comparison: {actual:e} vs {reference:e}"
        );
        let scale = reference.abs().max(1.0);
        *worst = worst.max((actual - reference).abs() / scale);
    }

    /// (a) Closed form, one variable: `A(t) = diag(1 + t, 2 + t², 3)`,
    /// `b = (1, 1, 1)` gives `q = (1/(1+t), 1/(2+t²), 1/3)`, whose Taylor
    /// coefficients are known exactly.
    #[test]
    fn matches_a_closed_form_diagonal_solution() {
        let t = Jet1x4::variable(0.0, 0);
        let one = Jet1x4::constant(1.0);
        let zero = Jet1x4::constant(0.0);
        let a = vec![
            vec![one + t, zero, zero],
            vec![zero, t * t + 2.0, zero],
            vec![zero, zero, Jet1x4::constant(3.0)],
        ];
        let b = vec![one, one, one];
        let q0 = vec![1.0, 0.5, 1.0 / 3.0];
        let q = JetLinearSolve::solve(&a, &b, &q0).expect("solve");

        // 1/(1+t) = Σ (−1)^k t^k; 1/(2+t²) = ½ − t²/4 + t⁴/8; 1/3 constant.
        let expected: [[f64; 5]; 3] = [
            [1.0, -1.0, 1.0, -1.0, 1.0],
            [0.5, 0.0, -0.25, 0.0, 0.125],
            [1.0 / 3.0, 0.0, 0.0, 0.0, 0.0],
        ];
        let mut worst = 0.0_f64;
        for (i, row) in expected.iter().enumerate() {
            for (k, reference) in row.iter().enumerate() {
                let alpha = [u8::try_from(k).unwrap()];
                record(&mut worst, q[i].taylor(&alpha).unwrap(), *reference);
            }
        }
        assert!(
            worst <= 1.0e-13,
            "closed-form worst error {worst:e} > 1e-13"
        );
        println!("JetLinearSolve closed-form worst error {worst:e}");
    }

    /// (a) Two variables, fully coupled: build `b = A q_exact` in Jet
    /// arithmetic for a KNOWN polynomial `q_exact` and check the solve
    /// recovers exactly it — the recursion inverts the truncated convolution,
    /// so the recovered coefficients equal `q_exact`'s to round-off.
    #[test]
    fn recovers_a_known_solution_of_a_coupled_polynomial_system() {
        let (t0, t1) = (Jet2x4::variable(0.0, 0), Jet2x4::variable(0.0, 1));
        let poly = |c: [f64; 6]| -> Jet2x4 {
            // c0 + c1 t0 + c2 t1 + c3 t0² + c4 t0 t1 + c5 t1²
            t0 * c[1] + t1 * c[2] + t0 * t0 * c[3] + t0 * t1 * c[4] + t1 * t1 * c[5] + c[0]
        };
        let a = vec![
            vec![
                poly([4.0, 0.3, -0.2, 0.05, 0.11, -0.07]),
                poly([0.7, -0.4, 0.25, 0.02, -0.03, 0.04]),
                poly([-0.5, 0.15, 0.35, -0.06, 0.08, 0.01]),
            ],
            vec![
                poly([0.9, 0.22, -0.31, 0.04, 0.07, -0.02]),
                poly([5.0, -0.18, 0.41, -0.09, 0.03, 0.06]),
                poly([0.3, 0.27, -0.12, 0.05, -0.04, 0.09]),
            ],
            vec![
                poly([-0.6, 0.19, 0.24, 0.03, -0.05, 0.02]),
                poly([0.45, -0.33, 0.17, 0.08, 0.06, -0.01]),
                poly([6.0, 0.21, -0.29, -0.07, 0.09, 0.04]),
            ],
        ];
        let q_exact = [
            poly([1.3, -0.7, 0.45, 0.12, -0.23, 0.31]),
            poly([-2.1, 0.55, 0.18, -0.09, 0.26, -0.14]),
            poly([0.8, 0.32, -0.61, 0.07, 0.15, 0.22]),
        ];
        let b: Vec<Jet2x4> = (0..3)
            .map(|i| {
                let mut sum = Jet2x4::constant(0.0);
                for j in 0..3 {
                    sum += a[i][j] * q_exact[j];
                }
                sum
            })
            .collect();
        let q0: Vec<f64> = q_exact.iter().map(|jet| jet.value()).collect();
        let q = JetLinearSolve::solve(&a, &b, &q0).expect("solve");

        let mut worst = 0.0_f64;
        let mut nontrivial = 0usize;
        for i in 0..3 {
            for alpha in Jet2x4::MULTI_INDEX {
                let reference = q_exact[i].taylor(&alpha).unwrap();
                record(&mut worst, q[i].taylor(&alpha).unwrap(), reference);
                if reference.abs() > 1.0e-3 {
                    nontrivial += 1;
                }
            }
        }
        assert!(
            nontrivial >= 15,
            "only {nontrivial} non-trivial coefficients compared"
        );
        assert!(worst <= 1.0e-13, "coupled worst error {worst:e} > 1e-13");
        println!(
            "JetLinearSolve coupled worst error {worst:e} ({nontrivial} non-trivial coefficients)"
        );
    }

    /// (b) The value coefficients of the returned Jets are the passed-in `q0`
    /// bit for bit — even when `q0` is deliberately NOT the exact value
    /// solution, so the copy is provably a copy and not a re-solve.
    #[test]
    fn value_coefficients_are_the_passed_in_solution_bit_for_bit() {
        let t = Jet1x4::variable(0.0, 0);
        let a = vec![
            vec![t + 3.0, t * 0.25],
            vec![t * (-0.5) + 0.75, t * t + 2.5],
        ];
        let b = vec![t * 1.5 + 1.0, t * (-0.25) + 2.0];
        // A perturbed "production" value solution.
        let q0 = vec![0.293_478_260_869_565_2_f64, 0.711_235_812_133_072_1];
        let q = JetLinearSolve::solve(&a, &b, &q0).expect("solve");
        for (jet, value) in q.iter().zip(q0.iter()) {
            assert_eq!(jet.value().to_bits(), value.to_bits());
        }
    }

    /// (c) A singular value matrix is refused, and so are a non-square matrix,
    /// a mismatched `q0` and a non-finite coefficient.
    #[test]
    fn refuses_singular_mismatched_and_non_finite_systems() {
        let t = Jet1x4::variable(0.0, 0);
        let zero = Jet1x4::constant(0.0);
        // Rank-1 value matrix (the t-dependence cannot rescue A_0).
        let singular = vec![vec![t + 1.0, t + 1.0], vec![t * 2.0 + 2.0, t * 2.0 + 2.0]];
        let b = vec![t + 1.0, t + 1.0];
        let q0 = vec![0.5, 0.5];
        assert!(JetLinearSolve::solve(&singular, &b, &q0).is_err());

        // Exactly zero value matrix: the first pivot is 0.
        let zeros = vec![vec![zero, zero], vec![zero, zero]];
        assert!(JetLinearSolve::solve(&zeros, &b, &q0).is_err());

        let ok = vec![vec![t + 2.0, zero], vec![zero, t + 3.0]];
        assert!(JetLinearSolve::solve(&ok[..1], &b, &q0).is_err());
        assert!(JetLinearSolve::solve(&ok, &b, &q0[..1]).is_err());
        let ragged = vec![vec![t + 2.0, zero], vec![zero]];
        assert!(JetLinearSolve::solve(&ragged, &b, &q0).is_err());
        let nan = vec![Jet1x4::constant(f64::NAN), t + 1.0];
        assert!(JetLinearSolve::solve(&ok, &nan, &q0).is_err());
        assert!(JetLinearSolve::solve(&ok, &b, &[f64::INFINITY, 0.5]).is_err());

        // The empty system is a no-op, not an error.
        let empty: Vec<Vec<Jet1x4>> = Vec::new();
        assert!(JetLinearSolve::solve(&empty, &[], &[]).unwrap().is_empty());
    }

    /// design §12 (CPCM-X performance): `solve` and `factor` + `solve_with` produce the SAME
    /// BITS, and a factorization built at the base point serves a DIFFERENT
    /// seed of that base point bit for bit.
    ///
    /// The comparison is `to_bits` and not a tolerance: `f64` addition is not
    /// associative, so any difference at all would be the signature of a
    /// changed summation or pivoting order — which is the one thing sharing a
    /// factorization must not do.
    #[test]
    fn a_shared_factorization_moves_no_bits() {
        // One base point, two seeds. `A_0` and `b_0` are identical between
        // them; every coefficient above degree 0 differs.
        let base = [1.75_f64, -0.5, 0.25];
        let build = |direction: usize| -> (Vec<Vec<Jet2x4>>, Vec<Jet2x4>) {
            let s: Vec<Jet2x4> = base
                .iter()
                .map(|&value| Jet2x4::variable(value, direction))
                .collect();
            let a = vec![
                vec![s[0] * s[0] + 4.0, s[1] * 0.3, s[2] * (-0.2) + 0.5],
                vec![s[1] * 0.15 - 0.7, s[2] * s[0] + 5.0, s[0] * 0.24],
                vec![s[2] * (-0.11), s[0] * 0.4 + 0.6, s[1] * s[1] + 6.0],
            ];
            let b = vec![s[0] * 1.5 + 1.0, s[1] * (-0.25) + 2.0, s[2] * 0.75 - 1.25];
            (a, b)
        };
        let (a0, b0) = build(0);
        let (a1, b1) = build(1);
        // The two seeds really do share `A_0` and really do differ above it.
        let mut differ = 0usize;
        for (row0, row1) in a0.iter().zip(&a1) {
            for (x, y) in row0.iter().zip(row1) {
                assert_eq!(x.c[0].to_bits(), y.c[0].to_bits(), "A_0 is seed dependent");
                differ += (1..15)
                    .filter(|&k| x.c[k].to_bits() != y.c[k].to_bits())
                    .count();
            }
        }
        assert!(
            differ >= 6,
            "only {differ} coefficients differ between seeds"
        );

        let q0 = vec![0.212_345_678_9_f64, -0.387_654_321_0, 0.191_919_191_9];
        let reference0 = JetLinearSolve::solve(&a0, &b0, &q0).expect("seed 0");
        let reference1 = JetLinearSolve::solve(&a1, &b1, &q0).expect("seed 1");

        // ONE factorization, taken from seed 0, used for BOTH seeds.
        let shared = JetLinearSolve::factor(&a0).expect("factor");
        assert_eq!(shared.dimension(), 3);
        let shared0 = JetLinearSolve::solve_with(&shared, &a0, &b0, &q0).expect("shared 0");
        let shared1 = JetLinearSolve::solve_with(&shared, &a1, &b1, &q0).expect("shared 1");

        assert_eq!(reference0.len(), 3, "the gate would be vacuous");
        let mut compared = 0usize;
        let mut nonzero = 0usize;
        for (seed, (reference, shared)) in [(&reference0, &shared0), (&reference1, &shared1)]
            .into_iter()
            .enumerate()
        {
            assert_eq!(reference.len(), shared.len(), "seed {seed}: length moved");
            for (i, (want, got)) in reference.iter().zip(shared.iter()).enumerate() {
                for k in 0..15 {
                    assert_eq!(
                        want.c[k].to_bits(),
                        got.c[k].to_bits(),
                        "seed {seed} q[{i}].c[{k}]: {:e} vs {:e}",
                        want.c[k],
                        got.c[k]
                    );
                    compared += 1;
                    if want.c[k] != 0.0 {
                        nonzero += 1;
                    }
                }
            }
        }
        assert_eq!(compared, 90, "coefficient count");
        assert!(nonzero >= 20, "only {nonzero} of {compared} are non-zero");

        // A factorization of the wrong dimension is refused, not used.
        let two = vec![
            vec![Jet2x4::constant(2.0), Jet2x4::constant(0.0)],
            vec![Jet2x4::constant(0.0), Jet2x4::constant(3.0)],
        ];
        let small = JetLinearSolve::factor(&two).expect("2x2 factor");
        assert!(JetLinearSolve::solve_with(&small, &a0, &b0, &q0).is_err());
    }
}
