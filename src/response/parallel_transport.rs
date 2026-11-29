// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! The parallel-transport gauge of the orbital rotation — FIRST and SECOND
//! order (theory §3.1; design §4, "normalization lives in one place"),
//! second-order response.
//!
//! # What is fixed here
//!
//! With `C(λ) = C(1 + U(λ))` and `𝔰(λ) = Cᴴ S(λ) C`, orthonormality of the
//! perturbed occupied orbitals is `[(1 + U)ᴴ 𝔰(λ) (1 + U)]_oo = 1` order by
//! order. That condition fixes only the HERMITIAN part of `U_oo`; the
//! parallel-transport gauge takes the anti-Hermitian part to zero, i.e. picks
//! the Hermitian solution:
//!
//! ```text
//!   order 1:  [U^a + U^{aᴴ}]_oo = −𝔰^a_oo                ⇒  U^a_oo = −½ 𝔰^a_oo
//!   order 2:  [U^{(ab)} + U^{(ab)ᴴ}]_oo = −T^{(ab)}_oo   ⇒  U^{(ab)}_oo = −½ T^{(ab)}_oo
//!   T^{(ab)} = 𝔰^{(ab)} + U^{aᴴ}𝔰^b + 𝔰^bU^a + U^{bᴴ}𝔰^a + 𝔰^aU^b + U^{aᴴ}U^b + U^{bᴴ}U^a
//! ```
//!
//! `T^{(ab)}` is the `λ_aλ_b` coefficient of `(1+U)ᴴ𝔰(1+U) − 1` with the
//! mixed-partial convention of design §0.4 (`CONV-DERIV`: `X^{(ab)} =
//! ∂²X/∂λ_a∂λ_b`, so the `λ_aλ_b` coefficient of `U(λ)` is `U^{(ab)}` for
//! `a ≠ b` and the `λ_a²` coefficient is `½U^{(aa)}`). Setting `b = a`,
//!
//! ```text
//!   T^{(aa)} = 𝔰^{(aa)} + 2U^{aᴴ}𝔰^a + 2𝔰^aU^a + 2U^{aᴴ}U^a.
//! ```
//!
//! **`U^{aᴴ}𝔰^a` and `𝔰^aU^a` are Hermitian conjugates of each other and are
//! NOT equal on the occupied block in general** (design §4) — both are kept,
//! and a unit test below pins that with a deliberately non-Hermitian toy
//! rotation. For a perturbation with no metric response (the uniform electric
//! field, `𝔰 ≡ 0`) the whole thing collapses to
//! `U^{(ab)}_oo = −½(U^{aᴴ}U^b + U^{bᴴ}U^a)_oo`, i.e. `U^{(FF)}_oo =
//! −(U^{Fᴴ}U^F)_oo` on the diagonal (the earlier plan `−½(…)` form belonged to the
//! superseded `λ²/2` convention).
//!
//! # Argument layout
//!
//! Everything is a SQUARE `nmo × nmo` block in the MO basis. The rotations are
//! passed with only their OCCUPIED COLUMNS filled (`U_{·o}`: the closed-form
//! `oo` block from [`ParallelTransport::first_order`] and the solved `vo`
//! block; `ov`/`vv` are zero). That is exact, not an approximation: every
//! product in `T^{(ab)}` is read on the `oo` block only, and
//!
//! ```text
//!   [U^{aᴴ}𝔰^b]_oo = (U^a_{·o})ᴴ 𝔰^b_{·o},  [𝔰^bU^a]_oo = 𝔰^b_{o·}U^a_{·o},
//!   [U^{aᴴ}U^b]_oo = (U^a_{·o})ᴴ U^b_{·o},
//! ```
//! each of which touches `U` only through its occupied columns. The remaining
//! blocks of the returned `T^{(ab)}` are therefore NOT meaningful — read it
//! with [`ParallelTransport::second_order_occupied`], which is what the
//! second-order right-hand side of `second_order.rs` does.

use crate::error::{GxtbError, Result};
use crate::response::solver::DenseField;

/// The parallel-transport normalization, in one place for every perturbation
/// pair (`FF`, `RR`, `εε`, `Rε`, …) — design §4.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ParallelTransport;

impl ParallelTransport {
    /// `U^a_oo = −½ 𝔰^a_oo` (theory §2, the first-order parallel-transport
    /// gauge). `s_oo` is the occupied–occupied overlap response
    /// `C_oᴴ S^{(a)} C_o`; the result has its shape.
    ///
    /// This is the same closed form
    /// [`crate::response::solver::Rotation::parallel_transport`] applies
    /// block by block, exposed as a bare matrix operation so the second-order
    /// build can call it on any `oo` block it constructs.
    pub fn first_order<S: DenseField>(s_oo: &S::Dense) -> S::Dense {
        let (rows, cols) = S::dense_shape(s_oo);
        let mut u = S::dense_zeros(rows, cols);
        for i in 0..rows {
            for j in 0..cols {
                S::dense_set(&mut u, i, j, S::from_f64(-0.5) * S::dense_get(s_oo, i, j));
            }
        }
        u
    }

    /// `T^{(ab)}` of theory §3.1, term for term:
    ///
    /// ```text
    ///   T^{(ab)} = 𝔰^{(ab)} + U^{aᴴ}𝔰^b + 𝔰^bU^a + U^{bᴴ}𝔰^a + 𝔰^aU^b
    ///            + U^{aᴴ}U^b + U^{bᴴ}U^a
    /// ```
    ///
    /// All five arguments are square `nmo × nmo` MO blocks (module docs: the
    /// rotations carry their occupied columns). The expression is written
    /// NON-symmetrically in `a ↔ b` — the symmetry of `T` is a consequence of
    /// the formula, asserted by the tests, never imposed.
    ///
    /// # Errors
    /// A non-square argument or a shape mismatch between arguments.
    pub fn second_order<S: DenseField>(
        s_ab: &S::Dense,
        u_a: &S::Dense,
        u_b: &S::Dense,
        s_a: &S::Dense,
        s_b: &S::Dense,
    ) -> Result<S::Dense> {
        let n = square_dim::<S>(s_ab, "𝔰^{(ab)}")?;
        for (block, what) in [(u_a, "U^a"), (u_b, "U^b"), (s_a, "𝔰^a"), (s_b, "𝔰^b")] {
            let k = square_dim::<S>(block, what)?;
            if k != n {
                return Err(GxtbError::DimensionMismatch {
                    context: format!("ParallelTransport::second_order: {what}"),
                    expected: format!("{n}x{n}"),
                    actual: format!("{k}x{k}"),
                });
            }
        }
        let mut t = s_ab.clone();
        let terms = [
            S::dense_mul(&S::dense_adjoint(u_a), s_b)?,
            S::dense_mul(s_b, u_a)?,
            S::dense_mul(&S::dense_adjoint(u_b), s_a)?,
            S::dense_mul(s_a, u_b)?,
            S::dense_mul(&S::dense_adjoint(u_a), u_b)?,
            S::dense_mul(&S::dense_adjoint(u_b), u_a)?,
        ];
        for term in &terms {
            S::dense_add_scaled_assign(&mut t, term, 1.0)?;
        }
        Ok(t)
    }

    /// The `occupied × occupied` sub-block of a full MO block.
    pub fn occupied_block<S: DenseField>(block: &S::Dense, occupied: &[usize]) -> S::Dense {
        let n = occupied.len();
        let mut out = S::dense_zeros(n, n);
        for (r, &i) in occupied.iter().enumerate() {
            for (c, &j) in occupied.iter().enumerate() {
                S::dense_set(&mut out, r, c, S::dense_get(block, i, j));
            }
        }
        out
    }

    /// `U^{(ab)}_oo = −½ T^{(ab)}_oo` — the Hermitian solution of
    /// `[U^{(ab)} + U^{(ab)ᴴ}]_oo = −T^{(ab)}_oo` (theory §3.1).
    pub fn second_order_occupied<S: DenseField>(t_ab: &S::Dense, occupied: &[usize]) -> S::Dense {
        let t_oo = Self::occupied_block::<S>(t_ab, occupied);
        Self::first_order::<S>(&t_oo)
    }

    /// The order-`α` normalization of arbitrary-order response (design §4b, theory §7): with
    /// `V(λ) = (1 + U(λ))_{·o}` and `𝔰(λ)` Jet-valued, the `λ^α` coefficient
    /// of `[V(λ)ᴴ 𝔰(λ) V(λ)]_oo = 1` is
    ///
    /// ```text
    ///   [V_α + V_αᴴ]_oo = −T_α,   T_α := Σ_{β+γ+δ=α, β≠α, δ≠α} V_βᴴ 𝔰_γ V_δ,
    /// ```
    ///
    /// every term of which is a LOWER-order object (`V_0 = I_{·o}`,
    /// `𝔰_0 = 1`). The caller supplies exactly those terms as
    /// `(V_β, 𝔰_γ, V_δ)` triples — the multi-index bookkeeping lives with the
    /// coefficient table, this function is the formula. All blocks are square
    /// `nmo × nmo` in the module's layout (rotations carry their occupied
    /// columns).
    ///
    /// In TAYLOR normalization: at `α = e_a + e_b` (`α! = 1`) the seven
    /// triples reproduce [`ParallelTransport::second_order`] term for term,
    /// and at the pure direction `α = 2e_a` the three cross triples appear
    /// ONCE each while `𝔰_α = ½𝔰^{(aa)}`, so `T_α = ½T^{(aa)}` — the `α! = 2`
    /// Taylor→derivative factor of the design notes the kernel-hierarchy check (both pinned by unit tests).
    ///
    /// # Errors
    /// An empty term list (order `≥ 1` always has the `(V_0, 𝔰_α, V_0)`
    /// term), or a shape mismatch.
    pub fn order_n<S: DenseField>(terms: &[(&S::Dense, &S::Dense, &S::Dense)]) -> Result<S::Dense> {
        let Some((first, _, _)) = terms.first() else {
            return Err(GxtbError::InvalidInput(
                "ParallelTransport::order_n: no normalization terms (an order ≥ 1 always has \
                 the 𝔰_α term)"
                    .to_string(),
            ));
        };
        let n = square_dim::<S>(first, "V_β")?;
        let mut t = S::dense_zeros(n, n);
        for (index, (v_left, s, v_right)) in terms.iter().enumerate() {
            for (block, what) in [(v_left, "V_β"), (s, "𝔰_γ"), (v_right, "V_δ")] {
                let k = square_dim::<S>(block, what)?;
                if k != n {
                    return Err(GxtbError::DimensionMismatch {
                        context: format!("ParallelTransport::order_n: term {index} {what}"),
                        expected: format!("{n}x{n}"),
                        actual: format!("{k}x{k}"),
                    });
                }
            }
            let product = S::dense_mul(&S::dense_mul(&S::dense_adjoint(v_left), s)?, v_right)?;
            S::dense_add_scaled_assign(&mut t, &product, 1.0)?;
        }
        Ok(t)
    }

    /// `U_{α,oo} = −½ T_{α,oo}` — the Hermitian solution at order `α`
    /// ([`ParallelTransport::order_n`]); the same closed form as
    /// [`ParallelTransport::second_order_occupied`].
    pub fn order_n_occupied<S: DenseField>(t_alpha: &S::Dense, occupied: &[usize]) -> S::Dense {
        Self::second_order_occupied::<S>(t_alpha, occupied)
    }
}

fn square_dim<S: DenseField>(block: &S::Dense, what: &str) -> Result<usize> {
    let (rows, cols) = S::dense_shape(block);
    if rows != cols || rows == 0 {
        return Err(GxtbError::DimensionMismatch {
            context: format!("ParallelTransport::second_order: {what}"),
            expected: "a non-empty square MO block".to_string(),
            actual: format!("{rows}x{cols}"),
        });
    }
    Ok(rows)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::matrix::Matrix;

    /// Deterministic pseudo-random `n × n` matrix, entries in `(−s/2, s/2)`.
    fn random_matrix(n: usize, seed: u64, scale: f64) -> Matrix {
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
                m[(r, c)] = scale * next();
            }
        }
        m
    }

    fn random_symmetric(n: usize, seed: u64, scale: f64) -> Matrix {
        let m = random_matrix(n, seed, scale);
        let mut s = m.transpose();
        s.add_assign(&m).expect("symmetrize");
        s.scaled(0.5)
    }

    fn max_abs_difference(a: &Matrix, b: &Matrix) -> f64 {
        let mut worst = 0.0_f64;
        for r in 0..a.nrows() {
            for c in 0..a.ncols() {
                worst = worst.max((a[(r, c)] - b[(r, c)]).abs());
            }
        }
        worst
    }

    /// `U^a_oo = −½ 𝔰^a_oo`, elementwise.
    #[test]
    fn first_order_is_minus_half_the_metric_block() {
        let s_oo = random_symmetric(5, 11, 0.4);
        let u = ParallelTransport::first_order::<f64>(&s_oo);
        for r in 0..5 {
            for c in 0..5 {
                assert_eq!(u[(r, c)], -0.5 * s_oo[(r, c)]);
            }
        }
    }

    /// theory §3.1: the GENERAL `T^{(ab)}` at `b = a` equals the explicit
    /// diagonal form `𝔰^{(aa)} + 2U^{aᴴ}𝔰^a + 2𝔰^aU^a + 2U^{aᴴ}U^a`.
    #[test]
    fn diagonal_pair_matches_the_explicit_form() {
        let n = 6;
        let s_aa = random_symmetric(n, 3, 0.3);
        let s_a = random_symmetric(n, 5, 0.2);
        // A deliberately NON-Hermitian rotation: the identity below must hold
        // without any symmetry of `U`.
        let u_a = random_matrix(n, 7, 0.25);

        let general = ParallelTransport::second_order::<f64>(&s_aa, &u_a, &u_a, &s_a, &s_a)
            .expect("T^{(aa)}");

        let ut_s = u_a.transpose().mul(&s_a).expect("U^{aᴴ}𝔰^a");
        let s_u = s_a.mul(&u_a).expect("𝔰^aU^a");
        let ut_u = u_a.transpose().mul(&u_a).expect("U^{aᴴ}U^a");
        let mut explicit = s_aa.clone();
        explicit.add_scaled_assign(&ut_s, 2.0).expect("+2U^{aᴴ}𝔰^a");
        explicit.add_scaled_assign(&s_u, 2.0).expect("+2𝔰^aU^a");
        explicit.add_scaled_assign(&ut_u, 2.0).expect("+2U^{aᴴ}U^a");

        let worst = max_abs_difference(&general, &explicit);
        eprintln!("second-order response T^{{(aa)}} general vs explicit: {worst:.3e}");
        assert!(explicit.max_abs() > 1.0e-3, "vacuous fixture");
        assert!(worst <= 1.0e-15, "T^{{(aa)}} mismatch {worst:.3e}");
    }

    /// design §4: `U^{aᴴ}𝔰^a` and `𝔰^aU^a` are Hermitian conjugates, NOT
    /// equal — dropping either one changes `T^{(aa)}`, so both must be kept.
    #[test]
    fn the_two_metric_rotation_products_are_not_equal() {
        let n = 6;
        let s_a = random_symmetric(n, 5, 0.2);
        let u_a = random_matrix(n, 7, 0.25);
        let ut_s = u_a.transpose().mul(&s_a).expect("U^{aᴴ}𝔰^a");
        let s_u = s_a.mul(&u_a).expect("𝔰^aU^a");
        let difference = max_abs_difference(&ut_s, &s_u);
        eprintln!("second-order response |U^{{aᴴ}}𝔰^a − 𝔰^aU^a|∞ = {difference:.3e}");
        assert!(
            difference > 1.0e-3,
            "the toy is degenerate: the two products coincide ({difference:.3e})"
        );
        // They ARE each other's adjoint (𝔰 Hermitian), which is why the sum of
        // the two is Hermitian while neither term is.
        let adjoint = max_abs_difference(&ut_s, &s_u.transpose());
        assert!(adjoint <= 1.0e-15, "not adjoints: {adjoint:.3e}");
    }

    /// `T^{(ab)} = T^{(ba)}` — a consequence of the formula, asserted (the
    /// build itself is written non-symmetrically).
    #[test]
    fn the_pair_is_symmetric_in_a_and_b() {
        let n = 6;
        let s_ab = random_symmetric(n, 13, 0.3);
        let s_a = random_symmetric(n, 17, 0.2);
        let s_b = random_symmetric(n, 19, 0.25);
        let u_a = random_matrix(n, 23, 0.2);
        let u_b = random_matrix(n, 29, 0.3);
        let ab = ParallelTransport::second_order::<f64>(&s_ab, &u_a, &u_b, &s_a, &s_b)
            .expect("T^{(ab)}");
        let ba = ParallelTransport::second_order::<f64>(&s_ab, &u_b, &u_a, &s_b, &s_a)
            .expect("T^{(ba)}");
        let worst = max_abs_difference(&ab, &ba);
        assert!(ab.max_abs() > 1.0e-3, "vacuous fixture");
        assert!(worst <= 1.0e-15, "T^{{(ab)}} != T^{{(ba)}}: {worst:.3e}");
    }

    // -- gate (e): the normalization itself ---------------------------------

    /// A two-variable matrix polynomial `Σ_{ij} λ_a^i λ_b^j M_ij`, used to
    /// evaluate `[(1+U(λ))ᴴ 𝔰(λ) (1+U(λ))]_oo` EXACTLY (no finite
    /// differences) and read off its `λ_aλ_b` coefficient.
    #[derive(Clone)]
    struct PolyMat {
        rows: usize,
        cols: usize,
        /// `terms[i][j]`, degree `≤ 3` in each variable (all that occurs).
        terms: Vec<Vec<Matrix>>,
    }

    impl PolyMat {
        const DEGREE: usize = 4;

        fn zeros(rows: usize, cols: usize) -> Self {
            Self {
                rows,
                cols,
                terms: (0..Self::DEGREE)
                    .map(|_| {
                        (0..Self::DEGREE)
                            .map(|_| Matrix::zeros(rows, cols))
                            .collect()
                    })
                    .collect(),
            }
        }

        fn set(&mut self, i: usize, j: usize, m: Matrix) {
            assert_eq!((m.nrows(), m.ncols()), (self.rows, self.cols));
            self.terms[i][j] = m;
        }

        fn adjoint(&self) -> Self {
            let mut out = Self::zeros(self.cols, self.rows);
            for i in 0..Self::DEGREE {
                for j in 0..Self::DEGREE {
                    out.terms[i][j] = self.terms[i][j].transpose();
                }
            }
            out
        }

        fn mul(&self, other: &Self) -> Self {
            assert_eq!(self.cols, other.rows);
            let mut out = Self::zeros(self.rows, other.cols);
            for i in 0..Self::DEGREE {
                for j in 0..Self::DEGREE {
                    for k in 0..Self::DEGREE {
                        for l in 0..Self::DEGREE {
                            if i + k >= Self::DEGREE || j + l >= Self::DEGREE {
                                continue;
                            }
                            if self.terms[i][j].max_abs() == 0.0
                                || other.terms[k][l].max_abs() == 0.0
                            {
                                continue;
                            }
                            let product =
                                self.terms[i][j].mul(&other.terms[k][l]).expect("poly mul");
                            out.terms[i + k][j + l]
                                .add_assign(&product)
                                .expect("poly accumulate");
                        }
                    }
                }
            }
            out
        }
    }

    /// design §4 gate (e) / theory §3.1: with `U^a_oo = −½𝔰^a_oo` and
    /// `U^{(ab)}_oo = −½T^{(ab)}_oo`, the occupied block of
    /// `(1 + U(λ))ᴴ 𝔰(λ) (1 + U(λ))` is the identity through second order —
    /// evaluated by EXACT two-variable polynomial algebra (not a finite
    /// difference), with random `vo` amplitudes and random symmetric metric
    /// responses.
    #[test]
    fn the_second_order_rotation_keeps_the_occupied_block_normalized() {
        let n_occ = 3;
        let n_virt = 4;
        let n = n_occ + n_virt;
        let occupied: Vec<usize> = (0..n_occ).collect();

        let s_a = random_symmetric(n, 101, 0.20);
        let s_b = random_symmetric(n, 103, 0.26);
        let s_ab = random_symmetric(n, 107, 0.18);

        // U^x carries the closed-form oo block and a random vo block; the ov
        // and vv columns are zero (module docs).
        let rotation = |seed: u64, s: &Matrix| {
            let raw = random_matrix(n, seed, 0.3);
            let mut u = Matrix::zeros(n, n);
            for i in 0..n_occ {
                for j in 0..n_occ {
                    u[(i, j)] = -0.5 * s[(i, j)];
                }
            }
            for a in n_occ..n {
                for i in 0..n_occ {
                    u[(a, i)] = raw[(a, i)];
                }
            }
            u
        };
        let u_a = rotation(109, &s_a);
        let u_b = rotation(113, &s_b);

        let t_ab =
            ParallelTransport::second_order::<f64>(&s_ab, &u_a, &u_b, &s_a, &s_b).expect("T");
        let u_ab_oo = ParallelTransport::second_order_occupied::<f64>(&t_ab, &occupied);
        // The second-order rotation: the closed-form oo block plus a random vo
        // block (which must NOT disturb the oo normalization).
        let raw_second = random_matrix(n, 127, 0.4);
        let mut u_ab = Matrix::zeros(n, n);
        for i in 0..n_occ {
            for j in 0..n_occ {
                u_ab[(i, j)] = u_ab_oo[(i, j)];
            }
        }
        for a in n_occ..n {
            for i in 0..n_occ {
                u_ab[(a, i)] = raw_second[(a, i)];
            }
        }

        // V(λ) = (1 + U(λ))_{·o} (n × n_occ), 𝔰(λ) (n × n).
        let occupied_columns = |m: &Matrix| {
            let mut out = Matrix::zeros(n, n_occ);
            for r in 0..n {
                for c in 0..n_occ {
                    out[(r, c)] = m[(r, c)];
                }
            }
            out
        };
        let mut identity_columns = Matrix::zeros(n, n_occ);
        for i in 0..n_occ {
            identity_columns[(i, i)] = 1.0;
        }

        let mut v = PolyMat::zeros(n, n_occ);
        v.set(0, 0, identity_columns.clone());
        v.set(1, 0, occupied_columns(&u_a));
        v.set(0, 1, occupied_columns(&u_b));
        v.set(1, 1, occupied_columns(&u_ab));

        let mut metric = PolyMat::zeros(n, n);
        metric.set(0, 0, Matrix::identity(n));
        metric.set(1, 0, s_a.clone());
        metric.set(0, 1, s_b.clone());
        metric.set(1, 1, s_ab.clone());

        let normalization = v.adjoint().mul(&metric).mul(&v);

        // Order 0: the identity. Order 1: zero. Order (1,1): zero.
        let zeroth = &normalization.terms[0][0];
        let mut identity_error = 0.0_f64;
        for i in 0..n_occ {
            for j in 0..n_occ {
                let want = if i == j { 1.0 } else { 0.0 };
                identity_error = identity_error.max((zeroth[(i, j)] - want).abs());
            }
        }
        let first_a = normalization.terms[1][0].max_abs();
        let first_b = normalization.terms[0][1].max_abs();
        let mixed = normalization.terms[1][1].max_abs();
        eprintln!(
            "second-order response normalization [(1+U)ᴴ𝔰(1+U)]_oo: order0 −1 = {identity_error:.3e}, \
             order(1,0) = {first_a:.3e}, order(0,1) = {first_b:.3e}, order(1,1) = {mixed:.3e}"
        );
        // Non-vacuity: the individual second-order terms are large.
        assert!(
            t_ab.max_abs() > 1.0e-2,
            "vacuous fixture: T^{{(ab)}} ~ 0 ({:.3e})",
            t_ab.max_abs()
        );
        assert!(identity_error <= 1.0e-15, "order 0: {identity_error:.3e}");
        assert!(first_a <= 1.0e-15, "order (1,0): {first_a:.3e}");
        assert!(first_b <= 1.0e-15, "order (0,1): {first_b:.3e}");
        assert!(mixed <= 1.0e-14, "order (1,1): {mixed:.3e}");
    }

    /// Arbitrary-order response (design §4b): the general `order_n` fed the seven convolution
    /// triples of `α = e_a + e_b` (graded list `[0, a, b, …, ab]`, `V_0 = I_{·o}`,
    /// `𝔰_0 = 1`) reproduces `second_order` EXACTLY, and the pure direction
    /// `α = 2e_a` with `𝔰_α = ½𝔰^{(aa)}` gives `½T^{(aa)}` (the kernel-hierarchy check factor).
    #[test]
    fn order_n_reproduces_the_second_order_normalization() {
        let n_occ = 3;
        let n = 7;
        let s_a = random_symmetric(n, 61, 0.2);
        let s_b = random_symmetric(n, 67, 0.25);
        let s_ab = random_symmetric(n, 71, 0.18);
        let rotation = |seed: u64, s: &Matrix| {
            let raw = random_matrix(n, seed, 0.3);
            let mut u = Matrix::zeros(n, n);
            for i in 0..n_occ {
                for j in 0..n_occ {
                    u[(i, j)] = -0.5 * s[(i, j)];
                }
            }
            for a in n_occ..n {
                for i in 0..n_occ {
                    u[(a, i)] = raw[(a, i)];
                }
            }
            u
        };
        let u_a = rotation(73, &s_a);
        let u_b = rotation(79, &s_b);
        let mut v0 = Matrix::zeros(n, n);
        for i in 0..n_occ {
            v0[(i, i)] = 1.0;
        }
        let one = Matrix::identity(n);
        // (β, γ, δ) with β + γ + δ = ab, β ≠ ab, δ ≠ ab:
        // (0,ab,0), (a,b,0), (b,a,0), (0,b,a), (0,a,b), (a,0,b), (b,0,a).
        let terms: Vec<(&Matrix, &Matrix, &Matrix)> = vec![
            (&v0, &s_ab, &v0),
            (&u_a, &s_b, &v0),
            (&u_b, &s_a, &v0),
            (&v0, &s_b, &u_a),
            (&v0, &s_a, &u_b),
            (&u_a, &one, &u_b),
            (&u_b, &one, &u_a),
        ];
        let general = ParallelTransport::order_n::<f64>(&terms).expect("T_ab");
        let reference =
            ParallelTransport::second_order::<f64>(&s_ab, &u_a, &u_b, &s_a, &s_b).expect("T^(ab)");
        let occupied: Vec<usize> = (0..n_occ).collect();
        let general_oo = ParallelTransport::order_n_occupied::<f64>(&general, &occupied);
        let reference_oo = ParallelTransport::second_order_occupied::<f64>(&reference, &occupied);
        let worst = max_abs_difference(&general_oo, &reference_oo);
        eprintln!(
            "arbitrary-order response ParallelTransport::order_n (1,1) vs second_order: {worst:.3e}"
        );
        assert!(reference_oo.max_abs() > 1.0e-3, "vacuous fixture");
        assert!(worst <= 1.0e-15, "order_n vs second_order: {worst:e}");

        // Pure direction: 𝔰_(2) = ½𝔰^(aa); triples (0,(2),0), (a,a,0), (0,a,a), (a,0,a).
        let s_aa_taylor = s_ab.scaled(0.5);
        let pure: Vec<(&Matrix, &Matrix, &Matrix)> = vec![
            (&v0, &s_aa_taylor, &v0),
            (&u_a, &s_a, &v0),
            (&v0, &s_a, &u_a),
            (&u_a, &one, &u_a),
        ];
        let t_pure = ParallelTransport::order_n::<f64>(&pure).expect("T_(2)");
        let t_aa =
            ParallelTransport::second_order::<f64>(&s_ab, &u_a, &u_a, &s_a, &s_a).expect("T^(aa)");
        // Only the oo block is meaningful (module docs): `V_0 = I_{·o}` projects
        // the general form onto it, `second_order` carries the raw blocks.
        let pure_oo = ParallelTransport::occupied_block::<f64>(&t_pure, &occupied);
        let aa_oo = ParallelTransport::occupied_block::<f64>(&t_aa, &occupied);
        let worst_pure = max_abs_difference(&pure_oo.scaled(2.0), &aa_oo);
        assert!(aa_oo.max_abs() > 1.0e-3, "vacuous fixture");
        assert!(
            worst_pure <= 1.0e-15,
            "2·T_(2),oo vs T^(aa)_oo: {worst_pure:e}"
        );
        assert!(ParallelTransport::order_n::<f64>(&[]).is_err());
    }

    /// The field case (`𝔰 ≡ 0`): `U^{(ab)}_oo = −½(U^{aᴴ}U^b + U^{bᴴ}U^a)_oo`,
    /// i.e. `U^{(FF)}_oo = −(U^{Fᴴ}U^F)_oo` on the diagonal (design §4; the
    /// the earlier plan `−½(U^{F†}U^F)` form is superseded).
    #[test]
    fn the_field_pair_has_no_metric_terms() {
        let n = 5;
        let zero = Matrix::zeros(n, n);
        let u = random_matrix(n, 211, 0.3);
        let t = ParallelTransport::second_order::<f64>(&zero, &u, &u, &zero, &zero).expect("T");
        let expected = u.transpose().mul(&u).expect("U^ᴴU").scaled(2.0);
        assert!(max_abs_difference(&t, &expected) <= 1.0e-15);
        let occupied: Vec<usize> = (0..n).collect();
        let u_oo = ParallelTransport::second_order_occupied::<f64>(&t, &occupied);
        let minus_utu = u.transpose().mul(&u).expect("U^ᴴU").scaled(-1.0);
        assert!(max_abs_difference(&u_oo, &minus_utu) <= 1.0e-15);
    }
}
