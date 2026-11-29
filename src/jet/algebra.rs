// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Ring operations on [`Jet`]: `Jet ∘ Jet`, `Jet ∘ f64` and `f64 ∘ Jet` for
//! `+ - * /`, unary `-`, and the `*Assign` forms.
//!
//! Addition and subtraction are coefficient-wise. Multiplication is the
//! truncated convolution `c_γ = Σ_{α+β=γ} a_α b_β` driven by the compile-time
//! product table (Taylor normalization ⇒ no binomial factors). Division is
//! `a * b.recip()` with `recip` the nilpotent-Horner elementary function; see
//! the module root for what that means for genericized `1.0 / x`.
//!
//! Accumulation order is fixed (rows `i` ascending, partners `j` ascending),
//! so a given product is deterministic; `a * b` and `b * a` are equal only up
//! to rounding.

use super::Jet;
use std::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};

/// Coefficient count from which [`Jet::convolve_from`] skips exact-zero
/// factors. Below it the operands are a handful of coefficients and the zero
/// scan costs about as much as the products it could remove, so the plain
/// loop is kept unconditionally (the branch is on a const generic and folds
/// away at compile time).
const SPARSE_MIN_COEFFICIENTS: usize = 20;

/// Every coefficient is finite. Written as a non-short-circuiting fold so the
/// scan vectorizes; it runs once per product, not once per term.
#[inline]
fn all_finite<const N: usize>(c: &[f64; N]) -> bool {
    let mut finite = true;
    for value in c {
        finite &= value.is_finite();
    }
    finite
}

impl<const D: usize, const ORDER: usize, const N: usize> Jet<D, ORDER, N> {
    /// Truncated convolution of the rows `first_row..N` of `self` with `rhs`.
    ///
    /// For every row `i`, the partner prefix `0..PARTNERS[i]` is exactly the
    /// set of `j` with `|α_i| + |α_j| ≤ ORDER`, so no truncation marker is
    /// tested in the inner loop. `first_row = 1` is the nilpotent product
    /// used by the Horner scheme (row 0 of `δ` is identically zero).
    ///
    /// # Exact-zero skipping (design §12 PERF)
    /// Most Jets the frozen functional multiplies are SPARSE: a geometry
    /// quantity of a `Jet<6, 3, 84>` whose last three variables are density
    /// directions has 20 non-zero coefficients, and a constant has one. For
    /// such operands [`Self::convolve_sparse`] drops every term with a zero
    /// factor. The result is BIT-IDENTICAL to the dense loop, not merely
    /// close, whenever both operands are finite:
    ///
    /// * a dropped term is `±0 · finite`, i.e. a signed zero;
    /// * the accumulator `c[k]` starts at `+0.0` and, under round-to-nearest,
    ///   can never become `−0.0` (`x + (−x)` is `+0.0`, `+0.0 + (−0.0)` is
    ///   `+0.0`), and `x ± 0 == x` exactly for every other `x` — so adding a
    ///   signed zero never changes it;
    /// * the surviving terms are added in the same `(row, partner)` order.
    ///
    /// When either operand carries an `inf` or a `NaN` the dense loop runs
    /// instead, because `0 · ∞` and `0 · NaN` are `NaN` and must keep
    /// propagating exactly where they did. `jet::algebra::tests` gates the
    /// two paths against each other with `to_bits`.
    ///
    /// The zero test is made on every product rather than by a density
    /// threshold: routing more-than-half-dense right operands to a row-only
    /// loop was measured and REJECTED (the water cubic tensor 4-13 % slower,
    /// the NaCl-cell triple markedly slower), because the frozen functional's
    /// zeros are STRUCTURED — whole variable blocks — and the ascending
    /// partner list stops early on them. Only a right operand with no zero at
    /// all skips the partner list (it has nothing to skip).
    #[inline]
    pub(super) fn convolve_from(&self, rhs: &Self, first_row: usize) -> Self {
        if N >= SPARSE_MIN_COEFFICIENTS && all_finite(&self.c) && all_finite(&rhs.c) {
            self.convolve_sparse(rhs, first_row)
        } else {
            self.convolve_dense(rhs, first_row)
        }
    }

    /// The reference loop: every `(row, partner)` term, zero or not.
    #[inline]
    fn convolve_dense(&self, rhs: &Self, first_row: usize) -> Self {
        let product = Self::PRODUCT_REF;
        let partners = Self::PARTNERS_REF;
        let mut c = [0.0; N];
        for i in first_row..N {
            let ai = self.c[i];
            let row = &product[i];
            let bound = partners[i] as usize;
            for j in 0..bound {
                c[row[j] as usize] += ai * rhs.c[j];
            }
        }
        Self { c }
    }

    /// [`Self::convolve_dense`] over the non-zero rows of `self` and the
    /// non-zero partners of `rhs` only, in the same order. Callers guarantee
    /// both operands are finite (see [`Self::convolve_from`]).
    #[inline]
    fn convolve_sparse(&self, rhs: &Self, first_row: usize) -> Self {
        let product = Self::PRODUCT_REF;
        let partners = Self::PARTNERS_REF;
        // The non-zero partners of `rhs`, ascending, so the partner prefix
        // `0..bound` of a row is a prefix of this list too.
        let mut support = [0u16; N];
        let mut count = 0usize;
        for (j, value) in rhs.c.iter().enumerate() {
            if *value != 0.0 {
                support[count] = j as u16;
                count += 1;
            }
        }
        let support = &support[..count];
        let mut c = [0.0; N];
        let dense_partners = count == N;
        for i in first_row..N {
            let ai = self.c[i];
            if ai == 0.0 {
                continue;
            }
            let row = &product[i];
            let bound = partners[i] as usize;
            if dense_partners {
                // No zero partner to drop: the plain prefix loop, same terms,
                // same order, without the list's indirection.
                for j in 0..bound {
                    c[row[j] as usize] += ai * rhs.c[j];
                }
                continue;
            }
            for &j in support {
                let j = j as usize;
                if j >= bound {
                    break;
                }
                c[row[j] as usize] += ai * rhs.c[j];
            }
        }
        Self { c }
    }
}

// ---------------------------------------------------------------- Jet ∘ Jet

impl<const D: usize, const ORDER: usize, const N: usize> AddAssign for Jet<D, ORDER, N> {
    #[inline]
    fn add_assign(&mut self, rhs: Self) {
        for i in 0..N {
            self.c[i] += rhs.c[i];
        }
    }
}

impl<const D: usize, const ORDER: usize, const N: usize> SubAssign for Jet<D, ORDER, N> {
    #[inline]
    fn sub_assign(&mut self, rhs: Self) {
        for i in 0..N {
            self.c[i] -= rhs.c[i];
        }
    }
}

impl<const D: usize, const ORDER: usize, const N: usize> MulAssign for Jet<D, ORDER, N> {
    #[inline]
    fn mul_assign(&mut self, rhs: Self) {
        *self = self.convolve_from(&rhs, 0);
    }
}

impl<const D: usize, const ORDER: usize, const N: usize> DivAssign for Jet<D, ORDER, N> {
    /// See [`Div`]: the value slot is the direct quotient.
    #[inline]
    fn div_assign(&mut self, rhs: Self) {
        let value = self.c[0] / rhs.c[0];
        *self = self.convolve_from(&rhs.recip(), 0);
        self.c[0] = value;
    }
}

impl<const D: usize, const ORDER: usize, const N: usize> Add for Jet<D, ORDER, N> {
    type Output = Self;
    #[inline]
    fn add(mut self, rhs: Self) -> Self {
        self += rhs;
        self
    }
}

impl<const D: usize, const ORDER: usize, const N: usize> Sub for Jet<D, ORDER, N> {
    type Output = Self;
    #[inline]
    fn sub(mut self, rhs: Self) -> Self {
        self -= rhs;
        self
    }
}

impl<const D: usize, const ORDER: usize, const N: usize> Mul for Jet<D, ORDER, N> {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: Self) -> Self {
        self.convolve_from(&rhs, 0)
    }
}

impl<const D: usize, const ORDER: usize, const N: usize> Div for Jet<D, ORDER, N> {
    type Output = Self;
    /// `a / b = a * b.recip()` for the DERIVATIVE coefficients; the VALUE
    /// slot is the direct quotient `a₀ / b₀` (one rounding), not
    /// `a₀ · (1/b₀)` (two roundings). With that, the value coefficient of a
    /// genericized kernel reproduces its `f64` expression bit for bit through
    /// divisions too — the Route-A seed gate measured a 1-ulp drift of the
    /// q-vSZP normalization (`raw / √(rawᵀ M raw)`) before this, and the generic EEQ-BC value path
    /// EEQ gate counted the reciprocal's rounding in ulp. The derivative
    /// coefficients carry `1/b₀` factors either way (design §1.2: the f64
    /// instantiation never sees `recip`).
    #[inline]
    fn div(self, rhs: Self) -> Self {
        let mut out = self.convolve_from(&rhs.recip(), 0);
        out.c[0] = self.c[0] / rhs.c[0];
        out
    }
}

impl<const D: usize, const ORDER: usize, const N: usize> Neg for Jet<D, ORDER, N> {
    type Output = Self;
    #[inline]
    fn neg(mut self) -> Self {
        for i in 0..N {
            self.c[i] = -self.c[i];
        }
        self
    }
}

// ---------------------------------------------------------------- Jet ∘ f64

impl<const D: usize, const ORDER: usize, const N: usize> AddAssign<f64> for Jet<D, ORDER, N> {
    #[inline]
    fn add_assign(&mut self, rhs: f64) {
        self.c[0] += rhs;
    }
}

impl<const D: usize, const ORDER: usize, const N: usize> SubAssign<f64> for Jet<D, ORDER, N> {
    #[inline]
    fn sub_assign(&mut self, rhs: f64) {
        self.c[0] -= rhs;
    }
}

impl<const D: usize, const ORDER: usize, const N: usize> MulAssign<f64> for Jet<D, ORDER, N> {
    #[inline]
    fn mul_assign(&mut self, rhs: f64) {
        for i in 0..N {
            self.c[i] *= rhs;
        }
    }
}

impl<const D: usize, const ORDER: usize, const N: usize> DivAssign<f64> for Jet<D, ORDER, N> {
    /// Coefficient-wise division by the scalar (a true division, not a
    /// multiplication by the reciprocal).
    #[inline]
    fn div_assign(&mut self, rhs: f64) {
        for i in 0..N {
            self.c[i] /= rhs;
        }
    }
}

impl<const D: usize, const ORDER: usize, const N: usize> Add<f64> for Jet<D, ORDER, N> {
    type Output = Self;
    #[inline]
    fn add(mut self, rhs: f64) -> Self {
        self += rhs;
        self
    }
}

impl<const D: usize, const ORDER: usize, const N: usize> Sub<f64> for Jet<D, ORDER, N> {
    type Output = Self;
    #[inline]
    fn sub(mut self, rhs: f64) -> Self {
        self -= rhs;
        self
    }
}

impl<const D: usize, const ORDER: usize, const N: usize> Mul<f64> for Jet<D, ORDER, N> {
    type Output = Self;
    #[inline]
    fn mul(mut self, rhs: f64) -> Self {
        self *= rhs;
        self
    }
}

impl<const D: usize, const ORDER: usize, const N: usize> Div<f64> for Jet<D, ORDER, N> {
    type Output = Self;
    #[inline]
    fn div(mut self, rhs: f64) -> Self {
        self /= rhs;
        self
    }
}

// ---------------------------------------------------------------- f64 ∘ Jet

impl<const D: usize, const ORDER: usize, const N: usize> Add<Jet<D, ORDER, N>> for f64 {
    type Output = Jet<D, ORDER, N>;
    #[inline]
    fn add(self, mut rhs: Jet<D, ORDER, N>) -> Jet<D, ORDER, N> {
        // Operands swapped relative to `self + rhs.c[0]`: bit-identical for
        // every non-NaN pair, and design §1.2 allows commuting a single binary
        // operation (it forbids re-association, not commutation).
        rhs.c[0] += self;
        rhs
    }
}

impl<const D: usize, const ORDER: usize, const N: usize> Sub<Jet<D, ORDER, N>> for f64 {
    type Output = Jet<D, ORDER, N>;
    /// `k - x`: value `k - x0`, every derivative coefficient negated.
    #[inline]
    fn sub(self, rhs: Jet<D, ORDER, N>) -> Jet<D, ORDER, N> {
        let mut out = -rhs;
        out.c[0] = self - rhs.c[0];
        out
    }
}

impl<const D: usize, const ORDER: usize, const N: usize> Mul<Jet<D, ORDER, N>> for f64 {
    type Output = Jet<D, ORDER, N>;
    #[inline]
    fn mul(self, mut rhs: Jet<D, ORDER, N>) -> Jet<D, ORDER, N> {
        // Commuted as in `Add`: bit-identical, and it is the scalar
        // `MulAssign` the compiler already vectorizes.
        for i in 0..N {
            rhs.c[i] *= self;
        }
        rhs
    }
}

impl<const D: usize, const ORDER: usize, const N: usize> Div<Jet<D, ORDER, N>> for f64 {
    type Output = Jet<D, ORDER, N>;
    /// `k / x = x.recip() * k` (nilpotent-Horner reciprocal, then scaled) for
    /// the derivative coefficients; the value slot is the direct quotient
    /// `k / x₀` (see [`Div`] for `Jet / Jet`).
    #[inline]
    fn div(self, rhs: Jet<D, ORDER, N>) -> Jet<D, ORDER, N> {
        let mut out = Mul::mul(rhs.recip(), self);
        out.c[0] = self / rhs.c[0];
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// xorshift64*: a deterministic stream, no dependency.
    struct Stream(u64);

    impl Stream {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 >> 12;
            self.0 ^= self.0 << 25;
            self.0 ^= self.0 >> 27;
            self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
        }

        /// A coefficient drawn from a mix that exercises every case the
        /// exactness argument names: exact `+0.0` and `-0.0`, ordinary
        /// values of both signs over many decades, and subnormal-scale
        /// values whose products underflow to a signed zero while BOTH
        /// factors are non-zero (those terms must NOT be skipped).
        fn coefficient(&mut self, zero_fraction: u64) -> f64 {
            let draw = self.next();
            if draw % 100 < zero_fraction {
                return if draw & (1 << 40) == 0 { 0.0 } else { -0.0 };
            }
            let mantissa = ((draw >> 11) as f64) / ((1u64 << 53) as f64) - 0.5;
            match (draw >> 8) % 8 {
                0 => mantissa * 1.0e-160,
                1 => mantissa * 1.0e160,
                2 => mantissa * 1.0e-12,
                _ => mantissa * 3.0,
            }
        }

        fn jet<const D: usize, const O: usize, const N: usize>(
            &mut self,
            zero_fraction: u64,
        ) -> Jet<D, O, N> {
            let mut c = [0.0; N];
            for value in c.iter_mut() {
                *value = self.coefficient(zero_fraction);
            }
            Jet::from_taylor(c)
        }
    }

    fn assert_bitwise<const D: usize, const O: usize, const N: usize>(
        label: &str,
        dense: &Jet<D, O, N>,
        actual: &Jet<D, O, N>,
    ) {
        for (k, (expected, got)) in dense.c.iter().zip(actual.c.iter()).enumerate() {
            assert_eq!(
                expected.to_bits(),
                got.to_bits(),
                "{label}: coefficient {k} moved: dense {expected:e} ({:#018x}) vs {got:e} ({:#018x})",
                expected.to_bits(),
                got.to_bits()
            );
        }
    }

    /// The sparse convolution is the dense one, bit for bit, on finite
    /// operands of every sparsity from fully dense to a single coefficient,
    /// for both entry rows the engine uses (`0`: a product, `1`: the
    /// nilpotent Horner step).
    fn sparse_is_dense<const D: usize, const O: usize, const N: usize>(label: &str) {
        let mut stream = Stream(0x9e37_79b9_7f4a_7c15 ^ N as u64);
        let mut skipped_somewhere = false;
        for zero_fraction in [0, 30, 60, 80, 95, 100] {
            for _ in 0..40 {
                let a = stream.jet::<D, O, N>(zero_fraction);
                let b = stream.jet::<D, O, N>(zero_fraction);
                for first_row in [0, 1] {
                    let dense = a.convolve_dense(&b, first_row);
                    let sparse = a.convolve_sparse(&b, first_row);
                    assert_bitwise(label, &dense, &sparse);
                    // The public entry must take the sparse path here.
                    assert_bitwise(label, &dense, &a.convolve_from(&b, first_row));
                    skipped_somewhere |= a.c.contains(&0.0) || b.c.contains(&0.0);
                }
            }
        }
        // A constant times a sparse Jet, and a sparse Jet times a constant:
        // the two shapes `compose`'s first Horner step and every
        // `constant * geometry` product produce.
        for _ in 0..40 {
            let mut constant = [0.0; N];
            constant[0] = stream.coefficient(0);
            let constant = Jet::<D, O, N>::from_taylor(constant);
            let sparse = stream.jet::<D, O, N>(70);
            for first_row in [0, 1] {
                assert_bitwise(
                    label,
                    &sparse.convolve_dense(&constant, first_row),
                    &sparse.convolve_sparse(&constant, first_row),
                );
                assert_bitwise(
                    label,
                    &constant.convolve_dense(&sparse, first_row),
                    &constant.convolve_sparse(&sparse, first_row),
                );
            }
        }
        assert!(
            skipped_somewhere,
            "{label}: no operand ever had a zero to skip"
        );
    }

    #[test]
    fn the_sparse_convolution_is_the_dense_one_bit_for_bit() {
        sparse_is_dense::<3, 3, 20>("Jet<3,3,20>");
        sparse_is_dense::<6, 2, 28>("Jet<6,2,28>");
        sparse_is_dense::<4, 4, 70>("Jet<4,4,70>");
        sparse_is_dense::<6, 3, 84>("Jet<6,3,84>");
        sparse_is_dense::<6, 4, 210>("Jet<6,4,210>");
    }

    /// TIMING PROBE (not a gate): nanoseconds per product of the dense and
    /// the zero-skipping convolution over the operand shapes the engine
    /// produces, so the `SPARSE_MIN_COEFFICIENTS` threshold is a measurement.
    /// Run with `--ignored --nocapture`.
    #[test]
    #[ignore = "timing probe; run explicitly"]
    fn timing_probe_sparse_versus_dense_convolution() {
        fn probe<const D: usize, const O: usize, const N: usize>(label: &str, zeros: u64) {
            let mut stream = Stream(0x1234_5678_9abc_def1 ^ zeros ^ N as u64);
            let operands: Vec<(Jet<D, O, N>, Jet<D, O, N>)> = (0..256)
                .map(|_| (stream.jet::<D, O, N>(zeros), stream.jet::<D, O, N>(zeros)))
                .collect();
            let rounds = 20_000_000 / (N * N).max(1);
            // 0 = the dense loop, 1 = the zero-skipping loop called directly
            // (whatever the threshold), 2 = the public entry.
            let time = |route: u8| {
                let start = std::time::Instant::now();
                let mut sink = 0.0;
                for round in 0..rounds {
                    let (a, b) = &operands[round % operands.len()];
                    let c = match route {
                        0 => a.convolve_dense(b, 0),
                        1 => a.convolve_sparse(b, 0),
                        _ => a.convolve_from(b, 0),
                    };
                    sink += c.c[N - 1];
                }
                std::hint::black_box(sink);
                start.elapsed().as_secs_f64() * 1.0e9 / rounds as f64
            };
            let (dense, sparse, entry) = (time(0), time(1), time(2));
            eprintln!(
                "{label} zeros {zeros:>3}%: dense {dense:8.1} ns, sparse {sparse:8.1} ns, entry \
                 {entry:8.1} ns, dense/entry {:.2}",
                dense / entry
            );
        }
        for zeros in [0, 50, 76, 90, 99] {
            probe::<3, 1, 4>("Jet<3,1,4>  ", zeros);
            probe::<2, 2, 6>("Jet<2,2,6>  ", zeros);
            probe::<3, 2, 10>("Jet<3,2,10> ", zeros);
            probe::<6, 2, 28>("Jet<6,2,28> ", zeros);
            probe::<3, 3, 20>("Jet<3,3,20> ", zeros);
            probe::<4, 4, 70>("Jet<4,4,70> ", zeros);
            probe::<6, 3, 84>("Jet<6,3,84> ", zeros);
            probe::<6, 4, 210>("Jet<6,4,210>", zeros);
        }
    }

    /// A non-finite operand keeps the dense loop, so `0 · ∞` and `0 · NaN`
    /// still produce the `NaN`s they produced before the sparse path existed
    /// — the solver-divergence rule forbids a skip that would mask one.
    #[test]
    fn a_non_finite_operand_keeps_every_nan_the_dense_loop_makes() {
        let mut stream = Stream(0x5151_7a7a_1234_9876);
        // Cases whose dense product carries a non-finite coefficient — the
        // gate is vacuous unless some do. (Not all can: at `first_row = 1`
        // row 0 of the left factor never enters, so a poison placed there, or
        // in a right coefficient only row 0 reaches, is absent from the dense
        // product as well, and must be absent from the entry's.)
        let mut poisoned = 0usize;
        for poison in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            for slot in [0usize, 1, 7, 83] {
                let mut a = stream.jet::<6, 3, 84>(80);
                let b = stream.jet::<6, 3, 84>(80);
                a.c[slot] = poison;
                for (left, right) in [(a, b), (b, a)] {
                    for first_row in [0, 1] {
                        let dense = left.convolve_dense(&right, first_row);
                        let entry = left.convolve_from(&right, first_row);
                        assert_bitwise("non-finite", &dense, &entry);
                        if dense.c.iter().any(|value| !value.is_finite()) {
                            poisoned += 1;
                        }
                    }
                }
            }
        }
        assert!(
            poisoned >= 30,
            "only {poisoned} of 48 products carried the poison; the gate lost its non-finite cases"
        );
    }
}
