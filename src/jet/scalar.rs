// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! The [`Scalar`] trait (design §1.2): the arithmetic-plus-elementary-function
//! surface that value-path kernels are genericized over, implemented by `f64`
//! (pure forwarding, zero cost) and by every [`Jet`] instantiation.
//!
//! # f64 zero-cost contract (bit parity)
//! `impl Scalar for f64` forwards every method with `#[inline(always)]` to
//! the exact std / `crate::formula::special` call the hand-written kernels use
//! today, so a genericized body instantiated at `f64` compiles to the same
//! instruction sequence as before. The bit-identity rule for the genericized
//! bodies themselves (design §1.2 item 2): keep the operation sequence
//! literally — parenthesization, left-to-right association, `powi` vs `x*x`,
//! `2.0*x`, iterator `sum` shapes, literals; swapping the operands of a single
//! commutative binary operation is allowed, re-association is not; forbidden:
//! `mul_add`, `recip`, `hypot`, `powi ↔ powf`, accumulation-order changes,
//! `PI.sqrt() ↔ SQRT_PI`. In particular `1.0 / x` must stay `1.0 / x` in the
//! generic body: only the Jet instantiation turns it into `x.recip()`.
//!
//! # Branches and kinks (design §1.2 items 3–5)
//! Branch on `T::value()` compared with `f64` constants (same boolean at
//! `f64`). Numerical guards (`r <= 1e-14` and the like) are constant
//! branches — derivative zero — the same piecewise definition the existing
//! finite-difference gates see. Model-derived kinks (Born region edge C¹,
//! SASA smoothing C¹, `cn.max(0)`, logistic tail `|x| > 50`) return the
//! one-sided derivative through [`Scalar::abs`], [`Scalar::max_f64`] and
//! [`Scalar::min_f64`]; gate fixtures must keep a margin from every kink and
//! the call sites of these three methods are allow-listed by a grep audit
//! test (a later stage, not part of the Jet foundation/the Jet cross engine).
//!
//! # `f64 op T` and the where-clause
//! Rust does not imply a trait's `where f64: …` clause at use sites, so a
//! generic kernel that writes `0.5 * x`, `1.0 - x` or `k / r` with the `f64`
//! on the left needs `where f64: LhsOps<T>` in its own signature. Every
//! `Scalar` implementor satisfies [`LhsOps`], so the bound costs nothing.

use std::fmt::Debug;
use std::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};

use super::Jet;
use crate::formula::special;

/// Bound bundle for the four `f64 op T` operators; restate it as
/// `where f64: LhsOps<T>` on generic kernels that put an `f64` literal on the
/// left of a binary operation.
pub trait LhsOps<T>:
    Add<T, Output = T> + Sub<T, Output = T> + Mul<T, Output = T> + Div<T, Output = T>
{
}

impl<T> LhsOps<T> for f64 where
    f64: Add<T, Output = T> + Sub<T, Output = T> + Mul<T, Output = T> + Div<T, Output = T>
{
}

/// Scalar type of a value-path kernel: `f64` or a [`Jet`].
///
/// See the [module documentation](self) for the forwarding contract and the
/// kink rule.
pub trait Scalar:
    Copy
    + Debug
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Neg<Output = Self>
    + AddAssign
    + SubAssign
    + MulAssign
    + DivAssign
    + Add<f64, Output = Self>
    + Sub<f64, Output = Self>
    + Mul<f64, Output = Self>
    + Div<f64, Output = Self>
    + AddAssign<f64>
    + SubAssign<f64>
    + MulAssign<f64>
    + DivAssign<f64>
where
    f64: LhsOps<Self>,
{
    /// The constant `v` (derivative coefficients zero).
    fn from_f64(v: f64) -> Self;
    /// The underlying `f64` value (the base-point value of a Jet).
    fn value(self) -> f64;

    fn sqrt(self) -> Self;
    fn cbrt(self) -> Self;
    fn exp(self) -> Self;
    fn ln(self) -> Self;
    fn ln_1p(self) -> Self;
    fn powi(self, n: i32) -> Self;
    fn powf(self, p: f64) -> Self;
    fn erf(self) -> Self;
    fn erfc(self) -> Self;
    fn tanh(self) -> Self;
    fn cosh(self) -> Self;
    fn sinh(self) -> Self;
    fn sin(self) -> Self;
    fn cos(self) -> Self;

    /// Value-sign select: `-self` when `value() < 0`, else `self` (one-sided
    /// derivative at zero). Audited call site (kink rule).
    ///
    /// The two impls agree on every input EXCEPT the sign of a zero:
    /// `f64::abs(-0.0)` is `+0.0`, while a Jet whose value is `-0.0` is
    /// returned unchanged (value `-0.0`). Nothing downstream may branch on
    /// `is_sign_negative` or divide by `x.abs()` at an exact zero; a
    /// genericized kernel that does is outside the bit-parity contract.
    fn abs(self) -> Self;
    /// `if value() > c { self } else { constant(c) }` — one-sided at the
    /// kink, matching `f64::max` for every non-NaN input. Audited call site.
    fn max_f64(self, c: f64) -> Self;
    /// `if value() < c { self } else { constant(c) }` — one-sided at the
    /// kink, matching `f64::min` for every non-NaN input. Audited call site.
    fn min_f64(self, c: f64) -> Self;
}

impl Scalar for f64 {
    #[inline(always)]
    fn from_f64(v: f64) -> f64 {
        v
    }
    #[inline(always)]
    fn value(self) -> f64 {
        self
    }
    #[inline(always)]
    fn sqrt(self) -> f64 {
        f64::sqrt(self)
    }
    #[inline(always)]
    fn cbrt(self) -> f64 {
        f64::cbrt(self)
    }
    #[inline(always)]
    fn exp(self) -> f64 {
        f64::exp(self)
    }
    #[inline(always)]
    fn ln(self) -> f64 {
        f64::ln(self)
    }
    #[inline(always)]
    fn ln_1p(self) -> f64 {
        f64::ln_1p(self)
    }
    #[inline(always)]
    fn powi(self, n: i32) -> f64 {
        f64::powi(self, n)
    }
    #[inline(always)]
    fn powf(self, p: f64) -> f64 {
        f64::powf(self, p)
    }
    #[inline(always)]
    fn erf(self) -> f64 {
        special::erf(self)
    }
    #[inline(always)]
    fn erfc(self) -> f64 {
        special::erfc(self)
    }
    #[inline(always)]
    fn tanh(self) -> f64 {
        f64::tanh(self)
    }
    #[inline(always)]
    fn cosh(self) -> f64 {
        f64::cosh(self)
    }
    #[inline(always)]
    fn sinh(self) -> f64 {
        f64::sinh(self)
    }
    #[inline(always)]
    fn sin(self) -> f64 {
        f64::sin(self)
    }
    #[inline(always)]
    fn cos(self) -> f64 {
        f64::cos(self)
    }
    #[inline(always)]
    fn abs(self) -> f64 {
        f64::abs(self)
    }
    #[inline(always)]
    fn max_f64(self, c: f64) -> f64 {
        f64::max(self, c)
    }
    #[inline(always)]
    fn min_f64(self, c: f64) -> f64 {
        f64::min(self, c)
    }
}

impl<const D: usize, const ORDER: usize, const N: usize> Scalar for Jet<D, ORDER, N> {
    #[inline]
    fn from_f64(v: f64) -> Self {
        Self::constant(v)
    }
    #[inline]
    fn value(self) -> f64 {
        Jet::value(self)
    }
    #[inline]
    fn sqrt(self) -> Self {
        Jet::sqrt(self)
    }
    #[inline]
    fn cbrt(self) -> Self {
        Jet::cbrt(self)
    }
    #[inline]
    fn exp(self) -> Self {
        Jet::exp(self)
    }
    #[inline]
    fn ln(self) -> Self {
        Jet::ln(self)
    }
    #[inline]
    fn ln_1p(self) -> Self {
        Jet::ln_1p(self)
    }
    #[inline]
    fn powi(self, n: i32) -> Self {
        Jet::powi(self, n)
    }
    #[inline]
    fn powf(self, p: f64) -> Self {
        Jet::powf(self, p)
    }
    #[inline]
    fn erf(self) -> Self {
        Jet::erf(self)
    }
    #[inline]
    fn erfc(self) -> Self {
        Jet::erfc(self)
    }
    #[inline]
    fn tanh(self) -> Self {
        Jet::tanh(self)
    }
    #[inline]
    fn cosh(self) -> Self {
        Jet::cosh(self)
    }
    #[inline]
    fn sinh(self) -> Self {
        Jet::sinh(self)
    }
    #[inline]
    fn sin(self) -> Self {
        Jet::sin(self)
    }
    #[inline]
    fn cos(self) -> Self {
        Jet::cos(self)
    }
    #[inline]
    fn abs(self) -> Self {
        if self.value() < 0.0 { -self } else { self }
    }
    #[inline]
    fn max_f64(self, c: f64) -> Self {
        if self.value() > c {
            self
        } else {
            Self::constant(c)
        }
    }
    #[inline]
    fn min_f64(self, c: f64) -> Self {
        if self.value() < c {
            self
        } else {
            Self::constant(c)
        }
    }
}
