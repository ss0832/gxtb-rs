// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Independent cross engine for the Jet tests (design §1.1 / §1.6(a)): nested
//! first-order dual numbers.
//!
//! `Dual<T>` is `(v, dv)` with the chain rule `g(v, dv) = (g(v), g'(v)·dv)`;
//! nesting four levels, `Dual<Dual<Dual<Dual<f64>>>>`, carries every mixed
//! partial in which each of four directions appears at most once, and one
//! evaluation delivers all sixteen subsets. Nothing here shares code with the
//! Jet algebra: products use the Leibniz rule, quotients the quotient rule,
//! and each elementary function only needs `g'` expressed in the same
//! function set (`exp' = exp`, `ln' = recip`, `erf' = (2/√π)·exp(−x²)`, …).
//!
//! `Dual<T>` implements [`Scalar`], so a composite function written once as
//! `fn f<T: Scalar>(…) -> T` runs unchanged on a Jet and on the nested dual.
//!
//! # Why every impl repeats `where f64: LhsOps<T>`
//! [`Scalar`] carries `where f64: LhsOps<Self>`, and Rust elaborates only
//! `Self: Trait` bounds into implied bounds — a where clause whose *subject*
//! is `f64` is not implied by `T: Scalar` at a use site. Each impl below
//! therefore restates it, exactly as the [`scalar`](super::scalar) module
//! documentation tells genericized kernels to do.
//!
//! # Why the four `f64 op Dual` impls are written out per nesting level
//! A blanket `impl<T: Scalar> Mul<Dual<T>> for f64` would have to carry
//! `where f64: LhsOps<T>`, and [`LhsOps`] has exactly one (blanket)
//! implementation. The solver therefore follows an unresolved
//! `f64: Mul<?T>` — every `0.5 * x` in the crate's test build has one for a
//! moment — deterministically into `f64: LhsOps<?U>` → `f64: Add<?U>` →
//! `Dual<?V>` → …, and overflows the recursion limit in *unrelated* modules
//! (it did: `hessian::frozen`). The concrete per-level impls emitted by
//! `impl_f64_lhs!` carry no where clause at all, so an unresolved
//! `f64: Mul<?T>` simply stays ambiguous until the type is known. Four
//! nesting levels is exactly what the 4-direction cross check needs; adding
//! a fifth is one more macro line.

use std::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};

use super::{LhsOps, Scalar};
use crate::formula::special::SQRT_PI;

/// First-order dual number over `T`.
#[derive(Clone, Copy, Debug)]
pub(super) struct Dual<T> {
    pub(super) re: T,
    pub(super) du: T,
}

/// One nesting level: `∂/∂x_0`.
pub(super) type Dual1 = Dual<f64>;
/// Two nesting levels.
pub(super) type Dual2 = Dual<Dual1>;
/// Three nesting levels.
pub(super) type Dual3 = Dual<Dual2>;
/// Four nesting levels: all sixteen subsets of four directions.
pub(super) type Dual4 = Dual<Dual3>;

/// Seeding and read-out through the nesting levels.
pub(super) trait Nested: Scalar
where
    f64: LhsOps<Self>,
{
    /// The variable whose unit tangent sits at nesting `level` (0 = outermost).
    fn seed(v: f64, level: usize) -> Self;
    /// The component selected by `mask`: bit `l` set means "take the tangent
    /// at level `l`", so `component(0b1011)` is `∂³/∂x_0∂x_1∂x_3`.
    fn component(self, mask: u32) -> f64;
}

impl Nested for f64 {
    fn seed(v: f64, _level: usize) -> f64 {
        v
    }
    fn component(self, _mask: u32) -> f64 {
        self
    }
}

impl<T: Nested> Nested for Dual<T>
where
    f64: LhsOps<T> + LhsOps<Dual<T>>,
{
    fn seed(v: f64, level: usize) -> Self {
        if level == 0 {
            Dual {
                re: T::from_f64(v),
                du: T::from_f64(1.0),
            }
        } else {
            Dual {
                re: T::seed(v, level - 1),
                du: T::from_f64(0.0),
            }
        }
    }
    fn component(self, mask: u32) -> f64 {
        if mask & 1 == 1 {
            self.du.component(mask >> 1)
        } else {
            self.re.component(mask >> 1)
        }
    }
}

impl<T: Scalar> Dual<T>
where
    f64: LhsOps<T>,
{
    /// Chain rule: `(g(v), g'(v)·dv)`.
    fn chain(self, value: T, slope: T) -> Self {
        Dual {
            re: value,
            du: slope * self.du,
        }
    }
}

impl<T: Scalar> Add for Dual<T>
where
    f64: LhsOps<T>,
{
    type Output = Self;
    fn add(self, rhs: Self) -> Self {
        Dual {
            re: self.re + rhs.re,
            du: self.du + rhs.du,
        }
    }
}

impl<T: Scalar> Sub for Dual<T>
where
    f64: LhsOps<T>,
{
    type Output = Self;
    fn sub(self, rhs: Self) -> Self {
        Dual {
            re: self.re - rhs.re,
            du: self.du - rhs.du,
        }
    }
}

impl<T: Scalar> Mul for Dual<T>
where
    f64: LhsOps<T>,
{
    type Output = Self;
    fn mul(self, rhs: Self) -> Self {
        Dual {
            re: self.re * rhs.re,
            du: self.re * rhs.du + self.du * rhs.re,
        }
    }
}

impl<T: Scalar> Div for Dual<T>
where
    f64: LhsOps<T>,
{
    type Output = Self;
    fn div(self, rhs: Self) -> Self {
        Dual {
            re: self.re / rhs.re,
            du: (self.du * rhs.re - self.re * rhs.du) / (rhs.re * rhs.re),
        }
    }
}

impl<T: Scalar> Neg for Dual<T>
where
    f64: LhsOps<T>,
{
    type Output = Self;
    fn neg(self) -> Self {
        Dual {
            re: -self.re,
            du: -self.du,
        }
    }
}

impl<T: Scalar> AddAssign for Dual<T>
where
    f64: LhsOps<T>,
{
    fn add_assign(&mut self, rhs: Self) {
        *self = *self + rhs;
    }
}
impl<T: Scalar> SubAssign for Dual<T>
where
    f64: LhsOps<T>,
{
    fn sub_assign(&mut self, rhs: Self) {
        *self = *self - rhs;
    }
}
impl<T: Scalar> MulAssign for Dual<T>
where
    f64: LhsOps<T>,
{
    fn mul_assign(&mut self, rhs: Self) {
        *self = *self * rhs;
    }
}
impl<T: Scalar> DivAssign for Dual<T>
where
    f64: LhsOps<T>,
{
    fn div_assign(&mut self, rhs: Self) {
        *self = *self / rhs;
    }
}

impl<T: Scalar> Add<f64> for Dual<T>
where
    f64: LhsOps<T>,
{
    type Output = Self;
    fn add(self, rhs: f64) -> Self {
        Dual {
            re: self.re + rhs,
            du: self.du,
        }
    }
}
impl<T: Scalar> Sub<f64> for Dual<T>
where
    f64: LhsOps<T>,
{
    type Output = Self;
    fn sub(self, rhs: f64) -> Self {
        Dual {
            re: self.re - rhs,
            du: self.du,
        }
    }
}
impl<T: Scalar> Mul<f64> for Dual<T>
where
    f64: LhsOps<T>,
{
    type Output = Self;
    fn mul(self, rhs: f64) -> Self {
        Dual {
            re: self.re * rhs,
            du: self.du * rhs,
        }
    }
}
impl<T: Scalar> Div<f64> for Dual<T>
where
    f64: LhsOps<T>,
{
    type Output = Self;
    fn div(self, rhs: f64) -> Self {
        Dual {
            re: self.re / rhs,
            du: self.du / rhs,
        }
    }
}
impl<T: Scalar> AddAssign<f64> for Dual<T>
where
    f64: LhsOps<T>,
{
    fn add_assign(&mut self, rhs: f64) {
        *self = *self + rhs;
    }
}
impl<T: Scalar> SubAssign<f64> for Dual<T>
where
    f64: LhsOps<T>,
{
    fn sub_assign(&mut self, rhs: f64) {
        *self = *self - rhs;
    }
}
impl<T: Scalar> MulAssign<f64> for Dual<T>
where
    f64: LhsOps<T>,
{
    fn mul_assign(&mut self, rhs: f64) {
        *self = *self * rhs;
    }
}
impl<T: Scalar> DivAssign<f64> for Dual<T>
where
    f64: LhsOps<T>,
{
    fn div_assign(&mut self, rhs: f64) {
        *self = *self / rhs;
    }
}

/// `k / (v + du·ε) = k/v − (k/v²)·du`, the quotient rule with a constant
/// numerator. Written once here so the per-level `Div` impls below stay one
/// line each.
fn scalar_over_dual<T: Scalar>(k: f64, d: Dual<T>) -> Dual<T>
where
    f64: LhsOps<T>,
{
    Dual {
        re: k / d.re,
        du: -(k * d.du) / (d.re * d.re),
    }
}

/// The four `f64 op Dual<…>` operators for one concrete nesting level; see
/// the module header for why these are not a blanket impl.
macro_rules! impl_f64_lhs {
    ($t:ty) => {
        impl Add<$t> for f64 {
            type Output = $t;
            fn add(self, rhs: $t) -> $t {
                rhs + self
            }
        }
        impl Sub<$t> for f64 {
            type Output = $t;
            fn sub(self, rhs: $t) -> $t {
                -(rhs - self)
            }
        }
        impl Mul<$t> for f64 {
            type Output = $t;
            fn mul(self, rhs: $t) -> $t {
                rhs * self
            }
        }
        impl Div<$t> for f64 {
            type Output = $t;
            fn div(self, rhs: $t) -> $t {
                scalar_over_dual(self, rhs)
            }
        }
    };
}

impl_f64_lhs!(Dual1);
impl_f64_lhs!(Dual2);
impl_f64_lhs!(Dual3);
impl_f64_lhs!(Dual4);

impl<T: Scalar> Scalar for Dual<T>
where
    f64: LhsOps<T> + LhsOps<Dual<T>>,
{
    fn from_f64(v: f64) -> Self {
        Dual {
            re: T::from_f64(v),
            du: T::from_f64(0.0),
        }
    }
    fn value(self) -> f64 {
        self.re.value()
    }
    fn sqrt(self) -> Self {
        let s = self.re.sqrt();
        self.chain(s, T::from_f64(0.5) / s)
    }
    fn cbrt(self) -> Self {
        let c = self.re.cbrt();
        self.chain(c, c / self.re / 3.0)
    }
    fn exp(self) -> Self {
        let e = self.re.exp();
        self.chain(e, e)
    }
    fn ln(self) -> Self {
        self.chain(self.re.ln(), T::from_f64(1.0) / self.re)
    }
    fn ln_1p(self) -> Self {
        self.chain(self.re.ln_1p(), T::from_f64(1.0) / (self.re + 1.0))
    }
    fn powi(self, n: i32) -> Self {
        self.chain(self.re.powi(n), self.re.powi(n - 1) * f64::from(n))
    }
    fn powf(self, p: f64) -> Self {
        self.chain(self.re.powf(p), self.re.powf(p - 1.0) * p)
    }
    fn erf(self) -> Self {
        let gauss = (-(self.re * self.re)).exp() * (2.0 / SQRT_PI);
        self.chain(self.re.erf(), gauss)
    }
    fn erfc(self) -> Self {
        let gauss = (-(self.re * self.re)).exp() * (2.0 / SQRT_PI);
        self.chain(self.re.erfc(), -gauss)
    }
    fn tanh(self) -> Self {
        let t = self.re.tanh();
        self.chain(t, T::from_f64(1.0) - t * t)
    }
    fn cosh(self) -> Self {
        self.chain(self.re.cosh(), self.re.sinh())
    }
    fn sinh(self) -> Self {
        self.chain(self.re.sinh(), self.re.cosh())
    }
    fn sin(self) -> Self {
        self.chain(self.re.sin(), self.re.cos())
    }
    fn cos(self) -> Self {
        self.chain(self.re.cos(), -self.re.sin())
    }
    fn abs(self) -> Self {
        if self.value() < 0.0 { -self } else { self }
    }
    fn max_f64(self, c: f64) -> Self {
        if self.value() > c {
            self
        } else {
            <Self as Scalar>::from_f64(c)
        }
    }
    fn min_f64(self, c: f64) -> Self {
        if self.value() < c {
            self
        } else {
            <Self as Scalar>::from_f64(c)
        }
    }
}
