// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! [`ResponseScalar`] (design §2.1/§2.2): the FIELD the unified response solver
//! of the unified response solver is written over.
//!
//! The solver's unknown `U`, its density image `δP(U)` and the metric
//! `⟨X,Y⟩_g = Σ g_mn Re(conj(X_mn) Y_mn)` (`CONV-METRIC`, theory §2) are real
//! for every molecular/Γ perturbation and complex for a Bloch `(k+q, k)`
//! pair. design §2.1 fixes the rule as *"`ScalarKind` is per instance — a set of
//! all-real perturbations is monomorphized at `f64`, which is what keeps the Γ
//! results bit-identical"*, so the field has to be a trait implemented by BOTH
//! `f64` and the complex type the k-point layer already uses, and the solver
//! generic over it. It is NOT a numeric tower: the only operations here are
//! the ones the CG loop and the metric perform.
//!
//! # Relation to [`crate::jet::Scalar`]
//!
//! Different axis, different trait. `jet::Scalar` is the *differentiation*
//! field (`f64` or a Taylor `Jet`) carrying `exp`/`erf`/… for the frozen
//! integral kernels (design §1.2). `ResponseScalar` is the *arithmetic* field of
//! the response solve (`f64` or `c64`) and carries conjugation. A future
//! `JetC` (design §1.1) would implement both, which is exactly why they
//! are kept apart rather than merged.
//!
//! # f64 bit-parity contract
//!
//! `impl ResponseScalar for f64` is pure forwarding: `conj` is the identity,
//! `re` is the value, `im` is `+0.0`, and the provided
//! [`ResponseScalar::real_product`] reduces to the plain product `x * y` with
//! no extra rounding step. A CG loop instantiated at `f64` therefore executes
//! the same operation sequence as the hand-written `solve_cphf` it replaces,
//! which is what the unified response solver `U_generic == U_solve_cphf` bit-equality gate needs.

use std::fmt::Debug;
use std::ops::{Add, Mul, Neg, Sub};

use faer::c64;

/// Scalar field of a response solve: `f64` (molecular / Γ / any all-real
/// perturbation set) or [`c64`] (a Bloch `(k+q, k)` pair, `q ≠ 0`).
///
/// Deliberately minimal — addition, subtraction, multiplication, negation,
/// conjugation and the real/imaginary readout are everything the PCG loop and
/// the signed-occupation metric of design §2.2 need. Division is absent: the
/// only division in the solver is by the REAL Jacobi denominator
/// `max(|Δε|, floor)` and by the REAL CG coefficients, both of which are `f64`
/// by construction.
pub trait ResponseScalar:
    Copy
    + Debug
    + PartialEq
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Neg<Output = Self>
{
    /// Complex conjugate; the IDENTITY on `f64`.
    fn conj(self) -> Self;

    /// Real part.
    fn re(self) -> f64;

    /// Imaginary part; always `+0.0` on `f64`.
    fn im(self) -> f64;

    /// The real constant `v` (zero imaginary part).
    fn from_f64(v: f64) -> Self;

    /// The additive identity.
    fn zero() -> Self;

    /// `Re(conj(self) · other)` — ONE element of the signed-occupation metric
    /// `⟨X,Y⟩_g = Σ_s Σ_k w_k Σ_mn g_mn Re(conj(X_mn) Y_mn)` (`CONV-METRIC`,
    /// design §2.2 / theory §2), before the `g_mn w_k` weighting.
    ///
    /// At `f64` this is the bare product `self * other` (`conj` is the
    /// identity and `re` is the value), so the real instantiation adds no
    /// rounding step to the legacy inner product.
    fn real_product(self, other: Self) -> f64 {
        (self.conj() * other).re()
    }
}

impl ResponseScalar for f64 {
    #[inline(always)]
    fn conj(self) -> Self {
        self
    }
    #[inline(always)]
    fn re(self) -> f64 {
        self
    }
    #[inline(always)]
    fn im(self) -> f64 {
        0.0
    }
    #[inline(always)]
    fn from_f64(v: f64) -> Self {
        v
    }
    #[inline(always)]
    fn zero() -> Self {
        0.0
    }
}

impl ResponseScalar for c64 {
    #[inline(always)]
    fn conj(self) -> Self {
        // Written out rather than delegating to the inherent
        // `num_complex::Complex::conj`, so that the trait method cannot be
        // read as recursing into itself.
        c64::new(self.re, -self.im)
    }
    #[inline(always)]
    fn re(self) -> f64 {
        self.re
    }
    #[inline(always)]
    fn im(self) -> f64 {
        self.im
    }
    #[inline(always)]
    fn from_f64(v: f64) -> Self {
        c64::new(v, 0.0)
    }
    #[inline(always)]
    fn zero() -> Self {
        c64::new(0.0, 0.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A generic body instantiated at BOTH implementors: the point of the
    /// trait is that the unified response solver can be written once like this.
    fn round_trip<T: ResponseScalar>(v: f64) -> (f64, f64, f64) {
        let x = T::from_f64(v);
        let sum = x + T::zero() - T::zero();
        let neg = -sum;
        (neg.re(), neg.im(), x.conj().re())
    }

    #[test]
    fn f64_is_the_identity_field() {
        let (re, im, conj_re) = round_trip::<f64>(2.5);
        assert_eq!(re.to_bits(), (-2.5_f64).to_bits());
        assert_eq!(im.to_bits(), 0.0_f64.to_bits());
        assert_eq!(conj_re.to_bits(), 2.5_f64.to_bits());
        assert_eq!(<f64 as ResponseScalar>::zero().to_bits(), 0.0_f64.to_bits());
        // `conj` is the identity, not a sign flip, on the real field.
        assert_eq!(
            ResponseScalar::conj(-3.25_f64).to_bits(),
            (-3.25_f64).to_bits()
        );
    }

    #[test]
    fn c64_carries_the_conjugation() {
        let (re, im, conj_re) = round_trip::<c64>(2.5);
        assert_eq!(re.to_bits(), (-2.5_f64).to_bits());
        assert_eq!(im, 0.0);
        assert_eq!(conj_re.to_bits(), 2.5_f64.to_bits());
        let z = c64::new(1.5, -0.75);
        assert_eq!(ResponseScalar::conj(z), c64::new(1.5, 0.75));
        assert_eq!(z.re(), 1.5);
        assert_eq!(z.im(), -0.75);
        assert_eq!(<c64 as ResponseScalar>::zero(), c64::new(0.0, 0.0));
        assert_eq!(<c64 as ResponseScalar>::from_f64(4.0), c64::new(4.0, 0.0));
    }

    /// `real_product` IS the `CONV-METRIC` element `Re(conj(X) Y)`, and at
    /// `f64` it is bit-identically the bare product (no extra rounding).
    #[test]
    fn real_product_is_the_conv_metric_element() {
        let (x, y) = (0.1_f64, 0.3_f64);
        assert_eq!(x.real_product(y).to_bits(), (x * y).to_bits());

        let (a, b, c, d) = (1.25_f64, -0.5_f64, 2.0_f64, 0.75_f64);
        let (zx, zy) = (c64::new(a, b), c64::new(c, d));
        // Re[(a − ib)(c + id)] = ac + bd.
        assert_eq!(zx.real_product(zy), a * c + b * d);
        // Hermitian symmetry of the metric element.
        assert_eq!(zx.real_product(zy), zy.real_product(zx));
        // A real-valued c64 pair reproduces the f64 answer exactly.
        assert_eq!(
            <c64 as ResponseScalar>::from_f64(x)
                .real_product(<c64 as ResponseScalar>::from_f64(y))
                .to_bits(),
            (x * y).to_bits()
        );
    }
}
