// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Truncated multivariate Taylor polynomials (`Jet`) and the generic `Scalar`
//! trait the frozen-derivative engine is built on (the design §1 (the Jet derivative engine),
//! the Jet foundation/the Jet cross engine).
//!
//! # What a `Jet` is
//! [`Jet<D, ORDER, N>`](Jet) carries the Taylor expansion of a smooth scalar
//! function of `D` variables about a base point, truncated at total degree
//! `ORDER`:
//!
//! ```text
//! f(x0 + t) = Σ_{|α| ≤ ORDER} c_α t^α,     c_α = ∂^α f(x0) / α!    (CONV-TAYLOR)
//! ```
//!
//! `N = binom(D + ORDER, ORDER)` is the coefficient count. It is a separate
//! const parameter because `generic_const_exprs` is not available on stable
//! rustc; every constructor evaluates a compile-time assertion that pins
//! `N == ncoef(D, ORDER)`, so a mismatched instantiation fails to compile the
//! moment it is used. The aliases [`Jet1x4`] … [`Jet6x4`], [`Jet3x2`] carry
//! the correct `N`.
//!
//! Coefficients are stored in **Taylor normalization** (`c_α = ∂^α f / α!`)
//! in graded-lex order (see [`tables`] for the exact ordering). Arithmetic on
//! Taylor coefficients is the plain truncated convolution — no binomial
//! factors anywhere — which is why the internal normalization is Taylor's.
//! Consumers read **derivatives** through [`Jet::derivative`] (`α!·c_α`,
//! the mixed partial itself, CONV-DERIV). The raw-coefficient accessors
//! (`Jet::taylor`, `Jet::taylor_coefficients`) are `pub(crate)` from the Jet matrix builder
//! on (design §1.5): now that
//! [`builder`] exists, the assembly layers get their numbers from it, and
//! making `c_α` unreachable outside the engine turns "read the wrong
//! normalization" from a silent factor `α!` into a compile error.
//!
//! # Directional use
//! The intended production pattern seeds the inputs as `x0 + Σ_d t_d v_d`
//! ([`Jet::seeded`]) with one direction per Jet variable; the coefficient of
//! `t_1 t_2 t_3 t_4` in a `Jet4x4` is then the fourth mixed directional
//! derivative. Full small tensors (3⁴ pair blocks, 6⁴ elastic) are read out
//! symmetrically from `Jet3x4` / `Jet6x4`.
//!
//! # Elementary functions
//! Every elementary function goes through the nilpotent Horner scheme
//! (`elementary.rs`): with `f = f0 + δ` and `δ^{ORDER+1} = 0`,
//! `g(f) = g0 + δ·(g1 + δ·(g2/2 + δ·(g3/6 + δ·g4/24)))` where `g_k = g^{(k)}(f0)`
//! is a table of `f64` derivatives evaluated once at the base value.
//!
//! # Division semantics (read this before genericizing a kernel)
//! `a / b` on Jets is `a * b.recip()` for the derivative coefficients, and
//! `k / b` with an `f64` numerator is `b.recip() * k` — but the VALUE slot of
//! either is the direct quotient (`a₀ / b₀`, `k / b₀`), so a Jet's value
//! coefficient reproduces the `f64` expression it was genericized from bit
//! for bit through divisions as well (since an earlier change; before, the value went
//! through the reciprocal and drifted by up to an ulp per division). The
//! [`Scalar`] impl for `f64` keeps `1.0 / x` literally (§1.2 bit-parity rule
//! forbids `recip()` on the f64 path), so the f64 instantiation stays
//! bit-identical to the hand-written original.
//!
//! # Kink audit rule (design §1.2 item 5)
//! `abs`, `max_f64` and `min_f64` select by the *value* and return a
//! one-sided derivative at the kink. Model-derived kinks (Born region edges,
//! SASA smoothing, `cn.max(0)`, logistic tails) are therefore differentiated
//! one-sidedly; every call site of these three methods in genericized kernels
//! is tracked by an allow-list grep audit — `jet::kink_audit`, which LANDED
//! and is declared below, with the gates
//! `kink_call_sites_match_the_allow_list` and
//! `scanner_finds_generic_bodies_only`; this paragraph still called it "a
//! later stage" — and every gate fixture must keep a margin
//! from the kink.

pub mod builder;
pub mod gates;
pub mod linear;
pub mod scalar;
pub mod seed;
pub(crate) mod static_blocks;
pub mod tables;

mod algebra;
mod elementary;

#[cfg(test)]
mod alpb_slice;
#[cfg(test)]
mod charge_slice;
#[cfg(test)]
mod cpcm_slice;
#[cfg(test)]
mod dual;
#[cfg(test)]
mod eeq_slice;
#[cfg(test)]
mod first_slice;
#[cfg(test)]
mod kink_audit;
#[cfg(test)]
mod overlap_slice;
#[cfg(test)]
mod periodic_slice;
#[cfg(test)]
mod qvszp_slice;
#[cfg(test)]
mod tests;

pub use gates::{RichardsonError, RichardsonEstimate, richardson_arbitrated};
pub use scalar::{LhsOps, Scalar};

/// Which normalization a coefficient read out of a [`Jet`] carries
/// (design §1.5, `CONV-TAYLOR` / `CONV-DERIV`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Normalization {
    /// `c_α = ∂^α f / α!` — the Jet's internal storage. Algebra-level tests
    /// and the matrix builder's internals read this; assembly must not.
    Taylor,
    /// `α!·c_α = ∂^α f` — the mixed partial itself, the only normalization
    /// the assembly layer may consume. `∂²f/∂t_a²` is `2·c_{2e_a}`, and that
    /// factor 2 is exactly what went missing when a bare `f64` crossed the
    /// boundary.
    Derivative,
}

/// One coefficient read out of a [`Jet`], carrying its multi-index **and its
/// [`Normalization`]**.
///
/// This is the Jet foundation seed of the design §1.5 builder contract: the matrix builder
/// (the Jet matrix builder) hands out `Coefficient`s, and an assembly layer that only ever
/// calls [`Coefficient::derivative`] cannot be handed `c_α` where it expects
/// `∂^α f` — the wrong normalization is `None`, not a silently halved number.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Coefficient<const D: usize> {
    alpha: [u8; D],
    value: f64,
    normalization: Normalization,
}

impl<const D: usize> Coefficient<D> {
    /// The multi-index `α` this coefficient belongs to.
    #[inline]
    pub fn multi_index(&self) -> [u8; D] {
        self.alpha
    }

    /// Which normalization [`Coefficient::raw`] is in.
    #[inline]
    pub fn normalization(&self) -> Normalization {
        self.normalization
    }

    /// The mixed partial `∂^α f`, or `None` when this read-out is a Taylor
    /// coefficient. The assembly-facing accessor.
    #[inline]
    pub fn derivative(&self) -> Option<f64> {
        match self.normalization {
            Normalization::Derivative => Some(self.value),
            Normalization::Taylor => None,
        }
    }

    /// The Taylor coefficient `c_α`, or `None` when this read-out is already
    /// a derivative.
    ///
    /// `pub(crate)` since a compliance review: `jet` is a PUBLIC module,
    /// so a `pub` accessor here — paired with the then-`pub`
    /// `Jet::coefficient(&alpha, Normalization::Taylor)` — handed `c_α` to any
    /// caller outside the engine, which is exactly the `α!` boundary the
    /// `Coefficient` wrapper exists to police. Outside the engine the only
    /// read-out is [`Coefficient::derivative`]. Like [`Jet::taylor`], its only
    /// remaining call sites are the engine's own `#[cfg(test)]` slices, so the
    /// non-test build has none -- which is the point of the demotion.
    #[cfg_attr(not(test), allow(dead_code))]
    #[inline]
    pub(crate) fn taylor(&self) -> Option<f64> {
        match self.normalization {
            Normalization::Taylor => Some(self.value),
            Normalization::Derivative => None,
        }
    }

    /// The number in whatever normalization it carries — for code that has
    /// just checked [`Coefficient::normalization`] itself.
    #[inline]
    pub fn raw(&self) -> f64 {
        self.value
    }

    /// Tag an already-computed mixed partial `∂^α f` as a
    /// [`Normalization::Derivative`] read-out.
    ///
    /// The Jet matrix builder hands out `Coefficient`s from matrices it
    /// has already scattered, so it needs a constructor that does not go
    /// through a live [`Jet`]. There is deliberately NO `Taylor` counterpart:
    /// nothing outside the engine may manufacture a `c_α` read-out.
    #[inline]
    pub(crate) fn derivative_of(alpha: [u8; D], value: f64) -> Self {
        Self {
            alpha,
            value,
            normalization: Normalization::Derivative,
        }
    }
}

/// Truncated Taylor polynomial in `D` variables of total degree `≤ ORDER`
/// with `N = binom(D + ORDER, ORDER)` Taylor-normalized coefficients.
///
/// See the [module documentation](self) for the normalization, ordering and
/// division conventions.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Jet<const D: usize, const ORDER: usize, const N: usize> {
    /// Taylor coefficients `c_α = ∂^α f / α!` in graded-lex order.
    c: [f64; N],
}

/// One variable, fourth order (5 coefficients).
pub type Jet1x4 = Jet<1, 4, 5>;
/// Two variables, fourth order (15 coefficients).
pub type Jet2x4 = Jet<2, 4, 15>;
/// Three variables, fourth order (35 coefficients): Cartesian pair blocks.
pub type Jet3x4 = Jet<3, 4, 35>;
/// Four variables, fourth order (70 coefficients): four mixed directions.
pub type Jet4x4 = Jet<4, 4, 70>;
/// Five variables, fourth order (126 coefficients): `(r, q_i, q_j, CN_i, CN_j)`
/// descriptor derivatives.
pub type Jet5x4 = Jet<5, 4, 126>;
/// Six variables, fourth order (210 coefficients): Voigt strain.
pub type Jet6x4 = Jet<6, 4, 210>;
/// Three variables, second order (10 coefficients): the `Trio2` replacement.
pub type Jet3x2 = Jet<3, 2, 10>;

impl<const D: usize, const ORDER: usize, const N: usize> Jet<D, ORDER, N> {
    /// Layout guard, evaluated at compile time by every constructor.
    const _OK: () = assert!(
        D >= 1
            && ORDER >= 1
            && ORDER <= 4
            && N == tables::ncoef(D, ORDER)
            && N <= u16::MAX as usize,
        "Jet<D, ORDER, N>: need D >= 1, 1 <= ORDER <= 4 and N == binom(D + ORDER, ORDER)"
    );

    /// Graded-lex list of the `N` multi-indices (see [`tables::multi_indices`]).
    pub const MULTI_INDEX: [[u8; D]; N] = tables::multi_indices::<D, ORDER, N>();
    /// Product table: `PRODUCT[i][j]` is the position of `α_i + α_j`, or
    /// `u16::MAX` if that term is truncated (see [`tables::product_table`]).
    pub const PRODUCT: [[u16; N]; N] = tables::product_table::<D, ORDER, N>(&Self::MULTI_INDEX);
    /// `α!` for every listed multi-index (see [`tables::factorial_table`]).
    pub const FACTORIAL: [f64; N] = tables::factorial_table::<D, N>(&Self::MULTI_INDEX);
    /// For row `i` of the convolution, the length of the prefix of partner
    /// indices `j` with `|α_i| + |α_j| ≤ ORDER`.
    pub(crate) const PARTNERS: [u16; N] =
        tables::partner_count_table::<D, ORDER, N>(&Self::MULTI_INDEX);
    /// Position of `e_a + e_b` for every direction pair (Hessian read-out).
    const PAIR_INDEX: [[u16; D]; D] = tables::pair_index_table::<D, ORDER>();

    // Reference-typed views of the tables. A `const` of reference type points
    // at interned static memory, so the hot paths index the tables in place;
    // reading the array-typed consts directly would materialize a fresh copy
    // (88 KB for the `Jet6x4` product table) at every use unless the
    // optimizer removes it.
    pub(crate) const PRODUCT_REF: &[[u16; N]; N] = &Self::PRODUCT;
    pub(crate) const PARTNERS_REF: &[u16; N] = &Self::PARTNERS;
    pub(crate) const FACTORIAL_REF: &[f64; N] = &Self::FACTORIAL;

    /// The constant `v` (all derivative coefficients zero).
    pub const fn constant(v: f64) -> Self {
        let () = Self::_OK;
        let mut c = [0.0; N];
        c[0] = v;
        Self { c }
    }

    /// The variable `x_d` with value `v`: unit first-order coefficient in
    /// direction `d`, all others zero.
    ///
    /// # Panics
    /// If `d >= D`.
    pub const fn variable(v: f64, d: usize) -> Self {
        let () = Self::_OK;
        assert!(d < D, "Jet::variable: direction index out of range");
        let mut c = [0.0; N];
        c[0] = v;
        c[1 + d] = 1.0;
        Self { c }
    }

    /// The directional seed `v + Σ_d t_d seed[d]`: value `v` plus the given
    /// first-order coefficients, no higher-order terms.
    ///
    /// Seeding every component of a position vector `r = r0 + Σ_d t_d v_d`
    /// this way makes the coefficient of `Π_d t_d` in any function of `r` its
    /// mixed directional derivative along `v_1, …, v_D`.
    pub const fn seeded(v: f64, seed: &[f64; D]) -> Self {
        let () = Self::_OK;
        let mut c = [0.0; N];
        c[0] = v;
        let mut d = 0;
        while d < D {
            c[1 + d] = seed[d];
            d += 1;
        }
        Self { c }
    }

    /// The value `f(x0)` (the degree-0 coefficient).
    #[inline]
    pub fn value(self) -> f64 {
        self.c[0]
    }

    /// Position of the multi-index `alpha` in the coefficient array, or
    /// `None` when `|α| > ORDER`. Closed-form ranking usable in `const`
    /// context (see [`tables::index_of`]).
    pub const fn index_of(alpha: &[u8; D]) -> Option<usize> {
        tables::index_of::<D, ORDER>(alpha)
    }

    /// Taylor coefficient `c_α = ∂^α f / α!`, or `None` when `|α| > ORDER`
    /// (the coefficient does not exist in this truncation — a typed refusal,
    /// never a silent zero).
    ///
    /// **`pub(crate)` from the Jet matrix builder** (design §1.5, a compliance review item
    /// L11): the raw Taylor coefficient is an engine-internal quantity. An
    /// assembly layer reading it where it wants `∂^α f` is off by `α!`, and
    /// the demotion makes that a compile error instead of a plausible-looking
    /// number. Use [`Jet::derivative`], or the matrix builder's
    /// [`Normalization`]-tagged exits.
    ///
    /// Its call sites are the engine's own `#[cfg(test)]` slices (the
    /// algebra, bit-parity and charge-conservation gates read `c_α`
    /// deliberately) and the crate-internal engines that move Taylor
    /// coefficients between Jets and matrices without arithmetic
    /// ([`Jet::taylor_coefficients`], [`Jet::from_taylor`]) — so nothing
    /// outside the crate can reach `c_α`.
    #[inline]
    pub(crate) fn taylor(&self, alpha: &[u8; D]) -> Option<f64> {
        Self::index_of(alpha).map(|i| self.c[i])
    }

    /// Mixed partial derivative `∂^α f = α!·c_α` (CONV-DERIV: the derivative
    /// itself, no `1/2` for repeated directions), or `None` when
    /// `|α| > ORDER`.
    #[inline]
    pub fn derivative(&self, alpha: &[u8; D]) -> Option<f64> {
        Self::index_of(alpha).map(|i| Self::FACTORIAL_REF[i] * self.c[i])
    }

    /// First derivatives `∂f/∂t_d` for every direction (a DERIVATIVE
    /// read-out; identical to the first-order Taylor coefficients).
    pub fn gradient(&self) -> [f64; D] {
        let mut g = [0.0; D];
        g.copy_from_slice(&self.c[1..1 + D]);
        g
    }

    /// Second derivatives `∂²f/∂t_a∂t_b` for every direction pair (a
    /// DERIVATIVE read-out: the diagonal is `2·c_{2e_a}`).
    ///
    /// Only available for `ORDER >= 2`; instantiating it with a first-order
    /// Jet is a compile-time error.
    pub fn hessian(&self) -> [[f64; D]; D] {
        const {
            assert!(ORDER >= 2, "Jet::hessian needs ORDER >= 2");
        }
        let mut h = [[0.0; D]; D];
        for a in 0..D {
            for b in 0..D {
                let i = Self::PAIR_INDEX[a][b] as usize;
                h[a][b] = Self::FACTORIAL_REF[i] * self.c[i];
            }
        }
        h
    }

    /// Normalization-tagged read-out of the mixed partial `∂^α f`, or `None`
    /// when `|α| > ORDER`. The tagged form is what the Jet matrix builder
    /// exposes (design §1.5); [`Jet::derivative`] stays as the bare-`f64`
    /// accessor.
    ///
    /// This is the PUBLIC half of what used to be one
    /// `coefficient(&alpha, normalization)` entry point (a compliance review). `jet` is a public module, so a caller outside the engine could ask
    /// that entry point for [`Normalization::Taylor`] and read `c_α` straight
    /// out — the `α!` boundary the [`Coefficient`] wrapper exists to police.
    /// Splitting it makes the Taylor read-out unnameable from outside
    /// (`Jet::taylor_coefficient` is `pub(crate)`, so this doc names it in a
    /// code span rather than linking to it — rustdoc refuses a public item
    /// that links to a private one) instead of merely discouraged.
    #[inline]
    pub fn derivative_coefficient(&self, alpha: &[u8; D]) -> Option<Coefficient<D>> {
        let i = Self::index_of(alpha)?;
        Some(Coefficient {
            alpha: *alpha,
            value: Self::FACTORIAL_REF[i] * self.c[i],
            normalization: Normalization::Derivative,
        })
    }

    /// Normalization-tagged read-out of the TAYLOR coefficient
    /// `c_α = ∂^α f / α!`, or `None` when `|α| > ORDER`.
    ///
    /// Crate-internal by construction (see [`Jet::derivative_coefficient`]):
    /// the engine's own algebra checks want `c_α`, no assembly layer does.
    #[cfg_attr(not(test), allow(dead_code))]
    #[inline]
    pub(crate) fn taylor_coefficient(&self, alpha: &[u8; D]) -> Option<Coefficient<D>> {
        let i = Self::index_of(alpha)?;
        Some(Coefficient {
            alpha: *alpha,
            value: self.c[i],
            normalization: Normalization::Taylor,
        })
    }

    /// Read-only view of all Taylor-normalized coefficients in graded-lex
    /// order (algebra-level tests and the engine itself; assembly layers must
    /// go through [`Jet::derivative`] or the matrix builder).
    ///
    /// `pub(crate)` from the Jet matrix builder for the reason given on [`Jet::taylor`].
    /// Unlike [`Jet::taylor`] it is NOT test-only: `response::kernel_jet` reads
    /// the whole coefficient block in a non-test build, so it needs no
    /// `dead_code` exemption (it carried one that suppressed nothing).
    #[inline]
    pub(crate) fn taylor_coefficients(&self) -> &[f64; N] {
        &self.c
    }

    /// Engine-internal constructor from TAYLOR coefficients in graded-lex
    /// order (`c_α = ∂^α f / α!`).
    ///
    /// `pub(crate)` for the same reason [`Jet::taylor`] is: a caller that
    /// manufactures Taylor coefficients must be inside the engine. Its
    /// consumers are the frozen-kernel engine (`crate::response::kernel_jet`)
    /// and the frozen functional, which lift the `f64` derivative matrices of
    /// the builder back into Jets — dividing by `α!` exactly where the
    /// builder multiplied by it. (The engine's earlier re-indexing primitive
    /// `remap` — embedding, lifting and the argument-derivative read-out —
    /// went with the lifted-Jet trick; the working Jet is now const-generic
    /// and model-function derivatives come from closed-form tables through
    /// [`Jet::compose_table`].)
    #[inline]
    pub(crate) fn from_taylor(c: [f64; N]) -> Self {
        let () = Self::_OK;
        Self { c }
    }
}
