// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Elementary functions on [`Jet`] by the nilpotent Horner scheme.
//!
//! Write the argument as `f = f0 + δ` with `f0` the value and `δ` the
//! derivative part (zero constant term). Because `δ^{ORDER+1} = 0` in the
//! truncated algebra, the Taylor series of any smooth `g` about `f0` is a
//! *finite* polynomial in `δ`:
//!
//! ```text
//! g(f) = g0 + δ·(g1 + δ·(g2/2 + δ·(g3/6 + δ·g4/24))),   g_k = g^{(k)}(f0)
//! ```
//!
//! evaluated Horner-style with `ORDER` nilpotent products. Every function
//! below only supplies its derivative table `[g0, …, g4]` — five `f64`
//! numbers evaluated once at the base value — and the rest is shared. Tables
//! are filled to fourth order regardless of `ORDER`; the Horner loop uses the
//! first `ORDER + 1` entries.
//!
//! Values (`g0`) come from the same std / [`special`] calls the `f64` path
//! uses, so a Jet's `value()` after an elementary function equals the plain
//! `f64` result of that call.
//!
//! At a derivative singularity of `g` (e.g. `sqrt` at `0`, `recip` at `0`)
//! the table holds infinities; the Horner products then leave the value
//! finite (row 0 of `δ` is skipped structurally) but the derivative
//! coefficients non-finite — which is what the `assert!(err <= tol)` test
//! discipline needs to see.

use super::Jet;
use crate::formula::special::{self, SQRT_PI};

/// `k!` for `k = 0..=4`.
const FACT: [f64; 5] = [1.0, 1.0, 2.0, 6.0, 24.0];

impl<const D: usize, const ORDER: usize, const N: usize> Jet<D, ORDER, N> {
    /// Nilpotent Horner evaluation of `g` from its derivative table at `f0`.
    fn compose(self, g: &[f64; 5]) -> Self {
        let mut delta = self;
        delta.c[0] = 0.0;
        let mut r = Self::constant(g[ORDER] / FACT[ORDER]);
        let mut k = ORDER;
        while k > 0 {
            k -= 1;
            r = delta.convolve_from(&r, 1) + g[k] / FACT[k];
        }
        r
    }

    /// Nilpotent Horner evaluation of a function given by its DERIVATIVE
    /// table at the Jet's value, `g[k] = g^{(k)}(f0)` for `k = 0..=ORDER`
    /// (longer tables are truncated to `ORDER + 1` entries) — the engine's
    /// exit for a model function whose derivatives are known in closed form
    /// (the first-order onsite switch, the D4 tanh charge scaling), which
    /// yields `g'(f)` as a Jet from the table shifted by one entry without
    /// lifting the Jet one variable and one order up.
    ///
    /// # Panics
    /// A table shorter than `ORDER + 1` (a caller error, not a truncation
    /// the Jet could silently absorb).
    pub(crate) fn compose_table(self, g: &[f64]) -> Self {
        assert!(
            g.len() > ORDER,
            "Jet::compose_table needs {} derivative-table entries, got {}",
            ORDER + 1,
            g.len()
        );
        let mut table = [0.0; 5];
        table[..=ORDER].copy_from_slice(&g[..=ORDER]);
        self.compose(&table)
    }

    /// `exp`: `g_k = e^{f0}`.
    pub fn exp(self) -> Self {
        let e = self.c[0].exp();
        self.compose(&[e; 5])
    }

    /// `ln`: `g_k = (−1)^{k−1}(k−1)!/f0^k`.
    pub fn ln(self) -> Self {
        let x = self.c[0];
        let inv = 1.0 / x;
        let inv2 = inv * inv;
        self.compose(&[x.ln(), inv, -inv2, 2.0 * inv2 * inv, -6.0 * inv2 * inv2])
    }

    /// `ln_1p`: the `ln` table at `1 + f0`, value from `f64::ln_1p`.
    pub fn ln_1p(self) -> Self {
        let x = self.c[0];
        let inv = 1.0 / (1.0 + x);
        let inv2 = inv * inv;
        self.compose(&[x.ln_1p(), inv, -inv2, 2.0 * inv2 * inv, -6.0 * inv2 * inv2])
    }

    /// `sqrt`: `g_k = (1/2)(−1/2)…(1/2−k+1) f0^{1/2−k}`, value from `f64::sqrt`.
    pub fn sqrt(self) -> Self {
        let x = self.c[0];
        let s = x.sqrt();
        let inv = 1.0 / x;
        let inv2 = inv * inv;
        self.compose(&[
            s,
            0.5 * s * inv,
            -0.25 * s * inv2,
            0.375 * s * inv2 * inv,
            -0.9375 * s * inv2 * inv2,
        ])
    }

    /// `cbrt`: `g_k = (1/3)(−2/3)…(1/3−k+1) f0^{1/3−k}`, value from `f64::cbrt`.
    pub fn cbrt(self) -> Self {
        let x = self.c[0];
        let c = x.cbrt();
        let inv = 1.0 / x;
        let inv2 = inv * inv;
        self.compose(&[
            c,
            c * inv / 3.0,
            -2.0 * c * inv2 / 9.0,
            10.0 * c * inv2 * inv / 27.0,
            -80.0 * c * inv2 * inv2 / 81.0,
        ])
    }

    /// `powf(p)`: `g_k = p(p−1)…(p−k+1) f0^{p−k}` via `f64::powf`.
    ///
    /// A vanishing falling factorial (integer `p < k`) short-circuits the
    /// entry to `0` so that `f0 = 0` does not produce `0·∞`.
    pub fn powf(self, p: f64) -> Self {
        let x = self.c[0];
        let mut g = [x.powf(p), 0.0, 0.0, 0.0, 0.0];
        let mut falling = 1.0;
        for (k, slot) in g.iter_mut().enumerate().skip(1) {
            falling *= p - (k as f64 - 1.0);
            if falling != 0.0 {
                *slot = falling * x.powf(p - k as f64);
            }
        }
        self.compose(&g)
    }

    /// `powi(n)`: `g_k = n(n−1)…(n−k+1) f0^{n−k}` via `f64::powi` for every
    /// `n` (uniform `O(ORDER)` table rather than repeated multiplication;
    /// the integer falling factorial is exact and a vanishing one
    /// short-circuits the entry so `f0 = 0` stays free of `0·∞`).
    pub fn powi(self, n: i32) -> Self {
        let x = self.c[0];
        let mut g = [x.powi(n), 0.0, 0.0, 0.0, 0.0];
        // i128: the falling factorial of an i32 exponent needs up to 4 * 31
        // bits, so i64 could wrap (silently in release, a panic in debug) for
        // |n| above ~5.5e4. i128 cannot, and the cast to f64 is unchanged for
        // every exponent that occurs.
        let mut falling = 1i128;
        for (k, slot) in g.iter_mut().enumerate().skip(1) {
            falling *= i128::from(n) - (k as i128 - 1);
            if falling != 0 {
                *slot = falling as f64 * x.powi(n - k as i32);
            }
        }
        self.compose(&g)
    }

    /// `1/f`: `g_k = (−1)^k k!/f0^{k+1}` (this is `powi(-1)` written out).
    pub fn recip(self) -> Self {
        let inv = 1.0 / self.c[0];
        let inv2 = inv * inv;
        self.compose(&[
            inv,
            -inv2,
            2.0 * inv2 * inv,
            -6.0 * inv2 * inv2,
            24.0 * inv2 * inv2 * inv,
        ])
    }

    /// Hermite table `(2/√π)(−1)^{k−1} H_{k−1}(x) e^{−x²}` for `k = 1..=4`,
    /// with `H_0 = 1`, `H_1 = 2x`, `H_2 = 4x² − 2`, `H_3 = 8x³ − 12x`.
    fn erf_derivatives(x: f64) -> [f64; 4] {
        let e = (2.0 / SQRT_PI) * (-x * x).exp();
        let x2 = x * x;
        [
            e,
            -e * (2.0 * x),
            e * (4.0 * x2 - 2.0),
            -e * (8.0 * x2 * x - 12.0 * x),
        ]
    }

    /// `erf`: value from [`special::erf`], derivatives from the Hermite table.
    pub fn erf(self) -> Self {
        let x = self.c[0];
        let d = Self::erf_derivatives(x);
        self.compose(&[special::erf(x), d[0], d[1], d[2], d[3]])
    }

    /// `erfc`: value from [`special::erfc`], derivatives the negated `erf` table.
    pub fn erfc(self) -> Self {
        let x = self.c[0];
        let d = Self::erf_derivatives(x);
        self.compose(&[special::erfc(x), -d[0], -d[1], -d[2], -d[3]])
    }

    /// `tanh`: with `t = tanh f0`, `s = 1 − t²`:
    /// `t' = s`, `t'' = −2ts`, `t''' = −2s(1 − 3t²)`, `t'''' = 8ts(2 − 3t²)`.
    pub fn tanh(self) -> Self {
        let t = self.c[0].tanh();
        let t2 = t * t;
        let s = 1.0 - t2;
        self.compose(&[
            t,
            s,
            -2.0 * t * s,
            -2.0 * s * (1.0 - 3.0 * t2),
            8.0 * t * s * (2.0 - 3.0 * t2),
        ])
    }

    /// `cosh`: the 2-cycle `cosh, sinh, cosh, sinh, cosh`.
    pub fn cosh(self) -> Self {
        let x = self.c[0];
        let (ch, sh) = (x.cosh(), x.sinh());
        self.compose(&[ch, sh, ch, sh, ch])
    }

    /// `sinh`: the 2-cycle `sinh, cosh, sinh, cosh, sinh`.
    pub fn sinh(self) -> Self {
        let x = self.c[0];
        let (ch, sh) = (x.cosh(), x.sinh());
        self.compose(&[sh, ch, sh, ch, sh])
    }

    /// `sin`: the 4-cycle `sin, cos, −sin, −cos, sin`.
    pub fn sin(self) -> Self {
        let x = self.c[0];
        let (s, c) = (x.sin(), x.cos());
        self.compose(&[s, c, -s, -c, s])
    }

    /// `cos`: the 4-cycle `cos, −sin, −cos, sin, cos`.
    pub fn cos(self) -> Self {
        let x = self.c[0];
        let (s, c) = (x.sin(), x.cos());
        self.compose(&[c, -s, -c, s, c])
    }
}
