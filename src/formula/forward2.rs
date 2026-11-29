// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Second-order forward-mode scalar over THREE variables: value + gradient +
//! 3x3 Hessian with exact product/quotient/chain rules. The closed-form engine
//! behind the analytic ATM triple Hessian (squared triple distances) and the
//! analytic AES pair derivatives (the pair separation vector) -- anywhere a
//! smooth scalar of three variables needs exact first AND second derivatives
//! with no finite difference.

use crate::formula::special::erf;

#[derive(Clone, Copy, Debug)]
pub(crate) struct Trio2 {
    pub(crate) v: f64,
    pub(crate) g: [f64; 3],
    pub(crate) h: [[f64; 3]; 3],
}

impl Trio2 {
    pub(crate) fn constant(v: f64) -> Self {
        Self {
            v,
            g: [0.0; 3],
            h: [[0.0; 3]; 3],
        }
    }

    /// Seed variable `k` with value `v` (unit gradient, zero curvature).
    pub(crate) fn variable(v: f64, k: usize) -> Self {
        let mut g = [0.0; 3];
        g[k] = 1.0;
        Self {
            v,
            g,
            h: [[0.0; 3]; 3],
        }
    }

    pub(crate) fn add(self, other: Self) -> Self {
        let mut out = self;
        out.v += other.v;
        for a in 0..3 {
            out.g[a] += other.g[a];
            for b in 0..3 {
                out.h[a][b] += other.h[a][b];
            }
        }
        out
    }

    pub(crate) fn sub(self, other: Self) -> Self {
        let mut out = self;
        out.v -= other.v;
        for a in 0..3 {
            out.g[a] -= other.g[a];
            for b in 0..3 {
                out.h[a][b] -= other.h[a][b];
            }
        }
        out
    }

    pub(crate) fn mul(self, other: Self) -> Self {
        let mut out = Self::constant(self.v * other.v);
        for a in 0..3 {
            out.g[a] = self.g[a] * other.v + self.v * other.g[a];
            for b in 0..3 {
                out.h[a][b] = self.h[a][b] * other.v
                    + self.v * other.h[a][b]
                    + self.g[a] * other.g[b]
                    + other.g[a] * self.g[b];
            }
        }
        out
    }

    /// Multiply by a plain constant (cheaper than `mul(constant(s))`).
    pub(crate) fn scale(self, s: f64) -> Self {
        let mut out = self;
        out.v *= s;
        for a in 0..3 {
            out.g[a] *= s;
            for b in 0..3 {
                out.h[a][b] *= s;
            }
        }
        out
    }

    pub(crate) fn div(self, other: Self) -> Self {
        // f = a/b  =>  a = f*b: solve the product rule for f.g / f.h.
        let v = self.v / other.v;
        let mut g = [0.0; 3];
        for a in 0..3 {
            g[a] = (self.g[a] - v * other.g[a]) / other.v;
        }
        let mut h = [[0.0; 3]; 3];
        for a in 0..3 {
            for b in 0..3 {
                h[a][b] =
                    (self.h[a][b] - v * other.h[a][b] - g[a] * other.g[b] - g[b] * other.g[a])
                        / other.v;
            }
        }
        Self { v, g, h }
    }

    /// Chain rule for a scalar function: `f(u)` with `f' = df`, `f'' = ddf`.
    pub(crate) fn chain(self, f: f64, df: f64, ddf: f64) -> Self {
        let mut out = Self::constant(f);
        for a in 0..3 {
            out.g[a] = df * self.g[a];
            for b in 0..3 {
                out.h[a][b] = df * self.h[a][b] + ddf * self.g[a] * self.g[b];
            }
        }
        out
    }

    pub(crate) fn sqrt(self) -> Self {
        let s = self.v.sqrt();
        self.chain(s, 0.5 / s, -0.25 / (s * self.v))
    }

    pub(crate) fn erf(self) -> Self {
        let two_over_sqrt_pi = 2.0 / std::f64::consts::PI.sqrt();
        let d = two_over_sqrt_pi * (-self.v * self.v).exp();
        self.chain(erf(self.v), d, -2.0 * self.v * d)
    }

    pub(crate) fn powi3(self) -> Self {
        self.mul(self).mul(self)
    }

    /// `self^(-p)` for a positive integer power (chain rule on the value).
    pub(crate) fn powi_neg(self, p: i32) -> Self {
        let f = self.v.powi(-p);
        let df = -f64::from(p) * self.v.powi(-(p + 1));
        let ddf = f64::from(p) * f64::from(p + 1) * self.v.powi(-(p + 2));
        self.chain(f, df, ddf)
    }
}
