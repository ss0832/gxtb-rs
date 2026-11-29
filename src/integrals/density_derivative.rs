// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! The EXACT derivative `𝒟 = ∂𝒫/∂H` of a Fermi density map (theory §29.9–
//! §29.11): the Daleckii–Krein (Löwner) formula with the Fermi-level shift of
//! the particle-number constraint. It is what makes the Newton–Krylov
//! Jacobian of the auxiliary-Hamiltonian engine exact, `J v = 𝒦[𝒟[v]] − v`
//! with `𝒦` the analytic SCF kernel.
//!
//! For `H U = S U ε` (`Uᵀ S U = 1`, `S` fixed), `P = f_s U diag(f) Uᵀ` and a
//! symmetric direction `V`, with `Ṽ = Uᵀ V U`:
//!
//! ```text
//!   dP   = f_s U [L ∘ Ṽ − dμ diag(L_pp)] Uᵀ,
//!   L_pq = (f_p − f_q)/(ε_p − ε_q)   (p ≠ q),   L_pp = f′(ε_p),
//!   dμ   = Σ_p L_pp Ṽ_pp / Σ_p L_pp             (dN = 0, one channel).
//! ```
//!
//! The `k`-point map applies the same formula per `k` with one level for the
//! whole grid (`kscf`), divide and conquer per subsystem with one level for all
//! of them and the central-region weights in the count (`dc::scf`); both use
//! [`FillingRule::divided_difference`] from here.
//!
//! `L` is evaluated in CLOSED FORM, stably for every separation. With
//! `x = (ε − μ)/kT` and `d = (x_p − x_q)/2`,
//!
//! ```text
//!   L_pq = −(sinh d / d) / (4 kT cosh(x_p/2) cosh(x_q/2)),
//! ```
//!
//! evaluated in logarithms so neither deep nor high levels overflow, with the
//! series of `ln(sinh d / d)` below `d = 0.1`. The naive quotient loses every
//! digit for near-degenerate levels; this form is exact to rounding and
//! reduces to `f′` on the diagonal.
//!
//! The derivative follows the filling RULE the occupations were produced by:
//! the level they were EVALUATED at (the unweighted molecular routine updates
//! its level after the last filling), and that routine's `x ≥ 50` cut, where
//! it sets `f = 0` exactly (so the map is flat there). At `kT = 0` the filling
//! is the aufbau step and only pairs of different occupation contribute. The
//! level itself is the root of the count; the routines meet that root to their
//! own tolerance, and `dμ` is the derivative of the root. A filling with no
//! level (an empty channel: every occupation zero, the level NaN) is
//! index-fixed like the aufbau step, so its derivative is exactly zero.

use crate::error::Result;
use crate::matrix::Matrix;

/// The exponent above which the unweighted molecular Fermi routine sets the
/// occupation to exactly zero (`scf::fermi_filling_detail`).
pub(crate) const FERMI_EXPONENT_CUTOFF: f64 = 50.0;

/// How a spectrum was filled — its derivative must follow the SAME rule.
#[derive(Clone, Copy, Debug)]
pub(crate) struct FillingRule {
    /// The origin and relative Fermi level used to evaluate occupations.
    pub(crate) origin: f64,
    pub(crate) level: f64,
    /// The electronic temperature (Eh); `≤ 0` is the aufbau filling.
    pub(crate) kt: f64,
    /// `true` for the unweighted molecular routine and its `x ≥ 50` cut.
    pub(crate) cutoff: bool,
}

impl FillingRule {
    pub(crate) fn entropy(&self, energies: &[f64], occupations: &[f64]) -> f64 {
        crate::scf::thermal::centered_spectrum_entropy(
            energies,
            occupations,
            [self.origin, self.level],
            self.kt,
            self.cutoff,
        )
    }

    /// `L_pq` of the module docs for two levels and their occupations (the
    /// occupations are read only where the rule makes the filling exactly
    /// piecewise: the aufbau step and the cut).
    pub(crate) fn divided_difference(&self, e_p: f64, f_p: f64, e_q: f64, f_q: f64) -> f64 {
        // The index-fixed (aufbau) branch: kT = 0, and every filling that
        // reported NO level. The Fermi routines return a NaN level exactly
        // when they skip the level solve and hand back the aufbau seed — an
        // empty channel (all zeros, the map is flat) or a sub-half-electron
        // one — so the occupations do not move with the levels and the
        // quotient of the occupations IS the derivative (identically zero
        // for an empty channel). Reading `x = (ε − NaN)/kT` instead made
        // every `L_pq` NaN, and the kernel spread that NaN over both spin
        // channels of the Jacobian.
        if self.kt <= 0.0 || !self.level.is_finite() {
            return if f_p == f_q || e_p == e_q {
                0.0
            } else {
                (f_p - f_q) / (e_p - e_q)
            };
        }
        let x_p = ((e_p - self.origin) - self.level) / self.kt;
        let x_q = ((e_q - self.origin) - self.level) / self.kt;
        if self.cutoff && (x_p >= FERMI_EXPONENT_CUTOFF || x_q >= FERMI_EXPONENT_CUTOFF) {
            // The cut side is exactly zero and flat; the other side is the
            // occupation the routine produced.
            return if e_p == e_q {
                0.0
            } else {
                (f_p - f_q) / (e_p - e_q)
            };
        }
        fermi_divided_difference(x_p, x_q, self.kt)
    }

    /// The `L` matrix of one spectrum (row-major, `m × m`).
    pub(crate) fn matrix(&self, energies: &[f64], occupations: &[f64]) -> Matrix {
        let m = energies.len();
        let mut l = Matrix::zeros(m, m);
        for p in 0..m {
            for q in 0..=p {
                let value = self.divided_difference(
                    energies[p],
                    occupations[p],
                    energies[q],
                    occupations[q],
                );
                l[(p, q)] = value;
                l[(q, p)] = value;
            }
        }
        l
    }
}

/// `[f(x_p) − f(x_q)] / (kT (x_p − x_q))` of `f(x) = 1/(1 + eˣ)`, and
/// `f′(x_p)/kT` at `x_p = x_q` (module docs: closed form, stable).
pub(crate) fn fermi_divided_difference(x_p: f64, x_q: f64, kt: f64) -> f64 {
    let a = 0.5 * (x_p - x_q).abs();
    let ln_sinhc = if a < 0.1 {
        // ln(sinh a / a) = Σ 2²ⁿ B₂ₙ a²ⁿ / (2n (2n)!), through a¹⁰.
        let a2 = a * a;
        a2 * (1.0 / 6.0
            + a2 * (-1.0 / 180.0 + a2 * (1.0 / 2835.0 + a2 * (-1.0 / 37_800.0 + a2 / 467_775.0))))
    } else {
        a + (-(-2.0 * a).exp_m1()).ln() - std::f64::consts::LN_2 - a.ln()
    };
    -(ln_sinhc - (4.0 * kt).ln() - ln_cosh(0.5 * x_p) - ln_cosh(0.5 * x_q)).exp()
}

fn ln_cosh(z: f64) -> f64 {
    let a = z.abs();
    a + (-2.0 * a).exp().ln_1p() - std::f64::consts::LN_2
}

/// One real channel of a molecular Fermi filling with its own level.
#[derive(Clone, Debug)]
pub(crate) struct RealChannel {
    /// `U` (`Uᵀ S U = 1`).
    pub(crate) vectors: Matrix,
    pub(crate) energies: Vec<f64>,
    /// Occupations in `[0, 1]`.
    pub(crate) occupations: Vec<f64>,
    /// `f_s`: 2 restricted, 1 per spin.
    pub(crate) occupancy: f64,
    pub(crate) rule: FillingRule,
}

impl RealChannel {
    /// `dP` for the direction `V` (module docs).
    pub(crate) fn apply(&self, direction: &Matrix) -> Result<Matrix> {
        let u = &self.vectors;
        let projected = u.transpose().mul(direction)?.mul(u)?;
        let l = self.rule.matrix(&self.energies, &self.occupations);
        let m = self.energies.len();
        let (mut numerator, mut denominator) = (0.0, 0.0);
        for p in 0..m {
            numerator += l[(p, p)] * projected[(p, p)];
            denominator += l[(p, p)];
        }
        let shift = if denominator != 0.0 {
            numerator / denominator
        } else {
            0.0
        };
        let mut inner = Matrix::zeros(m, m);
        for p in 0..m {
            for q in 0..m {
                inner[(p, q)] = l[(p, q)] * projected[(p, q)];
            }
            inner[(p, p)] -= shift * l[(p, p)];
        }
        let mut response = u.mul(&inner)?.mul(&u.transpose())?.scaled(self.occupancy);
        response.symmetrize();
        Ok(response)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fermi(x: f64) -> f64 {
        if x > 0.0 {
            let e = (-x).exp();
            e / (1.0 + e)
        } else {
            1.0 / (1.0 + x.exp())
        }
    }

    /// The closed form against the plain quotient where the quotient is
    /// accurate (well-separated levels), against `f′` at coincidence, and
    /// against the midpoint derivative for near-degenerate levels, where the
    /// quotient has lost its digits.
    #[test]
    fn the_divided_difference_is_the_quotient_and_the_derivative_in_its_limits() {
        let kt = 3.0e-3;
        for &(x_p, x_q) in &[
            (-3.0, 2.0),
            (-0.4, 0.7),
            (1.5, 9.0),
            (-12.0, -2.5),
            (0.3, -0.3),
        ] {
            let exact = fermi_divided_difference(x_p, x_q, kt);
            let quotient = (fermi(x_p) - fermi(x_q)) / (kt * (x_p - x_q));
            assert!(
                (exact - quotient).abs() <= 1.0e-12 * quotient.abs(),
                "({x_p}, {x_q}): {exact} vs {quotient}"
            );
        }
        for &x in &[-30.0, -2.0, 0.0, 0.7, 40.0] {
            let exact = fermi_divided_difference(x, x, kt);
            let derivative = -fermi(x) * fermi(-x) / kt;
            assert!(
                (exact - derivative).abs() <= 1.0e-13 * derivative.abs(),
                "{x}"
            );
        }
        // Near degeneracy: L = f′(x̄)(1 + O(Δ²)).
        let (x, delta) = (0.37, 1.0e-7);
        let exact = fermi_divided_difference(x + delta, x - delta, kt);
        let midpoint = -fermi(x) * fermi(-x) / kt;
        assert!((exact - midpoint).abs() <= 1.0e-12 * midpoint.abs());
        // Far tails stay finite (the naive forms overflow or give NaN).
        let far = fermi_divided_difference(-2000.0, 3000.0, kt);
        assert!(far.is_finite() && far <= 0.0);
    }

    /// A channel with NO electrons. The production filling returns all-zero
    /// occupations for every Hamiltonian — and a NaN level, since there is
    /// no Fermi level to report — so the map is flat and its derivative is
    /// exactly zero, at every temperature. It must not be NaN.
    #[test]
    fn an_empty_channel_has_an_exactly_zero_derivative() {
        let n = 4;
        let mut h = Matrix::zeros(n, n);
        let mut v = Matrix::zeros(n, n);
        for i in 0..n {
            for j in 0..=i {
                let value = 0.1 * (i as f64 + 1.0) - 0.05 * j as f64;
                h[(i, j)] = value;
                h[(j, i)] = value;
                v[(i, j)] = 1.0 / (1.0 + i as f64 + j as f64);
                v[(j, i)] = v[(i, j)];
            }
        }
        let eigen =
            crate::scf::generalized_symmetric_eigen(&h, &Matrix::identity(n)).expect("eigen");
        for kt in [0.0, 3.0e-3] {
            let filling = crate::scf::fermi_filling_detail(&eigen.values, 0.0, kt);
            assert!(filling.occupations.iter().all(|f| *f == 0.0));
            let rule = filling.rule(kt);
            let channel = RealChannel {
                vectors: eigen.vectors.clone(),
                energies: eigen.values.clone(),
                occupations: filling.occupations,
                occupancy: 1.0,
                rule,
            };
            let dp = channel.apply(&v).expect("dP");
            assert!(
                dp.data().iter().all(|value| *value == 0.0),
                "kT = {kt}: the derivative of an empty channel is not exactly zero: {:?}",
                dp.data()
            );
        }
    }

    /// `dP` of a real channel against differences of an exactly solved
    /// Fermi filling (bisection to the last bit) on a random symmetric
    /// pencil, so the level shift `dμ` is tested too.
    #[test]
    fn the_channel_derivative_matches_differences_of_an_exact_filling() {
        let n = 7;
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        let mut next = || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((state >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
        };
        let mut h = Matrix::zeros(n, n);
        let mut s = Matrix::identity(n);
        let mut v = Matrix::zeros(n, n);
        for i in 0..n {
            for j in 0..=i {
                let (a, b, c) = (next(), next(), next());
                h[(i, j)] = 0.3 * a;
                h[(j, i)] = 0.3 * a;
                v[(i, j)] = b;
                v[(j, i)] = b;
                if i != j {
                    s[(i, j)] = 0.08 * c;
                    s[(j, i)] = 0.08 * c;
                }
            }
        }
        let (kt, electrons) = (0.05, 3.0);
        // (density, energies, occupations, level) of the exactly solved filling.
        let filling = |h: &Matrix| -> (Matrix, Vec<f64>, Vec<f64>, f64) {
            let eigen = crate::scf::generalized_symmetric_eigen(h, &s).expect("eigen");
            let count = |mu: f64| {
                eigen
                    .values
                    .iter()
                    .map(|e| fermi((e - mu) / kt))
                    .sum::<f64>()
            };
            let (mut low, mut high) = (-10.0, 10.0);
            for _ in 0..200 {
                let mid = 0.5 * (low + high);
                if count(mid) > electrons {
                    high = mid;
                } else {
                    low = mid;
                }
            }
            let mu = 0.5 * (low + high);
            let f: Vec<f64> = eigen.values.iter().map(|e| fermi((e - mu) / kt)).collect();
            let mut p = Matrix::zeros(n, n);
            for (k, &fk) in f.iter().enumerate() {
                for i in 0..n {
                    for j in 0..n {
                        p[(i, j)] += 2.0 * fk * eigen.vectors[(i, k)] * eigen.vectors[(j, k)];
                    }
                }
            }
            (p, eigen.values, f, mu)
        };
        let eigen = crate::scf::generalized_symmetric_eigen(&h, &s).expect("eigen");
        let (_, energies, occupations, mu) = filling(&h);
        let channel = RealChannel {
            vectors: eigen.vectors,
            energies,
            occupations,
            occupancy: 2.0,
            rule: FillingRule {
                origin: 0.0,
                level: mu,
                kt,
                cutoff: false,
            },
        };
        let analytic = channel.apply(&v).expect("dP");
        let at = |t: f64| {
            let mut shifted = h.clone();
            shifted.add_scaled_assign(&v, t).expect("shift");
            filling(&shifted).0
        };
        let step = 1.0e-3;
        let (p1, m1, p2, m2) = (at(step), at(-step), at(0.5 * step), at(-0.5 * step));
        let mut worst: f64 = 0.0;
        let mut scale: f64 = 0.0;
        for i in 0..n {
            for j in 0..n {
                let d_h = (p1[(i, j)] - m1[(i, j)]) / (2.0 * step);
                let d_half = (p2[(i, j)] - m2[(i, j)]) / step;
                let richardson = (4.0 * d_half - d_h) / 3.0;
                worst = worst.max((analytic[(i, j)] - richardson).abs());
                scale = scale.max(richardson.abs());
            }
        }
        eprintln!("DM Löwner gate: max |dP − Richardson| {worst:.3e} (scale {scale:.3e})");
        assert!(worst <= 1.0e-9 * scale.max(1.0));
    }
}
