// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! The end of the dispersion sums of a periodic cell.
//!
//! A sum over images that stops at a distance jumps whenever a pair crosses
//! it. In a cell the damping radius of a pair is therefore `R_eff(r)/w(r)`
//! beyond `onset`, with
//!
//! ```text
//! w = 1 − x⁵ (6 − 5x),   x = (r − onset)/(end − onset),   w′ = −30 x⁴ (1 − x)/(end − onset)
//! ```
//!
//! `w` leaves 1 with four vanishing derivatives and reaches 0 with one, so
//! every power of `w/R_eff` in use, the cube in an edge of a triangle and the
//! sixth and eighth of a pair, is four times continuously differentiable at
//! both ends: the order of the quartic force constants. Up to `onset` nothing
//! changes.

use super::D4SRevParameters;
use crate::jet::{LhsOps, Scalar};

/// The window of one of the sums.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Fade {
    pub onset: f64,
    /// The cutoff of the sum.
    pub end: f64,
}

/// The pairs of the two-body term (bohr).
pub(crate) const PAIR_FADE: Fade = Fade {
    onset: 60.0,
    end: 70.0,
};
/// The edges of the triangles of the three-body term (bohr).
pub(crate) const TRIPLE_FADE: Fade = Fade {
    onset: 25.0,
    end: 32.0,
};

impl Fade {
    /// Whether `w` differs from 1 at `r`.
    #[inline(always)]
    pub(crate) fn acts(self, r: f64, params: D4SRevParameters) -> bool {
        params.periodic && r > self.onset
    }

    fn slope(self) -> f64 {
        1.0 / (self.end - self.onset)
    }

    /// `w(r)` inside the window. The branches read the value, and both sides of
    /// a joint agree to the order of the module text.
    pub(crate) fn weight<T: Scalar>(self, r: T) -> T
    where
        f64: LhsOps<T>,
    {
        let x = (r - self.onset) * self.slope();
        if x.value() <= 0.0 {
            return T::from_f64(1.0);
        }
        if x.value() >= 1.0 {
            return T::from_f64(0.0);
        }
        let x2 = x * x;
        1.0 - x2 * x2 * x * (6.0 - 5.0 * x)
    }

    /// `[w, w′, w″]`.
    pub(crate) fn derivatives(self, r: f64) -> [f64; 3] {
        let slope = self.slope();
        let x = ((r - self.onset) * slope).clamp(0.0, 1.0);
        let x3 = x * x * x;
        [
            1.0 - x3 * x * x * (6.0 - 5.0 * x),
            -30.0 * x3 * x * (1.0 - x) * slope,
            -30.0 * x3 * (4.0 - 5.0 * x) * slope * slope,
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::super::{
        Dual9, atm_images, d4_atm_edge_radius, d4_screened_damping, d4_screened_inverse_radius,
        damping_energy::xtb_screened_edge_damping_trio, xtb_screened_edge_damping,
        xtb_screened_edge_damping_value,
    };
    use super::*;
    use crate::formula::forward2::Trio2;
    use crate::jet::Jet;

    /// A variable with its derivatives up to the fourth order.
    type Quartic = Jet<1, 4, 5>;

    fn derivative(x: Quartic, order: u8) -> f64 {
        x.derivative(&[order]).unwrap()
    }

    fn parameters(periodic: bool) -> D4SRevParameters {
        let mut params = D4SRevParameters {
            periodic,
            ..Default::default()
        };
        params.base.a1 = 0.4;
        params
    }

    /// The window, its ends, and points on both sides of them.
    fn distances(fade: Fade) -> Vec<f64> {
        let width = fade.end - fade.onset;
        let mut out: Vec<f64> = (-4..=20)
            .map(|k| fade.onset + width * f64::from(k) / 20.0)
            .collect();
        out.extend([1.0e-9, 1.0e-4].map(|x| fade.onset + width * x));
        out.extend([1.0e-9, 1.0e-4].map(|x| fade.end - width * x));
        out
    }

    #[test]
    fn the_hand_written_derivatives_are_those_of_the_weight() {
        for fade in [PAIR_FADE, TRIPLE_FADE] {
            for r in distances(fade) {
                let jet = fade.weight(Quartic::variable(r, 0));
                // The second derivative of `w` alone steps at the end.
                let orders = if r < fade.end { 3 } else { 2 };
                for (order, value) in fade.derivatives(r)[..orders].iter().enumerate() {
                    let reference = derivative(jet, order as u8);
                    assert!(
                        (value - reference).abs() <= 1.0e-13,
                        "order {order} at {r}: {value:e} against {reference:e}"
                    );
                }
                let next = fade.derivatives(r + 0.01)[0];
                assert!(
                    // Up to the rounding of `1 − x⁵ (6 − 5x)`.
                    next <= jet.value() + 1.0e-15 && (-1.0e-15..=1.0).contains(&jet.value()),
                    "{r}"
                );
            }
        }
    }

    /// Every power in use, with all derivatives up to the fourth, comes to the
    /// same limit from both sides of both ends.
    #[test]
    fn the_powers_in_use_are_four_times_continuously_differentiable() {
        for (fade, powers) in [(PAIR_FADE, &[6, 8][..]), (TRIPLE_FADE, &[3][..])] {
            for &power in powers {
                for (end, outside) in [(fade.onset, 1.0), (fade.end, 0.0)] {
                    let inward = if outside == 1.0 { 1.0e-6 } else { -1.0e-6 };
                    let inside = fade.weight(Quartic::variable(end + inward, 0)).powi(power);
                    for order in 0..=4 {
                        let limit = if order == 0 { outside } else { 0.0 };
                        let value = derivative(inside, order);
                        // The fifth derivative times the step.
                        assert!(
                            (value - limit).abs() <= 1.0e-4,
                            "power {power}, end {end}, order {order}: {value:e}"
                        );
                    }
                }
            }
        }
    }

    /// The routes of the two-body damping agree with each other in and around
    /// the window, and end at zero.
    #[test]
    fn the_routes_of_the_pair_damping_agree_in_the_window() {
        let params = parameters(true);
        for rdamp in [2.5, 9.0] {
            for r in distances(PAIR_FADE) {
                let hand = d4_screened_damping(r, rdamp, params);
                let jet = d4_screened_inverse_radius(Quartic::variable(r, 0), rdamp, params);
                let scale = 1.0 / r;
                assert!(
                    (hand.inv_reff - jet.value()).abs() <= 1.0e-14 * scale,
                    "{r}"
                );
                assert!((hand.inv_reff6 - jet.value().powi(6)).abs() <= 1.0e-14 * scale.powi(6));
                let molecule = d4_screened_damping(r, rdamp, parameters(false));
                if r <= PAIR_FADE.onset {
                    assert_eq!(hand.inv_reff.to_bits(), molecule.inv_reff.to_bits());
                    assert_eq!(hand.dreff_dr.to_bits(), molecule.dreff_dr.to_bits());
                } else {
                    assert!(hand.inv_reff <= molecule.inv_reff);
                }
                // Within rounding of the end `w` is zero and the slope is not
                // defined through R.
                if PAIR_FADE.end - r < 1.0e-6 {
                    continue;
                }
                // d(1/R)/dr = −R′/R².
                let slope = -hand.inv_reff * hand.inv_reff * hand.dreff_dr;
                assert!(
                    (slope - derivative(jet, 1)).abs() <= 1.0e-12 * scale,
                    "{r}: {slope:e} against {:e}",
                    derivative(jet, 1)
                );
                // The same by the damping radius of the pair.
                let near = |shift| d4_screened_damping(r, rdamp + shift, params).inv_reff;
                let slope = -hand.inv_reff * hand.inv_reff * hand.dreff_drdamp;
                let reference = (near(1.0e-3) - near(-1.0e-3)) / 2.0e-3;
                assert!(
                    (slope - reference).abs() <= 1.0e-9 * scale,
                    "{r}: {slope:e}"
                );
            }
            let last = d4_screened_damping(PAIR_FADE.end, rdamp, params);
            assert_eq!(
                (last.inv_reff, last.inv_reff6, last.dreff_dr),
                (0.0, 0.0, 0.0)
            );
        }
    }

    /// The edges of the image sum against the jet of the damping factor,
    /// whose variable is `r²`.
    #[test]
    fn the_routes_of_the_edge_damping_agree_in_the_window() {
        for periodic in [false, true] {
            let params = parameters(periodic);
            let radius = d4_atm_edge_radius(6.0, 11.0);
            for r in distances(TRIPLE_FADE) {
                let square = Quartic::variable(r * r, 0);
                let distance = square.sqrt();
                // The routes in the distance itself: value and derivatives of
                // (r w/R)³.
                let by_r = xtb_screened_edge_damping_value(Quartic::variable(r, 0), radius, params);
                let dual = xtb_screened_edge_damping(Dual9::variable(r, 0), radius, params);
                let trio = xtb_screened_edge_damping_trio(Trio2::variable(r, 0), radius, params);
                for (value, order) in [
                    (dual.value, 0),
                    (dual.deriv[0], 1),
                    (trio.v, 0),
                    (trio.g[0], 1),
                    (trio.h[0][0], 2),
                ] {
                    let reference = derivative(by_r, order);
                    assert!(
                        (value - reference).abs() <= 1.0e-12,
                        "order {order} at {r}: {value:e} against {reference:e}"
                    );
                }
                // The value route carries (r w/R)³, the edge (w/R)³.
                let reference =
                    xtb_screened_edge_damping_value(distance, radius, params) / (square * distance);
                let [value, first, second] = atm_images::edge_damping(r * r, radius, params);
                let scale = r.powi(-3);
                assert!((value - reference.value()).abs() <= 1.0e-13 * scale, "{r}");
                assert!(
                    (value * first - derivative(reference, 1)).abs() <= 1.0e-12 * scale,
                    "{r}: {:e} against {:e}",
                    value * first,
                    derivative(reference, 1)
                );
                let bend = value * (second + first * first);
                assert!(
                    (bend - derivative(reference, 2)).abs() <= 1.0e-11 * scale,
                    "{r}: {bend:e} against {:e}",
                    derivative(reference, 2)
                );
            }
        }
    }
}
