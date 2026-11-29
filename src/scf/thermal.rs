// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.

//! Electronic and hole occupations in a single spin channel.
//!
//! The finite-temperature variational energy follows
//! [Mermin (1965)](https://doi.org/10.1103/PhysRev.137.A1441).
//! The separate evaluation of both carriers is also used by
//! [axtb 0.2.0](https://github.com/atomsforhumanity/axtb/blob/65d0f64a9a8211f73b0738ff908b7a414975f50b/crates/base/src/occupations.rs).
//! For the entropy we use the even function of x = (energy - mu)/kT.
//! With q = exp(-|x|), its negative in units of kT is
//! ln(1 + q) + |x| q/(1 + q), including the majority carrier's contribution.

/// Electron and hole probabilities, each evaluated from the reduced energy.
#[inline]
pub fn fermi_pair(x: f64) -> (f64, f64) {
    let q = (-x.abs()).exp();
    let denominator = 1.0 + q;
    let minor = q / denominator;
    let major = 1.0 / denominator;
    if x > 0.0 {
        (minor, major)
    } else {
        (major, minor)
    }
}

/// Negative binary entropy, without the thermal energy or spin degeneracy.
#[inline]
pub fn negative_entropy(x: f64) -> f64 {
    let a = x.abs();
    let q = (-a).exp();
    if q == 0.0 {
        return 0.0;
    }
    -q.ln_1p() - a * (q / (1.0 + q))
}

/// Free-energy contribution for a spectrum filled at its evaluation level.
/// The molecular reference suppresses the positive tail at its exponent cut.
pub(crate) fn spectrum_entropy(
    energies: &[f64],
    occupations: &[f64],
    mu: f64,
    kt: f64,
    truncate: bool,
) -> f64 {
    centered_spectrum_entropy(energies, occupations, [0.0, mu], kt, truncate)
}

pub(crate) fn centered_spectrum_entropy(
    energies: &[f64],
    occupations: &[f64],
    [origin, relative_mu]: [f64; 2],
    kt: f64,
    truncate: bool,
) -> f64 {
    if kt <= 0.0 {
        return 0.0;
    }
    if !relative_mu.is_finite() {
        return super::electronic_entropy(occupations, kt);
    }
    kt * energies
        .iter()
        .map(|&energy| {
            let x = ((energy - origin) - relative_mu) / kt;
            if truncate && x >= crate::integrals::density_derivative::FERMI_EXPONENT_CUTOFF {
                0.0
            } else {
                negative_entropy(x)
            }
        })
        .sum::<f64>()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unequal_frontier_degeneracy_balances_sub_epsilon_carrier_populations() {
        let half_gap: f64 = 0.08;
        let kt: f64 = 0.002;
        let energies = [-half_gap, half_gap, half_gap];
        let (occupations, level) = super::super::weighted_fermi_occupations_with_level(
            &energies, &[1.0; 3], 1.0, kt,
        )
        .unwrap();
        // With q = exp(-gap/2kT) and u = exp(mu/kT), one hole and two
        // particles balance when 2u² + qu - 1 = 0.
        let q = (-half_gap / kt).exp();
        let u = 2.0 / ((q * q + 8.0).sqrt() + q);
        assert!((level - kt * u.ln()).abs() < 1e-13 * kt);
        assert_eq!(occupations[0], 1.0);
        let hole = fermi_pair((energies[0] - level) / kt).1;
        assert!(hole > 0.0 && hole < f64::EPSILON);
        assert!((occupations[1] + occupations[2] - hole).abs() <= 2e-13 * hole);
    }

    #[test]
    fn fractional_count_and_rounded_reference_are_distinct() {
        let energies = [-0.2, 0.07, 0.27, 0.8];
        let kt = 0.09;
        for target in [1e-280, 1e-16, 0.25, 1.25, 1.75, 3.75] {
            let (occ, mu) = super::super::weighted_fermi_occupations_with_level(
                &energies, &[1.0; 4], target, kt,
            )
            .unwrap();
            // Rounding the reduced energy changes a dilute Boltzmann tail
            // relatively by at most a few ulps of its logarithm.
            let tolerance = if target < 1e-100 { 2e-13 } else { 8e-15 };
            assert!((occ.iter().sum::<f64>() - target).abs() < tolerance * target);
            for (i, &energy) in energies.iter().enumerate() {
                let expected = 1.0 / (1.0 + ((energy - mu) / kt).exp());
                assert!((occ[i] - expected).abs() <= 4e-16);
            }
        }
        let (legacy, _) = super::super::fermi_occupations_with_level(&energies, 1.25, kt);
        assert!((legacy.iter().sum::<f64>() - 1.0).abs() <= f64::EPSILON.sqrt());
    }

    #[test]
    fn every_fractional_occupation_response_matches_a_perturbed_spectrum() {
        let energies = [-0.33, -0.02, 0.05, 0.24, 0.8];
        let weights = [0.2, 0.7, 0.15, 1.4, 0.1];
        let kt = 0.06;
        let fill = |e: &[f64]| {
            super::super::weighted_fermi_occupations_with_level(e, &weights, 1.125, kt).unwrap()
        };
        let (_, mu) = fill(&energies);
        let slopes = energies.map(|energy| {
            let (e, h) = fermi_pair((energy - mu) / kt);
            e * h / kt
        });
        let sum: f64 = weights.iter().zip(slopes).map(|(w, s)| w * s).sum();
        for direction in 0..energies.len() {
            let dmu = weights[direction] * slopes[direction] / sum;
            let mut plus = energies;
            let mut minus = energies;
            let step = 1e-5;
            plus[direction] += step;
            minus[direction] -= step;
            let (p, mup) = fill(&plus);
            let (m, mum) = fill(&minus);
            assert!(((mup - mum) / (2.0 * step) - dmu).abs() < 2e-9);
            for row in 0..p.len() {
                let analytic = slopes[row] * (dmu - f64::from(row == direction));
                assert!(((p[row] - m[row]) / (2.0 * step) - analytic).abs() < 5e-9);
            }
        }
    }

    #[test]
    fn saturated_electrons_retain_their_holes_and_entropy() {
        for (x, hole, s) in [
            (-20.0, 2.0611536181902036e-9, -4.3284225984118455e-08),
            (-40.0, 4.248354255291589e-18, -1.7418252446695514e-16),
            (-80.0, 1.8048513878454152e-35, -1.4619296241547863e-33),
        ] {
            let (f, h) = fermi_pair(x);
            assert_eq!(fermi_pair(-x), (h, f));
            assert!((h / hole - 1.0).abs() < 2e-14);
            assert!((negative_entropy(x) / s - 1.0).abs() < 2e-14);
            assert_eq!(negative_entropy(x), negative_entropy(-x));
        }
        assert_eq!(negative_entropy(f64::NEG_INFINITY), 0.0);
        assert_eq!(negative_entropy(f64::INFINITY), 0.0);
        assert_eq!(negative_entropy(0.0), -std::f64::consts::LN_2);
    }
}
