// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Global Fermi level, weighted occupations and the DC entropy.
//!
//! Every subsystem is diagonalized on its own, but they share ONE chemical
//! potential — that is what makes the pieces a single system rather than a
//! collection of fragments. At positive temperature a bracketed solve uses
//!
//! ```text
//!   N_el = Σ_α Σ_p  n^α_cent,p · g · f(ε^α_p − ε_F)
//! ```
//!
//! where `n^α_cent,p` is the CENTRAL-REGION norm of subsystem `α`'s orbital `p`
//! — how much of that orbital lives on the atoms `α` is responsible for.
//!
//! # The entropy must carry the same weight
//!
//! ```text
//!   S_el^DC = −g k_B Σ_α Σ_p n^α_cent,p [ f ln f + (1−f) ln(1−f) ]
//! ```
//!
//! Summing subsystem spectra WITHOUT the central-region weight double-counts
//! every orbital that overlaps two buffers. That is not a small error: it
//! breaks the single-subsystem identity gate systematically, at any electronic
//! temperature, while every energy still looks like an energy.
//!
//! # Numerical stability is a requirement, not a nicety
//!
//! At 300 K, `k_B T ≈ 9.5e-4` Eh. A level `0.7` Eh below `ε_F` gives
//! `exp(β(ε−ε_F)) ≈ e^{-737}`, so `f` rounds to exactly `1.0` and `1 − f` to
//! exactly `0.0`. The textbook forms then evaluate
//!
//! ```text
//!   (1−f)·ln(1−f) → 0 · (−∞) = NaN
//!   2 k_B T ln(1−f) → −∞
//! ```
//!
//! and make every downstream energy non-finite. Deep levels are the NORMAL case for any
//! molecule with core-like valence orbitals, so this is reached immediately,
//! not in a corner. Both quantities are therefore evaluated through
//! [`softplus`], which is exact in both tails.

/// `ln(1 + eˣ)`, evaluated without overflow in either tail.
///
/// For large positive `x` the naive form overflows `eˣ`; for large negative `x`
/// it loses every significant digit. The shifted form `max(x,0) + ln(1 +
/// e^{−|x|})` is exact in both.
pub fn softplus(x: f64) -> f64 {
    if x > 0.0 {
        x + (-x).exp().ln_1p()
    } else {
        x.exp().ln_1p()
    }
}

/// Fermi–Dirac occupation `1/(1 + e^{βx})`, stable in both tails.
pub fn fermi_occupation(x: f64, kt: f64) -> f64 {
    if kt <= 0.0 {
        return if x < 0.0 {
            1.0
        } else if x > 0.0 {
            0.0
        } else {
            0.5
        };
    }
    crate::scf::thermal::fermi_pair(x / kt).0
}

/// The per-state grand-potential factor `k_B T ln(1 − f)`, in the numerically
/// stable form.
///
/// This is the factor the DC weight-gradient needs, and the plan flags it as
/// implementation-critical for two separate reasons:
///
/// 1. **it is not the T→0 form.** The published expression uses
///    `f·(ε − ε_F)`, which is the zero-temperature limit. The Mermin-consistent
///    factor is `k_B T ln(1 − f)`; they differ by the entropy term and agree as
///    `T → 0`. At the 300 K default the difference is negligible — which is why
///    the paper could use the simpler form — but the delocalized preset runs at
///    3000 K, where it is not.
/// 2. **the naive form is `−∞`.** `ln(1 − f)` with `f` rounded to `1.0`.
///
/// Written as `(ε − ε_F) − k_B T·softplus(β(ε − ε_F))`, which is algebraically
/// identical, exact for deep levels, and tends to `(ε − ε_F)` as `T → 0`
/// — connecting continuously to the published form.
pub fn grand_potential_factor(energy: f64, fermi_level: f64, kt: f64) -> f64 {
    let gap = energy - fermi_level;
    if kt <= 0.0 {
        return gap.min(0.0);
    }
    gap - kt * softplus(gap / kt)
}

/// `k_B T [f ln f + (1−f) ln(1−f)]` for one state — the entropy contribution,
/// NON-POSITIVE, in the stable form.
///
/// The even reduced-energy form preserves both tails, including tiny hole entropies.
pub fn entropy_factor(energy: f64, fermi_level: f64, kt: f64) -> f64 {
    if kt <= 0.0 {
        return 0.0;
    }
    kt * crate::scf::thermal::negative_entropy((energy - fermi_level) / kt)
}

/// One subsystem's spectrum with its central-region weights.
#[derive(Clone, Debug)]
pub struct WeightedSpectrum {
    /// Orbital energies (Eh), ascending.
    pub energies: Vec<f64>,
    /// The Mulliken population assigned to the central region. With a
    /// nonorthogonal AO basis this weight can lie outside [0, 1].
    pub central_norm: Vec<f64>,
}

/// The result of the global filling.
#[derive(Clone, Debug)]
pub struct GlobalFilling {
    /// `occupations[subsystem][orbital]` ∈ \[0,1\].
    pub occupations: Vec<Vec<f64>>,
    pub fermi_level: f64,
    /// `−T·S_el` (Eh, non-positive), central-region weighted.
    pub entropy_term: f64,
    /// Residual of the electron-count condition at the returned level.
    pub electron_residual: f64,
}

/// Solve for the global Fermi level and the weighted occupations.
///
/// `electrons` is the TOTAL electron count and `degeneracy` the spin factor
/// (2 restricted, 1 per spin channel).
pub fn global_filling(
    spectra: &[WeightedSpectrum],
    electrons: f64,
    degeneracy: f64,
    kt: f64,
) -> GlobalFilling {
    // The finite-temperature solve uses the shared weighted Fermi function.
    // At zero temperature coalesce each degenerate group before filling:
    // a shared chemical potential assigns equal occupations at equal energy,
    // even when the central Mulliken populations have opposite signs.
    let mut flat_energies = Vec::new();
    let mut flat_weights = Vec::new();
    for spectrum in spectra {
        for (&energy, &norm) in spectrum.energies.iter().zip(spectrum.central_norm.iter()) {
            flat_energies.push(energy);
            flat_weights.push(degeneracy * norm);
        }
    }
    if flat_energies.is_empty() || electrons == 0.0 {
        return GlobalFilling {
            occupations: spectra
                .iter()
                .map(|spectrum| vec![0.0; spectrum.energies.len()])
                .collect(),
            fermi_level: f64::NAN,
            entropy_term: 0.0,
            electron_residual: electrons,
        };
    }
    let (flat_occupations, fermi_level) = if kt <= 0.0 {
        cold_weighted_filling(&flat_energies, &flat_weights, electrons)
    } else {
        match crate::scf::weighted_fermi_occupations_with_level(
            &flat_energies,
            &flat_weights,
            electrons,
            kt,
        ) {
            Ok(result) => result,
            Err(_) => (vec![0.0; flat_energies.len()], f64::NAN),
        }
    };

    let mut occupations = Vec::with_capacity(spectra.len());
    let mut entropy_term = 0.0;
    let mut cursor = 0usize;
    let mut counted = 0.0f64;
    for spectrum in spectra {
        let mut row = Vec::with_capacity(spectrum.energies.len());
        for (&energy, &norm) in spectrum.energies.iter().zip(spectrum.central_norm.iter()) {
            let filling = flat_occupations[cursor];
            counted += degeneracy * norm * filling;
            row.push(filling);
            // The central-region weight is what stops an orbital shared by two
            // buffers from contributing its entropy twice.
            entropy_term += degeneracy * norm * entropy_factor(energy, fermi_level, kt);
            cursor += 1;
        }
        occupations.push(row);
    }
    GlobalFilling {
        occupations,
        fermi_level,
        entropy_term,
        electron_residual: counted - electrons,
    }
}

/// Fill one common occupation per energy group. The first upward crossing
/// sets the frontier when the signed count has more than one crossing.
fn cold_weighted_filling(energies: &[f64], weights: &[f64], target: f64) -> (Vec<f64>, f64) {
    let mut order: Vec<_> = (0..energies.len()).collect();
    order.sort_by(|&left, &right| energies[left].total_cmp(&energies[right]));
    let mut occupations = vec![0.0; order.len()];
    let mut counted = 0.0;
    let mut level = f64::NAN;
    let count_tolerance = 8.0 * f64::EPSILON * target.max(1.0);
    let mut remaining = order.as_slice();
    while let Some((&first, tail)) = remaining.split_first() {
        let energy = energies[first];
        let group_tolerance = 8.0 * f64::EPSILON * energy.abs().max(1.0);
        let end = 1 + tail.partition_point(|&index| energies[index] - energy <= group_tolerance);
        let (group, rest) = remaining.split_at(end);
        let weight: f64 = group.iter().map(|&index| weights[index]).sum();
        let next_count = counted + weight;
        let fraction = if next_count > target + count_tolerance {
            (target - counted) / weight
        } else {
            1.0
        };
        for &index in group {
            occupations[index] = fraction;
        }
        level = energy;
        if fraction < 1.0 {
            break;
        }
        if (next_count - target).abs() <= count_tolerance {
            if let Some(&next) = rest.first() {
                level = 0.5 * energy + 0.5 * energies[next];
            }
            break;
        }
        counted = next_count;
        remaining = rest;
    }
    (occupations, level)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The deep-level trap, directly. At 300 K a level 0.7 Eh below `ε_F` has
    /// `f == 1.0` and `1 − f == 0.0` EXACTLY in f64, so the textbook forms give
    /// NaN and −∞. Both stable forms must stay finite and take their `T → 0`
    /// values.
    #[test]
    fn deep_levels_do_not_produce_nan_or_infinity() {
        let kt = 300.0 * 3.166_808_578_545_117e-06;
        for gap in [-0.7f64, -1.5, -5.0, -50.0] {
            // Confirm the trap is real for this fixture, so the test is not
            // quietly exercising a regime where the naive form would be fine.
            let naive_filling = 1.0 / (1.0 + (gap / kt).exp());
            assert_eq!(
                1.0 - naive_filling,
                0.0,
                "gap {gap}: 1-f must underflow to exactly zero for this test to mean anything"
            );

            let factor = grand_potential_factor(gap, 0.0, kt);
            assert!(factor.is_finite(), "grand potential factor at gap {gap}");
            assert!(
                (factor - gap).abs() < 1.0e-12,
                "deep levels must give (eps - eps_F): {factor} vs {gap}"
            );
            let entropy = entropy_factor(gap, 0.0, kt);
            assert!(entropy.is_finite(), "entropy factor at gap {gap}");
            assert!(
                entropy.abs() < 1.0e-12,
                "a fully occupied level carries no entropy: {entropy}"
            );
        }
        // ...and the empty tail.
        for gap in [0.7f64, 5.0, 50.0] {
            assert!(grand_potential_factor(gap, 0.0, kt).abs() < 1.0e-12);
            assert!(entropy_factor(gap, 0.0, kt).abs() < 1.0e-12);
        }
    }

    /// `softplus` must be exact in both tails, where the naive form is not.
    #[test]
    fn softplus_survives_both_tails() {
        assert!((softplus(800.0) - 800.0).abs() < 1.0e-9, "positive tail");
        assert!(
            softplus(-800.0) >= 0.0 && softplus(-800.0) < 1.0e-300,
            "negative tail"
        );
        assert!((softplus(0.0) - 2.0f64.ln()).abs() < 1.0e-15);
        // The naive form really does overflow, so the shift is load-bearing.
        assert!((1.0f64 + 800.0f64.exp()).ln().is_infinite());
    }

    /// The entropy factor must equal the textbook expression wherever the
    /// textbook expression is computable.
    #[test]
    fn the_stable_entropy_matches_the_textbook_form_in_range() {
        let kt = 0.01;
        for gap in [-0.05f64, -0.01, 0.0, 0.01, 0.05] {
            let filling = 1.0 / (1.0 + (gap / kt).exp());
            let textbook = kt * (filling * filling.ln() + (1.0 - filling) * (1.0 - filling).ln());
            let stable = entropy_factor(gap, 0.0, kt);
            assert!(
                (stable - textbook).abs() < 1.0e-14,
                "gap {gap}: stable {stable} vs textbook {textbook}"
            );
        }
    }

    /// The global filling must conserve the electron count, and it must do so
    /// with the CENTRAL-REGION weights — a shared orbital counted twice would
    /// give a level that satisfies a different equation.
    #[test]
    fn an_empty_spin_channel_has_zero_entropy_at_finite_temperature() {
        let spectra = [WeightedSpectrum {
            energies: vec![-0.1, 0.2],
            central_norm: vec![0.8, 0.7],
        }];
        let result = global_filling(&spectra, 0.0, 1.0, 0.01);
        assert_eq!(result.occupations, vec![vec![0.0; 2]]);
        assert_eq!(result.electron_residual, 0.0);
        assert_eq!(result.entropy_term, 0.0);
        assert!(result.fermi_level.is_nan());
    }

    #[test]
    fn the_global_filling_conserves_the_weighted_electron_count() {
        let spectra = vec![
            WeightedSpectrum {
                energies: vec![-1.0, -0.5, -0.2, 0.3, 0.8],
                central_norm: vec![1.0, 0.6, 0.5, 0.4, 1.0],
            },
            WeightedSpectrum {
                energies: vec![-0.9, -0.45, -0.15, 0.35, 0.9],
                central_norm: vec![0.0, 0.4, 0.5, 0.6, 0.0],
            },
        ];
        for kt in [0.0f64, 9.5e-4, 9.5e-3] {
            let filling = global_filling(&spectra, 6.0, 2.0, kt);
            assert!(
                filling.electron_residual.abs() < 1.0e-9,
                "kt {kt}: electron residual {}",
                filling.electron_residual
            );
            assert!(filling.fermi_level.is_finite());
            assert!(
                filling.entropy_term <= 0.0,
                "the entropy term must be non-positive, got {}",
                filling.entropy_term
            );
            if kt == 0.0 {
                assert_eq!(filling.entropy_term, 0.0, "no smearing, no entropy");
            }
        }
    }

    /// Every occupation must lie in [0,1] and be monotone in the energy: a
    /// filling that is not is a Newton solve that left its bracket.
    #[test]
    fn occupations_are_physical_and_monotone() {
        let spectra = vec![WeightedSpectrum {
            energies: (0..40).map(|index| -1.0 + 0.05 * index as f64).collect(),
            central_norm: vec![1.0; 40],
        }];
        let filling = global_filling(&spectra, 20.0, 2.0, 5.0e-3);
        let row = &filling.occupations[0];
        for &value in row {
            assert!(
                (0.0..=1.0).contains(&value),
                "occupation {value} out of range"
            );
        }
        for window in row.windows(2) {
            assert!(
                window[1] <= window[0] + 1.0e-15,
                "occupations must decrease with energy"
            );
        }
    }
}
