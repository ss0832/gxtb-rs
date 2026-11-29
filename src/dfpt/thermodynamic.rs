// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Thermodynamic source legs for the generalized finite-temperature response.
//!
//! This is the diagonal occupation channel, not a replacement for orbital
//! CPSCF. The caller supplies the FULL eigenvalue response (including the
//! induced Fock and moving metric). Temperature is represented by kT in Eh.
//! Canonical constraints and reservoir chemical potentials are kept separate:
//! df = -theta [de - dmu - (e-mu) d(kT)/(kT)].
//! The same channel applies to scalar or spinorial band eigenstates; conserved
//! spin populations are an explicit ensemble choice, never inferred from SOC.

use crate::response::perturbation::KCoupling;
use crate::response::solver::{DenseField, ResponseSystem};
use crate::{GxtbError, Result};

/// Constraints on populations in a static, uniform thermal response.
#[derive(Clone, Debug, PartialEq)]
pub enum Ensemble {
    /// One conserved total particle number; the channels exchange particles.
    Canonical,
    /// Each stored channel conserves its own population (collinear UHF).
    FixedChannelPopulations,
    /// Externally specified chemical-potential changes, one per channel.
    GrandCanonical { delta_mu: Vec<f64> },
}

#[derive(Clone, Debug)]
pub struct ThermalOccupationResponse {
    /// Chemical-potential response (Eh), one entry per channel.
    pub delta_mu: Vec<f64>,
    /// Occupation response in `[channel][k][band]` order.
    pub delta_f: Vec<Vec<Vec<f64>>>,
    /// Measured particle-number response per channel, including k weights.
    /// This need not vanish in the grand-canonical ensemble.
    pub delta_particles: Vec<f64>,
    /// Positive density of states per channel (Eh^-1).
    pub fermi_dos: Vec<f64>,
}

/// An equilibrium k point represented only by the data used in an occupation
/// derivative. Eigenvectors and orbital-response matrices are unnecessary.
#[derive(Clone, Copy, Debug)]
pub struct ThermalBandPoint<'a> {
    pub energies: &'a [f64],
    pub weight: f64,
    pub smearing: crate::response::solver::FermiDiracSmearing,
}

/// Apply the equilibrium occupation channel to simultaneous Hamiltonian,
/// temperature and chemical-potential sources. No finite differences.
///
/// Dynamic occupation relaxation is NOT this equilibrium operation. In
/// particular a retarded omega -> 0 limit need not equal an isothermal
/// derivative. Finite-q and d/dk sources must use their own density channel.
pub fn occupation_response<S: DenseField>(
    system: &ResponseSystem<S>,
    delta_eps: &[Vec<Vec<f64>>],
    delta_kt: f64,
    ensemble: &Ensemble,
) -> Result<ThermalOccupationResponse> {
    let invalid = |s: &str| GxtbError::InvalidInput(format!("thermal response: {s}"));
    let uniform = match system.coupling {
        KCoupling::Molecular => true,
        KCoupling::Bloch { q } => q.iter().all(|&v| v == 0.0),
        KCoupling::BlochDk { .. } => false,
    };
    if !uniform {
        return Err(invalid("global thermal sources require q=0, not d/dk"));
    }
    let bands = system
        .pairs
        .iter()
        .map(|channel| {
            channel
                .iter()
                .map(|pair| {
                    Ok(ThermalBandPoint {
                        energies: pair.right.energies(),
                        weight: pair.weight,
                        smearing: pair.right.smearing().ok_or_else(|| {
                            invalid("thermal derivatives require an explicitly finite-temperature reference")
                        })?,
                    })
                })
                .collect::<Result<Vec<_>>>()
        })
        .collect::<Result<Vec<_>>>()?;
    occupation_response_from_bands(&bands, delta_eps, delta_kt, ensemble)
}

/// Apply the equilibrium occupation channel directly to weighted band energies
/// and their full eigenvalue shifts. The order is channel, k point, band.
pub fn occupation_response_from_bands(
    bands: &[Vec<ThermalBandPoint<'_>>],
    delta_eps: &[Vec<Vec<f64>>],
    delta_kt: f64,
    ensemble: &Ensemble,
) -> Result<ThermalOccupationResponse> {
    let invalid = |s: &str| GxtbError::InvalidInput(format!("thermal response: {s}"));
    let channels = bands.len();
    if channels == 0 || !delta_kt.is_finite() || delta_eps.len() != channels {
        return Err(invalid(
            "non-finite temperature source or wrong channel count",
        ));
    }
    if let Ensemble::GrandCanonical { delta_mu } = ensemble {
        if delta_mu.len() != channels || delta_mu.iter().any(|x| !x.is_finite()) {
            return Err(invalid(
                "one finite chemical-potential source is required per channel",
            ));
        }
    }
    let mut dos = vec![0.0; channels];
    let mut numerators = vec![0.0; channels];
    let mut slopes = Vec::new();
    let mut drives = Vec::new();
    let mut common_level: Option<f64> = None;
    let mut common_temperature: Option<f64> = None;
    for (s, (pairs, shifts)) in bands.iter().zip(delta_eps).enumerate() {
        if pairs.is_empty() || pairs.len() != shifts.len() {
            return Err(invalid("wrong k-point count"));
        }
        let mut channel_slopes = Vec::new();
        let mut channel_drives = Vec::new();
        let mut channel_level = None;
        for (pair, de) in pairs.iter().zip(shifts) {
            let eps = pair.energies;
            if eps.is_empty()
                || de.len() != eps.len()
                || de.iter().chain(eps).any(|x| !x.is_finite())
                || !pair.weight.is_finite()
                || pair.weight <= 0.0
            {
                return Err(invalid("invalid eigenvalue response shape or values"));
            }
            let smearing = pair.smearing;
            let mu = smearing.fermi_level();
            if common_temperature.is_some_and(|old| old != smearing.kt()) {
                return Err(invalid(
                    "one equilibrium reference requires a common temperature",
                ));
            }
            common_temperature = Some(smearing.kt());
            if channel_level.is_some_and(|old: f64| old != mu) {
                return Err(invalid(
                    "k points in one channel have different chemical potentials",
                ));
            }
            channel_level = Some(mu);
            if matches!(ensemble, Ensemble::Canonical) {
                if common_level.is_some_and(|old| old != mu) {
                    return Err(invalid(
                        "a shared canonical reservoir requires a common reference chemical potential",
                    ));
                }
                common_level = Some(mu);
            }
            let mut row_slopes = Vec::new();
            let mut row_drives = Vec::new();
            for (&e, &shift) in eps.iter().zip(de) {
                let theta = smearing.diagonal_ratio(e);
                let drive = shift - (e - mu) * delta_kt / smearing.kt();
                if !drive.is_finite() {
                    return Err(invalid("thermal drive overflow"));
                }
                dos[s] += pair.weight * theta;
                numerators[s] += pair.weight * theta * drive;
                row_slopes.push(theta);
                row_drives.push(drive);
            }
            channel_slopes.push(row_slopes);
            channel_drives.push(row_drives);
        }
        slopes.push(channel_slopes);
        drives.push(channel_drives);
    }
    let ratio = |n: f64, d: f64| -> Result<f64> {
        if !n.is_finite() || !d.is_finite() {
            return Err(invalid("population constraint overflow"));
        }
        let value = if d == 0.0 { 0.0 } else { n / d };
        if value.is_finite() {
            Ok(value)
        } else {
            Err(invalid("chemical-potential response overflow"))
        }
    };
    let delta_mu = match ensemble {
        Ensemble::GrandCanonical { delta_mu } => delta_mu.clone(),
        Ensemble::Canonical => vec![ratio(numerators.iter().sum(), dos.iter().sum())?; channels],
        Ensemble::FixedChannelPopulations => numerators
            .iter()
            .zip(&dos)
            .map(|(&n, &d)| ratio(n, d))
            .collect::<Result<Vec<_>>>()?,
    };
    let mut delta_particles = vec![0.0; channels];
    let mut delta_f = drives;
    for s in 0..channels {
        for k in 0..delta_f[s].len() {
            for n in 0..delta_f[s][k].len() {
                let df = -slopes[s][k][n] * (delta_f[s][k][n] - delta_mu[s]);
                if !df.is_finite() {
                    return Err(invalid("occupation response overflow"));
                }
                delta_f[s][k][n] = df;
                delta_particles[s] += bands[s][k].weight * df;
            }
        }
    }
    if delta_particles.iter().any(|v| !v.is_finite()) {
        return Err(invalid("particle-number response overflow"));
    }
    Ok(ThermalOccupationResponse {
        delta_mu,
        delta_f,
        delta_particles,
        fermi_dos: dos,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::matrix::Matrix;
    use crate::response::perturbation::OperatorParity;
    use crate::response::solver::{BandBlock, FermiDiracSmearing, KPair, SolverPolicy, SpinLayout};

    fn system(levels: &[f64]) -> ResponseSystem<f64> {
        let pairs = levels
            .iter()
            .map(|&mu| {
                let thermal =
                    FermiDiracSmearing::new(0.03, mu, if levels.len() == 1 { 2.0 } else { 1.0 })
                        .unwrap();
                let eps = vec![-0.08, -0.012, 0.031, 0.14];
                let occupations = eps.iter().map(|&e| thermal.occupation(e)).collect();
                vec![KPair::gamma(
                    BandBlock::smeared(Matrix::identity(4), eps, occupations, thermal).unwrap(),
                )]
            })
            .collect();
        ResponseSystem::new(
            pairs,
            if levels.len() == 1 {
                SpinLayout::Restricted
            } else {
                SpinLayout::Unrestricted
            },
            KCoupling::Molecular,
            OperatorParity::Hermitian,
            SolverPolicy::default(),
        )
        .unwrap()
    }

    #[test]
    fn thermal_and_reservoir_sources_match_fermi_distribution_differences() {
        let system = system(&[0.004]);
        let de = vec![vec![vec![0.013, -0.008, 0.024, 0.005]]];
        let dkt = 0.007;
        let dmu = -0.002;
        let response = occupation_response(
            &system,
            &de,
            dkt,
            &Ensemble::GrandCanonical {
                delta_mu: vec![dmu],
            },
        )
        .unwrap();
        let eps = system.pairs[0][0].right.energies();
        for (i, &e) in eps.iter().enumerate() {
            let f = |h| {
                FermiDiracSmearing::new(0.03 + h * dkt, 0.004 + h * dmu, 2.0)
                    .unwrap()
                    .occupation(e + h * de[0][0][i])
            };
            let h = 1e-4;
            let fd = (f(h) - f(-h)) / (2.0 * h);
            assert!((fd - response.delta_f[0][0][i]).abs() < 1e-9);
        }
        assert!(response.delta_particles[0].abs() > 1e-3);
    }

    #[test]
    fn canonical_and_separate_spin_constraints_are_distinct() {
        let common = system(&[0.004, 0.004]);
        let de = vec![
            vec![vec![0.001, -0.002, 0.004, 0.0]],
            vec![vec![-0.006, 0.003, 0.001, 0.002]],
        ];
        let shared = occupation_response(&common, &de, 0.007, &Ensemble::Canonical).unwrap();
        assert!(shared.delta_particles.iter().sum::<f64>().abs() < 1e-14);
        assert!(shared.delta_particles[0].abs() > 1e-3);
        let separate = system(&[0.004, -0.006]);
        let split =
            occupation_response(&separate, &de, 0.007, &Ensemble::FixedChannelPopulations).unwrap();
        assert!(split.delta_particles.iter().all(|n| n.abs() < 1e-14));
        assert!((split.delta_mu[0] - split.delta_mu[1]).abs() > 1e-4);
        assert!(occupation_response(&separate, &de, 0.0, &Ensemble::Canonical).is_err());
    }

    #[test]
    fn a_frozen_channel_keeps_zero_response_in_every_population_ensemble() {
        let kt = 0.01;
        let shift_kt = 0.002;
        let energies = [[-0.011, 0.022], [0.014, 0.037]];
        let deep = [-12.0, 12.0];
        let weights = [0.23, 0.77];
        let model = FermiDiracSmearing::new(kt, 0.0, 1.0).unwrap();
        let bands = vec![
            (0..2).map(|i| ThermalBandPoint {
                energies: &energies[i], weight: weights[i], smearing: model,
            }).collect(),
            (0..2).map(|i| ThermalBandPoint {
                energies: &deep, weight: weights[i], smearing: model,
            }).collect(),
        ];
        let shifts = vec![
            vec![vec![0.018, -0.012], vec![-0.004, 0.013]],
            vec![vec![-0.011, 0.007], vec![0.014, 0.011]],
        ];
        let mut numerator = 0.0;
        let mut denominator = 0.0;
        for k in 0..2 {
            for n in 0..2 {
                let f = 1.0 / (1.0 + (energies[k][n] / kt).exp());
                let weight = weights[k] * f * (1.0 - f) / kt;
                numerator += weight * (shifts[0][k][n] - energies[k][n] * shift_kt / kt);
                denominator += weight;
            }
        }
        let shared = numerator / denominator;
        for (ensemble, dmu, frozen_dmu) in [
            (Ensemble::Canonical, shared, shared),
            (Ensemble::FixedChannelPopulations, shared, 0.0),
            (Ensemble::GrandCanonical { delta_mu: vec![0.005, -0.011] }, 0.005, -0.011),
        ] {
            let actual = occupation_response_from_bands(&bands, &shifts, shift_kt, &ensemble)
                .unwrap();
            assert_eq!(actual.fermi_dos[1], 0.0);
            assert_eq!(actual.delta_particles[1], 0.0);
            assert!(actual.delta_f[1].iter().flatten().all(|value| *value == 0.0));
            assert!((actual.delta_mu[0] - dmu).abs() < 1.0e-14);
            assert!((actual.delta_mu[1] - frozen_dmu).abs() < 1.0e-14);
            let expected_particles = denominator * dmu - numerator;
            assert!((actual.delta_particles[0] - expected_particles).abs() < 1.0e-13);
            for k in 0..2 {
                for n in 0..2 {
                    let occupation = |step: f64| {
                        let eps = energies[k][n] + step * (shifts[0][k][n] - dmu);
                        1.0 / (1.0 + (eps / (kt + step * shift_kt)).exp())
                    };
                    let h = 1.0e-5;
                    let finite = (occupation(h) - occupation(-h)) / (2.0 * h);
                    assert!((actual.delta_f[0][k][n] - finite).abs() < 1.0e-9);
                }
            }
        }
    }

    #[test]
    fn uniform_energy_shift_is_a_canonical_null_direction() {
        let system = system(&[0.004]);
        let response =
            occupation_response(&system, &[vec![vec![0.27; 4]]], 0.0, &Ensemble::Canonical)
                .unwrap();
        assert!((response.delta_mu[0] - 0.27).abs() < 1e-15);
        assert!(response.delta_f[0][0].iter().all(|v| v.abs() < 1e-14));
        assert!(
            occupation_response(
                &system,
                &[vec![vec![0.0; 4]]],
                f64::NAN,
                &Ensemble::Canonical
            )
            .is_err()
        );
    }
}
