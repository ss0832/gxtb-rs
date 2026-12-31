// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Fixed-geometry third and fourth derivatives of the CPCM-X restoring energy.
//!
//! The conductor and the averaging correction are quadratic in charge. Only
//! the COSMO-RS segment chemical potential contributes at these orders. See
//! [Stahn, Ehlert and Grimme](https://doi.org/10.1021/acs.jpca.3c04382)
//! for the CPCM-X model and [Klamt](https://doi.org/10.1021/j100007a062)
//! for the segment chemical potential.

use std::sync::Arc;

use super::RestoringCoupling;
use crate::error::{GxtbError, Result};
use crate::jet::Jet;
use crate::solvation::cosmors::HARTREE_TO_KCAL;

type PartialRows = Arc<Vec<[f64; 5]>>;

#[derive(Debug, Default)]
pub(super) struct HigherChargeCache {
    charges: Vec<u64>,
    third: Option<PartialRows>,
    fourth: Option<PartialRows>,
}

impl RestoringCoupling {
    /// Restoring energy composed with a fixed-geometry charge curve.
    pub(crate) fn fixed_geometry_energy_jet<const D: usize, const ORDER: usize, const N: usize>(
        &self,
        charges: &[Jet<D, ORDER, N>],
    ) -> Result<Jet<D, ORDER, N>> {
        let atoms = self.map.averaged_from_charge[0].len();
        if charges.len() != atoms {
            return Err(GxtbError::DimensionMismatch {
                context: "CPCM-X restoring energy charge curve".into(),
                expected: format!("{atoms} atomic charges"),
                actual: format!("{} atomic charges", charges.len()),
            });
        }
        let project = |row: &[f64]| {
            row.iter()
                .zip(charges)
                .fold(Jet::constant(0.0), |sum, (&weight, &charge)| sum + weight * charge)
        };
        let mut averaging = Jet::constant(0.0);
        let mut chemical_potential = Jet::constant(0.0);
        for (segment, &area) in self.map.areas.iter().enumerate() {
            let sigma = project(&self.map.density_from_charge[segment]);
            let mean = project(&self.map.averaged_from_charge[segment]);
            let ortho = project(&self.map.ortho_from_charge[segment]);
            let potential =
                project(&self.map.potential_from_charge[segment]) * super::BOHR_TO_ANGSTROM;
            averaging += area * potential * (mean - sigma);
            chemical_potential += area * self.log_term(mean, ortho);
        }
        Ok((averaging * super::averaging_correction_scale()
            + (self.beta * chemical_potential - self.lambda) / HARTREE_TO_KCAL)
            * self.strength)
    }

    /// Second derivative of the charge potential in two charge directions.
    pub(crate) fn charge_bilinear(
        &self,
        charges: &[f64],
        first: &[f64],
        second: &[f64],
    ) -> Result<Vec<f64>> {
        self.mixed_charge_potential::<3, 10>(charges, &[first, second])
    }

    /// Third derivative of the charge potential in three charge directions.
    pub(crate) fn charge_trilinear(
        &self,
        charges: &[f64],
        first: &[f64],
        second: &[f64],
        third: &[f64],
    ) -> Result<Vec<f64>> {
        self.mixed_charge_potential::<4, 15>(charges, &[first, second, third])
    }

    fn segment_partials<const ORDER: usize, const N: usize>(
        &self,
        charges: &[f64],
    ) -> Result<PartialRows> {
        let mut cache = self
            .higher_charge_responses
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if !charges
            .iter()
            .map(|q| q.to_bits())
            .eq(cache.charges.iter().copied())
        {
            *cache = HigherChargeCache {
                charges: charges.iter().map(|q| q.to_bits()).collect(),
                ..Default::default()
            };
        }
        let slot = if ORDER == 3 {
            &mut cache.third
        } else {
            &mut cache.fourth
        };
        if let Some(rows) = slot {
            return Ok(Arc::clone(rows));
        }

        let state = self.segment_state(charges);
        let mut partials = Vec::with_capacity(self.map.areas.len());
        for (segment, &area) in self.map.areas.iter().enumerate() {
            let jet = self.log_term(
                Jet::<2, ORDER, N>::variable(state.averaged[segment], 0),
                Jet::<2, ORDER, N>::variable(state.ortho[segment], 1),
            );
            let area_weight = self.strength * self.beta * area / HARTREE_TO_KCAL;
            let mut row = [0.0; 5];
            for (num_averaged, value) in row.iter_mut().enumerate().take(ORDER + 1) {
                let num_ortho = ORDER - num_averaged;
                *value = area_weight
                    * jet
                        .derivative(&[num_averaged as u8, num_ortho as u8])
                        .ok_or_else(|| {
                            GxtbError::InvalidInput(
                                "CPCM-X restoring derivative lies outside its Taylor order".into(),
                            )
                        })?;
            }
            partials.push(row);
        }
        let rows = Arc::new(partials);
        *slot = Some(Arc::clone(&rows));
        Ok(rows)
    }

    fn mixed_charge_potential<const ORDER: usize, const N: usize>(
        &self,
        charges: &[f64],
        directions: &[&[f64]],
    ) -> Result<Vec<f64>> {
        let atoms = self.map.averaged_from_charge[0].len();
        if charges.len() != atoms || directions.iter().any(|direction| direction.len() != atoms) {
            return Err(GxtbError::DimensionMismatch {
                context: "CPCM-X restoring charge response".into(),
                expected: format!("{atoms} atomic charges per vector"),
                actual: format!(
                    "{} reference charges, direction sizes {:?}",
                    charges.len(),
                    directions
                        .iter()
                        .map(|direction| direction.len())
                        .collect::<Vec<_>>(),
                ),
            });
        }
        let partials = self.segment_partials::<ORDER, N>(charges)?;
        let mut out = vec![0.0; atoms];
        for (segment, derivatives) in partials.iter().enumerate() {
            let average = &self.map.averaged_from_charge[segment];
            let ortho = &self.map.ortho_from_charge[segment];
            // The entry at k contracts k average-channel directions and
            // all remaining directions in the orthogonalized channel.
            let mut coefficients = [1.0, 0.0, 0.0, 0.0];
            for (index, direction) in directions.iter().enumerate() {
                let dx = average
                    .iter()
                    .zip(*direction)
                    .map(|(a, q)| a * q)
                    .sum::<f64>();
                let dy = ortho
                    .iter()
                    .zip(*direction)
                    .map(|(a, q)| a * q)
                    .sum::<f64>();
                for k in (1..=index + 1).rev() {
                    coefficients[k] = coefficients[k] * dy + coefficients[k - 1] * dx;
                }
                coefficients[0] *= dy;
            }
            let weighted_partials = coefficients.iter().take(directions.len() + 1);
            let vx = weighted_partials
                .clone()
                .zip(&derivatives[1..])
                .map(|(a, b)| a * b)
                .sum::<f64>();
            let vy = weighted_partials
                .zip(derivatives)
                .map(|(a, b)| a * b)
                .sum::<f64>();
            for ((value, a), b) in out.iter_mut().zip(average).zip(ortho) {
                *value += vx * a + vy * b;
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::calculator::GxtbCalculator;
    use crate::integrals::GeneratedScfOptions;
    use crate::molecule::{Atom, Molecule};
    use crate::parameters::ParameterStore;
    use crate::solvation::cpcmx::CpcmxMode;
    use crate::solvation::{SolvationRequest, SolvationState};

    fn potential_difference(
        restoring: &RestoringCoupling,
        charges: &[f64],
        directions: &[[f64; 3]],
        step: f64,
    ) -> Vec<f64> {
        let mut derivative = vec![0.0; charges.len()];
        let scale = (0.5 / step).powi(directions.len() as i32);
        for corner in 0usize..1 << directions.len() {
            let sampled: Vec<_> = charges
                .iter()
                .enumerate()
                .map(|(atom, q)| {
                    directions.iter().enumerate().fold(*q, |value, (index, d)| {
                        let sign = if corner >> index & 1 == 0 { 1.0 } else { -1.0 };
                        value + sign * step * d[atom]
                    })
                })
                .collect();
            let sign = if corner.count_ones() % 2 == 0 {
                1.0
            } else {
                -1.0
            };
            for (value, v) in derivative
                .iter_mut()
                .zip(restoring.charge_potential(&sampled))
            {
                *value += sign * v;
            }
        }
        derivative.into_iter().map(|value| scale * value).collect()
    }

    #[test]
    fn cpcmx_water_third_and_fourth_charge_derivatives_match_the_ordinary_potential() {
        let water = Molecule::new(
            [
                (8, [0.0, 0.0, 0.0]),
                (1, [1.46, 1.08, 0.0]),
                (1, [-1.43, 1.12, 0.03]),
            ]
            .into_iter()
            .map(|(atomic_number, position)| Atom {
                atomic_number,
                position,
            })
            .collect(),
            0,
        )
        .unwrap();
        let calculator = GxtbCalculator::new(ParameterStore::from_path("data/parameters").unwrap());
        let mut request = SolvationRequest::cpcmx_from_solvent_name(
            "data/parameters",
            "water",
            CpcmxMode::SelfConsistent,
        )
        .unwrap();
        request.grid_size = 110;
        let state = calculator
            .generate_scf_state(
                &water,
                GeneratedScfOptions {
                    solvation: Some(request),
                    ..Default::default()
                },
            )
            .unwrap();
        assert!(state.scc_converged);
        let SolvationState::Cpcmx { restoring, .. } =
            state.scc_potential.solvation_state().unwrap()
        else {
            panic!("SCF must include the restoring potential");
        };
        let charges = state.electronic_state.atomic_charges.as_ref().unwrap();
        let directions = [[0.8, -0.11, -0.69], [-0.4, 0.7, -0.3], [0.23, 0.31, -0.54]];
        let apply = |q: &[f64]| {
            let [x, y, z] = &directions;
            [
                restoring.charge_bilinear(q, x, y).unwrap(),
                restoring.charge_trilinear(q, x, y, z).unwrap(),
            ]
        };
        let measured = apply(charges);
        let different_charges = [charges[0] - 0.034, charges[1] + 0.012, charges[2] + 0.022];
        let modified = apply(different_charges.as_slice());
        assert_ne!(modified, measured);
        assert_eq!(apply(charges), measured);
        for (index, actual) in measured.iter().enumerate() {
            let directions = &directions[..index + 2];
            let references = [0.001, 0.0005, 0.00025, 0.000125]
                .map(|step| potential_difference(restoring, charges, directions, step));
            let deviation = |other: &[f64]| {
                actual
                    .iter()
                    .zip(other)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0, f64::max)
            };
            let raw = references.each_ref().map(|reference| deviation(reference));
            let richardson: Vec<_> = references[3]
                .iter()
                .zip(&references[2])
                .map(|(&fine, &coarse)| (4.0 * fine - coarse) / 3.0)
                .collect();
            let error = deviation(&richardson);
            let size = actual.iter().map(|v| v.abs()).fold(0.0, f64::max);
            println!(
                "CPCM-X restoring charge order {}, max magnitude {size:.8e}, FD errors {raw:?}, Richardson {error:.8e}",
                index + 3
            );
            assert!(size > 1e-8 && error < 5e-7 + 1e-5 * size);
        }
    }
}
