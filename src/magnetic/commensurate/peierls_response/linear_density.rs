// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Linear orbital density of the covariant generalized magnetic resolvent.
//!
//! See [Gonze and Zwanziger (2011)](https://doi.org/10.1103/PhysRevB.84.064445).

use faer::{Mat, c64};

use super::{FrozenPeierlsOptions, MagneticCell, SPEED_OF_LIGHT_AU};
use crate::error::{GxtbError, Result};
use crate::molecule::dot;

/// Field derivative of the covariant primitive AO density for one spin channel.
#[derive(Clone, Debug)]
pub struct FrozenPeierlsDensityDerivative {
    /// Cartesian unit normal of the field plane.
    pub field_axis: [f64; 3],
    /// Integer primitive lattice translation of each density block.
    pub translations: Vec<[i64; 3]>,
    /// First derivative of each AO density block, per Gaussian atomic unit
    /// of field, after removing the magnetic parallel-transport phase.
    pub images: Vec<Mat<c64>>,
    /// Field derivative of the primitive-cell electron count at fixed chemical
    /// potential, computed with the same AO metric and image weights.
    pub electron_count_derivative: f64,
    /// Chemical potential in Hartree and inside the sampled gap.
    pub chemical_potential: f64,
    /// Sampled indirect gap in Hartree.
    pub sampled_gap: f64,
    /// Maximum AO derivative change under contour doubling, in the same units
    /// as the reported density derivative.
    pub contour_difference: f64,
    /// Whether the two contours agree within the requested tolerance at the
    /// given momentum mesh.
    pub contour_converged: bool,
}

impl MagneticCell {
    /// Differentiate the phase-transported frozen Peierls density at zero
    /// field. This is the occupied contour of the analytic first-order
    /// inverse of `z S - F`, including the momentum derivatives of both
    /// operators and the explicit pair-midpoint Gaussian kinetic term when
    /// it is present. The field-independent image amplitudes and chemical
    /// potential are fixed. The density does not update shell charges or
    /// exchange in this derivative.
    ///
    /// # Errors
    /// As [Self::frozen_peierls_response].
    pub fn frozen_peierls_density_derivative(
        &self,
        options: FrozenPeierlsOptions,
    ) -> Result<FrozenPeierlsDensityDerivative> {
        let reference = self.frozen_reference(options)?;
        let n = self.orbitals();
        let positions = self
            .translations
            .iter()
            .map(|&t| self.cell_vector(t))
            .collect::<Vec<_>>();
        let mut integrals = [(); 2].map(|_| vec![Mat::<c64>::zeros(n, n); positions.len()]);
        for point in &reference.kpoints {
            let eigen = reference.field_free.solve_at(point.fractional)?;
            let mut slope = [(); 2].map(|_| [(); 2].map(|_| Mat::<c64>::zeros(n, n)));
            let mut kinetic = Mat::<c64>::zeros(n, n);
            self.for_each_folded_pair(
                point.cartesian,
                reference.axes,
                |image, ao, lever, phase, amplitudes| {
                    for (operator, value) in slope.iter_mut().zip(amplitudes) {
                        for (derivative, component) in operator.iter_mut().zip(lever) {
                            derivative[ao] += value * component;
                        }
                    }
                    if let Some(operators) = &self.gaussian_kinetic {
                        kinetic[ao] += phase * operators.coefficients(image, ao)[0];
                    }
                },
            );
            let to_bands = |matrix: Mat<c64>| eigen.vectors.adjoint() * matrix * &eigen.vectors;
            let [fock, overlap] = slope.map(|axes| axes.map(to_bands));
            let kinetic = to_bands(kinetic);
            for (samples, sum) in reference.contours.iter().zip(&mut integrals) {
                let inverse = first_order_inverse_integral(
                    &eigen.values,
                    &fock,
                    &overlap,
                    &kinetic,
                    reference.mu,
                    samples,
                );
                let density = &eigen.vectors * inverse * eigen.vectors.adjoint();
                for (block, &translation) in sum.iter_mut().zip(&positions) {
                    let angle = -dot(point.cartesian, translation);
                    let weight = c64::new(angle.cos(), angle.sin()) * point.weight
                        / (2.0 * SPEED_OF_LIGHT_AU);
                    for j in 0..n {
                        for i in 0..n {
                            block[(i, j)] += density[(i, j)] * weight;
                        }
                    }
                }
            }
        }
        let [coarse, images] = integrals;
        let mut electron_count_derivative = 0.0;
        let mut contour_difference = 0.0_f64;
        for (image, (derivative, coarse)) in images.iter().zip(&coarse).enumerate() {
            for j in 0..n {
                for i in 0..n {
                    let metric = self.images.values(image, (i, j))[1];
                    let population = (derivative[(i, j)] * metric.conj()).re;
                    let difference = (derivative[(i, j)] - coarse[(i, j)]).norm();
                    if !population.is_finite() || !difference.is_finite() {
                        return Err(GxtbError::InvalidInput(
                            "the frozen magnetic density contour produced a nonfinite coefficient"
                                .into(),
                        ));
                    }
                    electron_count_derivative += population;
                    contour_difference = contour_difference.max(difference);
                }
            }
        }
        Ok(FrozenPeierlsDensityDerivative {
            field_axis: reference.field_axis,
            translations: self.translations.clone(),
            images,
            electron_count_derivative,
            chemical_potential: reference.mu,
            sampled_gap: reference.sampled_gap,
            contour_difference,
            contour_converged: contour_difference <= options.contour_tolerance,
        })
    }
}

fn first_order_inverse_integral(
    energies: &[f64],
    fock: &[Mat<c64>; 2],
    overlap: &[Mat<c64>; 2],
    kinetic: &Mat<c64>,
    chemical_potential: f64,
    contour: &[(c64, c64)],
) -> Mat<c64> {
    let n = energies.len();
    let mut result = Mat::<c64>::zeros(n, n);
    let one = c64::new(1.0, 0.0);
    let imaginary = c64::new(0.0, 1.0);
    for &(z, weight) in contour {
        let green = energies
            .iter()
            .map(|&e| one / (z - (e - chemical_potential)))
            .collect::<Vec<_>>();
        let pencil = std::array::from_fn::<_, 2, _>(|a| {
            Mat::from_fn(n, n, |i, j| {
                let metric = overlap[a][(i, j)];
                (chemical_potential * metric - fock[a][(i, j)]) + z * metric
            })
        });
        let [x, y] = &pencil;
        // For b = B/(2c) and A = z S - F, the right star inverse gives
        // G1 = G0 [T1 + i(Dx A G0 Dy A - Dy A G0 Dx A)] G0.
        for j in 0..n {
            for i in 0..n {
                let cross = green
                    .iter()
                    .enumerate()
                    .map(|(l, &g)| (x[(i, l)] * y[(l, j)] - y[(i, l)] * x[(l, j)]) * g)
                    .sum::<c64>();
                result[(i, j)] +=
                    green[i] * (kinetic[(i, j)] + imaginary * cross) * green[j] * weight;
            }
        }
    }
    result
}

#[cfg(test)]
mod tests {
    use super::super::contour;
    use super::*;

    #[test]
    fn the_first_density_is_invariant_under_energy_origin_shift() {
        let energies = [-0.75, -0.75, 0.50];
        let chemical_potential = 0.125;
        let field = Mat::from_fn(3, 3, |i, j| match (i, j) {
            (0, 1) | (1, 0) => c64::new(0.25, 0.0),
            (1, 2) => c64::new(-0.125, 0.375),
            (2, 1) => c64::new(-0.125, -0.375),
            _ => c64::new(0.0, 0.0),
        });
        let zero = [Mat::zeros(3, 3), Mat::zeros(3, 3)];
        let samples = contour(chemical_potential - energies[0], 96);
        let evaluate = |offset| {
            first_order_inverse_integral(
                &energies.map(|e| e + offset),
                &zero,
                &zero,
                &field,
                chemical_potential + offset,
                &samples,
            )
        };
        let base = evaluate(0.0);
        let shifted = evaluate(2.0_f64.powi(44));
        for i in 0..3 {
            for j in 0..3 {
                let analytic = if (i < 2) == (j < 2) {
                    c64::new(0.0, 0.0)
                } else {
                    field[(i, j)] / (energies[0] - energies[2])
                };
                assert!((base[(i, j)] - analytic).norm() < 1e-13);
                assert_eq!(base[(i, j)], shifted[(i, j)]);
            }
        }
    }
}
