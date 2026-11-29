// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Total spin of the fixed-number sector of a quasifree Fermi ensemble.
//!
//! The generating determinant is the fermion trace identity of
//! [Klich](https://arxiv.org/abs/cond-mat/0209642). Number projection
//! extracts its z^N coefficient before the SU(2) character integral.

use super::super::{
    invalid,
    nuclear::{spatial_operator, spin_rotation_generator},
};
use super::{TotalSpinAnalysis, TotalSpinWeight, adjoint, mul, spinor_spin_weights};
use crate::error::Result;
use crate::magnetic::quadrature::gauss_legendre;
use crate::matrix::Matrix;
use crate::scf::thermal::fermi_pair;
use crate::spin::noncollinear::{SpinorFermiState, SpinorOrbitals};
use faer::{Mat, c64};
use std::f64::consts::{PI, TAU};

pub(in crate::spin::generalized_ks) fn thermal_spin_weights(
    orbitals: &SpinorOrbitals,
    energies: &[f64],
    overlap: &Matrix,
    thermal: &SpinorFermiState,
) -> Result<TotalSpinAnalysis> {
    let size = orbitals.re.ncols();
    if size != energies.len() || size != thermal.occupations.len() || size != 2 * overlap.nrows() {
        return Err(invalid(
            "the number-conditioned projection needs a complete spinor spectrum",
        ));
    }
    let count = thermal.occupations.iter().sum::<f64>().round() as usize;
    let Some(mu) = thermal.chemical_potential else {
        let mut analysis = spinor_spin_weights(orbitals, overlap)?;
        analysis.conditional_electron_count = Some(count);
        analysis.sector_probability = Some(1.0);
        return Ok(analysis);
    };
    let carriers: Vec<(f64, f64)> = energies
        .iter()
        .map(|&e| fermi_pair((e - mu) / thermal.kt))
        .collect();
    let partition = count_probability(&carriers, count, None);
    if !partition.is_finite() || partition <= 0.0 {
        return Err(invalid(
            "the Fermi ensemble has no representable probability in its requested electron sector",
        ));
    }
    let c = orbitals.to_complex();
    let ct = adjoint(&c);
    let metric = spatial_operator(overlap);
    let gram = mul(&mul(&ct, &metric)?, &c)?;
    let mut occupied_metric_residual = 0.0_f64;
    for i in 0..size {
        for j in 0..size {
            let x = gram[(i, j)] - c64::new(f64::from(i == j), 0.0);
            let defect = x.re.hypot(x.im);
            if !defect.is_finite() {
                return Err(invalid("the thermal spinor Gram matrix is nonfinite"));
            }
            occupied_metric_residual = occupied_metric_residual.max(defect);
        }
    }
    if occupied_metric_residual > 1e-9 {
        return Err(invalid("the thermal spinor basis is not orthonormal"));
    }
    let mut pauli = Vec::with_capacity(3);
    for axis in 0..3 {
        let generator = spin_rotation_generator(axis, size / 2);
        let g = mul(&mul(&ct, &mul(&metric, &generator)?)?, &c)?;
        pauli.push(Mat::from_fn(size, size, |i, j| {
            c64::new(0.0, 2.0) * g[(i, j)]
        }));
    }

    // Every character coefficient needs only harmonics up to N, even
    // though det(I-f+z f R) contains all electron sectors up to size.
    let two_s: Vec<_> = (count % 2..=count).step_by(2).collect();
    let angle_order = count + 1;
    let polar_order = count / 2 + 1;
    let azimuth_order = count + 1;
    let grid_size = angle_order
        .checked_mul(polar_order)
        .and_then(|n| n.checked_mul(azimuth_order))
        .ok_or_else(|| invalid("conditional spin projection quadrature size overflow"))?;
    let fourier_order = size + 1;
    let phase_grid: Vec<(c64, c64)> = (0..fourier_order)
        .map(|index| {
            let phase = TAU * index as f64 / fourier_order as f64;
            (
                unit(phase),
                unit(-(count as f64) * phase) / fourier_order as f64,
            )
        })
        .collect();
    let (nodes, widths) = gauss_legendre(polar_order);
    let mut weights = vec![Compensated::default(); two_s.len()];
    for (z, polar_weight) in nodes.into_iter().zip(widths) {
        let radial = (1.0 - z * z).sqrt();
        let sphere_weight = polar_weight / (2 * azimuth_order) as f64;
        for phi in 0..azimuth_order {
            let (sin_phi, cos_phi) = (TAU * phi as f64 / azimuth_order as f64).sin_cos();
            let axis = [radial * cos_phi, radial * sin_phi, z];
            let generator = Mat::from_fn(size, size, |i, j| {
                axis[0] * pauli[0][(i, j)] + axis[1] * pauli[1][(i, j)] + axis[2] * pauli[2][(i, j)]
            });
            for j in 1..=angle_order {
                let angle = PI * j as f64 / (angle_order + 1) as f64;
                let (sin, cos) = angle.sin_cos();
                let rotation = Mat::from_fn(size, size, |i, j| {
                    c64::new(if i == j { cos } else { 0.0 }, 0.0)
                        + c64::new(0.0, -sin) * generator[(i, j)]
                });
                let mut sector = Compensated::default();
                for &(phase, weight) in &phase_grid {
                    let matrix = Mat::from_fn(size, size, |i, j| {
                        phase * carriers[i].0 * rotation[(i, j)]
                            + c64::new(if i == j { carriers[i].1 } else { 0.0 }, 0.0)
                    });
                    sector.add(weight * determinant(matrix));
                }
                let value = sector.sum
                    * (sphere_weight * 2.0 * sin * sin / ((angle_order + 1) as f64 * partition));
                for (&two_s, weight) in two_s.iter().zip(&mut weights) {
                    let dimension = (two_s + 1) as f64;
                    weight.add(value * (dimension * (dimension * angle).sin() / sin));
                }
            }
        }
    }

    // Independent Wick contraction in the conditioned ensemble. The
    // single-particle term is 3N/4. The two-particle term uses the exact
    // joint probabilities for two distinct spinor occupations.
    let mut determinant_spin_squared = 0.75 * count as f64;
    if count >= 2 {
        for i in 0..size {
            for j in 0..i {
                let joint = carriers[i].0
                    * carriers[j].0
                    * count_probability(&carriers, count - 2, Some([i, j]))
                    / partition;
                for matrix in &pauli {
                    let transfer = matrix[(i, j)];
                    determinant_spin_squared += 0.5
                        * joint
                        * (matrix[(i, i)].re * matrix[(j, j)].re
                            - (transfer.re * transfer.re + transfer.im * transfer.im));
                }
            }
        }
    }
    let raw_norm = weights.iter().map(|entry| entry.sum.re).sum::<f64>();
    let normalization_residual = (raw_norm - 1.0).abs();
    let imaginary_residual = weights
        .iter()
        .map(|entry| entry.sum.im.abs())
        .fold(0.0, f64::max);
    let minimum_raw_weight = weights.iter().map(|entry| entry.sum.re).fold(1.0, f64::min);
    if !raw_norm.is_finite()
        || normalization_residual > 1e-9
        || imaginary_residual > 1e-9
        || minimum_raw_weight < -1e-9
    {
        return Err(invalid(
            "conditional Fermi spin weights failed normalization, reality or positivity",
        ));
    }
    let clipped_norm = weights
        .iter()
        .map(|entry| entry.sum.re.max(0.0))
        .sum::<f64>();
    let weights: Vec<_> = two_s
        .into_iter()
        .zip(weights)
        .map(|(two_s, entry)| TotalSpinWeight {
            two_s,
            multiplicity: two_s + 1,
            weight: entry.sum.re.max(0.0) / clipped_norm,
        })
        .collect();
    let spin_squared = weights
        .iter()
        .map(|entry| {
            let spin = entry.two_s as f64 / 2.0;
            entry.weight * spin * (spin + 1.0)
        })
        .sum::<f64>();
    let spin_squared_residual = (spin_squared - determinant_spin_squared).abs();
    if !spin_squared_residual.is_finite() || spin_squared_residual > 1e-9 * count.max(1) as f64 {
        return Err(invalid(format!(
            "conditioned and projected spin squared differ by {spin_squared_residual:.3e}"
        )));
    }
    Ok(TotalSpinAnalysis {
        weights,
        spin_squared,
        determinant_spin_squared,
        normalization_residual,
        spin_squared_residual,
        imaginary_residual,
        minimum_raw_weight,
        quadrature_points: grid_size,
        occupied_metric_residual,
        conditional_electron_count: Some(count),
        sector_probability: Some(partition),
    })
}

fn count_probability(carriers: &[(f64, f64)], n: usize, excluded: Option<[usize; 2]>) -> f64 {
    let mut probabilities = vec![0.0; n + 1];
    probabilities[0] = 1.0;
    for (i, &(f, hole)) in carriers.iter().enumerate() {
        if excluded.is_some_and(|indices| indices.contains(&i)) {
            continue;
        }
        for count in (1..=n).rev() {
            probabilities[count] = hole * probabilities[count] + f * probabilities[count - 1];
        }
        probabilities[0] *= hole;
    }
    probabilities[n]
}

fn determinant(mut matrix: Mat<c64>) -> c64 {
    let dim = matrix.nrows();
    let mut determinant = c64::new(1.0, 0.0);
    for col in 0..dim {
        let magnitude = |row: usize| matrix[(row, col)].re.hypot(matrix[(row, col)].im);
        let pivot = (col..dim)
            .max_by(|&i, &j| magnitude(i).total_cmp(&magnitude(j)))
            .unwrap();
        if magnitude(pivot) == 0.0 {
            return c64::new(0.0, 0.0);
        }
        if pivot != col {
            for j in col..dim {
                let previous = matrix[(col, j)];
                matrix[(col, j)] = matrix[(pivot, j)];
                matrix[(pivot, j)] = previous;
            }
            determinant = -determinant;
        }
        let diag = matrix[(col, col)];
        determinant *= diag;
        for i in col + 1..dim {
            let factor = matrix[(i, col)] / diag;
            for j in col + 1..dim {
                let element = matrix[(col, j)];
                matrix[(i, j)] -= factor * element;
            }
        }
    }
    determinant
}

fn unit(angle: f64) -> c64 {
    let (sin, cos) = angle.sin_cos();
    c64::new(cos, sin)
}

#[derive(Clone, Default)]
struct Compensated {
    sum: c64,
    correction: c64,
}

impl Compensated {
    fn add(&mut self, value: c64) {
        let addend = value - self.correction;
        let next = self.sum + addend;
        self.correction = (next - self.sum) - addend;
        self.sum = next;
    }
}
