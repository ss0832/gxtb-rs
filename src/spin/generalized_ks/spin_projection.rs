// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Total-spin weights of a normalized determinant by SU(2) character projection.
//! The spin projection follows the group formulation of [Jiménez-Hoyos
//! et al., J. Chem. Phys. 136, 164109 (2012)](https://doi.org/10.1063/1.4705280).

use std::f64::consts::{PI, TAU};

use faer::{Mat, Side, c64};

use super::invalid;
use crate::error::Result;
use crate::magnetic::quadrature::gauss_legendre;
use crate::matrix::Matrix;
use crate::response::solver::DenseField;
use crate::spin::noncollinear::SpinorOrbitals;

mod ensemble;
pub(super) use ensemble::thermal_spin_weights;

/// Probability of one total-spin subspace, summed over all its components.
#[derive(Clone, Debug)]
pub struct TotalSpinWeight {
    /// Twice the total spin quantum number, an integer.
    pub two_s: usize,
    /// Spin multiplicity, 2S+1.
    pub multiplicity: usize,
    /// Normalized weight as a fraction.
    pub weight: f64,
}

/// SU(2) projection and independent quality checks in dimensionless spin units.
#[derive(Clone, Debug)]
pub struct TotalSpinAnalysis {
    /// Total-spin weights, from lowest to highest allowed total spin.
    pub weights: Vec<TotalSpinWeight>,
    /// Expectation of S² from the weights.
    pub spin_squared: f64,
    /// Independent expectation of S² from the Wick contractions, conditioned
    /// on the specified electron sector for a thermal ensemble.
    pub determinant_spin_squared: f64,
    /// Absolute difference between the two spin-squared values.
    pub spin_squared_residual: f64,
    /// Absolute normalization defect of the unclipped projected weights.
    pub normalization_residual: f64,
    /// Largest magnitude imaginary part of any raw projected weight.
    pub imaginary_residual: f64,
    /// Minimum real weight before clipping negative roundoff.
    pub minimum_raw_weight: f64,
    /// Number of sampled SU(2) rotations.
    pub quadrature_points: usize,
    /// Maximum defect of the projected spinor Gram matrix from the identity.
    /// A thermal ensemble checks the entire spinor frame.
    pub occupied_metric_residual: f64,
    /// Electron-number sector of a number-conditioned Fermi ensemble.
    pub conditional_electron_count: Option<usize>,
    /// Probability of that sector in the unconditioned Fermi ensemble.
    pub sector_probability: Option<f64>,
}

/// Resolve a spinor determinant into total-spin multiplets with SU(2)
/// character integration. The spatial metric supplies the overlap for both
/// spin components. The rule integrates the finite determinant polynomial
/// at a degree fixed by the integer electron count.
///
/// # Errors
/// Inconsistent spinor shapes or occupations, nonorthonormal occupied
/// spinors, or a projection that does not pass its normalization,
/// positivity, reality and independent spin-squared checks.
pub fn spinor_spin_weights(
    orbitals: &SpinorOrbitals,
    overlap: &Matrix,
) -> Result<TotalSpinAnalysis> {
    let nao = overlap.nrows();
    let nbands = orbitals.re.ncols();
    let n = orbitals.occupied.len();
    if nao != overlap.ncols()
        || orbitals.re.nrows() != 2 * nao
        || orbitals.im.nrows() != 2 * nao
        || orbitals.im.ncols() != nbands
        || n > 2 * nao
        || orbitals.occupied.iter().any(|&i| i >= nbands)
    {
        return Err(invalid(
            "inconsistent spinor orbital, occupation or metric shape for spin projection",
        ));
    }
    let coefficients = |spin: usize| {
        Mat::from_fn(nao, n, |row, k| {
            let i = spin * nao + row;
            let j = orbitals.occupied[k];
            c64::new(orbitals.re[(i, j)], orbitals.im[(i, j)])
        })
    };
    let alpha = coefficients(0);
    let beta = coefficients(1);
    let metric = Mat::from_fn(nao, nao, |i, j| c64::new(overlap[(i, j)], 0.0));
    let overlap_alpha = mul(&metric, &alpha)?;
    let overlap_beta = mul(&metric, &beta)?;
    let aa = mul(&adjoint(&alpha), &overlap_alpha)?;
    let ab = mul(&adjoint(&alpha), &overlap_beta)?;
    let ba = adjoint(&ab);
    let bb = mul(&adjoint(&beta), &overlap_beta)?;

    let mut occupied_metric_residual = 0.0_f64;
    for i in 0..n {
        for j in 0..n {
            let id = if i == j { 1.0 } else { 0.0 };
            let residual = aa[(i, j)] + bb[(i, j)] - c64::new(id, 0.0);
            let norm = residual.re.hypot(residual.im);
            if !norm.is_finite() {
                return Err(invalid("a nonfinite occupied spinor metric"));
            }
            occupied_metric_residual = occupied_metric_residual.max(norm);
        }
    }
    if occupied_metric_residual > 1.0e-9 {
        return Err(invalid(format!(
            "occupied spinors are not orthonormal in the supplied metric ({occupied_metric_residual:.3e})"
        )));
    }

    let pauli = [
        Mat::from_fn(n, n, |i, j| ab[(i, j)] + ba[(i, j)]),
        Mat::from_fn(n, n, |i, j| c64::new(0.0, -1.0) * (ab[(i, j)] - ba[(i, j)])),
        Mat::from_fn(n, n, |i, j| aa[(i, j)] - bb[(i, j)]),
    ];
    // Wick contraction for the squared one-body generator S_k.
    let determinant_spin_squared = 0.75 * n as f64
        + 0.25
            * pauli
                .iter()
                .map(|matrix| {
                    let trace = (0..n).map(|i| matrix[(i, i)].re).sum::<f64>();
                    let mut norm_squared = 0.0;
                    for i in 0..n {
                        for j in 0..n {
                            let value = matrix[(i, j)];
                            norm_squared += value.re * value.re + value.im * value.im;
                        }
                    }
                    trace * trace - norm_squared
                })
                .sum::<f64>();

    // Haar measure on the unit three-sphere is
    // (2/pi) sin²(t) dt dΩ/(4 pi). The determinant is polynomial in
    // (cos t, sin t * n_x, sin t * n_y, sin t * n_z) of degree N.
    let two_s: Vec<usize> = (n % 2..=n).step_by(2).collect();
    let theta_order = n + 1;
    let polar_order = n / 2 + 1;
    let azimuth_order = n + 1;
    let quadrature_points = theta_order
        .checked_mul(polar_order)
        .and_then(|size| size.checked_mul(azimuth_order))
        .ok_or_else(|| invalid("total-spin quadrature size overflow"))?;
    let angles: Vec<_> = (1..=theta_order)
        .map(|i| {
            let angle = PI * (i as f64) / ((theta_order + 1) as f64);
            let (sin, cos) = angle.sin_cos();
            let group_weight = 2.0 * sin * sin / ((theta_order + 1) as f64);
            let characters: Vec<_> = two_s
                .iter()
                .map(|&s| {
                    let dimension = (s + 1) as f64;
                    group_weight * dimension * (dimension * angle).sin() / sin
                })
                .collect();
            (sin, cos, characters)
        })
        .collect();
    let (polar_nodes, polar_weights) = gauss_legendre(polar_order);
    let mut sums = vec![(c64::new(0.0, 0.0), c64::new(0.0, 0.0)); two_s.len()];
    for (z, polar_weight) in polar_nodes.into_iter().zip(polar_weights) {
        let radius = (1.0 - z * z).sqrt();
        let direction_weight = 0.5 * polar_weight / azimuth_order as f64;
        for j in 0..azimuth_order {
            let azimuth = TAU * j as f64 / azimuth_order as f64;
            let (sin, cos) = azimuth.sin_cos();
            let axis = [radius * cos, radius * sin, z];
            let matrix = Mat::<c64>::from_fn(n, n, |i, j| {
                axis[0] * pauli[0][(i, j)] + axis[1] * pauli[1][(i, j)] + axis[2] * pauli[2][(i, j)]
            });
            let levels = if n == 0 {
                Vec::new()
            } else {
                let eigen = matrix.self_adjoint_eigen(Side::Lower).map_err(|error| {
                    invalid(format!("total-spin projection eigensolve: {error:?}"))
                })?;
                (0..n).map(|i| eigen.S()[i].re).collect()
            };
            for (sin, cos, coefficients) in &angles {
                // The occupied overlap is cos(t) I - i sin(t) n·B.
                let determinant = levels.iter().fold(c64::new(1.0, 0.0), |value, level| {
                    value * c64::new(*cos, -sin * level)
                });
                for ((sum, correction), coefficient) in sums.iter_mut().zip(coefficients) {
                    let addend = (direction_weight * coefficient) * determinant - *correction;
                    let next = *sum + addend;
                    *correction = (next - *sum) - addend;
                    *sum = next;
                }
            }
        }
    }

    let raw_norm = sums.iter().map(|(sum, _)| sum.re).sum::<f64>();
    let imaginary_residual = sums.iter().map(|(sum, _)| sum.im.abs()).fold(0.0, f64::max);
    let minimum_raw_weight = sums.iter().map(|(sum, _)| sum.re).fold(1.0, f64::min);
    let normalization_residual = (raw_norm - 1.0).abs();
    let tolerance = 1.0e-9;
    if !raw_norm.is_finite()
        || !imaginary_residual.is_finite()
        || normalization_residual > tolerance
        || imaginary_residual > tolerance
        || minimum_raw_weight < -tolerance
    {
        return Err(invalid(format!(
            "total-spin projection failed quality checks (normalization {normalization_residual:.3e}, imaginary {imaginary_residual:.3e}, minimum weight {minimum_raw_weight:.3e})"
        )));
    }
    let norm = sums.iter().map(|(sum, _)| sum.re.max(0.0)).sum::<f64>();
    let weights: Vec<_> = two_s
        .into_iter()
        .zip(sums)
        .map(|(two_s, (sum, _))| TotalSpinWeight {
            two_s,
            multiplicity: two_s + 1,
            weight: sum.re.max(0.0) / norm,
        })
        .collect();
    let spin_squared = weights
        .iter()
        .map(|entry| {
            let s = 0.5 * entry.two_s as f64;
            entry.weight * s * (s + 1.0)
        })
        .sum::<f64>();
    let spin_squared_residual = (spin_squared - determinant_spin_squared).abs();
    if !spin_squared_residual.is_finite() || spin_squared_residual > tolerance * (n as f64).max(1.0)
    {
        return Err(invalid(format!(
            "projected and determinant spin-squared disagree by {spin_squared_residual:.3e}"
        )));
    }
    Ok(TotalSpinAnalysis {
        weights,
        spin_squared,
        determinant_spin_squared,
        spin_squared_residual,
        normalization_residual,
        imaginary_residual,
        minimum_raw_weight,
        quadrature_points,
        occupied_metric_residual,
        conditional_electron_count: None,
        sector_probability: None,
    })
}

fn adjoint(matrix: &Mat<c64>) -> Mat<c64> {
    <c64 as DenseField>::dense_adjoint(matrix)
}

fn mul(a: &Mat<c64>, b: &Mat<c64>) -> Result<Mat<c64>> {
    <c64 as DenseField>::dense_mul(a, b)
}
