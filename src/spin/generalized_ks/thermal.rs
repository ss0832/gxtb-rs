// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Fixed-particle-number response of the spinor Mermin free energy.
//!
//! The thermal variational principle follows [Mermin](https://doi.org/10.1103/PhysRev.137.A1441).
//! The occupation and level response is the finite-temperature
//! counterpart of [de Gironcoli](https://doi.org/10.1103/PhysRevB.51.6773).

use faer::{Mat, c64};

use super::invalid;
use super::nuclear::{
    TangentSolver, add_complex, adjoint, append_rotation, frobenius, mul, spin_rotation_generator,
};
use crate::error::Result;
use crate::integrals::density_derivative::FillingRule;
use crate::matrix::Matrix;
use crate::spin::noncollinear::NoncollinearScfResult;

/// Add the thermally relaxed Cartesian contributions and return the maximum
/// preconditioned residual, spin-rotation nullity, and stability floor.
/// `record` receives each first-order density.
pub(super) fn add_response(
    hessian: &mut Matrix,
    record: &mut impl FnMut(&Mat<c64>),
    spinor: &NoncollinearScfResult,
    metric: &Mat<c64>,
    metric_derivatives: &[Mat<c64>],
    explicit_fock: &[Mat<c64>],
    kernel: &impl Fn(&Mat<c64>) -> Result<Mat<c64>>,
    spin_rotation_symmetry: bool,
) -> Result<(f64, usize, Option<f64>)> {
    let thermal = spinor
        .thermal
        .as_ref()
        .ok_or_else(|| invalid("missing Fermi occupations"))?;
    let energies = &spinor.orbital_energies;
    let occupations = &thermal.occupations;
    let coefficients = spinor.orbitals.to_complex();
    let m = coefficients.nrows();
    let frame = ThermalFrame::new(
        coefficients,
        energies,
        occupations,
        thermal.kt,
        thermal.chemical_potential,
    )?;
    let mut orbital_hessian = Mat::zeros(m * m, m * m);
    // L is the fixed-number density response. On the Hermitian tangent
    // space -L = B B†, so the symmetric response operator is I + B† K B.
    for column in 0..m * m {
        let mut unit = vec![0.0; m * m];
        unit[column] = 1.0;
        let ao = frame.to_ao(&frame.lift(&unit))?;
        let induced = frame.to_mo(&kernel(&ao)?)?;
        for (row, value) in frame.project(&induced).into_iter().enumerate() {
            orbital_hessian[(row, column)] = value;
        }
        orbital_hessian[(column, column)] += 1.0;
    }
    let mut rotations = Vec::new();
    if spin_rotation_symmetry {
        for axis in 0..3 {
            let generator = mul(metric, &spin_rotation_generator(axis, m / 2))?;
            let generator = frame.to_mo(&generator)?;
            // [G,f]_ij / sqrt(-L_ij) = (ε_i-ε_j) sqrt(-L_ij) G_ij.
            let rotation = Mat::from_fn(m, m, |i, j| {
                (energies[i] - energies[j]) * frame.sqrt_slope[(i, j)] * generator[(i, j)]
            });
            append_rotation(&mut rotations, pack(&rotation));
        }
    }
    let tangent = TangentSolver::from_matrix(orbital_hessian, &rotations, "")?;

    let diagonal = |weights: &[f64]| {
        Mat::from_fn(m, m, |i, j| {
            c64::new(if i == j { weights[i] } else { 0.0 }, 0.0)
        })
    };
    let density = frame.to_ao(&diagonal(occupations))?;
    let weighted_occupations: Vec<f64> = occupations
        .iter()
        .zip(energies)
        .map(|(f, e)| f * e)
        .collect();
    let weighted = frame.to_ao(&diagonal(&weighted_occupations))?;
    let inverse_metric = mul(&frame.coefficients, &frame.adjoint)?;
    let mut max_residual = 0.0_f64;
    for (b, ds) in metric_derivatives.iter().enumerate() {
        let metric_transport = mul(&inverse_metric, ds)?;
        let metric_change = |matrix: &Mat<c64>| -> Result<Mat<c64>> {
            let product = mul(&metric_transport, matrix)?;
            Ok(Mat::from_fn(m, m, |i, j| {
                -0.5 * (product[(i, j)] + product[(j, i)].conj())
            }))
        };
        let mut density_derivative = metric_change(&density)?;
        let mut weighted_derivative = metric_change(&weighted)?;
        let ds_mo = frame.to_mo(ds)?;
        let mut fock_mo = frame.to_mo(&explicit_fock[b])?;
        add_complex(&mut fock_mo, &frame.to_mo(&kernel(&density_derivative)?)?);
        for i in 0..m {
            for j in 0..m {
                fock_mo[(i, j)] -= 0.5 * (energies[i] + energies[j]) * ds_mo[(i, j)];
            }
        }
        let rhs: Vec<f64> = frame.project(&fock_mo).into_iter().map(|x| -x).collect();
        let (response, residual) = tangent.solve_real(&rhs, " Eh^1/2")?;
        max_residual = max_residual.max(residual);
        let electron_mo = frame.lift(&response);
        let electron_ao = frame.to_ao(&electron_mo)?;
        add_complex(&mut density_derivative, &electron_ao);
        add_complex(&mut fock_mo, &frame.to_mo(&kernel(&electron_ao)?)?);
        // Since f and ε commute, differentiate W = (f ε + ε f)/2
        // in the transported basis. This contains both the changes of
        // the fractional occupations and the perturbed eigenvalues.
        let electron_weighted = Mat::from_fn(m, m, |i, j| {
            0.5 * ((energies[i] + energies[j]) * electron_mo[(i, j)]
                + (occupations[i] + occupations[j]) * fock_mo[(i, j)])
        });
        add_complex(&mut weighted_derivative, &frame.to_ao(&electron_weighted)?);
        for a in 0..metric_derivatives.len() {
            hessian[(a, b)] += frobenius(&explicit_fock[a], &density_derivative)
                - frobenius(&metric_derivatives[a], &weighted_derivative);
        }
        record(&density_derivative);
    }
    Ok((max_residual, tangent.nullity, tangent.smallest))
}

struct ThermalFrame {
    coefficients: Mat<c64>,
    adjoint: Mat<c64>,
    sqrt_slope: Matrix,
    number_direction: Vec<f64>,
}

impl ThermalFrame {
    fn new(
        coefficients: Mat<c64>,
        energies: &[f64],
        occupations: &[f64],
        kt: f64,
        mu: Option<f64>,
    ) -> Result<Self> {
        let filling = FillingRule {
            origin: 0.0,
            level: mu.unwrap_or(f64::NAN),
            kt,
            cutoff: false,
        };
        let slope = filling.matrix(energies, occupations);
        if slope.data().iter().any(|&x| !x.is_finite() || x > 0.0) {
            return Err(invalid(
                "the Fermi divided differences must be finite and nonpositive",
            ));
        }
        let m = energies.len();
        let sqrt_slope =
            Matrix::from_vec(m, m, slope.data().iter().map(|&v| (-v).sqrt()).collect())?;
        let mut number_direction: Vec<f64> = (0..m).map(|i| sqrt_slope[(i, i)]).collect();
        let norm = number_direction
            .iter()
            .fold(0.0_f64, |norm, &x| norm.hypot(x));
        if norm > 0.0 {
            for x in &mut number_direction {
                *x /= norm;
            }
        }
        Ok(Self {
            adjoint: adjoint(&coefficients),
            coefficients,
            sqrt_slope,
            number_direction,
        })
    }

    fn to_mo(&self, ao: &Mat<c64>) -> Result<Mat<c64>> {
        mul(&mul(&self.adjoint, ao)?, &self.coefficients)
    }

    fn to_ao(&self, mo: &Mat<c64>) -> Result<Mat<c64>> {
        mul(&mul(&self.coefficients, mo)?, &self.adjoint)
    }

    fn conserve_number(&self, vector: &mut [f64]) {
        let amplitude: f64 = vector
            .iter()
            .zip(&self.number_direction)
            .map(|(x, g)| x * g)
            .sum();
        for (x, g) in vector.iter_mut().zip(&self.number_direction) {
            *x -= amplitude * g;
        }
    }

    /// B† maps Hermitian MO fields to the real, weighted orbital tangent.
    fn project(&self, operator: &Mat<c64>) -> Vec<f64> {
        let weighted = Mat::from_fn(operator.nrows(), operator.ncols(), |i, j| {
            self.sqrt_slope[(i, j)] * operator[(i, j)]
        });
        let mut vector = pack(&weighted);
        self.conserve_number(&mut vector);
        vector
    }

    /// B maps the real, weighted tangent to the fixed-number MO density.
    fn lift(&self, vector: &[f64]) -> Mat<c64> {
        let m = self.coefficients.ncols();
        let mut v = vector.to_vec();
        self.conserve_number(&mut v);
        let mut density = Mat::zeros(m, m);
        for i in 0..m {
            density[(i, i)] = c64::new(self.sqrt_slope[(i, i)] * v[i], 0.0);
        }
        let mut index = m;
        for i in 0..m {
            for j in 0..i {
                let value = (std::f64::consts::FRAC_1_SQRT_2 * self.sqrt_slope[(i, j)])
                    * c64::new(v[index], v[index + 1]);
                density[(i, j)] = value;
                density[(j, i)] = value.conj();
                index += 2;
            }
        }
        density
    }
}

/// Coordinates in a real orthonormal basis of Hermitian matrices.
fn pack(matrix: &Mat<c64>) -> Vec<f64> {
    let m = matrix.nrows();
    let mut vector = Vec::with_capacity(m * m);
    vector.extend((0..m).map(|i| matrix[(i, i)].re));
    for i in 0..m {
        for j in 0..i {
            vector.push(std::f64::consts::SQRT_2 * matrix[(i, j)].re);
            vector.push(std::f64::consts::SQRT_2 * matrix[(i, j)].im);
        }
    }
    vector
}
