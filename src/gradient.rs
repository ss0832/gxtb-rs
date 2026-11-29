// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.

use crate::error::{GxtbError, Result};
use crate::matrix::Matrix;

pub fn add_pair_radial_derivative(
    gradient: &mut [[f64; 3]],
    positions: &[[f64; 3]],
    atom_i: usize,
    atom_j: usize,
    denergy_dr: f64,
) -> Result<()> {
    if atom_i >= positions.len() || atom_j >= positions.len() {
        return Err(GxtbError::InvalidInput(format!(
            "pair atoms {atom_i} and {atom_j} exceed {} positions",
            positions.len()
        )));
    }
    if gradient.len() != positions.len() {
        return Err(GxtbError::DimensionMismatch {
            context: "pair radial gradient".to_string(),
            expected: format!("{} gradient rows", positions.len()),
            actual: format!("{} gradient rows", gradient.len()),
        });
    }
    if atom_i == atom_j {
        return Ok(());
    }

    let rij = [
        positions[atom_i][0] - positions[atom_j][0],
        positions[atom_i][1] - positions[atom_j][1],
        positions[atom_i][2] - positions[atom_j][2],
    ];
    let r = (rij[0] * rij[0] + rij[1] * rij[1] + rij[2] * rij[2]).sqrt();
    if r <= 1.0e-14 {
        return Ok(());
    }
    let scale = denergy_dr / r;
    for (axis, value) in rij.iter().enumerate() {
        gradient[atom_i][axis] += scale * value;
        gradient[atom_j][axis] -= scale * value;
    }
    Ok(())
}

pub fn pair_radial_gradient(
    positions: &[[f64; 3]],
    atom_i: usize,
    atom_j: usize,
    denergy_dr: f64,
) -> Result<Vec<[f64; 3]>> {
    let mut gradient = vec![[0.0; 3]; positions.len()];
    add_pair_radial_derivative(&mut gradient, positions, atom_i, atom_j, denergy_dr)?;
    Ok(gradient)
}

pub fn contract_matrix_derivatives(adjoint: &Matrix, derivatives: &[Matrix]) -> Result<Vec<f64>> {
    let mut out = Vec::with_capacity(derivatives.len());
    for derivative in derivatives {
        if adjoint.nrows() != derivative.nrows() || adjoint.ncols() != derivative.ncols() {
            return Err(GxtbError::DimensionMismatch {
                context: "matrix derivative contraction".to_string(),
                expected: format!("{}x{} derivative", adjoint.nrows(), adjoint.ncols()),
                actual: format!("{}x{} derivative", derivative.nrows(), derivative.ncols()),
            });
        }
        out.push(adjoint.trace_product(derivative)?);
    }
    Ok(out)
}

pub fn add_scaled_gradient(
    gradient: &mut [[f64; 3]],
    derivatives: &[[f64; 3]],
    scalar_adjoint: f64,
) -> Result<()> {
    if gradient.len() != derivatives.len() {
        return Err(GxtbError::DimensionMismatch {
            context: "scaled Cartesian gradient accumulation".to_string(),
            expected: format!("{} derivative rows", gradient.len()),
            actual: format!("{} derivative rows", derivatives.len()),
        });
    }
    for (g, d) in gradient.iter_mut().zip(derivatives.iter()) {
        for axis in 0..3 {
            g[axis] += scalar_adjoint * d[axis];
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pair_radial_derivative_matches_distance_chain_rule() {
        let positions = [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]];
        let gradient = pair_radial_gradient(&positions, 0, 1, 3.0).unwrap();
        assert!((gradient[0][0] + 3.0).abs() < 1.0e-12);
        assert!((gradient[1][0] - 3.0).abs() < 1.0e-12);
    }

    #[test]
    fn matrix_derivative_contraction_is_trace_product() {
        let adjoint = Matrix::from_vec(2, 2, vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        let deriv = Matrix::from_vec(2, 2, vec![0.5, 0.0, -1.0, 2.0]).unwrap();
        let value = contract_matrix_derivatives(&adjoint, &[deriv])
            .unwrap()
            .remove(0);
        assert!((value - 5.5).abs() < 1.0e-12);
    }
}
