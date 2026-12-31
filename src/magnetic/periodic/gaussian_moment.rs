// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Periodic Gaussian AO position and pair-midpoint angular momentum.
//! The London kinetic convention follows the molecular implementation in
//! [`crate::magnetic::giao`].

use crate::dfpt::dk_sternheimer::bloch_derivative;
use crate::error::Result;
use crate::formula::diatomic::spherical_overlap_from_cartesian;
use crate::formula::overlap::moment_grad_cgto_multi;
use crate::integrals::{ShellBasis, band_pair_image_included, periodic_band_cutoff};
use crate::magnetic::giao::DIPOLE_POWERS;
use crate::matrix::Matrix;
use crate::molecule::dot;
use crate::periodic::complex::{ComplexMetric, bloch_matrix};
use faer::{Mat, c64};

pub(super) struct GaussianMomentImages {
    pub(super) position: [Vec<Matrix>; 3],
    angular: [Vec<Matrix>; 3],
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::magnetic::giao::SPEED_OF_LIGHT_AU;
    use crate::magnetic::periodic::{PeriodicMagneticBlochPoint, projected_orbital_moment_at_k};

    #[test]
    fn gaussian_curvature_restores_in_gap_energy_invariance_for_a_chiral_orbital() -> Result<()> {
        let x = 0.61;
        let y = 0.47;
        let mut rx = Matrix::zeros(3, 3);
        let mut ry = Matrix::zeros(3, 3);
        rx[(0, 1)] = x;
        rx[(1, 0)] = x;
        ry[(0, 2)] = y;
        ry[(2, 0)] = y;
        let zero = Matrix::zeros(3, 3);
        // A single centre with s, p_x and p_y in the represented space.
        // The unprojected two Cartesian multiplication operators commute.
        let gaussian = GaussianMomentImages {
            position: [vec![rx], vec![ry], vec![zero.clone()]],
            angular: [vec![zero.clone()], vec![zero.clone()], vec![zero]],
        };
        let overlap = Mat::<c64>::identity(3, 3);
        let energy_occupied = -0.8;
        let energy_s = 0.1;
        let energy_empty_chiral = 0.3;
        let p_diagonal = 0.5 * (energy_occupied + energy_empty_chiral);
        let p_coupling = 0.5 * (energy_empty_chiral - energy_occupied);
        let mut fock = Mat::<c64>::zeros(3, 3);
        fock[(0, 0)] = c64::new(energy_s, 0.0);
        fock[(1, 1)] = c64::new(p_diagonal, 0.0);
        fock[(2, 2)] = c64::new(p_diagonal, 0.0);
        fock[(1, 2)] = c64::new(0.0, p_coupling);
        fock[(2, 1)] = c64::new(0.0, -p_coupling);
        let zero_k = [0; 3].map(|_| Mat::<c64>::zeros(3, 3));
        let (position, angular, curvature) = gaussian.fold(&[[0.0; 3]], [0.0; 3], &overlap)?;
        let expected = (energy_s - energy_occupied) * (x * y * 0.5) / SPEED_OF_LIGHT_AU;
        let mut point = PeriodicMagneticBlochPoint {
            fock: &fock,
            overlap: &overlap,
            fock_momentum: &zero_k,
            overlap_momentum: &zero_k,
            position: &position,
            angular_momentum: &angular,
            basis_curvature: Some(&curvature),
        };
        for mu in [-0.55, -0.2, 0.0] {
            let moment = projected_orbital_moment_at_k(&point, 1, mu, None)?.moment;
            assert!(moment[0].abs().max(moment[1].abs()) < 1e-14);
            assert!((moment[2] - expected).abs() < 1e-14);
        }
        point.basis_curvature = None;
        let left = projected_orbital_moment_at_k(&point, 1, -0.55, None)?.moment[2];
        let right = projected_orbital_moment_at_k(&point, 1, 0.0, None)?.moment[2];
        assert!((left - right).abs() > 1e-3);
        Ok(())
    }
}

impl GaussianMomentImages {
    /// Use the same (unfolded) Gaussian shell pairs and translation bounds as
    /// the Bloch metric. The home diagonal regularizer has the AO centre as
    /// its position connection and no angular momentum.
    pub(super) fn from_unfolded_metric(
        shells: &[ShellBasis],
        translations: &[[f64; 3]],
        overlap: &[Matrix],
    ) -> Result<Self> {
        let n = overlap[0].nrows();
        let zeros = || vec![Matrix::zeros(n, n); translations.len()];
        let mut position = [zeros(), zeros(), zeros()];
        let mut angular = [zeros(), zeros(), zeros()];
        let cutoff = periodic_band_cutoff(shells);
        let functions: Vec<_> = shells
            .iter()
            .map(|shell| shell.cartesian_functions(&shell.coefficients))
            .collect();
        for (image, &translation) in translations.iter().enumerate() {
            for (left, left_functions) in shells.iter().zip(&functions) {
                for (right, right_functions) in shells.iter().zip(&functions) {
                    let centre = std::array::from_fn(|a| right.center[a] + translation[a]);
                    let difference = std::array::from_fn(|a| centre[a] - left.center[a]);
                    let distance2 = dot(difference, difference);
                    if !band_pair_image_included(
                        left,
                        right,
                        translation == [0.0; 3],
                        distance2.sqrt(),
                        distance2,
                        cutoff,
                    ) {
                        continue;
                    }
                    let midpoint = std::array::from_fn(|a| (left.center[a] + centre[a]) * 0.5);
                    let new_block = || Matrix::zeros(left_functions.len(), right_functions.len());
                    let mut position_cart = [new_block(), new_block(), new_block()];
                    let mut angular_cart = [new_block(), new_block(), new_block()];
                    for (col, right_function) in right_functions.iter().enumerate() {
                        let mut ket = right_function.clone();
                        ket.center = centre;
                        for (row, bra) in left_functions.iter().enumerate() {
                            let integrals =
                                moment_grad_cgto_multi(bra, &ket, midpoint, &DIPOLE_POWERS)?;
                            for axis in 0..3 {
                                position_cart[axis][(row, col)] = integrals.moment[axis];
                                let a = (axis + 1) % 3;
                                let b = (axis + 2) % 3;
                                // Move the derivative from the ket centre
                                // to the electronic coordinate. The factor
                                // -i is restored in the Bloch fold.
                                angular_cart[axis][(row, col)] =
                                    integrals.d_center_b[b][a] - integrals.d_center_b[a][b];
                            }
                        }
                    }
                    for axis in 0..3 {
                        let position_block = spherical_overlap_from_cartesian(
                            &position_cart[axis],
                            left.angular_momentum,
                            right.angular_momentum,
                        )?;
                        let angular_block = spherical_overlap_from_cartesian(
                            &angular_cart[axis],
                            left.angular_momentum,
                            right.angular_momentum,
                        )?;
                        for row in 0..left.ao_count {
                            for col in 0..right.ao_count {
                                let ao = (left.ao_offset + row, right.ao_offset + col);
                                // X(T) uses r - T and the actual SCF overlap,
                                // including the home metric regularizer.
                                position[axis][image][ao] = position_block[(row, col)]
                                    + (midpoint[axis] - translation[axis]) * overlap[image][ao];
                                angular[axis][image][ao] = angular_block[(row, col)];
                            }
                        }
                    }
                }
            }
        }
        Ok(Self { position, angular })
    }

    pub(super) fn fold(
        &self,
        translations: &[[f64; 3]],
        k: [f64; 3],
        overlap: &Mat<c64>,
    ) -> Result<([Mat<c64>; 3], [Mat<c64>; 3], [Mat<c64>; 3])> {
        let [x, y, z] = &self.position;
        let position = [
            bloch_matrix(x, translations, k)?,
            bloch_matrix(y, translations, k)?,
            bloch_matrix(z, translations, k)?,
        ];
        let [x, y, z] = &self.angular;
        let angular = [
            bloch_matrix(x, translations, k)?,
            bloch_matrix(y, translations, k)?,
            bloch_matrix(z, translations, k)?,
        ]
        .map(|matrix| {
            Mat::from_fn(matrix.nrows(), matrix.ncols(), |row, col| {
                c64::new(0.0, -1.0) * matrix[(row, col)]
            })
        });
        let metric = ComplexMetric::new(overlap)?;
        let mut inverse_position = position.clone();
        for matrix in &mut inverse_position {
            metric.solve_metric(matrix);
        }
        let curvature = |a: usize, b: usize| -> Result<Mat<c64>> {
            let dx_b_da = bloch_derivative(&self.position[b], translations, k, &[a])?;
            let dx_a_db = bloch_derivative(&self.position[a], translations, k, &[b])?;
            let projected = position[a].adjoint() * &inverse_position[b];
            let n = overlap.nrows();
            // <∂a w|∂b w> - <∂b w|∂a w> is the position curl divided by i.
            // Subtract the part inside the AO basis, X_a† S⁻¹ X_b, so the
            // occupied-to-virtual orbital derivative can supply it separately.
            Ok(Mat::from_fn(n, n, |row, col| {
                -0.5 * (dx_b_da[(row, col)] - dx_a_db[(row, col)])
                    + c64::new(0.0, 0.5) * (projected[(row, col)] - projected[(col, row)].conj())
            }))
        };
        let curvature = [curvature(1, 2)?, curvature(2, 0)?, curvature(0, 1)?];
        Ok((position, angular, curvature))
    }
}
