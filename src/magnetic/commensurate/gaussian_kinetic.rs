// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Pair-midpoint magnetic kinetic energy on Gaussian image blocks.
//!
//! The field-free basis and magnetic kinetic integrals are separated in the
//! London convention of [Ditchfield (1974)](https://doi.org/10.1080/00268977400100711).

use faer::c64;

use crate::error::{GxtbError, Result};
use crate::formula::diatomic::spherical_overlap_from_cartesian;
use crate::formula::overlap::moment_grad_cgto_multi;
use crate::integrals::{ShellBasis, band_pair_image_included, periodic_band_cutoff};
use crate::magnetic::giao::{DIPOLE_POWERS, SECOND_POWERS, second_power_index};
use crate::matrix::Matrix;
use crate::molecule::dot;

#[derive(Clone, Debug)]
pub(super) struct GaussianKineticImages {
    // L along the field normal, with the factor of -i removed.
    angular: Vec<Matrix>,
    // One half of the second moment in the plane transverse to the field.
    transverse: Vec<Matrix>,
}

/// The Cartesian components behind [`GaussianKineticImages`] for every field
/// direction: per image, `L_a` without its factor `-i` and `r_a r_b` about the
/// pair midpoint in the order of [`SECOND_POWERS`].
pub(in crate::magnetic) struct GaussianKineticTensors {
    images: Vec<([Matrix; 3], [Matrix; 6])>,
}

impl GaussianKineticTensors {
    pub(in crate::magnetic) fn build(
        shells: &[ShellBasis],
        translations: &[[f64; 3]],
        dimension: usize,
    ) -> Result<Self> {
        use rayon::prelude::*;
        let powers: [[usize; 3]; 9] = std::array::from_fn(|n| match n {
            0..=2 => DIPOLE_POWERS[n],
            _ => SECOND_POWERS[n - DIPOLE_POWERS.len()],
        });
        let cutoff = periodic_band_cutoff(shells);
        let functions: Vec<_> = shells
            .iter()
            .map(|shell| shell.cartesian_functions(&shell.coefficients))
            .collect();
        let images = translations
            .par_iter()
            .map(|&translation| {
                let mut blocks: [Matrix; 9] =
                    std::array::from_fn(|_| Matrix::zeros(dimension, dimension));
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
                        let mut cartesian: [Matrix; 9] = std::array::from_fn(|_| {
                            Matrix::zeros(left_functions.len(), right_functions.len())
                        });
                        for (col, right_function) in right_functions.iter().enumerate() {
                            let mut ket = right_function.clone();
                            ket.center = centre;
                            for (row, bra) in left_functions.iter().enumerate() {
                                let batch = moment_grad_cgto_multi(bra, &ket, midpoint, &powers)?;
                                for a in 0..3 {
                                    let b = (a + 1) % 3;
                                    let c = (a + 2) % 3;
                                    cartesian[a][(row, col)] =
                                        batch.d_center_b[c][b] - batch.d_center_b[b][c];
                                }
                                for (matrix, value) in
                                    cartesian[3..].iter_mut().zip(&batch.moment[3..])
                                {
                                    matrix[(row, col)] = *value;
                                }
                            }
                        }
                        for (block, cartesian) in blocks.iter_mut().zip(&cartesian) {
                            let spherical = spherical_overlap_from_cartesian(
                                cartesian,
                                left.angular_momentum,
                                right.angular_momentum,
                            )?;
                            for row in 0..left.ao_count {
                                for col in 0..right.ao_count {
                                    block[(left.ao_offset + row, right.ao_offset + col)] =
                                        spherical[(row, col)];
                                }
                            }
                        }
                    }
                }
                let [x, y, z, second @ ..] = blocks;
                Ok(([x, y, z], second))
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self { images })
    }

    /// The angular and transverse operators of image `image` for a field
    /// along the unit vector `normal`.
    fn along(&self, image: usize, normal: [f64; 3]) -> Result<[Matrix; 2]> {
        let (angular, second) = &self.images[image];
        let mut l = angular[0].scaled(normal[0]);
        l.add_scaled_assign(&angular[1], normal[1])?;
        l.add_scaled_assign(&angular[2], normal[2])?;
        let mut r2 = Matrix::zeros(l.nrows(), l.ncols());
        for a in 0..3 {
            for b in 0..3 {
                let diagonal = if a == b { 1.0 } else { 0.0 };
                r2.add_scaled_assign(
                    &second[second_power_index(a, b)],
                    0.5 * (diagonal - normal[a] * normal[b]),
                )?;
            }
        }
        Ok([l, r2])
    }

    /// Sum the operators of a field along `normal` into `cells × cells`
    /// blocks: `place(image)` names the block column of home row zero, and
    /// `column(left, cell)` the column that lies `cell` away from row `left`.
    pub(in crate::magnetic) fn folded(
        &self,
        normal: [f64; 3],
        cells: usize,
        place: impl Fn(usize) -> usize,
        column: impl Fn(usize, usize) -> usize,
    ) -> Result<[Matrix; 2]> {
        let n = self.images.first().map_or(0, |(l, _)| l[0].nrows());
        let mut home = vec![[Matrix::zeros(n, n), Matrix::zeros(n, n)]; cells];
        for image in 0..self.images.len() {
            for (total, block) in home[place(image)]
                .iter_mut()
                .zip(&self.along(image, normal)?)
            {
                total.add_assign(block)?;
            }
        }
        let mut out = [(); 2].map(|()| Matrix::zeros(n * cells, n * cells));
        for left in 0..cells {
            for (cell, blocks) in home.iter().enumerate() {
                let right = column(left, cell);
                for (matrix, block) in out.iter_mut().zip(blocks) {
                    for i in 0..n {
                        for j in 0..n {
                            matrix[(left * n + i, right * n + j)] = block[(i, j)];
                        }
                    }
                }
            }
        }
        Ok(out)
    }
}

impl GaussianKineticImages {
    pub(super) fn build(
        shells: &[ShellBasis],
        translations: &[[f64; 3]],
        normal: [f64; 3],
        dimension: usize,
    ) -> Result<Self> {
        let tensors = GaussianKineticTensors::build(shells, translations, dimension)?;
        let mut angular = Vec::with_capacity(translations.len());
        let mut transverse = Vec::with_capacity(translations.len());
        for image in 0..translations.len() {
            let [l, r2] = tensors.along(image, normal)?;
            angular.push(l);
            transverse.push(r2);
        }

        // Constrain each opposite-image pair only after checking the raw
        // integration. The opposite image denotes the adjoint operator.
        let roundoff = 256.0 * f64::EPSILON;
        for (image, translation) in translations.iter().enumerate() {
            let opposite = translations
                .iter()
                .position(|other| (0..3).all(|a| other[a] == -translation[a]))
                .ok_or_else(|| {
                    GxtbError::InvalidInput(
                        "every magnetic kinetic image needs an opposite translation".into(),
                    )
                })?;
            for row in 0..dimension {
                for col in 0..dimension {
                    if (image, row, col) > (opposite, col, row) {
                        continue;
                    }
                    let direct = (image, (row, col));
                    let reverse = (opposite, (col, row));
                    for (family, parity) in [(&mut angular, -1.0), (&mut transverse, 1.0)] {
                        let a = family[direct.0][direct.1];
                        let b = parity * family[reverse.0][reverse.1];
                        if !(a.is_finite() && b.is_finite())
                            || (a - b).abs() > roundoff * a.abs().max(b.abs()).max(1.0)
                        {
                            return Err(GxtbError::InvalidInput(format!(
                                "magnetic kinetic adjoint mismatch at image {image}, AO ({row},{col})"
                            )));
                        }
                        let value = 0.5 * (a + b);
                        family[direct.0][direct.1] = value;
                        family[reverse.0][reverse.1] = parity * value;
                    }
                }
            }
        }
        Ok(Self {
            angular,
            transverse,
        })
    }

    pub(super) fn coefficients(&self, image: usize, ao: (usize, usize)) -> [c64; 2] {
        [
            c64::new(0.0, -self.angular[image][ao]),
            c64::new(self.transverse[image][ao], 0.0),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::periodic::Lattice;
    use crate::{Atom, GeneratedScfOptions, GxtbCalculator, Molecule, ParameterStore};

    #[test]
    fn hydrogen_pair_magnetic_images_match_closed_gaussian_product() -> Result<()> {
        let lattice = Lattice::new([[6.0, 0.0, 0.0], [0.35, 6.3, 0.0], [0.0, 0.0, 7.1]])?;
        let atoms = vec![
            Atom {
                atomic_number: 1,
                position: [0.12, -0.04, 0.01],
            },
            Atom {
                atomic_number: 1,
                position: [1.55, 0.21, 0.25],
            },
        ];
        let molecule = Molecule::new(atoms, 0)?.with_cell(lattice.clone());
        let calculator = GxtbCalculator::new(ParameterStore::from_path("data/parameters")?);
        let state = calculator.generate_scf_state(
            &molecule,
            GeneratedScfOptions {
                include_derivative_buffers: false,
                ..GeneratedScfOptions::default()
            },
        )?;
        assert!(state.scc_converged);
        let primitive = &state.scc_potential.shells;
        assert_eq!(primitive.len(), 2);
        assert!(primitive.iter().all(|shell| shell.angular_momentum == 0));
        let a = lattice.vectors()[0];
        let translations = [[0.0; 3], a, a.map(|v| -v)];
        let normal = [0.36, 0.48, 0.8];
        let images = GaussianKineticImages::build(primitive, &translations, normal, 2)?;
        let mut maximum_error = 0.0_f64;
        for (index, translation) in translations.into_iter().enumerate() {
            for (i, left) in primitive.iter().enumerate() {
                for (j, right) in primitive.iter().enumerate() {
                    let displacement: [f64; 3] =
                        std::array::from_fn(|k| right.center[k] + translation[k] - left.center[k]);
                    let d2 = dot(displacement, displacement);
                    let transverse2 = d2 - dot(displacement, normal).powi(2);
                    let c_left = left.cartesian_functions(&left.coefficients).remove(0);
                    let c_right = right.cartesian_functions(&right.coefficients).remove(0);
                    let mut expected = 0.0;
                    for l in &c_left.primitives {
                        for r in &c_right.primitives {
                            let sum = l.exponent + r.exponent;
                            let difference = r.exponent - l.exponent;
                            let overlap = (2.0 * (l.exponent * r.exponent).sqrt() / sum).powf(1.5)
                                * (-l.exponent * r.exponent * d2 / sum).exp();
                            expected += l.coefficient
                                * r.coefficient
                                * overlap
                                * 0.5
                                * (1.0 / sum + (difference / (2.0 * sum)).powi(2) * transverse2);
                        }
                    }
                    let [angular, quadratic] = images.coefficients(index, (i, j));
                    assert!(angular.norm() < 5e-15, "{index}/{i}/{j}: {angular:?}");
                    assert_eq!(quadratic.im, 0.0);
                    maximum_error = maximum_error.max((quadratic.re - expected).abs());
                    if index == 1 && i == j {
                        assert!(expected.abs() > 1e-7);
                    }
                }
            }
        }
        println!(
            "contracted Gaussian kinetic images: largest transverse moment discrepancy {maximum_error:.7e} bohr²"
        );
        assert!(maximum_error < 1e-14);
        Ok(())
    }
}
