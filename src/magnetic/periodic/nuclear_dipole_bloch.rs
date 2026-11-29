// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Bloch matrices of the paramagnetic orbital perturbation of a periodically
//! repeated nuclear dipole. The real-space integrals define the zero average
//! field convention in the converse NMR formulation.
//! [Thonhauser et al.](https://arxiv.org/abs/0709.4429)

use super::nuclear_dipole::NuclearDipoleImage;
use crate::magnetic::giao::SPEED_OF_LIGHT_AU;
use crate::molecule::dot;
use crate::{GxtbError, Result};
use faer::{Mat, c64};
use std::collections::HashMap;

/// The nuclear-dipole Fock source and its first momentum derivative.
#[derive(Debug)]
pub struct BlochNuclearDipole {
    /// One matrix per nuclear moment component, in atomic units.
    pub perturbation: [Mat<c64>; 3],
    /// `[moment component][Cartesian k derivative]`. The derivative uses a
    /// Cartesian momentum in inverse bohr.
    pub momentum_derivative: [[Mat<c64>; 3]; 3],
}

/// Fold the image list using the positive phase on a translated ket.
/// The Fock perturbation is `(-i/c) sum_T exp(i k dot T) PSO(T)`.
/// The derivative multiplies each summand by `i T_j`.
pub fn fold_nuclear_dipole_bloch(
    images: &[NuclearDipoleImage],
    k_cartesian: [f64; 3],
) -> Result<BlochNuclearDipole> {
    let n = images
        .first()
        .map(|image| image.pso[0].nrows())
        .filter(|n| *n > 0)
        .ok_or_else(|| invalid("missing real-space PSO matrices"))?;
    if k_cartesian.iter().any(|value| !value.is_finite()) {
        return Err(invalid("momentum must be finite"));
    }
    validate_images(images, n)?;
    let mut perturbation = std::array::from_fn(|_| Mat::<c64>::zeros(n, n));
    let mut derivative = std::array::from_fn(|_| std::array::from_fn(|_| Mat::<c64>::zeros(n, n)));
    for image in images {
        let angle = dot(k_cartesian, image.translation);
        if !angle.is_finite() {
            return Err(invalid("invalid translation or Bloch phase"));
        }
        let phase = crate::periodic::complex::unit_phase(angle);
        let weight = phase * c64::new(0.0, -1.0 / SPEED_OF_LIGHT_AU);
        let gradient_weights = image
            .translation
            .map(|translation| weight * c64::new(0.0, translation));
        for (axis, raw) in image.pso.iter().enumerate() {
            for i in 0..n {
                for j in 0..n {
                    let value = raw[(i, j)];
                    perturbation[axis][(i, j)] += weight * value;
                    for (direction, &gradient_weight) in gradient_weights.iter().enumerate() {
                        derivative[axis][direction][(i, j)] += gradient_weight * value;
                    }
                }
            }
        }
    }
    for matrix in perturbation.iter().chain(derivative.iter().flatten()) {
        check_hermitian(matrix)?;
    }
    Ok(BlochNuclearDipole {
        perturbation,
        momentum_derivative: derivative,
    })
}

fn validate_images(images: &[NuclearDipoleImage], n: usize) -> Result<()> {
    let mut index = HashMap::with_capacity(images.len());
    let mut scale = 0.0_f64;
    for image in images {
        if image.image.contains(&i32::MIN) {
            return Err(invalid("translation key has no representable opposite"));
        }
        if index.insert(image.image, image).is_some() {
            return Err(invalid("duplicate translation key"));
        }
        if image.translation.iter().any(|value| !value.is_finite()) {
            return Err(invalid("translation coordinates must be finite"));
        }
        for block in &image.pso {
            if block.nrows() != n || block.ncols() != n {
                return Err(invalid("PSO matrices must have a common square dimension"));
            }
            for value in block.data() {
                if !value.is_finite() {
                    return Err(invalid("PSO matrix values must be finite"));
                }
                scale = scale.max(value.abs());
            }
        }
    }
    for image in images {
        let opposite = image.image.map(|component| -component);
        let partner = index
            .get(&opposite)
            .ok_or_else(|| invalid("missing an opposite image"))?;
        for (&t, &u) in image.translation.iter().zip(&partner.translation) {
            if (t + u).abs() > 16.0 * f64::EPSILON * t.abs().max(u.abs()).max(1.0) {
                return Err(invalid("opposite image translations are inconsistent"));
            }
        }
        for (left, right) in image.pso.iter().zip(&partner.pso) {
            for i in 0..n {
                for j in 0..n {
                    if (left[(i, j)] + right[(j, i)]).abs() > 1e-10 * scale {
                        return Err(invalid(
                            "opposite PSO images violate the orbital adjoint relation",
                        ));
                    }
                }
            }
        }
    }
    Ok(())
}

fn check_hermitian(matrix: &Mat<c64>) -> Result<()> {
    let mut scale = 0.0_f64;
    let mut defect = 0.0_f64;
    for i in 0..matrix.nrows() {
        for j in 0..=i {
            let left = matrix[(i, j)];
            let right = matrix[(j, i)];
            let norm = left.re.hypot(left.im).max(right.re.hypot(right.im));
            let difference = left - right.conj();
            let discrepancy = difference.re.hypot(difference.im);
            if !norm.is_finite() || !discrepancy.is_finite() {
                return Err(invalid("non-finite folded matrix"));
            }
            scale = scale.max(norm);
            defect = defect.max(discrepancy);
        }
    }
    if defect > 1e-10 * scale.max(1.0) {
        return Err(invalid(&format!(
            "the folded PSO matrix has a Hermiticity defect of {defect:.3e}"
        )));
    }
    Ok(())
}

fn invalid(reason: &str) -> GxtbError {
    GxtbError::InvalidInput(format!("Bloch nuclear dipole: {reason}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::calculator::GxtbCalculator;
    use crate::formula::coulomb::coulomb_basis_from_shells;
    use crate::magnetic::periodic::{
        periodic_nuclear_dipole_operators, periodic_nuclear_dipole_response,
    };
    use crate::{Atom, GeneratedScfOptions, Lattice, Molecule, ParameterStore};

    #[test]
    fn lithium_hydride_nuclear_dipole_bloch_derivatives_and_gamma_limit() {
        let molecule = Molecule::new(
            vec![
                Atom {
                    atomic_number: 3,
                    position: [0.0; 3],
                },
                Atom {
                    atomic_number: 1,
                    position: [1.9, 0.35, -0.24],
                },
            ],
            0,
        )
        .unwrap()
        .with_cell(Lattice::new([[5.3, 0.0, 0.0], [0.21, 5.5, 0.0], [-0.15, 0.32, 5.9]]).unwrap());
        let calc = GxtbCalculator::new(ParameterStore::from_path("data/parameters").unwrap());
        let options = GeneratedScfOptions {
            include_derivative_buffers: false,
            include_mfx: false,
            include_ofx: false,
            include_d4: false,
            ..Default::default()
        };
        let state = calc.generate_scf_state(&molecule, options).unwrap();
        let shells = coulomb_basis_from_shells(&state.scc_potential.shells).unwrap();
        let (real_cutoff, reciprocal_cutoff) = (7.2, 8.0);
        let images = periodic_nuclear_dipole_operators(
            molecule.cell().unwrap(),
            &shells,
            molecule.atoms()[1].position,
            real_cutoff,
            reciprocal_cutoff,
        )
        .unwrap();
        assert!(images.len() > 1);
        let gamma = fold_nuclear_dipole_bloch(&images, [0.0; 3]).unwrap();
        let gamma_reference = periodic_nuclear_dipole_response(
            &state,
            1,
            real_cutoff,
            reciprocal_cutoff,
            &Default::default(),
        )
        .unwrap();
        let k = [0.18, -0.31, 0.26];
        let analytic = fold_nuclear_dipole_bloch(&images, k).unwrap();
        let reverse = fold_nuclear_dipole_bloch(&images, k.map(|x| -x)).unwrap();
        let mut max_gamma_error = 0.0_f64;
        let mut max_derivative = 0.0_f64;
        let mut errors = [0.0_f64; 4];
        for moment in 0..3 {
            for i in 0..state.ao_count {
                for j in 0..state.ao_count {
                    let g = gamma.perturbation[moment][(i, j)];
                    assert_eq!(g.re, 0.0);
                    max_gamma_error = max_gamma_error
                        .max((g.im - gamma_reference.bare_fock[moment][(i, j)]).abs());
                    let x = analytic.perturbation[moment][(i, j)];
                    let y = reverse.perturbation[moment][(i, j)];
                    assert!((x + y.conj()).re.hypot((x + y.conj()).im) < 1e-13);
                }
            }
        }
        for direction in 0..3 {
            for (index, step) in [8e-4, 4e-4, 2e-4, 1e-4].into_iter().enumerate() {
                let mut plus_k = k;
                let mut minus_k = k;
                plus_k[direction] += step;
                minus_k[direction] -= step;
                let plus = fold_nuclear_dipole_bloch(&images, plus_k).unwrap();
                let minus = fold_nuclear_dipole_bloch(&images, minus_k).unwrap();
                for moment in 0..3 {
                    for i in 0..state.ao_count {
                        for j in 0..state.ao_count {
                            let d = analytic.momentum_derivative[moment][direction][(i, j)];
                            let central = (plus.perturbation[moment][(i, j)]
                                - minus.perturbation[moment][(i, j)])
                                / (2.0 * step);
                            let error = d - central;
                            errors[index] = errors[index].max(error.re.hypot(error.im));
                            max_derivative = max_derivative.max(d.re.hypot(d.im));
                        }
                    }
                }
            }
        }
        println!(
            "Bloch PSO on LiH: Γ max error {max_gamma_error:.3e} and |dA/dk| max {max_derivative:.3e}; four-step errors {errors:?}"
        );
        assert!(max_gamma_error < 1e-13);
        assert!(max_derivative > 1e-5);
        assert!(errors[3] < 1e-8);
        assert!(errors.windows(2).all(|pair| pair[1] < 0.27 * pair[0]));
    }
}
