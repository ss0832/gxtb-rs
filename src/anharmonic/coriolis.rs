// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Equilibrium J=0 rotation–vibration terms in the harmonic normal-mode basis.
//!
//! The equilibrium rotational tensor is evaluated in Cartesian coordinates,
//! avoiding a choice of axes inside a degenerate principal-inertia subspace.
//! The same retained normal modes must be used for the potential force field.
//! See [Eq. (5)](https://arxiv.org/html/2604.20040v1).
//! For nonlinear molecules, Watson's quantum kinetic potential contributes
//! its equilibrium value `-Tr(I⁻¹)/8` in atomic units to the absolute
//! vibrational term values. This is a common offset at this order.
//! See [Watson, Mol. Phys. 15, 479–490 (1968)](https://doi.org/10.1080/00268976800101381).
//! Linear molecules use the [linear isomorphic Hamiltonian](https://doi.org/10.1080/00268977000101491).

use super::HarmonicReference;
use super::vpt2::{AMU_TO_ELECTRON_MASS, HARTREE_TO_CM};
use crate::error::{GxtbError, Result};
use crate::hessian::{atomic_mass, rigid_body::rigid_body_subspace};
use crate::matrix::Matrix;
use crate::molecule::Molecule;
use crate::scf::generalized_symmetric_eigen;

/// The equilibrium Coriolis and constant Watson contributions.
#[derive(Clone, Debug)]
pub struct CoriolisCorrection {
    /// Symmetric additions to the spectroscopic x_ij constants (cm^-1).
    pub x_matrix: Vec<Vec<f64>>,
    /// J=0 ground-state expectation of B_alpha l_alpha^2 (cm^-1).
    pub zero_point_cm: f64,
    /// Equilibrium nonlinear Watson pseudopotential (cm^-1). The linear
    /// Hamiltonian uses different coordinates, so a rank-two rotor has no
    /// value in this convention.
    pub watson_zero_point_cm: Option<f64>,
    /// Equilibrium rotational constants as a Cartesian tensor (cm^-1).
    pub(super) rotational_cm: [[f64; 3]; 3],
    /// Antisymmetric vibrational angular momentum generators, stored for i<j.
    pub(super) angular_momenta: Vec<([usize; 2], [f64; 3])>,
}

/// Compute the equilibrium Coriolis correction for molecular vibrations.
/// Linear bending manifolds need the linear-molecule angular-momentum
/// Hamiltonian; they are not represented by an inverse-inertia floor.
pub fn coriolis_correction(
    molecule: &Molecule,
    reference: &HarmonicReference,
) -> Result<CoriolisCorrection> {
    let nat = molecule.len();
    let n = reference.frequencies_cm.len();
    if molecule.cell().is_some()
        || reference.modes.len() != n
        || reference
            .modes
            .iter()
            .any(|mode| mode.len() != 3 * nat || mode.iter().any(|v| !v.is_finite()))
        || reference
            .frequencies_cm
            .iter()
            .any(|v| !v.is_finite() || *v <= 0.0)
    {
        return Err(GxtbError::InvalidInput(
            "Coriolis correction needs finite positive molecular modes with matching dimensions"
                .into(),
        ));
    }
    // Validate the mass-weighted metric before using the angular-momentum
    // generators. Cartesian displacements must not be passed as L vectors.
    for i in 0..n {
        for j in 0..=i {
            let overlap: f64 = reference.modes[i]
                .iter()
                .zip(&reference.modes[j])
                .map(|(a, b)| a * b)
                .sum();
            if (overlap - if i == j { 1.0 } else { 0.0 }).abs() > 1.0e-9 {
                return Err(GxtbError::InvalidInput(
                    "Coriolis modes must be orthonormal in mass-weighted coordinates".into(),
                ));
            }
        }
    }
    let rigid = rigid_body_subspace(molecule)?;
    let masses: Vec<f64> = molecule
        .atoms()
        .iter()
        .map(|a| atomic_mass(a.atomic_number))
        .collect::<Result<_>>()?;
    let mut centre = [0.0; 3];
    for (atom, mass) in molecule.atoms().iter().zip(&masses) {
        for a in 0..3 {
            centre[a] += mass * atom.position[a] / rigid.total_mass;
        }
    }
    let mut inertia = Matrix::zeros(3, 3);
    for (atom, mass) in molecule.atoms().iter().zip(&masses) {
        let r = std::array::from_fn::<_, 3, _>(|a| atom.position[a] - centre[a]);
        let square: f64 = r.iter().map(|v| v * v).sum();
        for a in 0..3 {
            for b in 0..3 {
                inertia[(a, b)] += mass * (if a == b { square } else { 0.0 } - r[a] * r[b]);
            }
        }
    }
    let eigen = generalized_symmetric_eigen(&inertia, &Matrix::identity(3))?;
    let mut rotational = [[0.0; 3]; 3];
    for axis in 0..3 {
        if eigen.values[axis] <= rigid.rotational_rank_cut {
            continue;
        }
        let factor = 0.5 * HARTREE_TO_CM / (AMU_TO_ELECTRON_MASS * eigen.values[axis]);
        for a in 0..3 {
            for b in 0..3 {
                rotational[a][b] += factor * eigen.vectors[(a, axis)] * eigen.vectors[(b, axis)];
            }
        }
    }
    let mut x_matrix = vec![vec![0.0; n]; n];
    let mut zero_point_cm = 0.0;
    let mut angular_momenta = Vec::new();
    for i in 0..n {
        for j in i + 1..n {
            let mut zeta = [0.0; 3];
            for atom in 0..nat {
                let a = &reference.modes[i][3 * atom..3 * atom + 3];
                let b = &reference.modes[j][3 * atom..3 * atom + 3];
                for axis in 0..3 {
                    zeta[axis] += a[(axis + 1) % 3] * b[(axis + 2) % 3]
                        - a[(axis + 2) % 3] * b[(axis + 1) % 3];
                }
            }
            if rigid.rotations < 3 {
                for axis in 0..3 {
                    if eigen.values[axis] <= rigid.rotational_rank_cut {
                        let unresolved: f64 =
                            (0..3).map(|a| zeta[a] * eigen.vectors[(a, axis)]).sum();
                        if unresolved.abs() > 64.0 * f64::EPSILON * (nat as f64).max(1.0) {
                            return Err(GxtbError::InvalidInput("linear bending Coriolis coupling requires the linear-molecule angular-momentum Hamiltonian".into()));
                        }
                    }
                }
            }
            let strength: f64 = (0..3)
                .flat_map(|a| (0..3).map(move |b| (a, b)))
                .map(|(a, b)| zeta[a] * rotational[a][b] * zeta[b])
                .sum();
            let ratio = reference.frequencies_cm[i] / reference.frequencies_cm[j]
                + reference.frequencies_cm[j] / reference.frequencies_cm[i];
            let value = strength * ratio;
            x_matrix[i][j] = value;
            x_matrix[j][i] = value;
            angular_momenta.push(([i, j], zeta));
            // In the oscillator vacuum, <l_ij^2>=(wi/wj+wj/wi-2)/4.
            // Equal-frequency modes have zero vacuum angular momentum.
            let wi = reference.frequencies_cm[i];
            let wj = reference.frequencies_cm[j];
            let split = wi - wj;
            zero_point_cm += 0.25 * strength * (split / wi) * (split / wj);
        }
    }
    Ok(CoriolisCorrection {
        x_matrix,
        zero_point_cm,
        watson_zero_point_cm: (rigid.rotations == 3).then(|| {
            -0.125 * HARTREE_TO_CM / AMU_TO_ELECTRON_MASS
                * rigid
                    .principal_moments
                    .iter()
                    .map(|i| i.recip())
                    .sum::<f64>()
        }),
        rotational_cm: rotational,
        angular_momenta,
    })
}
