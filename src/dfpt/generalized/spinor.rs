// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Explicit internal-space conventions for generalized DFPT sources.
//!
//! Pauli blocks use spin-major ordering (all up orbitals, then all down).
//! Nambu blocks use (c, c^dagger), retaining the complete orbital/spin space
//! in each half. These are operator constructors, not a SOC/Dirac reference
//! SCF or a superconducting interaction model. A superconducting backend must
//! additionally implement the gap equation and the Nambu 1/2/double-counting
//! terms in energies and observables.

use crate::{GxtbError, Result};
use faer::{Mat, c64};

/// Electronic internal space; independent of temperature, frequency, spatial
/// boundary conditions and derivative order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NormalSpace {
    Scalar,
    /// Two separately represented spin populations; transverse mixing changes
    /// the reference space to Pauli, not merely the observable's name.
    Collinear,
    Pauli,
    /// Four components; the reference backend owns kinetic balance and any
    /// no-pair projection. This tag does not implement a Dirac Hamiltonian.
    Dirac,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InternalSpace {
    pub normal: NormalSpace,
    pub nambu: bool,
}

/// Assemble h0*I + hx*sigma_x + hy*sigma_y + hz*sigma_z.
/// A physical spin S source uses sigma/2; a magnetic-moment source must include
/// its own g factor, magneton and Hamiltonian sign in the supplied blocks.
pub fn pauli_operator(
    h0: &Mat<c64>,
    hx: &Mat<c64>,
    hy: &Mat<c64>,
    hz: &Mat<c64>,
) -> Result<Mat<c64>> {
    let n = square(h0)?;
    for block in [hx, hy, hz] {
        if square(block)? != n {
            return Err(error("Pauli blocks differ in size"));
        }
    }
    let imaginary = c64::new(0.0, 1.0);
    let mut out = Mat::zeros(2 * n, 2 * n);
    for i in 0..n {
        for j in 0..n {
            out[(i, j)] = h0[(i, j)] + hz[(i, j)];
            out[(i + n, j + n)] = h0[(i, j)] - hz[(i, j)];
            out[(i, j + n)] = hx[(i, j)] - imaginary * hy[(i, j)];
            out[(i + n, j)] = hx[(i, j)] + imaginary * hy[(i, j)];
        }
    }
    square(&out)?;
    Ok(out)
}

/// BdG matrix [[h-mu I, Delta], [Delta^dagger, -(h-mu I)^T]].
/// Fermionic pairing requires Delta^T=-Delta, including spin/orbital indices.
/// This explicit full-space convention must not be confused with a reduced
/// spin-singlet Nambu basis, where the displayed gap can instead be symmetric.
pub fn nambu_hamiltonian(
    h: &Mat<c64>,
    pairing: &Mat<c64>,
    mu: f64,
    tolerance: f64,
) -> Result<Mat<c64>> {
    let n = square(h)?;
    if square(pairing)? != n || !mu.is_finite() || !tolerance.is_finite() || tolerance < 0.0 {
        return Err(error(
            "invalid Nambu shape, chemical potential or tolerance",
        ));
    }
    let mut h_scale = 0.0_f64;
    let mut d_scale = 0.0_f64;
    let mut h_defect = 0.0_f64;
    let mut d_defect = 0.0_f64;
    for i in 0..n {
        for j in 0..n {
            h_scale = h_scale.max(h[(i, j)].norm());
            d_scale = d_scale.max(pairing[(i, j)].norm());
            h_defect = h_defect.max((h[(i, j)] - h[(j, i)].conj()).norm());
            d_defect = d_defect.max((pairing[(i, j)] + pairing[(j, i)]).norm());
        }
    }
    if h_defect > tolerance * h_scale.max(1.0) || d_defect > tolerance * d_scale.max(1.0) {
        return Err(error(
            "normal Hamiltonian must be Hermitian and full-space pairing antisymmetric",
        ));
    }
    let mut out = Mat::zeros(2 * n, 2 * n);
    for i in 0..n {
        for j in 0..n {
            let shift = c64::new(if i == j { mu } else { 0.0 }, 0.0);
            out[(i, j)] = h[(i, j)] - shift;
            out[(i + n, j + n)] = -h[(j, i)] + shift;
            out[(i, j + n)] = pairing[(i, j)];
            out[(i + n, j)] = pairing[(j, i)].conj();
        }
    }
    square(&out)?;
    Ok(out)
}

fn square(matrix: &Mat<c64>) -> Result<usize> {
    if matrix.nrows() == 0 || matrix.nrows() != matrix.ncols() {
        return Err(error("operator must be a nonempty square matrix"));
    }
    for i in 0..matrix.nrows() {
        for j in 0..matrix.ncols() {
            let v = matrix[(i, j)];
            if !v.re.is_finite() || !v.im.is_finite() {
                return Err(error("non-finite operator"));
            }
        }
    }
    Ok(matrix.nrows())
}

fn error(message: &str) -> GxtbError {
    GxtbError::InvalidInput(format!("spinorial source: {message}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn pauli_source_contains_transverse_complex_spin_and_longitudinal_spin() {
        let scalar = |v| Mat::from_fn(1, 1, |_, _| c64::new(v, 0.0));
        let h = pauli_operator(&scalar(0.4), &scalar(0.2), &scalar(-0.3), &scalar(0.1)).unwrap();
        assert_eq!(h[(0, 0)], c64::new(0.5, 0.0));
        assert!((h[(1, 1)] - c64::new(0.3, 0.0)).norm() < 1e-15);
        assert_eq!(h[(0, 1)], c64::new(0.2, 0.3));
        assert_eq!(h[(1, 0)], h[(0, 1)].conj());
    }
    #[test]
    fn complex_singlet_pairing_obeys_bdg_particle_hole_symmetry() {
        let h = Mat::from_fn(2, 2, |i, j| {
            if i == j {
                c64::new(0.7 + i as f64 * 0.2, 0.0)
            } else {
                c64::new(0.1, if i < j { 0.2 } else { -0.2 })
            }
        });
        let delta = c64::new(0.03, 0.04);
        let d = Mat::from_fn(2, 2, |i, j| {
            if i == j {
                c64::new(0.0, 0.0)
            } else if i < j {
                delta
            } else {
                -delta
            }
        });
        let b = nambu_hamiltonian(&h, &d, 0.15, 1e-12).unwrap();
        for i in 0..4 {
            for j in 0..4 {
                assert!((b[(i, j)] - b[(j, i)].conj()).norm() < 1e-15);
                assert!((b[((i + 2) % 4, (j + 2) % 4)].conj() + b[(i, j)]).norm() < 1e-15);
            }
        }
        let symmetric = Mat::from_fn(2, 2, |_, _| delta);
        assert!(nambu_hamiltonian(&h, &symmetric, 0.15, 1e-12).is_err());
    }
}
