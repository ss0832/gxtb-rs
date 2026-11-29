// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! The generic SEMI-ANALYTIC frozen-density row driver.
//!
//! A term whose frozen-density Hessian is the outer geometry derivative of its
//! analytic frozen- gradient row uses this: the inner row stays
//! production-exact, and the only approximation is the O(h^2) outer
//! truncation. That is the plan-sanctioned treatment for the operator-valued
//! sectors (periodic AES / ACP / H0 anisotropy) and for ALPB solvation.
//!
//! It lives HERE, not under , because it is not periodic: a
//! molecular term calling a helper out of a periodic module is exactly the
//! shape that later gets duplicated as "I need the molecular one".

use crate::calculator::GxtbCalculator;
use crate::error::{GxtbError, Result};
use crate::integrals::{GeneratedScfOptions, GeneratedScfState};
use crate::matrix::Matrix;
use crate::molecule::Molecule;

/// Displace one Cartesian coordinate, KEEPING the lattice.
///
/// The single owner of the displaced-geometry construction used by every
/// semi-analytic frozen row. See the module docs: the cell-dropping variant of
/// this three-liner has caused two separate silent-molecular-fallback bugs.
pub(crate) fn displaced_preserving_cell(
    molecule: &Molecule,
    component: usize,
    delta: f64,
) -> Result<Molecule> {
    let mut atoms = molecule.atoms().to_vec();
    atoms[component / 3].position[component % 3] += delta;
    let mut displaced = Molecule::with_charge_and_multiplicity(
        atoms,
        molecule.total_charge(),
        molecule.spin_multiplicity(),
    )?;
    if let Some(cell) = molecule.cell() {
        displaced.set_cell(Some(cell.clone()));
    }
    Ok(displaced)
}

/// Outer central difference of an analytic frozen-`P` gradient row.
///
/// `row(molecule, generated)` must return the term's ANALYTIC gradient at the
/// displaced geometry with the density frozen at the caller's `P0`. Returns the
/// RAW (unsymmetrized) Jacobian `dg_a/dR_b`; the caller symmetrizes, matching
/// the convention of the molecular semi-analytic blocks.
pub(crate) fn frozen_row_fd_hessian(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    fd_step: f64,
    row: &dyn Fn(&Molecule, &GeneratedScfState) -> Result<Vec<f64>>,
) -> Result<Matrix> {
    let ndof = 3 * molecule.len();
    let mut hessian = Matrix::zeros(ndof, ndof);
    for b in 0..ndof {
        let plus = displaced_preserving_cell(molecule, b, fd_step)?;
        let minus = displaced_preserving_cell(molecule, b, -fd_step)?;
        let gen_plus = calculator.generate_scf_state(&plus, options.clone())?;
        let gen_minus = calculator.generate_scf_state(&minus, options.clone())?;
        let row_plus = row(&plus, &gen_plus)?;
        let row_minus = row(&minus, &gen_minus)?;
        if row_plus.len() != ndof || row_minus.len() != ndof {
            return Err(GxtbError::InvalidInput(format!(
                "periodic frozen row: expected {ndof} components, got {} / {}",
                row_plus.len(),
                row_minus.len()
            )));
        }
        for a in 0..ndof {
            hessian[(a, b)] = (row_plus[a] - row_minus[a]) / (2.0 * fd_step);
        }
    }
    Ok(hessian)
}

/// Symmetrize a raw Jacobian into a Hessian block.
pub(crate) fn symmetrize(raw: &Matrix) -> Result<Matrix> {
    let n = raw.nrows();
    let mut out = Matrix::zeros(n, n);
    for a in 0..n {
        for b in 0..n {
            out[(a, b)] = 0.5 * (raw[(a, b)] + raw[(b, a)]);
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::molecule::Atom;
    use crate::periodic::Lattice;

    fn atom(z: u8, position: [f64; 3]) -> Atom {
        Atom {
            atomic_number: z,
            position,
        }
    }

    /// ROOT-CAUSE REGRESSION for the cell-dropping displacement.
    ///
    /// The bug this guards is not "the numbers are a bit off" — a displaced
    /// geometry without a lattice runs the whole term along the MOLECULAR
    /// branch, so the row is a different physical quantity. Asserting the
    /// lattice survives is the check that actually distinguishes them; the
    /// positions assert pins that only the intended coordinate moved.
    #[test]
    fn displaced_geometry_keeps_the_lattice() {
        let lattice =
            Lattice::new([[7.0, 0.0, 0.0], [0.0, 7.5, 0.0], [0.0, 0.0, 8.0]]).expect("lattice");
        let mut molecule = Molecule::new(
            vec![atom(8, [0.0, 0.0, 0.0]), atom(1, [0.13, 1.43, 1.06])],
            0,
        )
        .expect("molecule");
        molecule.set_cell(Some(lattice.clone()));

        let displaced = displaced_preserving_cell(&molecule, 4, 0.01).expect("displaced");
        let cell = displaced
            .cell()
            .expect("displaced geometry must keep the cell");
        assert_eq!(cell.vectors(), lattice.vectors());
        assert!((displaced.atoms()[1].position[1] - 1.44).abs() < 1.0e-14);
        assert!((displaced.atoms()[1].position[0] - 0.13).abs() < 1.0e-14);
        assert!((displaced.atoms()[0].position[0]).abs() < 1.0e-14);

        // And a molecule stays a molecule (no lattice invented).
        let bare = Molecule::new(vec![atom(8, [0.0, 0.0, 0.0])], 0).expect("bare");
        assert!(
            displaced_preserving_cell(&bare, 0, 0.01)
                .expect("bare displaced")
                .cell()
                .is_none()
        );
    }
}
