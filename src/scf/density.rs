// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.

//! Symmetric densities C diag(w) Cᵀ, including negative energy weights.
//! See [axtb 0.2.0, weighted_outer_sym](https://github.com/atomsforhumanity/axtb/blob/65d0f64a9a8211f73b0738ff908b7a414975f50b/crates/base/src/linalg/density.rs)
//! and [faer 0.24 triangular matrix products](https://docs.rs/faer/0.24.0/faer/linalg/matmul/triangular/fn.matmul.html).
//! Each selected column is retained, including subnormal or negative weights.

use crate::matrix::Matrix;
use faer::linalg::matmul::triangular::{BlockStructure, matmul};
use faer::{Accum, MatMut, MatRef, Par};
use std::cell::RefCell;

pub(super) const BLOCKED_MIN_DIM: usize = 64;

#[derive(Default)]
struct DensityWorkspace {
    weighted: Vec<f64>,
    selected: Vec<f64>,
}

thread_local! {
    static WORKSPACE: RefCell<DensityWorkspace> = RefCell::new(DensityWorkspace::default());
}

pub(super) fn occupied_outer_product(c: &Matrix, orbitals: &[(usize, f64)]) -> Matrix {
    let n = c.nrows();
    let mut density = Matrix::zeros(n, n);
    if orbitals.is_empty() {
        return density;
    }
    if n >= BLOCKED_MIN_DIM {
        WORKSPACE.with_borrow_mut(|work| work.contract(c, orbitals, &mut density));
    } else {
        for &(column, weight) in orbitals {
            for i in 0..n {
                let weighted = weight * c[(i, column)];
                for j in 0..=i {
                    density[(i, j)] += weighted * c[(j, column)];
                }
            }
        }
    }
    for row in 0..n {
        for col in 0..row {
            density[(col, row)] = density[(row, col)];
        }
    }
    density
}

impl DensityWorkspace {
    fn contract(&mut self, c: &Matrix, orbitals: &[(usize, f64)], density: &mut Matrix) {
        let n = c.nrows();
        let k = orbitals.len();
        self.weighted.resize(n * k, 0.0);
        let start = orbitals[0].0;
        let consecutive = orbitals
            .iter()
            .enumerate()
            .all(|(i, &(column, _))| column == start + i);
        if !consecutive {
            self.selected.resize(n * k, 0.0);
        }
        for row in 0..n {
            for (slot, &(column, weight)) in orbitals.iter().enumerate() {
                let value = c[(row, column)];
                self.weighted[row * k + slot] = weight * value;
                if !consecutive {
                    self.selected[row * k + slot] = value;
                }
            }
        }
        let plain = if consecutive {
            MatRef::from_row_major_slice(c.data(), n, c.ncols()).subcols(start, k)
        } else {
            MatRef::from_row_major_slice(&self.selected[..n * k], n, k)
        };
        matmul(
            MatMut::from_row_major_slice_mut(density.data_mut(), n, n),
            BlockStructure::TriangularLower,
            Accum::Replace,
            MatRef::from_row_major_slice(&self.weighted, n, k),
            BlockStructure::Rectangular,
            plain.transpose(),
            BlockStructure::Rectangular,
            1.0,
            Par::rayon(0),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn signed_and_fractional_weights_match_every_entry() {
        for n in [7, 64, 113] {
            let m = 5;
            let c = Matrix::from_vec(n, m, (0..n * m).map(|i| (i as f64 + 0.25).sin()).collect())
                .unwrap();
            for selected in [
                vec![(0, -2.0), (1, 0.55), (2, -0.125), (3, 0.0), (4, 1e-17)],
                vec![(4, 1e-17), (2, -0.125), (0, 0.55)],
                vec![(3, -1e-150)],
                vec![(3, -1e-302)],
            ] {
                let result = occupied_outer_product(&c, &selected);
                for i in 0..n {
                    for j in 0..n {
                        let reference: f64 = selected
                            .iter()
                            .map(|&(col, w)| c[(i, col)] * (w * c[(j, col)]))
                            .sum();
                        let scale: f64 = selected
                            .iter()
                            .map(|&(col, w)| (c[(i, col)] * w * c[(j, col)]).abs())
                            .sum();
                        assert!(
                            (result[(i, j)] - reference).abs()
                                <= 4.0 * f64::EPSILON * scale + 2.0 * f64::from_bits(1),
                            "{n} {i} {j}"
                        );
                        assert_eq!(result[(i, j)].to_bits(), result[(j, i)].to_bits());
                    }
                }
            }
        }
    }
}
