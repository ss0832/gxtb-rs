// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Products of translation-invariant matrices on the Born-von Kármán torus.
//!
//! The k-point SCF holds its matrices on the supercell. Each of them is
//! block-circulant: the block between cells `a` and `c` depends on `c − a`
//! alone, so the blocks `A_{0c}` of the first cell hold the whole matrix. Such
//! matrices are closed under products, and the Bloch sums
//!
//! ```text
//!   A(k) = Σ_c e^{ik·c} A_{0c},      A_{0c} = 1/N Σ_k e^{−ik·c} A(k)
//! ```
//!
//! turn a product into one product per `k`: `(AB)(k) = A(k) B(k)`. The cost of
//! a product falls from `(N n)³` to `N n³` for `N` cells of `n` functions. For
//! real matrices `A(−k)` is the conjugate of `A(k)`, and one of the two is
//! computed.
//!
//! The matrices keep their supercell storage. A factor is read in the rows of
//! cell 0 only, and a result has every block row equal to the first one, word
//! for word.

use faer::c64;
use rayon::prelude::*;

use crate::error::{GxtbError, Result};
use crate::index_maps::{cell_indices as indices, difference, negated};
use crate::matrix::Matrix;

/// Bloch transform and product of the block-circulant matrices of one torus.
#[derive(Clone, Debug)]
pub(crate) struct TorusAlgebra {
    factors: [usize; 3],
    /// Functions per cell.
    block: usize,
    /// One of each pair `±k`.
    points: Vec<TorusPoint>,
}

#[derive(Clone, Debug)]
struct TorusPoint {
    /// `(cos k·c, sin k·c)` by cell; every sine is zero where `k ≡ −k`.
    phases: Vec<(f64, f64)>,
    /// Whether `k ≡ −k`, where `A(k)` is real.
    real: bool,
}

/// `A(k)` by point: its real and imaginary part, the latter where it exists.
type Bloch = Vec<(Matrix, Option<Matrix>)>;

impl TorusAlgebra {
    /// For matrices of `functions` rows over `factors` cells, cell-major with
    /// the last axis running fastest.
    pub(crate) fn new(factors: [usize; 3], functions: usize) -> Result<Self> {
        let cells = factors.iter().try_fold(1_usize, |n, &f| n.checked_mul(f)).unwrap_or(0);
        if cells == 0 || functions == 0 || !functions.is_multiple_of(cells) {
            return Err(GxtbError::InvalidInput(format!(
                "a torus of {factors:?} cells cannot carry {functions} functions"
            )));
        }
        let points = (0..cells)
            .filter(|&k| k <= negated(factors, k))
            .map(|k| TorusPoint {
                phases: (0..cells).map(|c| phase(factors, k, c)).collect(),
                real: k == negated(factors, k),
            })
            .collect();
        Ok(Self {
            factors,
            block: functions / cells,
            points,
        })
    }

    fn cells(&self) -> usize {
        self.factors.iter().product()
    }

    fn check(&self, matrix: &Matrix) -> Result<()> {
        let n = self.cells() * self.block;
        if matrix.nrows() == n && matrix.ncols() == n {
            return Ok(());
        }
        Err(GxtbError::DimensionMismatch {
            context: "matrix on the k-point torus".to_string(),
            expected: format!("{n}x{n}"),
            actual: format!("{}x{}", matrix.nrows(), matrix.ncols()),
        })
    }

    fn forward(&self, matrix: &Matrix) -> Result<Bloch> {
        self.check(matrix)?;
        let n = self.block;
        let row = |r: usize| &matrix.data()[r * matrix.ncols()..(r + 1) * matrix.ncols()];
        Ok(self
            .points
            .par_iter()
            .map(|point| {
                let mut parts = [Matrix::zeros(n, n), Matrix::zeros(if point.real { 0 } else { n }, n)];
                for r in 0..n {
                    for (block, &(cosine, sine)) in row(r).chunks_exact(n).zip(&point.phases) {
                        let [real, imaginary] = &mut parts;
                        add_scaled(&mut real.data_mut()[r * n..(r + 1) * n], cosine, block);
                        if !point.real {
                            add_scaled(&mut imaginary.data_mut()[r * n..(r + 1) * n], sine, block);
                        }
                    }
                }
                let [real, imaginary] = parts;
                (real, (!point.real).then_some(imaginary))
            })
            .collect())
    }

    fn backward(&self, bloch: &Bloch) -> Matrix {
        let (n, cells) = (self.block, self.cells());
        let width = n * cells;
        let mut out = Matrix::zeros(width, width);
        let (home, rest) = out.data_mut().split_at_mut(n * width);
        home.par_chunks_mut(width).enumerate().for_each(|(r, home)| {
            for (point, (real, imaginary)) in self.points.iter().zip(bloch) {
                let weight = if point.real { 1.0 } else { 2.0 } / cells as f64;
                for (block, &(cosine, sine)) in home.chunks_exact_mut(n).zip(&point.phases) {
                    add_scaled(block, weight * cosine, &real.data()[r * n..(r + 1) * n]);
                    if let Some(imaginary) = imaginary {
                        add_scaled(block, weight * sine, &imaginary.data()[r * n..(r + 1) * n]);
                    }
                }
            }
        });
        self.repeat_home_rows(home, rest);
        out
    }

    /// Fill the block rows of the other cells from that of cell 0.
    fn repeat_home_rows(&self, home: &[f64], rest: &mut [f64]) {
        let (n, width) = (self.block, self.block * self.cells());
        rest.par_chunks_mut(n * width).enumerate().for_each(|(row, rows)| {
            for (r, target) in rows.chunks_exact_mut(width).enumerate() {
                let source = &home[r * width..(r + 1) * width];
                for (to, block) in target.chunks_exact_mut(n).enumerate() {
                    let relative = difference(self.factors, row + 1, to);
                    block.copy_from_slice(&source[relative * n..(relative + 1) * n]);
                }
            }
        });
    }

    /// The mean of `matrix` over the translations of the torus: its nearest
    /// translation-invariant matrix.
    pub(crate) fn mean_over_translations(&self, matrix: &Matrix) -> Result<Matrix> {
        self.check(matrix)?;
        let (n, cells) = (self.block, self.cells());
        let width = n * cells;
        let mut out = Matrix::zeros(width, width);
        let (home, rest) = out.data_mut().split_at_mut(n * width);
        for from in 0..cells {
            for r in 0..n {
                let source = &matrix.data()[(from * n + r) * width..(from * n + r + 1) * width];
                for (to, block) in source.chunks_exact(n).enumerate() {
                    let start = r * width + difference(self.factors, from, to) * n;
                    add_scaled(&mut home[start..start + n], 1.0 / cells as f64, block);
                }
            }
        }
        self.repeat_home_rows(home, rest);
        Ok(out)
    }

    /// The symmetric translation-invariant matrix whose first block row is
    /// that of the symmetric `matrix`.
    pub(crate) fn first_cell_repeated(&self, matrix: &Matrix) -> Result<Matrix> {
        self.check(matrix)?;
        let mut out = Matrix::zeros(matrix.nrows(), matrix.ncols());
        let first = self.block * matrix.ncols();
        let (home, rest) = out.data_mut().split_at_mut(first);
        home.copy_from_slice(&matrix.data()[..first]);
        self.repeat_home_rows(home, rest);
        out.symmetrize();
        Ok(out)
    }

    /// `A · B`.
    pub(crate) fn mul(&self, a: &Matrix, b: &Matrix) -> Result<Matrix> {
        let (a, b) = (self.forward(a)?, self.forward(b)?);
        let product = a
            .par_iter()
            .zip(&b)
            .map(|((ar, ai), (br, bi))| {
                let mut real = ar.mul(br)?;
                let (Some(ai), Some(bi)) = (ai, bi) else {
                    return Ok((real, None));
                };
                real.add_scaled_assign(&ai.mul(bi)?, -1.0)?;
                let mut imaginary = ar.mul(bi)?;
                imaginary.add_assign(&ai.mul(br)?)?;
                Ok((real, Some(imaginary)))
            })
            .collect::<Result<Bloch>>()?;
        Ok(self.backward(&product))
    }

    /// `S^{−1/2}` of a symmetric positive-definite `S`.
    pub(crate) fn inverse_square_root(&self, matrix: &Matrix) -> Result<Matrix> {
        let n = self.block;
        let refuse = |why: String| {
            GxtbError::InvalidInput(format!("the k-point overlap has no inverse square root: {why}"))
        };
        let roots = self
            .forward(matrix)?
            .par_iter()
            .map(|(real, imaginary)| {
                let folded = faer::Mat::from_fn(n, n, |i, j| {
                    c64::new(real[(i, j)], imaginary.as_ref().map_or(0.0, |m| m[(i, j)]))
                });
                let eigen = folded
                    .self_adjoint_eigen(faer::Side::Lower)
                    .map_err(|error| refuse(format!("{error:?}")))?;
                let (vectors, values) = (eigen.U(), eigen.S());
                let mut parts = [Matrix::zeros(n, n), Matrix::zeros(n, n)];
                for band in 0..n {
                    let value = values[band].re;
                    if !(value > 0.0 && value.is_finite()) {
                        return Err(refuse(format!("eigenvalue {value:e}")));
                    }
                    let weight = 1.0 / value.sqrt();
                    for i in 0..n {
                        for j in 0..n {
                            let element = vectors[(i, band)] * vectors[(j, band)].conj();
                            parts[0][(i, j)] += weight * element.re;
                            parts[1][(i, j)] += weight * element.im;
                        }
                    }
                }
                let [root, twist] = parts;
                Ok((root, imaginary.as_ref().map(|_| twist)))
            })
            .collect::<Result<Bloch>>()?;
        Ok(self.backward(&roots))
    }
}

/// `A · B`, on the torus when both factors are translation-invariant on it.
pub(crate) fn product(torus: Option<&TorusAlgebra>, a: &Matrix, b: &Matrix) -> Result<Matrix> {
    match torus {
        Some(torus) => torus.mul(a, b),
        None => a.mul(b),
    }
}

fn add_scaled(out: &mut [f64], factor: f64, source: &[f64]) {
    for (value, source) in out.iter_mut().zip(source) {
        *value += factor * source;
    }
}

/// `(cos, sin)` of `2π Σ mᵢ cᵢ / fᵢ`. Whole quarter turns are exact.
fn phase(factors: [usize; 3], point: usize, cell: usize) -> (f64, f64) {
    let (m, c) = (indices(factors, point), indices(factors, cell));
    // Over the common denominator, reduced to one turn in integers.
    let turn = factors.iter().product::<usize>() as u128;
    let numerator = (0..3)
        .map(|axis| (m[axis] * c[axis] % factors[axis]) as u128 * (turn / factors[axis] as u128))
        .sum::<u128>()
        % turn;
    let phase = super::complex::unit_phase(
        2.0 * std::f64::consts::PI * (numerator as f64 / turn as f64),
    );
    (phase.re, phase.im)
}

#[cfg(test)]
mod tests {
    use super::*;

    const TORI: [[usize; 3]; 9] = [
        [1, 1, 1],
        [2, 1, 1],
        [1, 3, 1],
        [1, 1, 4],
        [2, 2, 2],
        [3, 3, 1],
        [2, 3, 4],
        [5, 2, 1],
        [3, 1, 3],
    ];

    /// A block-circulant matrix without any other symmetry.
    fn circulant(factors: [usize; 3], n: usize, seed: f64) -> Matrix {
        let cells: usize = factors.iter().product();
        let element = |c: usize, r: usize, s: usize| {
            let x = (seed + 1.7 * c as f64 + 0.31 * r as f64 + 2.9 * s as f64) * 12.9898;
            (x.sin() * 43_758.545_3).fract()
        };
        let mut out = Matrix::zeros(cells * n, cells * n);
        for from in 0..cells {
            for to in 0..cells {
                for r in 0..n {
                    for s in 0..n {
                        out[(from * n + r, to * n + s)] = element(difference(factors, from, to), r, s);
                    }
                }
            }
        }
        out
    }

    #[test]
    fn products_equal_the_dense_product_on_every_torus() {
        for factors in TORI {
            for n in [1, 2, 5] {
                let size = n * factors.iter().product::<usize>();
                let torus = TorusAlgebra::new(factors, size).unwrap();
                let (a, b) = (circulant(factors, n, 0.3), circulant(factors, n, 7.1));
                let dense = a.mul(&b).unwrap();
                let fast = torus.mul(&a, &b).unwrap();
                let worst = fast.sub(&dense).unwrap().max_abs();
                assert!(worst <= 1.0e-14 * size as f64, "{factors:?} {n}: {worst:e}");
                assert!(dense.max_abs() > 0.1);
                // Not the product in the other order, nor the plain rows of cell 0.
                if size > 1 && n > 1 {
                    assert!(fast.sub(&b.mul(&a).unwrap()).unwrap().max_abs() > 1.0e-3);
                }
            }
        }
    }

    #[test]
    fn a_result_is_circulant_to_the_bit_and_reads_the_home_rows() {
        let factors = [2, 3, 2];
        let n = 3;
        let torus = TorusAlgebra::new(factors, 36).unwrap();
        let (a, b) = (circulant(factors, n, 1.3), circulant(factors, n, 2.2));
        let product = torus.mul(&a, &b).unwrap();
        for from in 0..12 {
            for to in 0..12 {
                let relative = difference(factors, from, to);
                for r in 0..n {
                    for s in 0..n {
                        let here = product[(from * n + r, to * n + s)];
                        assert_eq!(here.to_bits(), product[(r, relative * n + s)].to_bits());
                    }
                }
            }
        }
        let mut other = a.clone();
        for row in n..36 {
            other[(row, 0)] = 1.0e3;
        }
        assert_eq!(torus.mul(&other, &b).unwrap().data(), product.data());
    }

    #[test]
    fn every_point_is_kept_or_is_the_negative_of_a_kept_one() {
        for factors in TORI {
            let cells: usize = factors.iter().product();
            let torus = TorusAlgebra::new(factors, cells).unwrap();
            let weights: usize = torus.points.iter().map(|p| if p.real { 1 } else { 2 }).sum();
            assert_eq!(weights, cells, "{factors:?}");
            for k in 0..cells {
                assert_eq!(negated(factors, negated(factors, k)), k);
                for c in 0..cells {
                    let (x, y) = phase(factors, k, c);
                    let (u, v) = phase(factors, negated(factors, k), c);
                    assert!((x - u).abs() < 1.0e-15 && (y + v).abs() < 1.0e-15);
                    assert!((x * x + y * y - 1.0).abs() < 1.0e-15);
                }
            }
        }
    }

    #[test]
    fn the_inverse_square_root_orthonormalizes() {
        for factors in TORI {
            for n in [1, 4] {
                let size = n * factors.iter().product::<usize>();
                let torus = TorusAlgebra::new(factors, size).unwrap();
                let a = circulant(factors, n, 0.7);
                let mut metric = a.mul_transpose(&a).unwrap();
                for i in 0..size {
                    metric[(i, i)] += 0.5;
                }
                let root = torus.inverse_square_root(&metric).unwrap();
                let unit = root.mul(&metric).unwrap().mul(&root).unwrap();
                for i in 0..size {
                    for j in 0..size {
                        let expected = if i == j { 1.0 } else { 0.0 };
                        assert!((unit[(i, j)] - expected).abs() < 1.0e-12, "{factors:?} {i} {j}");
                        assert!((root[(i, j)] - root[(j, i)]).abs() < 1.0e-13);
                    }
                }
                for i in 0..size {
                    metric[(i, i)] -= 1.0e4;
                }
                assert!(torus.inverse_square_root(&metric).is_err());
            }
        }
    }

    #[test]
    fn shapes_that_do_not_fit_are_refused() {
        assert!(TorusAlgebra::new([2, 2, 1], 6).is_err());
        assert!(TorusAlgebra::new([0, 2, 1], 6).is_err());
        assert!(TorusAlgebra::new([2, 1, 1], 0).is_err());
        assert!(TorusAlgebra::new([usize::MAX, 2, 1], 6).is_err());
        let torus = TorusAlgebra::new([2, 1, 1], 4).unwrap();
        assert!(torus.mul(&Matrix::zeros(4, 4), &Matrix::zeros(4, 2)).is_err());
        assert!(torus.mul(&Matrix::zeros(2, 2), &Matrix::zeros(4, 4)).is_err());
    }
}
