// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Field expansions of lattice-periodic operators and their star product.
//!
//! See the parent module for the product rule. A term of order `n` in the
//! field is stored as a real matrix without its factor `iⁿ`; the phase
//! expansion supplies exactly that factor, so products stay real.

use crate::error::Result;
use crate::magnetic::giao::SPEED_OF_LIGHT_AU;
use crate::matrix::Matrix;
use crate::molecule::{dot, norm};
use crate::periodic::Lattice;

/// `1/2c`, the coefficient of every magnetic phase.
pub(super) const PHASE: f64 = 0.5 / SPEED_OF_LIGHT_AU;

/// Highest order any expansion here carries.
pub(super) const MAX_ORDER: usize = 4;

/// Terms of an operator by field order. An absent term is zero.
#[derive(Clone, Debug, Default)]
pub(super) struct Series {
    pub(super) terms: [Option<Matrix>; MAX_ORDER + 1],
}

impl Series {
    pub(super) fn constant(matrix: Matrix) -> Self {
        let mut out = Self::default();
        out.terms[0] = Some(matrix);
        out
    }

    pub(super) fn accumulate(&mut self, order: usize, matrix: Matrix, scale: f64) -> Result<()> {
        match &mut self.terms[order] {
            Some(total) => total.add_scaled_assign(&matrix, scale)?,
            empty => *empty = Some(matrix.scaled(scale)),
        }
        Ok(())
    }

    pub(super) fn add(mut self, other: &Self, scale: f64) -> Result<Self> {
        for (order, term) in other.terms.iter().enumerate() {
            if let Some(term) = term {
                self.accumulate(order, term.clone(), scale)?;
            }
        }
        Ok(self)
    }

    /// The Hermitian adjoint: `(iⁿM)† = iⁿ(−1)ⁿMᵀ`.
    pub(super) fn adjoint(&self) -> Self {
        Self {
            terms: std::array::from_fn(|order| {
                self.terms[order].as_ref().map(|term| {
                    term.transpose()
                        .scaled(if order % 2 == 1 { -1.0 } else { 1.0 })
                })
            }),
        }
    }

    pub(super) fn take(&mut self, order: usize, n: usize) -> Matrix {
        self.terms[order]
            .take()
            .unwrap_or_else(|| Matrix::zeros(n, n))
    }

    /// `Σ Tr A_i C_j` over `i + j = order`, for a Hermitian second factor,
    /// whose stored terms have the parity `(−1)^j`. Closed bond pairs carry no
    /// phase, so the plain trace is complete.
    pub(super) fn trace_with(&self, other: &Self, order: usize) -> Result<f64> {
        let mut total = 0.0;
        for i in 0..=order {
            if let (Some(a), Some(c)) = (&self.terms[i], &other.terms[order - i]) {
                let parity = if (order - i) % 2 == 1 { -1.0 } else { 1.0 };
                total += parity * a.trace_product(c)?;
            }
        }
        Ok(total)
    }
}

/// Minimum images of the bonds between groups of equal centres.
pub(super) struct Bonds {
    row_group: Vec<usize>,
    column_group: Vec<usize>,
    /// By row group and column group.
    images: Vec<Vec<Vec<[f64; 3]>>>,
}

/// Image averages of `uᵖvᵠ`, the bond components in a right-handed frame
/// `(u, v, field)`, for every `p + q` up to the requested order.
pub(super) struct PlaneWeights {
    powers: Vec<Vec<Matrix>>,
}

/// Consecutive equal centres share a group.
fn groups(centres: &[[f64; 3]]) -> (Vec<usize>, Vec<[f64; 3]>) {
    let mut unique: Vec<[f64; 3]> = Vec::new();
    let index = centres
        .iter()
        .map(|centre| {
            if unique.last() != Some(centre) {
                unique.push(*centre);
            }
            unique.len() - 1
        })
        .collect();
    (index, unique)
}

impl Bonds {
    /// Bonds from every row centre to every column centre, on the torus of
    /// `lattice` when there is one.
    pub(super) fn new(rows: &[[f64; 3]], columns: &[[f64; 3]], lattice: Option<&Lattice>) -> Self {
        let (row_group, rows) = groups(rows);
        let (column_group, columns) = groups(columns);
        let images = rows
            .iter()
            .map(|row| {
                columns
                    .iter()
                    .map(|column| {
                        shortest_images(std::array::from_fn(|a| row[a] - column[a]), lattice)
                    })
                    .collect()
            })
            .collect();
        Self {
            row_group,
            column_group,
            images,
        }
    }

    pub(super) fn along(&self, u: [f64; 3], v: [f64; 3], order: usize) -> PlaneWeights {
        let powers = (0..=order)
            .map(|p| {
                (0..=order - p)
                    .map(|q| {
                        let averages: Vec<Vec<f64>> = self
                            .images
                            .iter()
                            .map(|row| {
                                row.iter()
                                    .map(|images| {
                                        images
                                            .iter()
                                            .map(|&d| {
                                                dot(d, u).powi(p as i32) * dot(d, v).powi(q as i32)
                                            })
                                            .sum::<f64>()
                                            / images.len() as f64
                                    })
                                    .collect()
                            })
                            .collect();
                        let mut matrix =
                            Matrix::zeros(self.row_group.len(), self.column_group.len());
                        for (i, &a) in self.row_group.iter().enumerate() {
                            for (j, &b) in self.column_group.iter().enumerate() {
                                matrix[(i, j)] = averages[a][b];
                            }
                        }
                        matrix
                    })
                    .collect()
            })
            .collect();
        PlaneWeights { powers }
    }
}

impl PlaneWeights {
    /// The image average of `u`, for weights through first order at least.
    pub(super) fn first(&self) -> &Matrix {
        &self.powers[1][0]
    }

    /// `A` with every element multiplied by its bond component along `u`
    /// (`axis` zero) or `v` (`axis` one).
    fn moment(&self, a: &Series, axis: usize) -> Series {
        let weight = &self.powers[1 - axis][axis];
        Series {
            terms: std::array::from_fn(|order| {
                a.terms[order].as_ref().map(|term| hadamard(term, weight))
            }),
        }
    }

    /// The weights of the reversed bonds.
    pub(super) fn reversed(&self) -> Self {
        Self {
            powers: self
                .powers
                .iter()
                .enumerate()
                .map(|(p, row)| {
                    row.iter()
                        .enumerate()
                        .map(|(q, matrix)| {
                            matrix
                                .transpose()
                                .scaled(if (p + q) % 2 == 1 { -1.0 } else { 1.0 })
                        })
                        .collect()
                })
                .collect(),
        }
    }
}

/// The minimum images of a bond vector on a torus.
fn shortest_images(bond: [f64; 3], lattice: Option<&Lattice>) -> Vec<[f64; 3]> {
    let Some(lattice) = lattice else {
        return vec![bond];
    };
    let axes = lattice.periodicity().axes();
    let vectors = lattice.vectors();
    let reciprocal = lattice.reciprocal();
    let mut reduced = bond;
    for a in 0..3 {
        if axes[a] {
            let turns = (dot(bond, reciprocal[a]) / std::f64::consts::TAU).round();
            for c in 0..3 {
                reduced[c] -= turns * vectors[a][c];
            }
        }
    }
    let range = |a: usize| if axes[a] { -2i32..=2 } else { 0..=0 };
    let mut candidates = Vec::new();
    let mut shortest = f64::INFINITY;
    for n0 in range(0) {
        for n1 in range(1) {
            for n2 in range(2) {
                let d: [f64; 3] = std::array::from_fn(|c| {
                    reduced[c]
                        + f64::from(n0) * vectors[0][c]
                        + f64::from(n1) * vectors[1][c]
                        + f64::from(n2) * vectors[2][c]
                });
                let length = norm(d);
                shortest = shortest.min(length);
                candidates.push((length, d));
            }
        }
    }
    candidates.retain(|(length, _)| *length <= shortest + 1e-6);
    candidates.into_iter().map(|(_, d)| d).collect()
}

pub(super) fn hadamard(a: &Matrix, b: &Matrix) -> Matrix {
    let mut out = a.clone();
    for i in 0..a.nrows() {
        for j in 0..a.ncols() {
            out[(i, j)] *= b[(i, j)];
        }
    }
    out
}

/// `A ⋆ C` through `order`. `wa` and `wc` are the bond weights of the two
/// factors.
pub(super) fn star(
    a: &Series,
    wa: &PlaneWeights,
    c: &Series,
    wc: &PlaneWeights,
    order: usize,
) -> Result<Series> {
    let mut out = Series::default();
    for (i, left) in a.terms.iter().enumerate() {
        for (j, right) in c.terms.iter().enumerate() {
            let (Some(left), Some(right)) = (left, right) else {
                continue;
            };
            if i + j > order {
                continue;
            }
            // `[g(u₁v₂ − v₁u₂)]ⁿ/n!` by the binomial theorem.
            let mut factor = 1.0;
            for n in 0..=order - i - j {
                if n > 0 {
                    factor *= PHASE / n as f64;
                }
                let mut binomial = 1.0;
                for k in 0..=n {
                    if n == 0 {
                        out.accumulate(i + j, left.mul(right)?, 1.0)?;
                    } else {
                        let product = hadamard(left, &wa.powers[n - k][k])
                            .mul(&hadamard(right, &wc.powers[k][n - k]))?;
                        out.accumulate(i + j + n, product, factor * binomial)?;
                    }
                    binomial *= -((n - k) as f64) / (k + 1) as f64;
                }
            }
        }
    }
    Ok(out)
}

/// Derivatives of the order-two term of `Tr G⋆A⋆C` with respect to the bond
/// components `(u, v)` of `A` and of `C`, for fixed matrices.
pub(super) struct BondAdjoint {
    pub(super) left: [Matrix; 2],
    pub(super) right: [Matrix; 2],
}

/// The phase of the triangle of `A` and `C` is `g(u₁v₂ − v₁u₂)`. `wg`, `wa`
/// and `wc` are the bond weights of the three factors.
pub(super) fn bond_adjoint(
    g: &Series,
    wg: &PlaneWeights,
    a: &Series,
    wa: &PlaneWeights,
    c: &Series,
    wc: &PlaneWeights,
) -> Result<BondAdjoint> {
    // `A ∘ Zᵀ` of order one; the derivative of the phase is the other order.
    let close = |x: &Series, z: &Series, scale: f64| -> Matrix {
        let mut out: Option<Matrix> = None;
        for i in 0..=1 {
            if let (Some(x), Some(z)) = (&x.terms[i], &z.terms[1 - i]) {
                let term = hadamard(x, &z.transpose()).scaled(scale * PHASE);
                out = Some(match out {
                    Some(mut total) => {
                        for r in 0..term.nrows() {
                            for s in 0..term.ncols() {
                                total[(r, s)] += term[(r, s)];
                            }
                        }
                        total
                    }
                    None => term,
                });
            }
        }
        out.unwrap_or_else(|| {
            let shape = x.terms.iter().flatten().next();
            shape.map_or_else(
                || Matrix::zeros(0, 0),
                |x| Matrix::zeros(x.nrows(), x.ncols()),
            )
        })
    };
    let after = |axis: usize| star(&wc.moment(c, axis), wc, g, wg, 1);
    let before = |axis: usize| star(g, wg, &wa.moment(a, axis), wa, 1);
    Ok(BondAdjoint {
        left: [close(a, &after(1)?, 1.0), close(a, &after(0)?, -1.0)],
        right: [close(c, &before(1)?, -1.0), close(c, &before(0)?, 1.0)],
    })
}

/// Unit vectors `(u, v)` with `u × v = normal`.
pub(super) fn transverse_frame(normal: [f64; 3]) -> [[f64; 3]; 2] {
    let cross = |a: [f64; 3], b: [f64; 3]| {
        std::array::from_fn(|i| {
            let (j, k) = ((i + 1) % 3, (i + 2) % 3);
            a[j] * b[k] - a[k] * b[j]
        })
    };
    let axis = (0..3)
        .min_by(|&a, &b| normal[a].abs().total_cmp(&normal[b].abs()))
        .expect("three axes");
    let mut seed = [0.0; 3];
    seed[axis] = 1.0;
    let raw: [f64; 3] = cross(normal, seed);
    let length = norm(raw);
    let u = raw.map(|x| x / length);
    [u, cross(normal, u)]
}
