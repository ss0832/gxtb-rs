// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Two-centre overlap, kinetic and position integrals between contracted
//! Gaussian shells, and the reverse accumulation of their nuclear gradients.
//!
//! The one-dimensional overlaps follow the recurrence of S. Obara and
//! A. Saika, J. Chem. Phys. 84, 3963 (1986), <https://doi.org/10.1063/1.450106>.

use crate::formula::{
    CoulombShell, cartesian_angular_tuples, cartesian_primitive_normalization,
    cartesian_to_spherical_transform,
};
use crate::matrix::Matrix;
use crate::{GxtbError, Result};
use rayon::prelude::*;
use std::f64::consts::PI;

/// Overlap, kinetic energy and the three components of the position.
pub(super) const OPERATORS: usize = 5;
/// Symmetric pairs of field directions that one sweep carries.
pub(super) const PAIRS: usize = 6;
/// Primitive pairs whose Gaussian product prefactor lies below `exp(-CUTOFF)`
/// are below the rounding of every matrix element.
const CUTOFF: f64 = 45.0;

/// A shell with the normalisation of each Cartesian component attached.
pub(super) struct Shell {
    l: usize,
    center: [f64; 3],
    pub(super) atom: usize,
    offset: usize,
    exponents: Vec<f64>,
    coefficients: Vec<f64>,
    tuples: Vec<[usize; 3]>,
    /// `[primitive][component]`.
    norms: Vec<Vec<f64>>,
    /// Cartesian by spherical.
    transform: Matrix,
}

impl Shell {
    pub(super) fn new(shell: &CoulombShell, atom: usize) -> Result<Self> {
        let l = shell.angular_momentum;
        let tuples = cartesian_angular_tuples(l);
        let norms = shell
            .exponents
            .iter()
            .map(|&e| {
                tuples
                    .iter()
                    .map(|&t| cartesian_primitive_normalization(e, t))
                    .collect()
            })
            .collect();
        Ok(Self {
            l,
            center: shell.center,
            atom,
            offset: shell.ao_offset,
            exponents: shell.exponents.clone(),
            coefficients: shell.coefficients.clone(),
            tuples,
            norms,
            transform: cartesian_to_spherical_transform(l)?,
        })
    }

    fn size(&self) -> usize {
        self.transform.ncols()
    }

    pub(super) fn functions(&self) -> std::ops::Range<usize> {
        self.offset..self.offset + self.size()
    }
}

/// One-dimensional tables of a primitive pair, `[axis][bra power][ket power]`
/// in a flat array. The bra carries one extra power for the derivative.
struct Tables {
    stride: usize,
    width: usize,
    overlap: Vec<f64>,
    kinetic: Vec<f64>,
    position: Vec<f64>,
}

impl Tables {
    fn new() -> Self {
        Self {
            stride: 0,
            width: 0,
            overlap: Vec::new(),
            kinetic: Vec::new(),
            position: Vec::new(),
        }
    }

    fn at(&self, axis: usize, i: usize, j: usize) -> usize {
        axis * self.stride + i * self.width + j
    }

    /// Fill the tables; `false` when the pair is negligible.
    fn fill(
        &mut self,
        (la, a, bra): (usize, f64, [f64; 3]),
        (lb, b, ket): (usize, f64, [f64; 3]),
        origin: [f64; 3],
    ) -> bool {
        let p = a + b;
        let mu = a * b / p;
        let distance: f64 = (0..3).map(|k| (bra[k] - ket[k]).powi(2)).sum();
        if mu * distance > CUTOFF {
            return false;
        }
        self.width = lb + 3;
        self.stride = (la + 2) * self.width;
        for table in [&mut self.overlap, &mut self.kinetic, &mut self.position] {
            table.clear();
            table.resize(3 * self.stride, 0.0);
        }
        let half = 0.5 / p;
        for axis in 0..3 {
            let separation = bra[axis] - ket[axis];
            let (pa, pb) = (-b / p * separation, a / p * separation);
            let zero = self.at(axis, 0, 0);
            self.overlap[zero] = (PI / p).sqrt() * (-mu * separation * separation).exp();
            for j in 0..lb + 2 {
                let mut value = pb * self.overlap[zero + j];
                if j > 0 {
                    value += j as f64 * half * self.overlap[zero + j - 1];
                }
                self.overlap[zero + j + 1] = value;
            }
            for i in 0..=la {
                for j in 0..lb + 3 {
                    let here = self.at(axis, i, j);
                    let mut value = pa * self.overlap[here];
                    if i > 0 {
                        value += i as f64 * half * self.overlap[here - self.width];
                    }
                    if j > 0 {
                        value += j as f64 * half * self.overlap[here - 1];
                    }
                    self.overlap[here + self.width] = value;
                }
            }
            let shift = ket[axis] - origin[axis];
            for i in 0..=la + 1 {
                for j in 0..=lb {
                    let here = self.at(axis, i, j);
                    let s = self.overlap[here];
                    self.position[here] = self.overlap[here + 1] + shift * s;
                    let mut t = b * (2 * j + 1) as f64 * s - 2.0 * b * b * self.overlap[here + 2];
                    if j > 1 {
                        t -= 0.5 * (j * (j - 1)) as f64 * self.overlap[here - 2];
                    }
                    self.kinetic[here] = t;
                }
            }
        }
        true
    }

    /// Overlap, kinetic and position factor of one axis, then their
    /// derivatives with respect to the bra centre.
    fn factors(&self, axis: usize, i: usize, j: usize, a: f64, slope: bool) -> [f64; 6] {
        let here = self.at(axis, i, j);
        let mut out = [
            self.overlap[here],
            self.kinetic[here],
            self.position[here],
            0.0,
            0.0,
            0.0,
        ];
        if slope {
            for (k, table) in [&self.overlap, &self.kinetic, &self.position]
                .into_iter()
                .enumerate()
            {
                out[k + 3] = 2.0 * a * table[here + self.width];
                if i > 0 {
                    out[k + 3] -= i as f64 * table[here - self.width];
                }
            }
        }
        out
    }
}

/// The five operator values from the per-axis factors, where `pick` selects
/// for each axis the value (0) or the derivative (3) row.
fn combine(f: &[[f64; 6]; 3], pick: [usize; 3]) -> [f64; OPERATORS] {
    let s = |axis: usize| f[axis][pick[axis]];
    let t = |axis: usize| f[axis][pick[axis] + 1];
    let r = |axis: usize| f[axis][pick[axis] + 2];
    [
        s(0) * s(1) * s(2),
        t(0) * s(1) * s(2) + s(0) * t(1) * s(2) + s(0) * s(1) * t(2),
        r(0) * s(1) * s(2),
        s(0) * r(1) * s(2),
        s(0) * s(1) * r(2),
    ]
}

/// `[S, T, x, y, z]` between two shell lists, with the position measured from
/// `origin`. `KEPT` of the five are built, from the left.
pub(super) fn matrices<const KEPT: usize>(
    left: &[Shell],
    right: &[Shell],
    origin: [f64; 3],
) -> Result<[Matrix; KEPT]> {
    let count = |shells: &[Shell]| shells.last().map_or(0, |s| s.functions().end);
    let (rows, columns) = (count(left), count(right));
    let blocks: Vec<Vec<f64>> = left
        .par_iter()
        .map(|a| {
            let na = a.size();
            let mut block = vec![0.0; KEPT * na * columns];
            let mut tables = Tables::new();
            for b in right {
                let (ca, cb) = (a.tuples.len(), b.tuples.len());
                let mut cartesian = vec![0.0; OPERATORS * ca * cb];
                for (p, &ea) in a.exponents.iter().enumerate() {
                    for (q, &eb) in b.exponents.iter().enumerate() {
                        if !tables.fill((a.l, ea, a.center), (b.l, eb, b.center), origin) {
                            continue;
                        }
                        let weight = a.coefficients[p] * b.coefficients[q];
                        for (i, u) in a.tuples.iter().enumerate() {
                            for (j, v) in b.tuples.iter().enumerate() {
                                let f = std::array::from_fn(|k| {
                                    tables.factors(k, u[k], v[k], ea, false)
                                });
                                let w = weight * a.norms[p][i] * b.norms[q][j];
                                for (op, value) in combine(&f, [0; 3]).into_iter().enumerate() {
                                    cartesian[(op * ca + i) * cb + j] += w * value;
                                }
                            }
                        }
                    }
                }
                for op in 0..KEPT {
                    for i in 0..na {
                        for (j, column) in b.functions().enumerate() {
                            let mut value = 0.0;
                            for x in 0..ca {
                                let ta = a.transform[(x, i)];
                                if ta == 0.0 {
                                    continue;
                                }
                                for y in 0..cb {
                                    value += ta
                                        * b.transform[(y, j)]
                                        * cartesian[(op * ca + x) * cb + y];
                                }
                            }
                            block[(op * na + i) * columns + column] = value;
                        }
                    }
                }
            }
            block
        })
        .collect();
    let mut out: [Matrix; KEPT] = std::array::from_fn(|_| Matrix::zeros(rows, columns));
    for (a, block) in left.iter().zip(&blocks) {
        for (op, matrix) in out.iter_mut().enumerate() {
            for (i, row) in a.functions().enumerate() {
                for column in 0..columns {
                    matrix[(row, column)] = block[(op * a.size() + i) * columns + column];
                }
            }
        }
    }
    if out
        .iter()
        .any(|m| m.data().iter().any(|value| !value.is_finite()))
    {
        return Err(GxtbError::InvalidInput(
            "a diffuse-response integral is not finite".into(),
        ));
    }
    Ok(out)
}

/// What a sweep collects for one shell and one field pair.
#[derive(Clone, Copy, Default)]
pub(super) struct Adjoint {
    /// Derivative with respect to the shell centre.
    pub(super) center: [f64; 3],
    /// Derivative with respect to the basis charge and the coordination
    /// number of the shell's atom, through the contraction coefficients.
    pub(super) drivers: [f64; 2],
}

/// Coefficient responses `[d/dq, d/dCN]` of one shell; empty for a shell of
/// fixed shape.
pub(super) type CoefficientSlopes<'a> = [&'a [f64]; 2];

/// Weights of the five operators for each field pair; `None` marks an operator
/// that the block does not contain.
pub(super) type Weights<'a> = [[Option<&'a Matrix>; OPERATORS]; PAIRS];

fn slope_dot(slopes: &CoefficientSlopes, driver: usize, primitive: usize) -> f64 {
    slopes[driver].get(primitive).copied().unwrap_or(0.0)
}

/// Contract `sum_op sum_ij W_op[i,j] d(op_ij)` for every shell. The matrices
/// need not be symmetric.
pub(super) fn accumulate(
    (left, left_slopes): (&[Shell], &[CoefficientSlopes]),
    (right, right_slopes): (&[Shell], &[CoefficientSlopes]),
    weights: &Weights,
    origin: [f64; 3],
) -> (Vec<[Adjoint; PAIRS]>, Vec<[Adjoint; PAIRS]>) {
    let rows: Vec<([Adjoint; PAIRS], Vec<[Adjoint; PAIRS]>)> = left
        .par_iter()
        .zip(left_slopes)
        .map(|(a, sa)| {
            let mut own = [Adjoint::default(); PAIRS];
            let mut tables = Tables::new();
            let partner = right
                .iter()
                .zip(right_slopes)
                .map(|(b, sb)| {
                    pair_adjoint((a, sa), (b, sb), weights, origin, &mut tables, &mut own)
                })
                .collect();
            (own, partner)
        })
        .collect();
    let mut lhs = Vec::with_capacity(left.len());
    let mut rhs = vec![[Adjoint::default(); PAIRS]; right.len()];
    for (own, partner) in rows {
        lhs.push(own);
        for (total, part) in rhs.iter_mut().zip(partner) {
            for (t, p) in total.iter_mut().zip(part) {
                for k in 0..3 {
                    t.center[k] += p.center[k];
                }
                for k in 0..2 {
                    t.drivers[k] += p.drivers[k];
                }
            }
        }
    }
    (lhs, rhs)
}

fn pair_adjoint(
    (a, sa): (&Shell, &CoefficientSlopes),
    (b, sb): (&Shell, &CoefficientSlopes),
    weights: &Weights,
    origin: [f64; 3],
    tables: &mut Tables,
    own: &mut [Adjoint; PAIRS],
) -> [Adjoint; PAIRS] {
    let mut partner = [Adjoint::default(); PAIRS];
    let (ca, cb) = (a.tuples.len(), b.tuples.len());
    // Weights in the Cartesian components: [pair][operator][i][j].
    let index =
        |pair: usize, op: usize, i: usize, j: usize| ((pair * OPERATORS + op) * ca + i) * cb + j;
    let mut cartesian = vec![0.0; PAIRS * OPERATORS * ca * cb];
    for (pair, operators) in weights.iter().enumerate() {
        for (op, weight) in operators.iter().enumerate() {
            let Some(weight) = weight else { continue };
            for (m, row) in a.functions().enumerate() {
                for (n, column) in b.functions().enumerate() {
                    let w = weight[(row, column)];
                    if w == 0.0 {
                        continue;
                    }
                    for i in 0..ca {
                        let x = w * a.transform[(i, m)];
                        if x == 0.0 {
                            continue;
                        }
                        for j in 0..cb {
                            cartesian[index(pair, op, i, j)] += x * b.transform[(j, n)];
                        }
                    }
                }
            }
        }
    }
    for (p, &ea) in a.exponents.iter().enumerate() {
        for (q, &eb) in b.exponents.iter().enumerate() {
            if !tables.fill((a.l, ea, a.center), (b.l, eb, b.center), origin) {
                continue;
            }
            let (wa, wb) = (a.coefficients[p], b.coefficients[q]);
            for (i, u) in a.tuples.iter().enumerate() {
                for (j, v) in b.tuples.iter().enumerate() {
                    let norm = a.norms[p][i] * b.norms[q][j];
                    let f: [[f64; 6]; 3] =
                        std::array::from_fn(|k| tables.factors(k, u[k], v[k], ea, true));
                    let value = combine(&f, [0; 3]);
                    let slope: [[f64; OPERATORS]; 3] = std::array::from_fn(|axis| {
                        let mut pick = [0; 3];
                        pick[axis] = 3;
                        combine(&f, pick)
                    });
                    for pair in 0..PAIRS {
                        let w: [f64; OPERATORS] =
                            std::array::from_fn(|op| norm * cartesian[index(pair, op, i, j)]);
                        let amount: f64 = (0..OPERATORS).map(|op| w[op] * value[op]).sum();
                        for driver in 0..2 {
                            own[pair].drivers[driver] += slope_dot(sa, driver, p) * wb * amount;
                            partner[pair].drivers[driver] += wa * slope_dot(sb, driver, q) * amount;
                        }
                        let contraction = wa * wb;
                        for axis in 0..3 {
                            let moved: f64 = (0..OPERATORS).map(|op| w[op] * slope[axis][op]).sum();
                            own[pair].center[axis] += contraction * moved;
                            // A common shift changes only the position, by
                            // the overlap along the shifted axis.
                            partner[pair].center[axis] +=
                                contraction * (w[2 + axis] * value[0] - moved);
                        }
                    }
                }
            }
        }
    }
    partner
}

#[cfg(test)]
mod tests {
    use super::*;

    fn shell(l: usize, center: [f64; 3], primitives: &[(f64, f64)]) -> Shell {
        Shell::new(
            &CoulombShell {
                angular_momentum: l,
                center,
                exponents: primitives.iter().map(|p| p.0).collect(),
                coefficients: primitives.iter().map(|p| p.1).collect(),
                ao_offset: 0,
            },
            0,
        )
        .expect("shell")
    }

    #[test]
    fn single_primitives_are_normalised_and_reproduce_closed_forms() {
        for l in 0..=4 {
            let a = [shell(l, [0.3, -0.2, 0.5], &[(0.7, 1.0)])];
            let [s, t] = matrices(&a, &a, [0.0; 3]).expect("integrals");
            for i in 0..2 * l + 1 {
                for j in 0..2 * l + 1 {
                    let unit = if i == j { 1.0 } else { 0.0 };
                    assert!((s[(i, j)] - unit).abs() < 1e-13, "l {l} S {i} {j}");
                    // <T> of a normalised Gaussian of power l is a(2l+3)/2.
                    let kinetic = unit * 0.7 * (2 * l + 3) as f64 / 2.0;
                    assert!((t[(i, j)] - kinetic).abs() < 1e-12, "l {l} T {i} {j}");
                }
            }
        }
        // Two s functions: S = (4ab/p^2)^(3/4) exp(-mu R^2).
        let (a, b, r) = (0.4_f64, 1.1_f64, 1.7_f64);
        let left = [shell(0, [0.0; 3], &[(a, 1.0)])];
        let right = [shell(0, [0.0, 0.0, r], &[(b, 1.0)])];
        let [s, t, x, y, z] = matrices(&left, &right, [0.0, 0.0, -1.0]).expect("integrals");
        let (p, mu) = (a + b, a * b / (a + b));
        let exact = (4.0 * a * b / (p * p)).powf(0.75) * (-mu * r * r).exp();
        assert!((s[(0, 0)] - exact).abs() < 1e-14);
        assert!((t[(0, 0)] - mu * (3.0 - 2.0 * mu * r * r) * exact).abs() < 1e-14);
        assert!((z[(0, 0)] - (b * r / p + 1.0) * exact).abs() < 1e-14);
        assert_eq!((x[(0, 0)], y[(0, 0)]), (0.0, 0.0));
    }

    #[test]
    fn distant_pairs_vanish_without_a_failure() {
        let left = [shell(1, [0.0; 3], &[(1.0, 1.0)])];
        let right = [shell(2, [0.0, 0.0, 40.0], &[(1.0, 1.0)])];
        for m in matrices::<OPERATORS>(&left, &right, [0.0; 3]).expect("integrals") {
            assert_eq!(m.max_abs(), 0.0);
        }
    }

    #[test]
    fn the_accumulated_gradient_matches_displaced_integrals() {
        let centers = [[0.1, -0.3, 0.2], [0.9, 0.4, -0.7]];
        let make = |l: usize, c: [f64; 3], k: f64| {
            shell(l, c, &[(0.35, 0.6 + 0.3 * k), (1.4, 0.5 - 0.2 * k)])
        };
        let slopes = [0.3, -0.2];
        for (la, lb) in [(0, 0), (1, 2), (3, 1), (2, 2)] {
            let weights: Vec<Matrix> = (0..OPERATORS)
                .map(|op| {
                    let mut w = Matrix::zeros(2 * la + 1, 2 * lb + 1);
                    for i in 0..2 * la + 1 {
                        for j in 0..2 * lb + 1 {
                            w[(i, j)] = ((op * 7 + i * 3 + j * 5) as f64).sin();
                        }
                    }
                    w
                })
                .collect();
            let energy = |a: [f64; 3], b: [f64; 3], ka: f64, kb: f64| -> f64 {
                matrices::<OPERATORS>(&[make(la, a, ka)], &[make(lb, b, kb)], [0.2, 0.1, -0.4])
                    .expect("integrals")
                    .iter()
                    .zip(&weights)
                    .map(|(m, w)| {
                        m.data()
                            .iter()
                            .zip(w.data())
                            .map(|(x, y)| x * y)
                            .sum::<f64>()
                    })
                    .sum()
            };
            let mut all: Weights = [[None; OPERATORS]; PAIRS];
            all[4] = std::array::from_fn(|op| Some(&weights[op]));
            let (a, b) = accumulate(
                (&[make(la, centers[0], 0.0)], &[[&slopes, &[]]]),
                (&[make(lb, centers[1], 0.0)], &[[&[], &slopes]]),
                &all,
                [0.2, 0.1, -0.4],
            );
            let h = 1e-4;
            for axis in 0..3 {
                let moved = |s: f64| {
                    let mut c = centers;
                    c[0][axis] += s;
                    energy(c[0], c[1], 0.0, 0.0)
                };
                let numeric = (moved(h) - moved(-h)) / (2.0 * h);
                assert!(
                    (a[0][4].center[axis] - numeric).abs() < 1e-7,
                    "{la} {lb} bra"
                );
                let moved = |s: f64| {
                    let mut c = centers;
                    c[1][axis] += s;
                    energy(c[0], c[1], 0.0, 0.0)
                };
                let numeric = (moved(h) - moved(-h)) / (2.0 * h);
                assert!(
                    (b[0][4].center[axis] - numeric).abs() < 1e-7,
                    "{la} {lb} ket"
                );
            }
            let at = |ka: f64, kb: f64| energy(centers[0], centers[1], ka, kb);
            assert!((a[0][4].drivers[0] - (at(h, 0.0) - at(-h, 0.0)) / (2.0 * h)).abs() < 1e-8);
            assert!((b[0][4].drivers[1] - (at(0.0, h) - at(0.0, -h)) / (2.0 * h)).abs() < 1e-8);
            assert_eq!(a[0][4].drivers[1], 0.0);
            assert_eq!(b[0][4].drivers[0], 0.0);
            assert_eq!(a[0][0].center, [0.0; 3]);
        }
    }
}
