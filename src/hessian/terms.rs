// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Per-term energy-Hessian assembly (Phase 6): the reusable chain-rule
//! contraction that turns geometry-dependent descriptor derivatives into a
//! Cartesian Hessian block.
//!
//! Every non-overlap g-xTB energy term is a function of a handful of
//! geometry-dependent descriptors — the internuclear distance `r` (pair-local
//! derivatives), the Mulliken charges `q` (dense, via the overlap Hessian) and
//! the coordination numbers `CN` (short-ranged). Given the term's derivatives
//! with respect to those descriptors (`∂E/∂v`, `∂²E/∂v²`) and each descriptor's
//! geometry derivatives (`dv/dR`, `d²v/dR²`), the Cartesian Hessian is the
//! standard multivariate chain rule below. This module is that assembler; the
//! per-term wrappers supply the descriptor derivatives (`r` via
//! [`crate::hessian::analytic::pair_hessian_block`], `q` via the frozen-density
//! Mulliken second derivatives, `CN` via the coordination-number Hessian).

use crate::error::{GxtbError, Result};
use crate::matrix::Matrix;

/// Chain-rule Hessian of a scalar `E(v_1(R), …, v_n(R))` accumulated into
/// `hessian` (`3N x 3N`):
/// `H_ab += Σ_k g_k · (d²v_k/dR_a dR_b) + Σ_{k,l} h_kl · (dv_k/dR_a)(dv_l/dR_b)`,
/// with `g = ∂E/∂v` (length `n`), `h = ∂²E/∂v²` (`n×n`, symmetric), and each
/// descriptor's geometry derivatives `variable_first[k]` (length `3N`) and
/// `variable_second[k]` (`3N×3N`).
///
/// Applied per pair with a small `n` (e.g. repulsion/D4:
/// `v = (r, q_i, q_j, CN_i, CN_j)`) and accumulated, this assembles the full
/// frozen-density term Hessian — the `g·d²v` diagonal-in-variable part and the
/// `h·dv⊗dv` cross part (including the `r–q`, `r–CN`, `q–CN` mixed blocks that a
/// naive sum of single-variable responses would drop).
///
/// Streaming note: for large systems the `variable_second` matrices are the
/// memory hot spot. The frozen-density assembler does not materialize the
/// charge ones: its terms route the `g·d²q` part through `SiteCurvature` and
/// resolve every term's charge coefficients with one overlap-Hessian
/// contraction (`crate::hessian::overlap::ChargeCurvature`).
pub fn add_scalar_chain_rule_hessian(
    hessian: &mut Matrix,
    value_gradient: &[f64],
    value_hessian: &Matrix,
    variable_first: &[Vec<f64>],
    variable_second: &[Matrix],
) -> Result<()> {
    let n = value_gradient.len();
    let ndof = hessian.nrows();
    if hessian.ncols() != ndof {
        return Err(GxtbError::DimensionMismatch {
            context: "chain-rule Hessian matrix".to_string(),
            expected: format!("{ndof}x{ndof}"),
            actual: format!("{}x{}", hessian.nrows(), hessian.ncols()),
        });
    }
    if value_hessian.nrows() != n || value_hessian.ncols() != n {
        return Err(GxtbError::DimensionMismatch {
            context: "chain-rule value Hessian".to_string(),
            expected: format!("{n}x{n}"),
            actual: format!("{}x{}", value_hessian.nrows(), value_hessian.ncols()),
        });
    }
    if variable_first.len() != n || variable_second.len() != n {
        return Err(GxtbError::DimensionMismatch {
            context: "chain-rule variable derivative count".to_string(),
            expected: format!("{n} variables"),
            actual: format!(
                "{} first / {} second",
                variable_first.len(),
                variable_second.len()
            ),
        });
    }

    // Σ_k g_k · d²v_k/dR_a dR_b.
    for (k, second) in variable_second.iter().enumerate() {
        add_chain_rule_second(hessian, value_gradient[k], second, k)?;
    }
    // Σ_{k,l} h_kl · (dv_k/dR_a)(dv_l/dR_b).
    add_chain_rule_first_parts(hessian, value_hessian, variable_first)
}

/// One descriptor's `g · d²v/dR_a dR_b` term of [`add_scalar_chain_rule_hessian`]
/// (nothing for `g == 0`); `variable` labels the error.
pub(crate) fn add_chain_rule_second(
    hessian: &mut Matrix,
    g: f64,
    second: &Matrix,
    variable: usize,
) -> Result<()> {
    let ndof = hessian.nrows();
    if second.nrows() != ndof || second.ncols() != ndof {
        return Err(GxtbError::DimensionMismatch {
            context: format!("chain-rule variable {variable} second derivative"),
            expected: format!("{ndof}x{ndof}"),
            actual: format!("{}x{}", second.nrows(), second.ncols()),
        });
    }
    if g == 0.0 {
        return Ok(());
    }
    for a in 0..ndof {
        for b in 0..ndof {
            hessian[(a, b)] += g * second[(a, b)];
        }
    }
    Ok(())
}

/// The `Σ_{k,l} h_kl · (dv_k/dR_a)(dv_l/dR_b)` part of
/// [`add_scalar_chain_rule_hessian`].
pub(crate) fn add_chain_rule_first_parts<F: AsRef<[f64]>>(
    hessian: &mut Matrix,
    value_hessian: &Matrix,
    variable_first: &[F],
) -> Result<()> {
    let ndof = hessian.nrows();
    for (k, fk) in variable_first.iter().enumerate() {
        let fk = fk.as_ref();
        if fk.len() != ndof {
            return Err(GxtbError::DimensionMismatch {
                context: format!("chain-rule variable {k} first derivative"),
                expected: format!("{ndof} coordinates"),
                actual: format!("{} coordinates", fk.len()),
            });
        }
        for (l, fl) in variable_first.iter().enumerate() {
            let fl = fl.as_ref();
            let h = value_hessian[(k, l)];
            if h == 0.0 {
                continue;
            }
            for a in 0..ndof {
                let ha = h * fk[a];
                if ha == 0.0 {
                    continue;
                }
                for b in 0..ndof {
                    hessian[(a, b)] += ha * fl[b];
                }
            }
        }
    }
    Ok(())
}

/// Where a chain rule puts the `Σ_site v_site · ∂²x_site/∂R_a∂R_b` piece of a
/// per-site descriptor family `x` — the frozen-density Mulliken charges (shell
/// or atomic) and shell magnetizations, whose second derivatives are
/// overlap-Hessian contractions.
pub(crate) enum SiteCurvature<'a> {
    /// The per-site second derivatives, materialized (`3N×3N` each): the
    /// piece is added to the Hessian in place.
    Dense(&'a [Matrix]),
    /// Only the coefficients `v_site` accumulate here; the caller resolves
    /// the sum afterwards, for every term at once
    /// ([`crate::hessian::overlap::ChargeCurvature`]: one overlap-Hessian
    /// contraction instead of one per site).
    Deferred(&'a mut [f64]),
}

impl SiteCurvature<'_> {
    /// Number of sites.
    pub(crate) fn sites(&self) -> usize {
        match self {
            Self::Dense(second) => second.len(),
            Self::Deferred(coefficients) => coefficients.len(),
        }
    }

    /// `hessian += coefficient · ∂²x_site/∂R²` (dense; nothing for a zero
    /// coefficient) or `v_site += coefficient` (deferred).
    pub(crate) fn add(
        &mut self,
        hessian: &mut Matrix,
        site: usize,
        coefficient: f64,
    ) -> Result<()> {
        match self {
            Self::Dense(second) => add_chain_rule_second(hessian, coefficient, &second[site], site),
            Self::Deferred(coefficients) => {
                coefficients[site] += coefficient;
                Ok(())
            }
        }
    }
}

/// The second derivatives of an energy `E(R, x)` in positions and per-site
/// descriptors `x(R)`, collected first and carried through `∂x/∂R` once:
///
/// ```text
///   ∂²E = E_RR + CᵀX + XᵀC + CᵀKC + Σ_s E_x,s ∂²x_s,
///   C = ∂x/∂R,   X = E_xR,   K = E_xx.
/// ```
///
/// Adding a pair costs a few blocks whatever the number of atoms.
#[derive(Clone, Debug)]
pub(crate) struct SiteChain {
    /// `E_RR`, `3N × 3N`.
    pub positions: Matrix,
    /// `X`, sites × `3N`.
    pub mixed: Matrix,
    /// `K`, sites × sites.
    pub sites: Matrix,
    /// `E_x`.
    pub first: Vec<f64>,
}

impl SiteChain {
    pub(crate) fn new(atoms: usize, sites: usize) -> Self {
        Self {
            positions: Matrix::zeros(3 * atoms, 3 * atoms),
            mixed: Matrix::zeros(sites, 3 * atoms),
            sites: Matrix::zeros(sites, sites),
            first: vec![0.0; sites],
        }
    }

    pub(crate) fn add(&mut self, other: &Self) {
        for (total, part) in [
            (&mut self.positions, &other.positions),
            (&mut self.mixed, &other.mixed),
            (&mut self.sites, &other.sites),
        ] {
            for (total, part) in total.data_mut().iter_mut().zip(part.data()) {
                *total += part;
            }
        }
        for (total, part) in self.first.iter_mut().zip(&other.first) {
            *total += part;
        }
    }

    /// One pair (or one image of it) with the vector `r_i − r_j`: `gradient`
    /// and `second` in `(r, q_i, q_j, CN_i, CN_j)`, scaled by `weight`. The
    /// charges are the sites `0..N`, the coordination numbers `N..2N`. A pair
    /// of images of one atom has no derivative in the distance.
    pub(crate) fn add_pair(
        &mut self,
        [i, j]: [usize; 2],
        vector: [f64; 3],
        weight: f64,
        gradient: &[f64; 5],
        second: &[[f64; 5]; 5],
    ) {
        let atoms = self.first.len() / 2;
        let sites = [i, j, atoms + i, atoms + j];
        for (k, &site) in sites.iter().enumerate() {
            self.first[site] += weight * gradient[k + 1];
            for (l, &other) in sites.iter().enumerate() {
                self.sites[(site, other)] += weight * second[k + 1][l + 1];
            }
        }
        if i == j {
            return;
        }
        let block = super::analytic::pair_hessian_block(
            vector,
            weight * gradient[0],
            weight * second[0][0],
        );
        super::analytic::add_pair_hessian(&mut self.positions, i, j, block);
        let inverse = weight / vector.iter().map(|x| x * x).sum::<f64>().sqrt();
        for (k, &site) in sites.iter().enumerate() {
            for axis in 0..3 {
                let value = second[0][k + 1] * vector[axis] * inverse;
                self.mixed[(site, 3 * i + axis)] += value;
                self.mixed[(site, 3 * j + axis)] -= value;
            }
        }
    }

    /// Everything but `Σ_s E_x,s ∂²x_s`, with `slopes[s] = ∂x_s/∂R`, and `E_x`.
    pub(crate) fn finish<F: AsRef<[f64]>>(self, slopes: &[F]) -> Result<(Matrix, Vec<f64>)> {
        let coordinates = self.positions.nrows();
        let mut data = Vec::with_capacity(slopes.len() * coordinates);
        for row in slopes {
            data.extend_from_slice(row.as_ref());
        }
        let slopes = Matrix::from_vec(self.first.len(), coordinates, data)?;
        let mut half = self.sites.mul(&slopes)?;
        for (value, mixed) in half.data_mut().iter_mut().zip(self.mixed.data()) {
            *value = 0.5 * *value + mixed;
        }
        let chain = slopes.transpose_mul(&half)?;
        let mut hessian = self.positions;
        for row in 0..coordinates {
            for column in 0..coordinates {
                hessian[(row, column)] += chain[(row, column)] + chain[(column, row)];
            }
        }
        Ok((hessian, self.first))
    }

    /// The whole Hessian of a sum of pairs ([`Self::add_pair`]).
    pub(crate) fn finish_pairs(
        self,
        dq_dr: &[Vec<f64>],
        charge: &mut SiteCurvature<'_>,
        dcn_dr: &[Vec<f64>],
        d2cn_dr: &[Matrix],
    ) -> Result<Matrix> {
        let slopes: Vec<&[f64]> = dq_dr.iter().chain(dcn_dr).map(Vec::as_slice).collect();
        let (mut hessian, first) = self.finish(&slopes)?;
        let (charges, coordination) = first.split_at(dq_dr.len());
        for (site, &value) in charges.iter().enumerate() {
            charge.add(&mut hessian, site, value)?;
        }
        for (site, &value) in coordination.iter().enumerate() {
            add_chain_rule_second(&mut hessian, value, &d2cn_dr[site], site)?;
        }
        Ok(hessian)
    }
}

#[cfg(test)]
mod tests {
    use super::{SiteChain, SiteCurvature, add_scalar_chain_rule_hessian};
    use crate::matrix::Matrix;

    /// The collected chain rule against the pair-by-pair one: two images of
    /// one pair, both orders of the atoms, a pair of images of one atom, and
    /// numbers without symmetry between the channels; the curvature of the
    /// charges added and deferred.
    #[test]
    fn collected_pairs_match_the_pair_by_pair_chain_rule() {
        let number = |k: usize| ((k * k + 7 * k + 3) % 101) as f64 / 50.0 - 1.0;
        let positions = [[0.1, 0.2, -0.3], [1.9, -0.4, 0.8], [0.5, 2.2, 1.1]];
        let row = |seed: usize| -> Vec<f64> { (0..9).map(|k| number(seed + k)).collect() };
        let symmetric = |seed: usize| {
            let mut m = Matrix::from_vec(9, 9, (0..81).map(|k| number(seed + k)).collect()).unwrap();
            m.symmetrize();
            m
        };
        let dq: Vec<_> = (0..3).map(|a| row(11 * a)).collect();
        let dcn: Vec<_> = (0..3).map(|a| row(200 + 13 * a)).collect();
        let d2q: Vec<_> = (0..3).map(|a| symmetric(300 + 90 * a)).collect();
        let d2cn: Vec<_> = (0..3).map(|a| symmetric(700 + 90 * a)).collect();
        let mut chain = SiteChain::new(3, 6);
        let mut expected = Matrix::zeros(9, 9);
        for (n, (i, j, t, weight)) in [
            (0, 1, [0.0; 3], 1.0),
            (0, 1, [3.0, -1.0, 0.5], 1.0),
            (2, 1, [0.0, 4.0, 0.0], 1.0),
            (1, 1, [3.0, -1.0, 0.5], 0.5),
        ]
        .into_iter()
        .enumerate()
        {
            let gradient: [f64; 5] = std::array::from_fn(|k| number(1000 + 40 * n + k));
            let second: [[f64; 5]; 5] =
                std::array::from_fn(|k| std::array::from_fn(|l| number(2000 + 90 * n + k * l + k + l)));
            let vector = std::array::from_fn(|a| positions[i][a] - positions[j][a] + t[a]);
            chain.add_pair([i, j], vector, weight, &gradient, &second);
            crate::hessian::frozen::accumulate_pair_rqcn_hessian_image(
                &mut expected,
                &positions,
                i,
                j,
                t,
                gradient.map(|v| weight * v),
                second.map(|row| row.map(|v| weight * v)),
                &dq,
                &d2q,
                &dcn,
                &d2cn,
            )
            .unwrap();
        }
        let close = |new: &Matrix, what: &str| {
            for (new, old) in new.data().iter().zip(expected.data()) {
                assert!((new - old).abs() < 1.0e-12, "{what}: {new} against {old}");
            }
        };
        let dense = chain
            .clone()
            .finish_pairs(&dq, &mut SiteCurvature::Dense(&d2q), &dcn, &d2cn)
            .unwrap();
        close(&dense, "added");
        let mut coefficients = vec![0.0; 3];
        let mut deferred = chain
            .finish_pairs(&dq, &mut SiteCurvature::Deferred(&mut coefficients), &dcn, &d2cn)
            .unwrap();
        for (second, factor) in d2q.iter().zip(&coefficients) {
            for (total, value) in deferred.data_mut().iter_mut().zip(second.data()) {
                *total += factor * value;
            }
        }
        close(&deferred, "deferred");
    }

    #[test]
    fn scalar_chain_rule_hessian_matches_finite_difference() {
        // E = α v0² + β v0 v1 + γ v1³ with v0,v1 QUADRATIC in R (non-trivial
        // d²v/dR²). Assemble the analytic Hessian from the exact per-variable
        // first/second derivatives and compare to a 4-corner FD of E(v(R)). This
        // exercises both the g·d²v part and the h·dv⊗dv cross part (incl. the
        // off-diagonal v0–v1 kernel).
        let ndof = 3usize;
        let (alpha, beta, gamma) = (0.7f64, -0.4, 0.25);
        // v_k(R) = a_k + Σ p_k[c] R_c + ½ Σ Q_k[c][c'] R_c R_c'.
        let a = [0.5f64, -0.3];
        let p = [[0.3f64, -0.1, 0.2], [0.05, 0.25, -0.15]];
        let q_mats = [
            [
                [0.2f64, 0.05, -0.03],
                [0.05, -0.1, 0.02],
                [-0.03, 0.02, 0.15],
            ],
            [
                [-0.05f64, 0.01, 0.0],
                [0.01, 0.08, -0.04],
                [0.0, -0.04, 0.03],
            ],
        ];

        let v_at = |r: [f64; 3]| -> [f64; 2] {
            let mut v = a;
            for (k, vk) in v.iter_mut().enumerate() {
                for c in 0..ndof {
                    *vk += p[k][c] * r[c];
                    for cp in 0..ndof {
                        *vk += 0.5 * q_mats[k][c][cp] * r[c] * r[cp];
                    }
                }
            }
            v
        };
        let energy = |r: [f64; 3]| -> f64 {
            let v = v_at(r);
            alpha * v[0] * v[0] + beta * v[0] * v[1] + gamma * v[1] * v[1] * v[1]
        };

        // At R=0: v = a; g = ∂E/∂v; h = ∂²E/∂v².
        let (v0, v1) = (a[0], a[1]);
        let grad = vec![
            2.0 * alpha * v0 + beta * v1,
            beta * v0 + 3.0 * gamma * v1 * v1,
        ];
        let hess = Matrix::from_vec(2, 2, vec![2.0 * alpha, beta, beta, 6.0 * gamma * v1]).unwrap();
        let first: Vec<Vec<f64>> = (0..2).map(|k| p[k].to_vec()).collect();
        let second: Vec<Matrix> = (0..2)
            .map(|k| {
                Matrix::from_vec(
                    3,
                    3,
                    q_mats[k]
                        .iter()
                        .flat_map(|row| row.iter().copied())
                        .collect(),
                )
                .unwrap()
            })
            .collect();

        let mut hessian = Matrix::zeros(ndof, ndof);
        add_scalar_chain_rule_hessian(&mut hessian, &grad, &hess, &first, &second).unwrap();

        let h = 1.0e-4;
        for a_idx in 0..ndof {
            for b_idx in 0..ndof {
                let corner = |sa: f64, sb: f64| {
                    let mut r = [0.0; 3];
                    r[a_idx] += sa * h;
                    r[b_idx] += sb * h;
                    energy(r)
                };
                let fd = (corner(1.0, 1.0) - corner(1.0, -1.0) - corner(-1.0, 1.0)
                    + corner(-1.0, -1.0))
                    / (4.0 * h * h);
                assert!(
                    (hessian[(a_idx, b_idx)] - fd).abs() < 1.0e-6,
                    "chain-rule H[{a_idx}][{b_idx}] = {} vs fd {fd}",
                    hessian[(a_idx, b_idx)]
                );
            }
        }
    }
}
