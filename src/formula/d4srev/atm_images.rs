// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! The periodic three-body dispersion sum, one evaluation per physical
//! triangle.
//!
//! ```text
//!   E_cell = Σ_{triangles, modulo lattice translations} −s9 c9 G_ij G_ik G_jk
//!            · [ 1 + ⅜ (x+y−z)(x−y+z)(−x+y+z) / (xyz) ],
//!   x = r_ij²,  y = r_jk²,  z = r_ik²,   G(r) = (f(r)/r³) = r_eff(r)⁻³
//! ```
//!
//! with `r_eff = r + (a1·c + a2)·½(1 + erf(−a3(r − a4·c)))`. Three facts carry
//! the cost down from the ordered image sum this replaces (kept as the
//! reference of the tests below), which visited every triangle six times and
//! differentiated each visit in nine-component forward arithmetic:
//!
//! * **Every special function belongs to an edge.** `G` and its logarithmic
//!   slope depend on one distance and one element pair, so they are tabulated
//!   once per pair image and a triangle costs multiplications only.
//! * **One representative per triangle.** With atoms ordered `i ≤ j ≤ k` and
//!   the first vertex in the home cell, a triangle with three different atoms
//!   appears once. When two of its vertices are images of the same atom,
//!   [`is_representative`] keeps the ordering in which the later vertex sits
//!   at the lexicographically larger cell; the sum then has weight one.
//! * **The third edge is found by a merge.** The images of a pair are sorted
//!   lexicographically by their integer translation, and subtracting a fixed
//!   translation keeps that order, so walking `T_k` through the `(i, k)` list
//!   walks `T_k − T_j` monotonically through the `(j, k)` list.
//!
//! Gradient and virial follow from `∂E/∂(r²)` per edge; the virial is
//! `Σ_edges 2 ∂E/∂(r²) d⊗d`. The second derivatives ([`atm_image_second`]) use
//! `∂²h/∂d_e∂d_f = 4 h_ef d_e⊗d_f + 2 δ_ef h_e 1`, summed over the images
//! before the coefficient of the atom triple is applied.

use std::cmp::Ordering;

use rayon::prelude::*;

use super::damping_energy::{
    d4_atm_edge_radius, d4_three_body_c9, d4_three_body_c9_second_derivatives,
};
use super::fade::TRIPLE_FADE;
use super::*;
use crate::hessian::SiteChain;
use crate::periodic::LatticeImage;

/// How many partial accumulators the pair loop is striped over. A constant,
/// so the grouping of the floating-point sum does not follow the machine.
const ATM_REDUCTION_STRIPES: usize = 64;

/// One image of an atom pair within the cutoff.
#[derive(Clone, Copy, Debug)]
struct Edge {
    n: [i32; 3],
    /// `r_j + T − r_i`.
    d: [f64; 3],
    r2: f64,
    inverse_r2: f64,
    /// `r_eff⁻³`.
    damping: f64,
    /// `∂ ln(r_eff⁻³) / ∂(r²)`.
    log_slope: f64,
    /// `∂² ln(r_eff⁻³) / ∂(r²)²`.
    log_curvature: f64,
}

/// The direct sums of the triangle loop. The coordination-number chain is left
/// to the caller (`cn_adjoint` contracts with `dCN/dR` or `dCN/dε`).
#[derive(Clone, Debug)]
pub(super) struct AtmImageSum {
    pub energy: f64,
    pub gradient: Vec<[f64; 3]>,
    pub virial: [[f64; 3]; 3],
    pub cn_adjoint: Vec<f64>,
}

impl AtmImageSum {
    fn zeros(nat: usize) -> Self {
        Self {
            energy: 0.0,
            gradient: vec![[0.0; 3]; nat],
            virial: [[0.0; 3]; 3],
            cn_adjoint: vec![0.0; nat],
        }
    }

    fn add(&mut self, other: &Self) {
        self.energy += other.energy;
        for (total, part) in self.gradient.iter_mut().zip(&other.gradient) {
            for axis in 0..3 {
                total[axis] += part[axis];
            }
        }
        for (total, part) in self.virial.iter_mut().zip(&other.virial) {
            for axis in 0..3 {
                total[axis] += part[axis];
            }
        }
        for (total, part) in self.cn_adjoint.iter_mut().zip(&other.cn_adjoint) {
            *total += part;
        }
    }
}

/// Lexicographic order of two integer translations.
fn lattice_order(a: [i32; 3], b: [i32; 3]) -> Ordering {
    a[0].cmp(&b[0])
        .then(a[1].cmp(&b[1]))
        .then(a[2].cmp(&b[2]))
}

/// Whether `n` lies in the positive half of the lattice.
fn is_positive(n: [i32; 3]) -> bool {
    lattice_order(n, [0; 3]) == Ordering::Greater
}

/// Whether the triangle `(i@0, j@n_ij, k@(n_ij + n_jk))`, `i ≤ j ≤ k`, is the
/// one kept among the orderings of its vertices. Vertices that are different
/// atoms are already ordered by their index; equal ones are ordered by cell.
fn is_representative(i: usize, j: usize, k: usize, n_ij: [i32; 3], n_jk: [i32; 3]) -> bool {
    (i != j || is_positive(n_ij)) && (j != k || is_positive(n_jk))
}

fn pair_slot(i: usize, j: usize, nat: usize) -> usize {
    i * nat + j
}

fn edge(n: [i32; 3], d: [f64; 3], r2: f64, radius: f64, params: D4SRevParameters) -> Edge {
    let r = r2.sqrt();
    let r0 = params.base.a1 * radius + params.base.a2;
    let argument = -params.a3 * (r - params.a4 * radius);
    let r_eff = r + r0 * 0.5 * (1.0 + erf(argument));
    let step = r0 * params.a3 * (-argument * argument).exp() / std::f64::consts::PI.sqrt();
    let slope = 1.0 - step;
    let curvature = -2.0 * params.a3 * argument * step;
    let ratio = slope / r_eff;
    if TRIPLE_FADE.acts(r, params) {
        // ln(w/r_eff) and its first two derivatives by r.
        let [w, dw, d2w] = TRIPLE_FADE.derivatives(r);
        let (first, second) = if w > 0.0 { (dw / w, d2w / w) } else { (0.0, 0.0) };
        let radial = first - ratio;
        let bend = second - first * first - curvature / r_eff + ratio * ratio;
        return Edge {
            n,
            d,
            r2,
            inverse_r2: 1.0 / r2,
            damping: (w / r_eff).powi(3),
            log_slope: 1.5 * radial / r,
            log_curvature: 0.75 * (bend - radial / r) / r2,
        };
    }
    Edge {
        n,
        d,
        r2,
        inverse_r2: 1.0 / r2,
        damping: r_eff.powi(-3),
        log_slope: -1.5 * slope / (r_eff * r),
        log_curvature: -0.75 * (curvature / r_eff - ratio * ratio - ratio / r) / r2,
    }
}

/// `[f, ∂ln f, ∂² ln f]` of the damping factor of an edge by `r²`.
#[cfg(test)]
pub(super) fn edge_damping(r2: f64, radius: f64, params: D4SRevParameters) -> [f64; 3] {
    let edge = edge([0; 3], [0.0; 3], r2, radius, params);
    [edge.damping, edge.log_slope, edge.log_curvature]
}

/// Edge tables of the pairs `i ≤ j`, each sorted by integer translation.
fn edge_tables(
    positions: &[[f64; 3]],
    r4r2: &[f64],
    params: D4SRevParameters,
    images: &[LatticeImage],
    cutoff2: f64,
) -> Vec<Vec<Edge>> {
    let nat = positions.len();
    let mut ordered: Vec<LatticeImage> = images.to_vec();
    ordered.sort_unstable_by(|a, b| lattice_order(a.n, b.n));
    let mut tables: Vec<Vec<Edge>> = vec![Vec::new(); nat * nat];
    tables.par_iter_mut().enumerate().for_each(|(slot, table)| {
        let (i, j) = (slot / nat, slot % nat);
        if j < i {
            return;
        }
        let radius = d4_atm_edge_radius(r4r2[i], r4r2[j]);
        for image in &ordered {
            if i == j && image.is_home() {
                continue;
            }
            let t = image.translation;
            let d = [
                positions[j][0] - positions[i][0] + t[0],
                positions[j][1] - positions[i][1] + t[1],
                positions[j][2] - positions[i][2] + t[2],
            ];
            let r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
            if r2 <= 1.0e-28 || r2 > cutoff2 {
                continue;
            }
            table.push(edge(image.n, d, r2, radius, params));
        }
    });
    tables
}

/// One triangle: `h = E/(−s9 c9)` and `[∂h/∂x, ∂h/∂y, ∂h/∂z]` for
/// `x = r_ij²`, `y = r_jk²`, `z = r_ik²`.
#[inline(always)]
fn triangle(ij: &Edge, jk: &Edge, ik: &Edge) -> (f64, [f64; 3]) {
    let (x, y, z) = (ij.r2, jk.r2, ik.r2);
    let (p, q, s) = (x + y - z, x - y + z, -x + y + z);
    let inverse = 0.375 * ij.inverse_r2 * jk.inverse_r2 * ik.inverse_r2;
    let angular = p * q * s * inverse;
    let bracket = 1.0 + angular;
    let damping = ij.damping * jk.damping * ik.damping;
    let (qs, ps, pq) = (q * s, p * s, p * q);
    (
        damping * bracket,
        [
            damping
                * (bracket * ij.log_slope + (qs + ps - pq) * inverse - angular * ij.inverse_r2),
            damping
                * (bracket * jk.log_slope + (qs - ps + pq) * inverse - angular * jk.inverse_r2),
            damping
                * (bracket * ik.log_slope + (ps + pq - qs) * inverse - angular * ik.inverse_r2),
        ],
    )
}

/// Every kept triangle over the edge `ij`: `visit(jk, ik)`, found by walking
/// the two sorted lists together.
#[inline(always)]
fn for_each_partner(
    [i, j, k]: [usize; 3],
    ij: &Edge,
    ik_edges: &[Edge],
    jk_edges: &[Edge],
    mut visit: impl FnMut(&Edge, &Edge),
) {
    let mut partner = 0;
    for ik in ik_edges {
        let wanted = [ik.n[0] - ij.n[0], ik.n[1] - ij.n[1], ik.n[2] - ij.n[2]];
        while partner < jk_edges.len() && lattice_order(jk_edges[partner].n, wanted) == Ordering::Less
        {
            partner += 1;
        }
        let Some(jk) = jk_edges.get(partner) else {
            break;
        };
        if jk.n == wanted && is_representative(i, j, k, ij.n, jk.n) {
            visit(jk, ik);
        }
    }
}

/// The three-body sum over the images of one cell. Inputs are validated by the
/// public entries of [`super::damping_energy`].
pub(super) fn atm_image_sum(
    positions: &[[f64; 3]],
    r4r2: &[f64],
    c6: &[Vec<f64>],
    dc6_dcn: &[Vec<[f64; 2]>],
    params: D4SRevParameters,
    images: &[LatticeImage],
    cutoff: f64,
) -> AtmImageSum {
    let nat = positions.len();
    let tables = edge_tables(positions, r4r2, params, images, cutoff * cutoff);
    let pairs: Vec<(usize, usize)> = (0..nat)
        .flat_map(|i| (i..nat).map(move |j| (i, j)))
        .filter(|&(i, j)| c6[i][j] != 0.0 && !tables[pair_slot(i, j, nat)].is_empty())
        .collect();
    let partials: Vec<AtmImageSum> = (0..ATM_REDUCTION_STRIPES.min(pairs.len()))
        .into_par_iter()
        .map(|stripe| {
            let mut sum = AtmImageSum::zeros(nat);
            for &(i, j) in pairs.iter().skip(stripe).step_by(ATM_REDUCTION_STRIPES) {
                pair_triangles(i, j, &tables, c6, dc6_dcn, params.base.s9, &mut sum);
            }
            sum
        })
        .collect();
    let mut total = AtmImageSum::zeros(nat);
    for partial in &partials {
        total.add(partial);
    }
    total
}

/// Every kept triangle whose two lowest vertices are atoms `i ≤ j`.
fn pair_triangles(
    i: usize,
    j: usize,
    tables: &[Vec<Edge>],
    c6: &[Vec<f64>],
    dc6_dcn: &[Vec<[f64; 2]>],
    s9: f64,
    sum: &mut AtmImageSum,
) {
    let nat = c6.len();
    let ij_edges = &tables[pair_slot(i, j, nat)];
    for k in j..nat {
        if c6[i][k] == 0.0 || c6[j][k] == 0.0 {
            continue;
        }
        let ik_edges = &tables[pair_slot(i, k, nat)];
        let jk_edges = &tables[pair_slot(j, k, nat)];
        if ik_edges.is_empty() || jk_edges.is_empty() {
            continue;
        }
        let c9 = d4_three_body_c9(c6[i][j], c6[i][k], c6[j][k]);
        let scale = -s9 * c9.c9;
        // `h` summed over the images, and `∂E/∂d` per edge direction.
        let mut geometry = 0.0;
        let mut force_ij = [0.0; 3];
        let mut force_jk = [0.0; 3];
        let mut force_ik = [0.0; 3];
        for ij in ij_edges {
            let mut slope_ij = 0.0;
            for_each_partner([i, j, k], ij, ik_edges, jk_edges, |jk, ik| {
                let (h, slope) = triangle(ij, jk, ik);
                geometry += h;
                slope_ij += slope[0];
                let (f_jk, f_ik) = (2.0 * scale * slope[1], 2.0 * scale * slope[2]);
                for a in 0..3 {
                    force_jk[a] += f_jk * jk.d[a];
                    force_ik[a] += f_ik * ik.d[a];
                    for b in 0..3 {
                        sum.virial[a][b] += f_jk * jk.d[a] * jk.d[b] + f_ik * ik.d[a] * ik.d[b];
                    }
                }
            });
            let f_ij = 2.0 * scale * slope_ij;
            for a in 0..3 {
                force_ij[a] += f_ij * ij.d[a];
                for b in 0..3 {
                    sum.virial[a][b] += f_ij * ij.d[a] * ij.d[b];
                }
            }
        }
        sum.energy += scale * geometry;
        for axis in 0..3 {
            sum.gradient[i][axis] -= force_ij[axis] + force_ik[axis];
            sum.gradient[j][axis] += force_ij[axis] - force_jk[axis];
            sum.gradient[k][axis] += force_ik[axis] + force_jk[axis];
        }
        let c9_adjoint = -s9 * geometry;
        sum.cn_adjoint[i] += c9_adjoint
            * (c9.dc9_dc6_ab * dc6_dcn[i][j][0] + c9.dc9_dc6_ac * dc6_dcn[i][k][0]);
        sum.cn_adjoint[j] += c9_adjoint
            * (c9.dc9_dc6_ab * dc6_dcn[i][j][1] + c9.dc9_dc6_bc * dc6_dcn[j][k][0]);
        sum.cn_adjoint[k] += c9_adjoint
            * (c9.dc9_dc6_ac * dc6_dcn[i][k][1] + c9.dc9_dc6_bc * dc6_dcn[j][k][1]);
    }
}

/// A pair coefficient with its derivatives in the coordination numbers of the
/// two atoms, in the order of the pair.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct PairCoefficient {
    pub value: f64,
    pub first: [f64; 2],
    pub second: [[f64; 2]; 2],
}

/// How many partial Hessians the pair loop is striped over: a constant, and
/// small, since each holds `9N²` numbers.
const ATM_HESSIAN_STRIPES: usize = 16;

/// `h` with its first derivatives in `(r_ij², r_jk², r_ik²)` and the second
/// ones, `[xx, yy, zz, xy, xz, yz]`.
#[inline(always)]
fn triangle_second(ij: &Edge, jk: &Edge, ik: &Edge) -> (f64, [f64; 3], [f64; 6]) {
    let (x, y, z) = (ij.r2, jk.r2, ik.r2);
    let (p, q, s) = (x + y - z, x - y + z, -x + y + z);
    let inverse = 0.375 * ij.inverse_r2 * jk.inverse_r2 * ik.inverse_r2;
    let angular = p * q * s * inverse;
    let bracket = 1.0 + angular;
    let damping = ij.damping * jk.damping * ik.damping;
    let (qs, ps, pq) = (q * s, p * s, p * q);
    let over = [ij.inverse_r2, jk.inverse_r2, ik.inverse_r2];
    let slope = [ij.log_slope, jk.log_slope, ik.log_slope];
    let curvature = [ij.log_curvature, jk.log_curvature, ik.log_curvature];
    // The numerator `p q s`, over the product of the squared lengths.
    let first = [qs + ps - pq, qs - ps + pq, ps + pq - qs].map(|v| v * inverse);
    let square = [s - p - q, q - p - s, p - q - s].map(|v| 2.0 * v * inverse);
    let cross = [2.0 * p * inverse, 2.0 * q * inverse, 2.0 * s * inverse];
    let angle: [f64; 3] = std::array::from_fn(|e| first[e] - angular * over[e]);
    let gradient = std::array::from_fn(|e| damping * (bracket * slope[e] + angle[e]));
    let mut second = [0.0; 6];
    for e in 0..3 {
        second[e] = damping
            * (bracket * (slope[e] * slope[e] + curvature[e])
                + 2.0 * slope[e] * angle[e]
                + square[e]
                - 2.0 * over[e] * angle[e]);
    }
    for (slot, (e, f)) in [(0, 1), (0, 2), (1, 2)].into_iter().enumerate() {
        second[3 + slot] = damping
            * (bracket * slope[e] * slope[f] + slope[e] * angle[f] + slope[f] * angle[e]
                + cross[slot]
                - first[e] * over[f]
                - first[f] * over[e]
                + angular * over[e] * over[f]);
    }
    (damping * bracket, gradient, second)
}

/// `factor · left ⊗ right` onto a block.
#[inline(always)]
fn add_outer(block: &mut [[f64; 3]; 3], factor: f64, left: [f64; 3], right: [f64; 3]) {
    for a in 0..3 {
        for b in 0..3 {
            block[a][b] += factor * left[a] * right[b];
        }
    }
}

/// Second derivatives of the three-body energy in the positions and the
/// coordination numbers (the sites), of a cell with its images or of a molecule
/// with the home image alone. `coefficients[i·N + j]`, `i ≤ j`.
pub(crate) fn atm_image_second(
    positions: &[[f64; 3]],
    r4r2: &[f64],
    coefficients: &[PairCoefficient],
    params: D4SRevParameters,
    images: &[LatticeImage],
    cutoff: f64,
) -> SiteChain {
    let nat = positions.len();
    let tables = edge_tables(positions, r4r2, params, images, cutoff * cutoff);
    let pairs: Vec<(usize, usize)> = (0..nat)
        .flat_map(|i| (i..nat).map(move |j| (i, j)))
        .filter(|&(i, j)| {
            let slot = pair_slot(i, j, nat);
            coefficients[slot].value != 0.0 && !tables[slot].is_empty()
        })
        .collect();
    let partials: Vec<SiteChain> = (0..ATM_HESSIAN_STRIPES.min(pairs.len()))
        .into_par_iter()
        .map(|stripe| {
            let mut sum = SiteChain::new(nat, nat);
            for &(i, j) in pairs.iter().skip(stripe).step_by(ATM_HESSIAN_STRIPES) {
                for k in j..nat {
                    triple_second([i, j, k], &tables, coefficients, params.base.s9, &mut sum);
                }
            }
            sum
        })
        .collect();
    let mut total = SiteChain::new(nat, nat);
    for part in &partials {
        total.add(part);
    }
    total
}

/// Every kept triangle on the atoms `i ≤ j ≤ k`.
fn triple_second(
    atoms: [usize; 3],
    tables: &[Vec<Edge>],
    coefficients: &[PairCoefficient],
    s9: f64,
    sum: &mut SiteChain,
) {
    let nat = sum.first.len();
    // Edges in the order `ij, jk, ik`, with the vertices each runs between.
    const ENDS: [(usize, usize); 3] = [(0, 1), (1, 2), (0, 2)];
    let slots = ENDS.map(|(a, b)| pair_slot(atoms[a], atoms[b], nat));
    let pair = slots.map(|slot| coefficients[slot]);
    if pair.iter().any(|pair| pair.value == 0.0) {
        return;
    }
    let mut geometry = 0.0;
    let mut first = [[0.0; 3]; 3];
    let mut square = [[[0.0; 3]; 3]; 3];
    // `ij·jk`, `ij·ik`, `jk·ik`.
    let mut cross = [[[0.0; 3]; 3]; 3];
    for ij in &tables[slots[0]] {
        let (mut slope, mut curvature) = (0.0, 0.0);
        let (mut along_jk, mut along_ik) = ([0.0; 3], [0.0; 3]);
        for_each_partner(atoms, ij, &tables[slots[2]], &tables[slots[1]], |jk, ik| {
            let (h, h1, h2) = triangle_second(ij, jk, ik);
            geometry += h;
            slope += h1[0];
            curvature += h2[0];
            for a in 0..3 {
                first[1][a] += 2.0 * h1[1] * jk.d[a];
                first[2][a] += 2.0 * h1[2] * ik.d[a];
                along_jk[a] += h2[3] * jk.d[a];
                along_ik[a] += h2[4] * ik.d[a];
                square[1][a][a] += 2.0 * h1[1];
                square[2][a][a] += 2.0 * h1[2];
            }
            add_outer(&mut square[1], 4.0 * h2[1], jk.d, jk.d);
            add_outer(&mut square[2], 4.0 * h2[2], ik.d, ik.d);
            add_outer(&mut cross[2], 4.0 * h2[5], jk.d, ik.d);
        });
        for a in 0..3 {
            first[0][a] += 2.0 * slope * ij.d[a];
            square[0][a][a] += 2.0 * slope;
        }
        add_outer(&mut square[0], 4.0 * curvature, ij.d, ij.d);
        add_outer(&mut cross[0], 4.0, ij.d, along_jk);
        add_outer(&mut cross[1], 4.0, ij.d, along_ik);
    }

    // The coefficient in the coordination numbers of the three vertices.
    let c9 = d4_three_body_c9_second_derivatives(pair[0].value, pair[1].value, pair[2].value);
    let mut c9_first = [0.0; 3];
    let mut c9_second = [[0.0; 3]; 3];
    let mut pair_first = [[0.0; 3]; 3];
    for (edge, &(a, b)) in ENDS.iter().enumerate() {
        pair_first[edge][a] = pair[edge].first[0];
        pair_first[edge][b] = pair[edge].first[1];
        for (row, p) in [a, b].into_iter().enumerate() {
            for (column, r) in [a, b].into_iter().enumerate() {
                c9_second[p][r] += c9.gradient[edge] * pair[edge].second[row][column];
            }
        }
    }
    for p in 0..3 {
        for m in 0..3 {
            c9_first[p] += c9.gradient[m] * pair_first[m][p];
            for r in 0..3 {
                for n in 0..3 {
                    c9_second[p][r] += c9.hessian[m][n] * pair_first[m][p] * pair_first[n][r];
                }
            }
        }
    }

    // The energy is `−s9 c9 h`; an edge moves with its ends, `d = r_b − r_a`.
    for p in 0..3 {
        sum.first[atoms[p]] -= s9 * c9_first[p] * geometry;
        for r in 0..3 {
            sum.sites[(atoms[p], atoms[r])] -= s9 * c9_second[p][r] * geometry;
        }
        for (edge, &(a, b)) in ENDS.iter().enumerate() {
            for axis in 0..3 {
                let value = s9 * c9_first[p] * first[edge][axis];
                sum.mixed[(atoms[p], 3 * atoms[b] + axis)] -= value;
                sum.mixed[(atoms[p], 3 * atoms[a] + axis)] += value;
            }
        }
    }
    let scale = -s9 * c9.value;
    let mut scatter = |e: usize, f: usize, block: &[[f64; 3]; 3], transposed: bool| {
        let ends = |edge: usize| [(ENDS[edge].0, -scale), (ENDS[edge].1, scale)];
        for (u, factor) in ends(e) {
            for (v, sign) in [(ENDS[f].0, -1.0), (ENDS[f].1, 1.0)] {
                for a in 0..3 {
                    for b in 0..3 {
                        let value = factor * sign * block[a][b];
                        let (row, column) = (3 * atoms[u] + a, 3 * atoms[v] + b);
                        sum.positions[(row, column)] += value;
                        if transposed {
                            sum.positions[(column, row)] += value;
                        }
                    }
                }
            }
        }
    };
    for (edge, block) in square.iter().enumerate() {
        scatter(edge, edge, block, false);
    }
    for ((e, f), block) in [(0, 1), (0, 2), (1, 2)].into_iter().zip(&cross) {
        scatter(e, f, block, true);
    }
}

#[cfg(test)]
mod tests {
    use super::super::damping_energy::xtb_screened_atm_energy_dual;
    use super::*;
    use crate::periodic::{Lattice, lattice_translations_within};

    /// The ordered sum: every home-anchored ordered triple with weight 1/6,
    /// each differentiated in nine-component forward arithmetic.
    fn ordered_reference(
        positions: &[[f64; 3]],
        r4r2: &[f64],
        c6: &[Vec<f64>],
        dc6_dcn: &[Vec<[f64; 2]>],
        params: D4SRevParameters,
        images: &[LatticeImage],
        cutoff: f64,
    ) -> AtmImageSum {
        let nat = positions.len();
        let mut sum = AtmImageSum::zeros(nat);
        let shifted = |atom: usize, image: &LatticeImage| {
            let mut r = positions[atom];
            for axis in 0..3 {
                r[axis] += image.translation[axis];
            }
            r
        };
        let near = |a: [f64; 3], b: [f64; 3]| {
            let r2: f64 = (0..3).map(|x| (a[x] - b[x]).powi(2)).sum();
            r2 > 1.0e-28 && r2 <= cutoff * cutoff
        };
        for i in 0..nat {
            for j in 0..nat {
                for k in 0..nat {
                    if c6[i][j] == 0.0 || c6[i][k] == 0.0 || c6[j][k] == 0.0 {
                        continue;
                    }
                    let c9 = d4_three_body_c9(c6[i][j], c6[i][k], c6[j][k]);
                    let dc9_dcn = [
                        c9.dc9_dc6_ab * dc6_dcn[i][j][0] + c9.dc9_dc6_ac * dc6_dcn[i][k][0],
                        c9.dc9_dc6_ab * dc6_dcn[i][j][1] + c9.dc9_dc6_bc * dc6_dcn[j][k][0],
                        c9.dc9_dc6_ac * dc6_dcn[i][k][1] + c9.dc9_dc6_bc * dc6_dcn[j][k][1],
                    ];
                    for image_j in images {
                        let rj = shifted(j, image_j);
                        if !near(positions[i], rj) {
                            continue;
                        }
                        for image_k in images {
                            let rk = shifted(k, image_k);
                            if !near(positions[i], rk) || !near(rj, rk) {
                                continue;
                            }
                            let local = xtb_screened_atm_energy_dual(
                                positions[i],
                                rj,
                                rk,
                                c9.c9,
                                d4_atm_edge_radius(r4r2[i], r4r2[j]),
                                d4_atm_edge_radius(r4r2[j], r4r2[k]),
                                d4_atm_edge_radius(r4r2[i], r4r2[k]),
                                params,
                            );
                            sum.energy += local.energy / 6.0;
                            for (vertex, (atom, r)) in
                                [(i, positions[i]), (j, rj), (k, rk)].into_iter().enumerate()
                            {
                                sum.cn_adjoint[atom] += local.c9_adjoint * dc9_dcn[vertex] / 6.0;
                                for a in 0..3 {
                                    let g = local.gradient[vertex][a] / 6.0;
                                    sum.gradient[atom][a] += g;
                                    for b in 0..3 {
                                        sum.virial[a][b] += g * r[b];
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        sum
    }

    /// Unsymmetric positions, radii and coefficients, so that no term is hidden
    /// by an equality between atoms.
    fn coefficients(nat: usize) -> (Vec<f64>, Vec<Vec<f64>>, Vec<Vec<[f64; 2]>>) {
        let r4r2 = (0..nat).map(|i| 2.0 + 0.7 * i as f64).collect();
        let mut c6 = vec![vec![0.0; nat]; nat];
        let mut dc6 = vec![vec![[0.0; 2]; nat]; nat];
        for i in 0..nat {
            for j in i..nat {
                let value = 10.0 + 3.0 * (i + j) as f64 + (i * j) as f64;
                c6[i][j] = value;
                c6[j][i] = value;
                let slopes = [0.3 + 0.1 * i as f64 - 0.05 * j as f64, -0.2 + 0.07 * (i + 2 * j) as f64];
                dc6[i][j] = slopes;
                dc6[j][i] = [slopes[1], slopes[0]];
            }
            // The two slopes of a pair of equal atoms are one number.
            dc6[i][i] = [0.4 + 0.1 * i as f64; 2];
        }
        (r4r2, c6, dc6)
    }

    fn assert_close(what: &str, new: f64, reference: f64, scale: f64) {
        assert!(
            (new - reference).abs() <= 2.0e-13 * scale,
            "{what}: {new:e} against {reference:e} (scale {scale:e})"
        );
    }

    fn compare(positions: &[[f64; 3]], images: &[LatticeImage], cutoff: f64, zero: Option<(usize, usize)>) -> AtmImageSum {
        let nat = positions.len();
        let (r4r2, mut c6, dc6) = coefficients(nat);
        if let Some((a, b)) = zero {
            c6[a][b] = 0.0;
            c6[b][a] = 0.0;
        }
        let params = D4SRevParameters::default();
        let new = atm_image_sum(positions, &r4r2, &c6, &dc6, params, images, cutoff);
        let old = ordered_reference(positions, &r4r2, &c6, &dc6, params, images, cutoff);
        let max = |values: &mut dyn Iterator<Item = f64>| values.fold(1.0e-30_f64, |m, v| m.max(v.abs()));
        assert_close("energy", new.energy, old.energy, old.energy.abs().max(1.0e-30));
        let force_scale = max(&mut old.gradient.iter().flatten().copied()).max(old.energy.abs());
        let virial_scale = max(&mut old.virial.iter().flatten().copied());
        let cn_scale = max(&mut old.cn_adjoint.iter().copied());
        for atom in 0..nat {
            assert_close("CN adjoint", new.cn_adjoint[atom], old.cn_adjoint[atom], cn_scale);
            for axis in 0..3 {
                assert_close("gradient", new.gradient[atom][axis], old.gradient[atom][axis], force_scale);
            }
        }
        for a in 0..3 {
            for b in 0..3 {
                assert_close("virial", new.virial[a][b], old.virial[a][b], 10.0 * virial_scale);
            }
        }
        new
    }

    #[test]
    fn each_vertex_coincidence_pattern_matches_the_ordered_sum() {
        // One atom: only i = j = k. Two atoms add i = j < k and i < j = k;
        // three atoms add i < j < k. Skew cells, every periodicity.
        let atoms = [[0.1, -0.2, 0.3], [2.9, 1.7, 2.2], [1.1, 4.6, 3.4]];
        for (vectors, cutoff) in [
            ([[5.1, 0.3, -0.4], [1.2, 5.7, 0.2], [-0.6, 0.9, 6.3]], 13.0),
            ([[4.0, 0.0, 0.0], [2.1, 6.2, 0.0], [0.3, 0.2, 6.4]], 13.0),
        ] {
            for mask in [[true; 3], [true, true, false], [false, true, true], [true, false, false], [false, false, true]] {
                let lattice = Lattice::with_periodicity(vectors, crate::periodic::Periodicity::new(mask).unwrap()).unwrap();
                for nat in 1..=3 {
                    let images = lattice_translations_within(&lattice, cutoff, 6.0).unwrap();
                    let sum = compare(&atoms[..nat], &images, cutoff, None);
                    assert!(sum.energy != 0.0, "no triangle for {nat} atoms, {mask:?}");
                }
            }
        }
    }

    #[test]
    fn each_zero_coefficient_removes_exactly_its_triangles() {
        let atoms = [[0.1, -0.2, 0.3], [2.9, 1.7, 2.2], [1.1, 4.6, 3.4]];
        let lattice = Lattice::new([[5.1, 0.3, -0.4], [1.2, 5.7, 0.2], [-0.6, 0.9, 6.3]]).unwrap();
        let images = lattice_translations_within(&lattice, 9.0, 12.0).unwrap();
        let full = compare(&atoms, &images, 9.0, None).energy;
        for a in 0..3 {
            for b in a..3 {
                let part = compare(&atoms, &images, 9.0, Some((a, b))).energy;
                assert!((part - full).abs() > 1.0e-6 * full.abs(), "pair {a},{b} carries nothing");
            }
        }
    }

    #[test]
    fn atoms_outside_the_home_cell_give_the_same_sum() {
        let atoms = [[0.1, -0.2, 0.3], [2.9, 1.7, 2.2]];
        let vectors = [[5.1, 0.3, -0.4], [1.2, 5.7, 0.2], [-0.6, 0.9, 6.3]];
        let lattice = Lattice::new(vectors).unwrap();
        let (r4r2, c6, dc6) = coefficients(2);
        let run = |positions: &[[f64; 3]]| {
            let images = lattice_translations_within(&lattice, 9.0, 40.0).unwrap();
            atm_image_sum(positions, &r4r2, &c6, &dc6, D4SRevParameters::default(), &images, 9.0)
        };
        let home = run(&atoms);
        for shift in [[2, -1, 0], [-1, 0, 3], [0, 2, -2]] {
            let mut moved = atoms;
            for axis in 0..3 {
                for row in 0..3 {
                    moved[1][axis] += f64::from(shift[row]) * vectors[row][axis];
                }
            }
            let other = run(&moved);
            assert_close("energy", other.energy, home.energy, 5.0 * home.energy.abs());
        }
    }

    #[test]
    fn every_labelled_triangle_has_one_representative() {
        // Three different points (atom, cell) up to translation: among the
        // orderings with non-decreasing atoms, exactly one is kept.
        let cells = [-1, 0, 1];
        let mut points = Vec::new();
        for atom in 0..3usize {
            for a in cells {
                for b in cells {
                    points.push((atom, [a, b, 0]));
                }
            }
        }
        let minus = |a: [i32; 3], b: [i32; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
        for a in 0..points.len() {
            for b in a + 1..points.len() {
                for c in b + 1..points.len() {
                    let corner = [points[a], points[b], points[c]];
                    let kept = [[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]]
                        .into_iter()
                        .filter(|order| {
                            let [p, q, r] = order.map(|v| corner[v]);
                            p.0 <= q.0
                                && q.0 <= r.0
                                && is_representative(p.0, q.0, r.0, minus(q.1, p.1), minus(r.1, q.1))
                        })
                        .count();
                    assert_eq!(kept, 1, "{corner:?}");
                }
            }
        }
    }
}
