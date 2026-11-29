// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! MACE's product basis: the SYMMETRIC CONTRACTION of an atom's A-features.
//!
//! After the interaction (the "A-basis" of Batatia et al., *MACE*, NeurIPS
//! 2022, Eq. 8) every atom carries, per channel `k`, one equivariant vector
//! `A_k = (A_{k,0}, A_{k,1m}, …, A_{k,lmax m})` over the flat `(l, m)`
//! components. MACE's higher-body-order features are polynomials of degree
//! `ν = 1 … correlation` in that vector (Eq. 10),
//!
//! ```text
//! B^{ν,L}_{η,M}(A_k) = Σ_τ U^{ν,L}_{η,M,τ} · A_{k,a_1} ⋯ A_{k,a_ν},   τ = (a_1 ≤ … ≤ a_ν),
//! ```
//!
//! with `U` the generalized Clebsch–Gordan coefficients: a basis of the
//! O(3)-EQUIVARIANT maps from the symmetric `ν`-th power of the A-space to the
//! degree-`L` irrep of natural parity `(−1)^L`. An atom's message is then
//! `m_{k,LM} = Σ_{ν,η} W_{z,ν,L,η,k} · B^{ν,L}_{η,M}(A_k)` with weights that
//! depend on the atom's ELEMENT and on the channel (Eq. 11). A two-body
//! message passing network (the pre-v0.4.2 model of this crate) is the
//! `ν = 1` truncation of this; `ν = 3` gives four-body features in ONE layer.
//!
//! # How `U` is built
//!
//! Not by chaining Clebsch–Gordan couplings through intermediate degrees:
//! that route needs the ODD-parity couplings (`1 ⊗ 1 → 1`, …) to be complete,
//! and the triple-product ("Gaunt") table of [`super::clebsch`] has only the
//! even ones. Instead `U` is computed as what it is defined to be — the null
//! space of the equivariance constraint
//!
//! ```text
//! p_M(D_A(R) x) = Σ_{M'} D^L_{MM'}(R) p_{M'}(x)   for every rotation R and every x,
//! ```
//!
//! with `p_M(x) = Σ_τ U_{M,τ} x^τ`, `D^l(R)` the representation matrices of
//! the SAME real spherical harmonics the network evaluates (projected with the
//! exact Lebedev rule of [`super::clebsch`], so the two are definitionally
//! consistent), and inversion imposed exactly by keeping only monomials whose
//! degree sum has the parity of `L`. The constraint is linear in `U`; it is
//! sampled at three generic rotations and enough generic `x` to make it
//! square-or-taller, and the null space is read off the Gram matrix. Because
//! `D_A` is block-diagonal in `l`, the problem splits by the MULTISET of
//! degrees `{l_1, …, l_ν}` of a monomial, which keeps every block small.
//!
//! The null space is then put in a CANONICAL basis (reduced row echelon form,
//! then Gram–Schmidt in row order), so the basis — and therefore the meaning
//! of every trained weight — does not depend on how an eigensolver happened
//! to rotate a degenerate eigenspace.
//!
//! # Completeness is gated, not assumed
//!
//! The number of independent `U` for each `(ν, L)` must equal the multiplicity
//! of the natural-parity irrep `L` in `Sym^ν(⊕_l V_l)`, which character theory
//! gives in closed form (`tests::the_basis_is_complete_by_character_theory`).
//! Each basis vector's equivariance is checked at fresh rotations and at the
//! inversion (`tests::every_basis_polynomial_is_equivariant`).

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

use crate::matrix::Matrix;

use super::clebsch::lebedev_sphere;
use super::layers::SplitMix64;
use super::spherical::{MAX_DEGREE, component_count, degree_offset, spherical_harmonics};

/// Highest correlation order `ν` implemented (MACE's default, four-body
/// features per layer).
pub const MAX_CORRELATION: usize = 3;

/// One nonzero generalized Clebsch–Gordan coefficient `U_{η,M,τ}`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ContractionEntry {
    /// Index into [`Contraction::monomials`].
    pub monomial: usize,
    /// Output component `M` (flat index within the degree-`L` block).
    pub m: usize,
    /// Basis index `η` within this `(ν, L)` contraction.
    pub eta: usize,
    /// The coefficient.
    pub value: f64,
}

/// Every `U^{ν,L}` of one `(ν, L)`: the monomials it reads and its entries.
#[derive(Clone, Debug, PartialEq)]
pub struct Contraction {
    /// Correlation order `ν` (the polynomial degree in `A`).
    pub order: usize,
    /// Output degree `L`.
    pub degree: usize,
    /// Monomials `τ = (a_1 ≤ … ≤ a_ν)` over flat A components; entries past
    /// `order` are unused.
    pub monomials: Vec<[usize; MAX_CORRELATION]>,
    /// Nonzero coefficients.
    pub entries: Vec<ContractionEntry>,
    /// Number of independent basis polynomials `N_η`.
    pub basis_count: usize,
    /// Per basis polynomial: the degree multiset of its monomials and its
    /// index within that multiset's canonical basis. The key is independent
    /// of `lmax` and `correlation` (a multiset's basis depends only on the
    /// multiset), which is what lets a model grow into a larger one with the
    /// same polynomials under the same weights ([`super::model::NnModel::grow`]).
    pub eta_keys: Vec<(Vec<usize>, usize)>,
}

/// The whole product basis of one layer shape.
#[derive(Clone, Debug, PartialEq)]
pub struct ProductBasis {
    /// Highest degree of the A-features.
    pub lmax: usize,
    /// Highest output degree `L`.
    pub output_lmax: usize,
    /// Highest correlation order.
    pub correlation: usize,
    /// The nonempty contractions, ordered by `L`, then `ν`.
    pub contractions: Vec<Contraction>,
}

impl ProductBasis {
    /// The product basis for A-features of degrees `0..=lmax`, outputs of
    /// degrees `0..=output_lmax` and correlation orders `1..=correlation`.
    /// Built once per shape and shared (the construction is deterministic).
    pub fn shared(lmax: usize, output_lmax: usize, correlation: usize) -> Arc<ProductBasis> {
        static CACHE: OnceLock<Mutex<HashMap<(usize, usize, usize), Arc<ProductBasis>>>> =
            OnceLock::new();
        let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
        let key = (lmax, output_lmax, correlation);
        if let Some(found) = cache.lock().expect("product-basis cache").get(&key) {
            return Arc::clone(found);
        }
        let built = Arc::new(Self::new(lmax, output_lmax, correlation));
        cache
            .lock()
            .expect("product-basis cache")
            .entry(key)
            .or_insert(built)
            .clone()
    }

    /// Build the basis (see the module docs).
    ///
    /// # Panics
    /// On a shape outside the compiled family (`lmax`, `output_lmax` above
    /// [`MAX_DEGREE`], `correlation` outside `1..=MAX_CORRELATION`); callers
    /// validate the architecture first.
    pub fn new(lmax: usize, output_lmax: usize, correlation: usize) -> Self {
        assert!(lmax <= MAX_DEGREE && output_lmax <= MAX_DEGREE);
        assert!((1..=MAX_CORRELATION).contains(&correlation));
        let wigner = Wigner::new(lmax.max(output_lmax));
        let mut rng = SplitMix64::new(0x4d41_4345); // "MACE"
        let rotations: Vec<Vec<Vec<f64>>> = (0..3)
            .map(|_| wigner.blocks(&random_rotation(&mut rng)))
            .collect();
        let mut contractions = Vec::new();
        for degree in 0..=output_lmax {
            for order in 1..=correlation {
                let mut contraction = Contraction {
                    order,
                    degree,
                    monomials: Vec::new(),
                    entries: Vec::new(),
                    basis_count: 0,
                    eta_keys: Vec::new(),
                };
                for multiset in degree_multisets(lmax, order) {
                    let sum: usize = multiset.iter().sum();
                    // Inversion: a monomial of degrees {l_ξ} is multiplied by
                    // (−1)^Σl, a natural-parity output by (−1)^L.
                    if !(sum + degree).is_multiple_of(2) || !triangle_allows(&multiset, degree) {
                        continue;
                    }
                    let monomials = monomials_of(&multiset);
                    let basis = equivariant_basis(&monomials, order, degree, &rotations, &mut rng);
                    let offset = contraction.monomials.len();
                    let eta_offset = contraction.basis_count;
                    let width = monomials.len();
                    for (eta, vector) in basis.iter().enumerate() {
                        for (unknown, &value) in vector.iter().enumerate() {
                            if value != 0.0 {
                                contraction.entries.push(ContractionEntry {
                                    monomial: offset + unknown % width,
                                    m: unknown / width,
                                    eta: eta_offset + eta,
                                    value,
                                });
                            }
                        }
                    }
                    contraction.basis_count += basis.len();
                    contraction
                        .eta_keys
                        .extend((0..basis.len()).map(|local| (multiset.clone(), local)));
                    contraction.monomials.extend(monomials);
                }
                if contraction.basis_count > 0 {
                    contractions.push(contraction);
                }
            }
        }
        Self {
            lmax,
            output_lmax,
            correlation,
            contractions,
        }
    }

    /// Total basis polynomials over every `(ν, L)` — the per-(element,
    /// channel) weight count of one layer's contraction.
    pub fn basis_count(&self) -> usize {
        self.contractions.iter().map(|c| c.basis_count).sum()
    }
}

/// The flat components of degree `l`.
fn block(l: usize) -> std::ops::Range<usize> {
    degree_offset(l)..degree_offset(l) + 2 * l + 1
}

/// Non-decreasing degree tuples of length `order` over `0..=lmax`.
fn degree_multisets(lmax: usize, order: usize) -> Vec<Vec<usize>> {
    fn extend(current: &mut Vec<usize>, lmax: usize, order: usize, out: &mut Vec<Vec<usize>>) {
        if current.len() == order {
            out.push(current.clone());
            return;
        }
        let start = current.last().copied().unwrap_or(0);
        for l in start..=lmax {
            current.push(l);
            extend(current, lmax, order, out);
            current.pop();
        }
    }
    let mut out = Vec::new();
    extend(&mut Vec::new(), lmax, order, &mut out);
    out
}

/// Whether degree `L` can occur in the product of degrees `multiset` at all
/// (the iterated triangle rule: `L ≤ Σl` and `L ≥ 2·max l − Σl`).
fn triangle_allows(multiset: &[usize], degree: usize) -> bool {
    let sum: usize = multiset.iter().sum();
    let largest = multiset.iter().copied().max().unwrap_or(0);
    degree <= sum && degree + sum >= 2 * largest
}

/// Sorted monomials `a_1 ≤ … ≤ a_ν` whose degrees are `multiset` (which is
/// non-decreasing, so sorted flat indices have non-decreasing degrees).
fn monomials_of(multiset: &[usize]) -> Vec<[usize; MAX_CORRELATION]> {
    fn extend(
        multiset: &[usize],
        current: &mut Vec<usize>,
        out: &mut Vec<[usize; MAX_CORRELATION]>,
    ) {
        let position = current.len();
        if position == multiset.len() {
            let mut tuple = [0usize; MAX_CORRELATION];
            tuple[..position].copy_from_slice(current);
            out.push(tuple);
            return;
        }
        let range = block(multiset[position]);
        let start = if position > 0 && multiset[position] == multiset[position - 1] {
            current[position - 1]
        } else {
            range.start
        };
        for a in start..range.end {
            current.push(a);
            extend(multiset, current, out);
            current.pop();
        }
    }
    let mut out = Vec::new();
    extend(multiset, &mut Vec::new(), &mut out);
    out
}

/// `x^τ` for one monomial.
fn monomial_value(x: &[f64], monomial: &[usize; MAX_CORRELATION], order: usize) -> f64 {
    let mut value = 1.0;
    for &a in &monomial[..order] {
        value *= x[a];
    }
    value
}

/// The canonical orthonormal basis of the equivariant polynomials over
/// `monomials` (one vector per basis polynomial, laid out `[M · n_mono + τ]`).
fn equivariant_basis(
    monomials: &[[usize; MAX_CORRELATION]],
    order: usize,
    degree: usize,
    rotations: &[Vec<Vec<f64>>],
    rng: &mut SplitMix64,
) -> Vec<Vec<f64>> {
    let width = monomials.len();
    let outputs = 2 * degree + 1;
    let unknowns = outputs * width;
    let components = component_count(rotations[0].len() - 1);
    let samples = width + 4;
    // The constraint rows, one per (rotation, sample, M); the Gram matrix is
    // formed by one product rather than row by row.
    let mut constraints = Matrix::zeros(rotations.len() * samples * outputs, unknowns);
    let mut next_row = 0usize;
    let mut row = vec![0.0; unknowns];
    for blocks in rotations {
        let d_out = &blocks[degree];
        for _ in 0..samples {
            let x: Vec<f64> = (0..components).map(|_| rng.next_symmetric()).collect();
            let y = rotate(blocks, &x);
            let mx: Vec<f64> = monomials
                .iter()
                .map(|t| monomial_value(&x, t, order))
                .collect();
            let my: Vec<f64> = monomials
                .iter()
                .map(|t| monomial_value(&y, t, order))
                .collect();
            for m in 0..outputs {
                row.fill(0.0);
                for (tau, value) in my.iter().enumerate() {
                    row[m * width + tau] += value;
                }
                for m_prime in 0..outputs {
                    let d = d_out[m * outputs + m_prime];
                    if d == 0.0 {
                        continue;
                    }
                    for (tau, value) in mx.iter().enumerate() {
                        row[m_prime * width + tau] -= d * value;
                    }
                }
                for (column, value) in row.iter().enumerate() {
                    constraints[(next_row, column)] = *value;
                }
                next_row += 1;
            }
        }
    }
    let gram = constraints
        .transpose()
        .mul(&constraints)
        .expect("conforming constraint matrix");
    let eigen = crate::generalized_symmetric_eigen(&gram, &Matrix::identity(unknowns))
        .expect("the Gram matrix of the equivariance constraint is symmetric");
    let scale = eigen.values.iter().fold(1.0f64, |acc, v| acc.max(v.abs()));
    let null: Vec<Vec<f64>> = eigen
        .values
        .iter()
        .enumerate()
        .filter(|(_, value)| value.abs() <= 1.0e-12 * scale)
        .map(|(column, _)| (0..unknowns).map(|r| eigen.vectors[(r, column)]).collect())
        .collect();
    canonical_basis(null)
}

/// Reduced row echelon form (partial pivoting), then Gram–Schmidt in row
/// order, then entries below `1e-12` set to exactly zero: a basis of the
/// span that does not depend on how the span was handed over.
fn canonical_basis(mut rows: Vec<Vec<f64>>) -> Vec<Vec<f64>> {
    let count = rows.len();
    if count == 0 {
        return rows;
    }
    let columns = rows[0].len();
    let mut pivot = 0usize;
    for column in 0..columns {
        if pivot == count {
            break;
        }
        let (best, magnitude) =
            (pivot..count)
                .map(|r| (r, rows[r][column].abs()))
                .fold(
                    (pivot, -1.0),
                    |acc, item| if item.1 > acc.1 { item } else { acc },
                );
        if magnitude < 1.0e-8 {
            continue;
        }
        rows.swap(pivot, best);
        let lead = rows[pivot][column];
        for value in rows[pivot].iter_mut() {
            *value /= lead;
        }
        for r in 0..count {
            if r == pivot {
                continue;
            }
            let factor = rows[r][column];
            if factor != 0.0 {
                for c in 0..columns {
                    rows[r][c] -= factor * rows[pivot][c];
                }
            }
        }
        pivot += 1;
    }
    let mut basis: Vec<Vec<f64>> = Vec::with_capacity(count);
    for mut vector in rows {
        for previous in &basis {
            let dot: f64 = vector.iter().zip(previous.iter()).map(|(a, b)| a * b).sum();
            for (value, p) in vector.iter_mut().zip(previous.iter()) {
                *value -= dot * p;
            }
        }
        let norm = vector.iter().map(|v| v * v).sum::<f64>().sqrt();
        for value in vector.iter_mut() {
            *value /= norm;
            if value.abs() < 1.0e-12 {
                *value = 0.0;
            }
        }
        basis.push(vector);
    }
    basis
}

/// `D_A x`: the block-diagonal action on the flat components.
fn rotate(blocks: &[Vec<f64>], x: &[f64]) -> Vec<f64> {
    let mut y = vec![0.0; x.len()];
    for (l, d) in blocks.iter().enumerate() {
        let n = 2 * l + 1;
        let offset = degree_offset(l);
        for m in 0..n {
            let mut sum = 0.0;
            for m_prime in 0..n {
                sum += d[m * n + m_prime] * x[offset + m_prime];
            }
            y[offset + m] = sum;
        }
    }
    y
}

/// A rotation drawn from a normalized quaternion of four generic numbers.
pub(crate) fn random_rotation(rng: &mut SplitMix64) -> [[f64; 3]; 3] {
    let mut q = [0.0f64; 4];
    for value in q.iter_mut() {
        *value = rng.next_normal();
    }
    let norm = q.iter().map(|v| v * v).sum::<f64>().sqrt();
    let [w, x, y, z] = q.map(|v| v / norm);
    [
        [
            1.0 - 2.0 * (y * y + z * z),
            2.0 * (x * y - w * z),
            2.0 * (x * z + w * y),
        ],
        [
            2.0 * (x * y + w * z),
            1.0 - 2.0 * (x * x + z * z),
            2.0 * (y * z - w * x),
        ],
        [
            2.0 * (x * z - w * y),
            2.0 * (y * z + w * x),
            1.0 - 2.0 * (x * x + y * y),
        ],
    ]
}

/// The representation matrices of the network's real spherical harmonics:
/// `Y_l(R u) = D^l(R) Y_l(u)`, projected with the exact Lebedev rule.
pub(crate) struct Wigner {
    lmax: usize,
    points: Vec<[f64; 3]>,
    weights: Vec<f64>,
    harmonics: Vec<Vec<f64>>,
    norms: Vec<f64>,
}

impl Wigner {
    pub(crate) fn new(lmax: usize) -> Self {
        let (points, weights) = lebedev_sphere();
        let n = component_count(lmax);
        let harmonics: Vec<Vec<f64>> = points
            .iter()
            .map(|&point| {
                let mut values = vec![0.0; n];
                spherical_harmonics(point, lmax, &mut values);
                values
            })
            .collect();
        let norms = (0..n)
            .map(|a| {
                harmonics
                    .iter()
                    .zip(weights.iter())
                    .map(|(values, w)| w * values[a] * values[a])
                    .sum()
            })
            .collect();
        Self {
            lmax,
            points,
            weights,
            harmonics,
            norms,
        }
    }

    /// `D^l(R)` for `l = 0..=lmax`, each row-major `(2l+1)²`.
    pub(crate) fn blocks(&self, rotation: &[[f64; 3]; 3]) -> Vec<Vec<f64>> {
        let n = component_count(self.lmax);
        let rotated: Vec<Vec<f64>> = self
            .points
            .iter()
            .map(|p| {
                let r = [
                    rotation[0][0] * p[0] + rotation[0][1] * p[1] + rotation[0][2] * p[2],
                    rotation[1][0] * p[0] + rotation[1][1] * p[1] + rotation[1][2] * p[2],
                    rotation[2][0] * p[0] + rotation[2][1] * p[1] + rotation[2][2] * p[2],
                ];
                let mut values = vec![0.0; n];
                spherical_harmonics(r, self.lmax, &mut values);
                values
            })
            .collect();
        (0..=self.lmax)
            .map(|l| {
                let size = 2 * l + 1;
                let offset = degree_offset(l);
                let mut d = vec![0.0; size * size];
                for m in 0..size {
                    for m_prime in 0..size {
                        let mut sum = 0.0;
                        for q in 0..self.points.len() {
                            sum += self.weights[q]
                                * rotated[q][offset + m]
                                * self.harmonics[q][offset + m_prime];
                        }
                        d[m * size + m_prime] = sum / self.norms[offset + m_prime];
                    }
                }
                d
            })
            .collect()
    }
}

/// One monomial of a [`ProductPlan`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlannedMonomial {
    /// Correlation order `ν ≥ 1`.
    pub order: usize,
    /// Plan index of its order-`ν − 1` prefix (its first `ν − 1` factors);
    /// `None` at order 1.
    pub prefix: Option<usize>,
    /// Its last factor (a flat A component).
    pub last: usize,
}

/// The monomials a [`ProductBasis`] actually reads, each evaluated ONCE per
/// atom (design §12 (NN-xTB performance)). A contraction lists every symmetry-allowed monomial
/// of its order, but its coefficients touch only some of them (unified
/// shape, per layer: 1846 listed, of which the 2582 entries read at most
/// 952 distinct ones with their prefixes; the `L = 0`-only last layer reads
/// 94 entries over 411 listed). The plan holds the READ monomials of all
/// contractions — the output degrees `L` share them — plus the prefixes
/// their products need, each order-`ν ≥ 2` monomial formed as its
/// order-`ν − 1` prefix times its last factor. Ordered by order, then
/// lexicographically, so every prefix precedes the monomials built on it.
///
/// Evaluating a monomial as `((a₁ · a₂) · a₃)` is exactly the order the
/// per-contraction evaluation multiplies in (from `1 · a₁`), so a plan value
/// is bit-identical to it; only unread and repeated products are gone. In
/// reverse the plan is a product DAG: `∂/∂prefix += g · last`,
/// `∂/∂last += g · prefix`.
#[derive(Clone, Debug, PartialEq)]
pub struct ProductPlan {
    /// The planned monomials.
    pub monomials: Vec<PlannedMonomial>,
    /// Per contraction, per entry ([`Contraction::entries`]): the plan index
    /// of the monomial it reads.
    pub entry_monomials: Vec<Vec<usize>>,
}

impl ProductPlan {
    /// The plan of `basis`.
    pub fn new(basis: &ProductBasis) -> Self {
        use std::collections::{BTreeMap, BTreeSet};
        let factors = |contraction: &Contraction, entry: &ContractionEntry| -> Vec<usize> {
            contraction.monomials[entry.monomial][..contraction.order].to_vec()
        };
        let mut keys: BTreeSet<(usize, Vec<usize>)> = BTreeSet::new();
        for contraction in &basis.contractions {
            for entry in &contraction.entries {
                let read = factors(contraction, entry);
                for length in 1..=contraction.order {
                    keys.insert((length, read[..length].to_vec()));
                }
            }
        }
        let index: BTreeMap<(usize, Vec<usize>), usize> = keys
            .iter()
            .cloned()
            .enumerate()
            .map(|(i, key)| (key, i))
            .collect();
        let monomials = keys
            .iter()
            .map(|(order, read)| PlannedMonomial {
                order: *order,
                prefix: (*order > 1).then(|| index[&(order - 1, read[..order - 1].to_vec())]),
                last: read[order - 1],
            })
            .collect();
        let entry_monomials = basis
            .contractions
            .iter()
            .map(|contraction| {
                contraction
                    .entries
                    .iter()
                    .map(|entry| index[&(contraction.order, factors(contraction, entry))])
                    .collect()
            })
            .collect();
        Self {
            monomials,
            entry_monomials,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The plan evaluates every monomial an entry reads BIT-identically to
    /// the per-contraction product `((1 · a₁) · a₂) · a₃`, every prefix
    /// preceding its uses; on the unified shapes and a narrow one.
    #[test]
    fn the_product_plan_evaluates_every_read_monomial_bit_identically() {
        for (lmax, output_lmax, correlation) in [(3, 3, 3), (3, 0, 3), (1, 1, 2)] {
            let basis = ProductBasis::new(lmax, output_lmax, correlation);
            let plan = ProductPlan::new(&basis);
            let components = component_count(lmax);
            let mut rng = SplitMix64::new(9011);
            let mixed: Vec<f64> = (0..components).map(|_| rng.next_symmetric()).collect();
            let mut values = vec![0.0; plan.monomials.len()];
            for (index, monomial) in plan.monomials.iter().enumerate() {
                values[index] = match monomial.prefix {
                    None => {
                        assert_eq!(monomial.order, 1);
                        mixed[monomial.last]
                    }
                    Some(prefix) => {
                        assert!(prefix < index, "a prefix follows its use");
                        assert_eq!(plan.monomials[prefix].order + 1, monomial.order);
                        values[prefix] * mixed[monomial.last]
                    }
                };
            }
            assert_eq!(plan.entry_monomials.len(), basis.contractions.len());
            let mut read = 0;
            for (contraction, planned) in basis.contractions.iter().zip(&plan.entry_monomials) {
                assert_eq!(planned.len(), contraction.entries.len());
                for (entry, &index) in contraction.entries.iter().zip(planned) {
                    assert_eq!(plan.monomials[index].order, contraction.order);
                    let monomial = &contraction.monomials[entry.monomial][..contraction.order];
                    let direct = monomial.iter().fold(1.0, |acc, &a| acc * mixed[a]);
                    assert_eq!(values[index].to_bits(), direct.to_bits(), "{monomial:?}");
                    read += 1;
                }
            }
            eprintln!(
                "({lmax}, {output_lmax}, {correlation}): {} planned monomials for {read} entries",
                plan.monomials.len()
            );
        }
    }

    /// The number of natural-parity copies of `V_L` in `Sym^ν(⊕_{l≤lmax} V_l)`
    /// (each `V_l` of parity `(−1)^l`), by the Weyl integration formula over
    /// O(3) = SO(3) × {1, −1}: the symmetric-power character from the power
    /// sums `p_k = χ(g^k)`, projected on `χ_L` with the Haar measure
    /// `(1 − cos θ)/π dθ` of SO(3) class functions.
    fn multiplicity(lmax: usize, order: usize, degree: usize) -> f64 {
        let chi_l = |l: usize, theta: f64| -> f64 {
            let half = 0.5 * theta;
            if half.sin().abs() < 1.0e-12 {
                (2 * l + 1) as f64
            } else {
                ((2 * l + 1) as f64 * half).sin() / half.sin()
            }
        };
        // χ_V(g^k) for g = R(θ) (proper) or −R(θ) (improper).
        let power = |theta: f64, k: usize, improper: bool| -> f64 {
            (0..=lmax)
                .map(|l| {
                    let sign = if improper && !(l * k).is_multiple_of(2) {
                        -1.0
                    } else {
                        1.0
                    };
                    sign * chi_l(l, k as f64 * theta)
                })
                .sum()
        };
        let symmetric = |theta: f64, improper: bool| -> f64 {
            let p1 = power(theta, 1, improper);
            match order {
                1 => p1,
                2 => 0.5 * (p1 * p1 + power(theta, 2, improper)),
                3 => {
                    (p1 * p1 * p1
                        + 3.0 * p1 * power(theta, 2, improper)
                        + 2.0 * power(theta, 3, improper))
                        / 6.0
                }
                _ => unreachable!(),
            }
        };
        let steps = 20_000;
        let h = std::f64::consts::PI / steps as f64;
        let mut proper = 0.0;
        let mut improper = 0.0;
        for step in 0..=steps {
            let theta = step as f64 * h;
            let weight = if step == 0 || step == steps { 0.5 } else { 1.0 };
            let measure = weight * h * (1.0 - theta.cos()) / std::f64::consts::PI;
            proper += measure * symmetric(theta, false) * chi_l(degree, theta);
            improper += measure * symmetric(theta, true) * chi_l(degree, theta);
        }
        let parity = if degree.is_multiple_of(2) { 1.0 } else { -1.0 };
        0.5 * (proper + parity * improper)
    }

    /// Every `(ν, L)` carries exactly as many independent polynomials as the
    /// irrep multiplicity says: the basis is COMPLETE (no coupling is lost to
    /// a construction route) and has no spurious member.
    #[test]
    fn the_basis_is_complete_by_character_theory() {
        for lmax in 0..=3 {
            let basis = ProductBasis::new(lmax, lmax, 3);
            for degree in 0..=lmax {
                for order in 1..=3 {
                    let expected = multiplicity(lmax, order, degree);
                    let rounded = expected.round();
                    assert!(
                        (expected - rounded).abs() < 1.0e-6,
                        "character integral {expected} is not an integer"
                    );
                    let found = basis
                        .contractions
                        .iter()
                        .find(|c| c.order == order && c.degree == degree)
                        .map_or(0, |c| c.basis_count);
                    assert_eq!(
                        found, rounded as usize,
                        "lmax {lmax}, nu {order}, L {degree}: {found} basis polynomials, \
                         character theory says {rounded}"
                    );
                }
            }
        }
    }

    fn evaluate(contraction: &Contraction, x: &[f64]) -> Vec<Vec<f64>> {
        let outputs = 2 * contraction.degree + 1;
        let mut out = vec![vec![0.0; outputs]; contraction.basis_count];
        for entry in &contraction.entries {
            out[entry.eta][entry.m] += entry.value
                * monomial_value(x, &contraction.monomials[entry.monomial], contraction.order);
        }
        out
    }

    /// Each basis polynomial rotates as `D^L` and picks up `(−1)^L` under the
    /// inversion, at rotations the construction never saw.
    #[test]
    fn every_basis_polynomial_is_equivariant() {
        let lmax = 3;
        let basis = ProductBasis::new(lmax, 3, 3);
        let wigner = Wigner::new(lmax);
        let mut rng = SplitMix64::new(99);
        let components = component_count(lmax);
        for _ in 0..3 {
            let blocks = wigner.blocks(&random_rotation(&mut rng));
            let x: Vec<f64> = (0..components).map(|_| rng.next_symmetric()).collect();
            let y = rotate(&blocks, &x);
            let inverted: Vec<f64> = (0..components)
                .map(|a| {
                    let l = (0..=lmax).find(|&l| block(l).contains(&a)).unwrap();
                    if l % 2 == 1 { -x[a] } else { x[a] }
                })
                .collect();
            for contraction in &basis.contractions {
                let n = 2 * contraction.degree + 1;
                let d = &blocks[contraction.degree];
                let at_x = evaluate(contraction, &x);
                let at_y = evaluate(contraction, &y);
                let at_inverted = evaluate(contraction, &inverted);
                let parity = if contraction.degree.is_multiple_of(2) {
                    1.0
                } else {
                    -1.0
                };
                for eta in 0..contraction.basis_count {
                    for m in 0..n {
                        let expected: f64 = (0..n).map(|mp| d[m * n + mp] * at_x[eta][mp]).sum();
                        assert!(
                            (at_y[eta][m] - expected).abs() < 1.0e-10,
                            "nu {} L {} eta {eta} m {m}: {} vs {expected}",
                            contraction.order,
                            contraction.degree,
                            at_y[eta][m]
                        );
                        assert!((at_inverted[eta][m] - parity * at_x[eta][m]).abs() < 1.0e-12);
                    }
                }
            }
        }
    }

    /// The Wigner blocks are orthogonal and reproduce the harmonics.
    #[test]
    fn the_wigner_blocks_represent_the_harmonics() {
        let wigner = Wigner::new(3);
        let mut rng = SplitMix64::new(7);
        let rotation = random_rotation(&mut rng);
        let blocks = wigner.blocks(&rotation);
        let u = [0.3f64, -0.5, 0.81];
        let norm = (u[0] * u[0] + u[1] * u[1] + u[2] * u[2]).sqrt();
        let u = [u[0] / norm, u[1] / norm, u[2] / norm];
        let ru = [
            rotation[0][0] * u[0] + rotation[0][1] * u[1] + rotation[0][2] * u[2],
            rotation[1][0] * u[0] + rotation[1][1] * u[1] + rotation[1][2] * u[2],
            rotation[2][0] * u[0] + rotation[2][1] * u[1] + rotation[2][2] * u[2],
        ];
        let mut y = vec![0.0; 16];
        let mut ry = vec![0.0; 16];
        spherical_harmonics(u, 3, &mut y);
        spherical_harmonics(ru, 3, &mut ry);
        let rotated = rotate(&blocks, &y);
        for a in 0..16 {
            assert!((rotated[a] - ry[a]).abs() < 1.0e-12, "component {a}");
        }
    }

    /// The canonical basis does not depend on the order the null vectors
    /// arrive in or on a rotation within their span.
    #[test]
    fn the_canonical_basis_is_independent_of_the_input_basis() {
        let a = vec![vec![1.0, 2.0, 0.0, 1.0], vec![0.0, 1.0, 1.0, -1.0]];
        let b = vec![
            vec![0.6 * 1.0 + 0.8 * 0.0, 0.6 * 2.0 + 0.8, 0.8, 0.6 - 0.8],
            vec![-0.8 * 1.0 + 0.6 * 0.0, -1.6 + 0.6, 0.6, -0.8 - 0.6],
        ];
        let ca = canonical_basis(a);
        let cb = canonical_basis(b);
        for (x, y) in ca.iter().flatten().zip(cb.iter().flatten()) {
            assert!((x - y).abs() < 1.0e-12);
        }
    }

    /// What the symmetric contraction of the unified shape reads (design §12
    /// NN-xTB performance): per contraction its monomials, entries and distinct `(M, τ)`
    /// pairs; per order the monomials shared ACROSS contractions and the
    /// order-2 prefixes the order-3 monomials need. Prints only.
    #[test]
    #[ignore = "cost statistics of the unified product basis; prints only"]
    fn unified_product_basis_statistics() {
        use std::collections::BTreeSet;
        for output_lmax in [3, 0] {
            let basis = ProductBasis::new(3, output_lmax, 3);
            let mut union: Vec<BTreeSet<Vec<usize>>> = vec![BTreeSet::new(); MAX_CORRELATION + 1];
            let (mut monomial_total, mut entry_total, mut pair_total) = (0, 0, 0);
            for contraction in &basis.contractions {
                let pairs: BTreeSet<(usize, usize)> = contraction
                    .entries
                    .iter()
                    .map(|e| (e.m, e.monomial))
                    .collect();
                for monomial in &contraction.monomials {
                    union[contraction.order].insert(monomial[..contraction.order].to_vec());
                }
                monomial_total += contraction.monomials.len();
                entry_total += contraction.entries.len();
                pair_total += pairs.len();
                eprintln!(
                    "[output_lmax {output_lmax}] L={} nu={}: {} monomials, {} entries, {} distinct (M, tau), {} eta",
                    contraction.degree,
                    contraction.order,
                    contraction.monomials.len(),
                    contraction.entries.len(),
                    pairs.len(),
                    contraction.basis_count
                );
            }
            let prefixes: BTreeSet<Vec<usize>> = union[3].iter().map(|m| m[..2].to_vec()).collect();
            eprintln!(
                "[output_lmax {output_lmax}] totals: {monomial_total} monomials, {entry_total} entries, \
                 {pair_total} pairs; distinct per order 1/2/3: {}/{}/{}; order-2 prefixes of order 3: {} \
                 ({} not themselves order-2 monomials)",
                union[1].len(),
                union[2].len(),
                union[3].len(),
                prefixes.len(),
                prefixes.difference(&union[2]).count()
            );
        }
    }
}
