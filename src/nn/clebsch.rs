// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Clebsch–Gordan coefficients for REAL spherical harmonics.
//!
//! The equivariant tensor product combines a degree-`l1` feature with a
//! degree-`l2` feature into a degree-`l3` one:
//!
//! ```text
//! (a ⊗ b)_{l3 m3} = Σ_{m1 m2} C^{l3 m3}_{l1 m1, l2 m2} · a_{l1 m1} · b_{l2 m2}
//! ```
//!
//! This is the operation that makes the network expressive without breaking
//! equivariance: any `l3` obtained this way transforms correctly under rotation,
//! because the coefficients are exactly the ones that intertwine the Wigner
//! representations.
//!
//! # Generated, not transcribed
//!
//! The coefficients are computed at startup by numerically integrating triple
//! products of the SAME [`super::spherical`] functions the network evaluates:
//!
//! ```text
//! C^{l3 m3}_{l1 m1, l2 m2} = ∫ Y_{l1 m1} Y_{l2 m2} Y_{l3 m3} dΩ
//! ```
//!
//! Two reasons, and the second is the important one.
//!
//! A transcribed table for `lmax = 3` is several hundred numbers with sign and
//! ordering conventions that differ between references, and a single wrong entry
//! produces a network that trains — to something not quite equivariant, in a way
//! no loss curve shows.
//!
//! More importantly: generating them from the harmonics used here makes the two
//! *definitionally* consistent. If someone changes a normalization constant or a
//! polynomial sign in `spherical.rs`, the coefficients follow. A transcribed
//! table would silently stop matching, and the symptom would be a slow
//! equivariance drift rather than an error.
//!
//! The integration is a Lebedev rule of order 41, which is EXACT for spherical
//! polynomials up to degree 41 — far above the degree 9 that `lmax = 3` triple
//! products reach. So "numerical" here means the quadrature is exact and only
//! floating-point round-off separates the result from the analytic value; the
//! orthonormality gate below measures that round-off at ~1e-15.

use super::spherical::{MAX_DEGREE, component_count, degree_offset, spherical_harmonics};

/// One non-zero coefficient.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CgEntry {
    /// Flat index into the `l1` block (`0 .. 2·l1+1`).
    pub m1: usize,
    /// Flat index into the `l2` block.
    pub m2: usize,
    /// Flat index into the `l3` block.
    pub m3: usize,
    /// The Gaunt coefficient `∫ Y_{l1 m1} Y_{l2 m2} Y_{l3 m3} dΩ`.
    pub value: f64,
}

/// Sparse coefficients for one `(l1, l2, l3)` path.
#[derive(Clone, Debug, PartialEq)]
pub struct CgPath {
    /// Degree of the left (feature) input.
    pub l1: usize,
    /// Degree of the right (harmonic) input.
    pub l2: usize,
    /// Degree of the output.
    pub l3: usize,
    /// The non-zero coefficients of this path.
    pub entries: Vec<CgEntry>,
}

/// All paths up to `lmax`, built once.
#[derive(Clone, Debug, PartialEq)]
pub struct CgTable {
    /// Highest degree the table covers.
    pub lmax: usize,
    paths: Vec<CgPath>,
}

/// Coefficients below this are treated as exactly zero.
///
/// Selection rules make most entries vanish identically; quadrature round-off
/// leaves them at ~1e-16. Keeping those as "small non-zero" would put thousands
/// of no-op multiply-adds in the inner loop and, worse, would make an
/// equivariance failure look like round-off.
const SPARSITY_THRESHOLD: f64 = 1.0e-12;

impl CgTable {
    /// Build every `(l1, l2, l3)` path with `l1, l2, l3 ≤ lmax` obeying the
    /// triangle and parity selection rules.
    pub fn new(lmax: usize) -> Self {
        assert!(lmax <= MAX_DEGREE, "lmax {lmax} exceeds MAX_DEGREE");
        let (points, weights) = lebedev_sphere();
        let n = component_count(MAX_DEGREE);
        let harmonics: Vec<Vec<f64>> = points
            .iter()
            .map(|&point| {
                let mut values = vec![0.0; n];
                spherical_harmonics(point, MAX_DEGREE, &mut values);
                values
            })
            .collect();

        let mut paths = Vec::new();
        for l1 in 0..=lmax {
            for l2 in 0..=lmax {
                for l3 in 0..=lmax {
                    // Triangle rule: anything outside |l1−l2| ≤ l3 ≤ l1+l2 is
                    // identically zero. Parity: l1+l2+l3 must be even, because
                    // the integrand is odd under inversion otherwise.
                    if l3 < l1.abs_diff(l2) || l3 > l1 + l2 || (l1 + l2 + l3) % 2 != 0 {
                        continue;
                    }
                    let mut entries = Vec::new();
                    for m1 in 0..(2 * l1 + 1) {
                        for m2 in 0..(2 * l2 + 1) {
                            for m3 in 0..(2 * l3 + 1) {
                                let i1 = degree_offset(l1) + m1;
                                let i2 = degree_offset(l2) + m2;
                                let i3 = degree_offset(l3) + m3;
                                let mut integral = 0.0;
                                for (values, weight) in harmonics.iter().zip(weights.iter()) {
                                    integral += weight * values[i1] * values[i2] * values[i3];
                                }
                                if integral.abs() > SPARSITY_THRESHOLD {
                                    entries.push(CgEntry {
                                        m1,
                                        m2,
                                        m3,
                                        value: integral,
                                    });
                                }
                            }
                        }
                    }
                    if !entries.is_empty() {
                        paths.push(CgPath {
                            l1,
                            l2,
                            l3,
                            entries,
                        });
                    }
                }
            }
        }
        Self { lmax, paths }
    }

    /// Every retained path, in build order.
    pub fn paths(&self) -> &[CgPath] {
        &self.paths
    }

    /// The paths producing a given output degree.
    pub fn paths_to(&self, l3: usize) -> impl Iterator<Item = &CgPath> {
        self.paths.iter().filter(move |path| path.l3 == l3)
    }
}

/// A spherical quadrature exact for polynomials up to degree 41.
///
/// Built from the octahedral orbits by the generating RULE rather than
/// transcribed: every Lebedev grid is a small set of orbit types (the 6 axis
/// points, the 8 body diagonals, the 12 edge midpoints, and parameterized
/// families), each of which is "all distinct permutations of a triple, with all
/// sign combinations". Transcribing 590 coordinate triples is 590 chances to
/// permute two digits, and the resulting error would be a slightly non-exact
/// integral — which is exactly what this quadrature exists to rule out.
///
/// The weights are the standard order-41 (590-point) values.
pub(crate) fn lebedev_sphere() -> (Vec<[f64; 3]>, Vec<f64>) {
    let mut points = Vec::new();
    let mut weights = Vec::new();

    // a1: the 6 axis points.
    push_orbit_a1(&mut points, &mut weights, 3.095121295306187e-4);
    // a3: the 8 body diagonals.
    push_orbit_a3(&mut points, &mut weights, 1.852379698597489e-3);
    // b_k: orbits (l, l, m) with m = sqrt(1 − 2l²), 48 points each.
    for &(l, weight) in &[
        (0.7040954938227469_f64, 1.871790639277744e-3),
        (0.6807744066455243, 1.858812585438317e-3),
        (0.6372546939258752, 1.852028828296213e-3),
        (0.5044419707800358, 1.846715956151242e-3),
        (0.4215761784010967, 1.818471778162769e-3),
        (0.3317920736472123, 1.749564657281154e-3),
        (0.2384736701421887, 1.617210647254411e-3),
        (0.1459036449157763, 1.384737234851692e-3),
        (0.06095034115507196, 9.764331165051050e-4),
    ] {
        push_orbit_b(&mut points, &mut weights, l, weight);
    }
    // c_k: orbits (p, q, 0) with p² + q² = 1, 24 points each.
    for &(p, weight) in &[
        (0.6116843442009876_f64, 1.857161196774078e-3),
        (0.3964755348199858, 1.705153996395864e-3),
        (0.1724782009907724, 1.300321685886048e-3),
    ] {
        push_orbit_c(&mut points, &mut weights, p, weight);
    }
    // d_k: orbits (r, s, w) with r² + s² + w² = 1, 48 points each.
    for &(r, s, weight) in &[
        (
            0.5610263808622060_f64,
            0.3518280927733519_f64,
            1.842866472905286e-3,
        ),
        (0.4742392842551980, 0.2634716655937950, 1.802658934377451e-3),
        (0.5984126497885380, 0.1816640840360209, 1.849830560443660e-3),
        (0.3791035407695563, 0.1720795225656878, 1.713904507106709e-3),
        (
            0.2778673190586244,
            0.08213021581932511,
            1.555213603396808e-3,
        ),
        (
            0.5033564271075117,
            0.08999205842074875,
            1.802239128008525e-3,
        ),
    ] {
        push_orbit_d(&mut points, &mut weights, r, s, weight);
    }

    // The weights must sum to 1 (the rule integrates over the unit sphere with
    // total measure 1; the 4π is applied by the caller).
    let total: f64 = weights.iter().sum();
    let scale = 4.0 * std::f64::consts::PI / total;
    for weight in weights.iter_mut() {
        *weight *= scale;
    }
    (points, weights)
}

fn push_orbit_a1(points: &mut Vec<[f64; 3]>, weights: &mut Vec<f64>, weight: f64) {
    for axis in 0..3 {
        for sign in [1.0, -1.0] {
            let mut point = [0.0; 3];
            point[axis] = sign;
            points.push(point);
            weights.push(weight);
        }
    }
}

fn push_orbit_a3(points: &mut Vec<[f64; 3]>, weights: &mut Vec<f64>, weight: f64) {
    let a = 1.0 / 3.0f64.sqrt();
    for sx in [1.0, -1.0] {
        for sy in [1.0, -1.0] {
            for sz in [1.0, -1.0] {
                points.push([sx * a, sy * a, sz * a]);
                weights.push(weight);
            }
        }
    }
}

fn push_orbit_b(points: &mut Vec<[f64; 3]>, weights: &mut Vec<f64>, l: f64, weight: f64) {
    let m = (1.0 - 2.0 * l * l).max(0.0).sqrt();
    push_signed_permutations(points, weights, [l, l, m], weight);
}

fn push_orbit_c(points: &mut Vec<[f64; 3]>, weights: &mut Vec<f64>, p: f64, weight: f64) {
    let q = (1.0 - p * p).max(0.0).sqrt();
    push_signed_permutations(points, weights, [p, q, 0.0], weight);
}

fn push_orbit_d(points: &mut Vec<[f64; 3]>, weights: &mut Vec<f64>, r: f64, s: f64, weight: f64) {
    let w = (1.0 - r * r - s * s).max(0.0).sqrt();
    push_signed_permutations(points, weights, [r, s, w], weight);
}

/// All DISTINCT signed permutations of a triple.
///
/// This is the one rule every Lebedev orbit follows, and writing it once is what
/// replaces the transcription. Deduplication matters: `(l, l, m)` has 3 distinct
/// permutations, not 6, and a repeated point would be integrated twice — which
/// shows up not as an error but as a quadrature that is no longer exact.
fn push_signed_permutations(
    points: &mut Vec<[f64; 3]>,
    weights: &mut Vec<f64>,
    triple: [f64; 3],
    weight: f64,
) {
    const PERMUTATIONS: [[usize; 3]; 6] = [
        [0, 1, 2],
        [0, 2, 1],
        [1, 0, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
    ];
    let mut seen: Vec<[f64; 3]> = Vec::new();
    for permutation in PERMUTATIONS {
        for sx in [1.0, -1.0] {
            for sy in [1.0, -1.0] {
                for sz in [1.0, -1.0] {
                    let point = [
                        sx * triple[permutation[0]],
                        sy * triple[permutation[1]],
                        sz * triple[permutation[2]],
                    ];
                    if seen.iter().any(|existing| {
                        (existing[0] - point[0]).abs() < 1.0e-14
                            && (existing[1] - point[1]).abs() < 1.0e-14
                            && (existing[2] - point[2]).abs() < 1.0e-14
                    }) {
                        continue;
                    }
                    seen.push(point);
                    points.push(point);
                    weights.push(weight);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The quadrature integrates the harmonics orthonormally.
    ///
    /// This is the gate on the whole grid — points, weights, orbit
    /// deduplication and normalization at once — and it needs no reference
    /// table: `∫ Y_i Y_j dΩ = δ_ij` is exact for an exact rule. A duplicated
    /// orbit point, a permuted coordinate or a wrong weight all break it, and
    /// none of them would be visible in the coefficient values themselves.
    #[test]
    fn the_quadrature_integrates_the_harmonics_orthonormally() {
        let (points, weights) = lebedev_sphere();
        let n = component_count(MAX_DEGREE);
        let mut values = vec![0.0; n];
        let mut gram = vec![0.0f64; n * n];
        for (point, weight) in points.iter().zip(weights.iter()) {
            // Every point must be ON the sphere.
            let norm = (point[0] * point[0] + point[1] * point[1] + point[2] * point[2]).sqrt();
            assert!(
                (norm - 1.0).abs() < 1.0e-12,
                "quadrature point {point:?} has norm {norm}"
            );
            spherical_harmonics(*point, MAX_DEGREE, &mut values);
            for i in 0..n {
                for j in 0..n {
                    gram[i * n + j] += weight * values[i] * values[j];
                }
            }
        }
        for i in 0..n {
            for j in 0..n {
                let expected = if i == j { 1.0 } else { 0.0 };
                let entry = gram[i * n + j];
                assert!(
                    (entry - expected).abs() < 1.0e-10,
                    "∫Y_{i}Y_{j} = {entry:.14}, expected {expected}. The rule is exact to \
                     degree 41, so this is a grid defect, not quadrature error"
                );
            }
        }
    }

    /// The tensor product is EQUIVARIANT: rotating the inputs rotates the
    /// output, degree by degree.
    ///
    /// This is the property the coefficients exist for, and the only one that
    /// matters. It is checked the way it is actually used — feed two real
    /// spherical-harmonic features, contract them through a path, and confirm
    /// that doing it before and after a rotation gives results with the same
    /// per-degree norm. A single mistyped coefficient breaks this while leaving
    /// the network perfectly trainable, toward something not quite equivariant.
    #[test]
    fn the_tensor_product_is_equivariant() {
        let table = CgTable::new(MAX_DEGREE);
        assert!(!table.paths().is_empty(), "no CG paths were generated");

        let rotation = {
            let (s, c) = 0.937_f64.sin_cos();
            // Rotation about a generic axis, built as three plane rotations so
            // it is unambiguously orthogonal.
            let rz = [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]];
            let (s2, c2) = 0.412_f64.sin_cos();
            let ry = [[c2, 0.0, s2], [0.0, 1.0, 0.0], [-s2, 0.0, c2]];
            let mut m = [[0.0f64; 3]; 3];
            for i in 0..3 {
                for j in 0..3 {
                    for k in 0..3 {
                        m[i][j] += rz[i][k] * ry[k][j];
                    }
                }
            }
            m
        };
        let rotate = |v: [f64; 3]| {
            [
                rotation[0][0] * v[0] + rotation[0][1] * v[1] + rotation[0][2] * v[2],
                rotation[1][0] * v[0] + rotation[1][1] * v[1] + rotation[1][2] * v[2],
                rotation[2][0] * v[0] + rotation[2][1] * v[1] + rotation[2][2] * v[2],
            ]
        };

        let n = component_count(MAX_DEGREE);
        let mut a = vec![0.0; n];
        let mut b = vec![0.0; n];
        let mut a_rot = vec![0.0; n];
        let mut b_rot = vec![0.0; n];

        // Two independent directions give two independent equivariant features.
        let u = {
            let v: [f64; 3] = [0.3, -0.5, 0.81];
            let norm = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
            [v[0] / norm, v[1] / norm, v[2] / norm]
        };
        let w = {
            let v: [f64; 3] = [-0.7, 0.2, 0.68];
            let norm = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
            [v[0] / norm, v[1] / norm, v[2] / norm]
        };
        spherical_harmonics(u, MAX_DEGREE, &mut a);
        spherical_harmonics(w, MAX_DEGREE, &mut b);
        spherical_harmonics(rotate(u), MAX_DEGREE, &mut a_rot);
        spherical_harmonics(rotate(w), MAX_DEGREE, &mut b_rot);

        for path in table.paths() {
            let contract = |left: &[f64], right: &[f64]| {
                let mut out = vec![0.0; 2 * path.l3 + 1];
                for entry in &path.entries {
                    out[entry.m3] += entry.value
                        * left[degree_offset(path.l1) + entry.m1]
                        * right[degree_offset(path.l2) + entry.m2];
                }
                out
            };
            let before = contract(&a, &b);
            let after = contract(&a_rot, &b_rot);
            let norm_before: f64 = before.iter().map(|v| v * v).sum();
            let norm_after: f64 = after.iter().map(|v| v * v).sum();
            assert!(
                (norm_before - norm_after).abs() < 1.0e-12 * (1.0 + norm_before),
                "path ({},{})→{}: |output|² changed under rotation, {norm_before:.15} → \
                 {norm_after:.15}. The coefficients do not intertwine the rotation \
                 representations, so a network built on them is not equivariant",
                path.l1,
                path.l2,
                path.l3
            );
            // And the l3 = 0 output must be a genuine INVARIANT, not merely
            // norm-preserved: its single component must be numerically equal.
            if path.l3 == 0 {
                assert!(
                    (before[0] - after[0]).abs() < 1.0e-12,
                    "path ({},{})→0 gave {} before and {} after rotation; a scalar output \
                     must be pointwise invariant",
                    path.l1,
                    path.l2,
                    before[0],
                    after[0]
                );
            }
        }
    }

    /// The selection rules are respected and the table is genuinely sparse.
    ///
    /// If the triangle or parity filter were wrong the extra paths would be
    /// numerically ~zero and the network would carry dead weights that train to
    /// nothing — expensive and invisible.
    #[test]
    fn the_table_obeys_the_selection_rules_and_is_sparse() {
        let table = CgTable::new(MAX_DEGREE);
        for path in table.paths() {
            assert!(
                path.l3 >= path.l1.abs_diff(path.l2) && path.l3 <= path.l1 + path.l2,
                "path ({},{})→{} violates the triangle rule",
                path.l1,
                path.l2,
                path.l3
            );
            assert_eq!(
                (path.l1 + path.l2 + path.l3) % 2,
                0,
                "path ({},{})→{} violates parity",
                path.l1,
                path.l2,
                path.l3
            );
            // The `(0,0)→0` path has exactly one possible entry and it is
            // non-zero, so it is legitimately dense; sparsity is only a claim
            // about paths with room to be sparse.
            let dense = (2 * path.l1 + 1) * (2 * path.l2 + 1) * (2 * path.l3 + 1);
            if dense > 1 {
                assert!(
                    path.entries.len() < dense,
                    "path ({},{})→{} kept every one of its {dense} entries; the m-selection \
                     rules within the path are not being applied",
                    path.l1,
                    path.l2,
                    path.l3
                );
            }
        }
        // The scalar path (0,0)→0 must exist and be the trivial one.
        let scalar = table
            .paths()
            .iter()
            .find(|p| p.l1 == 0 && p.l2 == 0 && p.l3 == 0)
            .expect("the (0,0)→0 path must exist");
        assert_eq!(scalar.entries.len(), 1);
        assert!(
            (scalar.entries[0].value - (1.0 / (4.0 * std::f64::consts::PI)).sqrt()).abs() < 1.0e-12,
            "the scalar path's coefficient is {}, expected 1/sqrt(4π)",
            scalar.entries[0].value
        );
    }
}
