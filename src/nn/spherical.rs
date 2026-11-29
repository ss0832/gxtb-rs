// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Real spherical harmonics of a unit vector, and their Cartesian gradients.
//!
//! Edge directions enter the network through `Y_lm(r̂)`, which is what makes the
//! model equivariant: under a rotation `R`, the degree-`l` block transforms
//! among itself by the Wigner matrix `D^l(R)` and never mixes with another
//! degree. Scalars built by contracting two equal-`l` blocks are then invariant,
//! and the parameter shifts this model predicts are scalars.
//!
//! # Written as polynomials, not as `(θ, φ)`
//!
//! The harmonics here are the REAL solid harmonics evaluated on the unit sphere,
//! written directly as polynomials in `(x, y, z)`. Going through spherical
//! angles would introduce `atan2` and a coordinate singularity on the `z` axis,
//! where the derivative blows up even though the underlying function is
//! perfectly smooth — and edges along `z` are common in any structure with a
//! symmetry axis.
//!
//! Normalization is the standard real orthonormal one, so `∫|Y_lm|² dΩ = 1`.
//! Only the overall convention has to be self-consistent — the network learns
//! whatever scale it is given — but the Clebsch–Gordan coefficients in
//! [`super::clebsch`] are generated numerically FROM these functions, so the two
//! cannot disagree.
//!
//! # Layout
//!
//! Degree `l` occupies `2l+1` consecutive slots at offset `l²`, ordered
//! `m = −l … +l`. So `l = 0` is slot 0, `l = 1` is slots 1–3 as `(y, z, x)`,
//! `l = 2` is slots 4–8, `l = 3` is slots 9–15.

/// Highest degree supported. The plan caps the architecture family at `lmax ≤ 3`.
pub const MAX_DEGREE: usize = 3;

/// Number of components for degrees `0..=lmax`.
pub const fn component_count(lmax: usize) -> usize {
    (lmax + 1) * (lmax + 1)
}

/// Slot offset of degree `l`.
pub const fn degree_offset(l: usize) -> usize {
    l * l
}

/// Evaluate real spherical harmonics of the UNIT vector `u` for degrees
/// `0..=lmax`, writing `component_count(lmax)` values into `out`.
pub fn spherical_harmonics(u: [f64; 3], lmax: usize, out: &mut [f64]) {
    debug_assert_eq!(out.len(), component_count(lmax));
    debug_assert!(lmax <= MAX_DEGREE);
    let (x, y, z) = (u[0], u[1], u[2]);
    use std::f64::consts::PI;

    out[0] = (1.0 / (4.0 * PI)).sqrt();
    if lmax == 0 {
        return;
    }
    let c1 = (3.0 / (4.0 * PI)).sqrt();
    out[1] = c1 * y;
    out[2] = c1 * z;
    out[3] = c1 * x;
    if lmax == 1 {
        return;
    }
    let c2 = (15.0 / (4.0 * PI)).sqrt();
    out[4] = c2 * x * y;
    out[5] = c2 * y * z;
    out[6] = (5.0 / (16.0 * PI)).sqrt() * (3.0 * z * z - 1.0);
    out[7] = c2 * x * z;
    out[8] = 0.5 * c2 * (x * x - y * y);
    if lmax == 2 {
        return;
    }
    let a = (35.0 / (32.0 * PI)).sqrt();
    let b = (105.0 / (4.0 * PI)).sqrt();
    let c = (21.0 / (32.0 * PI)).sqrt();
    let d = (7.0 / (16.0 * PI)).sqrt();
    out[9] = a * y * (3.0 * x * x - y * y);
    out[10] = b * x * y * z;
    out[11] = c * y * (5.0 * z * z - 1.0);
    out[12] = d * z * (5.0 * z * z - 3.0);
    out[13] = c * x * (5.0 * z * z - 1.0);
    out[14] = 0.5 * b * z * (x * x - y * y);
    out[15] = a * x * (x * x - 3.0 * y * y);
}

/// Evaluate the harmonics of `r̂ = v/|v|` together with `∂Y/∂v` (Cartesian, with
/// respect to the UNNORMALIZED vector).
///
/// The normalization is part of the derivative: `∂/∂v (Y(v/|v|))` carries the
/// projector `(I − r̂r̂ᵀ)/|v|`, which is what makes the harmonics contribute no
/// radial force — the radial dependence lives entirely in the Bessel basis.
/// Differentiating `Y` as if `v` were already normalized double-counts the
/// radial direction and gives forces that are wrong along every bond.
pub fn spherical_harmonics_with_gradient(
    v: [f64; 3],
    lmax: usize,
    out: &mut [f64],
    grad: &mut [[f64; 3]],
) {
    debug_assert_eq!(out.len(), component_count(lmax));
    debug_assert_eq!(grad.len(), component_count(lmax));
    let norm = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if norm <= 0.0 {
        spherical_harmonics([0.0, 0.0, 1.0], lmax, out);
        for slot in grad.iter_mut() {
            *slot = [0.0; 3];
        }
        return;
    }
    let u = [v[0] / norm, v[1] / norm, v[2] / norm];
    spherical_harmonics(u, lmax, out);

    // dY/du, analytically, then chained through du/dv = (I − uuᵀ)/|v|.
    let mut du = vec![[0.0f64; 3]; component_count(lmax)];
    harmonics_unit_gradient(u, lmax, &mut du);
    for (index, slot) in grad.iter_mut().enumerate() {
        let g = du[index];
        let radial = g[0] * u[0] + g[1] * u[1] + g[2] * u[2];
        for axis in 0..3 {
            slot[axis] = (g[axis] - radial * u[axis]) / norm;
        }
    }
}

/// `∂Y_lm/∂u` treating `u` as a free Cartesian vector (before the unit-sphere
/// projection).
fn harmonics_unit_gradient(u: [f64; 3], lmax: usize, grad: &mut [[f64; 3]]) {
    let (x, y, z) = (u[0], u[1], u[2]);
    use std::f64::consts::PI;

    grad[0] = [0.0, 0.0, 0.0];
    if lmax == 0 {
        return;
    }
    let c1 = (3.0 / (4.0 * PI)).sqrt();
    grad[1] = [0.0, c1, 0.0];
    grad[2] = [0.0, 0.0, c1];
    grad[3] = [c1, 0.0, 0.0];
    if lmax == 1 {
        return;
    }
    let c2 = (15.0 / (4.0 * PI)).sqrt();
    let c20 = (5.0 / (16.0 * PI)).sqrt();
    grad[4] = [c2 * y, c2 * x, 0.0];
    grad[5] = [0.0, c2 * z, c2 * y];
    grad[6] = [0.0, 0.0, c20 * 6.0 * z];
    grad[7] = [c2 * z, 0.0, c2 * x];
    grad[8] = [c2 * x, -c2 * y, 0.0];
    if lmax == 2 {
        return;
    }
    let a = (35.0 / (32.0 * PI)).sqrt();
    let b = (105.0 / (4.0 * PI)).sqrt();
    let c = (21.0 / (32.0 * PI)).sqrt();
    let d = (7.0 / (16.0 * PI)).sqrt();
    grad[9] = [a * 6.0 * x * y, a * (3.0 * x * x - 3.0 * y * y), 0.0];
    grad[10] = [b * y * z, b * x * z, b * x * y];
    grad[11] = [0.0, c * (5.0 * z * z - 1.0), c * 10.0 * y * z];
    grad[12] = [0.0, 0.0, d * (15.0 * z * z - 3.0)];
    grad[13] = [c * (5.0 * z * z - 1.0), 0.0, c * 10.0 * x * z];
    grad[14] = [b * x * z, -b * y * z, 0.5 * b * (x * x - y * y)];
    grad[15] = [a * (3.0 * x * x - 3.0 * y * y), -a * 6.0 * x * y, 0.0];
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rotation(axis: [f64; 3], angle: f64) -> [[f64; 3]; 3] {
        let norm = (axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]).sqrt();
        let (ux, uy, uz) = (axis[0] / norm, axis[1] / norm, axis[2] / norm);
        let (s, c) = angle.sin_cos();
        let t = 1.0 - c;
        [
            [t * ux * ux + c, t * ux * uy - s * uz, t * ux * uz + s * uy],
            [t * ux * uy + s * uz, t * uy * uy + c, t * uy * uz - s * ux],
            [t * ux * uz - s * uy, t * uy * uz + s * ux, t * uz * uz + c],
        ]
    }

    fn apply(m: [[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
        [
            m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
            m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
            m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
        ]
    }

    /// Each degree's NORM is rotation invariant.
    ///
    /// This is the equivariance property the whole architecture rests on: under
    /// a rotation the degree-`l` block transforms by an orthogonal Wigner matrix
    /// among itself, so `Σ_m Y_lm²` cannot change and degrees cannot mix. If it
    /// failed, every scalar the network builds would depend on the molecule's
    /// orientation in the input file — energies that change when you rotate the
    /// coordinates.
    #[test]
    fn every_degree_has_a_rotation_invariant_norm() {
        let directions: [[f64; 3]; 4] = [
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.3, -0.7, 0.4],
            [-0.2, 0.1, -0.9],
        ];
        let rotations = [
            rotation([0.0, 0.0, 1.0], 0.7),
            rotation([1.0, 1.0, 0.0], 2.1),
            rotation([0.2, -0.5, 0.9], -1.3),
        ];
        let mut before = vec![0.0; component_count(MAX_DEGREE)];
        let mut after = vec![0.0; component_count(MAX_DEGREE)];

        for direction in directions {
            let norm = (direction[0].powi(2) + direction[1].powi(2) + direction[2].powi(2)).sqrt();
            let unit = [
                direction[0] / norm,
                direction[1] / norm,
                direction[2] / norm,
            ];
            spherical_harmonics(unit, MAX_DEGREE, &mut before);
            for rotation in rotations {
                spherical_harmonics(apply(rotation, unit), MAX_DEGREE, &mut after);
                for l in 0..=MAX_DEGREE {
                    let start = degree_offset(l);
                    let end = start + 2 * l + 1;
                    let n0: f64 = before[start..end].iter().map(|v| v * v).sum();
                    let n1: f64 = after[start..end].iter().map(|v| v * v).sum();
                    assert!(
                        (n0 - n1).abs() < 1.0e-12,
                        "degree {l}: |Y|² changed under rotation, {n0:.15} → {n1:.15}. The \
                         harmonics are not equivariant, so the network's energies would \
                         depend on the input orientation"
                    );
                }
            }
        }
    }

    /// The harmonics are orthonormal on the sphere.
    ///
    /// Checked by Monte-Carlo integration over a deterministic point set, which
    /// needs no reference table and catches a wrong normalization constant, a
    /// wrong polynomial and a duplicated component all at once.
    #[test]
    fn the_harmonics_are_orthonormal_on_the_sphere() {
        let n = component_count(MAX_DEGREE);
        let mut gram = vec![0.0f64; n * n];
        let mut values = vec![0.0; n];
        // A Fibonacci sphere: deterministic, and equidistributed well enough
        // that 40 000 points integrate degree-6 polynomials to ~1e-3.
        let count = 40_000;
        let golden = std::f64::consts::PI * (3.0 - 5.0_f64.sqrt());
        for index in 0..count {
            let z = 1.0 - 2.0 * (index as f64 + 0.5) / count as f64;
            let radius = (1.0 - z * z).max(0.0).sqrt();
            let theta = golden * index as f64;
            let unit = [radius * theta.cos(), radius * theta.sin(), z];
            spherical_harmonics(unit, MAX_DEGREE, &mut values);
            for i in 0..n {
                for j in 0..n {
                    gram[i * n + j] += values[i] * values[j];
                }
            }
        }
        let weight = 4.0 * std::f64::consts::PI / count as f64;
        for i in 0..n {
            for j in 0..n {
                let entry = gram[i * n + j] * weight;
                let expected = if i == j { 1.0 } else { 0.0 };
                assert!(
                    (entry - expected).abs() < 5.0e-3,
                    "<Y_{i}|Y_{j}> = {entry:.6}, expected {expected}"
                );
            }
        }
    }

    /// The Cartesian gradient matches a finite difference of the UNNORMALIZED
    /// input.
    ///
    /// The normalization is part of the derivative. Differentiating `Y` as if
    /// its argument were already a unit vector drops the `(I − r̂r̂ᵀ)/|v|`
    /// projector and produces a spurious radial component — forces wrong along
    /// every bond, smoothly and plausibly.
    #[test]
    fn the_cartesian_gradient_matches_a_finite_difference() {
        let n = component_count(MAX_DEGREE);
        let step = 1.0e-6;
        let mut values = vec![0.0; n];
        let mut grad = vec![[0.0f64; 3]; n];
        let mut plus = vec![0.0; n];
        let mut minus = vec![0.0; n];

        for v in [
            [1.4, 0.0, 0.0],
            [0.0, 0.0, 2.7],
            [1.0, -2.0, 0.5],
            [-0.3, 0.9, -1.1],
        ] {
            spherical_harmonics_with_gradient(v, MAX_DEGREE, &mut values, &mut grad);
            for axis in 0..3 {
                let mut up = v;
                let mut down = v;
                up[axis] += step;
                down[axis] -= step;
                let norm_up = (up[0].powi(2) + up[1].powi(2) + up[2].powi(2)).sqrt();
                let norm_down = (down[0].powi(2) + down[1].powi(2) + down[2].powi(2)).sqrt();
                spherical_harmonics(
                    [up[0] / norm_up, up[1] / norm_up, up[2] / norm_up],
                    MAX_DEGREE,
                    &mut plus,
                );
                spherical_harmonics(
                    [
                        down[0] / norm_down,
                        down[1] / norm_down,
                        down[2] / norm_down,
                    ],
                    MAX_DEGREE,
                    &mut minus,
                );
                for index in 0..n {
                    let numerical = (plus[index] - minus[index]) / (2.0 * step);
                    assert!(
                        (grad[index][axis] - numerical).abs() <= 2.0e-6 * (1.0 + numerical.abs()),
                        "v={v:?} component {index} axis {axis}: analytic {:.9e} vs FD \
                         {numerical:.9e}",
                        grad[index][axis]
                    );
                }
            }
        }
    }

    /// The harmonics contribute NO radial derivative.
    ///
    /// `Y(v/|v|)` depends only on the direction, so `v · ∂Y/∂v = 0` exactly.
    /// The radial dependence of an edge lives entirely in the Bessel basis, and
    /// this is what keeps the two from double-counting it.
    #[test]
    fn the_harmonics_have_no_radial_derivative() {
        let n = component_count(MAX_DEGREE);
        let mut values = vec![0.0; n];
        let mut grad = vec![[0.0f64; 3]; n];
        for v in [[1.4, 0.3, -0.8], [0.0, 0.0, 2.0], [-1.0, 1.0, 1.0]] {
            spherical_harmonics_with_gradient(v, MAX_DEGREE, &mut values, &mut grad);
            for (index, g) in grad.iter().enumerate() {
                let radial = g[0] * v[0] + g[1] * v[1] + g[2] * v[2];
                assert!(
                    radial.abs() < 1.0e-12,
                    "component {index} at v={v:?} has radial derivative {radial:.3e}; the \
                     angular basis must not carry radial dependence"
                );
            }
        }
    }
}
