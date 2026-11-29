// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.

use std::collections::BTreeMap;

use crate::error::{GxtbError, Result};
use crate::matrix::Matrix;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DiatomicChannelScales {
    pub sigma: f64,
    pub pi: f64,
    pub delta: f64,
    pub phi: f64,
    pub gamma: f64,
}

impl Default for DiatomicChannelScales {
    fn default() -> Self {
        Self {
            sigma: 1.0,
            pi: 1.0,
            delta: 1.0,
            phi: 1.0,
            gamma: 1.0,
        }
    }
}

impl DiatomicChannelScales {
    pub fn scale_for_abs_m(self, abs_m: usize) -> Result<f64> {
        match abs_m {
            0 => Ok(self.sigma),
            1 => Ok(self.pi),
            2 => Ok(self.delta),
            3 => Ok(self.phi),
            4 => Ok(self.gamma),
            _ => Err(GxtbError::InvalidInput(format!(
                "angular channel |m|={abs_m} is outside 0..4"
            ))),
        }
    }

    pub fn is_unit(self) -> bool {
        self == Self::default()
    }
}

/// Combine the two atoms' diatomic channel scales for an AO-pair element.
/// SI Eq. 31 uses the HARMONIC mean `2/(1/k_A + 1/k_B)` (default); the legacy
/// geometric mean `sqrt(k_A*k_B)` is kept behind `geometric` for A/B testing.
pub fn pair_diatomic_combine(scale_a: f64, scale_b: f64, geometric: bool) -> f64 {
    if geometric {
        return (scale_a * scale_b).sqrt();
    }
    let denom = scale_a + scale_b;
    if denom.abs() < 1.0e-300 {
        0.0
    } else {
        2.0 * scale_a * scale_b / denom
    }
}

pub fn cartesian_shell_size(angular_momentum: usize) -> usize {
    (angular_momentum + 1) * (angular_momentum + 2) / 2
}

pub fn spherical_shell_size(angular_momentum: usize) -> usize {
    2 * angular_momentum + 1
}

pub fn cartesian_angular_tuples(angular_momentum: usize) -> Vec<[usize; 3]> {
    let mut tuples = Vec::with_capacity(cartesian_shell_size(angular_momentum));
    for lx in (0..=angular_momentum).rev() {
        for ly in (0..=(angular_momentum - lx)).rev() {
            let lz = angular_momentum - lx - ly;
            tuples.push([lx, ly, lz]);
        }
    }
    tuples
}

pub fn spherical_channel_abs_m(angular_momentum: usize) -> Result<Vec<usize>> {
    validate_supported_l(angular_momentum)?;
    Ok(match angular_momentum {
        0 => vec![0],
        1 => vec![1, 0, 1],
        2 => vec![2, 1, 0, 1, 2],
        3 => vec![3, 2, 1, 0, 1, 2, 3],
        4 => vec![4, 3, 2, 1, 0, 1, 2, 3, 4],
        _ => unreachable!(),
    })
}

pub fn cartesian_to_spherical_transform(angular_momentum: usize) -> Result<Matrix> {
    validate_supported_l(angular_momentum)?;
    let cartesian = cartesian_angular_tuples(angular_momentum);
    let polynomials = real_spherical_polynomials(angular_momentum)?;
    let mut matrix = Matrix::zeros(cartesian.len(), polynomials.len());

    for (column, polynomial) in polynomials.iter().enumerate() {
        for (row, powers) in cartesian.iter().enumerate() {
            let coeff = polynomial.get(powers).copied().unwrap_or(0.0);
            // Weight the raw real-harmonic coefficient by the cartesian's angular
            // self-norm sqrt((2lx-1)!!(2ly-1)!!(2lz-1)!!). In the unit-normalized
            // cartesian basis this makes the PURE real harmonics come out mutually
            // ORTHONORMAL (the reference implementation's same-shell overlap is the identity).
            // Without it, multi-cartesian f harmonics (m=±1 vs m=±3) are
            // non-orthogonal by ~0.07 because their cartesians (e.g. y^3 vs y z^2)
            // carry different norms; that broke the d/f Hamiltonian (which assumes
            // S_same-shell = I). d/p are unaffected (uniform weights within a harmonic).
            let weight = (double_factorial(2 * powers[0] as i64 - 1)
                * double_factorial(2 * powers[1] as i64 - 1)
                * double_factorial(2 * powers[2] as i64 - 1))
            .sqrt();
            matrix[(row, column)] = coeff * weight;
        }
        normalize_column_metric(&mut matrix, column, &cartesian);
    }
    Ok(matrix)
}

fn double_factorial(n: i64) -> f64 {
    let mut result = 1.0;
    let mut k = n;
    while k > 1 {
        result *= k as f64;
        k -= 2;
    }
    result
}

/// Angular self-overlap of two UNIT-normalized cartesian Gaussians of the same
/// shell (same center, same exponent). Exponent-independent; zero unless every
/// axis power-sum is even. This is the metric `M` against which a spherical
/// transform column must be normalized so the resulting spherical AO has unit
/// self-overlap (S_ii == 1, matching the g-xTB reference). Euclidean normalization
/// (the previous behaviour) is only correct when `M == I`, which fails for the
/// multi-cartesian d/f sphericals (z^2, x^2-y^2, ...) because `<x^2|y^2> = 1/3`.
fn cartesian_angular_overlap(p: [usize; 3], q: [usize; 3]) -> f64 {
    let mut num = 1.0;
    let mut den = 1.0;
    for axis in 0..3 {
        let a = p[axis] as i64;
        let b = q[axis] as i64;
        if (a + b) % 2 != 0 {
            return 0.0;
        }
        num *= double_factorial(a + b - 1);
        den *= (double_factorial(2 * a - 1) * double_factorial(2 * b - 1)).sqrt();
    }
    num / den
}

fn normalize_column_metric(matrix: &mut Matrix, column: usize, cartesian: &[[usize; 3]]) {
    let n = matrix.nrows();
    let mut metric = 0.0;
    for i in 0..n {
        let ci = matrix[(i, column)];
        if ci == 0.0 {
            continue;
        }
        for j in 0..n {
            let cj = matrix[(j, column)];
            if cj == 0.0 {
                continue;
            }
            metric += ci * cj * cartesian_angular_overlap(cartesian[i], cartesian[j]);
        }
    }
    if metric <= 0.0 {
        return;
    }
    let inv = 1.0 / metric.sqrt();
    for row in 0..n {
        matrix[(row, column)] *= inv;
    }
}

pub fn spherical_overlap_from_cartesian(
    cartesian_overlap: &Matrix,
    angular_a: usize,
    angular_b: usize,
) -> Result<Matrix> {
    validate_cartesian_block(cartesian_overlap, angular_a, angular_b)?;
    let transform_a = cartesian_to_spherical_transform(angular_a)?;
    let transform_b = cartesian_to_spherical_transform(angular_b)?;
    transform_a
        .transpose()
        .mul(cartesian_overlap)?
        .mul(&transform_b)
}

pub fn diatomic_frame(bond: [f64; 3]) -> Result<[[f64; 3]; 3]> {
    let z_axis = normalized(bond)?;
    let trial = if z_axis[0].abs() < 0.9 {
        [1.0, 0.0, 0.0]
    } else {
        [0.0, 1.0, 0.0]
    };
    let y_axis = normalized(cross(z_axis, trial))?;
    let x_axis = cross(y_axis, z_axis);
    Ok([x_axis, y_axis, z_axis])
}

pub fn cartesian_rotation_matrix(
    angular_momentum: usize,
    local_axes: [[f64; 3]; 3],
) -> Result<Matrix> {
    validate_supported_l(angular_momentum)?;
    let cartesian = cartesian_angular_tuples(angular_momentum);
    let mut row_by_power = BTreeMap::new();
    for (row, powers) in cartesian.iter().enumerate() {
        row_by_power.insert(*powers, row);
    }

    let mut matrix = Matrix::zeros(cartesian.len(), cartesian.len());
    for (column, powers) in cartesian.iter().enumerate() {
        let mut polynomial = unit_polynomial();
        for (axis, power) in powers.iter().enumerate() {
            for _ in 0..*power {
                polynomial = multiply_by_linear(&polynomial, local_axes[axis]);
            }
        }
        for (global_powers, coefficient) in polynomial {
            if let Some(&row) = row_by_power.get(&global_powers) {
                matrix[(row, column)] = coefficient;
            }
        }
    }
    Ok(matrix)
}

pub fn spherical_rotation_from_cartesian_rotation(
    angular_momentum: usize,
    cartesian_rotation: &Matrix,
) -> Result<Matrix> {
    validate_supported_l(angular_momentum)?;
    let cartesian_size = cartesian_shell_size(angular_momentum);
    if cartesian_rotation.nrows() != cartesian_size || cartesian_rotation.ncols() != cartesian_size
    {
        return Err(GxtbError::DimensionMismatch {
            context: "Cartesian shell rotation matrix".to_string(),
            expected: format!("{cartesian_size}x{cartesian_size}"),
            actual: format!(
                "{}x{}",
                cartesian_rotation.nrows(),
                cartesian_rotation.ncols()
            ),
        });
    }
    let transform = cartesian_to_spherical_transform(angular_momentum)?;
    // V158: the plain T^T R_cart T is a proper spherical rotation only when T is
    // EUCLIDEAN-orthonormal. The metric-normalization fix makes T metric-orthonormal
    // (T^T M_cart T = I), so for the multi-cartesian d/f harmonics the plain form is
    // NON-unitary and inflates the diatomic-frame-scaled d/f overlap (f ~2.2x),
    // over-coupling heavy-element bonds. The correct rotation uses the metric adjoint
    // T^+ = T^T M_cart and the rotation in the UNIT-cartesian basis
    // R_unit = diag(w) R_cart diag(1/w):   R_sph = T^T M_cart R_unit T.
    if crate::diagnostics::flag("DIAG_PLAIN_ROTATION") {
        return transform
            .transpose()
            .mul(cartesian_rotation)?
            .mul(&transform);
    }
    let cart = cartesian_angular_tuples(angular_momentum);
    let nc = cart.len();
    let mut mcart = Matrix::zeros(nc, nc);
    let mut w = vec![0.0; nc];
    for i in 0..nc {
        w[i] = (double_factorial(2 * cart[i][0] as i64 - 1)
            * double_factorial(2 * cart[i][1] as i64 - 1)
            * double_factorial(2 * cart[i][2] as i64 - 1))
        .sqrt();
    }
    for i in 0..nc {
        for j in 0..nc {
            mcart[(i, j)] = cartesian_angular_overlap(cart[i], cart[j]);
        }
    }
    let mut runit = cartesian_rotation.clone();
    for i in 0..nc {
        for j in 0..nc {
            runit[(i, j)] *= w[i] / w[j];
        }
    }
    transform
        .transpose()
        .mul(&mcart)?
        .mul(&runit)?
        .mul(&transform)
}

pub fn diatomic_frame_spherical_overlap(
    cartesian_overlap: &Matrix,
    angular_a: usize,
    angular_b: usize,
    bond: [f64; 3],
) -> Result<Matrix> {
    validate_cartesian_block(cartesian_overlap, angular_a, angular_b)?;
    let frame = diatomic_frame(bond)?;
    let rotation_a = cartesian_rotation_matrix(angular_a, frame)?;
    let rotation_b = cartesian_rotation_matrix(angular_b, frame)?;
    let local_cartesian = rotation_a
        .transpose()
        .mul(cartesian_overlap)?
        .mul(&rotation_b)?;
    let local_spherical = spherical_overlap_from_cartesian(&local_cartesian, angular_a, angular_b)?;
    let spherical_rotation_a = spherical_rotation_from_cartesian_rotation(angular_a, &rotation_a)?;
    let spherical_rotation_b = spherical_rotation_from_cartesian_rotation(angular_b, &rotation_b)?;
    spherical_rotation_a
        .mul(&local_spherical)?
        .mul(&spherical_rotation_b.transpose())
}

pub fn diatomic_frame_scaled_overlap(
    cartesian_overlap: &Matrix,
    angular_a: usize,
    angular_b: usize,
    bond: [f64; 3],
    scales: DiatomicChannelScales,
) -> Result<Matrix> {
    validate_cartesian_block(cartesian_overlap, angular_a, angular_b)?;
    let spherical = spherical_overlap_from_cartesian(cartesian_overlap, angular_a, angular_b)?;
    if scales.is_unit() {
        return Ok(spherical);
    }
    diatomic_frame_scaled_spherical_overlap(&spherical, angular_a, angular_b, bond, scales)
}

pub fn diatomic_frame_scaled_spherical_overlap(
    spherical_overlap: &Matrix,
    angular_a: usize,
    angular_b: usize,
    bond: [f64; 3],
    scales: DiatomicChannelScales,
) -> Result<Matrix> {
    validate_supported_l(angular_a)?;
    validate_supported_l(angular_b)?;
    let rows = spherical_shell_size(angular_a);
    let cols = spherical_shell_size(angular_b);
    if spherical_overlap.nrows() != rows || spherical_overlap.ncols() != cols {
        return Err(GxtbError::DimensionMismatch {
            context: "spherical shell overlap block".to_string(),
            expected: format!("{rows}x{cols}"),
            actual: format!(
                "{}x{}",
                spherical_overlap.nrows(),
                spherical_overlap.ncols()
            ),
        });
    }
    if scales.is_unit() {
        return Ok(spherical_overlap.clone());
    }

    let maxl = angular_a.max(angular_b);
    let transform = reference_harmonic_transform(maxl, bond)?;
    let offset_a = shell_full_offset(angular_a);
    let offset_b = shell_full_offset(angular_b);
    let rot_a = submatrix(&transform, offset_a, offset_a, rows, rows);
    let rot_b = submatrix(&transform, offset_b, offset_b, cols, cols);

    let mut local = rot_a.transpose().mul(spherical_overlap)?.mul(&rot_b)?;
    for row in 0..rows {
        let full_row = offset_a + row;
        for col in 0..cols {
            let full_col = offset_b + col;
            local[(row, col)] *=
                reference_diatomic_frame_scale(full_row, full_col, angular_a, angular_b, scales);
        }
    }

    rot_a.mul(&local)?.mul(&rot_b.transpose())
}

pub fn reference_harmonic_transform(maxl: usize, bond: [f64; 3]) -> Result<Matrix> {
    validate_supported_l(maxl)?;
    let dim = shell_full_offset(maxl + 1);
    let mut transform = Matrix::zeros(dim, dim);
    transform[(0, 0)] = 1.0;
    if maxl == 0 {
        return Ok(transform);
    }

    let len = dot(bond, bond).sqrt();
    if len <= 0.0 || !len.is_finite() {
        return Err(GxtbError::InvalidInput(
            "diatomic transform requires a non-zero finite bond vector".to_string(),
        ));
    }
    let norm_vec = [bond[0] / len, bond[1] / len, bond[2] / len];
    let cost = norm_vec[2];
    let (sint, cosp, sinp) = if cost.abs() == 1.0 {
        (0.0, 1.0, 0.0)
    } else if cost.abs() == 0.0 {
        (1.0, norm_vec[0], norm_vec[1])
    } else {
        let sint = (norm_vec[0] * norm_vec[0] + norm_vec[1] * norm_vec[1]).sqrt();
        (sint, norm_vec[0] / sint, norm_vec[1] / sint)
    };

    // tblite ordering is [s, py, pz, px] for p functions.
    transform[(3, 2)] = sint * cosp;
    transform[(1, 2)] = sint * sinp;
    transform[(2, 2)] = cost;
    transform[(3, 3)] = cost * cosp;
    transform[(1, 3)] = cost * sinp;
    transform[(2, 3)] = -sint;
    transform[(3, 1)] = -sinp;
    transform[(1, 1)] = cosp;
    transform[(2, 1)] = 0.0;
    if maxl <= 1 {
        return Ok(transform);
    }

    let cos2t = cost * cost - sint * sint;
    let sin2t = 2.0 * sint * cost;
    let cos2p = cosp * cosp - sinp * sinp;
    let sin2p = 2.0 * sinp * cosp;
    let sqrt3 = 3.0_f64.sqrt();

    // tblite d ordering is [dxy, dyz, dz2, dxz, dx2-y2].
    transform[(6, 6)] = (3.0 * cost * cost - 1.0) * 0.5;
    transform[(7, 6)] = sqrt3 * sin2t * cosp * 0.5;
    transform[(5, 6)] = sqrt3 * sin2t * sinp * 0.5;
    transform[(8, 6)] = sqrt3 * sint * sint * cos2p * 0.5;
    transform[(4, 6)] = sqrt3 * sint * sint * sin2p * 0.5;
    transform[(6, 7)] = -sqrt3 * sin2t * 0.5;
    transform[(7, 7)] = cos2t * cosp;
    transform[(5, 7)] = cos2t * sinp;
    transform[(8, 7)] = sin2t * cos2p * 0.5;
    transform[(4, 7)] = sin2t * sin2p * 0.5;
    transform[(6, 5)] = 0.0;
    transform[(7, 5)] = -cost * sinp;
    transform[(5, 5)] = cost * cosp;
    transform[(8, 5)] = -sint * sin2p;
    transform[(4, 5)] = sint * cos2p;
    transform[(6, 8)] = sqrt3 * sint * sint * 0.5;
    transform[(7, 8)] = -sin2t * cosp * 0.5;
    transform[(5, 8)] = -sin2t * sinp * 0.5;
    transform[(8, 8)] = (1.0 + cost * cost) * cos2p * 0.5;
    transform[(4, 8)] = (1.0 + cost * cost) * sin2p * 0.5;
    transform[(6, 4)] = 0.0;
    transform[(7, 4)] = sint * sinp;
    transform[(5, 4)] = -sint * cosp;
    transform[(8, 4)] = -cost * sin2p;
    transform[(4, 4)] = cost * cos2p;
    if maxl <= 2 {
        return Ok(transform);
    }

    // In tblite, f and g functions are not transformed in the diatomic frame.
    for idx in shell_full_offset(3)..dim {
        transform[(idx, idx)] = 1.0;
    }
    Ok(transform)
}

pub fn shell_full_offset(angular_momentum: usize) -> usize {
    angular_momentum * angular_momentum
}

pub(crate) fn reference_diatomic_frame_scale(
    row: usize,
    col: usize,
    angular_a: usize,
    angular_b: usize,
    scales: DiatomicChannelScales,
) -> f64 {
    let ksig = scales.sigma;
    let kpi = scales.pi;
    let kdel = scales.delta;
    let maxlj = angular_a;
    let maxli = angular_b;

    if row == 0 && col == 0 {
        return ksig;
    }
    if maxlj > 0 && row == 2 && col == 0 {
        return ksig;
    }
    if maxli > 0 && row == 0 && col == 2 {
        return ksig;
    }
    if maxlj > 0 && maxli > 0 {
        if row == 2 && col == 2 {
            return ksig;
        }
        if (row == 3 && col == 3) || (row == 1 && col == 1) {
            return kpi;
        }
        if maxlj > 1 {
            if row == 6 && col == 2 {
                return ksig;
            }
            if (row == 7 && col == 3) || (row == 5 && col == 1) {
                return kpi;
            }
        }
        if maxli > 1 {
            if row == 2 && col == 6 {
                return ksig;
            }
            if (row == 3 && col == 7) || (row == 1 && col == 5) {
                return kpi;
            }
        }
    }
    if maxlj > 1 && row == 6 && col == 0 {
        return ksig;
    }
    if maxli > 1 && row == 0 && col == 6 {
        return ksig;
    }
    if maxlj > 1 && maxli > 1 {
        if row == 6 && col == 6 {
            return ksig;
        }
        if (row == 7 && col == 7) || (row == 5 && col == 5) {
            return kpi;
        }
        if (row == 8 && col == 8) || (row == 4 && col == 4) {
            return kdel;
        }
    }
    1.0
}

#[cfg(test)]
pub(crate) fn reference_harmonic_transform_derivatives(
    maxl: usize,
    bond: [f64; 3],
) -> Result<(Matrix, [Matrix; 3])> {
    validate_supported_l(maxl)?;
    let transform = reference_harmonic_transform(maxl, bond)?;
    let dim = shell_full_offset(maxl + 1);
    let mut derivatives = [
        Matrix::zeros(dim, dim),
        Matrix::zeros(dim, dim),
        Matrix::zeros(dim, dim),
    ];
    if maxl == 0 {
        return Ok((transform, derivatives));
    }

    let len = dot(bond, bond).sqrt();
    if len <= 0.0 || !len.is_finite() {
        return Err(GxtbError::InvalidInput(
            "diatomic transform derivative requires a non-zero finite bond vector".to_string(),
        ));
    }
    let n = [bond[0] / len, bond[1] / len, bond[2] / len];
    let xy = (n[0] * n[0] + n[1] * n[1]).sqrt();
    if xy <= 1.0e-14 {
        // The Euler-angle transform's azimuth gauge is DISCONTINUOUS across a
        // z-parallel bond (the azimuth of `bond + h e_x` is 0 but of
        // `bond - h e_x` is pi), so `dT/d(bond)` does not exist there and the
        // historical silent fallback (a 1e-6 central difference of `T`) returned
        // gauge-mixed values with O(1/step) azimuth-jump components. The sole
        // Scaled-overlap production derivatives no longer call this frame
        // derivative: they use gauge-free channel projectors everywhere.
        // This helper remains an explicit frame-derivative API/reference;
        // a frame itself has no unique azimuth derivative on the axis.
        return Err(GxtbError::InvalidInput(format!(
            "the diatomic harmonic-transform derivative is gauge-singular for an \
             axis-parallel bond (|xy|/r = {xy:.3e} <= 1e-14); differentiate the gauge-free \
             channel-projector form (formula::diatomic_grad axis-parallel branch) instead"
        )));
    }

    let cost = n[2];
    let sint = xy;
    let cosp = n[0] / sint;
    let sinp = n[1] / sint;
    let cos2t = cost * cost - sint * sint;
    let sin2t = 2.0 * sint * cost;
    let cos2p = cosp * cosp - sinp * sinp;
    let sin2p = 2.0 * sinp * cosp;
    let sqrt3 = 3.0_f64.sqrt();

    for axis in 0..3 {
        let mut dn = [0.0; 3];
        for i in 0..3 {
            let delta = if i == axis { 1.0 } else { 0.0 };
            dn[i] = (delta - n[i] * n[axis]) / len;
        }
        let dcost = dn[2];
        let dsint = (n[0] * dn[0] + n[1] * dn[1]) / sint;
        let dcosp = (dn[0] * sint - n[0] * dsint) / (sint * sint);
        let dsinp = (dn[1] * sint - n[1] * dsint) / (sint * sint);
        let dcos2t = 2.0 * cost * dcost - 2.0 * sint * dsint;
        let dsin2t = 2.0 * (dsint * cost + sint * dcost);
        let dcos2p = 2.0 * cosp * dcosp - 2.0 * sinp * dsinp;
        let dsin2p = 2.0 * (dsinp * cosp + sinp * dcosp);
        let dsint2 = 2.0 * sint * dsint;
        let dcost2 = 2.0 * cost * dcost;

        let d = &mut derivatives[axis];
        d[(3, 2)] = dsint * cosp + sint * dcosp;
        d[(1, 2)] = dsint * sinp + sint * dsinp;
        d[(2, 2)] = dcost;
        d[(3, 3)] = dcost * cosp + cost * dcosp;
        d[(1, 3)] = dcost * sinp + cost * dsinp;
        d[(2, 3)] = -dsint;
        d[(3, 1)] = -dsinp;
        d[(1, 1)] = dcosp;
        if maxl <= 1 {
            continue;
        }

        d[(6, 6)] = 1.5 * dcost2;
        d[(7, 6)] = sqrt3 * (dsin2t * cosp + sin2t * dcosp) * 0.5;
        d[(5, 6)] = sqrt3 * (dsin2t * sinp + sin2t * dsinp) * 0.5;
        d[(8, 6)] = sqrt3 * (dsint2 * cos2p + sint * sint * dcos2p) * 0.5;
        d[(4, 6)] = sqrt3 * (dsint2 * sin2p + sint * sint * dsin2p) * 0.5;
        d[(6, 7)] = -sqrt3 * dsin2t * 0.5;
        d[(7, 7)] = dcos2t * cosp + cos2t * dcosp;
        d[(5, 7)] = dcos2t * sinp + cos2t * dsinp;
        d[(8, 7)] = (dsin2t * cos2p + sin2t * dcos2p) * 0.5;
        d[(4, 7)] = (dsin2t * sin2p + sin2t * dsin2p) * 0.5;
        d[(7, 5)] = -(dcost * sinp + cost * dsinp);
        d[(5, 5)] = dcost * cosp + cost * dcosp;
        d[(8, 5)] = -(dsint * sin2p + sint * dsin2p);
        d[(4, 5)] = dsint * cos2p + sint * dcos2p;
        d[(6, 8)] = sqrt3 * dsint2 * 0.5;
        d[(7, 8)] = -(dsin2t * cosp + sin2t * dcosp) * 0.5;
        d[(5, 8)] = -(dsin2t * sinp + sin2t * dsinp) * 0.5;
        d[(8, 8)] = (dcost2 * cos2p + (1.0 + cost * cost) * dcos2p) * 0.5;
        d[(4, 8)] = (dcost2 * sin2p + (1.0 + cost * cost) * dsin2p) * 0.5;
        d[(7, 4)] = dsint * sinp + sint * dsinp;
        d[(5, 4)] = -(dsint * cosp + sint * dcosp);
        d[(8, 4)] = -(dcost * sin2p + cost * dsin2p);
        d[(4, 4)] = dcost * cos2p + cost * dcos2p;
    }

    Ok((transform, derivatives))
}

/// TEST-ONLY cross-gate reference: the historical silent axis-parallel
/// production fallback — a central difference of the harmonic transform at the
/// given `step` (production hard-coded `1e-6`). Kept so the axis-parallel gates
/// in [`crate::formula::diatomic_grad`] can measure exactly what production
/// used to compute against the exact channel-projector derivative. Off the
/// axis, this converges to the analytic transform derivative; ON the axis its
/// entries carry O(1/step) azimuth-gauge-jump components (see the typed refusal
/// in [`reference_harmonic_transform_derivatives`]).
#[cfg(test)]
pub(crate) fn reference_harmonic_transform_derivatives_fd(
    maxl: usize,
    bond: [f64; 3],
    step: f64,
) -> Result<[Matrix; 3]> {
    let dim = shell_full_offset(maxl + 1);
    let mut derivatives = [
        Matrix::zeros(dim, dim),
        Matrix::zeros(dim, dim),
        Matrix::zeros(dim, dim),
    ];
    for axis in 0..3 {
        let mut plus = bond;
        let mut minus = bond;
        plus[axis] += step;
        minus[axis] -= step;
        let tp = reference_harmonic_transform(maxl, plus)?;
        let tm = reference_harmonic_transform(maxl, minus)?;
        for row in 0..dim {
            for col in 0..dim {
                derivatives[axis][(row, col)] = (tp[(row, col)] - tm[(row, col)]) / (2.0 * step);
            }
        }
    }
    Ok(derivatives)
}

fn submatrix(matrix: &Matrix, row0: usize, col0: usize, rows: usize, cols: usize) -> Matrix {
    let mut out = Matrix::zeros(rows, cols);
    for row in 0..rows {
        for col in 0..cols {
            out[(row, col)] = matrix[(row0 + row, col0 + col)];
        }
    }
    out
}

type Polynomial = BTreeMap<[usize; 3], f64>;

fn real_spherical_polynomials(angular_momentum: usize) -> Result<Vec<Polynomial>> {
    Ok(match angular_momentum {
        0 => vec![poly(&[([0, 0, 0], 1.0)])],
        1 => vec![
            poly(&[([0, 1, 0], 1.0)]),
            poly(&[([0, 0, 1], 1.0)]),
            poly(&[([1, 0, 0], 1.0)]),
        ],
        2 => vec![
            poly(&[([1, 1, 0], 1.0)]),
            poly(&[([0, 1, 1], 1.0)]),
            poly(&[([0, 0, 2], 2.0), ([2, 0, 0], -1.0), ([0, 2, 0], -1.0)]),
            poly(&[([1, 0, 1], 1.0)]),
            poly(&[([2, 0, 0], 1.0), ([0, 2, 0], -1.0)]),
        ],
        3 => vec![
            poly(&[([2, 1, 0], 3.0), ([0, 3, 0], -1.0)]),
            poly(&[([1, 1, 1], 1.0)]),
            poly(&[([0, 1, 2], 4.0), ([2, 1, 0], -1.0), ([0, 3, 0], -1.0)]),
            poly(&[([0, 0, 3], 2.0), ([2, 0, 1], -3.0), ([0, 2, 1], -3.0)]),
            poly(&[([1, 0, 2], 4.0), ([3, 0, 0], -1.0), ([1, 2, 0], -1.0)]),
            poly(&[([2, 0, 1], 1.0), ([0, 2, 1], -1.0)]),
            poly(&[([3, 0, 0], 1.0), ([1, 2, 0], -3.0)]),
        ],
        4 => vec![
            poly(&[([3, 1, 0], 1.0), ([1, 3, 0], -1.0)]),
            poly(&[([2, 1, 1], 3.0), ([0, 3, 1], -1.0)]),
            poly(&[([1, 1, 2], 6.0), ([3, 1, 0], -1.0), ([1, 3, 0], -1.0)]),
            poly(&[([0, 1, 3], 4.0), ([2, 1, 1], -3.0), ([0, 3, 1], -3.0)]),
            poly(&[
                ([0, 0, 4], 8.0),
                ([2, 0, 2], -24.0),
                ([0, 2, 2], -24.0),
                ([4, 0, 0], 3.0),
                ([0, 4, 0], 3.0),
                ([2, 2, 0], 6.0),
            ]),
            poly(&[([1, 0, 3], 4.0), ([3, 0, 1], -3.0), ([1, 2, 1], -3.0)]),
            poly(&[
                ([2, 0, 2], 6.0),
                ([0, 2, 2], -6.0),
                ([4, 0, 0], -1.0),
                ([0, 4, 0], 1.0),
            ]),
            poly(&[([3, 0, 1], 1.0), ([1, 2, 1], -3.0)]),
            poly(&[([4, 0, 0], 1.0), ([2, 2, 0], -6.0), ([0, 4, 0], 1.0)]),
        ],
        _ => {
            return Err(GxtbError::InvalidInput(format!(
                "angular momentum l={angular_momentum} is outside 0..4"
            )));
        }
    })
}

fn poly(terms: &[([usize; 3], f64)]) -> Polynomial {
    let mut polynomial = BTreeMap::new();
    for (powers, coefficient) in terms {
        polynomial.insert(*powers, *coefficient);
    }
    polynomial
}

fn unit_polynomial() -> Polynomial {
    poly(&[([0, 0, 0], 1.0)])
}

fn multiply_by_linear(polynomial: &Polynomial, linear: [f64; 3]) -> Polynomial {
    let mut out = BTreeMap::new();
    for (powers, coefficient) in polynomial {
        for axis in 0..3 {
            if linear[axis] == 0.0 {
                continue;
            }
            let mut next = *powers;
            next[axis] += 1;
            *out.entry(next).or_insert(0.0) += coefficient * linear[axis];
        }
    }
    out
}

fn validate_cartesian_block(block: &Matrix, angular_a: usize, angular_b: usize) -> Result<()> {
    validate_supported_l(angular_a)?;
    validate_supported_l(angular_b)?;
    let expected_rows = cartesian_shell_size(angular_a);
    let expected_cols = cartesian_shell_size(angular_b);
    if block.nrows() != expected_rows || block.ncols() != expected_cols {
        return Err(GxtbError::DimensionMismatch {
            context: "Cartesian shell overlap block".to_string(),
            expected: format!("{expected_rows}x{expected_cols}"),
            actual: format!("{}x{}", block.nrows(), block.ncols()),
        });
    }
    Ok(())
}

pub fn validate_supported_l(angular_momentum: usize) -> Result<()> {
    if angular_momentum > 4 {
        return Err(GxtbError::InvalidInput(format!(
            "angular momentum l={angular_momentum} is outside 0..4"
        )));
    }
    Ok(())
}

fn normalized(vector: [f64; 3]) -> Result<[f64; 3]> {
    let norm = dot(vector, vector).sqrt();
    if norm <= 0.0 || !norm.is_finite() {
        return Err(GxtbError::InvalidInput(
            "diatomic frame requires a non-zero finite bond vector".to_string(),
        ));
    }
    Ok([vector[0] / norm, vector[1] / norm, vector[2] / norm])
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_block(rows: usize, cols: usize) -> Matrix {
        let mut data = Vec::with_capacity(rows * cols);
        for row in 0..rows {
            for col in 0..cols {
                data.push((row as f64 + 1.0) * 0.17 - (col as f64 + 1.0) * 0.09);
            }
        }
        Matrix::from_vec(rows, cols, data).unwrap()
    }

    #[test]
    fn spherical_rotation_is_unitary_for_d_and_f() {
        let frame = diatomic_frame([0.3, 0.5, 0.8]).unwrap();
        for l in [2usize, 3] {
            let rcart = cartesian_rotation_matrix(l, frame).unwrap();
            let rsph = spherical_rotation_from_cartesian_rotation(l, &rcart).unwrap();
            let nsph = 2 * l + 1;
            let prod = rsph.transpose().mul(&rsph).unwrap();
            let mut maxdev = 0.0_f64;
            for i in 0..nsph {
                for j in 0..nsph {
                    let expect = if i == j { 1.0 } else { 0.0 };
                    maxdev = maxdev.max((prod[(i, j)] - expect).abs());
                }
            }
            // The metric-consistent spherical rotation must be unitary for d/f
            // (the old Tᵀ·R·T form was non-unitary for the metric-orthonormal T,
            // which inflated the scaled d/f H0 overlap; see normalize_column_metric).
            assert!(
                maxdev < 1.0e-10,
                "l={l} spherical rotation not unitary: maxdev {maxdev:.3e}"
            );
        }
    }

    #[test]
    fn spherical_transform_supports_g_block_dimensions() {
        let transform = cartesian_to_spherical_transform(4).unwrap();
        assert_eq!(transform.nrows(), 15);
        assert_eq!(transform.ncols(), 9);
        // Each spherical column must have UNIT self-overlap w.r.t. the cartesian
        // angular metric (S_ii == 1), matching the g-xTB reference. Euclidean
        // column-norm == 1 only holds for single-cartesian sphericals; the
        // multi-cartesian sphericals (z^2, x^2-y^2, g analogs) require metric
        // normalization (the previous Euclidean assertion was incorrect).
        let cartesian = cartesian_angular_tuples(4);
        for col in 0..transform.ncols() {
            let mut metric = 0.0;
            for i in 0..transform.nrows() {
                for j in 0..transform.nrows() {
                    metric += transform[(i, col)]
                        * transform[(j, col)]
                        * cartesian_angular_overlap(cartesian[i], cartesian[j]);
                }
            }
            assert!((metric - 1.0).abs() < 1.0e-12);
        }
    }

    #[test]
    fn unit_scaling_z_frame_matches_direct_spherical_projection() {
        let block = sample_block(cartesian_shell_size(4), cartesian_shell_size(4));
        let direct = spherical_overlap_from_cartesian(&block, 4, 4).unwrap();
        let framed = diatomic_frame_scaled_overlap(
            &block,
            4,
            4,
            [0.0, 0.0, 2.0],
            DiatomicChannelScales::default(),
        )
        .unwrap();
        assert!(framed.sub(&direct).unwrap().max_abs() < 1.0e-12);
    }

    #[test]
    fn diatomic_frame_scaling_supports_f_g_blocks() {
        let block = sample_block(cartesian_shell_size(3), cartesian_shell_size(4));
        let scaled = diatomic_frame_scaled_overlap(
            &block,
            3,
            4,
            [0.3, -0.5, 1.2],
            DiatomicChannelScales {
                sigma: 1.1,
                pi: 0.9,
                delta: 1.2,
                phi: 0.8,
                gamma: 1.4,
            },
        )
        .unwrap();
        assert_eq!(scaled.nrows(), 7);
        assert_eq!(scaled.ncols(), 9);
        assert!(scaled.data().iter().all(|value| value.is_finite()));
        assert!(scaled.max_abs() > 0.0);
    }
}
