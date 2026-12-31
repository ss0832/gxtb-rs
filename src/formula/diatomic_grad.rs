// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.

use crate::error::Result;
use crate::formula::diatomic::{
    DiatomicChannelScales, cartesian_angular_tuples, diatomic_frame_scaled_overlap,
    spherical_overlap_from_cartesian,
};
#[cfg(test)]
use crate::formula::diatomic::{
    reference_diatomic_frame_scale, reference_harmonic_transform_derivatives, shell_full_offset,
    spherical_shell_size,
};
use crate::formula::diatomic_projectors::channel_projectors;
use crate::matrix::Matrix;
use std::collections::BTreeMap;

pub fn diatomic_frame_derivatives(bond: [f64; 3]) -> Result<([[f64; 3]; 3], [[[f64; 3]; 3]; 3])> {
    let r2 = bond[0] * bond[0] + bond[1] * bond[1] + bond[2] * bond[2];
    let r = r2.sqrt();
    let z_axis = [bond[0] / r, bond[1] / r, bond[2] / r];

    let mut dz_db = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            let delta = if i == j { 1.0 } else { 0.0 };
            dz_db[i][j] = (delta - z_axis[i] * z_axis[j]) / r;
        }
    }

    let trial = if z_axis[0].abs() < 0.9 {
        [1.0, 0.0, 0.0]
    } else {
        [0.0, 1.0, 0.0]
    };

    let cross_z_trial = [
        z_axis[1] * trial[2] - z_axis[2] * trial[1],
        z_axis[2] * trial[0] - z_axis[0] * trial[2],
        z_axis[0] * trial[1] - z_axis[1] * trial[0],
    ];
    let mut dcross_db = [[0.0; 3]; 3];
    for j in 0..3 {
        dcross_db[0][j] = dz_db[1][j] * trial[2] - dz_db[2][j] * trial[1];
        dcross_db[1][j] = dz_db[2][j] * trial[0] - dz_db[0][j] * trial[2];
        dcross_db[2][j] = dz_db[0][j] * trial[1] - dz_db[1][j] * trial[0];
    }

    let v_norm = (cross_z_trial[0] * cross_z_trial[0]
        + cross_z_trial[1] * cross_z_trial[1]
        + cross_z_trial[2] * cross_z_trial[2])
        .sqrt();
    let y_axis = [
        cross_z_trial[0] / v_norm,
        cross_z_trial[1] / v_norm,
        cross_z_trial[2] / v_norm,
    ];

    let mut dy_db = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            let mut dot = 0.0;
            for k in 0..3 {
                dot += y_axis[k] * dcross_db[k][j];
            }
            dy_db[i][j] = (dcross_db[i][j] - y_axis[i] * dot) / v_norm;
        }
    }

    let x_axis = [
        y_axis[1] * z_axis[2] - y_axis[2] * z_axis[1],
        y_axis[2] * z_axis[0] - y_axis[0] * z_axis[2],
        y_axis[0] * z_axis[1] - y_axis[1] * z_axis[0],
    ];

    let mut dx_db = [[0.0; 3]; 3];
    for j in 0..3 {
        dx_db[0][j] = dy_db[1][j] * z_axis[2] + y_axis[1] * dz_db[2][j]
            - dy_db[2][j] * z_axis[1]
            - y_axis[2] * dz_db[1][j];
        dx_db[1][j] = dy_db[2][j] * z_axis[0] + y_axis[2] * dz_db[0][j]
            - dy_db[0][j] * z_axis[2]
            - y_axis[0] * dz_db[2][j];
        dx_db[2][j] = dy_db[0][j] * z_axis[1] + y_axis[0] * dz_db[1][j]
            - dy_db[1][j] * z_axis[0]
            - y_axis[1] * dz_db[0][j];
    }

    let axes = [x_axis, y_axis, z_axis];
    let mut d_axes = [[[0.0; 3]; 3]; 3];
    d_axes[0] = dx_db;
    d_axes[1] = dy_db;
    d_axes[2] = dz_db;

    Ok((axes, d_axes))
}

type DualPolynomial = BTreeMap<[usize; 3], [f64; 4]>;

fn unit_dual_polynomial() -> DualPolynomial {
    let mut p = BTreeMap::new();
    p.insert([0, 0, 0], [1.0, 0.0, 0.0, 0.0]);
    p
}

fn multiply_by_dual_linear(
    polynomial: &DualPolynomial,
    linear_val: [f64; 3],
    linear_deriv: [[f64; 3]; 3],
) -> DualPolynomial {
    let mut out = BTreeMap::new();
    for (powers, dual) in polynomial {
        let v = dual[0];
        let dv = [dual[1], dual[2], dual[3]];
        for axis in 0..3 {
            let lv = linear_val[axis];
            let dlv = [
                linear_deriv[axis][0],
                linear_deriv[axis][1],
                linear_deriv[axis][2],
            ];

            let mut next = *powers;
            next[axis] += 1;

            let entry = out.entry(next).or_insert([0.0; 4]);
            entry[0] += v * lv;
            entry[1] += dv[0] * lv + v * dlv[0];
            entry[2] += dv[1] * lv + v * dlv[1];
            entry[3] += dv[2] * lv + v * dlv[2];
        }
    }
    out
}

pub fn cartesian_rotation_matrix_derivs(
    angular_momentum: usize,
    local_axes: [[f64; 3]; 3],
    d_local_axes: [[[f64; 3]; 3]; 3],
) -> Result<(Matrix, [Matrix; 3])> {
    crate::formula::diatomic::validate_supported_l(angular_momentum)?;
    let cartesian = cartesian_angular_tuples(angular_momentum);
    let mut row_by_power = BTreeMap::new();
    for (row, powers) in cartesian.iter().enumerate() {
        row_by_power.insert(*powers, row);
    }

    let mut matrix = Matrix::zeros(cartesian.len(), cartesian.len());
    let mut d_matrix = [
        Matrix::zeros(cartesian.len(), cartesian.len()),
        Matrix::zeros(cartesian.len(), cartesian.len()),
        Matrix::zeros(cartesian.len(), cartesian.len()),
    ];

    for (column, powers) in cartesian.iter().enumerate() {
        let mut polynomial = unit_dual_polynomial();
        for (axis, power) in powers.iter().enumerate() {
            let linear_val = local_axes[axis];
            let linear_deriv = d_local_axes[axis];
            for _ in 0..*power {
                polynomial = multiply_by_dual_linear(&polynomial, linear_val, linear_deriv);
            }
        }
        for (global_powers, dual) in polynomial {
            if let Some(&row) = row_by_power.get(&global_powers) {
                matrix[(row, column)] = dual[0];
                d_matrix[0][(row, column)] = dual[1];
                d_matrix[1][(row, column)] = dual[2];
                d_matrix[2][(row, column)] = dual[3];
            }
        }
    }
    Ok((matrix, d_matrix))
}
/// Differentiate the gauge-invariant channel projectors at every orientation.
/// No azimuth, polar-axis threshold or derivative of a chosen frame enters
/// the production gradient. The value still uses the unchanged value builder.
pub fn diatomic_frame_scaled_overlap_derivs(
    cartesian_overlap: &Matrix,
    d_cartesian_overlap: &[Matrix; 3],
    angular_a: usize,
    angular_b: usize,
    bond: [f64; 3],
    scales: DiatomicChannelScales,
) -> Result<(Matrix, [Matrix; 3])> {
    scaled_overlap_derivs_projector(
        cartesian_overlap,
        d_cartesian_overlap,
        angular_a,
        angular_b,
        bond,
        scales,
    )
}

/// The gauge-free derivative. The diatomic frame's azimuth is gauge-arbitrary on
/// the axis, so the transform `T` is discontinuous across it even though the
/// physical scaled overlap `S~ = T^T·(K∘(T·S·T^T))·T` is gauge-invariant.
/// Differentiate the channel-projector form instead (EXACT: the
/// sigma/pi/delta projectors are POLYNOMIAL in `u = bond/r`, smooth through the
/// axis; see [`crate::formula::diatomic_projectors`]):
///   `dS~ = dS + Σ_c (k_c − 1) [dP_L S P_R + P_L dS P_R + P_L S dP_R]`.
fn scaled_overlap_derivs_projector(
    cartesian_overlap: &Matrix,
    d_cartesian_overlap: &[Matrix; 3],
    angular_a: usize,
    angular_b: usize,
    bond: [f64; 3],
    scales: DiatomicChannelScales,
) -> Result<(Matrix, [Matrix; 3])> {
    let overlap =
        diatomic_frame_scaled_overlap(cartesian_overlap, angular_a, angular_b, bond, scales)?;
    let spherical = spherical_overlap_from_cartesian(cartesian_overlap, angular_a, angular_b)?;
    let mut d_overlap = [
        spherical_overlap_from_cartesian(&d_cartesian_overlap[0], angular_a, angular_b)?,
        spherical_overlap_from_cartesian(&d_cartesian_overlap[1], angular_a, angular_b)?,
        spherical_overlap_from_cartesian(&d_cartesian_overlap[2], angular_a, angular_b)?,
    ];
    if scales.is_unit() {
        return Ok((overlap, d_overlap));
    }
    if let (Some(proj_a), Some(proj_b)) = (
        channel_projectors(angular_a, bond),
        channel_projectors(angular_b, bond),
    ) {
        let raw_d = d_overlap.clone();
        let k = [scales.sigma, scales.pi, scales.delta];
        for (axis, d_out) in d_overlap.iter_mut().enumerate() {
            for c in 0..3 {
                let w = k[c] - 1.0;
                if w == 0.0 {
                    continue;
                }
                let mut term = proj_a[c].grad[axis]
                    .mul(&spherical)?
                    .mul(&proj_b[c].value)?;
                term.add_assign(&proj_a[c].value.mul(&raw_d[axis])?.mul(&proj_b[c].value)?)?;
                term.add_assign(
                    &proj_a[c]
                        .value
                        .mul(&spherical)?
                        .mul(&proj_b[c].grad[axis])?,
                )?;
                d_out.add_scaled_assign(&term, w)?;
            }
        }
    }
    // (l >= 3 on either side => no channel term: the raw spherical derivative
    // already IS the scaled derivative.)
    Ok((overlap, d_overlap))
}

/// Historical transform derivative, retained only as a test oracle away
/// from its polar singularity. Never used by production scaled derivatives.
#[cfg(test)]
fn scaled_overlap_derivs_transform(
    cartesian_overlap: &Matrix,
    d_cartesian_overlap: &[Matrix; 3],
    angular_a: usize,
    angular_b: usize,
    bond: [f64; 3],
    scales: DiatomicChannelScales,
) -> Result<(Matrix, [Matrix; 3])> {
    let overlap =
        diatomic_frame_scaled_overlap(cartesian_overlap, angular_a, angular_b, bond, scales)?;
    let rows = spherical_shell_size(angular_a);
    let cols = spherical_shell_size(angular_b);
    let mut d_overlap = [
        Matrix::zeros(rows, cols),
        Matrix::zeros(rows, cols),
        Matrix::zeros(rows, cols),
    ];

    let spherical = spherical_overlap_from_cartesian(cartesian_overlap, angular_a, angular_b)?;
    for j in 0..3 {
        d_overlap[j] =
            spherical_overlap_from_cartesian(&d_cartesian_overlap[j], angular_a, angular_b)?;
    }
    if scales.is_unit() {
        return Ok((overlap, d_overlap));
    }

    let maxl = angular_a.max(angular_b);
    let (transform, d_transform) = reference_harmonic_transform_derivatives(maxl, bond)?;
    let offset_a = shell_full_offset(angular_a);
    let offset_b = shell_full_offset(angular_b);
    let rot_a = submatrix(&transform, offset_a, offset_a, rows, rows);
    let rot_b = submatrix(&transform, offset_b, offset_b, cols, cols);
    let mut local = rot_a.transpose().mul(&spherical)?.mul(&rot_b)?;
    apply_reference_diatomic_scale(&mut local, angular_a, angular_b, offset_a, offset_b, scales);

    for axis in 0..3 {
        let d_rot_a = submatrix(&d_transform[axis], offset_a, offset_a, rows, rows);
        let d_rot_b = submatrix(&d_transform[axis], offset_b, offset_b, cols, cols);
        let d_spherical =
            spherical_overlap_from_cartesian(&d_cartesian_overlap[axis], angular_a, angular_b)?;
        let mut d_local = d_rot_a.transpose().mul(&spherical)?.mul(&rot_b)?;
        d_local.add_assign(&rot_a.transpose().mul(&d_spherical)?.mul(&rot_b)?)?;
        d_local.add_assign(&rot_a.transpose().mul(&spherical)?.mul(&d_rot_b)?)?;
        apply_reference_diatomic_scale(
            &mut d_local,
            angular_a,
            angular_b,
            offset_a,
            offset_b,
            scales,
        );

        let mut global_derivative = d_rot_a.mul(&local)?.mul(&rot_b.transpose())?;
        global_derivative.add_assign(&rot_a.mul(&d_local)?.mul(&rot_b.transpose())?)?;
        global_derivative.add_assign(&rot_a.mul(&local)?.mul(&d_rot_b.transpose())?)?;
        d_overlap[axis] = global_derivative;
    }

    Ok((overlap, d_overlap))
}

#[cfg(test)]
fn submatrix(matrix: &Matrix, row0: usize, col0: usize, rows: usize, cols: usize) -> Matrix {
    let mut out = Matrix::zeros(rows, cols);
    for row in 0..rows {
        for col in 0..cols {
            out[(row, col)] = matrix[(row0 + row, col0 + col)];
        }
    }
    out
}

#[cfg(test)]
fn apply_reference_diatomic_scale(
    block: &mut Matrix,
    angular_a: usize,
    angular_b: usize,
    offset_a: usize,
    offset_b: usize,
    scales: DiatomicChannelScales,
) {
    for row in 0..block.nrows() {
        let full_row = offset_a + row;
        for col in 0..block.ncols() {
            let full_col = offset_b + col;
            block[(row, col)] *=
                reference_diatomic_frame_scale(full_row, full_col, angular_a, angular_b, scales);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::formula::diatomic::{
        cartesian_rotation_matrix, diatomic_frame_scaled_overlap, reference_harmonic_transform,
        reference_harmonic_transform_derivatives_fd, spherical_rotation_from_cartesian_rotation,
    };
    use crate::integrals::{cartesian_overlap_block_derivs_wrt_a, contracted_functions};

    fn test_scales() -> DiatomicChannelScales {
        DiatomicChannelScales {
            sigma: 1.35,
            pi: 0.72,
            delta: 1.6,
            phi: 1.0,
            gamma: 1.0,
        }
    }

    /// The z-aligned production fixtures for the projector derivative: an
    /// N2-like diatomic p|p bond, a CO2-like p|d bond pointing DOWN the axis
    /// (the cost = -1 sheet), a long axis-aligned periodic-image d|d pair, and
    /// an s|p pair (one-sided transform).
    fn axis_fixtures() -> [([f64; 3], usize, usize, &'static str); 4] {
        [
            ([0.0, 0.0, 2.074], 1, 1, "N2-like p|p"),
            ([0.0, 0.0, -2.196], 1, 2, "CO2-like p|d (-z)"),
            ([0.0, 0.0, 4.6], 2, 2, "periodic-image d|d"),
            ([0.0, 0.0, 2.4], 0, 1, "s|p"),
        ]
    }

    /// Public derivative against differences of actual value integrals, all
    /// supported shell pairs, both poles, former thresholds and general bonds.
    /// Bars fixed before running: Richardson 2e-8*(1+max|derivative|).
    #[test]
    fn projector_derivative_matches_values_at_all_orientations() {
        let mut bonds = vec![[2.3, 0., 0.], [0., -2.3, 0.], [0.7, -1.2, 1.8]];
        for sign in [-1.0, 1.0] {
            for sine in [0.0_f64, 1e-12, 1e-9, 1e-8, 1e-4, 1e-2, 0.1, 0.6] {
                bonds.push([
                    2.3 * sine * 0.6,
                    2.3 * sine * 0.8,
                    sign * 2.3 * (1.0 - sine * sine).sqrt(),
                ]);
            }
        }
        for la in 0..=4 {
            for lb in 0..=4 {
                for &bond in &bonds {
                    let (cart, dcart) = pair_blocks(la, lb, bond);
                    let (value, derivative) = diatomic_frame_scaled_overlap_derivs(
                        &cart,
                        &dcart,
                        la,
                        lb,
                        bond,
                        test_scales(),
                    )
                    .unwrap();
                    let original =
                        diatomic_frame_scaled_overlap(&cart, la, lb, bond, test_scales()).unwrap();
                    assert_eq!(
                        value.data().iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                        original
                            .data()
                            .iter()
                            .map(|x| x.to_bits())
                            .collect::<Vec<_>>()
                    );
                    for axis in 0..3 {
                        let fd = |step: f64| {
                            let block = |delta: f64| {
                                let mut b = bond;
                                b[axis] += delta;
                                let (c, _) = pair_blocks(la, lb, b);
                                diatomic_frame_scaled_overlap(&c, la, lb, b, test_scales()).unwrap()
                            };
                            block(step).sub(&block(-step)).unwrap().scaled(0.5 / step)
                        };
                        let coarse = fd(2e-3);
                        let fine = fd(1e-3);
                        let richardson = fine.scaled(4.0).sub(&coarse).unwrap().scaled(1.0 / 3.0);
                        let error = derivative[axis].sub(&richardson).unwrap().max_abs();
                        assert!(
                            error < 2e-8 * (1.0 + derivative[axis].max_abs()),
                            "l={la}|{lb} bond={bond:?} axis={axis} error={error:e}"
                        );
                    }
                }
            }
        }
    }

    /// Historical transform comparison (not a production branch selector). Bars
    /// registered before the first
    /// run: at and above `sin(theta) = 1e-2` the transform branch
    /// agrees with the exact projector branch to 1e-11 of the derivative scale
    /// (so the switch costs nothing); and the transform degrades toward the
    /// axis (non-vacuity: worse than 1e-6 at `sin θ = 1e-9`, the regime the
    /// former `1e-10` threshold left on the transform). The whole table is
    /// printed.
    #[test]
    fn the_projector_and_transform_branches_agree_away_from_the_axis() {
        let scales = test_scales();
        let mut near_axis_error = 0.0_f64;
        for (la, lb) in [(1usize, 1usize), (1, 2), (2, 2), (2, 1)] {
            for k in 1..=9 {
                let s = 10f64.powi(-k);
                let c = (1.0 - s * s).sqrt();
                let phi = 0.7_f64;
                let bond = [2.3 * s * phi.cos(), 2.3 * s * phi.sin(), 2.3 * c];
                let (cart, dcart) = pair_blocks(la, lb, bond);
                let (_, exact) =
                    scaled_overlap_derivs_projector(&cart, &dcart, la, lb, bond, scales).unwrap();
                let (_, transform) =
                    scaled_overlap_derivs_transform(&cart, &dcart, la, lb, bond, scales).unwrap();
                let scale = exact
                    .iter()
                    .flat_map(|m| m.data().iter())
                    .fold(0.0_f64, |a, v| a.max(v.abs()));
                let error = exact
                    .iter()
                    .zip(&transform)
                    .flat_map(|(e, t)| e.data().iter().zip(t.data().iter()))
                    .fold(0.0_f64, |a, (e, t)| a.max((e - t).abs()))
                    / scale;
                println!(
                    "la={la} lb={lb} sin(theta)=1e-{k}: |transform - projector| / scale = {error:.3e}"
                );
                if s >= 1e-2 {
                    assert!(error <= 1e-11, "la={la} lb={lb} sin={s:e}: {error:e}");
                }
                if k == 9 {
                    near_axis_error = near_axis_error.max(error);
                }
            }
        }
        assert!(
            near_axis_error > 1e-6,
            "the transform branch should degrade near the axis: {near_axis_error:e}"
        );
    }

    fn pair_blocks(la: usize, lb: usize, bond: [f64; 3]) -> (Matrix, [Matrix; 3]) {
        let center_a = [0.3, -0.2, 0.5];
        let center_b = [
            center_a[0] - bond[0],
            center_a[1] - bond[1],
            center_a[2] - bond[2],
        ];
        let lf = contracted_functions(la, center_a, &[0.9, 0.35], &[0.6, 0.5]);
        let rf = contracted_functions(lb, center_b, &[1.1, 0.28], &[0.7, 0.4]);
        cartesian_overlap_block_derivs_wrt_a(&lf, &rf).unwrap()
    }

    /// The OLD axis-parallel production computation, reconstructed verbatim:
    /// the generic-branch transform sandwich fed with the historical central
    /// difference of the harmonic transform (test-only
    /// [`reference_harmonic_transform_derivatives_fd`]; production step was
    /// `1e-6`).
    fn scaled_derivs_via_transform_fd(
        cartesian_overlap: &Matrix,
        d_cartesian_overlap: &[Matrix; 3],
        angular_a: usize,
        angular_b: usize,
        bond: [f64; 3],
        scales: DiatomicChannelScales,
        step: f64,
    ) -> Result<[Matrix; 3]> {
        let rows = spherical_shell_size(angular_a);
        let cols = spherical_shell_size(angular_b);
        let spherical = spherical_overlap_from_cartesian(cartesian_overlap, angular_a, angular_b)?;
        let maxl = angular_a.max(angular_b);
        let transform = reference_harmonic_transform(maxl, bond)?;
        let d_transform = reference_harmonic_transform_derivatives_fd(maxl, bond, step)?;
        let offset_a = shell_full_offset(angular_a);
        let offset_b = shell_full_offset(angular_b);
        let rot_a = submatrix(&transform, offset_a, offset_a, rows, rows);
        let rot_b = submatrix(&transform, offset_b, offset_b, cols, cols);
        let mut local = rot_a.transpose().mul(&spherical)?.mul(&rot_b)?;
        apply_reference_diatomic_scale(
            &mut local, angular_a, angular_b, offset_a, offset_b, scales,
        );

        let mut d_overlap = [
            Matrix::zeros(rows, cols),
            Matrix::zeros(rows, cols),
            Matrix::zeros(rows, cols),
        ];
        for axis in 0..3 {
            let d_rot_a = submatrix(&d_transform[axis], offset_a, offset_a, rows, rows);
            let d_rot_b = submatrix(&d_transform[axis], offset_b, offset_b, cols, cols);
            let d_spherical =
                spherical_overlap_from_cartesian(&d_cartesian_overlap[axis], angular_a, angular_b)?;
            let mut d_local = d_rot_a.transpose().mul(&spherical)?.mul(&rot_b)?;
            d_local.add_assign(&rot_a.transpose().mul(&d_spherical)?.mul(&rot_b)?)?;
            d_local.add_assign(&rot_a.transpose().mul(&spherical)?.mul(&d_rot_b)?)?;
            apply_reference_diatomic_scale(
                &mut d_local,
                angular_a,
                angular_b,
                offset_a,
                offset_b,
                scales,
            );
            let mut global = d_rot_a.mul(&local)?.mul(&rot_b.transpose())?;
            global.add_assign(&rot_a.mul(&d_local)?.mul(&rot_b.transpose())?)?;
            global.add_assign(&rot_a.mul(&local)?.mul(&d_rot_b.transpose())?)?;
            d_overlap[axis] = global;
        }
        Ok(d_overlap)
    }

    /// Central difference of the assembled GAUGE-INVARIANT scaled block itself
    /// (value blocks at displaced bonds, Cartesian overlap linearized with its
    /// own analytic derivative) — the FD reference that provably converges to
    /// the exact derivative even on the axis.
    fn invariant_fd_derivs(
        cartesian_overlap: &Matrix,
        d_cartesian_overlap: &[Matrix; 3],
        angular_a: usize,
        angular_b: usize,
        bond: [f64; 3],
        scales: DiatomicChannelScales,
        step: f64,
    ) -> [Matrix; 3] {
        std::array::from_fn(|axis| {
            let mut bond_plus = bond;
            bond_plus[axis] += step;
            let mut bond_minus = bond;
            bond_minus[axis] -= step;
            let mut cart_plus = cartesian_overlap.clone();
            cart_plus
                .add_scaled_assign(&d_cartesian_overlap[axis], step)
                .unwrap();
            let mut cart_minus = cartesian_overlap.clone();
            cart_minus
                .add_scaled_assign(&d_cartesian_overlap[axis], -step)
                .unwrap();
            let s_plus =
                diatomic_frame_scaled_overlap(&cart_plus, angular_a, angular_b, bond_plus, scales)
                    .unwrap();
            let s_minus = diatomic_frame_scaled_overlap(
                &cart_minus,
                angular_a,
                angular_b,
                bond_minus,
                scales,
            )
            .unwrap();
            let mut fd = s_plus.sub(&s_minus).unwrap();
            for i in 0..fd.nrows() {
                for j in 0..fd.ncols() {
                    fd[(i, j)] /= 2.0 * step;
                }
            }
            fd
        })
    }

    fn worst_dev(analytic: &[Matrix; 3], reference: &[Matrix; 3]) -> f64 {
        let mut worst = 0.0_f64;
        for axis in 0..3 {
            for i in 0..analytic[axis].nrows() {
                for j in 0..analytic[axis].ncols() {
                    worst = worst.max((analytic[axis][(i, j)] - reference[axis][(i, j)]).abs());
                }
            }
        }
        worst
    }

    /// GATE (i): on z-aligned fixtures the exact projector derivative is the
    /// step→0 limit of the central difference of the assembled GAUGE-INVARIANT
    /// scaled block — O(step²), each decade of step buys two digits until the
    /// FD roundoff floor (measured: 5.2e-10 → 5.2e-12 for steps
    /// 1e-3 → 1e-4 on the N2-like fixture, floor ~2e-12 at 1e-5).
    ///
    /// The HISTORICAL axis-parallel fallback (the transform-FD sandwich,
    /// production step 1e-6) is measured alongside — and it does NOT converge
    /// to the analytic derivative at ANY step: the transform's azimuth gauge
    /// jumps by π across the axis, so its central difference carries an
    /// O(1/step) gauge-rotation component. Measured: the sandwich
    /// error DIVERGES as 1/step for p|p, p|d and d|d (8.3e2 at 1e-3 → 8.3e5
    /// at the production step 1e-6 on the N2-like fixture), and is a
    /// step-INDEPENDENT 1.45e-1 for s|p (there the 1/step parts cancel but an
    /// O(1) gauge offset remains). Had production ever reached that fallback
    /// it would have returned undefined values; it was unreachable only because
    /// `diatomic_frame_scaled_overlap_derivs` uses projectors at every orientation
    /// (wider than the fallback's `1e-14` gate) first. The gross-error
    /// assertion pins that finding — and why the fallback is now a typed
    /// refusal instead of an "analytic limit of the FD".
    #[test]
    fn axis_parallel_analytic_derivative_is_the_invariant_fd_limit() {
        let scales = test_scales();
        for (bond, la, lb, label) in axis_fixtures() {
            let (cart, dcart) = pair_blocks(la, lb, bond);
            let (_, analytic) =
                diatomic_frame_scaled_overlap_derivs(&cart, &dcart, la, lb, bond, scales).unwrap();

            let steps = [1.0e-3, 1.0e-4, 1.0e-5, 1.0e-6];
            let mut invariant_devs = [0.0_f64; 4];
            let mut historical_devs = [0.0_f64; 4];
            for (k, &step) in steps.iter().enumerate() {
                let inv = invariant_fd_derivs(&cart, &dcart, la, lb, bond, scales, step);
                let old = scaled_derivs_via_transform_fd(&cart, &dcart, la, lb, bond, scales, step)
                    .unwrap();
                invariant_devs[k] = worst_dev(&analytic, &inv);
                historical_devs[k] = worst_dev(&analytic, &old);
                eprintln!(
                    "{label}: step {step:.0e}: invariant FD dev {:.3e}, historical \
                     transform-FD branch dev {:.3e}",
                    invariant_devs[k], historical_devs[k]
                );
            }
            // O(step²): one decade of step buys two digits, asserted with a
            // factor-2 slack unless the coarse step already sits at the FD
            // roundoff floor (s|p starts at 1.7e-14). NaN-safe: a NaN
            // comparison fails the gate.
            assert!(
                invariant_devs[1] < (invariant_devs[0] * 2.0e-2).max(5.0e-13),
                "{label}: invariant FD does not converge O(step²) toward the analytic \
                 derivative ({:.3e} at 1e-3 -> {:.3e} at 1e-4)",
                invariant_devs[0],
                invariant_devs[1]
            );
            let best = invariant_devs.iter().copied().fold(f64::INFINITY, f64::min);
            assert!(
                best < 1.0e-10,
                "{label}: invariant FD floor vs analytic: {best:.3e}"
            );

            // The historical fallback's gauge failure (see the test doc): at
            // its production step it is grossly wrong on every fixture
            // (measured 1.45e-1 .. 1.1e6), while the analytic value above sits
            // within 1e-10 of the invariant FD limit.
            assert!(
                historical_devs[3] > 1.0e-2,
                "{label}: the historical transform-FD branch unexpectedly agrees at the \
                 production step ({:.3e}) — if this is real, the gauge-failure \
                 documentation above is stale",
                historical_devs[3]
            );
        }
    }

    /// GATE (ii), the key physics gate — NO finite differences anywhere:
    /// rotating a z-aligned pair by a few degrees sends it down the GENERIC
    /// projector derivative at the rotated bond; mapping it back with
    /// the code's own spherical rotation matrices must reproduce the
    /// unrotated channel-projector result to ~1e-10:
    ///
    /// `dS~'/db'_alpha |_(b'=Rb) = D_a [ sum_beta R_(alpha beta) dS~/db_beta ] D_b^T`.
    #[test]
    fn axis_parallel_branch_is_rotationally_covariant_with_the_generic_branch() {
        let scales = test_scales();
        // 4 deg about y then 3 deg about x: enough tilt for a well-conditioned
        // general orientation, small enough to stay "a few degrees". The pure pi
        // rotation maps the +z fixture onto the -z sheet, cross-checking the
        // two axis-parallel sheets against each other.
        let angles = [(4.0_f64, 3.0_f64), (25.0, -10.0), (180.0, 0.0)];
        for (about_y, about_x) in angles {
            let rotation = compose_rotation(about_y.to_radians(), about_x.to_radians());
            for (bond, la, lb, label) in axis_fixtures() {
                let center_a = [0.3, -0.2, 0.5];
                let center_b = [
                    center_a[0] - bond[0],
                    center_a[1] - bond[1],
                    center_a[2] - bond[2],
                ];
                let rot_a_center = rotate(&rotation, center_a);
                let rot_b_center = rotate(&rotation, center_b);
                let bond_rot = rotate(&rotation, bond);

                let lf0 = contracted_functions(la, center_a, &[0.9, 0.35], &[0.6, 0.5]);
                let rf0 = contracted_functions(lb, center_b, &[1.1, 0.28], &[0.7, 0.4]);
                let (cart0, dcart0) = cartesian_overlap_block_derivs_wrt_a(&lf0, &rf0).unwrap();
                let lf1 = contracted_functions(la, rot_a_center, &[0.9, 0.35], &[0.6, 0.5]);
                let rf1 = contracted_functions(lb, rot_b_center, &[1.1, 0.28], &[0.7, 0.4]);
                let (cart1, dcart1) = cartesian_overlap_block_derivs_wrt_a(&lf1, &rf1).unwrap();

                let (s0, d0) =
                    diatomic_frame_scaled_overlap_derivs(&cart0, &dcart0, la, lb, bond, scales)
                        .unwrap();
                let (s1, d1) =
                    diatomic_frame_scaled_overlap_derivs(&cart1, &dcart1, la, lb, bond_rot, scales)
                        .unwrap();

                let wig_a = spherical_representation(la, &rotation);
                let wig_b = spherical_representation(lb, &rotation);

                // Convention self-check on the VALUE blocks first: the scaled
                // block itself must be covariant to roundoff, which pins the
                // Wigner-side convention before any derivative is compared.
                let mapped_value = wig_a.mul(&s0).unwrap().mul(&wig_b.transpose()).unwrap();
                let value_dev = mapped_value.sub(&s1).unwrap().max_abs();
                assert!(
                    value_dev < 1.0e-12,
                    "{label} ({about_y} deg): scaled VALUE block not covariant: {value_dev:.3e}"
                );

                let mut worst = 0.0_f64;
                for alpha in 0..3 {
                    let mut combined = Matrix::zeros(d0[0].nrows(), d0[0].ncols());
                    for (beta, d0_beta) in d0.iter().enumerate() {
                        combined
                            .add_scaled_assign(d0_beta, rotation[alpha][beta])
                            .unwrap();
                    }
                    let mapped = wig_a
                        .mul(&combined)
                        .unwrap()
                        .mul(&wig_b.transpose())
                        .unwrap();
                    worst = worst.max(mapped.sub(&d1[alpha]).unwrap().max_abs());
                }
                eprintln!(
                    "covariance {label} ({about_y}/{about_x} deg): value dev {value_dev:.3e}, \
                     derivative dev {worst:.3e}"
                );
                assert!(
                    worst <= 1.0e-10,
                    "{label} ({about_y}/{about_x} deg): axis-parallel branch is not rotationally \
                     covariant with the generic branch: {worst:.3e}"
                );
            }
        }
    }

    fn compose_rotation(about_y: f64, about_x: f64) -> [[f64; 3]; 3] {
        let (cy, sy) = (about_y.cos(), about_y.sin());
        let (cx, sx) = (about_x.cos(), about_x.sin());
        let ry = [[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]];
        let rx = [[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]];
        let mut out = [[0.0; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                for (k, ry_row) in ry.iter().enumerate() {
                    out[i][j] += rx[i][k] * ry_row[j];
                }
            }
        }
        out
    }

    fn rotate(rotation: &[[f64; 3]; 3], vector: [f64; 3]) -> [f64; 3] {
        std::array::from_fn(|i| {
            rotation[i][0] * vector[0] + rotation[i][1] * vector[1] + rotation[i][2] * vector[2]
        })
    }

    /// The spherical (Wigner) representation `D_l` of the ACTIVE rotation,
    /// built from the code's own Cartesian-rotation machinery: with the local
    /// axes set to the COLUMNS of `R` (the images of the lab basis vectors),
    /// lab-frame blocks of the rotated geometry satisfy `S' = D_a S D_b^T`
    /// (asserted per-test on the value blocks before any derivative is
    /// compared, so a convention drift cannot silently pass).
    fn spherical_representation(l: usize, rotation: &[[f64; 3]; 3]) -> Matrix {
        let axes: [[f64; 3]; 3] = std::array::from_fn(|i| std::array::from_fn(|j| rotation[j][i]));
        let rcart = cartesian_rotation_matrix(l, axes).unwrap();
        spherical_rotation_from_cartesian_rotation(l, &rcart).unwrap()
    }
}
