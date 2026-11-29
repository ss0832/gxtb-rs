// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Directional effective masses of a two-orbital real-hopping crystal.

use std::f64::consts::TAU;

use gxtb_rs::dfpt::dk_sternheimer::BlochImages;
use gxtb_rs::dfpt::effective_mass::{
    LINEAR_SPLITTING_FLOOR, MASS_DEGENERACY_TOLERANCE, effective_mass_at,
};
use gxtb_rs::matrix::Matrix;

const CENTER: [f64; 3] = [0.25, 0.0, 0.0];
const STEPS: [f64; 4] = [0.04, 0.02, 0.01, 0.005]; // Cartesian inverse bohr.

/// At kx = pi/2 the Hamiltonian is scalar. Along x its scalar dispersion is
/// (1+cos(2kx))/4 + 0.2*cos(kx), and its imaginary off-diagonal splitting
/// is 0.075*(sin(kx)+sin(3kx)). The y curvature is diagonal;
/// z has a negative scalar curvature. A linear y splitting can be added.
fn crystal(angle: f64, shift_orbital: bool, y_curvature: [f64; 2], y_slope: f64) -> BlochImages {
    let replication = [11, 3, 3];
    let count = replication.iter().product();
    let mut fock = vec![Matrix::zeros(2, 2); count];
    let mut overlap = vec![Matrix::zeros(2, 2); count];
    overlap[0][(0, 0)] = 1.0;
    overlap[0][(1, 1)] = 1.0;
    let (sin, cos) = angle.sin_cos();
    let rotation = [[cos, -sin], [sin, cos]];
    let mut add = |translation: [i32; 3], block: [[f64; 2]; 2]| {
        for i in 0..2 {
            for j in 0..2 {
                // Changing an orbital's cell introduces a genuine Bloch phase.
                let mut offset = translation;
                if shift_orbital {
                    offset[0] += j as i32 - i as i32;
                }
                let cell = (0..3).fold(0, |cell, axis| {
                    cell * replication[axis]
                        + offset[axis].rem_euclid(replication[axis] as i32) as usize
                });
                for p in 0..2 {
                    for q in 0..2 {
                        fock[cell][(i, j)] += rotation[p][i] * block[p][q] * rotation[q][j];
                    }
                }
            }
        }
    };
    add(
        [0, 0, 0],
        [
            [0.25 + y_curvature[0] - 1.2, 0.0],
            [0.0, 0.25 + y_curvature[1] - 1.2],
        ],
    );
    for sign in [-1, 1] {
        let imag = sign as f64 * 0.075 / 2.0;
        add([sign, 0, 0], [[0.1, imag], [-imag, 0.1]]);
        add([2 * sign, 0, 0], [[0.125, 0.0], [0.0, 0.125]]);
        add([3 * sign, 0, 0], [[0.0, imag], [-imag, 0.0]]);
        let linear = sign as f64 * y_slope / 2.0;
        add(
            [0, sign, 0],
            [
                [-0.5 * y_curvature[0], linear],
                [-linear, -0.5 * y_curvature[1]],
            ],
        );
        add([0, 0, sign], [[0.6, 0.0], [0.0, 0.6]]);
    }
    let diagonal = |scale: f64| {
        std::array::from_fn(|i| std::array::from_fn(|j| if i == j { scale } else { 0.0 }))
    };
    BlochImages::minimum_image(
        &fock,
        &overlap,
        replication,
        diagonal(1.0),
        diagonal(TAU),
        &[[0.0; 3]],
        &[[0.0; 3]; 2],
    )
    .unwrap()
}

fn energies(crystal: &BlochImages, axis: usize, offset: f64) -> Vec<f64> {
    let mut k = CENTER;
    k[axis] += offset / TAU;
    crystal.solve_at(k).unwrap().values
}

/// Fit the FD error against the independent closed-form limit. Extrapolate
/// the two finest estimates in the same four-point interval.
fn check_steps(label: &str, estimates: [f64; 4], target: f64, analytic: f64) {
    let x = STEPS.map(f64::ln);
    let y = estimates.map(|value| (value - target).abs().ln());
    let x_mean = x.iter().sum::<f64>() / 4.0;
    let y_mean = y.iter().sum::<f64>() / 4.0;
    let xx: f64 = x.iter().map(|x| (x - x_mean).powi(2)).sum();
    let yy: f64 = y.iter().map(|y| (y - y_mean).powi(2)).sum();
    let xy: f64 = x
        .iter()
        .zip(y)
        .map(|(x, y)| (x - x_mean) * (y - y_mean))
        .sum();
    let order = xy / xx;
    let prefactor = (y_mean - order * x_mean).exp();
    let r2 = xy * xy / (xx * yy);
    let richardson = (4.0 * estimates[3] - estimates[2]) / 3.0;
    eprintln!(
        "{label}: FD {estimates:?}, closed form {target:.12}, analytic {analytic:.12}, p={order:.8}, R2={r2:.10}, C={prefactor:.9e}, Richardson {richardson:.15e}, error {:.3e}",
        (richardson - analytic).abs()
    );
    assert!((order - 2.0).abs() <= 0.2 && r2 > 0.999);
    assert!((analytic - target).abs() < 2e-13);
    assert!((richardson - analytic).abs() <= 1e-8 * target.abs());
}

#[test]
fn complex_axial_spectra_and_commutators_are_invariant_under_bloch_gauge_changes() {
    let curvatures = [[0.4, 1.6], [-0.4, 0.8], [-1.2, -1.2]];
    for (angle, shift) in [(0.0, false), (0.0, true), (0.37, false), (0.37, true)] {
        let images = crystal(angle, shift, [0.8, -0.4], 0.0);
        let report = effective_mass_at(&images, CENTER, MASS_DEGENERACY_TOLERANCE).unwrap();
        assert_eq!(report.multiplets.len(), 1);
        let block = &report.multiplets[0];
        eprintln!(
            "gauge={angle}/{shift}: axial curvatures {:?}, commutator {:.12}",
            block.axial_curvature, block.commutator_defect
        );
        // [0.6 sigma_y, 0.6 sigma_z] = 0.72 i sigma_x.
        assert!((block.commutator_defect - 0.72 * 2.0f64.sqrt()).abs() < 5e-13);
        assert!(block.curvature.is_none() && block.principal.is_none());
        assert!(block.linear_splitting.iter().all(|slope| *slope < 2e-13));
        assert!(
            block
                .velocity
                .iter()
                .all(|row| (row[0] + 0.2).abs() < 2e-13)
        );
        for (axis, target) in curvatures.into_iter().enumerate() {
            let center = energies(&images, axis, 0.0);
            let actual = block.axial_curvature[axis].as_ref().unwrap();
            let masses = block.axial_mass(axis).unwrap();
            for band in 0..2 {
                let fd = STEPS.map(|h| {
                    let plus = energies(&images, axis, h);
                    let minus = energies(&images, axis, -h);
                    let estimate = (plus[band] - 2.0 * center[band] + minus[band]) / h.powi(2);
                    let sign = if band == 0 { -1.0 } else { 1.0 };
                    let closed_form = if axis == 0 {
                        (h.sin().powi(2) + sign * 0.3 * (2.0 * h).sin() * h.sin()) / h.powi(2)
                    } else {
                        target[band] * ((h * 0.5).sin() / (h * 0.5)).powi(2)
                    };
                    // Roundoff in the three energies is amplified by 1/h^2.
                    assert!((estimate - closed_form).abs() < 2e-14 / h.powi(2));
                    estimate
                });
                check_steps(
                    &format!("gauge={angle}/{shift} axis={axis} band={band}"),
                    fd,
                    target[band],
                    actual[band],
                );
                assert!((masses[band] - 1.0 / target[band]).abs() < 2e-12);
            }
        }
    }
}

#[test]
fn first_order_splitting_withholds_only_the_crossing_direction() {
    for (angle, shift) in [(0.0, false), (0.37, true)] {
        let images = crystal(angle, shift, [0.8, -0.4], 0.35);
        let report = effective_mass_at(&images, CENTER, MASS_DEGENERACY_TOLERANCE).unwrap();
        let block = &report.multiplets[0];
        assert!(block.axial_mass(1).is_none());
        assert!(
            block
                .warnings
                .iter()
                .any(|w| w.contains("FIRST order") && w.contains("axis 1"))
        );
        for (axis, target) in [(0, [0.4, 1.6]), (2, [-1.2, -1.2])] {
            assert!(block.linear_splitting[axis] < 2e-13);
            let actual = block.axial_curvature[axis].as_ref().unwrap();
            for band in 0..2 {
                assert!((actual[band] - target[band]).abs() < 2e-13);
            }
        }
        // Track the two analytic branches through the crossing: their energy
        // order reverses on the minus side. Same-index subtraction gives zero.
        for band in 0..2 {
            let sign = if band == 0 { -1.0 } else { 1.0 };
            let fd = STEPS.map(|h| {
                let plus = energies(&images, 1, h);
                let minus = energies(&images, 1, -h);
                let estimate = (plus[band] - minus[1 - band]) / (2.0 * h);
                let closed_form = sign * (1.2 * (0.5 * h).sin().powi(2)).hypot(0.35 * h.sin()) / h;
                assert!((estimate - closed_form).abs() < 2e-14 / h);
                estimate
            });
            check_steps(
                &format!("crossing gauge={angle}/{shift} branch={band}"),
                fd,
                sign * 0.35,
                sign * block.linear_splitting[1],
            );
        }
    }
}

#[test]
fn a_linear_split_along_x_keeps_the_independent_y_and_z_masses() {
    let mesh = [3; 3];
    let mut fock = vec![Matrix::zeros(2, 2); 27];
    let mut overlap = vec![Matrix::zeros(2, 2); 27];
    fock[0] = Matrix::identity(2).scaled(5.0);
    overlap[0] = Matrix::identity(2);
    for (x, y, z, sign) in [(9, 3, 1, 1.0), (18, 6, 2, -1.0)] {
        fock[x][(0, 1)] = 0.2 * sign;
        fock[x][(1, 0)] = -0.2 * sign;
        fock[y] = Matrix::identity(2).scaled(-1.0);
        fock[z] = Matrix::identity(2).scaled(-1.5);
    }
    let cell = |scale| std::array::from_fn(|i| {
        std::array::from_fn(|j| if i == j { scale } else { 0.0 })
    });
    let images = BlochImages::minimum_image(
        &fock, &overlap, mesh, cell(1.0), cell(TAU), &[[0.0; 3]], &[[0.0; 3]; 2],
    )
    .unwrap();
    let report = effective_mass_at(&images, [0.0; 3], MASS_DEGENERACY_TOLERANCE).unwrap();
    let block = &report.multiplets[0];
    assert_eq!(block.degeneracy, 2);
    assert!(block.axial_mass(0).is_none());
    assert!((block.linear_splitting[0] - 0.4).abs() < 1.0e-13);
    for (axis, target) in [(1, 2.0), (2, 3.0)] {
        for curvature in block.axial_curvature[axis].as_ref().unwrap() {
            assert!((curvature - target).abs() < 1.0e-13);
        }
        for mass in block.axial_mass(axis).unwrap() {
            assert!((mass - 1.0 / target).abs() < 1.0e-13);
        }
        let fd = STEPS.map(|h| {
            let k = std::array::from_fn(|i| if i == axis { h / TAU } else { 0.0 });
            let plus = images.solve_at(k).unwrap().values[0];
            let minus = images.solve_at(k.map(|x| -x)).unwrap().values[0];
            let center = images.solve_at([0.0; 3]).unwrap().values[0];
            (plus + minus - 2.0 * center) / (h * h)
        });
        check_steps(&format!("axis {axis}"), fd, target, block.axial_curvature[axis].as_ref().unwrap()[0]);
    }
}

#[test]
fn commuting_curvatures_and_the_splitting_threshold_survive_an_orbital_gauge_change() {
    for (angle, shift) in [(0.0, false), (0.37, true)] {
        for (slope, report_y) in [
            (0.0, true),
            (0.9 * LINEAR_SPLITTING_FLOOR, true),
            (1.1 * LINEAR_SPLITTING_FLOOR, false),
        ] {
            let images = crystal(angle, shift, [0.2, 0.2], slope);
            let report = effective_mass_at(&images, CENTER, MASS_DEGENERACY_TOLERANCE).unwrap();
            let block = &report.multiplets[0];
            assert!(block.commutator_defect < 2e-13);
            assert!((block.linear_splitting[1] - slope).abs() < 2e-14);
            assert_eq!(block.axial_mass(1).is_some(), report_y);
            assert!(block.axial_mass(0).is_some() && block.axial_mass(2).is_some());
        }
    }
}

#[test]
fn triclinic_bloch_derivatives_follow_the_full_reciprocal_tensor_chain_rule() {
    let original = [[3.0, 0.0, 0.0], [1.0, 4.0, 0.0], [0.5, -0.75, 5.0]];
    let reciprocal = [[1.0/3.0, -1.0/12.0, -11.0/240.0], [0.0, 0.25, 3.0/80.0], [0.0, 0.0, 0.2]];
    let k_fractional = [0.17, -0.23, 0.11];
    let hopping = [
        ([1, 0, 0], [[0.1, 0.07], [-0.03, 0.02]]),
        ([-1, 1, 0], [[-0.04, 0.02], [0.05, 0.06]]),
    ];
    let home = [[-0.2, 0.0], [0.0, 0.5]];
    let replication = [5_usize, 5, 3];
    let mut fock = vec![Matrix::zeros(2, 2); 75];
    let mut overlap = fock.clone();
    overlap[0] = Matrix::identity(2);
    let index = |n: [i32; 3]| {
        let n: [usize; 3] = std::array::from_fn(|i| n[i].rem_euclid(replication[i] as i32) as usize);
        (n[0] * replication[1] + n[1]) * replication[2] + n[2]
    };
    for (translation, h) in hopping {
        let matrix = Matrix::from_vec(2, 2, h.into_iter().flatten().collect()).unwrap();
        fock[index(translation.map(|x| -x))] = matrix.transpose();
        fock[index(translation)] = matrix;
    }
    fock[0] = Matrix::from_vec(2, 2, home.into_iter().flatten().collect()).unwrap();
    let mut largest_error = 0.0_f64;
    for rotate in [false, true] {
        let rotation = |v: [f64; 3]| if rotate {
            [0.6 * v[0] - 0.8 * v[1], 0.8 * v[0] + 0.6 * v[1], v[2]]
        } else { v };
        let positions = original.map(rotation);
        let reference_dual = reciprocal.map(|v| rotation(v.map(|x| TAU * x)));
        let lattice = gxtb_rs::periodic::Lattice::new(positions).unwrap();
        let got_dual = *lattice.reciprocal();
        let images = BlochImages::minimum_image(
            &fock, &overlap, replication, positions, got_dual, &[[0.0; 3]], &[[0.0; 3]; 2],
        ).unwrap();
        let k = images.cartesian_k(k_fractional);
        let from_reference: [f64; 3] = std::array::from_fn(|j| {
            (0..3).map(|i| reference_dual[i][j] * k_fractional[i]).sum()
        });
        for (a, b) in k.into_iter().zip(from_reference) {
            assert!((a - b).abs() < 1.0e-12);
        }
        for (a, b) in images.fractional_step(k).into_iter().zip(k_fractional) {
            assert!((a - b).abs() < 1.0e-12);
        }

        let orders: [&[usize]; 10] = [&[], &[0], &[1], &[2], &[0, 0], &[0, 1], &[0, 2], &[1, 1], &[1, 2], &[2, 2]];
        for axes in orders {
            let got = images.fock_derivative(k, axes).unwrap();
            for i in 0..2 {
                for j in 0..2 {
                    let mut cart = [0.0_f64; 2];
                    let mut fractional = [0.0_f64; 2];
                    if axes.is_empty() {
                        cart[0] = home[i][j];
                        fractional[0] = home[i][j];
                    }
                    for (translation, h) in hopping {
                        let angle = TAU * (0..3).map(|a| k_fractional[a] * f64::from(translation[a])).sum::<f64>();
                        let (sin, cos) = angle.sin_cos();
                        let even = h[i][j] + h[j][i];
                        let odd = h[i][j] - h[j][i];
                        let term = match axes.len() {
                            0 => [even * cos, odd * sin],
                            1 => [-even * sin, odd * cos],
                            _ => [-even * cos, -odd * sin],
                        };
                        let cartesian_offset: [f64; 3] = std::array::from_fn(|b| {
                            (0..3).map(|a| positions[a][b] * f64::from(translation[a])).sum()
                        });
                        let ca = axes.iter().map(|&alpha| cartesian_offset[alpha]).product::<f64>();
                        let fr = axes.iter().map(|&alpha| TAU * f64::from(translation[alpha])).product::<f64>();
                        for p in 0..2 {
                            cart[p] += ca * term[p];
                            fractional[p] += fr * term[p];
                        }
                    }
                    let transformed = match axes {
                        [] => [got[(i, j)].re, got[(i, j)].im],
                        [a] => {
                            let mut sum = [0.0; 2];
                            for u in 0..3 {
                                let part = images.fock_derivative(k, &[u]).unwrap()[(i, j)];
                                sum[0] += reference_dual[*a][u] * part.re;
                                sum[1] += reference_dual[*a][u] * part.im;
                            }
                            sum
                        }
                        [a,b] => {
                            let mut sum = [0.0; 2];
                            for u in 0..3 {
                                for v in 0..3 {
                                    let part = images.fock_derivative(k, &[u, v]).unwrap()[(i,j)];
                                    let factor = reference_dual[*a][u] * reference_dual[*b][v];
                                    sum[0] += factor * part.re;
                                    sum[1] += factor * part.im;
                                }
                            }
                            sum
                        }
                        _ => unreachable!(),
                    };
                    for (actual, expected) in [got[(i,j)].re, got[(i,j)].im].into_iter().zip(cart)
                        .chain(transformed.into_iter().zip(fractional))
                    {
                        largest_error = largest_error.max((actual - expected).abs());
                    }
                }
            }
        }
    }
    assert!(largest_error < 2.0e-12);
    println!("triclinic complex Cartesian/fractional Bloch derivatives, maximum error {largest_error:.3e}");
}

#[test]
fn common_large_energy_origins_cancel_from_nonorthogonal_band_derivatives() {
    use gxtb_rs::dfpt::dk_sternheimer::KDerivative;

    let primitive = [[1.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]];
    let lattice = gxtb_rs::periodic::Lattice::new(primitive).unwrap();
    let scalar_blocks = |values: [f64; 7]| values.map(|x| Matrix::identity(1).scaled(x));
    let s = [1.0, 0.125, 0.0, 0.0, 0.0, 0.0, 0.125];
    let h = [-0.275, 0.064375, 0.0275, 0.001875, 0.001875, 0.0275, 0.064375];
    let k = 0.37_f64;
    let exact_energy = -0.3 + 0.2 * k.cos() + 0.03 * (2.0 * k).cos();
    let exact_velocity = -0.2 * k.sin() - 0.06 * (2.0 * k).sin();
    let exact_curvature = -0.2 * k.cos() - 0.12 * (2.0 * k).cos();
    let grid: Vec<_> = (0..7).map(|i| [f64::from(i)/7.0, 0.0, 0.0]).collect();
    let mut reference: Option<[f64; 2]> = None;
    for shift in [0.0, 1048576.0, -1048576.0] {
        let shifted = std::array::from_fn(|i| h[i] + shift * s[i]);
        let images = BlochImages::minimum_image(
            &scalar_blocks(shifted), &scalar_blocks(s),
            [7,1,1], primitive, *lattice.reciprocal(), &grid, &[[0.0; 3]],
        ).unwrap();
        let incompatible = BlochImages::minimum_image(
            &scalar_blocks(shifted), &scalar_blocks(s),
            [7,1,1], primitive, *lattice.reciprocal(), &[[k / TAU, 0.0, 0.0]], &[[0.0; 3]],
        );
        assert!(matches!(incompatible, Err(gxtb_rs::error::GxtbError::InvalidInput(_))));
        let state = KDerivative::at(&images, [k / TAU, 0.0, 0.0]).unwrap();
        let velocity = state.band_energy_gradient(0, 0).unwrap().0;
        let curvature = state.band_energy_hessian(&images, 0, 0, 0).unwrap();
        let bound = if shift == 0.0 { 2.0e-12 } else { 1.0e-8 };
        assert!((state.energies[0] - shift - exact_energy).abs() < bound);
        assert!((velocity - exact_velocity).abs() < bound);
        assert!((curvature - exact_curvature).abs() < bound);
        for axis in 1..3 {
            assert_eq!(state.band_energy_gradient(0, axis).unwrap().0, 0.0);
            for beta in 0..3 {
                assert_eq!(state.band_energy_hessian(&images, 0, axis, beta).unwrap(), 0.0);
            }
        }
        if let Some([v,c]) = reference {
            assert!((velocity - v).abs() < bound && (curvature - c).abs() < bound);
        } else {
            reference = Some([velocity, curvature]);
        }
        println!("energy origin {shift:+.0} Eh: velocity error {:.3e}, curvature error {:.3e}",
            (velocity - exact_velocity).abs(), (curvature - exact_curvature).abs());
    }
}

#[test]
fn zero_nyquist_entries_preserve_the_image_map_for_later_responses() {
    use gxtb_rs::dfpt::dk_sternheimer::bloch_derivative;

    let cell = [[2.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 3.0]];
    let lattice = gxtb_rs::periodic::Lattice::new(cell).unwrap();
    let values = |a: f64, b: f64| [Matrix::identity(1).scaled(a), Matrix::identity(1).scaled(b)];
    let grid = [[0.0; 3], [0.5, 0.0, 0.0]];
    let images = BlochImages::minimum_image(
        &values(0.4, 0.0), &values(1.0, 0.0), [2,1,1], cell, *lattice.reciprocal(), &grid, &[[0.0; 3]],
    ).unwrap();
    let mut response = images.relabel(&values(0.0, 0.3)).unwrap();
    let mut translations = images.translations.clone();
    let k = 0.37_f64;
    for _ in 0..2 {
        let q = [k, 0.0, 0.0];
        for (axes, exact) in [
            (&[][..], 0.3 * (2.0 * k).cos()),
            (&[0][..], -0.6 * (2.0 * k).sin()),
            (&[0,0][..], -1.2 * (2.0 * k).cos()),
        ] {
            let m = bloch_derivative(&response, &translations, q, axes).unwrap();
            assert!((m[(0,0)].re - exact).abs() < 1.0e-12 && m[(0,0)].im.abs() < 1.0e-13);
        }
        for (f, expected) in grid.into_iter().zip([0.3, -0.3]) {
            let m = bloch_derivative(&response, &translations, images.cartesian_k(f), &[]).unwrap();
            assert!((m[(0,0)].re - expected).abs() < 1.0e-13);
        }
        translations.reverse();
        response.reverse();
    }
}

