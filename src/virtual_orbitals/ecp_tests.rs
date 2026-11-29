// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Independent PySCF 2.15.1 scalar-ECP and electron-repulsion references.
//! See tools/reference_ionic_ecp.py for all geometry, density, and unit choices.

use super::{atomic_eri::AtomicEri, ecp, gaussians};
use crate::{formula::CoulombShell, matrix::Matrix};

fn shell(l: usize, p: [f64; 3], exp: f64, offset: usize) -> CoulombShell {
    CoulombShell {
        angular_momentum: l,
        center: p,
        exponents: vec![exp],
        coefficients: vec![1.],
        ao_offset: offset,
    }
}

fn compare(m: &Matrix, fixture: &str, tol: f64) {
    let v: Vec<f64> = fixture
        .split_whitespace()
        .map(|v| v.parse().unwrap())
        .collect();
    assert_eq!(v.len(), m.data().len());
    let error = m
        .data()
        .iter()
        .zip(&v)
        .map(|(a, b)| (a - b).abs())
        .fold(0., f64::max);
    assert!(
        error < tol,
        "maximum matrix error {error:.10e} > {tol:.10e}"
    );
}

#[test]
fn atomic_ecps_and_all_closed_semicore_shells() {
    let shells: Vec<_> = (0..4).map(|l| shell(l, [0.; 3], 0.8, l * l)).collect();
    for line in include_str!("../../tests/fixtures/ionic_core/atomic.tsv").lines() {
        let row: Vec<f64> = line
            .split_whitespace()
            .map(|s| s.parse().unwrap())
            .collect();
        let z = row[0] as u8;
        let pot = ecp::potential(z).unwrap();
        assert_eq!(pot.ncore, row[1] as usize);
        let m = ecp::matrix(pot, [0.; 3], &shells).unwrap();
        for i in 0usize..16 {
            for j in 0..16 {
                let expected = if i == j { row[2 + i.isqrt()] } else { 0. };
                assert!(
                    (m[(i, j)] - expected).abs() < 2e-10,
                    "Z={z} {i},{j} {} {expected}",
                    m[(i, j)]
                );
            }
        }
        let core = ecp::semicore(z);
        if matches!(z,58..=71|87..=103) {
            let n = if z == 87 || z == 88 { 4 } else { 13 };
            let [mut s, ..] = gaussians::cross_moments(&core, &core, [0.; 3]).unwrap();
            assert_eq!(s.nrows(), n);
            s.add_scaled_assign(&Matrix::identity(n), -1.).unwrap();
            assert!(
                s.max_abs() < 1e-10,
                "Z={z}: frozen core norm {}",
                s.max_abs()
            );
        } else {
            assert!(core.is_empty());
        }
    }
}

#[test]
fn displaced_scalar_ecps_include_local_and_all_projectors() {
    let shells = vec![
        shell(0, [0.; 3], 0.8, 0),
        shell(1, [0.43, -0.62, 0.81], 1.1, 1),
        shell(2, [0.43, -0.62, 0.81], 0.65, 4),
        shell(3, [-0.74, 0.26, 0.57], 0.48, 9),
    ];
    for (z, f) in [
        (
            21,
            include_str!("../../tests/fixtures/ionic_core/displaced_21.tsv"),
        ),
        (
            92,
            include_str!("../../tests/fixtures/ionic_core/displaced_92.tsv"),
        ),
    ] {
        let m = ecp::matrix(ecp::potential(z).unwrap(), [0.; 3], &shells).unwrap();
        compare(&m, f, 3e-10);
    }
}

#[test]
fn full_atomic_spdf_coulomb_exchange_with_nonspherical_spin() {
    let shells: Vec<_> = (0..4)
        .map(|l| shell(l, [0.; 3], 0.44 + 0.21 * l as f64, l * l))
        .collect();
    let mut d = Matrix::zeros(16, 16);
    let mut spin = d.clone();
    for i in 0..16 {
        for j in 0..16 {
            d[(i, j)] = (0.17 * (i + j + 2) as f64).cos();
            spin[(i, j)] = (0.23 * (i + j + 2) as f64).sin();
        }
    }
    let mut f = Matrix::zeros(16, 16);
    AtomicEri::new(&shells).unwrap().add_fock(&mut f, &d, &spin);
    compare(
        &f,
        include_str!("../../tests/fixtures/ionic_core/atomic_jk.tsv"),
        2e-11,
    );
}

#[test]
fn frozen_atomic_core_has_the_correct_distant_charge() {
    // A normalized point probe senses the ionic residual charge. Test direct
    // electrostatics independently of the four-centre J/K implementation.
    let radius = 80.;
    for (z, charge) in [(11, 1.), (58, 4.), (87, 1.), (92, 6.), (103, 17.)] {
        let p = ecp::potential(z).unwrap();
        let mut shells = ecp::semicore(z);
        let mut offset = 0;
        for shell in &mut shells {
            shell.ao_offset = offset;
            offset += 2 * shell.angular_momentum + 1;
        }
        let mut value = -(f64::from(z) - p.ncore as f64) / radius;
        if !shells.is_empty() {
            let v = crate::formula::nuclear_attraction_matrix(&shells, [radius, 0., 0.]).unwrap();
            for i in 0..v.nrows() {
                value += 2. * v[(i, i)];
            }
        }
        assert!(
            (radius * value + charge).abs() < 1e-9,
            "Z={z} charge={}",
            -radius * value
        );
    }
}
