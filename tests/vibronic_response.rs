// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.

use gxtb_rs::anharmonic::harmonic_reference_from_hessian;
use gxtb_rs::matrix::Matrix;
use gxtb_rs::molecule::{Atom, Molecule};
use gxtb_rs::vibronic::duschinsky_transform_with_zpe;

#[test]
fn the_fc_origin_includes_positive_modes_below_the_progression_cutoff() {
    let mol = Molecule::new(
        [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0]]
            .into_iter()
            .map(|position| Atom {
                atomic_number: 1,
                position,
            })
            .collect(),
        0,
    )
    .unwrap();
    let reference = harmonic_reference_from_hessian(&Matrix::identity(9), &mol, 0.0).unwrap();
    assert_eq!(reference.modes.len(), 3);
    let hessian = |frequencies: [f64; 3]| {
        let mut h = Matrix::zeros(9, 9);
        for (k, omega) in frequencies.into_iter().enumerate() {
            let curvature = (omega / reference.frequencies_cm[k]).powi(2);
            for i in 0..9 {
                for j in 0..9 {
                    h[(i, j)] += curvature * reference.modes[k][i] * reference.modes[k][j];
                }
            }
        }
        h
    };
    let ground = hessian([20.0, 40.0, 1000.0]);
    let excited = hessian([40.0, 50.0, 1100.0]);
    for (cutoff, nmodes) in [(0.0, 3), (100.0, 1)] {
        let (t, zpe) =
            duschinsky_transform_with_zpe(&mol, &ground, &mol, &excited, cutoff).unwrap();
        assert_eq!(t.ground_frequencies_cm.len(), nmodes);
        println!(
            "FC cutoff {cutoff} retains {nmodes} modes; full zero-point difference {zpe:.12} cm^-1"
        );
        assert!((zpe - 65.0).abs() < 1e-8);
    }
}
