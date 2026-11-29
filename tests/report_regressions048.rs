// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Regression checks for the report's perturbative and periodic assembly issues.
use gxtb_rs::anharmonic::vpt2::{AMU_TO_ELECTRON_MASS, HARTREE_TO_CM};
use gxtb_rs::anharmonic::{
    AnharmonicRoute, CubicForceConstants, HarmonicReference, coriolis_correction,
    harmonic_reference, vpt2_fundamentals,
};
use gxtb_rs::matrix::Matrix;
use gxtb_rs::response::perturbation::Provenance;
use gxtb_rs::{Atom, GeneratedScfOptions, GxtbCalculator, Molecule, ParameterStore};

#[test]
fn five_morse_wells_have_the_exact_perturbative_ground_energy() {
    for (w, d) in [
        (800.0, 0.12),
        (1500.0, 0.2),
        (2200.0, 0.18),
        (3000.0, 0.15),
        (4100.0, 0.25),
    ] {
        let wa: f64 = w / HARTREE_TO_CM;
        let a = (wa * wa / (2.0 * d)).sqrt();
        let cubic = -6.0 * d * a.powi(3) * AMU_TO_ELECTRON_MASS.powf(1.5);
        let quartic = 14.0 * d * a.powi(4) * AMU_TO_ELECTRON_MASS.powi(2);
        let field = CubicForceConstants {
            frequencies_cm: vec![w],
            cubic: vec![vec![vec![cubic]]],
            quartic: Some(vec![vec![quartic]]),
            mode_step: 0.0,
            route: AnharmonicRoute::Analytic,
            max_residual: 0.0,
            warnings: Vec::new(),
            provenance: Provenance::Analytic,
        };
        let result = vpt2_fundamentals(&field).unwrap();
        let x = -w * w / (4.0 * d * HARTREE_TO_CM);
        assert!((result.zero_point_cm - (w / 2.0 + x / 4.0)).abs() < 1.0e-10);
        assert!((result.fundamental_cm[0] - (w + 2.0 * x)).abs() < 1.0e-10);
        eprintln!(
            "Morse w={w}, D={d}: ZPE={} fundamental={}",
            result.zero_point_cm, result.fundamental_cm[0]
        );
    }
}

#[test]
fn cardinal_bloch_phases_are_exact_without_changing_off_cardinal_phases() {
    let blocks = vec![Matrix::from_vec(1, 1, vec![2.0]).unwrap()];
    for turn in -16_i32..=16 {
        let angle = f64::from(turn) * std::f64::consts::FRAC_PI_2;
        let matrix = gxtb_rs::periodic::complex::bloch_matrix(
            &blocks,
            &[[1.0, 0.0, 0.0]],
            [angle, 0.0, 0.0],
        )
        .unwrap();
        let expected = match turn.rem_euclid(4) {
            0 => (2.0, 0.0),
            1 => (0.0, 2.0),
            2 => (-2.0, 0.0),
            _ => (0.0, -2.0),
        };
        assert_eq!((matrix[(0, 0)].re, matrix[(0, 0)].im), expected);
    }
    for angle in [0.123, 0.7, 2.35, -9.123] {
        let m = gxtb_rs::periodic::complex::bloch_matrix(
            &blocks,
            &[[1.0, 0.0, 0.0]],
            [angle, 0.0, 0.0],
        )
        .unwrap();
        assert!((m[(0, 0)].re - 2.0 * angle.cos()).abs() < 1.0e-15);
        assert!((m[(0, 0)].im - 2.0 * angle.sin()).abs() < 1.0e-15);
    }
}

#[test]
fn paired_bloch_derivatives_preserve_zeroes_and_match_an_independent_difference() {
    use gxtb_rs::dfpt::dk_sternheimer::{hermitian_bloch_derivative, hermiticity_defect};
    for scale in [1.0e-14, 0.02, 1.0, 17.0, 1.0e4] {
        let home = Matrix::from_vec(2, 2, vec![2.0 * scale, 0.0, 0.0, 3.0 * scale]).unwrap();
        let plus = Matrix::from_vec(
            2,
            2,
            vec![0.7 * scale, 0.2 * scale, -0.3 * scale, -0.1 * scale],
        )
        .unwrap();
        let minus = Matrix::from_vec(
            2,
            2,
            vec![0.7 * scale, -0.3 * scale, 0.2 * scale, -0.1 * scale],
        )
        .unwrap();
        let blocks = vec![home, plus, minus];
        let translations = [[0.0; 3], [1.3, 0.0, 0.0], [-1.3, 0.0, 0.0]];
        let zero = hermitian_bloch_derivative(&blocks, &translations, [0.0; 3], &[0]).unwrap();
        assert_eq!(zero[(0, 0)].norm(), 0.0);
        assert_eq!(zero[(1, 1)].norm(), 0.0);
        assert_eq!(hermiticity_defect(&zero), 0.0);
        for order in [1, 2] {
            let axes = vec![0; order];
            let actual =
                hermitian_bloch_derivative(&blocks, &translations, [0.237, 0.0, 0.0], &axes)
                    .unwrap();
            assert_eq!(hermiticity_defect(&actual), 0.0);
            let step = 2.0e-4;
            let sample = |offset| {
                gxtb_rs::periodic::complex::bloch_matrix(
                    &blocks,
                    &translations,
                    [0.237 + offset, 0.0, 0.0],
                )
                .unwrap()
            };
            let high = sample(step);
            let low = sample(-step);
            let middle = sample(0.0);
            for i in 0..2 {
                for j in 0..2 {
                    let difference = if order == 1 {
                        (high[(i, j)] - low[(i, j)]) / (2.0 * step)
                    } else {
                        (high[(i, j)] - middle[(i, j)] * 2.0 + low[(i, j)]) / (step * step)
                    };
                    assert!((actual[(i, j)] - difference).norm() < 2.0e-7 * scale);
                }
            }
        }
        let mut invalid = blocks.clone();
        invalid[2][(0, 0)] += 1.0e-6 * scale;
        assert!(hermitian_bloch_derivative(&invalid, &translations, [0.0; 3], &[0]).is_err());
        let mut rounded = translations;
        rounded[2][0] = f64::from_bits(rounded[2][0].to_bits() + 1);
        let fallback =
            hermitian_bloch_derivative(&blocks, &rounded, [0.237, 0.0, 0.0], &[0]).unwrap();
        let indexed =
            hermitian_bloch_derivative(&blocks, &translations, [0.237, 0.0, 0.0], &[0]).unwrap();
        for i in 0..2 {
            for j in 0..2 {
                assert_eq!(fallback[(i, j)], indexed[(i, j)]);
            }
        }
        assert!(
            hermitian_bloch_derivative(&blocks, &translations, [f64::NAN, 0.0, 0.0], &[0]).is_err()
        );
    }
}

fn rotate(v: [f64; 3]) -> [f64; 3] {
    // A non-cardinal proper rotation around the x axis.
    let (s, c) = 0.731_f64.sin_cos();
    [v[0], c * v[1] - s * v[2], s * v[1] + c * v[2]]
}

#[test]
fn five_real_molecules_preserve_coriolis_under_translation_and_rotation() {
    let calc = GxtbCalculator::new(ParameterStore::from_path("data/parameters").unwrap());
    let mut options = GeneratedScfOptions::default();
    options.scf.energy_tolerance = 1.0e-12;
    options.scf.density_tolerance = 1.0e-10;
    options.scf.residual_tolerance = 1.0e-10;
    for (name, atoms) in [
        (
            "H2O",
            vec![
                (8, [0.0, 0.0, -0.143225]),
                (1, [0.0, 1.489554, 1.136548]),
                (1, [0.0, -1.489554, 1.136548]),
            ],
        ),
        (
            "CH4",
            vec![
                (6, [0.0; 3]),
                (1, [1.185, 1.185, 1.185]),
                (1, [-1.185, -1.185, 1.185]),
                (1, [-1.185, 1.185, -1.185]),
                (1, [1.185, -1.185, -1.185]),
            ],
        ),
        ("N2", vec![(7, [0.0; 3]), (7, [0.0, 0.0, 2.0743])]),
        ("CO", vec![(6, [0.0; 3]), (8, [0.0, 0.0, 2.1316])]),
        ("HF", vec![(1, [0.0; 3]), (9, [0.0, 0.0, 1.7328])]),
    ] {
        let molecule = Molecule::new(
            atoms
                .iter()
                .map(|&(atomic_number, position)| Atom {
                    atomic_number,
                    position,
                })
                .collect(),
            0,
        )
        .unwrap();
        let reference = harmonic_reference(&calc, &molecule, &options, 0.0).unwrap();
        let original = coriolis_correction(&molecule, &reference).unwrap();
        let transformed = Molecule::new(
            molecule
                .atoms()
                .iter()
                .map(|a| {
                    let r = rotate(a.position);
                    Atom {
                        atomic_number: a.atomic_number,
                        position: [r[0] + 3.17, r[1] - 7.23, r[2] + 0.38],
                    }
                })
                .collect(),
            0,
        )
        .unwrap();
        let mut rotated: HarmonicReference = reference.clone();
        for mode in &mut rotated.modes {
            for v in mode.chunks_exact_mut(3) {
                let r = rotate([v[0], v[1], v[2]]);
                v.copy_from_slice(&r);
            }
        }
        let new = coriolis_correction(&transformed, &rotated).unwrap();
        let mut error = 0.0_f64;
        let mut scale = 0.0_f64;
        for (a, b) in original
            .x_matrix
            .iter()
            .flatten()
            .zip(new.x_matrix.iter().flatten())
        {
            error = error.max((a - b).abs());
            scale = scale.max(a.abs());
        }
        assert!(
            error < 3.0e-12 * scale.max(1.0),
            "{name}: rotation error={error:e}"
        );
        assert!(
            (original.zero_point_cm - new.zero_point_cm).abs()
                < 3.0e-12 * original.zero_point_cm.abs().max(1.0)
        );
        let expected_watson = match name {
            "H2O" => {
                let m_h = 1.008;
                let m_o = 15.999;
                let iy = 2.0 * m_h * m_o / (m_o + 2.0 * m_h) * (1.136548_f64 + 0.143225).powi(2);
                let iz = 2.0 * m_h * 1.489554_f64.powi(2);
                Some(
                    -(iy.recip() + iz.recip() + (iy + iz).recip()) * HARTREE_TO_CM
                        / (8.0 * AMU_TO_ELECTRON_MASS),
                )
            }
            "CH4" => {
                let inertia = 8.0 * 1.008 * 1.185_f64.powi(2);
                Some(-3.0 * HARTREE_TO_CM / (8.0 * AMU_TO_ELECTRON_MASS * inertia))
            }
            _ => None,
        };
        if let Some(expected) = expected_watson {
            assert!(scale > 0.01, "non-vacuous correction");
            let a = original.watson_zero_point_cm.expect("nonlinear rotor");
            let b = new.watson_zero_point_cm.expect("rotated nonlinear rotor");
            assert!(expected < -0.01);
            assert!((a - expected).abs() < 1.0e-11, "{name}: {a} vs {expected}");
            assert!((b - expected).abs() < 1.0e-11, "{name}: {b} vs {expected}");
        } else {
            assert_eq!(original.zero_point_cm, 0.0);
            assert_eq!(scale, 0.0);
            assert_eq!(original.watson_zero_point_cm, None);
            assert_eq!(new.watson_zero_point_cm, None);
        }
        eprintln!(
            "{name}: {} modes, Coriolis x_max={scale:e} ground={} rotation={error:e}, Watson={:?} independent={expected_watson:?}",
            reference.modes.len(),
            original.zero_point_cm,
            original.watson_zero_point_cm,
        );
    }
}
