// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Second derivatives of the NN-xTB energy in an environment: implicit
//! solvents, a uniform field, and the two together.
//!
//! An environment adds terms to the energy and moves the density that a
//! density head reads. Every environment is run on a closed and an open shell
//! and on a model with and without that head. The references are differences
//! of the gradient, the dipole moment and the polarizability at displaced
//! structures, where the network predicts again; the same quantities with
//! constant shifts must miss them.

mod nn_support;

use gxtb_rs::hessian::analytic_hessian_report;
use gxtb_rs::integrals::GeneratedScfOptions;
use gxtb_rs::molecule::Molecule;
use gxtb_rs::nn::{NnModel, consistent_calculate, consistent_hessian};
use gxtb_rs::response::{ResponseSolverConfig, static_polarizability};
use gxtb_rs::solvation::SolvationRequest;
use gxtb_rs::solvation::cpcmx::CpcmxMode;
use gxtb_rs::vibrational::VibrationalOptions;
use nn_support::*;
use std::sync::Arc;

const PARAMETERS: &str = "data/parameters";
/// The one direction in the space of all coordinates that is differentiated.
const PATTERN: [[f64; 3]; 3] = [
    [0.41, -0.27, 0.35],
    [-0.33, 0.52, 0.18],
    [0.24, 0.31, -0.28],
];

fn alpb(options: &mut GeneratedScfOptions) {
    options.solvation = Some(
        SolvationRequest::from_parameter_file(
            PARAMETERS,
            "data/parameters/solvation/alpb_water.tsv",
        )
        .expect("ALPB"),
    );
}

fn cpcmx(options: &mut GeneratedScfOptions, mode: CpcmxMode) {
    options.solvation =
        Some(SolvationRequest::cpcmx_from_solvent_name(PARAMETERS, "water", mode).expect("CPCM-X"));
}

fn field(options: &mut GeneratedScfOptions) {
    options.electric_field = Some([0.002, -0.003, 0.004]);
}

fn models(molecule: &Molecule) -> [(&'static str, Arc<NnModel>); 2] {
    [
        ("no density head", model(molecule, 8, 0.5, &[])),
        ("density head", density_model(molecule, 8, 0.5, &[])),
    ]
}

fn along(matrix: &gxtb_rs::matrix::Matrix) -> Vec<f64> {
    let n = matrix.nrows();
    (0..n)
        .map(|row| {
            (0..n)
                .map(|k| matrix[(row, k)] * PATTERN[k / 3][k % 3])
                .sum()
        })
        .collect()
}

fn largest_miss(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max)
}

/// The step of a difference in a solvent. The switching functions of the
/// solvent's surface have a jump in the second derivative (ALPB) or in the
/// third (CPCM-X), met every few thousandths of a bohr. The analytic
/// derivative is that of the smooth piece the structure lies on, so the
/// difference has to stay on the piece.
const ON_THE_PIECE: f64 = 5.0e-5;

/// The Hessian against the difference of gradients.
fn hessian_agrees(
    name: &str,
    change: impl Fn(&mut GeneratedScfOptions) + Sync,
    step: f64,
    bar: f64,
) {
    let calculator = calculator();
    for molecule in [water(), amidogen()] {
        for (kind, model) in models(&molecule) {
            let mut scf = options();
            change(&mut scf);
            let report = consistent_hessian(
                &calculator,
                &model,
                &molecule,
                &scf,
                &ResponseSolverConfig::default(),
            )
            .unwrap_or_else(|error| panic!("{name}, {kind}: {error}"));
            assert!(report.converged, "{name}, {kind}: {:?}", report.warnings);
            let analytic = along(&report.cartesian);
            let (here, ..) = consistent_calculate(&calculator, &model, &molecule, scf.clone())
                .unwrap_or_else(|error| panic!("{name}, {kind}: {error}"));
            assert_eq!(
                here.energy.nn_density.abs() > 1.0e-4,
                kind == "density head",
                "{name}, {kind}: {:.3e} Eh from the head",
                here.energy.nn_density
            );
            let numeric = five_point(step, |h| {
                let moved = displaced(&molecule, &PATTERN, h);
                let (result, ..) =
                    consistent_calculate(&calculator, &model, &moved, scf.clone()).expect("force");
                result.gradient.concat()
            });
            let miss = largest_miss(&analytic, &numeric);
            let mut constant = fixed(&model, &molecule);
            change(&mut constant);
            let without = analytic_hessian_report(&calculator, &molecule, &constant)
                .map(|report| largest_miss(&along(&report.cartesian), &numeric));
            println!(
                "{name}, multiplicity {}, {kind}: {miss:.2e}, constant shifts {without:?}",
                molecule.spin_multiplicity()
            );
            assert!(miss < bar, "{name}, {kind}: {miss:.3e}");
            // With constant shifts the network's part is missing, or the
            // request is refused.
            if let Ok(without) = without {
                assert!(
                    without > 100.0 * bar,
                    "{name}, {kind}: the network's part {without:.3e}"
                );
            }
        }
    }
}

#[test]
fn the_hessian_in_alpb_is_the_derivative_of_the_gradient() {
    hessian_agrees("ALPB", alpb, ON_THE_PIECE, 1.0e-9);
}

#[test]
fn the_hessian_in_a_field_is_the_derivative_of_the_gradient() {
    hessian_agrees("field", field, 2.0e-3, 1.0e-9);
    hessian_agrees(
        "field and ALPB",
        |options| {
            field(options);
            alpb(options);
        },
        ON_THE_PIECE,
        1.0e-9,
    );
}

#[test]
fn the_hessian_in_self_consistent_cpcmx_is_the_derivative_of_the_gradient() {
    hessian_agrees(
        "CPCM-X",
        |options| cpcmx(options, CpcmxMode::SelfConsistent),
        ON_THE_PIECE,
        1.0e-9,
    );
}

/// The energy of this mode is not stationary in the density, so the restoring
/// part comes from the self-consistent model at small restoring strengths.
#[test]
fn the_hessian_with_post_scf_cpcmx_is_the_derivative_of_the_gradient() {
    hessian_agrees(
        "post-SCF CPCM-X",
        |options| cpcmx(options, CpcmxMode::PostScf),
        ON_THE_PIECE,
        1.0e-7,
    );
}

/// IR and Raman tensors against differences of the dipole moment and of the
/// polarizability. Post-SCF CPCM-X has no such tensor and is refused.
fn spectra_agree(molecule: &Molecule) {
    let calculator = calculator();
    // The step and the two bars go together, as for the Hessian.
    type Change = fn(&mut GeneratedScfOptions);
    let environments: [(&str, Change, f64, [f64; 2]); 4] = [
        ("ALPB", alpb, ON_THE_PIECE, [1.0e-9, 1.0e-7]),
        ("field", field, 3.0e-3, [1.0e-9, 1.0e-7]),
        (
            "field and ALPB",
            |options| {
                field(options);
                alpb(options);
            },
            ON_THE_PIECE,
            [1.0e-9, 1.0e-7],
        ),
        (
            "CPCM-X",
            |options| cpcmx(options, CpcmxMode::SelfConsistent),
            ON_THE_PIECE,
            [1.0e-9, 1.0e-7],
        ),
    ];
    let request = VibrationalOptions {
        ir: true,
        raman: true,
        ..VibrationalOptions::default()
    };
    for (kind, model) in models(molecule) {
        for (name, change, step, bars) in environments {
            let mut scf = options();
            change(&mut scf);
            let analysis = gxtb_rs::nn::spectra::consistent_vibrational_analysis(
                &calculator,
                &model,
                molecule,
                &scf,
                &request,
                &ResponseSolverConfig::default(),
            )
            .unwrap_or_else(|error| panic!("{name}, {kind}: {error}"));
            assert!(
                analysis.converged,
                "{name}, {kind}: {:?}",
                analysis.warnings
            );
            let (apt, raman) = (
                analysis.apt.expect("IR"),
                analysis.dalpha_dr.expect("Raman"),
            );
            let mut analytic = vec![0.0; 12];
            for (k, (dipole, alpha)) in apt.iter().zip(&raman).enumerate() {
                let weight = PATTERN[k / 3][k % 3];
                for (slot, value) in analytic
                    .iter_mut()
                    .zip(dipole.iter().chain(alpha.iter().flatten()))
                {
                    *slot += weight * value;
                }
            }
            let numeric = five_point(step, |h| {
                let moved = displaced(molecule, &PATTERN, h);
                let mut here = following(&model, &moved);
                change(&mut here);
                let dipole = calculator
                    .calculate_with_generated_state(&moved, here.clone())
                    .expect("dipole")
                    .0
                    .dipole
                    .expect("dipole of a molecule");
                let alpha = static_polarizability(&calculator, &moved, &here).expect("alpha");
                dipole
                    .iter()
                    .chain(alpha.tensor.iter().flatten())
                    .copied()
                    .collect()
            });
            let dipole = largest_miss(&analytic[..3], &numeric[..3]);
            let alpha = largest_miss(&analytic[3..], &numeric[3..]);
            println!("{name}, {kind}: dipole {dipole:.2e}, polarizability {alpha:.2e}");
            assert!(dipole < bars[0], "{name}, {kind}: {dipole:.3e}");
            assert!(alpha < bars[1], "{name}, {kind}: {alpha:.3e}");
        }
        let mut scf = options();
        cpcmx(&mut scf, CpcmxMode::PostScf);
        let refused = gxtb_rs::nn::spectra::consistent_vibrational_analysis(
            &calculator,
            &model,
            molecule,
            &scf,
            &request,
            &ResponseSolverConfig::default(),
        );
        assert!(refused.is_err_and(|error| error.to_string().contains("post-SCF CPCM-X")));
    }
}

#[test]
fn infrared_and_raman_tensors_of_a_closed_shell_follow_the_environment() {
    spectra_agree(&water());
}

#[test]
fn infrared_and_raman_tensors_of_a_radical_follow_the_environment() {
    spectra_agree(&amidogen());
}
