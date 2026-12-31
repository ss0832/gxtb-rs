// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! The two vibrational route choices read the REFERENCE CLASS, not the
//! multiplicity (companion of `tests/reference_class_guards.rs`).
//!
//! The analytic APT uses the coupled spin response for a forced unrestricted
//! singlet, and the analytic Raman tensor does so in a solvent too.

use gxtb_rs::matrix::Matrix;
use gxtb_rs::molecule::{Atom, Molecule};
use gxtb_rs::response::perturbation::Provenance;
use gxtb_rs::vibrational::{VibrationalOptions, vibrational_analysis_with_hessian};
use gxtb_rs::{GeneratedScfOptions, GxtbCalculator, ParameterStore};

fn calculator() -> GxtbCalculator {
    GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"))
}

fn water() -> Molecule {
    let atom = |atomic_number: u8, position: [f64; 3]| Atom {
        atomic_number,
        position,
    };
    Molecule::new(
        vec![
            atom(8, [0.0, 0.0, 0.0]),
            atom(1, [0.13, 1.43, 1.06]),
            atom(1, [-0.17, -1.40, 1.05]),
        ],
        0,
    )
    .expect("water")
}

fn forced() -> GeneratedScfOptions {
    let mut options = GeneratedScfOptions::default();
    options.force_unrestricted = true;
    options
}

/// A supplied Hessian isolates the IR response and its reference-state route.
#[test]
fn the_ir_route_choice_uses_the_coupled_apt_for_a_forced_unrestricted_reference() {
    let molecule = water();
    let n = 3 * molecule.len();
    let mut hessian = Matrix::zeros(n, n);
    for i in 0..n {
        hessian[(i, i)] = 0.5;
    }
    let options = VibrationalOptions {
        ir: true,
        raman: false,
        ..VibrationalOptions::default()
    };
    let analysis =
        vibrational_analysis_with_hessian(&calculator(), &molecule, &forced(), &options, hessian)
            .expect("the IR analysis of a forced-unrestricted reference");
    let analytic = analysis.apt.expect("APT");
    assert!(analysis.converged, "{:?}", analysis.warnings);
    assert!(
        !analysis
            .warnings
            .iter()
            .any(|line| line.contains("APT via field differences")),
        "{:?}",
        analysis.warnings
    );
    let oracle =
        gxtb_rs::vibrational::apt_from_field_gradients(&calculator(), &molecule, &forced(), 1.0e-3)
            .unwrap();
    for (actual, reference) in analytic.iter().zip(&oracle) {
        for (a, b) in actual.iter().zip(reference) {
            assert!((a - b).abs() < 1.0e-5, "{a:.9e} {b:.9e}");
        }
    }
}

/// A supplied Hessian isolates finite-temperature IR from the vibrational
/// force-constant solver. Field differences independently check the APT.
#[test]
fn finite_temperature_ir_reports_the_analytic_occupation_response() {
    let molecule = water();
    let mut state_options = forced();
    state_options.scf.electronic_kt = Some(0.05);
    state_options.scf.energy_tolerance = 1e-12;
    state_options.scf.density_tolerance = 1e-10;
    state_options.scf.residual_tolerance = 1e-10;
    let options = VibrationalOptions {
        ir: true,
        raman: false,
        ..VibrationalOptions::default()
    };
    let atoms = molecule.len();
    let mut hessian = Matrix::identity(3 * atoms);
    for a in 0..atoms {
        for b in 0..atoms {
            for axis in 0..3 {
                hessian[(3 * a + axis, 3 * b + axis)] -= 1.0 / atoms as f64;
            }
        }
    }
    let calc = calculator();
    let analysis =
        vibrational_analysis_with_hessian(&calc, &molecule, &state_options, &options, hessian)
            .unwrap();
    assert!(analysis.converged, "{:?}", analysis.warnings);
    assert_eq!(analysis.apt_provenance, Some(Provenance::Analytic));
    let apt = analysis.apt.unwrap();
    assert_eq!(apt.len(), 9);
    assert!(apt.iter().flatten().all(|value| value.is_finite()));
    assert!(apt.iter().flatten().any(|value| value.abs() > 0.1));
    let [coarse, fine] = [0.001, 0.0005].map(|step| {
        gxtb_rs::vibrational::apt_from_field_gradients(&calc, &molecule, &state_options, step)
            .unwrap()
    });
    let maximum = apt
        .iter()
        .flatten()
        .zip(coarse.iter().flatten().zip(fine.iter().flatten()))
        .map(|(actual, (large_step, small_step))| {
            (actual - (4.0 * small_step - large_step) / 3.0).abs()
        })
        .fold(0.0_f64, f64::max);
    eprintln!("Finite-temperature IR APT versus field differences: {maximum:.3e} e");
    assert!(maximum < 1e-6);
}

/// The solvated open-shell Raman engine: a singlet forced into two spin
/// channels has the tensor of the closed shell.
#[test]
fn a_solvated_forced_unrestricted_reference_has_the_closed_shell_raman_tensor() {
    let solvent =
        gxtb_rs::solvation::SolvationRequest::from_solvent_name("data/parameters", "water")
            .expect("ALPB water");
    let mut options = forced();
    options.solvation = Some(solvent.clone());
    gxtb_rs::response::raman::analytic_raman_applies(&water(), &options)
        .expect("solvated unrestricted Raman is analytic");
    // Non-vacuity: the gas-phase unrestricted and the solvated restricted
    // twins both keep the analytic route.
    gxtb_rs::response::raman::analytic_raman_applies(&water(), &forced())
        .expect("gas-phase unrestricted Raman is analytic");
    let mut restricted = GeneratedScfOptions::default();
    restricted.solvation = Some(solvent);
    gxtb_rs::response::raman::analytic_raman_applies(&water(), &restricted)
        .expect("solvated restricted Raman is analytic");
    let calculator = GxtbCalculator::new(ParameterStore::from_path("data/parameters").unwrap());
    let tensor = |options: &GeneratedScfOptions| -> Vec<f64> {
        let mut options = options.clone();
        options.scf.energy_tolerance = 1.0e-12;
        options.scf.density_tolerance = 1.0e-10;
        options.scf.residual_tolerance = 1.0e-10;
        gxtb_rs::response::raman::analytic_raman_tensor(&calculator, &water(), &options)
            .unwrap()
            .dalpha_dr
            .into_iter()
            .flatten()
            .flatten()
            .collect()
    };
    let (open, closed, gas) = (tensor(&options), tensor(&restricted), tensor(&forced()));
    let distance = |other: &[f64]| {
        closed.iter().zip(other).fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()))
    };
    assert!(distance(&gas) > 1.0e-3);
    assert!(distance(&open) < 1.0e-6, "{:.3e}", distance(&open));
}
