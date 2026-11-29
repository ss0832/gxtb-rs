// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Analytic hyper-Raman derivatives (`response::hyper_raman`: the mixed
//! `2n+2` engine on `(R, F, F, F)` with the field sector of the density-Jet
//! frozen functional): `∂β/∂R_a` against the Richardson difference of the
//! ANALYTIC β along one coordinate, the field-index permutation asymmetry
//! of the unsymmetrized assembly, and the typed refusals.

use gxtb_rs::calculator::GxtbCalculator;
use gxtb_rs::error::GxtbError;
use gxtb_rs::integrals::GeneratedScfOptions;
use gxtb_rs::molecule::{Atom, Molecule};
use gxtb_rs::parameters::ParameterStore;
use gxtb_rs::periodic::Lattice;
use gxtb_rs::response::hyper_raman::{analytic_hyper_raman_derivatives, hyper_raman_report};
use gxtb_rs::response::hyperpolarizability::{BetaRoute, static_hyperpolarizability};
use gxtb_rs::response::quartic_force::AnalyticQuarticOptions;

fn calculator() -> GxtbCalculator {
    GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"))
}

/// Water with every symmetry element removed.
fn distorted_water() -> Molecule {
    let atom = |z: u8, position: [f64; 3]| Atom {
        atomic_number: z,
        position,
    };
    Molecule::new(
        vec![
            atom(8, [0.03, 0.05, 0.10]),
            atom(1, [1.45, 1.10, -0.20]),
            atom(1, [-1.52, 1.04, 0.17]),
        ],
        0,
    )
    .expect("water")
}

fn options() -> GeneratedScfOptions {
    let mut options = GeneratedScfOptions::default();
    options.scf.energy_tolerance = 1.0e-11;
    options.scf.density_tolerance = 1.0e-9;
    options.scf.residual_tolerance = 1.0e-9;
    options
}

fn displaced(molecule: &Molecule, coordinate: usize, step: f64) -> Molecule {
    let mut atoms = molecule.atoms().to_vec();
    atoms[coordinate / 3].position[coordinate % 3] += step;
    Molecule::new(atoms, 0).expect("displaced water")
}

/// Gate 1: `∂β_{αβγ}/∂R_a` for one coordinate, all 27 field-index orders,
/// against the Richardson difference of the analytic `β` along that
/// coordinate (steps `h` and `h/2`, the convergence ratio on the largest
/// element inside `[3.5, 4.5]`); the permutation asymmetry over the field
/// slots of the unsymmetrized assembly.
#[test]
fn hyper_raman_derivative_matches_the_richardson_difference_of_the_analytic_beta() {
    let calculator = calculator();
    let molecule = distorted_water();
    let scf = options();
    let a = 4usize;
    let analytic = analytic_hyper_raman_derivatives(
        &calculator,
        &molecule,
        &scf,
        &AnalyticQuarticOptions::default(),
        &[a],
    )
    .expect("analytic hyper-Raman derivatives");
    assert!(analytic.converged, "a response solve did not converge");
    let scale = analytic.max_abs();
    eprintln!(
        "hyper-Raman: coordinate {a}, {} leg solves, {} pair solves, max |dβ/dR| {scale:.6e}, \
         max residual {:.2e}",
        analytic.leg_solves, analytic.pair_solves, analytic.max_residual
    );
    assert!(scale > 1.0e-1, "vacuous: max |dβ/dR| = {scale:.3e}");

    let beta_at = |step: f64| -> [[[f64; 3]; 3]; 3] {
        let beta =
            static_hyperpolarizability(&calculator, &displaced(&molecule, a, step), &scf, 1.0e-3)
                .expect("analytic β");
        assert!(
            matches!(beta.route, BetaRoute::Analytic2np1),
            "the reference β must be the analytic route, got {:?}",
            beta.route
        );
        beta.tensor
    };
    let h = 1.0e-3;
    let plus_h = beta_at(h);
    let minus_h = beta_at(-h);
    let plus_half = beta_at(0.5 * h);
    let minus_half = beta_at(-0.5 * h);
    let tensor = &analytic.dbeta_dr[0];
    let mut worst = 0.0_f64;
    let mut worst_index = [0usize; 3];
    let mut largest = 0.0_f64;
    let mut largest_ratio = 0.0_f64;
    for alpha in 0..3 {
        for beta in 0..3 {
            for gamma in 0..3 {
                let fd_h = (plus_h[alpha][beta][gamma] - minus_h[alpha][beta][gamma]) / (2.0 * h);
                let fd_half = (plus_half[alpha][beta][gamma] - minus_half[alpha][beta][gamma]) / h;
                let richardson = (4.0 * fd_half - fd_h) / 3.0;
                let value = tensor[alpha][beta][gamma];
                let delta = (value - richardson).abs();
                if delta > worst {
                    worst = delta;
                    worst_index = [alpha, beta, gamma];
                }
                if value.abs() > largest {
                    largest = value.abs();
                    largest_ratio = (value - fd_h).abs() / (value - fd_half).abs().max(1.0e-300);
                }
            }
        }
    }
    let asymmetry = analytic.field_permutation_asymmetry();
    eprintln!(
        "hyper-Raman vs Richardson FD of the analytic β along R_{a}: worst {worst:.3e} at \
         {worst_index:?} on scale {scale:.3e}; Richardson ratio on the largest element \
         ({largest:.3e}) {largest_ratio:.3}; field permutation asymmetry {asymmetry:.3e}"
    );
    assert!(
        (3.5..=4.5).contains(&largest_ratio),
        "Richardson ratio {largest_ratio:.3} outside [3.5, 4.5] on the largest element"
    );
    assert!(
        worst <= 1.0e-6 * scale,
        "dβ/dR vs Richardson FD of β: {worst:.3e} > 1e-6 × {scale:.3e}"
    );
    assert!(
        asymmetry <= 1.0e-7 * scale,
        "field permutation asymmetry {asymmetry:.3e} > 1e-7 × {scale:.3e}"
    );
}

#[test]
fn requested_coordinates_preserve_order_and_define_the_translation_check() {
    let calculator = calculator();
    let molecule = distorted_water();
    let scf = options();
    let options = AnalyticQuarticOptions::default();
    let run = |indices: &[usize]| {
        hyper_raman_report(&calculator, &molecule, &scf, &options, indices).unwrap()
    };
    let requested = [8, 0, 8, 4];
    let partial = run(&requested);
    assert!(partial.converged);
    assert_eq!(partial.derivatives.coordinates, requested);
    assert_eq!(partial.derivatives.dbeta_dr[0], partial.derivatives.dbeta_dr[2]);
    let mut max_gap = 0.0_f64;
    for (&coordinate, computed) in requested.iter().zip(&partial.derivatives.dbeta_dr) {
        let reference = run(&[coordinate]);
        assert!(reference.converged);
        for (a, b) in computed.iter().flatten().flatten().zip(
            reference.derivatives.dbeta_dr[0].iter().flatten().flatten(),
        ) {
            max_gap = max_gap.max((a - b).abs());
        }
    }
    assert!(max_gap < 1.0e-11);
    let reported_sum = |report: &gxtb_rs::response::hyper_raman::HyperRamanReport| {
        report.messages.iter().find(|line| line.contains("translational sum rule:"))
            .unwrap().to_owned()
    };
    assert!(reported_sum(&partial).contains("not evaluated"));
    assert!(reported_sum(&run(&[0, 1, 2])).contains("not evaluated"));
    let whole = run(&[8, 0, 6, 2, 5, 3, 4, 7, 8, 1]);
    assert!(whole.converged);
    let line = reported_sum(&whole);
    let measured: f64 = line.split_once(" = ").unwrap().1.split_whitespace()
        .next().unwrap().parse().unwrap();
    assert!(measured < 1.0e-8, "{line}");
    println!("hyper-Raman subset vs single-coordinate maximum error {max_gap:.3e}; {line}");
}

/// The typed refusals name their stage; malformed requests are input errors.
#[test]
fn hyper_raman_refusals_name_their_stage() {
    let calculator = calculator();
    let scf = options();
    let options = AnalyticQuarticOptions::default();
    let molecule = distorted_water();
    let err = analytic_hyper_raman_derivatives(&calculator, &molecule, &scf, &options, &[])
        .expect_err("empty request");
    assert!(matches!(err, GxtbError::InvalidInput(_)), "{err}");
    let err = analytic_hyper_raman_derivatives(&calculator, &molecule, &scf, &options, &[99])
        .expect_err("out of range");
    assert!(matches!(err, GxtbError::InvalidInput(_)), "{err}");
    let periodic = distorted_water().with_cell(
        Lattice::new([[20.0, 0.0, 0.0], [0.0, 20.0, 0.0], [0.0, 0.0, 20.0]]).expect("cell"),
    );
    let err = analytic_hyper_raman_derivatives(&calculator, &periodic, &scf, &options, &[0])
        .expect_err("periodic cell");
    match err {
        // The nuclear slots of a closed-shell cell are carried since the periodic frozen-kernel Jet;
        // the FIELD slots are the periodic d/dk field (the periodic electric-field response).
        GxtbError::NotImplemented { stage, .. } => assert!(
            stage.starts_with("the periodic electric-field response"),
            "{stage}"
        ),
        other => panic!("expected a typed refusal, got {other}"),
    }
    // An open shell is no longer refused: it routes to the per-spin engine
    // (the open-shell frozen-kernel engine, fourth increment), gated against the Richardson difference of
    // the open-shell analytic β in `tests/analytic_quartic_uhf.rs`.
}
