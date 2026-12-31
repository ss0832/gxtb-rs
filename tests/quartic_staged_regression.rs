// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! The §12 PERF routes of the analytic quartic engine (the staged geometry
//! factors and the polarization identity in `quadruple_frozen`):
//!
//! 1. a REGRESSION gate: eight methanol quadruples (unit-direction diagonal,
//!    semi-diagonal and fully mixed, the last coordinates included) against
//!    the values the engine produced before the PERF change (tree d3518e7,
//!    printed to 17 digits by the probe below);
//! 2. the PERF probe itself (`#[ignore]`d; run by hand with
//!    `RUST_GXTB_PROFILE=1`), which prints every value to
//!    `QUARTIC_PROBE_OUT` and the stage split from the profiler.
//!
//! The pointwise identities behind the change (each route against the
//! one-seed Jet it replaces) are the unit gates
//! `response::quartic_force::staging_tests`.

use gxtb_rs::calculator::GxtbCalculator;
use gxtb_rs::integrals::GeneratedScfOptions;
use gxtb_rs::molecule::{Atom, Molecule};
use gxtb_rs::parameters::ParameterStore;
use gxtb_rs::response::quartic_force::{AnalyticQuarticOptions, analytic_quartic_force_constants};

fn calculator() -> GxtbCalculator {
    GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"))
}

fn options() -> GeneratedScfOptions {
    let mut options = GeneratedScfOptions::default();
    options.scf.energy_tolerance = 1.0e-11;
    options.scf.density_tolerance = 1.0e-9;
    options.scf.residual_tolerance = 1.0e-9;
    options
}

fn atom(z: u8, position: [f64; 3]) -> Atom {
    Atom { atomic_number: z, position }
}

fn methanol() -> Molecule {
    Molecule::new(
        vec![
            atom(6, [0.02, -0.03, 0.01]),
            atom(8, [2.70, 0.05, -0.04]),
            atom(1, [3.25, 1.62, 0.12]),
            atom(1, [-0.70, 1.92, 0.08]),
            atom(1, [-0.66, -1.02, 1.70]),
            atom(1, [-0.61, -0.98, -1.72]),
        ],
        0,
    )
    .expect("methanol")
}

fn quadruples(ndof: usize) -> Vec<[usize; 4]> {
    let mut out = vec![
        [0, 0, 0, 0],
        [0, 0, 1, 1],
        [0, 1, 2, 3],
        [1, 1, 1, 4],
        [2, 3, 4, 5],
        [0, 0, 0, 5],
    ];
    out.push([ndof - 1, ndof - 2, 1, 0]);
    out.push([ndof - 1, ndof - 1, ndof - 3, 2]);
    out
}

/// Values of [`quadruples`] on [`methanol`] before the PERF change.
const BEFORE: [f64; 8] = [
    2.05029904388072826e0,
    -2.22345133413572121e-1,
    -5.54853947829201093e-4,
    1.13127150335218613e-1,
    -4.43838659861090848e-2,
    6.50748768264510641e-2,
    2.22015324360872790e-1,
    -8.29593214047480543e-1,
];

/// The PERF routes reorder sums (an eight-term polarization sum, shorter
/// staged products), so equality holds to rounding, not bit for bit. The
/// bound `1e-12 · max|Φ|` is three orders above the measured worst
/// (`8.7e-16` absolute at `max|Φ| = 2.05`) and eight below the
/// `1e-4`-relative Richardson gates of `tests/analytic_quartic.rs`.
#[test]
fn the_staged_and_polarized_quartic_reproduces_the_pre_perf_values() {
    let calc = calculator();
    let molecule = methanol();
    let q = quadruples(3 * molecule.len());
    let result = analytic_quartic_force_constants(&calc, &molecule, &options(), &AnalyticQuarticOptions::default(), &q)
        .expect("quartic");
    assert!(result.converged);
    let scale = BEFORE.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    for ((quadruple, value), before) in q.iter().zip(&result.values).zip(BEFORE) {
        let difference = (value - before).abs();
        eprintln!("{quadruple:?}: {value:.17e} (before {before:.17e}, |Δ| {difference:.2e})");
        assert!(difference <= 1e-12 * scale, "{quadruple:?}: {value} against {before}");
    }
}

#[test]
#[ignore = "PERF probe: run by hand"]
fn quartic_perf_probe_methanol() {
    let calc = calculator();
    let molecule = methanol();
    let q = quadruples(3 * molecule.len());
    let start = std::time::Instant::now();
    let result = analytic_quartic_force_constants(&calc, &molecule, &options(), &AnalyticQuarticOptions::default(), &q)
        .expect("quartic");
    let seconds = start.elapsed().as_secs_f64();
    let mut text = String::new();
    for (quadruple, value) in q.iter().zip(&result.values) {
        text.push_str(&format!("{quadruple:?} {value:.17e}\n"));
    }
    eprintln!("{text}methanol: {} quadruples in {seconds:.2} s", q.len());
    if let Ok(path) = std::env::var("QUARTIC_PROBE_OUT") {
        std::fs::write(path, &text).expect("write");
    }
    gxtb_rs::profiler::print_profile_report();
}

/// A non-planar CH2F radical (doublet, no symmetry): the open-shell engine's
/// staged route against its one-seed route.
fn fluoromethyl() -> Molecule {
    Molecule::with_charge_and_multiplicity(
        vec![
            atom(6, [0.01, -0.02, 0.03]),
            atom(9, [2.55, 0.04, -0.06]),
            atom(1, [-0.95, 1.78, 0.22]),
            atom(1, [-0.90, -1.70, 0.35]),
        ],
        0,
        2,
    )
    .expect("CH2F radical")
}

fn open_shell_quadruples() -> Vec<[usize; 4]> {
    vec![[0, 0, 0, 0], [0, 1, 2, 3], [1, 1, 4, 4], [11, 7, 3, 0]]
}

#[test]
#[ignore = "PERF probe: run by hand (twice: with and without DIAG_QUARTIC_UNSTAGED)"]
fn quartic_perf_probe_open_shell() {
    let calc = calculator();
    let molecule = fluoromethyl();
    let q = open_shell_quadruples();
    let start = std::time::Instant::now();
    let result = analytic_quartic_force_constants(&calc, &molecule, &options(), &AnalyticQuarticOptions::default(), &q)
        .expect("open-shell quartic");
    let seconds = start.elapsed().as_secs_f64();
    for (quadruple, value) in q.iter().zip(&result.values) {
        eprintln!("{quadruple:?} {value:.17e}");
    }
    eprintln!("CH2F: {} quadruples in {seconds:.2} s", q.len());
    gxtb_rs::profiler::print_profile_report();
}

/// Values of [`open_shell_quadruples`] on [`fluoromethyl`] before the PERF
/// change (the one-seed route, `DIAG_QUARTIC_UNSTAGED` and
/// `DIAG_QUARTIC_UNPOLARIZED`, which is the pre-change code path).
const OPEN_SHELL_BEFORE: [f64; 4] = [
    2.49356501988835788e0,
    1.53436710742167574e-2,
    3.79927380192468037e-2,
    4.42676428639775070e-3,
];

/// The open-shell engine's staged and polarized route against its pre-change
/// values; the bound and its reason are those of the closed-shell gate.
#[test]
fn the_staged_and_polarized_open_shell_quartic_reproduces_the_pre_perf_values() {
    let calc = calculator();
    let molecule = fluoromethyl();
    let q = open_shell_quadruples();
    let result = analytic_quartic_force_constants(&calc, &molecule, &options(), &AnalyticQuarticOptions::default(), &q)
        .expect("open-shell quartic");
    assert!(result.converged);
    let scale = OPEN_SHELL_BEFORE.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    for ((quadruple, value), before) in q.iter().zip(&result.values).zip(OPEN_SHELL_BEFORE) {
        let difference = (value - before).abs();
        eprintln!("{quadruple:?}: {value:.17e} (before {before:.17e}, |Δ| {difference:.2e})");
        assert!(difference <= 1e-12 * scale, "{quadruple:?}: {value} against {before}");
    }
}
