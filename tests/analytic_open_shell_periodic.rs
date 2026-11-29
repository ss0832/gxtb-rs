// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! periodic open-shell response: the analytic cubic and quartic force constants of an OPEN-SHELL
//! periodic (Γ) cell — the measurement the cell was refused for until
//!. Both routes are the per-spin engines the open-shell MOLECULE
//! already takes; what the cell adds is the unrestricted branch of the
//! density-Jet frozen functional under the periodic image sums, the per-spin
//! frozen pair objects of the frozen-kernel Jet on a cell, and the per-spin
//! second-order pairs on a periodic reference. The fixture is the distorted
//! NH₂ doublet in the COMPACT sheared cell of
//! `hessian::periodic::open_shell` (nearest image N–H contacts ~5.5 bohr),
//! off every symmetry element.
//!
//! 1. `Φ_ab,d` against the Richardson-arbitrated central difference of the
//!    open-shell PERIODIC analytic Hessian along `d` (cell preserved), AES
//!    off so both sides are analytic (provenance `Analytic`).
//! 2. `Φ_abc,d` against the Richardson difference of the open-shell periodic
//!    analytic CUBIC constants along `d` (the gate of 1 makes that reference
//!    trustworthy), plus one quadruple in another slot order (the
//!    permutation asymmetry of the unsymmetrized assembly).
//! 3. AES on: both routes report `Provenance::Analytic` and name no FD row
//!    (the periodic AES F_R ledger item closed), as a closed-shell cell does.
//! 4. Non-vacuity: the cell's constants differ from the same atoms without
//!    the cell by far more than the gates.

use gxtb_rs::hessian::analytic_hessian_report;
use gxtb_rs::molecule::{Atom, Molecule};
use gxtb_rs::periodic::Lattice;
use gxtb_rs::response::cubic_force::{AnalyticCubicOptions, analytic_cubic_force_constants_along};
use gxtb_rs::response::perturbation::Provenance;
use gxtb_rs::response::quartic_force::{
    AnalyticQuarticOptions, Slot, analytic_fourth_derivatives_along,
};
use gxtb_rs::{GeneratedScfOptions, GxtbCalculator, ParameterStore};

fn calculator() -> GxtbCalculator {
    GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"))
}

fn nh2_atoms() -> Vec<Atom> {
    vec![
        Atom {
            atomic_number: 7,
            position: [0.0, 0.0, 0.0],
        },
        Atom {
            atomic_number: 1,
            position: [1.50, 0.05, 1.20],
        },
        Atom {
            atomic_number: 1,
            position: [-1.46, 0.10, 1.25],
        },
    ]
}

fn compact_cell() -> Lattice {
    Lattice::new([[7.5, 0.0, 0.0], [0.3, 7.6, 0.0], [-0.2, 0.25, 7.4]]).expect("compact cell")
}

fn radical(atoms: Vec<Atom>, periodic: bool) -> Molecule {
    let molecule = Molecule::with_charge_and_multiplicity(atoms, 0, 2).expect("NH2 radical");
    if periodic {
        molecule.with_cell(compact_cell())
    } else {
        molecule
    }
}

fn displaced(coordinate: usize, step: f64, periodic: bool) -> Molecule {
    let mut atoms = nh2_atoms();
    atoms[coordinate / 3].position[coordinate % 3] += step;
    radical(atoms, periodic)
}

fn options(aes: bool) -> GeneratedScfOptions {
    let mut options = GeneratedScfOptions::default();
    // The closed-shell periodic gates' tolerances: the references are
    // DIFFERENCES of analytic objects, so their SCF noise is divided by the
    // step. (The ~1.5e-6 disagreement of two of seven cubic elements first
    // seen here was NOT that noise — it survived these tolerances, a 4× step
    // and an independent mixed difference of the gradient — but the D4
    // SCF-charge arm of the third-derivative kernel `g`, which summed the home
    // cell only; fixed, gated in `response::kernel_jet`.)
    options.scf.energy_tolerance = 1.0e-12;
    options.scf.density_tolerance = 1.0e-10;
    options.scf.residual_tolerance = 1.0e-10;
    options.include_aes = aes;
    options
}

fn unit_patterns() -> Vec<Vec<[f64; 3]>> {
    (0..9)
        .map(|coordinate| {
            let mut pattern = vec![[0.0; 3]; 3];
            pattern[coordinate / 3][coordinate % 3] = 1.0;
            pattern
        })
        .collect()
}

/// The coordinate every gate differentiates along (the first H, y).
const D: usize = 4;
/// The step of the Richardson ladders (`h`, `h/2`) — the closed-shell
/// periodic cubic and quartic gates' step, for the same reason as the
/// tolerances above.
const H: f64 = 4.0e-3;

/// Gate 1 (and 4): `Φ_ab,D` of the open-shell cell against the Richardson
/// difference of the open-shell PERIODIC analytic Hessian along `D`.
#[test]
fn open_shell_cell_cubic_matches_the_richardson_difference_of_the_periodic_uhf_hessian() {
    let calculator = calculator();
    let scf = options(false);
    let pairs: Vec<[usize; 2]> = vec![[0, 0], [0, 1], [1, 3], [2, 5], [3, 7], [4, 8], [4, 4]];
    let triples: Vec<[usize; 3]> = pairs.iter().map(|&[a, b]| [a, b, D]).collect();
    let started = std::time::Instant::now();
    let analytic = analytic_cubic_force_constants_along(
        &calculator,
        &radical(nh2_atoms(), true),
        &scf,
        &AnalyticCubicOptions::default(),
        &unit_patterns(),
        &triples,
    )
    .expect("the open-shell periodic cubic constants");
    let seconds = started.elapsed().as_secs_f64();
    assert!(analytic.converged, "a UCPHF leg did not converge");
    assert_eq!(
        analytic.provenance,
        Provenance::Analytic,
        "AES off must be analytic"
    );
    let scale = analytic.values.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    eprintln!(
        "periodic open-shell response cubic: {} triples of the NH2 cell in {seconds:.1} s, max |Φ| {scale:.6e}",
        triples.len()
    );
    assert!(scale > 1.0e-2, "vacuous: max |Φ| = {scale:.3e}");
    let hessian_at = |step: f64| {
        let report = analytic_hessian_report(&calculator, &displaced(D, step, true), &scf)
            .expect("the open-shell periodic analytic Hessian");
        assert!(report.converged, "the displaced Hessian did not converge");
        report.cartesian
    };
    let (plus_h, minus_h) = (hessian_at(H), hessian_at(-H));
    let (plus_half, minus_half) = (hessian_at(0.5 * H), hessian_at(-0.5 * H));
    let mut worst = 0.0_f64;
    let mut largest = (0.0_f64, 0.0_f64);
    for (index, &[a, b]) in pairs.iter().enumerate() {
        let fd_h = (plus_h[(a, b)] - minus_h[(a, b)]) / (2.0 * H);
        let fd_half = (plus_half[(a, b)] - minus_half[(a, b)]) / H;
        let richardson = (4.0 * fd_half - fd_h) / 3.0;
        let value = analytic.values[index];
        let delta = (value - richardson).abs();
        eprintln!(
            "  Φ[{a},{b},{D}]: analytic {value:+.10e}, Richardson {richardson:+.10e}, |Δ| {delta:.3e}"
        );
        worst = worst.max(delta);
        if value.abs() > largest.0 {
            let ratio = (value - fd_h).abs() / (value - fd_half).abs().max(1.0e-300);
            largest = (value.abs(), ratio);
        }
    }
    eprintln!(
        "periodic open-shell response cubic vs the Richardson FD of the periodic UHF Hessian along {D}: worst {worst:.3e} on \
         scale {scale:.3e}; ratio on the largest element {:.3}",
        largest.1
    );
    assert!(
        (3.5..=4.5).contains(&largest.1),
        "Richardson ratio {:.3} outside [3.5, 4.5] on the largest element",
        largest.1
    );
    assert!(
        worst <= 1.0e-6 * scale,
        "Φ vs the Richardson FD of the periodic UHF Hessian: {worst:.3e} > 1e-6 × {scale:.3e}"
    );
    // Non-vacuity: the same atoms without the cell.
    let molecular = analytic_cubic_force_constants_along(
        &calculator,
        &radical(nh2_atoms(), false),
        &scf,
        &AnalyticCubicOptions::default(),
        &unit_patterns(),
        &triples,
    )
    .expect("the molecular open-shell cubic constants");
    let separation = analytic
        .values
        .iter()
        .zip(molecular.values.iter())
        .fold(0.0_f64, |m, (p, q)| m.max((p - q).abs()));
    eprintln!(
        "periodic open-shell response cubic: the cell differs from the molecule by {separation:.3e}"
    );
    assert!(
        separation > 1.0e3 * worst.max(1.0e-14),
        "the periodic images do not reach the open-shell cubic ({separation:.3e})"
    );
}

/// Gate 2 (and 4): `Φ_abc,D` of the open-shell cell against the Richardson
/// difference of the open-shell PERIODIC analytic cubic constants along `D`,
/// and one quadruple re-assembled in another slot order.
#[test]
fn open_shell_cell_quartic_matches_the_richardson_difference_of_the_periodic_uhf_cubic() {
    let calculator = calculator();
    let scf = options(false);
    let base: Vec<[usize; 3]> = vec![[0, 0, 1], [0, 1, 2], [1, 3, 5], [2, 2, 6]];
    let permuted_from = [1usize, 3, 5, D];
    let permuted = [5usize, D, 1, 3];
    let slots = |q: [usize; 4]| q.map(Slot::Pattern);
    let mut quadruples: Vec<[Slot; 4]> =
        base.iter().map(|&[a, b, c]| slots([a, b, c, D])).collect();
    quadruples.push(slots(permuted));
    let started = std::time::Instant::now();
    let analytic = analytic_fourth_derivatives_along(
        &calculator,
        &radical(nh2_atoms(), true),
        &scf,
        &AnalyticQuarticOptions::default(),
        &unit_patterns(),
        &quadruples,
    )
    .expect("the open-shell periodic quartic constants");
    let seconds = started.elapsed().as_secs_f64();
    assert!(analytic.converged, "a response solve did not converge");
    assert_eq!(
        analytic.provenance,
        Provenance::Analytic,
        "AES off must be analytic"
    );
    let scale = analytic.values.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    eprintln!(
        "periodic open-shell response quartic: {} quadruples of the NH2 cell in {seconds:.1} s ({} leg solves, {} pair \
         solves), max |Φ| {scale:.6e}; {:?}",
        quadruples.len(),
        analytic.leg_solves,
        analytic.pair_solves,
        analytic.warnings
    );
    assert!(scale > 1.0e-2, "vacuous: max |Φ| = {scale:.3e}");
    let cubic_at = |step: f64| -> Vec<f64> {
        let cubic = analytic_cubic_force_constants_along(
            &calculator,
            &displaced(D, step, true),
            &scf,
            &AnalyticCubicOptions::default(),
            &unit_patterns(),
            &base,
        )
        .expect("the displaced open-shell periodic cubic constants");
        assert!(
            cubic.converged,
            "a UCPHF leg of the reference cubic did not converge"
        );
        cubic.values
    };
    let (plus_h, minus_h) = (cubic_at(H), cubic_at(-H));
    let (plus_half, minus_half) = (cubic_at(0.5 * H), cubic_at(-0.5 * H));
    let mut worst = 0.0_f64;
    let mut largest = (0.0_f64, 0.0_f64);
    for (index, q) in base.iter().enumerate() {
        let fd_h = (plus_h[index] - minus_h[index]) / (2.0 * H);
        let fd_half = (plus_half[index] - minus_half[index]) / H;
        let richardson = (4.0 * fd_half - fd_h) / 3.0;
        let value = analytic.values[index];
        let delta = (value - richardson).abs();
        eprintln!(
            "  Φ[{},{},{},{D}]: analytic {value:+.10e}, Richardson {richardson:+.10e}, |Δ| {delta:.3e}",
            q[0], q[1], q[2]
        );
        worst = worst.max(delta);
        if value.abs() > largest.0 {
            let ratio = (value - fd_h).abs() / (value - fd_half).abs().max(1.0e-300);
            largest = (value.abs(), ratio);
        }
    }
    let original = base
        .iter()
        .position(|q| [q[0], q[1], q[2], D] == permuted_from)
        .expect("the permuted quadruple's original");
    let asymmetry = (analytic.values[original] - analytic.values[base.len()]).abs();
    eprintln!(
        "periodic open-shell response quartic vs the Richardson FD of the periodic UHF cubic along {D}: worst {worst:.3e} on \
         scale {scale:.3e}; ratio on the largest element {:.3}; permutation {permuted_from:?} vs \
         {permuted:?}: asymmetry {asymmetry:.3e}",
        largest.1
    );
    assert!(
        (3.5..=4.5).contains(&largest.1),
        "Richardson ratio {:.3} outside [3.5, 4.5] on the largest element",
        largest.1
    );
    assert!(
        worst <= 1.0e-6 * scale,
        "Φ_abcd vs the Richardson FD of the periodic UHF cubic: {worst:.3e} > 1e-6 × {scale:.3e}"
    );
    assert!(
        asymmetry <= 1.0e-7 * scale,
        "permutation asymmetry {asymmetry:.3e} > 1e-7 × {scale:.3e}"
    );
    // Non-vacuity: the same atoms without the cell.
    let molecular = analytic_fourth_derivatives_along(
        &calculator,
        &radical(nh2_atoms(), false),
        &scf,
        &AnalyticQuarticOptions::default(),
        &unit_patterns(),
        &quadruples[..1],
    )
    .expect("the molecular open-shell quartic constant");
    let separation = (analytic.values[0] - molecular.values[0]).abs();
    eprintln!(
        "periodic open-shell response quartic: the cell differs from the molecule by {separation:.3e}"
    );
    assert!(
        separation > 1.0e3 * worst.max(1.0e-14),
        "the periodic images do not reach the open-shell quartic ({separation:.3e})"
    );
}

/// Gate 3: with AES on, both routes report `Provenance::Analytic` and name
/// no FD row — the periodic AES F_R ledger item closed (the periodic AES `F_R` terms
/// are analytic), the rule a closed-shell cell follows.
#[test]
fn open_shell_cell_with_aes_is_analytic() {
    let calculator = calculator();
    let scf = options(true);
    let molecule = radical(nh2_atoms(), true);
    let cubic = analytic_cubic_force_constants_along(
        &calculator,
        &molecule,
        &scf,
        &AnalyticCubicOptions::default(),
        &unit_patterns(),
        &[[0, 1, D]],
    )
    .expect("the open-shell periodic cubic constant with AES");
    assert_eq!(
        cubic.provenance,
        Provenance::Analytic,
        "{:?}",
        cubic.warnings
    );
    assert!(
        !cubic
            .warnings
            .iter()
            .any(|line| line.contains("[provenance]")),
        "no FD row may be claimed: {:?}",
        cubic.warnings
    );
    let quartic = analytic_fourth_derivatives_along(
        &calculator,
        &molecule,
        &scf,
        &AnalyticQuarticOptions::default(),
        &unit_patterns(),
        &[[
            Slot::Pattern(0),
            Slot::Pattern(1),
            Slot::Pattern(2),
            Slot::Pattern(D),
        ]],
    )
    .expect("the open-shell periodic quartic constant with AES");
    assert_eq!(
        quartic.provenance,
        Provenance::Analytic,
        "{:?}",
        quartic.warnings
    );
    assert!(
        !quartic
            .warnings
            .iter()
            .any(|line| line.contains("[provenance]")),
        "no FD row may be claimed: {:?}",
        quartic.warnings
    );
    eprintln!(
        "periodic open-shell response with AES: cubic {:+.10e} ({:?}), quartic {:+.10e} ({:?})",
        cubic.values[0], cubic.provenance, quartic.values[0], quartic.provenance
    );
}
