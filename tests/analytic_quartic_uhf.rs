// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! The OPEN-SHELL mixed `2n+2` engine (`response::quartic_force_uhf`, the open-shell frozen-kernel engine
//! fourth increment): quartic force constants `Φ_abc,d` of a distorted NH₂
//! doublet against the Richardson difference of the open-shell ANALYTIC cubic
//! force constants along `d`, the permutation asymmetry of the unsymmetrized
//! assembly; and mixed `(R, F, F, F)` derivatives against the Richardson
//! difference of the open-shell analytic `β` along the same coordinate.

use gxtb_rs::calculator::GxtbCalculator;
use gxtb_rs::integrals::GeneratedScfOptions;
use gxtb_rs::molecule::{Atom, Molecule};
use gxtb_rs::parameters::ParameterStore;
use gxtb_rs::response::cubic_force::{AnalyticCubicOptions, analytic_cubic_force_constants};
use gxtb_rs::response::hyperpolarizability::{BetaRoute, static_hyperpolarizability};
use gxtb_rs::response::perturbation::Provenance;
use gxtb_rs::response::quartic_force::{
    AnalyticQuarticOptions, Slot, analytic_fourth_derivatives_along,
    analytic_quartic_force_constants,
};

fn calculator() -> GxtbCalculator {
    GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"))
}

/// A distorted NH₂ radical (doublet): no symmetry, a genuinely open shell
/// (the fixture of the open-shell cubic gate).
fn amino_radical() -> Molecule {
    let atom = |z: u8, position: [f64; 3]| Atom {
        atomic_number: z,
        position,
    };
    Molecule::with_charge_and_multiplicity(
        vec![
            atom(7, [0.02, 0.03, 0.05]),
            atom(1, [1.52, 1.21, -0.10]),
            atom(1, [-1.55, 1.15, 0.20]),
        ],
        0,
        2,
    )
    .expect("NH2 radical")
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
    Molecule::with_charge_and_multiplicity(
        atoms,
        molecule.total_charge(),
        molecule.spin_multiplicity(),
    )
    .expect("displaced radical")
}

/// Gate 1: five `Φ_abc,4` of the doublet (four atoms' worth of slot
/// combinations, both axes) against the Richardson difference of the
/// open-shell analytic cubic tensor along `d = 4` (steps `h`, `h/2`, the
/// convergence ratio on the largest element inside `[3.5, 4.5]`), plus one
/// quadruple re-assembled in another slot order (the permutation asymmetry
/// of the unsymmetrized per-spin assembly).
///
/// Runtime 1264 s single-threaded: six quadruples of the open-shell engine
/// (~30 density-Jet evaluations of orders 3-4 each, on per-spin densities)
/// plus FOUR full open-shell cubic TENSORS as the reference, which dominate.
/// Measured: worst 3.445e-10 on a 1.795 scale, ratio 3.996, permutation
/// 8.840e-14.
#[test]
fn open_shell_quartic_matches_the_richardson_difference_of_the_uhf_cubic() {
    let calculator = calculator();
    let molecule = amino_radical();
    let scf = options();
    let d = 4usize;
    let base: Vec<[usize; 4]> = vec![
        [0, 0, 1, d],
        [0, 1, 2, d],
        [1, 3, 5, d],
        [2, 2, 6, d],
        [0, 4, 8, d],
    ];
    let permuted: ([usize; 4], [usize; 4]) = ([1, 3, 5, d], [5, d, 1, 3]);
    let mut quadruples = base.clone();
    quadruples.push(permuted.1);
    let analytic = analytic_quartic_force_constants(
        &calculator,
        &molecule,
        &scf,
        &AnalyticQuarticOptions::default(),
        &quadruples,
    )
    .expect("open-shell analytic quartic force constants");
    assert!(analytic.converged, "a response solve did not converge");
    assert_eq!(analytic.provenance, Provenance::Analytic);
    assert_eq!(analytic.leg_solves, 3 * molecule.len());
    let scale = analytic.max_abs();
    eprintln!(
        "open-shell quartic FC: {} quadruples, {} leg solves, {} pair solves, max |Φ| {scale:.6e}, \
         max residual {:.2e}",
        quadruples.len(),
        analytic.leg_solves,
        analytic.pair_solves,
        analytic.max_residual
    );
    assert!(scale > 1.0e-2, "vacuous: max |Φ| = {scale:.3e}");

    let cubic_options = AnalyticCubicOptions::default();
    let cubic_at = |step: f64| -> Vec<Vec<Vec<f64>>> {
        let cubic = analytic_cubic_force_constants(
            &calculator,
            &displaced(&molecule, d, step),
            &scf,
            &cubic_options,
        )
        .expect("open-shell analytic cubic force constants");
        assert!(
            cubic.converged,
            "a UCPHF leg of the reference cubic did not converge"
        );
        cubic.cartesian
    };
    let h = 1.0e-3;
    let plus_h = cubic_at(h);
    let minus_h = cubic_at(-h);
    let plus_half = cubic_at(0.5 * h);
    let minus_half = cubic_at(-0.5 * h);
    let mut worst = 0.0_f64;
    let mut worst_quadruple = [0usize; 4];
    let mut largest = 0.0_f64;
    let mut largest_ratio = 0.0_f64;
    for (index, q) in base.iter().enumerate() {
        let [a, b, c, _] = *q;
        let fd_h = (plus_h[a][b][c] - minus_h[a][b][c]) / (2.0 * h);
        let fd_half = (plus_half[a][b][c] - minus_half[a][b][c]) / h;
        let richardson = (4.0 * fd_half - fd_h) / 3.0;
        let value = analytic.values[index];
        let delta = (value - richardson).abs();
        eprintln!(
            "  Φ{q:?}: analytic {value:+.10e}, Richardson {richardson:+.10e}, |Δ| {delta:.3e}"
        );
        if delta > worst {
            worst = delta;
            worst_quadruple = *q;
        }
        if value.abs() > largest {
            largest = value.abs();
            largest_ratio = (value - fd_h).abs() / (value - fd_half).abs().max(1.0e-300);
        }
    }
    let original_index = base
        .iter()
        .position(|q| *q == permuted.0)
        .expect("original quadruple");
    let asymmetry = (analytic.values[original_index] - analytic.values[base.len()]).abs();
    eprintln!(
        "open-shell quartic FC vs Richardson FD of the UHF cubic along d = {d}: worst {worst:.3e} \
         at {worst_quadruple:?} on scale {scale:.3e}; Richardson ratio on the largest element \
         ({largest:.3e}) {largest_ratio:.3}; permutation {:?} vs {:?}: asymmetry {asymmetry:.3e}",
        permuted.0, permuted.1
    );
    assert!(
        (3.5..=4.5).contains(&largest_ratio),
        "Richardson ratio {largest_ratio:.3} outside [3.5, 4.5] on the largest element"
    );
    assert!(
        worst <= 1.0e-6 * scale,
        "Φ_abcd vs Richardson FD of the open-shell cubic: {worst:.3e} > 1e-6 × {scale:.3e}"
    );
    assert!(
        asymmetry <= 1.0e-7 * scale,
        "permutation asymmetry {asymmetry:.3e} > 1e-7 × {scale:.3e}"
    );
}

/// Gate 2: three mixed `(R_4, F, F, F)` derivatives of the doublet (the
/// hyper-Raman elements `−∂β_{αβγ}/∂R_4`) against the Richardson difference
/// of the open-shell ANALYTIC `β` along `R_4`, plus one field-order
/// permutation of the unsymmetrized assembly.
///
/// Runtime 315 s single-threaded (the reference is the analytic open-shell
/// beta, three UCPHF solves per displacement, not a tensor). Measured: worst
/// 3.401e-9 on a 1.721 scale, ratio 3.872, slot-order asymmetry 2.910e-12.
#[test]
fn open_shell_mixed_field_quadruples_match_the_richardson_difference_of_the_uhf_beta() {
    let calculator = calculator();
    let molecule = amino_radical();
    let scf = options();
    let a = 4usize;
    let nat = molecule.len();
    let mut pattern = vec![[0.0_f64; 3]; nat];
    pattern[a / 3][a % 3] = 1.0;
    let orders: Vec<[usize; 3]> = vec![[0, 0, 2], [1, 2, 0], [2, 2, 2]];
    let mut quadruples: Vec<[Slot; 4]> = orders
        .iter()
        .map(|[x, y, z]| {
            [
                Slot::Pattern(0),
                Slot::Field(*x),
                Slot::Field(*y),
                Slot::Field(*z),
            ]
        })
        .collect();
    // The same element as orders[1] in another slot order.
    quadruples.push([
        Slot::Field(2),
        Slot::Pattern(0),
        Slot::Field(0),
        Slot::Field(1),
    ]);
    let mixed = analytic_fourth_derivatives_along(
        &calculator,
        &molecule,
        &scf,
        &AnalyticQuarticOptions::default(),
        &[pattern],
        &quadruples,
    )
    .expect("open-shell mixed fourth derivatives");
    assert!(mixed.converged, "a response solve did not converge");
    assert_eq!(mixed.provenance, Provenance::Analytic);
    assert_eq!(mixed.leg_solves, 3 * nat + 3);
    let scale = mixed.max_abs();
    eprintln!(
        "open-shell (R,F,F,F): {} leg solves, {} pair solves, max |Φ| {scale:.6e}, max residual {:.2e}",
        mixed.leg_solves, mixed.pair_solves, mixed.max_residual
    );
    assert!(scale > 1.0e-1, "vacuous: max |Φ| = {scale:.3e}");

    let beta_at = |step: f64| -> [[[f64; 3]; 3]; 3] {
        let beta =
            static_hyperpolarizability(&calculator, &displaced(&molecule, a, step), &scf, 1.0e-3)
                .expect("open-shell analytic β");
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
    let mut worst = 0.0_f64;
    let mut largest = 0.0_f64;
    let mut largest_ratio = 0.0_f64;
    for (index, [x, y, z]) in orders.iter().enumerate() {
        let fd_h = (plus_h[*x][*y][*z] - minus_h[*x][*y][*z]) / (2.0 * h);
        let fd_half = (plus_half[*x][*y][*z] - minus_half[*x][*y][*z]) / h;
        let richardson = (4.0 * fd_half - fd_h) / 3.0;
        // β = −∂³E/∂F³, so ∂β/∂R = −Φ(R, F, F, F).
        let value = -mixed.values[index];
        let delta = (value - richardson).abs();
        eprintln!(
            "  ∂β_{x}{y}{z}/∂R_{a}: analytic {value:+.10e}, Richardson {richardson:+.10e}, |Δ| {delta:.3e}"
        );
        worst = worst.max(delta);
        if value.abs() > largest {
            largest = value.abs();
            largest_ratio = (value - fd_h).abs() / (value - fd_half).abs().max(1.0e-300);
        }
    }
    let asymmetry = (mixed.values[1] - mixed.values[3]).abs();
    eprintln!(
        "open-shell (R,F,F,F) vs Richardson FD of the UHF β along R_{a}: worst {worst:.3e} on scale \
         {scale:.3e}; Richardson ratio on the largest element ({largest:.3e}) {largest_ratio:.3}; \
         slot-order asymmetry {asymmetry:.3e}"
    );
    assert!(
        (3.5..=4.5).contains(&largest_ratio),
        "Richardson ratio {largest_ratio:.3} outside [3.5, 4.5] on the largest element"
    );
    assert!(
        worst <= 1.0e-6 * scale,
        "∂β/∂R vs Richardson FD of the open-shell β: {worst:.3e} > 1e-6 × {scale:.3e}"
    );
    assert!(
        asymmetry <= 1.0e-7 * scale,
        "slot-order asymmetry {asymmetry:.3e} > 1e-7 × {scale:.3e}"
    );
}
