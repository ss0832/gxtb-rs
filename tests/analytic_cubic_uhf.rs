// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Analytic cubic force constants of an OPEN-SHELL reference (the open-shell frozen-kernel engine:
//! `response::cubic_force` on the coupled-UCPHF per-spin legs, the open-shell
//! density-Jet frozen functional and the unrestricted `2n+1` assembly):
//! `Φ_ab,d` against the Richardson difference of the ANALYTIC UHF Hessian
//! along one coordinate, the permutation asymmetry of the unsymmetrized
//! assembly, the translational sum rule, and the provenance.

use gxtb_rs::calculator::GxtbCalculator;
use gxtb_rs::hessian::analytic_hessian;
use gxtb_rs::integrals::GeneratedScfOptions;
use gxtb_rs::molecule::{Atom, Molecule};
use gxtb_rs::parameters::ParameterStore;
use gxtb_rs::response::cubic_force::{AnalyticCubicOptions, analytic_cubic_force_constants};
use gxtb_rs::response::perturbation::Provenance;

fn calculator() -> GxtbCalculator {
    GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"))
}

/// A distorted NH₂ radical (doublet): no symmetry, a genuinely open shell.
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

/// The full open-shell tensor against the Richardson difference of the
/// analytic UHF Hessian along `d` (every `Φ_ab,d`), the Richardson ratio on
/// the largest element, the permutation asymmetry and the translational sum
/// rule.
#[test]
fn open_shell_cubic_tensor_matches_the_richardson_difference_of_the_uhf_hessian() {
    let calculator = calculator();
    let molecule = amino_radical();
    let scf = options();
    let ndof = 3 * molecule.len();
    let analytic = analytic_cubic_force_constants(
        &calculator,
        &molecule,
        &scf,
        &AnalyticCubicOptions::default(),
    )
    .expect("open-shell analytic cubic force constants");
    assert!(analytic.converged, "a UCPHF leg did not converge");
    assert_eq!(analytic.provenance, Provenance::Analytic);
    let scale = analytic.max_abs();
    eprintln!(
        "open-shell cubic FC: {} evaluations, {} leg solves, max |Φ| {scale:.6e}, permutation \
         asymmetry {:.3e}, translation residual {:.3e}",
        analytic.evaluations,
        analytic.solve_count,
        analytic.permutation_asymmetry,
        analytic.translation_residual
    );
    assert!(scale > 1.0e-2, "vacuous: max |Φ| = {scale:.3e}");

    let d = 4usize;
    let hessian_at = |step: f64| {
        analytic_hessian(&calculator, &displaced(&molecule, d, step), &scf).expect("UHF Hessian")
    };
    let h = 1.0e-3;
    let plus_h = hessian_at(h);
    let minus_h = hessian_at(-h);
    let plus_half = hessian_at(0.5 * h);
    let minus_half = hessian_at(-0.5 * h);
    let mut worst = 0.0_f64;
    let mut worst_pair = (0usize, 0usize);
    let mut largest = 0.0_f64;
    let mut largest_ratio = 0.0_f64;
    for a in 0..ndof {
        for b in 0..ndof {
            let fd_h = (plus_h[(a, b)] - minus_h[(a, b)]) / (2.0 * h);
            let fd_half = (plus_half[(a, b)] - minus_half[(a, b)]) / h;
            let richardson = (4.0 * fd_half - fd_h) / 3.0;
            let value = analytic.cartesian[a][b][d];
            let delta = (value - richardson).abs();
            if delta > worst {
                worst = delta;
                worst_pair = (a, b);
            }
            if value.abs() > largest {
                largest = value.abs();
                largest_ratio = (value - fd_h).abs() / (value - fd_half).abs().max(1.0e-300);
            }
        }
    }
    eprintln!(
        "open-shell cubic FC vs Richardson FD of the UHF Hessian along {d}: worst {worst:.3e} at \
         {worst_pair:?} on scale {scale:.3e}; Richardson ratio on the largest element \
         ({largest:.3e}) {largest_ratio:.3}"
    );
    assert!(
        (3.5..=4.5).contains(&largest_ratio),
        "Richardson ratio {largest_ratio:.3} outside [3.5, 4.5] on the largest element"
    );
    assert!(
        worst <= 1.0e-6 * scale,
        "Φ_ab,d vs Richardson FD of the UHF Hessian: {worst:.3e} > 1e-6 × {scale:.3e}"
    );
    assert!(
        analytic.permutation_asymmetry <= 1.0e-7 * scale,
        "permutation asymmetry {:.3e} > 1e-7 × {scale:.3e}",
        analytic.permutation_asymmetry
    );
    assert!(
        analytic.translation_residual <= 1.0e-7 * scale,
        "translational sum rule {:.3e} > 1e-7 × {scale:.3e}",
        analytic.translation_residual
    );
}
