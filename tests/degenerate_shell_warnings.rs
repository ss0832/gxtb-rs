// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Derivatives of an open-shell state that fills one component of a
//! degenerate shell carry `WARNING [degenerate-shell]`
//! (`response::degenerate_shell::derivative_warning`): the values are those
//! of the kept state, and near the symmetric geometry the lowest energy
//! changes to a neighbouring state under small displacements or fields.

use gxtb_rs::diagnostics::warning_sink::capture;
use gxtb_rs::hessian::analytic_hessian_report;
use gxtb_rs::response::apt::analytic_apt;
use gxtb_rs::response::cubic_force::{AnalyticCubicOptions, analytic_cubic_force_constants_along};
use gxtb_rs::response::degenerate_shell::DERIVATIVE_PREFIX;
use gxtb_rs::response::hyperpolarizability::analytic_hyperpolarizability;
use gxtb_rs::response::polarizability::static_polarizability;
use gxtb_rs::response::quartic_force::{AnalyticQuarticOptions, analytic_quartic_force_constants_along};
use gxtb_rs::response::raman::analytic_raman_tensor;
use gxtb_rs::{Atom, GeneratedScfOptions, GxtbCalculator, Molecule, ParameterStore};

const ANGSTROM: f64 = 1.0 / 0.529177210544;

fn calculator() -> GxtbCalculator {
    GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"))
}

fn turn(k: usize) -> [[f64; 3]; 3] {
    let q: [f64; 4] = match k {
        0 => [1.0, 0.0, 0.0, 0.0],
        1 => [0.83, 0.31, -0.42, 0.19],
        _ => [0.12, -0.71, 0.35, 0.60],
    };
    let n = q.iter().map(|x| x * x).sum::<f64>().sqrt();
    let [w, x, y, z] = q.map(|v| v / n);
    [
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
        [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
        [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
    ]
}

fn placed(atoms: &[(u8, [f64; 3])], k: usize, charge: i32, multiplicity: u8) -> Molecule {
    let r = turn(k);
    Molecule::with_charge_and_multiplicity(
        atoms
            .iter()
            .map(|&(z, p)| Atom {
                atomic_number: z,
                position: std::array::from_fn(|row| ANGSTROM * (r[row][0] * p[0] + r[row][1] * p[1] + r[row][2] * p[2])),
            })
            .collect(),
        charge,
        multiplicity,
    )
    .expect("molecule")
}

/// Methoxy, C3v, with its three hydrogens moved by `size` Å in a fixed
/// direction that breaks every symmetry.
fn ch3o(size: f64) -> Vec<(u8, [f64; 3])> {
    let (s, c) = (110f64.to_radians().sin(), 110f64.to_radians().cos());
    let mut atoms = vec![(6u8, [0.0, 0.0, 0.0]), (8, [0.0, 0.0, 1.37])];
    atoms.extend((0..3).map(|i| {
        let p = 2.0 * std::f64::consts::PI * i as f64 / 3.0;
        (1u8, [1.10 * s * p.cos(), 1.10 * s * p.sin(), 1.10 * c])
    }));
    atoms[2].1[0] += size;
    atoms[3].1[1] -= 0.7 * size;
    atoms[4].1[2] += 0.4 * size;
    atoms
}

fn flagged(lines: &[String]) -> usize {
    lines.iter().filter(|line| line.starts_with(DERIVATIVE_PREFIX)).count()
}

/// Along a growing distortion the warning is on, then off, and never back
/// on; at every stage it is the same in three orientations, and the Hessian
/// and the polarizability agree. Every stage is checked, not only the ends.
#[test]
fn the_warning_fades_once_along_a_distortion_and_is_the_same_in_every_orientation() {
    let calc = calculator();
    let options = GeneratedScfOptions::default();
    let ladder = [0.0, 1e-4, 1e-3, 1e-2, 3e-2, 6e-2, 1e-1, 2e-1];
    let mut seen = Vec::new();
    for size in ladder {
        let mut at_stage = Vec::new();
        for k in 0..3 {
            let molecule = placed(&ch3o(size), k, 0, 2);
            let (alpha, lines) = capture(|| static_polarizability(&calc, &molecule, &options));
            alpha.expect("polarizability");
            let (hessian, hessian_lines) = capture(|| analytic_hessian_report(&calc, &molecule, &options));
            let hessian = hessian.expect("Hessian");
            let on = flagged(&lines) == 1;
            assert!(flagged(&lines) <= 1, "{size:e} Å, orientation {k}: {lines:?}");
            assert_eq!(flagged(&hessian_lines) == 1, on, "{size:e} Å, orientation {k}: {hessian_lines:?}");
            assert_eq!(hessian.warnings.iter().any(|w| w.starts_with(DERIVATIVE_PREFIX)), on, "{size:e} Å");
            at_stage.push(on);
        }
        assert!(at_stage.iter().all(|&on| on == at_stage[0]), "{size:e} Å: {at_stage:?} over the orientations");
        seen.push((size, at_stage[0]));
    }
    println!("{seen:?}");
    assert!(seen[0].1, "the symmetric geometry must warn: {seen:?}");
    assert!(!seen[seen.len() - 1].1, "0.2 Å must not warn: {seen:?}");
    let first_off = seen.iter().position(|&(_, on)| !on).expect("an unflagged stage");
    assert!(seen[first_off..].iter().all(|&(_, on)| !on), "the warning came back: {seen:?}");
}

/// Every derivative that the warning names carries it once at the symmetric
/// geometry: the Hessian, the polarizability, the dipole derivatives, the
/// Raman tensor, the first hyperpolarizability, and the cubic and quartic
/// constants.
#[test]
fn every_derivative_of_the_symmetric_radical_warns_once() {
    let calc = calculator();
    let options = GeneratedScfOptions::default();
    let molecule = placed(&ch3o(0.0), 0, 0, 2);
    let mut pattern = vec![[0.0; 3]; molecule.len()];
    pattern[1] = [0.6, 0.0, 0.8];
    let patterns = [pattern];
    let runs: Vec<(&str, Box<dyn Fn() -> Result<(), String>>)> = vec![
        ("Hessian", Box::new(|| analytic_hessian_report(&calc, &molecule, &options).map(drop).map_err(|e| e.to_string()))),
        ("polarizability", Box::new(|| static_polarizability(&calc, &molecule, &options).map(drop).map_err(|e| e.to_string()))),
        ("atomic polar tensor", Box::new(|| analytic_apt(&calc, &molecule, &options).map(drop).map_err(|e| e.to_string()))),
        ("Raman tensor", Box::new(|| analytic_raman_tensor(&calc, &molecule, &options).map(drop).map_err(|e| e.to_string()))),
        ("first hyperpolarizability", Box::new(|| analytic_hyperpolarizability(&calc, &molecule, &options).map(drop).map_err(|e| e.to_string()))),
        ("cubic force constants", Box::new(|| {
            analytic_cubic_force_constants_along(&calc, &molecule, &options, &AnalyticCubicOptions::default(), &patterns, &[[0, 0, 0]])
                .map(drop).map_err(|e| e.to_string())
        })),
        ("fourth derivatives", Box::new(|| {
            analytic_quartic_force_constants_along(&calc, &molecule, &options, &AnalyticQuarticOptions::default(), &patterns, &[[0, 0, 0, 0]])
                .map(drop).map_err(|e| e.to_string())
        })),
    ];
    for (name, run) in runs {
        let (result, lines) = capture(run);
        result.unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(flagged(&lines), 1, "{name}: {lines:?}");
    }
}

/// Molecules without a degenerate shell do not warn: a closed shell, two
/// ordinary radicals and a bent linear radical (its π shell is handled by
/// the orientation step and is not a broken discrete symmetry).
#[test]
fn molecules_without_a_degenerate_shell_do_not_warn() {
    let calc = calculator();
    let options = GeneratedScfOptions::default();
    let (s, c) = (104.5f64.to_radians() / 2.0).sin_cos();
    let water = vec![(8u8, [0.0, 0.0, 0.0]), (1, [0.96 * s, 0.0, 0.96 * c]), (1, [-0.96 * s, 0.0, 0.96 * c])];
    let mut ch3 = vec![(6u8, [0.0, 0.0, 0.0])];
    ch3.extend((0..3).map(|i| {
        let p = 2.0 * std::f64::consts::PI * i as f64 / 3.0;
        (1u8, [1.08 * p.cos(), 1.08 * p.sin(), 0.0])
    }));
    let cases = [
        ("water", water, 0, 1),
        ("CH3", ch3, 0, 2),
        ("NO2", vec![(7u8, [0.0, 0.0, 0.0]), (8, [1.10, 0.46, 0.0]), (8, [-1.10, 0.46, 0.0])], 0, 2),
        ("NCO bent 1e-2 Å", vec![(7u8, [0.0, 0.0, 0.0]), (6, [0.0, 0.0, 1.22]), (8, [1e-2, 0.0, 2.40])], 0, 2),
    ];
    for (name, atoms, charge, multiplicity) in cases {
        let molecule = placed(&atoms, 1, charge, multiplicity);
        let ((), lines) = capture(|| {
            analytic_hessian_report(&calc, &molecule, &options).expect("Hessian");
            static_polarizability(&calc, &molecule, &options).expect("polarizability");
            analytic_apt(&calc, &molecule, &options).expect("APT");
        });
        assert_eq!(flagged(&lines), 0, "{name}: {lines:?}");
    }
}
