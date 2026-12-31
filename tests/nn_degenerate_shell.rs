// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! The settling of open-shell states on a degenerate shell
//! (`response::degenerate_shell`, `response::pi_orientation`) together with
//! NN-xTB parameter shifts that follow the geometry, with a plain model and
//! with one whose density head reads the charges and spins.
//!
//! The shifts change the Hamiltonian the settling works on; every settled
//! SCF has to keep them. What is held: in four orientations of CH₃O (C₃ᵥ)
//! (and of NCO bent by 1e-2 Å), the energy, the gradient lengths and the
//! Hessian's frequencies are one, the state is the settled one (for CH₃O a
//! minimum in the orbital rotations), and no result is flagged.
mod nn_support;

use gxtb_rs::hessian::{analytic_hessian_report, mass_weighted_frequencies};
use gxtb_rs::molecule::{Atom, Molecule};
use nn_support::*;

const ANGSTROM: f64 = 1.0 / 0.529177210544;

fn turn(k: usize) -> [[f64; 3]; 3] {
    let q: [f64; 4] = match k {
        0 => [1.0, 0.0, 0.0, 0.0],
        1 => [0.83, 0.31, -0.42, 0.19],
        2 => [0.12, -0.71, 0.35, 0.60],
        _ => [-0.44, 0.27, 0.69, -0.51],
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
                position: std::array::from_fn(|row| {
                    ANGSTROM * (r[row][0] * p[0] + r[row][1] * p[1] + r[row][2] * p[2])
                }),
            })
            .collect(),
        charge,
        multiplicity,
    )
    .expect("molecule")
}

fn ch3o() -> Vec<(u8, [f64; 3])> {
    let (s, c) = (110f64.to_radians().sin(), 110f64.to_radians().cos());
    let mut atoms = vec![(6, [0.0, 0.0, 0.0]), (8, [0.0, 0.0, 1.37])];
    atoms.extend((0..3).map(|i| {
        let p = 2.0 * std::f64::consts::PI * i as f64 / 3.0;
        (1u8, [1.10 * s * p.cos(), 1.10 * s * p.sin(), 1.10 * c])
    }));
    atoms
}

fn bent_nco() -> Vec<(u8, [f64; 3])> {
    vec![(7, [0.0, 0.0, 0.0]), (6, [0.0, 0.0, 1.22]), (8, [1e-2, 0.0, 2.40])]
}

#[test]
fn a_discrete_degenerate_radical_with_a_following_model_gives_one_state() {
    check(&[("CH3O", ch3o(), true)]);
}

/// The Hessian of the NN-xTB energy (`nn::path_hessian`) still runs the
/// older soft-rotation check and does not solve the turn of an oriented
/// reference: NCO bent by 1e-2 Å is flagged in every orientation
/// (`RESULT LIKELY WRONG`, curvature 1.56e-5 Eh), where without a model it
/// is not. Reported to the NN-xTB work; the energy, the gradient and the
/// orientation already agree.
#[test]
fn a_nearly_linear_radical_with_a_following_model_gives_one_state() {
    check(&[("NCO 1e-2 Å", bent_nco(), false)]);
}

fn check(cases: &[(&str, Vec<(u8, [f64; 3])>, bool)]) {
    let calc = calculator();
    let mut failures = Vec::new();
    for (name, atoms, discrete) in cases.iter().map(|(n, a, d)| (*n, a.clone(), *d)) {
        let first = placed(&atoms, 0, 0, 2);
        for (head, model) in [
            ("plain", model(&first, 8, 0.7, &[])),
            ("density head", density_model(&first, 8, 0.7, &[])),
        ] {
            let mut reference: Option<(f64, Vec<f64>, Vec<f64>)> = None;
            for k in 0..4 {
                let molecule = placed(&atoms, k, 0, 2);
                let options = following(&model, &molecule);
                let what = format!("{name} {head} orientation {k}");
                let state = match calc.generate_scf_state(&molecule, options.clone()) {
                    Ok(state) => state,
                    Err(e) => {
                        failures.push(format!("{what}: SCF {e}"));
                        continue;
                    }
                };
                if discrete {
                    match &state.degenerate_shell {
                        Some(report) if report.settled && report.warnings.is_empty() => {}
                        other => failures.push(format!("{what}: not settled: {other:?}")),
                    }
                } else if state.pi_orientation.is_none() {
                    failures.push(format!("{what}: the π shell was not oriented"));
                }
                let result = match calc.calculate_with_generated_scf(&molecule, {
                    let mut o = options.clone();
                    o.include_derivative_buffers = true;
                    o
                }) {
                    Ok(result) => result,
                    Err(e) => {
                        failures.push(format!("{what}: gradient {e}"));
                        continue;
                    }
                };
                let hessian = match analytic_hessian_report(&calc, &molecule, &options) {
                    Ok(report) if report.converged => report,
                    Ok(report) => {
                        failures.push(format!("{what}: Hessian flagged {:?}", report.warnings));
                        continue;
                    }
                    Err(e) => {
                        failures.push(format!("{what}: Hessian {e}"));
                        continue;
                    }
                };
                let mut gradient: Vec<f64> =
                    result.gradient.iter().map(|g| g.iter().map(|x| x * x).sum::<f64>().sqrt()).collect();
                gradient.sort_by(f64::total_cmp);
                let mut frequencies: Vec<f64> = mass_weighted_frequencies(&hessian.cartesian, &molecule)
                    .expect("frequencies")
                    .into_iter()
                    .filter(|f| f.abs() > 50.0)
                    .collect();
                frequencies.sort_by(f64::total_cmp);
                let values = (result.energy.total(), gradient, frequencies);
                let base = reference.get_or_insert_with(|| values.clone());
                let de = (values.0 - base.0).abs();
                let dg = values.1.iter().zip(&base.1).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
                let df = if values.2.len() == base.2.len() {
                    values.2.iter().zip(&base.2).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max)
                } else {
                    f64::INFINITY
                };
                if de > 1e-8 || dg > 1e-6 || !(df < 0.5) {
                    failures.push(format!(
                        "{what}: energy {de:.1e}, gradient {dg:.1e}, frequencies {df:.2} cm-1 off"
                    ));
                }
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
