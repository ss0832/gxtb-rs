// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! The quantum metric of an insulator's occupied bands: against the dipole
//! fluctuations of an isolated molecule, against the overlaps of Bloch
//! states at neighbouring k points, and against the integral over the
//! optical conductivity. For plain g-xTB and NN-xTB models, closed and open
//! shells.

mod nn_support;

use gxtb_rs::dfpt::quantum_metric::{QuantumMetric, quantum_metric_report};
use gxtb_rs::integrals::GeneratedScfOptions;
use gxtb_rs::matrix::Matrix;
use gxtb_rs::molecule::Molecule;
use gxtb_rs::periodic::Lattice;
use gxtb_rs::response::dipole::ao_dipole_matrices;
use nn_support::*;
use std::f64::consts::PI;

type Tensor = [[f64; 3]; 3];

fn metric(cell: &Molecule, options: &GeneratedScfOptions, grid: [usize; 3]) -> QuantumMetric {
    let report = quantum_metric_report(&calculator(), cell, options, grid).expect("metric");
    assert!(report.warnings.is_empty(), "{:?}", report.warnings);
    assert_eq!(report.result.points.len(), grid.iter().product::<usize>());
    report.result
}

fn largest(a: &Tensor, b: &Tensor) -> f64 {
    a.iter()
        .flatten()
        .zip(b.iter().flatten())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max)
}

fn chain(atoms: &[(u8, [f64; 3])], charge: i32, multiplicity: u8, side: [f64; 3]) -> Molecule {
    molecule(atoms, charge, multiplicity).with_cell(
        Lattice::new([[side[0], 0.0, 0.0], [0.0, side[1], 0.0], [0.0, 0.0, side[2]]])
            .expect("cell"),
    )
}

/// `X` of `S X = B` for a positive `S`, by elimination.
fn solve(s: &Matrix, b: &Matrix) -> Matrix {
    let n = s.nrows();
    let (mut s, mut x) = (s.clone(), b.clone());
    for pivot in 0..n {
        let scale = s[(pivot, pivot)].recip();
        for row in (0..n).filter(|&row| row != pivot) {
            let factor = s[(row, pivot)] * scale;
            for column in 0..n {
                let (ds, dx) = (factor * s[(pivot, column)], factor * x[(pivot, column)]);
                s[(row, column)] -= ds;
                x[(row, column)] -= dx;
            }
        }
    }
    for row in 0..n {
        for column in 0..n {
            x[(row, column)] /= s[(row, row)];
        }
    }
    x
}

/// `Σ_v ⟨v|μ (1 − P) μ|v⟩` of an isolated molecule from its density matrices
/// `D` of each spin: `Tr[D h S⁻¹ h] − Tr[D h D h]`.
fn dipole_fluctuations(molecule: &Molecule, options: &GeneratedScfOptions) -> Tensor {
    let state = calculator()
        .generate_scf_state(molecule, options.clone())
        .expect("state");
    let dipoles = ao_dipole_matrices(&state.scc_potential).expect("dipoles");
    let densities = match (
        &state.electronic_state.alpha_density,
        &state.electronic_state.beta_density,
    ) {
        (Some(alpha), Some(beta)) => vec![(1.0, alpha.clone()), (1.0, beta.clone())],
        _ => vec![(2.0, state.scf.density.scaled(0.5))],
    };
    let raised = dipoles.each_ref().map(|h| solve(&state.overlap, h));
    let mut out = [[0.0; 3]; 3];
    for (filling, density) in &densities {
        let moved = dipoles.each_ref().map(|h| density.mul(h).expect("product"));
        for a in 0..3 {
            for b in 0..3 {
                out[a][b] += filling
                    * (moved[a].trace_product(&raised[b].transpose()).expect("trace")
                        - moved[a].trace_product(&moved[b].transpose()).expect("trace"));
            }
        }
    }
    out
}

/// In a large box the metric is the molecule's own. The fields of the
/// images leave a rest that falls with the volume; two boxes remove it.
#[test]
fn a_molecule_in_a_box_has_the_metric_of_its_dipole_operator() {
    for (name, isolated) in [("closed shell", water()), ("doublet", amidogen())] {
        let atoms: Vec<_> = isolated
            .atoms()
            .iter()
            .map(|atom| (atom.atomic_number, atom.position))
            .collect();
        let boxes =
            [24.0, 36.0].map(|side| chain(&atoms, 0, isolated.spin_multiplicity(), [side; 3]));
        // The global heads have no part in a cell.
        let global = ["h0_kshell", "tb3_kshell"];
        let shifts = model(&isolated, 8, 0.7, &global);
        let head = density_model(&isolated, 8, 0.7, &global);
        let mut seen: Vec<Tensor> = Vec::new();
        for (kind, molecular, periodic) in [
            ("g-xTB", options(), boxes.each_ref().map(|_| options())),
            (
                "shifts",
                fixed(&shifts, &isolated),
                boxes.each_ref().map(|cell| following(&shifts, cell)),
            ),
            (
                "shifts and density head",
                fixed(&head, &isolated),
                boxes.each_ref().map(|cell| following(&head, cell)),
            ),
        ] {
            let [small, value] =
                [0, 1].map(|index| metric(&boxes[index], &periodic[index], [1, 1, 1]));
            let expected = dipole_fluctuations(&isolated, &molecular);
            let mut limit = value.metric;
            for (limit, small) in limit.iter_mut().flatten().zip(small.metric.iter().flatten()) {
                *limit += (*limit - small) * 8.0 / 19.0;
            }
            let errors = [&small.metric, &value.metric, &limit].map(|m| largest(m, &expected));
            println!("{name}, {kind}: metric {:.6?}, errors {errors:?}", value.metric);
            assert!(errors[2] < 1.0e-5, "{name}, {kind}: {errors:?} {expected:?}");
            assert_eq!(value.electrons, if name == "doublet" { 7.0 } else { 8.0 });
            for previous in &seen {
                assert!(largest(previous, &value.metric) > 1.0e-3, "{name}, {kind}");
            }
            seen.push(value.metric);
        }
    }
}

/// The zone average is the mean over the points, is positive, does not
/// change when the crystal is moved, and the curvature averages to zero.
#[test]
fn the_metric_is_positive_invariant_and_an_average() {
    let at = |shift: f64| {
        chain(
            &[(9, [0.0, 0.05 + shift, 0.02]), (1, [1.5, 0.5 + shift, 0.7])],
            0,
            1,
            [4.6, 6.0, 5.6],
        )
    };
    let options = options();
    let value = metric(&at(0.0), &options, [3, 2, 1]);
    let moved = metric(&at(1.3), &options, [3, 2, 1]);
    assert!(largest(&value.metric, &moved.metric) < 1.0e-6);
    let count = value.points.len() as f64;
    let mut mean = [[0.0; 3]; 3];
    let mut curvature = [0.0; 3];
    let mut single = 0.0f64;
    for point in &value.points {
        for a in 0..3 {
            curvature[a] += point.curvature[a] / count;
            single = single.max(point.curvature[a].abs());
            for b in 0..3 {
                mean[a][b] += point.metric[a][b] / count;
            }
        }
        assert!(point.gap >= value.direct_gap && value.direct_gap > 0.1);
        for v in [[1.0, 0.0, 0.0], [0.3, -0.7, 0.2], [-0.5, 0.1, 0.9]] {
            let quadratic: f64 = (0..3)
                .flat_map(|a| (0..3).map(move |b| (a, b)))
                .map(|(a, b)| v[a] * point.metric[a][b] * v[b])
                .sum();
            assert!(quadratic > 0.0);
        }
    }
    assert!(largest(&mean, &value.metric) < 1.0e-12);
    assert!(single > 1.0e-4, "the curvature is not tested: {single:e}");
    assert!(curvature.iter().all(|c| c.abs() < 1.0e-9), "{curvature:?}");
}

/// Halving the width halves the distance between the integral of the
/// conductivity and the metric's side of the sum rule.
#[test]
fn the_conductivity_integrates_to_the_metric() {
    for (name, multiplicity, second) in [("closed shell", 1, 9), ("doublet", 2, 8)] {
        let cell = chain(
            &[(second, [0.0, 0.05, 0.02]), (1, [1.5, 0.5, 0.7])],
            0,
            multiplicity,
            [4.6, 6.0, 5.6],
        );
        for (kind, options) in [
            ("g-xTB", options()),
            ("shifts", following(&model(&cell, 8, 0.3, &[]), &cell)),
        ] {
            let value = metric(&cell, &options, [3, 1, 1]);
            let expected = value.conductivity_moment();
            let mut errors = Vec::new();
            for gamma in [0.04, 0.02, 0.01, 0.005] {
                // ω = tan φ covers the whole axis.
                let n = 40_000;
                let mut integral = [[0.0; 3]; 3];
                for j in 0..n {
                    let angle = 0.5 * PI * (j as f64 + 0.5) / n as f64;
                    let omega = angle.tan();
                    let weight = 0.5 * PI / n as f64 / angle.cos().powi(2) / omega;
                    let sigma = value.conductivity(omega, gamma);
                    for a in 0..3 {
                        for b in 0..3 {
                            integral[a][b] += weight * sigma[a][b];
                        }
                    }
                }
                errors.push(largest(&integral, &expected));
            }
            println!("{name}, {kind}: {expected:.5?}, errors {errors:?}");
            for pair in errors.windows(2) {
                assert!((1.9..2.1).contains(&(pair[0] / pair[1])), "{name}, {kind}");
            }
        }
    }
}
