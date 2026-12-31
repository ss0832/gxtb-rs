// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Third and fourth derivatives of the NN-xTB energy for every reference
//! class, with networks that read the structure alone and networks that read
//! the charges and spins of the SCF as well, in molecules and in cells.
//!
//! The third derivatives are second differences of analytic forces (and
//! stresses), the fourth ones first differences of the third. The network
//! predicts again at every displaced or strained structure. Plain g-xTB in the
//! same differences removes the steps that images crossing a cutoff leave in a
//! cell. `tests/nn_anharmonic.rs` compares with differences of Hessians.

mod nn_support;

use gxtb_rs::calculator::periodic_analytic_stress;
use gxtb_rs::elastic::strained_molecule;
use gxtb_rs::integrals::GeneratedScfOptions;
use gxtb_rs::molecule::Molecule;
use gxtb_rs::nn::NnModel;
use gxtb_rs::periodic::Lattice;
use gxtb_rs::response::cubic_force::{AnalyticCubicOptions, analytic_third_derivatives_along};
use gxtb_rs::response::quartic_force::{
    AnalyticQuarticOptions, Slot, analytic_fourth_derivatives_along,
};
use nn_support::*;
use std::sync::Arc;

fn methylene() -> Molecule {
    molecule(
        &[
            (6, [0.0, 0.05, 0.02]),
            (1, [1.86, 0.1, 0.77]),
            (1, [-1.79, -0.05, 0.86]),
        ],
        0,
        3,
    )
}

fn molecules() -> [(&'static str, Molecule); 3] {
    [
        ("closed shell", water()),
        ("doublet", amidogen()),
        ("triplet", methylene()),
    ]
}

/// No pair is near the network's cutoff, where its third derivatives jump.
fn crystal() -> Molecule {
    molecule(&[(9, [0.0, 0.05, 0.02]), (1, [1.5, 0.5, 0.7])], 0, 1).with_cell(
        Lattice::new([[5.2, 0.0, 0.0], [0.3, 7.0, 0.0], [-0.2, 0.25, 6.8]]).expect("cell"),
    )
}

fn models(molecule: &Molecule) -> [(&'static str, Arc<NnModel>); 2] {
    [
        ("shifts", model(molecule, 8, 0.7, &[])),
        (
            "shifts and density head",
            density_model(molecule, 8, 0.7, &[]),
        ),
    ]
}

/// Moves every atom, as a normal mode does.
fn mode(molecule: &Molecule) -> Vec<[f64; 3]> {
    (0..molecule.len())
        .map(|a| [0.3 - 0.2 * a as f64, 0.1 * a as f64, -0.25 + 0.3 * a as f64])
        .collect()
}

/// Every coordinate of `molecule` and, last, its [`mode`].
fn patterns(molecule: &Molecule) -> Vec<Vec<[f64; 3]>> {
    (0..3 * molecule.len())
        .map(|c| unit(molecule.len(), c))
        .chain([mode(molecule)])
        .collect()
}

fn gradient(molecule: &Molecule, mut options: GeneratedScfOptions) -> Vec<f64> {
    options.include_derivative_buffers = true;
    calculator()
        .calculate_with_generated_scf(molecule, options)
        .expect("gradient")
        .gradient
        .concat()
}

/// `d²f/dt²` at zero, fourth order in `h`.
fn second_difference(h: f64, f: impl Fn(f64) -> Vec<f64> + Sync) -> Vec<f64> {
    let values: Vec<Vec<f64>> = [-2.0, -1.0, 0.0, 1.0, 2.0]
        .iter()
        .map(|&k| f(k * h))
        .collect();
    (0..values[0].len())
        .map(|i| {
            (-values[0][i] + 16.0 * values[1][i] - 30.0 * values[2][i] + 16.0 * values[3][i]
                - values[4][i])
                / (12.0 * h * h)
        })
        .collect()
}

fn minus(a: &[f64], b: &[f64]) -> Vec<f64> {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(a, b)| a - b).collect()
}

fn largest(a: &[f64], b: &[f64]) -> f64 {
    minus(a, b).iter().fold(0.0, |m, x| m.max(x.abs()))
}

fn third(molecule: &Molecule, options: &GeneratedScfOptions, triples: &[[Slot; 3]]) -> Vec<f64> {
    let report = analytic_third_derivatives_along(
        &calculator(),
        molecule,
        options,
        &AnalyticCubicOptions::default(),
        &patterns(molecule),
        triples,
    )
    .expect("third derivatives");
    assert!(report.converged, "{:?}", report.warnings);
    report.values
}

fn fourth(
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    quadruples: &[[Slot; 4]],
) -> Vec<f64> {
    let report = analytic_fourth_derivatives_along(
        &calculator(),
        molecule,
        options,
        &AnalyticQuarticOptions::default(),
        &patterns(molecule),
        quadruples,
    )
    .expect("fourth derivatives");
    assert!(report.converged, "{:?}", report.warnings);
    report.values
}

/// `∂³E/∂R_c∂v²` for every coordinate `c`.
fn check_third(name: &str, molecule: &Molecule, bar: f64) {
    let n = 3 * molecule.len();
    let v = Slot::Pattern(n);
    let triples: Vec<_> = (0..n).map(|c| [Slot::Pattern(c), v, v]).collect();
    let along = mode(molecule);
    let moved = |t| displaced(molecule, &along, t);
    let plain = third(molecule, &options(), &triples);
    let plain_expected = second_difference(1.0e-2, |t| gradient(&moved(t), options()));
    for (kind, model) in models(molecule) {
        let value = third(molecule, &following(&model, molecule), &triples);
        let expected = second_difference(1.0e-2, |t| {
            gradient(&moved(t), following(&model, &moved(t)))
        });
        let held = second_difference(1.0e-2, |t| gradient(&moved(t), fixed(&model, molecule)));
        let error = largest(&minus(&value, &plain), &minus(&expected, &plain_expected));
        let chain = largest(&held, &expected);
        println!(
            "{name}, {kind}: third derivatives {:.2e}, of the network {error:.2e} (without what \
             moves {chain:.2e})",
            largest(&value, &expected)
        );
        assert!(
            error < bar,
            "{name}, {kind}: {value:?} against {expected:?}"
        );
        assert!(
            chain > 100.0 * bar,
            "{name}, {kind}: the network's part is too small"
        );
    }
}

/// `∂⁴E/∂R_c∂v³` for three coordinates and `∂⁴E/∂v⁴`.
fn check_fourth(name: &str, molecule: &Molecule, bar: f64) {
    let n = 3 * molecule.len();
    let v = Slot::Pattern(n);
    let first = [0, 4, n - 1, n].map(Slot::Pattern);
    let quadruples = first.map(|c| [c, v, v, v]);
    let triples = first.map(|c| [c, v, v]);
    let along = mode(molecule);
    let mut shifts_alone: Option<Vec<f64>> = None;
    for (kind, model) in models(molecule) {
        let value = fourth(molecule, &following(&model, molecule), &quadruples);
        let at = |t: f64, follow: bool| {
            let moved = displaced(molecule, &along, t);
            let options = if follow {
                following(&model, &moved)
            } else {
                options()
            };
            third(&moved, &options, &triples)
        };
        let expected = five_point(1.0e-2, |t| at(t, true));
        let plain = five_point(1.0e-2, |t| at(t, false));
        let error = largest(&value, &expected);
        println!(
            "{name}, {kind}: fourth derivatives {error:.2e}, plain g-xTB {:.2e}",
            largest(&plain, &expected)
        );
        assert!(
            error < bar,
            "{name}, {kind}: {value:?} against {expected:?}"
        );
        assert!(
            largest(&plain, &expected) > 100.0 * bar,
            "{name}, {kind}: the network's part is too small"
        );
        // What the density head adds must be visible above the bar by itself.
        if let Some(without_head) = &shifts_alone {
            let head = largest(&expected, without_head);
            println!("{name}: fourth derivatives of the density head {head:.2e}");
            assert!(head > 10.0 * bar, "{name}: the head's part is too small");
        }
        shifts_alone.get_or_insert(expected);
    }
}

#[test]
fn the_third_derivatives_of_every_molecule_are_those_of_its_forces() {
    for (name, molecule) in molecules() {
        check_third(name, &molecule, 1.0e-6);
    }
}

#[test]
fn the_fourth_derivatives_of_every_molecule_are_those_of_the_third() {
    for (name, molecule) in molecules() {
        check_fourth(name, &molecule, 1.0e-6);
    }
}

#[test]
fn the_third_derivatives_of_a_cell_are_those_of_its_forces() {
    check_third("cell", &crystal(), 1.0e-6);
}

#[test]
fn the_fourth_derivatives_of_a_cell_are_those_of_the_third() {
    check_fourth("cell", &crystal(), 1.0e-6);
}

/// `V σ : e (1 + t v)⁻¹`, the slope of the energy along the unit strain `e` at
/// the strain `t v`.
fn strain_slopes(
    molecule: &Molecule,
    v: &[[f64; 3]; 3],
    along: &[[[f64; 3]; 3]],
    t: f64,
    options: &dyn Fn(&Molecule) -> GeneratedScfOptions,
) -> Vec<f64> {
    let moved = strained_molecule(molecule, &v.map(|row| row.map(|x| t * x))).expect("strained");
    let volume = moved.cell().expect("cell").volume();
    let stress = periodic_analytic_stress(&calculator(), &moved, &options(&moved)).expect("stress");
    // Σ_k (−t v)^k
    let mut inverse = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let mut power = inverse;
    for _ in 0..8 {
        power = std::array::from_fn(|i| {
            std::array::from_fn(|j| (0..3).map(|k| -t * power[i][k] * v[k][j]).sum())
        });
        for i in 0..3 {
            for j in 0..3 {
                inverse[i][j] += power[i][j];
            }
        }
    }
    along
        .iter()
        .map(|e| {
            let mut sum = 0.0;
            for i in 0..3 {
                for j in 0..3 {
                    let rate: f64 = (0..3).map(|k| e[i][k] * inverse[k][j]).sum();
                    sum += volume * stress[i][j] * rate;
                }
            }
            sum
        })
        .collect()
}

/// `∂³E/∂ε_a∂ε_b²` and `∂⁴E/∂ε_a∂ε_b³` in engineering strains, for a
/// longitudinal and a shear `b`: the numbers behind the third- and
/// fourth-order elastic constants.
#[test]
fn the_higher_strain_derivatives_are_those_of_the_stress() {
    let crystal = crystal();
    let unit_strain =
        |voigt: usize| gxtb_rs::elastic::voigt_strain(voigt, 1.0).expect("unit strain");
    let along: Vec<_> = (0..6).map(unit_strain).collect();
    for b in [0, 4] {
        let v = unit_strain(b);
        let strain = Slot::Strain;
        let triples: Vec<_> = (0..6).map(|a| [strain(a), strain(b), strain(b)]).collect();
        let plain = third(&crystal, &options(), &triples);
        let plain_expected = second_difference(4.0e-3, |t| {
            strain_slopes(&crystal, &v, &along, t, &|_| options())
        });
        for (kind, model) in models(&crystal) {
            let value = third(&crystal, &following(&model, &crystal), &triples);
            let expected = second_difference(4.0e-3, |t| {
                strain_slopes(&crystal, &v, &along, t, &|m| following(&model, m))
            });
            let held = second_difference(4.0e-3, |t| {
                strain_slopes(&crystal, &v, &along, t, &|_| fixed(&model, &crystal))
            });
            let error = largest(&minus(&value, &plain), &minus(&expected, &plain_expected));
            let chain = largest(&held, &expected);
            println!(
                "{kind}, strain {b}: third derivatives {:.2e}, of the network {error:.2e} \
                 (without what moves {chain:.2e})",
                largest(&value, &expected)
            );
            assert!(error < 1.0e-5, "{kind}: {value:?} against {expected:?}");
            assert!(chain > 1.0e-3, "{kind}: the network's part is too small");
        }
    }
}

/// `∂⁴E/∂ε⁴` along the first axis. A strain `δ` of the cell strained by `t` is
/// `δ/(1 + t)` of that cell, so its third derivative carries `(1 + t)⁻³`.
#[test]
fn the_fourth_strain_derivative_is_that_of_the_third() {
    let crystal = crystal();
    let axis = Slot::Strain(0);
    let v = gxtb_rs::elastic::voigt_strain(0, 1.0).expect("unit strain");
    let at = |t: f64, options: &(dyn Fn(&Molecule) -> GeneratedScfOptions + Sync)| {
        let moved = strained_molecule(&crystal, &v.map(|row| row.map(|x| t * x))).expect("cell");
        let value = third(&moved, &options(&moved), &[[axis; 3]])[0];
        vec![value / (1.0 + t).powi(3)]
    };
    // The images that cross a cutoff put steps into the differences of g-xTB
    // itself; the network's part is compared without them.
    let bare = fourth(&crystal, &options(), &[[axis; 4]])[0];
    let plain = five_point(2.0e-3, |t| at(t, &|_| options()))[0];
    for (kind, model) in models(&crystal) {
        let value = fourth(&crystal, &following(&model, &crystal), &[[axis; 4]])[0];
        let expected = five_point(2.0e-3, |t| at(t, &|m| following(&model, m)))[0];
        let error = (value - bare) - (expected - plain);
        println!(
            "{kind}: fourth {value:+.6e} against {expected:+.6e}, plain {bare:+.6e} against \
             {plain:+.6e}, of the network {error:.2e}"
        );
        assert!(
            error.abs() < 1.0e-5 * expected.abs(),
            "{kind}: {value} is not {expected}"
        );
        assert!(
            (plain - expected).abs() > 1.0e-2,
            "{kind}: the network's part is too small"
        );
    }
}

/// The fundamentals of VPT2 from the analytic constants and from differences
/// of the analytic Hessian along the normal modes. The Hessian itself is
/// compared with differences of forces in `tests/nn_following.rs`.
#[test]
fn the_vpt2_fundamentals_are_those_of_differenced_hessians() {
    use gxtb_rs::anharmonic::{AnharmonicOptions, AnharmonicRoute, anharmonic_report};
    for (name, molecule) in molecules() {
        let report = |options: &GeneratedScfOptions, route| {
            let report = anharmonic_report(
                &calculator(),
                &molecule,
                options,
                &AnharmonicOptions {
                    route,
                    include_quartic: true,
                    richardson: true,
                    ..Default::default()
                },
            )
            .expect("VPT2");
            assert_eq!(report.route, route, "{name}: {:?}", report.messages);
            report.vpt2
        };
        let plain = report(&options(), AnharmonicRoute::Analytic);
        for (kind, model) in models(&molecule) {
            let options = following(&model, &molecule);
            let value = report(&options, AnharmonicRoute::Analytic);
            let expected = report(&options, AnharmonicRoute::ModeDifferenced);
            println!(
                "{name}, {kind}: fundamentals {:.3?} against {:.3?} cm^-1, plain g-xTB {:.3?}",
                value.fundamental_cm, expected.fundamental_cm, plain.fundamental_cm
            );
            assert_eq!(value.fundamental_cm.len(), 3, "{name}, {kind}");
            assert!(largest(&value.harmonic_cm, &expected.harmonic_cm) < 1.0e-4);
            assert!(
                largest(&value.fundamental_cm, &expected.fundamental_cm) < 0.05,
                "{name}, {kind}"
            );
            assert!(
                largest(&value.x_matrix.concat(), &expected.x_matrix.concat()) < 0.05,
                "{name}, {kind}: {:?} against {:?}",
                value.x_matrix,
                expected.x_matrix
            );
            assert!(largest(&value.fundamental_cm, &plain.fundamental_cm) > 1.0);
        }
    }
}
