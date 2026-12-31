// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! The third and fourth nuclear derivatives of the NN-xTB energy.
//!
//! With shifts that follow the geometry (`NnParameterShifts::following`) the
//! analytic cubic and quartic engines differentiate `E(R, x(R))`. Each order is
//! compared with the difference of the order below it, taken over displaced
//! structures at which the network predicts again; the fixed-shift value of the
//! same constant shows that the network's part is there to be tested.

mod nn_support;

use gxtb_rs::molecule::Molecule;
use gxtb_rs::nn::{NnModel, consistent_analytic_hessian};
use gxtb_rs::response::ResponseSolverConfig;
use gxtb_rs::response::cubic_force::{AnalyticCubicOptions, analytic_cubic_force_constants_along};
use gxtb_rs::response::quartic_force::{
    AnalyticQuarticOptions, analytic_quartic_force_constants_along,
};
use nn_support::*;
use std::sync::Arc;

fn patterns(molecule: &Molecule) -> Vec<Vec<[f64; 3]>> {
    let mut all: Vec<_> = (0..3 * molecule.len())
        .map(|c| unit(molecule.len(), c))
        .collect();
    // A pattern that moves every atom, as a normal mode does.
    all.push(
        (0..molecule.len())
            .map(|a| [0.3 - 0.2 * a as f64, 0.1 * a as f64, -0.25 + 0.3 * a as f64])
            .collect(),
    );
    all
}

fn cubic(
    model: &Arc<NnModel>,
    molecule: &Molecule,
    triples: &[[usize; 3]],
    follow: bool,
) -> Vec<f64> {
    let options = if follow {
        following(model, molecule)
    } else {
        fixed(model, molecule)
    };
    analytic_cubic_force_constants_along(
        &calculator(),
        molecule,
        &options,
        &AnalyticCubicOptions::default(),
        &patterns(molecule),
        triples,
    )
    .expect("cubic")
    .values
}

#[test]
fn the_cubic_constants_are_the_derivative_of_the_nn_hessian() {
    let molecule = water();
    let model = model(&molecule, 8, 0.7, &[]);
    let all = patterns(&molecule);
    let mode = all.len() - 1;
    let triples = [
        [0, 4, mode],
        [2, 5, mode],
        [3, 3, mode],
        [6, 8, mode],
        [mode, mode, mode],
    ];
    let value = cubic(&model, &molecule, &triples, true);
    let held = cubic(&model, &molecule, &triples, false);
    let reference = five_point(5.0e-3, |t| {
        let moved = displaced(&molecule, &all[mode], t);
        let hessian = consistent_analytic_hessian(
            &calculator(),
            &model,
            &moved,
            &options(),
            &ResponseSolverConfig::default(),
        )
        .expect("hessian")
        .cartesian;
        let along = |a: &[[f64; 3]], b: &[[f64; 3]]| {
            let mut sum = 0.0;
            for (i, x) in a.iter().flatten().enumerate() {
                for (j, y) in b.iter().flatten().enumerate() {
                    sum += x * hessian[(i, j)] * y;
                }
            }
            sum
        };
        triples
            .iter()
            .map(|&[a, b, _]| along(&all[a], &all[b]))
            .collect()
    });
    let mut chain = 0.0f64;
    for (i, triple) in triples.iter().enumerate() {
        println!(
            "{triple:?}: {:+.10e} against {:+.10e} (fixed shifts {:+.10e})",
            value[i], reference[i], held[i]
        );
        chain = chain.max((held[i] - reference[i]).abs());
        assert!((value[i] - reference[i]).abs() < 1.0e-6, "{triple:?}");
    }
    assert!(chain > 1.0e-3, "the network's part is too small: {chain:.3e}");
}

#[test]
fn the_quartic_constants_are_the_derivative_of_the_cubic_ones() {
    let molecule = water();
    let model = model(&molecule, 8, 0.7, &[]);
    let all = patterns(&molecule);
    let mode = all.len() - 1;
    let quadruples = [[0, 4, 8, mode], [2, 2, mode, mode], [mode, mode, mode, mode]];
    let run = |follow: bool| {
        let options = if follow {
            following(&model, &molecule)
        } else {
            fixed(&model, &molecule)
        };
        analytic_quartic_force_constants_along(
            &calculator(),
            &molecule,
            &options,
            &AnalyticQuarticOptions::default(),
            &all,
            &quadruples,
        )
        .expect("quartic")
        .values
    };
    let (value, held) = (run(true), run(false));
    let triples: Vec<[usize; 3]> = quadruples.iter().map(|&[a, b, c, _]| [a, b, c]).collect();
    let reference = five_point(5.0e-3, |t| {
        cubic(&model, &displaced(&molecule, &all[mode], t), &triples, true)
    });
    let mut chain = 0.0f64;
    for (i, quadruple) in quadruples.iter().enumerate() {
        println!(
            "{quadruple:?}: {:+.10e} against {:+.10e} (fixed shifts {:+.10e})",
            value[i], reference[i], held[i]
        );
        chain = chain.max((held[i] - reference[i]).abs());
        assert!((value[i] - reference[i]).abs() < 1.0e-6, "{quadruple:?}");
    }
    assert!(chain > 1.0e-3, "the network's part is too small: {chain:.3e}");
}
