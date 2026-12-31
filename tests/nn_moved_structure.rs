// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Properties of a structure that was moved after its SCF options were made.
//!
//! An optimizer, a displaced or strained structure hands the options of the
//! input on. The shifts of a network that follows the structure must then be
//! those of the structure the property is asked for, bit for bit those of
//! options made for it. Models with and without a density head: with one the
//! number of features changes too, without one stale shifts would go unnoticed.

mod nn_support;

use gxtb_rs::calculator::GxtbCalculator;
use gxtb_rs::integrals::GeneratedScfOptions;
use gxtb_rs::molecule::Molecule;
use gxtb_rs::periodic::Lattice;
use gxtb_rs::response::cubic_force::analytic_third_derivatives_along;
use gxtb_rs::response::quartic_force::{Slot, analytic_fourth_derivatives_along};
use gxtb_rs::response::{self, TdMethod, TdOptions};
use nn_support::*;

type Property = (
    &'static str,
    fn(&GxtbCalculator, &Molecule, &GeneratedScfOptions) -> Vec<f64>,
);

fn flat(tensor: &[[f64; 3]; 3]) -> Vec<f64> {
    tensor.concat()
}

fn entries(matrix: &gxtb_rs::matrix::Matrix) -> Vec<f64> {
    (0..matrix.nrows())
        .flat_map(|i| (0..matrix.ncols()).map(move |j| (i, j)))
        .map(|index| matrix[index])
        .collect()
}

/// Every property has the value of options made for the moved structure.
fn check(input: &Molecule, moved: &Molecule, properties: &[Property]) {
    let calculator = calculator();
    for (kind, model) in [
        ("shifts", model(input, 8, 0.7, &[])),
        ("shifts and density head", density_model(input, 8, 0.7, &[])),
    ] {
        let [before, after] = [input, moved].map(|m| model.predict(m).expect("shifts"));
        for id in ["h0_selfenergy", "qvszp_exponent_scale", "eeqbc_chi"] {
            let [before, after] = [&before, &after].map(|s| s.raw(id).expect("class"));
            let moves = before
                .iter()
                .zip(after)
                .any(|(a, b)| (a - b).abs() > 1.0e-5 * a.abs());
            assert!(moves, "{kind}: {id} hardly moves");
        }
        let carried = following(&model, input);
        let made = following(&model, moved);
        for (name, property) in properties {
            let value = property(&calculator, moved, &carried);
            assert_eq!(value, property(&calculator, moved, &made), "{kind}: {name}");
        }
    }
}

const PROPERTIES: [Property; 10] = [
    ("polarizability", |c, m, o| {
        flat(
            &response::static_polarizability(c, m, o)
                .expect("alpha")
                .tensor,
        )
    }),
    ("hyperpolarizability", |c, m, o| {
        response::hyperpolarizability::analytic_hyperpolarizability(c, m, o)
            .expect("beta")
            .tensor
            .iter()
            .flat_map(flat)
            .collect()
    }),
    ("second hyperpolarizability", |c, m, o| {
        response::second_hyperpolarizability::static_second_hyperpolarizability(c, m, o)
            .expect("gamma")
            .tensor
            .iter()
            .flatten()
            .flat_map(flat)
            .collect()
    }),
    ("excitation energies", |c, m, o| {
        let td = TdOptions {
            n_states: 3,
            method: TdMethod::Rpa,
            ..Default::default()
        };
        let states = response::excitations(c, m, o, &td).expect("states").states;
        states.iter().map(|state| state.omega).collect()
    }),
    ("dipole derivatives", |c, m, o| {
        response::apt::analytic_apt(c, m, o)
            .expect("apt")
            .iter()
            .flat_map(|row| row.to_vec())
            .collect()
    }),
    ("Raman tensor", |c, m, o| {
        response::analytic_raman_tensor(c, m, o)
            .expect("raman")
            .dalpha_dr
            .iter()
            .flat_map(flat)
            .collect()
    }),
    ("Hessian", |c, m, o| {
        entries(
            &gxtb_rs::hessian::analytic_hessian_report(c, m, o)
                .expect("hessian")
                .cartesian,
        )
    }),
    ("third derivative", |c, m, o| {
        analytic_third_derivatives_along(
            c,
            m,
            o,
            &Default::default(),
            &[mode(m)],
            &[[Slot::Pattern(0); 3]],
        )
        .expect("third")
        .values
    }),
    ("fourth derivative", |c, m, o| {
        analytic_fourth_derivatives_along(
            c,
            m,
            o,
            &Default::default(),
            &[mode(m)],
            &[[Slot::Pattern(0); 4]],
        )
        .expect("fourth")
        .values
    }),
    ("gradient", |c, m, o| {
        let mut options = o.clone();
        options.include_derivative_buffers = true;
        c.calculate_with_generated_scf(m, options)
            .expect("point")
            .gradient
            .concat()
    }),
];

fn mode(molecule: &Molecule) -> Vec<[f64; 3]> {
    (0..molecule.len())
        .map(|a| [0.3 - 0.2 * a as f64, 0.1 * a as f64, -0.25 + 0.3 * a as f64])
        .collect()
}

#[test]
fn a_moved_closed_shell_has_its_own_shifts() {
    let input = water();
    check(&input, &displaced(&input, &mode(&input), 0.1), &PROPERTIES);
}

#[test]
fn a_moved_radical_has_its_own_shifts() {
    let input = amidogen();
    // The second hyperpolarizability is that of closed shells.
    let properties: Vec<Property> = PROPERTIES
        .into_iter()
        .filter(|(name, _)| *name != "second hyperpolarizability")
        .collect();
    check(&input, &displaced(&input, &mode(&input), 0.1), &properties);
}

/// Displaced atoms, and the strained cell with them.
#[test]
fn a_moved_cell_has_its_own_shifts() {
    let input = molecule(&[(9, [0.0, 0.05, 0.02]), (1, [1.5, 0.5, 0.7])], 0, 1).with_cell(
        Lattice::new([[5.4, 0.0, 0.0], [0.3, 7.1, 0.0], [-0.2, 0.25, 6.9]]).expect("cell"),
    );
    let strain = [[0.02, 0.01, 0.0], [0.01, -0.01, 0.005], [0.0, 0.005, 0.015]];
    let properties: [Property; 3] = [
        ("elastic constants and internal strain", |c, m, o| {
            let (elastic, internal) = response::strain_frozen::analytic_clamped_and_internal(
                c,
                m,
                o,
                &Default::default(),
                &Default::default(),
            )
            .expect("elastic");
            [
                elastic.constants.voigt.concat(),
                internal.lambda.iter().flatten().copied().collect(),
            ]
            .concat()
        }),
        ("Hessian", PROPERTIES[6].1),
        ("stress", |c, m, o| {
            flat(&gxtb_rs::calculator::periodic_analytic_stress(c, m, o).expect("stress"))
        }),
    ];
    let displaced = displaced(&input, &mode(&input), 0.1);
    let strained = gxtb_rs::elastic::strained_molecule(&input, &strain).expect("strained");
    check(&input, &displaced, &properties[2..]);
    check(&input, &strained, &properties);
}
