// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! The model that ships with the crate (`--nn bundled`): its energies are
//! stored, its forces are their derivatives, and an element outside its
//! training keeps the parameters of g-xTB with this trained network as well.

mod nn_support;

use gxtb_rs::molecule::Molecule;
use gxtb_rs::nn::{NnModel, load_model};
use nn_support::*;
use std::sync::Arc;

fn bundled() -> Arc<NnModel> {
    Arc::new(load_model("bundled").expect("bundled model"))
}

fn ammonium() -> Molecule {
    let d = 1.11;
    molecule(
        &[
            (7, [0.02, -0.01, 0.03]),
            (1, [d, d, d]),
            (1, [d, -d, -d]),
            (1, [-d, d, -d]),
            (1, [-d, -d, d]),
        ],
        1,
        1,
    )
}

fn tetrachloride() -> Molecule {
    molecule(
        &[
            (22, [0.02, -0.03, 0.05]),
            (17, [2.41, 2.36, 2.38]),
            (17, [2.33, -2.40, -2.37]),
            (17, [-2.42, 2.35, -2.36]),
            (17, [-2.37, -2.39, 2.43]),
        ],
        0,
        1,
    )
}

fn energy(model: Option<&Arc<NnModel>>, structure: &Molecule) -> f64 {
    let options = match model {
        Some(model) => following(model, structure),
        None => options(),
    };
    calculator()
        .calculate_with_generated_scf(structure, options)
        .expect("point")
        .energy
        .total()
}

/// Closed and open shells, an ion and a structure with an unknown element:
/// (name, structure, energy with the model, energy without it), in hartree.
#[test]
fn the_energies_are_those_stored_for_the_shipped_file() {
    let hydroxyl = molecule(&[(8, [0.0, 0.0, 0.0]), (1, [0.1, 0.2, 1.82])], 0, 2);
    let model = bundled();
    for (name, structure, stored, stored_plain) in [
        ("water", water(), -76.4383590297, -76.4371085806),
        ("ammonium", ammonium(), -56.8795921129, -56.8851640276),
        ("hydroxyl", hydroxyl, -75.7381797145, -75.7382426642),
        (
            "titanium tetrachloride",
            tetrachloride(),
            -2690.4389755905,
            -2690.4403477843,
        ),
    ] {
        let here = energy(Some(&model), &structure);
        let plain = energy(None, &structure);
        assert!((here - stored).abs() < 1.0e-8, "{name}: {here} {stored}");
        assert!(
            (plain - stored_plain).abs() < 1.0e-8,
            "{name} without the model: {plain} {stored_plain}"
        );
    }
}

#[test]
fn the_forces_are_derivatives_of_the_energy() {
    let model = bundled();
    for (name, structure) in [
        ("water", water()),
        ("ammonium", ammonium()),
        ("titanium tetrachloride", tetrachloride()),
    ] {
        let along: Vec<[f64; 3]> = (0..structure.len())
            .map(|a| {
                [
                    0.3 - 0.2 * a as f64,
                    0.15 * a as f64,
                    -0.25 + 0.2 * a as f64,
                ]
            })
            .collect();
        let mut with_forces = following(&model, &structure);
        with_forces.include_derivative_buffers = true;
        let force: f64 = calculator()
            .calculate_with_generated_scf(&structure, with_forces)
            .expect("point")
            .gradient
            .iter()
            .flatten()
            .zip(along.iter().flatten())
            .map(|(g, v)| g * v)
            .sum();
        let expected = five_point(5.0e-3, |t| {
            vec![energy(Some(&model), &displaced(&structure, &along, t))]
        })[0];
        assert!(
            (force - expected).abs() < 1.0e-8,
            "{name}: {force} {expected}"
        );
    }
}

/// The metal has no shift, and the ligands have those of a structure without
/// it, although the trained weights are far from the random ones of
/// `nn_unknown_elements`.
#[test]
fn an_element_outside_the_training_keeps_the_parameters_of_gxtb() {
    let model = bundled();
    assert!(!model.covered_elements.contains(&22));
    assert!(model.covered_elements.contains(&17));
    let full = tetrachloride();
    let ligands =
        Molecule::with_charge_and_multiplicity(full.atoms()[1..].to_vec(), 0, 1).expect("ligands");
    let (with, without) = (
        model.predict(&full).expect("shifts"),
        model.predict(&ligands).expect("shifts"),
    );
    let mut compared = 0;
    for class in gxtb_rs::nn::implemented_classes() {
        let (Some(a), Some(b)) = (with.raw(class.id), without.raw(class.id)) else {
            continue;
        };
        if class.layout.is_global() {
            continue;
        }
        let width = a.len() / full.len();
        assert!(a[..width].iter().all(|&x| x == 0.0), "{}", class.id);
        for (x, y) in a[width..].iter().zip(b) {
            assert_eq!(x.to_bits(), y.to_bits(), "{}: {x} {y}", class.id);
            compared += usize::from(*x != 0.0);
        }
    }
    assert!(compared > 50, "only {compared} shifts were not zero");
}
