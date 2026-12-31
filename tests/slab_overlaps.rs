// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Where the polar slab (periodic/THEORY.md §13.5) meets the other changes of
//! alpha.7: an NN-xTB model on a slab, and the settling of open-shell states
//! on a degenerate shell, which is a molecular step and must leave a cell as
//! it was.

mod nn_support;

use gxtb_rs::molecule::{Atom, Molecule, Periodicity};
use gxtb_rs::periodic::Lattice;
use gxtb_rs::{GeneratedScfOptions, GxtbCalculator, ParameterStore};
use nn_support::{density_model, following, model};

fn calculator() -> GxtbCalculator {
    GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"))
}

/// A slab (vacuum along the third vector) of the given atoms (bohr).
fn slab(atoms: &[(u8, [f64; 3])], multiplicity: u8) -> Molecule {
    let cell = [[6.4, 0.0, 0.0], [1.3, 6.9, 0.0], [0.6, -0.3, 34.0]];
    Molecule::with_charge_and_multiplicity(
        atoms.iter().map(|&(atomic_number, position)| Atom { atomic_number, position }).collect(),
        0,
        multiplicity,
    )
    .expect("slab")
    .with_cell(Lattice::with_periodicity(cell, Periodicity::new([true, true, false]).expect("mask")).expect("cell"))
}

/// HF molecules standing up: the slab has a dipole across it.
fn polar_hf() -> Molecule {
    slab(&[(9, [0.0, 0.1, 0.0]), (1, [0.5, 0.0, 1.70])], 1)
}

fn displaced(molecule: &Molecule, coordinate: usize, step: f64) -> Molecule {
    let mut atoms = molecule.atoms().to_vec();
    atoms[coordinate / 3].position[coordinate % 3] += step;
    Molecule::with_charge_and_multiplicity(atoms, 0, molecule.spin_multiplicity())
        .expect("displaced")
        .with_cell(molecule.cell().expect("cell").clone())
}

/// Fourth-order central difference.
fn slope(f: impl Fn(f64) -> f64, step: f64) -> f64 {
    (8.0 * (f(step) - f(-step)) - (f(2.0 * step) - f(-2.0 * step))) / (12.0 * step)
}

/// With a following NN-xTB model, of either head, the forces of a polar slab
/// are the slope of its energy, every coordinate.
#[test]
fn a_polar_slab_with_a_following_model_has_forces_that_are_the_slope_of_its_energy() {
    let calc = calculator();
    let molecule = polar_hf();
    for (head, model) in [
        ("shifts", model(&molecule, 8, 0.7, &[])),
        ("shifts and density head", density_model(&molecule, 8, 0.7, &[])),
    ] {
        let mut options = following(&model, &molecule);
        options.scf.energy_tolerance = 1.0e-12;
        options.scf.density_tolerance = 1.0e-10;
        options.scf.residual_tolerance = 1.0e-10;
        options.include_derivative_buffers = true;
        let (result, _) = calc.calculate_with_generated_state(&molecule, options.clone()).expect("SCF");
        let analytic: Vec<f64> = result.gradient.iter().flatten().copied().collect();
        for (coordinate, value) in analytic.iter().enumerate() {
            let expected = slope(
                |h| {
                    let moved = displaced(&molecule, coordinate, h);
                    let mut energy = following(&model, &moved);
                    energy.scf = options.scf.clone();
                    energy.include_derivative_buffers = false;
                    calc.calculate_with_generated_state(&moved, energy).expect("SCF").0.energy.free_energy()
                },
                4.0e-3,
            );
            println!("{head} {coordinate}: {value:.10} {expected:.10}");
            assert!((value - expected).abs() < 2.0e-8, "{head}, coordinate {coordinate}: {value} against {expected}");
        }
    }
}

/// An open-shell slab whose atoms look symmetric to the molecular test is not
/// settled: no report, and the same bits with the step switched off.
#[test]
fn an_open_shell_slab_is_left_to_the_scf() {
    let calc = calculator();
    // Three hydrogens around a carbon, flat in the plane of the slab: as a
    // molecule this is CH3 with a three-fold axis.
    let r = 2.04;
    let mut atoms = vec![(6u8, [3.2, 3.4, 0.0])];
    atoms.extend((0..3).map(|i| {
        let t = 2.0 * std::f64::consts::PI * i as f64 / 3.0;
        (1u8, [3.2 + r * t.cos(), 3.4 + r * t.sin(), 0.0])
    }));
    let molecule = slab(&atoms, 2);
    let mut options = GeneratedScfOptions::default();
    options.include_derivative_buffers = true;
    let (settled, state) = calc.calculate_with_generated_state(&molecule, options.clone()).expect("SCF");
    assert!(state.degenerate_shell.is_none(), "{:?}", state.degenerate_shell);
    options.settle_degenerate_shell = false;
    let (kept, _) = calc.calculate_with_generated_state(&molecule, options).expect("SCF");
    assert_eq!(settled.energy.total().to_bits(), kept.energy.total().to_bits());
    assert_eq!(settled.gradient, kept.gradient);
}
