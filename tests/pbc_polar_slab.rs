// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Slabs with a dipole across them (periodic/THEORY.md §13.5).
//!
//! The kernels of the lattice sum carry a term that removes the interaction
//! of the slab with its stacked copies through the uniform field between them.
//! What the calculation then returns is a property of the slab alone: it does
//! not depend on the vacuum, on which lattice vector spans it, on where the
//! slab stands in the cell, or on which side is up. Every derivative of the
//! energy has to contain the same term, so each is compared with a difference
//! of the one below it. The kernels themselves are compared with the
//! two-dimensional Ewald sum in `periodic::ewald`.

use gxtb_rs::hessian::analytic_hessian;
use gxtb_rs::molecule::{Atom, Molecule, Periodicity};
use gxtb_rs::periodic::{Lattice, supercell};
use gxtb_rs::phonon::cubic::periodic_cubic_force_constants_analytic;
use gxtb_rs::response::cubic_force::AnalyticCubicOptions;
use gxtb_rs::{
    GeneratedScfOptions, GeneratedScfState, GxtbCalculator, GxtbError, ParameterStore,
    periodic_analytic_stress, periodic_numerical_stress,
};

fn calculator() -> GxtbCalculator {
    GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"))
}

fn options() -> GeneratedScfOptions {
    let mut options = GeneratedScfOptions::default();
    options.scf.energy_tolerance = 1.0e-12;
    options.scf.density_tolerance = 1.0e-10;
    options.scf.residual_tolerance = 1.0e-10;
    options
}

/// A layer of tilted diatomics in an oblique cell, both faces different.
#[derive(Clone, Copy)]
struct Layer {
    atoms: [(usize, [f64; 3]); 2],
    multiplicity: usize,
    vacuum: f64,
}

const HF: Layer = Layer {
    atoms: [(9, [0.0, 0.1, 0.0]), (1, [0.5, 0.0, 1.70])],
    multiplicity: 1,
    vacuum: 34.0,
};

/// The same layer without a dipole across it: the molecules lie in the plane.
const FLAT: Layer = Layer {
    atoms: [(9, [0.0, 0.1, 0.0]), (1, [1.68, 0.5, 0.0])],
    ..HF
};

const OH: Layer = Layer {
    atoms: [(8, [0.0, 0.1, 0.0]), (1, [0.5, 0.0, 1.80])],
    multiplicity: 2,
    ..HF
};

impl Layer {
    fn with_vacuum(self, vacuum: f64) -> Self {
        Self { vacuum, ..self }
    }

    fn molecule(&self) -> Molecule {
        self.placed(2, [false; 3], 0.0)
    }

    /// The layer with the vacuum along lattice vector `axis`, the Cartesian
    /// axes renamed to match, two of them reversed or none (a rotation) and
    /// everything shifted along the normal.
    fn placed(&self, axis: usize, reversed: [bool; 3], shift: f64) -> Molecule {
        let rows = [[6.4, 0.0, 0.0], [1.3, 6.9, 0.0], [0.6, -0.3, self.vacuum]];
        let turn = |v: [f64; 3]| -> [f64; 3] {
            let mut out = [0.0; 3];
            for c in 0..3 {
                out[(c + axis + 1) % 3] = if reversed[c] { -v[c] } else { v[c] };
            }
            out
        };
        let mut cell = [[0.0; 3]; 3];
        for (k, row) in rows.into_iter().enumerate() {
            cell[(k + axis + 1) % 3] = turn(row);
        }
        let mut mask = [true; 3];
        mask[axis] = false;
        let atoms = self
            .atoms
            .iter()
            .map(|&(atomic_number, position)| Atom {
                atomic_number: atomic_number as _,
                position: turn([position[0], position[1], position[2] + shift]),
            })
            .collect();
        Molecule::with_charge_and_multiplicity(atoms, 0, self.multiplicity as _)
            .expect("layer")
            .with_cell(
                Lattice::with_periodicity(cell, Periodicity::new(mask).expect("mask"))
                    .expect("cell"),
            )
    }
}

fn run(molecule: &Molecule, options: &GeneratedScfOptions) -> (f64, GeneratedScfState) {
    let calculator = calculator();
    let (result, state) = calculator
        .calculate_with_generated_state(molecule, options.clone())
        .expect("SCF");
    // What forces and stress are derivatives of; the total energy without an
    // electronic temperature.
    (result.energy.free_energy(), state)
}

fn energy_only() -> GeneratedScfOptions {
    let mut options = options();
    options.include_derivative_buffers = false;
    options
}

/// The kinds of calculation a slab goes through, each on a route of its own to
/// its lattice sums and their derivatives, with the replicas of the cell.
fn routes() -> Vec<(&'static str, Layer, [usize; 3], GeneratedScfOptions)> {
    // A mesh runs on the supercell that holds its replicas.
    let mut mesh = options();
    mesh.kpoint_grid = Some([2, 1, 1]);
    let mut warm = options();
    warm.scf.electronic_kt = Some(0.0127);
    let mut bare = options();
    bare.include_aes = false;
    vec![
        ("closed shell", HF, [1; 3], options()),
        ("open shell", OH, [1; 3], options()),
        ("k mesh", HF, [2, 1, 1], mesh),
        ("electron temperature", HF, [1; 3], warm),
        ("charges only", HF, [1; 3], bare),
    ]
}

#[test]
fn nothing_depends_on_the_vacuum() {
    for (name, layer, replicas, mut options) in routes() {
        options.include_derivative_buffers = false;
        // The default tolerance of the gate is on.
        let mut previous: Option<(f64, Vec<f64>, Vec<f64>)> = None;
        // Copies of a cell with replicas have to be further apart for the gate.
        for vacuum in [24.0, 34.0, 55.0, 90.0] {
            if vacuum < 30.0 && replicas != [1; 3] {
                continue;
            }
            let molecule = layer.with_vacuum(vacuum).molecule();
            let (energy, state) = run(&supercell(&molecule, replicas).expect("cell"), &options);
            let levels = state.scf.orbital_energies.clone();
            let charges = state.atomic_charges.clone();
            if let Some((last, last_levels, last_charges)) = &previous {
                eprintln!("{name}, {vacuum}: energy moves by {:.2e}", energy - last);
                assert!((energy - last).abs() < 1.0e-9, "{name}, {vacuum}");
                for (a, b) in levels.iter().zip(last_levels) {
                    assert!((a - b).abs() < 1.0e-8, "{name}, {vacuum}: level {a} was {b}");
                }
                for (a, b) in charges.iter().zip(last_charges) {
                    assert!((a - b).abs() < 1.0e-8, "{name}, {vacuum}: charge {a} was {b}");
                }
            }
            previous = Some((energy, levels, charges));
        }
    }
}

#[test]
fn nothing_depends_on_the_axis_the_side_or_the_place() {
    let options = energy_only();
    let (reference, _) = run(&HF.molecule(), &options);
    let places = [
        (0, [false; 3], 0.0),
        (1, [false; 3], 0.0),
        (2, [true, false, true], 0.0),
        (1, [false, true, true], 0.0),
        (2, [false; 3], 11.0),
        (0, [false; 3], -26.0),
        // Beyond the cell on either side.
        (2, [false; 3], 47.0),
    ];
    for (axis, reversed, shift) in places {
        let (energy, _) = run(&HF.placed(axis, reversed, shift), &options);
        assert!(
            (energy - reference).abs() < 1.0e-9,
            "axis {axis}, reversed {reversed:?}, shift {shift}: {:.2e}",
            energy - reference
        );
    }
}

#[test]
fn the_matrix_free_sum_and_the_supercell_agree() {
    let options = energy_only();
    let (reference, _) = run(&HF.molecule(), &options);
    let mut other = options.clone();
    other.periodic_matrix_free_ewald = true;
    let (energy, _) = run(&HF.molecule(), &other);
    assert!((energy - reference).abs() < 1.0e-10, "{:e}", energy - reference);

    let mut mesh = options.clone();
    mesh.kpoint_grid = Some([2, 1, 1]);
    let doubled = supercell(&HF.molecule(), [2, 1, 1]).expect("supercell");
    let (by_mesh, _) = run(&doubled, &mesh);
    let (by_cell, _) = run(&doubled, &options);
    assert!((by_mesh - by_cell).abs() < 1.0e-9, "{:e}", by_mesh - by_cell);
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

fn gradient(molecule: &Molecule, options: &GeneratedScfOptions) -> Vec<f64> {
    let calculator = calculator();
    let mut options = options.clone();
    options.include_derivative_buffers = true;
    let (result, _) = calculator
        .calculate_with_generated_state(molecule, options)
        .expect("SCF");
    result.gradient.iter().flatten().copied().collect()
}

#[test]
fn forces_are_the_slope_of_the_energy() {
    for (name, layer, replicas, options) in routes() {
        let molecule = supercell(&layer.molecule(), replicas).expect("cell");
        let analytic = gradient(&molecule, &options);
        // The replicas of an atom move together.
        let cells = analytic.len() / 6;
        let analytic: Vec<f64> = (0..6)
            .map(|c| (0..cells).map(|cell| analytic[6 * cell + c]).sum())
            .collect();
        let mut energy = options.clone();
        energy.include_derivative_buffers = false;
        for (coordinate, value) in analytic.iter().enumerate() {
            let step = 4.0e-3;
            let expected = slope(
                |h| {
                    let moved = (0..cells).fold(molecule.clone(), |moved, cell| {
                        displaced(&moved, 6 * cell + coordinate, h)
                    });
                    run(&moved, &energy).0
                },
                step,
            );
            eprintln!("{name} {coordinate}: {value:.10} {expected:.10}");
            assert!((value - expected).abs() < 2.0e-8, "{name}, {coordinate}");
        }
    }
}

#[test]
fn the_stress_is_the_slope_of_the_energy() {
    for (name, layer, replicas, options) in routes() {
        let molecule = supercell(&layer.molecule(), replicas).expect("cell");
        let calculator = calculator();
        let analytic = periodic_analytic_stress(&calculator, &molecule, &options).expect("stress");
        let numerical =
            periodic_numerical_stress(&calculator, &molecule, &options, 5.0e-4).expect("stress");
        for a in 0..3 {
            for b in 0..3 {
                let (value, expected) = (analytic[a][b], numerical[a][b]);
                eprintln!("{name} {a}{b}: {value:.4e} {expected:.4e}");
                assert!((value - expected).abs() < 2.0e-10, "{name}, {a}{b}");
            }
        }
    }
}

#[test]
fn the_hessian_is_the_slope_of_the_forces() {
    // The flat layer has no dipole across it until an atom moves, so its
    // Hessian contains the term although its energy and forces do not.
    let calculator = calculator();
    for (name, layer) in [("polar", HF), ("flat", FLAT), ("open shell", OH)] {
        let molecule = layer.molecule();
        let hessian = analytic_hessian(&calculator, &molecule, &options()).expect("Hessian");
        for column in 0..6 {
            let step = 4.0e-3;
            let forces: Vec<Vec<f64>> = [step, -step, 2.0 * step, -2.0 * step]
                .iter()
                .map(|&h| gradient(&displaced(&molecule, column, h), &options()))
                .collect();
            for row in 0..6 {
                let expected = (8.0 * (forces[0][row] - forces[1][row])
                    - (forces[2][row] - forces[3][row]))
                    / (12.0 * step);
                let value = hessian[(row, column)];
                assert!(
                    (value - expected).abs() < 1.0e-7,
                    "{name}, {row}, {column}: {value} {expected}"
                );
            }
        }
        // The same layer across a thicker vacuum has the same Hessian.
        let wide = layer.with_vacuum(60.0).molecule();
        let wide = analytic_hessian(&calculator, &wide, &options()).expect("Hessian");
        for row in 0..6 {
            for column in 0..6 {
                let change = wide[(row, column)] - hessian[(row, column)];
                assert!(change.abs() < 1.0e-7, "{name}, {row}, {column}: {change:e}");
            }
        }
    }
}

#[test]
#[ignore = "about three minutes; the rest of the file takes five seconds"]
fn third_derivatives_are_the_slope_of_the_hessian() {
    let calculator = calculator();
    let molecule = HF.molecule();
    let tensor = periodic_cubic_force_constants_analytic(
        &calculator,
        &molecule,
        [1, 1, 1],
        &options(),
        &AnalyticCubicOptions::default(),
    )
    .expect("third derivatives");
    for moved in 0..6 {
        let step = 4.0e-3;
        let hessians: Vec<_> = [step, -step, 2.0 * step, -2.0 * step]
            .iter()
            .map(|&h| {
                analytic_hessian(&calculator, &displaced(&molecule, moved, h), &options())
                    .expect("Hessian")
            })
            .collect();
        for row in 0..6 {
            for column in 0..6 {
                let expected = (8.0 * (hessians[0][(row, column)] - hessians[1][(row, column)])
                    - (hessians[2][(row, column)] - hessians[3][(row, column)]))
                    / (12.0 * step);
                let value = tensor.constants[moved][(row, column)];
                assert!(
                    (value - expected).abs() < 2.0e-7,
                    "{moved}, {row}, {column}: {value} {expected}"
                );
            }
        }
    }
}

#[test]
fn a_thin_vacuum_and_a_polar_chain_are_still_refused() {
    let calculator = calculator();
    let thin = HF.with_vacuum(8.0).molecule();
    match calculator.generate_scf_state(&thin, energy_only()) {
        Err(GxtbError::InvalidInput(message)) => {
            assert!(message.contains("too thin"), "{message}");
        }
        other => panic!("a thin vacuum was accepted: {:?}", other.map(|_| ())),
    }
    let chain = Molecule::new(HF.molecule().atoms().to_vec(), 0)
        .expect("chain")
        .with_cell(
            Lattice::with_periodicity(
                [[6.4, 0.0, 0.0], [0.0, 60.0, 0.0], [0.0, 0.0, 60.0]],
                Periodicity::new([true, false, false]).expect("mask"),
            )
            .expect("cell"),
        );
    match calculator.generate_scf_state(&chain, energy_only()) {
        Err(GxtbError::NotImplemented { feature, .. }) => {
            assert!(feature.contains("POLAR chain"), "{feature}");
        }
        other => panic!("a polar chain was accepted: {:?}", other.map(|_| ())),
    }
}
