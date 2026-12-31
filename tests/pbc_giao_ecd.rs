// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! London ECD of crystals: the molecular limit, the independence of the
//! chosen cell and of the lattice images of its atoms, and the convergence
//! with the momentum mesh.

use gxtb_rs::magnetic::field::LondonPhaseModel;
use gxtb_rs::magnetic::{
    GiaoEcdSpectrum, td_ecd_giao_from_state, td_ecd_giao_from_state_with_phase,
};
use gxtb_rs::phonon::supercell::build_supercell;
use gxtb_rs::response::{TdMethod, TdOptions, TdSpin};
use gxtb_rs::{
    Atom, GeneratedScfOptions, GeneratedScfState, GxtbCalculator, GxtbError, Lattice, Molecule,
    ParameterStore,
};

fn atoms(rows: &[(u8, [f64; 3])]) -> Vec<Atom> {
    rows.iter()
        .map(|&(atomic_number, position)| Atom {
            atomic_number,
            position,
        })
        .collect()
}

/// The converged state of a primitive cell on an SCF mesh, or of a molecule.
fn state(cell: &Molecule, mesh: [usize; 3]) -> GeneratedScfState {
    let calculator = GxtbCalculator::new(ParameterStore::from_path("data/parameters").unwrap());
    let molecule = if mesh == [1; 3] {
        cell.clone()
    } else {
        build_supercell(cell, mesh).unwrap().molecule
    };
    let mut options = GeneratedScfOptions::default();
    options.scf.energy_tolerance = 1e-13;
    options.scf.density_tolerance = 1e-11;
    options.scf.residual_tolerance = 1e-11;
    options.kpoint_grid = (mesh != [1; 3]).then_some(mesh);
    let state = calculator.generate_scf_state(&molecule, options).unwrap();
    assert!(state.scc_converged);
    state
}

fn spectrum(cell: &Molecule, mesh: [usize; 3], td: &TdOptions) -> GiaoEcdSpectrum {
    let result = td_ecd_giao_from_state(&mut state(cell, mesh), td).unwrap();
    assert!(result.converged);
    result
}

fn options(method: TdMethod, n_states: usize) -> TdOptions {
    TdOptions {
        n_states,
        method,
        tolerance: 1e-8,
        ..TdOptions::default()
    }
}

/// A chiral cell of lithium hydride.
fn lithium_hydride(hydrogen_image: f64) -> Molecule {
    let vectors = [[5.3, 0.0, 0.0], [0.21, 5.5, 0.0], [-0.15, 0.32, 5.9]];
    let hydrogen = [1.9, 0.35, -0.24];
    Molecule::new(
        atoms(&[
            (3, [0.0; 3]),
            (
                1,
                std::array::from_fn(|c| {
                    hydrogen[c] + hydrogen_image * (vectors[0][c] - vectors[2][c])
                }),
            ),
        ]),
        0,
    )
    .unwrap()
    .with_cell(Lattice::new(vectors).unwrap())
}

/// The Lorentzian spectra of the oscillator and the rotatory strength.
fn broadened(spectrum: &GiaoEcdSpectrum) -> Vec<[f64; 2]> {
    let width = 0.08;
    (0..40)
        .map(|point| {
            let energy = 0.1 + 0.03 * f64::from(point);
            let mut out = [0.0; 2];
            for line in &spectrum.states {
                let x = energy - line.omega;
                let denominator = x * x + width * width;
                let shape = width / denominator / std::f64::consts::PI;
                let slope = -2.0 * x * shape / denominator;
                out[0] += line.oscillator_strength * shape;
                out[1] += line.rotatory_length_giao * shape - line.rotatory_derivative * slope;
            }
            out
        })
        .collect()
}

fn largest(a: &[[f64; 2]], column: usize) -> f64 {
    a.iter().fold(0.0, |m: f64, x| m.max(x[column].abs()))
}

fn distance(a: &[[f64; 2]], b: &[[f64; 2]], column: usize) -> f64 {
    a.iter()
        .zip(b)
        .fold(0.0, |m: f64, (a, b)| m.max((a[column] - b[column]).abs()))
}

#[test]
fn a_dilute_crystal_approaches_the_molecular_rotatory_strengths() {
    let peroxide: &[(u8, [f64; 3])] = &[
        (8, [0.02, 1.38, -0.11]),
        (8, [-0.03, -1.37, -0.09]),
        (1, [1.62, 1.71, 0.72]),
        (1, [-1.35, -1.72, 1.05]),
    ];
    let radical: &[(u8, [f64; 3])] = &[
        (7, [0.0, 0.05, 0.1]),
        (8, [2.6, -0.1, 0.2]),
        (1, [-0.8, 1.6, 0.7]),
        (1, [3.3, 0.9, -1.3]),
    ];
    for (name, rows, multiplicity) in [("H2O2", peroxide, 1), ("HNOH", radical, 2)] {
        let molecule =
            Molecule::with_charge_and_multiplicity(atoms(rows), 0, multiplicity).unwrap();
        let td = options(TdMethod::Rpa, 4);
        let reference = spectrum(&molecule, [1; 3], &td);
        let scale = reference
            .states
            .iter()
            .fold(0.0, |m: f64, line| m.max(line.rotatory_length_giao.abs()));
        let errors = [20.0, 40.0].map(|a| {
            // One atom enters through a neighbouring cell.
            let mut moved = rows.to_vec();
            moved[2].1[1] += a;
            let cell = Lattice::new([[a, 0.0, 0.0], [0.0, a, 0.0], [0.0, 0.0, a]]).unwrap();
            let crystal = Molecule::with_charge_and_multiplicity(atoms(&moved), 0, multiplicity)
                .unwrap()
                .with_cell(cell);
            let crystal = spectrum(&crystal, [1; 3], &td);
            let mut errors = [0.0_f64; 2];
            for (a, b) in crystal.states.iter().zip(&reference.states) {
                errors[0] = errors[0].max((a.omega - b.omega).abs());
                errors[1] =
                    errors[1].max((a.rotatory_length_giao - b.rotatory_length_giao).abs() / scale);
                assert_eq!(a.rotatory_derivative, 0.0);
            }
            println!(
                "{name}, cell {a} bohr: ω {:.3e}, R {:.3e}",
                errors[0], errors[1]
            );
            errors
        });
        for (near, far) in errors[0].iter().zip(&errors[1]) {
            assert!((6.0..10.0).contains(&(near / far)));
        }
        assert!(errors[1][1] < 1e-2);
    }
}

#[test]
fn the_rotatory_strengths_do_not_depend_on_the_chosen_cell() {
    for method in [TdMethod::Rpa, TdMethod::Tda] {
        let td = options(method, 400);
        let primitive = spectrum(&lithium_hydride(0.0), [2, 1, 1], &td);
        let largest = primitive
            .states
            .iter()
            .fold(0.0, |m: f64, line| m.max(line.rotatory_length_giao.abs()));
        assert!(largest > 1e-6);

        // Another image of one atom.
        let image = spectrum(&lithium_hydride(1.0), [2, 1, 1], &td);
        let mut error = 0.0_f64;
        for (a, b) in image.states.iter().zip(&primitive.states) {
            error = error.max((a.rotatory_length_giao - b.rotatory_length_giao).abs());
        }
        println!("{method:?}: another atom image {error:.2e} of {largest:.2e}");
        assert!(error < 1e-7 * largest);

        // The doubled cell has twice the excitations. Half of them carry the
        // crystal momentum of the zone boundary and are dark.
        let cell = lithium_hydride(0.0);
        let mut vectors = *cell.cell().unwrap().vectors();
        let mut rows = cell.atoms().to_vec();
        rows.extend(cell.atoms().iter().map(|atom| Atom {
            atomic_number: atom.atomic_number,
            position: std::array::from_fn(|c| atom.position[c] + vectors[0][c]),
        }));
        vectors[0] = vectors[0].map(|x| 2.0 * x);
        let doubled = Molecule::new(rows, 0)
            .unwrap()
            .with_cell(Lattice::new(vectors).unwrap());
        let doubled = spectrum(&doubled, [1; 3], &td);
        assert!(doubled.excitation_space_dim > primitive.excitation_space_dim);
        let (small, large) = (broadened(&primitive), broadened(&doubled));
        for (column, label) in ["oscillator", "rotatory"].into_iter().enumerate() {
            let error = small.iter().zip(&large).fold(0.0, |m: f64, (a, b)| {
                m.max((2.0 * a[column] - b[column]).abs())
            });
            let scale = small.iter().fold(0.0, |m: f64, a| m.max(a[column].abs()));
            println!("{method:?}: doubled cell, {label} strength {error:.2e} of {scale:.2e}");
            assert!(error < 1e-7 * scale);
        }
    }
}

/// A stack of hydrogen molecules in which the second is turned against the
/// first.
fn twisted_stack() -> Molecule {
    let (bond, turn) = (0.75_f64, 0.9_f64);
    let (y, z) = (bond * turn.cos(), bond * turn.sin());
    Molecule::new(
        atoms(&[
            (1, [0.0, bond, 0.0]),
            (1, [0.1, -bond, 0.0]),
            (1, [2.6, y, z]),
            (1, [2.7, -y, -z]),
        ]),
        0,
    )
    .unwrap()
    .with_cell(Lattice::new([[5.4, 0.0, 0.0], [0.3, 11.0, 0.0], [-0.2, 0.4, 11.5]]).unwrap())
}

#[test]
fn the_broadened_spectrum_settles_with_the_mesh() {
    let td = options(TdMethod::Rpa, 4000);
    let spectra = [2, 4, 6, 8].map(|n| broadened(&spectrum(&twisted_stack(), [n, 1, 1], &td)));
    for column in 0..2 {
        let scale = largest(&spectra[3], column);
        let steps = [0, 1, 2].map(|i| distance(&spectra[i], &spectra[i + 1], column) / scale);
        println!("column {column}: scale {scale:.3e}, relative steps {steps:.5?}");
        assert!(steps[1] < 0.4 * steps[0] && steps[2] < 0.4 * steps[1]);
    }
}

#[test]
fn a_crystal_refuses_the_operator_phase_and_has_dark_triplets() {
    let mut state = state(&lithium_hydride(0.0), [1; 3]);
    let mut td = options(TdMethod::Rpa, 3);
    let refusal =
        td_ecd_giao_from_state_with_phase(&mut state, &td, LondonPhaseModel::FullOperator);
    assert!(matches!(refusal, Err(GxtbError::InvalidInput(_))));
    td.spin = TdSpin::Triplet;
    let triplets = td_ecd_giao_from_state(&mut state, &td).unwrap();
    assert!(triplets.converged && triplets.states.len() == 3);
    for line in &triplets.states {
        assert!(line.omega > 0.0 && line.rotatory_length_giao == 0.0);
    }
}
