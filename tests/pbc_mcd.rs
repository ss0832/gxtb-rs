// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Magnetic circular dichroism of crystals: the molecular limit, the
//! independence of the chosen cell, and the roots of the ordinary spectrum.

use gxtb_rs::magnetic::mcd::{McdSpectrum, faraday_terms_from_state};
use gxtb_rs::phonon::supercell::build_supercell;
use gxtb_rs::response::{TdMethod, TdOptions, excitations_from_state};
use gxtb_rs::{Atom, GeneratedScfOptions, GxtbCalculator, Lattice, Molecule, ParameterStore};

fn atoms(rows: &[(u8, [f64; 3])]) -> Vec<Atom> {
    rows.iter()
        .map(|&(atomic_number, position)| Atom {
            atomic_number,
            position,
        })
        .collect()
}

fn scf_options(mesh: [usize; 3]) -> GeneratedScfOptions {
    let mut options = GeneratedScfOptions::default();
    options.scf.energy_tolerance = 1e-13;
    options.scf.density_tolerance = 1e-11;
    options.scf.residual_tolerance = 1e-11;
    options.kpoint_grid = (mesh != [1; 3]).then_some(mesh);
    options
}

/// The spectrum of a primitive cell on an SCF mesh.
fn spectrum(cell: &Molecule, mesh: [usize; 3], td: &TdOptions) -> McdSpectrum {
    let calculator = GxtbCalculator::new(ParameterStore::from_path("data/parameters").unwrap());
    let molecule = if mesh == [1; 3] {
        cell.clone()
    } else {
        build_supercell(cell, mesh).unwrap().molecule
    };
    let mut state = calculator
        .generate_scf_state(&molecule, scf_options(mesh))
        .unwrap();
    assert!(state.scc_converged);
    let result = faraday_terms_from_state(&mut state, td).unwrap();
    assert!(result.converged);
    result
}

fn options(method: TdMethod, n_states: usize) -> TdOptions {
    TdOptions {
        n_states,
        method,
        tolerance: 1e-9,
        ..TdOptions::default()
    }
}

#[test]
fn a_dilute_crystal_approaches_the_molecular_faraday_terms() {
    for (name, first, multiplicity) in [("H2O", 8, 1), ("NH2", 7, 2)] {
        let rows = [
            (first, [0.18, -0.04, 0.12]),
            (1, [1.96, 0.17, 0.51]),
            (1, [-0.25, 1.71, 0.34]),
        ];
        let molecule =
            Molecule::with_charge_and_multiplicity(atoms(&rows), 0, multiplicity).unwrap();
        for method in [TdMethod::Tda, TdMethod::Rpa] {
            let td = options(method, 4);
            let reference = spectrum(&molecule, [1; 3], &td);
            let scale = reference
                .states
                .iter()
                .fold(0.0, |m: f64, line| m.max(line.faraday_b.abs()));
            let errors = [18.0, 36.0].map(|a| {
                let cell = Lattice::new([[a, 0.0, 0.0], [0.0, a, 0.0], [0.0, 0.0, a]]).unwrap();
                let crystal = spectrum(&molecule.clone().with_cell(cell), [1; 3], &td);
                let mut errors = [0.0_f64; 2];
                for (a, b) in crystal.states.iter().zip(&reference.states) {
                    errors[0] = errors[0].max((a.omega - b.omega).abs());
                    errors[1] = errors[1].max((a.faraday_b - b.faraday_b).abs() / scale);
                }
                println!(
                    "{name} {method:?} cell {a}: ω {:.3e}, B {:.3e} of {scale:.3e}",
                    errors[0], errors[1]
                );
                errors
            });
            assert!(errors[1][0] < 2e-4 && errors[1][1] < 1e-2);
            assert!(errors[0][1] / errors[1][1] > 5.0);
        }
    }
}

fn hydrogen() -> (Vec<Atom>, [[f64; 3]; 3]) {
    (
        atoms(&[(1, [0.12, -0.04, 0.01]), (1, [1.35, 0.31, 0.45])]),
        [[5.6, 0.0, 0.0], [0.4, 5.9, 0.0], [-0.3, 0.5, 6.3]],
    )
}

/// Doubling the cell folds more excitations to zero momentum. They stay dark,
/// and the bright lines keep their positions and strengths per atom.
#[test]
fn faraday_terms_do_not_depend_on_the_chosen_cell() {
    let (small, vectors) = hydrogen();
    let mut large = small.clone();
    large.extend(small.iter().map(|atom| Atom {
        atomic_number: atom.atomic_number,
        position: std::array::from_fn(|c| atom.position[c] + vectors[0][c]),
    }));
    let mut doubled = vectors;
    doubled[0] = doubled[0].map(|x| 2.0 * x);
    let small = Molecule::new(small, 0)
        .unwrap()
        .with_cell(Lattice::new(vectors).unwrap());
    let large = Molecule::new(large, 0)
        .unwrap()
        .with_cell(Lattice::new(doubled).unwrap());
    for method in [TdMethod::Tda, TdMethod::Rpa] {
        let td = options(method, 1000);
        let a = spectrum(&small, [2, 3, 2], &td);
        let b = spectrum(&large, [1, 3, 2], &td);
        assert!(b.states.len() > a.states.len());
        let scale = a
            .states
            .iter()
            .fold(0.0, |m: f64, line| m.max(line.faraday_b.abs()));
        let mut worst = [0.0_f64; 2];
        let mut taken = vec![false; b.states.len()];
        for line in &a.states {
            // Accidental coincidences with dark lines share the position.
            let (index, partner) = b
                .states
                .iter()
                .enumerate()
                .min_by(|x, y| {
                    let distance =
                        |l: &gxtb_rs::magnetic::mcd::McdState| (l.omega - line.omega).abs();
                    distance(x.1).total_cmp(&distance(y.1))
                })
                .unwrap();
            taken[index] = true;
            worst[0] = worst[0].max((partner.omega - line.omega).abs());
            worst[1] = worst[1].max((0.5 * partner.faraday_b - line.faraday_b).abs() / scale);
        }
        let dark = b
            .states
            .iter()
            .zip(&taken)
            .filter(|(_, taken)| !**taken)
            .fold(0.0, |m: f64, (line, _)| m.max(line.faraday_b.abs()));
        println!(
            "{method:?}: {} and {} lines, ω {:.2e}, B {:.2e} of {scale:.3e}, folded lines {:.2e}",
            a.states.len(),
            b.states.len(),
            worst[0],
            worst[1],
            dark / scale
        );
        assert!(worst[0] < 1e-9 && worst[1] < 1e-6 && dark < 1e-6 * scale);
    }
}

/// The zero-field roots are vertical members of the ordinary spectrum of the
/// Born–von Kármán supercell.
#[test]
fn the_lines_are_roots_of_the_ordinary_spectrum() {
    let (small, vectors) = hydrogen();
    let cell = Molecule::new(small, 0)
        .unwrap()
        .with_cell(Lattice::new(vectors).unwrap());
    let mesh = [1, 1, 3];
    let td = options(TdMethod::Tda, 3);
    let lines = spectrum(&cell, mesh, &td);
    let calculator = GxtbCalculator::new(ParameterStore::from_path("data/parameters").unwrap());
    let supercell = build_supercell(&cell, mesh).unwrap().molecule;
    let mut state = calculator
        .generate_scf_state(&supercell, scf_options(mesh))
        .unwrap();
    let ordinary =
        excitations_from_state(&mut state, &scf_options(mesh), &options(TdMethod::Tda, 9)).unwrap();
    for line in &lines.states {
        let distance = ordinary
            .states
            .iter()
            .map(|root| (root.omega - line.omega).abs())
            .fold(f64::INFINITY, f64::min);
        println!("ω {:.8}, distance {distance:.2e}", line.omega);
        assert!(distance < 1e-8);
    }
}
