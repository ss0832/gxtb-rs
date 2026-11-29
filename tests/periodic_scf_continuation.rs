// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Accepted-state SCF continuation versus independent cold calculations.
use gxtb_rs::calculator::periodic_optimizer::PeriodicScfEvaluator;
use gxtb_rs::periodic::Lattice;
use gxtb_rs::{Atom, GeneratedScfOptions, GxtbCalculator, Molecule, ParameterStore};

#[test]
fn kpoint_lif_continuation_matches_independent_density_guess() {
    let calculator = GxtbCalculator::new(ParameterStore::from_path("data/parameters").unwrap());
    let h = 4.027 * gxtb_rs::molecule::BOHR_PER_ANGSTROM / 2.0;
    let home = Molecule::new(
        vec![
            Atom {
                atomic_number: 3,
                position: [0.0; 3],
            },
            Atom {
                atomic_number: 9,
                position: [h; 3],
            },
        ],
        0,
    )
    .unwrap()
    .with_cell(Lattice::new([[0.0, h, h], [h, 0.0, h], [h, h, 0.0]]).unwrap());
    let mut options = GeneratedScfOptions::default();
    options.kpoint_grid = Some([2; 3]);
    options.scf.energy_tolerance = 1.0e-12;
    options.scf.density_tolerance = 1.0e-10;
    let reference = gxtb_rs::periodic::supercell(&home, [2; 3]).unwrap();
    let mut warm = PeriodicScfEvaluator::new(&calculator, &options);
    warm.evaluate(&reference, false).unwrap();
    warm.accept_latest();
    let mut atoms = home.atoms().to_vec();
    atoms[0].position[0] += 0.01;
    let trial = gxtb_rs::periodic::supercell(
        &Molecule::new(atoms, 0)
            .unwrap()
            .with_cell(home.cell().unwrap().clone()),
        [2; 3],
    )
    .unwrap();
    let (energy, gradient, stress) = warm.evaluate(&trial, true).unwrap();
    let mut cold = PeriodicScfEvaluator::new(&calculator, &options);
    cold.set_warm_start(false);
    let (expected, force, tensor) = cold.evaluate(&trial, true).unwrap();
    let force_error = gradient
        .iter()
        .flatten()
        .zip(force.iter().flatten())
        .fold(0.0f64, |m, (a, b)| m.max((a - b).abs()));
    let stress_error = stress
        .iter()
        .flatten()
        .zip(tensor.iter().flatten())
        .fold(0.0f64, |m, (a, b)| m.max((a - b).abs()));
    eprintln!(
        "LiF 222: warm/cold cycles={}/{} energy error={:e} force error={force_error:e} stress error={stress_error:e}",
        warm.last_scf_cycles,
        cold.last_scf_cycles,
        (energy - expected).abs()
    );
    assert!((energy - expected).abs() < 1.0e-8 && force_error < 1.0e-6 && stress_error < 1.0e-8);
}

#[test]
fn spin_resolved_periodic_density_guess_matches_cold_open_shell() {
    let calculator = GxtbCalculator::new(ParameterStore::from_path("data/parameters").unwrap());
    let reference = Molecule::with_charge_and_multiplicity(
        vec![Atom {
            atomic_number: 1,
            position: [0.0; 3],
        }],
        0,
        2,
    )
    .unwrap()
    .with_cell(Lattice::new([[20.0, 0.0, 0.0], [0.0, 20.0, 0.0], [0.0, 0.0, 20.0]]).unwrap());
    let options = GeneratedScfOptions::default();
    let mut warm = PeriodicScfEvaluator::new(&calculator, &options);
    warm.evaluate(&reference, false).unwrap();
    warm.accept_latest();
    let trial = Molecule::with_charge_and_multiplicity(reference.atoms().to_vec(), 0, 2)
        .unwrap()
        .with_cell(Lattice::new([[20.1, 0.0, 0.0], [0.0, 20.0, 0.0], [0.0, 0.0, 20.0]]).unwrap());
    let (energy, gradient, stress) = warm.evaluate(&trial, true).unwrap();
    let mut cold = PeriodicScfEvaluator::new(&calculator, &options);
    cold.set_warm_start(false);
    let (expected, force, tensor) = cold.evaluate(&trial, true).unwrap();
    assert!((energy - expected).abs() < 1.0e-10);
    for (a, b) in gradient.iter().flatten().zip(force.iter().flatten()) {
        assert!((a - b).abs() < 1.0e-9);
    }
    for (a, b) in stress.iter().flatten().zip(tensor.iter().flatten()) {
        assert!((a - b).abs() < 1.0e-9);
    }
}

#[test]
fn five_ionic_crystals_reuse_scf_without_changing_energy_forces_or_stress() {
    let calculator = GxtbCalculator::new(ParameterStore::from_path("data/parameters").unwrap());
    for (name, z1, z2, a) in [
        ("LiF", 3, 9, 4.027),
        ("NaF", 11, 9, 4.635),
        ("NaCl", 11, 17, 5.64),
        ("KF", 19, 9, 5.347),
        ("KCl", 19, 17, 6.291),
    ] {
        let h = a * gxtb_rs::molecule::BOHR_PER_ANGSTROM / 2.0;
        let cell = Lattice::new([[0.0, h, h], [h, 0.0, h], [h, h, 0.0]]).unwrap();
        let reference = Molecule::new(
            vec![
                Atom {
                    atomic_number: z1,
                    position: [0.0; 3],
                },
                Atom {
                    atomic_number: z2,
                    position: [h; 3],
                },
            ],
            0,
        )
        .unwrap()
        .with_cell(cell.clone());
        let mut atoms = reference.atoms().to_vec();
        atoms[0].position[0] += 0.01;
        let trial = Molecule::new(atoms, 0).unwrap().with_cell(cell);
        let mut options = GeneratedScfOptions::default();
        options.scf.energy_tolerance = 1.0e-12;
        options.scf.density_tolerance = 1.0e-10;
        let mut warm = PeriodicScfEvaluator::new(&calculator, &options);
        warm.evaluate(&reference, false).unwrap();
        warm.accept_latest();
        let (energy, gradient, stress) = warm.evaluate(&trial, true).unwrap();
        let warm_cycles = warm.last_scf_cycles;
        let mut cold = PeriodicScfEvaluator::new(&calculator, &options);
        cold.set_warm_start(false);
        let (expected, force, tensor) = cold.evaluate(&trial, true).unwrap();
        let force_error = gradient
            .iter()
            .flatten()
            .zip(force.iter().flatten())
            .fold(0.0f64, |m, (a, b)| m.max((a - b).abs()));
        let stress_error = stress
            .iter()
            .flatten()
            .zip(tensor.iter().flatten())
            .fold(0.0f64, |m, (a, b)| m.max((a - b).abs()));
        eprintln!(
            "{name}: warm/cold SCF cycles={warm_cycles}/{}; energy error={:e}, force error={force_error:e}, stress error={stress_error:e}",
            cold.last_scf_cycles,
            (energy - expected).abs()
        );
        assert!((energy - expected).abs() < 1.0e-8, "{name}");
        assert!(force_error < 1.0e-6 && stress_error < 1.0e-8, "{name}");
        let independent = gxtb_rs::periodic_stress(&calculator, &trial, &options, 1.0e-4).unwrap();
        let reuse_error = stress
            .iter()
            .flatten()
            .zip(independent.iter().flatten())
            .fold(0.0f64, |m, (a, b)| m.max((a - b).abs()));
        assert!(
            reuse_error < 1.0e-8,
            "{name}: reused stress differs from separate SCF: {reuse_error}"
        );
    }
}
