// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Bounded variable-cell calculations on five actual ionic substances.
//! These test displacement, descent and physical convergence reporting; they
//! do not presume that a Gamma-only surface reproduces experimental equilibrium.
use gxtb_rs::{
    Atom, GeneratedScfOptions, GxtbCalculator, LbfgsOptions, Molecule, ParameterStore,
    PeriodicOptimizationOptions, optimize_periodic_variable_cell, periodic_stress,
};

#[test]
fn five_ionic_cells_move_and_report_force_and_stress_after_bounded_relaxation() {
    let calculator = GxtbCalculator::new(ParameterStore::from_path("data/parameters").unwrap());
    for (name, a, b, angstrom) in [
        ("LiF", 3, 9, 4.027),
        ("NaF", 11, 9, 4.635),
        ("NaCl", 11, 17, 5.640),
        ("KF", 19, 9, 5.347),
        ("KCl", 19, 17, 6.291),
    ] {
        let h = angstrom / 0.529177210903 / 2.0;
        let cell =
            gxtb_rs::periodic::Lattice::new([[0.0, h, h], [h, 0.0, h], [h, h, 0.0]]).unwrap();
        let molecule = Molecule::new(
            vec![
                Atom {
                    atomic_number: a,
                    position: [0.0; 3],
                },
                Atom {
                    atomic_number: b,
                    position: [h; 3],
                },
            ],
            0,
        )
        .unwrap()
        .with_cell(cell);
        let volume = molecule.cell().unwrap().volume();
        let options = PeriodicOptimizationOptions {
            lbfgs: LbfgsOptions {
                max_iterations: 4,
                max_step_norm: Some(0.2),
                ..Default::default()
            },
            ..Default::default()
        };
        let mut scf = GeneratedScfOptions::default();
        scf.scf.energy_tolerance = 1.0e-11;
        let mut stress_scf = scf.clone();
        stress_scf.include_derivative_buffers = false;
        let result = optimize_periodic_variable_cell(&molecule, &options, |trial| {
            let point = calculator.calculate_with_generated_scf(trial, scf.clone())?;
            let stress = periodic_stress(&calculator, trial, &stress_scf, 1.0e-4)?;
            Ok((point.energy.total(), point.gradient, stress))
        })
        .unwrap();
        let final_volume = result.molecule.cell().unwrap().volume();
        println!(
            "[five-cell relaxation] {name}: V {volume:.8} -> {final_volume:.8} bohr^3; E {} -> {} Eh; fmax {:e}; smax {:e}; converged {}",
            result.history[0].energy,
            result.energy,
            result.max_force,
            result.max_stress,
            result.converged
        );
        assert!(
            (final_volume - volume).abs() > 1.0e-4,
            "{name}: cell did not move"
        );
        assert!(
            result.energy < result.history[0].energy,
            "{name}: no energy decrease"
        );
        assert!(
            result
                .history
                .windows(2)
                .all(|pair| pair[1].energy <= pair[0].energy + 1.0e-10)
        );
        assert!(result.max_force.is_finite() && result.max_stress.is_finite());
        assert_eq!(
            result.converged,
            result.max_force <= options.max_force && result.max_stress <= options.max_stress
        );
        // Independently reevaluate the final stress to test cache ownership.
        let final_stress =
            periodic_stress(&calculator, &result.molecule, &stress_scf, 1.0e-4).unwrap();
        let discrepancy = final_stress
            .iter()
            .flatten()
            .zip(result.stress.iter().flatten())
            .fold(0.0_f64, |err, (x, y)| err.max((x - y).abs()));
        assert!(
            discrepancy < 1.0e-9,
            "{name}: stale final stress {discrepancy}"
        );
    }
}
