// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Diagnostic: full-default-physics analytic forces vs central-FD forces on
//! the COMPACT sheared water cell (the per-sector stress fixture). Companion
//! to tools/stress_bisect.rs — discriminates whether a residual
//! FD-vs-analytic STRESS gap has a force counterpart (non-variational SCF or
//! a shared missing leg) or is strain-specific (a cell-vector-only chain).

use gxtb_rs::molecule::{Atom, Molecule};
use gxtb_rs::periodic::Lattice;
use gxtb_rs::{
    CalculationOptions, GeneratedScfOptions, GxtbCalculator, ParameterStore,
    periodic_numerical_forces,
};

fn main() {
    let parameters = ParameterStore::from_path("data/parameters").expect("parameters");
    let calc_options = CalculationOptions::default();
    let calculator = GxtbCalculator::with_options(parameters, calc_options);
    let molecule = Molecule::new(
        vec![
            Atom {
                atomic_number: 8,
                position: [0.0, 0.0, 0.0],
            },
            Atom {
                atomic_number: 1,
                position: [1.43, 0.0, 1.11],
            },
            Atom {
                atomic_number: 1,
                position: [-1.43, 0.0, 1.11],
            },
        ],
        0,
    )
    .expect("water")
    .with_cell(Lattice::new([[7.0, 0.0, 0.0], [0.3, 7.1, 0.0], [-0.2, 0.25, 6.9]]).expect("cell"));

    let mut fd_options = GeneratedScfOptions::default();
    fd_options.include_derivative_buffers = false;
    let fd = periodic_numerical_forces(&calculator, &molecule, &fd_options, 1.0e-3).expect("fd");

    let mut analytic_options = GeneratedScfOptions::default();
    analytic_options.include_derivative_buffers = true;
    let result = calculator
        .calculate_with_generated_scf(&molecule, analytic_options)
        .expect("analytic");

    let mut max_dev = 0.0_f64;
    for atom in 0..molecule.len() {
        let analytic_force = [
            -result.gradient[atom][0],
            -result.gradient[atom][1],
            -result.gradient[atom][2],
        ];
        println!(
            "atom {atom}: analytic F = [{:+.6e} {:+.6e} {:+.6e}], fd F = [{:+.6e} {:+.6e} {:+.6e}]",
            analytic_force[0],
            analytic_force[1],
            analytic_force[2],
            fd[atom][0],
            fd[atom][1],
            fd[atom][2]
        );
        for axis in 0..3 {
            max_dev = max_dev.max((analytic_force[axis] - fd[atom][axis]).abs());
        }
    }
    println!("max |analytic - fd| force dev = {max_dev:.4e} Eh/bohr");
}
