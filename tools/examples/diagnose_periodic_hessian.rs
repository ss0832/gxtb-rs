// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Measure periodic Hessian assembly before its output is symmetrized.
use gxtb_rs::periodic::Lattice;
use gxtb_rs::{Atom, GeneratedScfOptions, GxtbCalculator, Molecule, ParameterStore};
fn main() -> gxtb_rs::error::Result<()> {
    let calculator = GxtbCalculator::new(ParameterStore::from_path("data/parameters")?);
    let mut options = GeneratedScfOptions::default();
    options.scf.energy_tolerance = 1.0e-13;
    options.scf.density_tolerance = 1.0e-11;
    for (name, first, second, a) in [
        ("LiF", 3, 9, 4.027),
        ("NaF", 11, 9, 4.635),
        ("NaCl", 11, 17, 5.64),
        ("KF", 19, 9, 5.347),
        ("KCl", 19, 17, 6.291),
    ] {
        let h = a * gxtb_rs::molecule::BOHR_PER_ANGSTROM / 2.0;
        let molecule = Molecule::new(
            vec![
                Atom {
                    atomic_number: first,
                    position: [0.0; 3],
                },
                Atom {
                    atomic_number: second,
                    position: [h; 3],
                },
            ],
            0,
        )?
        .with_cell(Lattice::new([[0.0, h, h], [h, 0.0, h], [h, h, 0.0]])?);
        let report = gxtb_rs::hessian::analytic_hessian_report(&calculator, &molecule, &options)?;
        let scale = report
            .cartesian
            .data()
            .iter()
            .fold(0.0f64, |m, x| m.max(x.abs()));
        println!(
            "{name}: raw_asymmetry={:e} scale={scale:e} scaled_machine_epsilon={:e} response_residual={:e} converged={}",
            report.antisymmetry,
            f64::EPSILON * scale,
            report.max_cg_residual,
            report.converged
        );
    }
    Ok(())
}
