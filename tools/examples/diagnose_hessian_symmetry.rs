// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Inspect raw relaxed Hessian asymmetry versus response-solver tolerance,
//! and inspect the unsymmetrized per-term frozen contributions.
use gxtb_rs::{CoordinateUnit, GeneratedScfOptions, GxtbCalculator, Molecule, ParameterStore};
fn main() -> gxtb_rs::error::Result<()> {
    let calculator = GxtbCalculator::new(ParameterStore::from_path("data/parameters")?);
    for (name, xyz) in [
        ("H2O", "3\n\nO 0 0 0\nH .7586 0 .5043\nH -.7586 0 .5043\n"),
        (
            "CH4",
            "5\n\nC 0 0 0\nH .6291 .6291 .6291\nH -.6291 -.6291 .6291\nH -.6291 .6291 -.6291\nH .6291 -.6291 -.6291\n",
        ),
        ("N2", "2\n\nN 0 0 0\nN 0 0 1.0977\n"),
        ("CO", "2\n\nC 0 0 0\nO 0 0 1.128\n"),
        ("HF", "2\n\nH 0 0 0\nF 0 0 .917\n"),
    ] {
        let molecule = Molecule::from_xyz_str(xyz, CoordinateUnit::Angstrom)?;
        let mut options = GeneratedScfOptions::default();
        options.scf.energy_tolerance = 1.0e-14;
        options.scf.density_tolerance = 1.0e-13;
        options.scf.residual_tolerance = 1.0e-13;
        for tolerance in [1.0e-10, 1.0e-14] {
            let solver = gxtb_rs::response::ResponseSolverConfig {
                tolerance,
                ..Default::default()
            };
            let result = gxtb_rs::hessian::analytic_hessian_report_with_solver(
                &calculator,
                &molecule,
                &options,
                &solver,
            )?;
            let scale = result
                .cartesian
                .data()
                .iter()
                .fold(0.0f64, |m, x| m.max(x.abs()));
            println!(
                "{name}: solver={tolerance:e}; raw_asymmetry={:e}; scale={scale:e}; scaled_machine_epsilon={:e}; converged={}; residual={:e}",
                result.antisymmetry,
                f64::EPSILON * scale,
                result.converged,
                result.max_cg_residual
            );
        }
        let state = calculator.generate_scf_state(&molecule, options.clone())?;
        let frozen = gxtb_rs::hessian::frozen_total::frozen_density_hessian(
            &calculator,
            &molecule,
            &options,
            &state.electronic_state,
            1.0e-4,
        )?;
        for (term, h) in &frozen.term_matrices {
            let mut asym = 0.0f64;
            let mut scale = 0.0f64;
            for a in 0..h.nrows() {
                for b in 0..h.ncols() {
                    asym = asym.max((h[(a, b)] - h[(b, a)]).abs());
                    scale = scale.max(h[(a, b)].abs());
                }
            }
            println!("{name}: frozen term={term}; raw_asymmetry={asym:e}; scale={scale:e}");
        }
    }
    Ok(())
}
