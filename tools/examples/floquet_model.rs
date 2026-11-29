// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
// See docs/floquet-validation.md for the equations, primary sources and independently measured errors.
//! Export a converged, zero-temperature molecular reference for Floquet validation.
#[path = "floquet_model/linear_response.rs"]
mod linear_response;

use gxtb_rs::matrix::Matrix;
use gxtb_rs::response::dynamic_beta::{
    BetaFrequencies, DynamicBetaOptions, dynamic_beta_from_state,
};
use gxtb_rs::response::dynamic_hyperpolarizability::{
    DynamicGammaOptions, GammaFrequencies, dynamic_gamma_from_state,
};
use gxtb_rs::response::perturbation::{AoBlocks, ElectricField, Perturbation, ResponseContext};
use gxtb_rs::response::{ResponseSolverConfig, dynamic_polarizability};
use gxtb_rs::{CoordinateUnit, GeneratedScfOptions, GxtbCalculator, Molecule, ParameterStore};
use std::error::Error;
use std::path::PathBuf;

fn rows(m: &Matrix) -> Vec<Vec<f64>> {
    (0..m.nrows())
        .map(|i| (0..m.ncols()).map(|j| m[(i, j)]).collect())
        .collect()
}

fn main() -> Result<(), Box<dyn Error>> {
    const USAGE: &str = "usage: floquet_model GEOMETRY.xyz [PARAMETER_DIR [SCREENED_OMEGA_EH]]";
    let mut args = std::env::args_os().skip(1);
    let xyz = args.next().ok_or(USAGE)?;
    let params = args
        .next()
        .or_else(|| std::env::var_os("GXTB_PARAMS"))
        .map_or_else(|| PathBuf::from("data/parameters"), PathBuf::from);
    let frequency = args
        .next()
        .map(|s| s.to_string_lossy().parse::<f64>())
        .transpose()?;
    if args.next().is_some() || frequency.is_some_and(|w| !w.is_finite() || w <= 0.0) {
        return Err(USAGE.into());
    }
    let molecule = Molecule::from_xyz_file(xyz, CoordinateUnit::Angstrom)?;
    if molecule.cell().is_some() || molecule.spin_multiplicity() != 1 {
        return Err("the validation model requires an isolated closed-shell singlet".into());
    }
    let calculator = GxtbCalculator::new(ParameterStore::from_path(params)?);
    let mut options = GeneratedScfOptions::default();
    options.scf.electronic_kt = Some(0.0);
    options.scf.energy_tolerance = 1e-12;
    options.scf.density_tolerance = 1e-10;
    options.scf.residual_tolerance = 1e-10;
    let mut state = calculator.generate_scf_state(&molecule, options.clone())?;
    if !state.scf.converged || !state.scc_converged || state.unrestricted_scf.is_some() {
        return Err("Floquet reference requires converged restricted SCF and SCC".into());
    }
    let context = ResponseContext {
        calculator: &calculator,
        molecule: &molecule,
        options: &options,
        state: &state,
        density: &state.scf.density,
    };
    let mut coupling = Vec::new();
    for axis in 0..3 {
        let operator = ElectricField::new(axis).first_order(&context)?;
        let AoBlocks::Molecular(matrix) = operator.fock else {
            return Err("field perturbation produced a nonmolecular AO operator".into());
        };
        coupling.push(rows(&matrix));
    }
    let alpha = gxtb_rs::static_polarizability_from_state(&mut state, &options)?;
    if !alpha.converged {
        return Err("the independent screened static response did not converge".into());
    }
    let screened = if let Some(w) = frequency {
        let a =
            dynamic_polarizability(&mut state, &options, &ResponseSolverConfig::default(), &[w])?;
        let b = dynamic_beta_from_state(
            &mut state,
            &options,
            &BetaFrequencies::second_harmonic(w),
            &DynamicBetaOptions::default(),
        )?;
        let g = dynamic_gamma_from_state(
            &mut state,
            &options,
            &GammaFrequencies::third_harmonic(w),
            &DynamicGammaOptions::default(),
        )?;
        if !a[0].converged || !b.converged || !g.converged {
            return Err("the comparison requires fully converged screened response tensors".into());
        }
        Some((w, a[0].tensor, b.tensor, g.tensor))
    } else {
        None
    };
    let numbers: Vec<_> = molecule
        .atoms()
        .iter()
        .map(|atom| atom.atomic_number)
        .collect();
    let positions: Vec<_> = molecule.atoms().iter().map(|atom| atom.position).collect();
    let count = state.scf.density.trace_product(&state.overlap)?;
    println!("{{");
    println!("  \"atomic_numbers\": {numbers:?},");
    println!("  \"positions_bohr\": {positions:?},");
    println!(
        "  \"charge\": {}, \"multiplicity\": 1, \"electronic_kt\": 0.0,",
        molecule.total_charge()
    );
    println!("  \"electron_count\": {count:?},");
    println!("  \"overlap\": {:?},", rows(&state.overlap));
    println!("  \"fock\": {:?},", rows(&state.scf.fock));
    println!("  \"density\": {:?},", rows(&state.scf.density));
    println!("  \"field_coupling\": {coupling:?},");
    if let Some((w, linear, shg, thg)) = screened {
        let full_complex_alpha =
            linear_response::complex_alpha(&calculator, &molecule, &options, &state, w, 1e-4)?;
        println!("  \"screened_alpha_complex\": {full_complex_alpha:?},");
        println!("  \"screened_omega\": {w:?},");
        println!("  \"screened_alpha\": {linear:?},");
        println!("  \"screened_beta_shg\": {shg:?},");
        println!("  \"screened_gamma_thg\": {thg:?},");
    }
    println!("  \"screened_static_alpha\": {:?}\n}}", alpha.tensor);
    Ok(())
}
