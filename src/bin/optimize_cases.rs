// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.

use std::fs;
use std::path::{Path, PathBuf};

use gxtb_rs::molecule::{BOHR_PER_ANGSTROM, element_symbol};
use gxtb_rs::{
    GeneratedScfOptions, GxtbCalculator, LbfgsOptions, Molecule, ParameterStore, Result,
    max_gradient_component, max_gradient_norm, optimize_molecule, structure_optimization_cases,
};

#[derive(Clone, Debug)]
struct CliOptions {
    output_dir: PathBuf,
    case_ids: Vec<String>,
    lbfgs: LbfgsOptions,
    scf: GeneratedScfOptions,
}

#[derive(Clone, Debug)]
struct CaseResult {
    id: String,
    atom_count: usize,
    iterations: usize,
    converged: bool,
    energy: f64,
    max_gradient_norm: f64,
    max_gradient_component: f64,
    xyz_path: PathBuf,
}

fn main() {
    let options = match parse_args() {
        Ok(options) => options,
        Err(message) => {
            eprintln!("{message}");
            print_usage();
            std::process::exit(2);
        }
    };

    let results = match run_actual_optimizations(&options) {
        Ok(results) => results,
        Err(err) => {
            eprintln!("structure optimization failed: {err}");
            std::process::exit(1);
        }
    };

    println!(
        "{:<24} {:>5} {:>6} {:>10} {:>18} {:>16} {:>16}",
        "case", "atoms", "iter", "ok", "gxtb_energy", "max_grad_norm", "max_grad_comp"
    );
    let mut all_converged = true;
    for result in &results {
        all_converged &= result.converged;
        println!(
            "{:<24} {:>5} {:>6} {:>10} {:>18.10} {:>16.6e} {:>16.6e}",
            result.id,
            result.atom_count,
            result.iterations,
            result.converged,
            result.energy,
            result.max_gradient_norm,
            result.max_gradient_component
        );
    }
    let summary_path = options.output_dir.join("summary.tsv");
    println!("summary={}", summary_path.display());
    if !all_converged {
        std::process::exit(2);
    }
}

fn parse_args() -> std::result::Result<CliOptions, String> {
    let mut output_dir = PathBuf::from("validation/gxtb_optimized_structures");
    let mut case_ids = Vec::new();
    let mut lbfgs = LbfgsOptions {
        max_iterations: 40,
        gradient_rms_tolerance: 1.0e-5,
        initial_step: 0.05,
        ..LbfgsOptions::default()
    };
    let mut scf = GeneratedScfOptions::default();

    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "-h" | "--help" => {
                print_usage();
                std::process::exit(0);
            }
            "-o" | "--output" => {
                output_dir = PathBuf::from(required_value(&mut args, &arg)?);
            }
            "-c" | "--case" => {
                case_ids.push(required_value(&mut args, &arg)?);
            }
            "--max-iter" => {
                lbfgs.max_iterations = parse_value(&mut args, &arg)?;
            }
            "--grad-rms" => {
                lbfgs.gradient_rms_tolerance = parse_value(&mut args, &arg)?;
            }
            "--initial-step" => {
                lbfgs.initial_step = parse_value(&mut args, &arg)?;
            }
            "--max-line-search" => {
                lbfgs.max_line_search = parse_value(&mut args, &arg)?;
            }
            "--scf-max-cycles" => {
                scf.scf.max_cycles = parse_value(&mut args, &arg)?;
            }
            value if value.starts_with('-') => {
                return Err(format!("unknown option: {value}"));
            }
            value => {
                case_ids.push(value.to_string());
            }
        }
    }

    Ok(CliOptions {
        output_dir,
        case_ids,
        lbfgs,
        scf,
    })
}

fn required_value(
    args: &mut impl Iterator<Item = String>,
    option: &str,
) -> std::result::Result<String, String> {
    args.next()
        .ok_or_else(|| format!("{option} requires a value"))
}

fn parse_value<T: std::str::FromStr>(
    args: &mut impl Iterator<Item = String>,
    option: &str,
) -> std::result::Result<T, String> {
    let value = required_value(args, option)?;
    value
        .parse()
        .map_err(|_| format!("{option} has invalid value: {value}"))
}

fn run_actual_optimizations(options: &CliOptions) -> Result<Vec<CaseResult>> {
    fs::create_dir_all(&options.output_dir)?;
    let calculator = GxtbCalculator::new(ParameterStore::from_path("data/parameters")?);
    let cases = selected_cases(&options.case_ids)?;
    let mut results = Vec::new();

    for case in cases {
        let optimization = optimize_molecule(&case.molecule, &options.lbfgs, |molecule| {
            let result = calculator.calculate_with_generated_scf(molecule, options.scf.clone())?;
            Ok((result.energy.total(), result.gradient))
        })?;
        let max_gradient_component = max_gradient_component(&optimization.gradient);
        let max_gradient_norm = max_gradient_norm(&optimization.gradient);
        let xyz_path = options
            .output_dir
            .join(format!("{}_optimized.xyz", case.id));
        write_xyz(
            &xyz_path,
            case.label,
            &optimization.molecule,
            optimization.energy,
            max_gradient_component,
            max_gradient_norm,
        )?;
        results.push(CaseResult {
            id: case.id.to_string(),
            atom_count: optimization.molecule.len(),
            iterations: optimization.iterations,
            converged: optimization.converged,
            energy: optimization.energy,
            max_gradient_norm,
            max_gradient_component,
            xyz_path,
        });
    }

    write_summary(&options.output_dir, &results)?;
    Ok(results)
}

fn selected_cases(case_ids: &[String]) -> Result<Vec<gxtb_rs::ValidationGeometryCase>> {
    let mut cases = structure_optimization_cases();
    if case_ids.is_empty() {
        return Ok(cases);
    }
    let mut selected = Vec::new();
    for id in case_ids {
        let index = cases
            .iter()
            .position(|case| case.id == id)
            .ok_or_else(|| gxtb_rs::GxtbError::InvalidInput(format!("unknown case id: {id}")))?;
        selected.push(cases.remove(index));
    }
    Ok(selected)
}

fn write_xyz(
    path: &Path,
    label: &str,
    molecule: &Molecule,
    energy: f64,
    max_gradient_component: f64,
    max_gradient_norm: f64,
) -> Result<()> {
    let mut text = String::new();
    text.push_str(&format!("{}\n", molecule.len()));
    text.push_str(&format!(
        "{label} gxtb_energy={energy:.12e} max_grad_component={max_gradient_component:.12e} max_grad_norm={max_gradient_norm:.12e} unit=angstrom\n"
    ));
    for atom in molecule.atoms() {
        let symbol = element_symbol(atom.atomic_number).unwrap_or("X");
        text.push_str(&format!(
            "{symbol:<2} {:>16.10} {:>16.10} {:>16.10}\n",
            atom.position[0] / BOHR_PER_ANGSTROM,
            atom.position[1] / BOHR_PER_ANGSTROM,
            atom.position[2] / BOHR_PER_ANGSTROM
        ));
    }
    fs::write(path, text)?;
    Ok(())
}

fn write_summary(output_dir: &Path, results: &[CaseResult]) -> Result<()> {
    let mut text = String::from(
        "id\tatoms\tconverged\titerations\tgxtb_energy\tmax_grad_component\tmax_grad_norm\txyz_path\n",
    );
    for result in results {
        text.push_str(&format!(
            "{}\t{}\t{}\t{}\t{:.12e}\t{:.12e}\t{:.12e}\t{}\n",
            result.id,
            result.atom_count,
            result.converged,
            result.iterations,
            result.energy,
            result.max_gradient_component,
            result.max_gradient_norm,
            result.xyz_path.display()
        ));
    }
    fs::write(output_dir.join("summary.tsv"), text)?;
    Ok(())
}

fn print_usage() {
    eprintln!(
        "Usage: optimize_cases [--output DIR] [--case ID ...] [--max-iter N] [--grad-rms TOL] [--initial-step STEP] [--max-line-search N] [--scf-max-cycles N]\n\
         Case IDs may also be supplied positionally. With no case IDs, all validation cases are optimized with the generated g-xTB energy/gradient."
    );
}
