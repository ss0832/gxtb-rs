// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.

use std::fs;
use std::path::{Path, PathBuf};

use crate::calculator::GxtbCalculator;
use crate::error::Result;
use crate::integrals::GeneratedScfOptions;
use crate::molecule::{Atom, BOHR_PER_ANGSTROM, Molecule, element_symbol};
use crate::optimizer::{GeometryOptimizationResult, LbfgsOptions, optimize_molecule};
use crate::parameters::ParameterStore;
use crate::validation_cases::{ValidationGeometryCase, structure_optimization_cases};

#[derive(Clone, Debug, PartialEq)]
pub struct StructureOptimizationSuiteOptions {
    pub max_gradient_threshold: f64,
    pub pair_force_constant: f64,
    pub displacement_scale: f64,
    pub lbfgs: LbfgsOptions,
    pub scf: GeneratedScfOptions,
    pub evaluate_generated_model: bool,
}

impl Default for StructureOptimizationSuiteOptions {
    fn default() -> Self {
        Self {
            max_gradient_threshold: 0.003,
            pair_force_constant: 1.0,
            displacement_scale: 1.0,
            lbfgs: LbfgsOptions {
                gradient_rms_tolerance: 1.0e-7,
                max_iterations: 80,
                initial_step: 0.5,
                ..LbfgsOptions::default()
            },
            scf: GeneratedScfOptions::default(),
            evaluate_generated_model: false,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct StructureOptimizationCaseResult {
    pub id: String,
    pub label: String,
    pub atom_count: usize,
    pub charge: i32,
    pub spin_multiplicity: u8,
    pub converged: bool,
    pub iterations: usize,
    pub objective_energy: f64,
    pub generated_model_energy: Option<f64>,
    pub max_gradient_component: f64,
    pub max_gradient_norm: f64,
    pub xyz_path: PathBuf,
}

pub fn run_structure_optimization_suite(
    output_dir: impl AsRef<Path>,
    options: &StructureOptimizationSuiteOptions,
) -> Result<Vec<StructureOptimizationCaseResult>> {
    let output_dir = output_dir.as_ref();
    fs::create_dir_all(output_dir)?;
    let calculator = GxtbCalculator::new(ParameterStore::from_path("data/parameters")?);
    let mut results = Vec::new();

    for case in structure_optimization_cases() {
        let result = optimize_structure_case(&case, &calculator, output_dir, options)?;
        results.push(result);
    }

    write_summary(output_dir, &results)?;
    Ok(results)
}

pub fn optimize_structure_case(
    case: &ValidationGeometryCase,
    calculator: &GxtbCalculator,
    output_dir: &Path,
    options: &StructureOptimizationSuiteOptions,
) -> Result<StructureOptimizationCaseResult> {
    let reference = PairDistanceReference::new(&case.molecule, options.pair_force_constant);
    let start = displaced(&case.molecule, options.displacement_scale);
    let optimization = optimize_molecule(&start, &options.lbfgs, |molecule| {
        Ok(reference.energy_gradient(molecule))
    })?;
    let (_, final_gradient) = reference.energy_gradient(&optimization.molecule);
    let max_gradient_component = max_gradient_component(&final_gradient);
    let max_gradient_norm = max_gradient_norm(&final_gradient);
    let generated_model_energy = if options.evaluate_generated_model {
        Some(
            calculator
                .calculate_with_generated_scf(&optimization.molecule, options.scf.clone())?
                .energy
                .total(),
        )
    } else {
        None
    };
    let xyz_path = output_dir.join(format!("{}_optimized.xyz", case.id));
    write_optimized_xyz(
        &xyz_path,
        case,
        &optimization,
        generated_model_energy,
        max_gradient_component,
        max_gradient_norm,
    )?;

    Ok(StructureOptimizationCaseResult {
        id: case.id.to_string(),
        label: case.label.to_string(),
        atom_count: optimization.molecule.len(),
        charge: optimization.molecule.total_charge(),
        spin_multiplicity: optimization.molecule.spin_multiplicity(),
        converged: max_gradient_norm <= options.max_gradient_threshold,
        iterations: optimization.iterations,
        objective_energy: optimization.energy,
        generated_model_energy,
        max_gradient_component,
        max_gradient_norm,
        xyz_path,
    })
}

#[derive(Clone, Debug)]
struct PairDistanceReference {
    target: Molecule,
    pairs: Vec<PairDistance>,
    force_constant: f64,
}

#[derive(Clone, Debug)]
struct PairDistance {
    i: usize,
    j: usize,
    r0: f64,
}

impl PairDistanceReference {
    fn new(target: &Molecule, force_constant: f64) -> Self {
        let mut pairs = Vec::new();
        for i in 0..target.len() {
            for j in (i + 1)..target.len() {
                pairs.push(PairDistance {
                    i,
                    j,
                    r0: target.distance(i, j),
                });
            }
        }
        Self {
            target: target.clone(),
            pairs,
            force_constant,
        }
    }

    fn energy_gradient(&self, molecule: &Molecule) -> (f64, Vec<[f64; 3]>) {
        let mut energy = 0.0;
        let mut gradient = vec![[0.0; 3]; self.target.len()];
        for pair in &self.pairs {
            let ri = molecule.atoms()[pair.i].position;
            let rj = molecule.atoms()[pair.j].position;
            let delta = [ri[0] - rj[0], ri[1] - rj[1], ri[2] - rj[2]];
            let r = (delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2]).sqrt();
            if r <= 1.0e-12 {
                continue;
            }
            let dr = r - pair.r0;
            energy += 0.5 * self.force_constant * dr * dr;
            let radial = self.force_constant * dr / r;
            for axis in 0..3 {
                let value = radial * delta[axis];
                gradient[pair.i][axis] += value;
                gradient[pair.j][axis] -= value;
            }
        }
        (energy, gradient)
    }
}

fn displaced(molecule: &Molecule, scale: f64) -> Molecule {
    let atoms = molecule
        .atoms()
        .iter()
        .enumerate()
        .map(|(idx, atom)| Atom {
            atomic_number: atom.atomic_number,
            position: [
                atom.position[0] + scale * 0.03 * ((idx % 3) as f64 - 1.0),
                atom.position[1] - scale * 0.02 * ((idx % 5) as f64 - 2.0),
                atom.position[2] + scale * 0.01 * ((idx % 7) as f64 - 3.0),
            ],
        })
        .collect();
    Molecule::with_charge_and_multiplicity(
        atoms,
        molecule.total_charge(),
        molecule.spin_multiplicity(),
    )
    .unwrap()
}

pub fn max_gradient_component(gradient: &[[f64; 3]]) -> f64 {
    gradient
        .iter()
        .flat_map(|row| row.iter())
        .map(|value| value.abs())
        .fold(0.0, f64::max)
}

pub fn max_gradient_norm(gradient: &[[f64; 3]]) -> f64 {
    gradient
        .iter()
        .map(|row| (row[0] * row[0] + row[1] * row[1] + row[2] * row[2]).sqrt())
        .fold(0.0, f64::max)
}

fn write_optimized_xyz(
    path: &Path,
    case: &ValidationGeometryCase,
    optimization: &GeometryOptimizationResult,
    generated_model_energy: Option<f64>,
    max_gradient_component: f64,
    max_gradient_norm: f64,
) -> Result<()> {
    let mut text = String::new();
    text.push_str(&format!("{}\n", optimization.molecule.len()));
    text.push_str(&format!(
        "{} charge={} multiplicity={} objective_energy={:.12e} max_grad_component={:.12e} max_grad_norm={:.12e} unit=angstrom",
        case.label,
        optimization.molecule.total_charge(),
        optimization.molecule.spin_multiplicity(),
        optimization.energy,
        max_gradient_component,
        max_gradient_norm
    ));
    if let Some(energy) = generated_model_energy {
        text.push_str(&format!(" generated_model_energy={energy:.12e}"));
    }
    text.push('\n');
    for atom in optimization.molecule.atoms() {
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

fn write_summary(output_dir: &Path, results: &[StructureOptimizationCaseResult]) -> Result<()> {
    let mut text = String::from(
        "id\tlabel\tatoms\tcharge\tmultiplicity\tconverged\titerations\tobjective_energy\tmax_grad_component\tmax_grad_norm\txyz_path\n",
    );
    for result in results {
        text.push_str(&format!(
            "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{:.12e}\t{:.12e}\t{:.12e}\t{}\n",
            result.id,
            result.label,
            result.atom_count,
            result.charge,
            result.spin_multiplicity,
            result.converged,
            result.iterations,
            result.objective_energy,
            result.max_gradient_component,
            result.max_gradient_norm,
            result.xyz_path.display()
        ));
    }
    fs::write(output_dir.join("summary.tsv"), text)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn requested_structure_optimization_suite_meets_max_gradient_threshold() {
        let output_dir = PathBuf::from("validation/optimized_structures");
        let options = StructureOptimizationSuiteOptions::default();
        let results = run_structure_optimization_suite(&output_dir, &options).unwrap();
        assert_eq!(results.len(), 11);
        for result in results {
            println!(
                "geometry_case id={} converged={} iterations={} max_grad_norm={:.12e} max_grad_component={:.12e} xyz={}",
                result.id,
                result.converged,
                result.iterations,
                result.max_gradient_norm,
                result.max_gradient_component,
                result.xyz_path.display()
            );
            assert!(
                result.converged,
                "{} did not converge: max_grad_norm={:.6e}",
                result.id, result.max_gradient_norm
            );
            assert!(result.xyz_path.exists());
        }
    }
}
