// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Single-process probe for comparable end-to-end measurements.

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;
use std::time::Instant;

use gxtb_rs::error::{GxtbError, Result};
use gxtb_rs::hessian::analytic_hessian_report;
use gxtb_rs::molecule::{Atom, Molecule};
use gxtb_rs::periodic::{Lattice, supercell};
use gxtb_rs::phonon::{cubic, quartic};
use gxtb_rs::response::{cubic_force, quartic_force};
use gxtb_rs::{GeneratedScfOptions, GxtbCalculator, ParameterStore};

fn fixture(name: &str, size: usize, periodic: bool) -> Result<Molecule> {
    let template: &[(u8, [f64; 3])] = match name {
        "h2" => &[(1, [0.13, -0.21, 0.05]), (1, [0.31, 0.19, 1.44])],
        "water" => &[
            (8, [0.0, 0.0, 0.0]),
            (1, [1.43, 1.1, 0.1]),
            (1, [-1.43, 1.1, 0.0]),
        ],
        _ => return Err(GxtbError::InvalidInput(format!("unknown fixture {name}"))),
    };
    let atoms = (0..size)
        .flat_map(|group| {
            template.iter().map(move |&(atomic_number, mut position)| {
                position[0] += 6.5 * (group % 4) as f64;
                position[1] += 6.5 * (group / 4) as f64;
                Atom {
                    atomic_number,
                    position,
                }
            })
        })
        .collect();
    let molecule = Molecule::new(atoms, 0)?;
    if periodic {
        return Ok(molecule.with_cell(Lattice::new([
            [10.0 + 6.5 * size.saturating_sub(1).min(3) as f64, 0.0, 0.0],
            [1.2, 11.0 + 6.5 * (size.saturating_sub(1) / 4) as f64, 0.0],
            [0.7, 0.5, 12.0],
        ])?));
    }
    Ok(molecule)
}

fn record_numbers(path: &Path, values: impl IntoIterator<Item = f64>) -> Result<usize> {
    let mut file = BufWriter::new(File::create(path)?);
    let mut entries = 0;
    for value in values {
        file.write_all(&value.to_le_bytes())?;
        entries += 1;
    }
    file.flush()?;
    Ok(entries)
}

fn main() -> Result<()> {
    let arguments: Vec<_> = std::env::args().skip(1).collect();
    let [
        stage,
        name,
        groups,
        boundary,
        replicas,
        parameter_dir,
        output,
    ] = arguments.as_slice()
    else {
        return Err(GxtbError::InvalidInput(
            "expected STAGE FIXTURE GROUPS BOUNDARY REPLICAS PARAMETER_DIR OUTPUT_PREFIX".into(),
        ));
    };
    let positive_count = |value: &str| {
        value
            .parse::<usize>()
            .ok()
            .filter(|&n| n > 0)
            .ok_or_else(|| {
                GxtbError::InvalidInput(format!("expected a positive integer, got {value}"))
            })
    };
    let groups = positive_count(groups)?;
    let replicas = positive_count(replicas)?;
    let (periodic, non_gamma) = match boundary.as_str() {
        "molecule" if replicas == 1 => (false, false),
        "gamma" => (true, false),
        "k" if replicas > 1 => (true, true),
        _ => {
            return Err(GxtbError::InvalidInput(format!(
                "invalid boundary {boundary}"
            )));
        }
    };
    let started = Instant::now();
    let primitive = fixture(name, groups, periodic)?;
    let replication = [replicas, 1, 1];
    let molecule = if periodic && replicas > 1 && !matches!(stage.as_str(), "fc3" | "fc4") {
        supercell(&primitive, replication)?
    } else {
        primitive.clone()
    };
    let calculator = GxtbCalculator::new(ParameterStore::from_path(parameter_dir)?);
    let build_seconds = started.elapsed().as_secs_f64();
    let values = format!("{output}.f64");
    let text_output = format!("{output}.txt");
    let values = Path::new(&values);
    let mut scf = GeneratedScfOptions {
        include_derivative_buffers: stage != "energy",
        // Match the default molecular gradient route while retaining its SCF report.
        derivative_streaming: stage == "gradient" && !periodic,
        kpoint_grid: non_gamma.then_some(replication),
        ..Default::default()
    };
    scf.scf.energy_tolerance = 1e-11;
    scf.scf.density_tolerance = 1e-9;
    scf.scf.residual_tolerance = 1e-9;
    let start = Instant::now();
    let mut export_seconds = 0.0;
    let mut cycles = None;
    let converged;
    let compute_seconds;
    let entries;
    let mut residuals = [0.0; 2];
    let provenance;

    macro_rules! export_force_constants {
        ($tensor:expr, $values:expr) => {{
            compute_seconds = start.elapsed().as_secs_f64();
            {
                let writing = Instant::now();
                #[cfg(direct_tensor_writer)]
                {
                    let mut file = BufWriter::new(File::create(&text_output)?);
                    $tensor.write_text(&mut file, 1e-10)?;
                    file.flush()?;
                }
                #[cfg(not(direct_tensor_writer))]
                std::fs::write(&text_output, $tensor.export_text(1e-10)?)?;
                export_seconds = writing.elapsed().as_secs_f64();
            }
            entries = record_numbers(values, $values)?;
        }};
    }

    match stage.as_str() {
        "energy" | "gradient" => {
            let (result, generated) = calculator.calculate_with_generated_state(&molecule, scf)?;
            compute_seconds = start.elapsed().as_secs_f64();
            converged = generated.scf.converged;
            cycles = Some(generated.scf.cycles);
            if let Some(last) = generated.scf.history.last() {
                residuals = [last.density_rms, last.residual_rms];
            }
            provenance = match (stage.as_str(), periodic) {
                ("energy", _) => "energy_from_generated_state",
                ("gradient", false) => "streamed_gradient",
                _ => "materialized_gradient",
            }
            .into();
            let gradient = result.gradient.iter().flatten().copied();
            let gradient = gradient.take(if stage == "gradient" {
                3 * molecule.len()
            } else {
                0
            });
            entries = record_numbers(
                values,
                std::iter::once(result.energy.total()).chain(gradient),
            )?;
        }
        "hessian" => {
            let result = analytic_hessian_report(&calculator, &molecule, &scf)?;
            compute_seconds = start.elapsed().as_secs_f64();
            converged = result.converged;
            residuals = [result.antisymmetry, result.max_cg_residual];
            provenance = format!("{:?}", result.provenance);
            entries = record_numbers(values, result.cartesian.data().iter().copied())?;
        }
        "fc3" if periodic => {
            let settings = cubic_force::AnalyticCubicOptions {
                permutation_samples: 3,
                ..Default::default()
            };
            let tensor = cubic::periodic_cubic_force_constants_analytic(
                &calculator,
                &primitive,
                replication,
                &scf,
                &settings,
            )?;
            converged = tensor.converged;
            residuals = [tensor.permutation_residual, tensor.acoustic_residual];
            provenance = format!("{:?}", tensor.provenance);
            export_force_constants!(
                tensor,
                tensor
                    .constants
                    .iter()
                    .flat_map(|m| m.data().iter().copied())
            );
        }
        "fc3" => {
            let settings = cubic_force::AnalyticCubicOptions {
                permutation_samples: 3,
                ..Default::default()
            };
            let tensor = cubic_force::analytic_cubic_force_constants(
                &calculator,
                &molecule,
                &scf,
                &settings,
            )?;
            converged = tensor.converged;
            residuals = [tensor.permutation_asymmetry, tensor.translation_residual];
            provenance = format!("{:?}", tensor.provenance);
            export_force_constants!(tensor, tensor.cartesian.iter().flatten().flatten().copied());
        }
        "fc4" if periodic => {
            let tensor = quartic::periodic_quartic_force_constants_analytic(
                &calculator,
                &primitive,
                replication,
                &scf,
                &Default::default(),
                3,
            )?;
            converged = tensor.converged;
            residuals = [tensor.permutation_residual, tensor.acoustic_residual];
            provenance = format!("{:?}", tensor.provenance);
            export_force_constants!(
                tensor,
                tensor
                    .constants
                    .iter()
                    .flatten()
                    .flat_map(|m| m.data().iter().copied())
            );
        }
        "fc4" => {
            let report = quartic_force::analytic_quartic_force_constants_tensor_report(
                &calculator,
                &molecule,
                &scf,
                &Default::default(),
                3,
            )?;
            let tensor = report.tensor;
            converged = tensor.converged;
            residuals = [tensor.permutation_asymmetry, tensor.translation_residual];
            provenance = format!("{:?}", tensor.provenance);
            export_force_constants!(tensor, tensor.values.iter().copied());
        }
        _ => return Err(GxtbError::InvalidInput(format!("unknown stage {stage}"))),
    }
    let cycles = cycles.map(|count| count.to_string()).unwrap_or_default();
    println!(
        "sample\t{stage}\t{name}\t{groups}\t{boundary}\t{replicas}\t{build_seconds:.9e}\t{compute_seconds:.9e}\t{export_seconds:.9e}\t{entries}\t{converged}\t{cycles}\t{:.9e}\t{:.9e}\t{provenance}",
        residuals[0], residuals[1],
    );
    for sample in gxtb_rs::profiler::profile_snapshot() {
        println!(
            "scope\t{}\t{}\t{:.9e}",
            sample.label,
            sample.calls,
            sample.total.as_secs_f64()
        );
    }
    Ok(())
}
