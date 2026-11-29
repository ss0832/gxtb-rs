// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Numerical-derivative fitting of g-xTB TSV parameters against reference
//! energies/gradients. See `src/param_fit.rs` for the config format.
//!
//! Usage:
//!   param_fit --config fit.cfg [--params data/parameters] [--out fitted.tsv]

use std::path::PathBuf;

use gxtb_rs::parameters::ParameterSource;
use gxtb_rs::{GxtbError, Result, fitted_parameters_tsv, parse_fit_config, run_fit};

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut config_path: Option<PathBuf> = None;
    let mut params_path = None;
    let mut out_path = PathBuf::from("fitted.tsv");
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--config" => {
                i += 1;
                config_path = Some(PathBuf::from(args.get(i).ok_or_else(|| {
                    GxtbError::InvalidInput("--config requires a path".to_string())
                })?));
            }
            "--params" => {
                i += 1;
                params_path = Some(PathBuf::from(args.get(i).ok_or_else(|| {
                    GxtbError::InvalidInput("--params requires a path".to_string())
                })?));
            }
            "--out" => {
                i += 1;
                out_path =
                    PathBuf::from(args.get(i).ok_or_else(|| {
                        GxtbError::InvalidInput("--out requires a path".to_string())
                    })?);
            }
            other => {
                return Err(GxtbError::InvalidInput(format!(
                    "unknown option {other} (usage: param_fit --config fit.cfg [--params DIR] [--out fitted.tsv])"
                )));
            }
        }
        i += 1;
    }
    let Some(config_path) = config_path else {
        return Err(GxtbError::InvalidInput(
            "param_fit --config fit.cfg [--params DIR] [--out fitted.tsv]".to_string(),
        ));
    };

    let parameters = ParameterSource::resolve(params_path.as_deref())?.load()?;
    let config = parse_fit_config(&config_path, &parameters)?;
    println!(
        "param_fit: {} cases, {} parameters, {} iterations, lr {}",
        config.cases.len(),
        config.parameters.len(),
        config.options.max_iterations,
        config.options.learning_rate
    );
    for parameter in &config.parameters {
        println!(
            "  fit {}[{}] = {:.12e}",
            parameter.name,
            parameter.index,
            parameters.float_at(&parameter.name, parameter.index)?
        );
    }

    let (fitted, history) = run_fit(&parameters, &config)?;
    for point in &history {
        if point.gradient_norm.is_nan() {
            println!("iter {:>4}  loss {:.10e}", point.iteration, point.loss);
        } else {
            println!(
                "iter {:>4}  loss {:.10e}  |dL/dp| {:.4e}",
                point.iteration, point.loss, point.gradient_norm
            );
        }
    }
    for parameter in &config.parameters {
        println!(
            "  fitted {}[{}] = {:.12e}",
            parameter.name,
            parameter.index,
            fitted.float_at(&parameter.name, parameter.index)?
        );
    }

    std::fs::write(&out_path, fitted_parameters_tsv(&fitted, &config)?).map_err(|err| {
        GxtbError::InvalidInput(format!("cannot write {}: {err}", out_path.display()))
    })?;
    println!("wrote {}", out_path.display());
    Ok(())
}
