// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Numerical-derivative fitting of g-xTB TSV parameters.
//!
//! Every parameter of the model lives in the TSV-backed [`ParameterStore`], so
//! any float entry can be tuned: this module evaluates a weighted
//! least-squares loss over a dataset (reference energies and, optionally,
//! reference gradients), differentiates it with CENTRAL FINITE DIFFERENCES
//! with respect to a chosen set of `(array, index)` parameter entries, and
//! optimizes them with Adam. The finite-difference evaluations across
//! parameters run in parallel (each one is an independent SCF dataset sweep).
//!
//! Interfaces:
//! - CLI: `param-fit --config fit.cfg --params data/parameters --out fitted.tsv`
//! - one-off overrides: `gxtb-rs --set-param name[index]=value ...`
//! - the fitted TSV uses the standard `name\tkind\tindex0\tvalue` layout, so it
//!   can be applied by placing it in a parameter directory as a later-sorted
//!   file (e.g. `zz_fitted.tsv`; later files override earlier entries).

use std::path::{Path, PathBuf};

use crate::calculator::GxtbCalculator;
use crate::error::{GxtbError, Result};
use crate::integrals::GeneratedScfOptions;
use crate::molecule::{CoordinateUnit, Molecule};
use crate::parameters::ParameterStore;

/// One dataset entry: a structure plus its reference data.
#[derive(Clone, Debug)]
pub struct FitCase {
    pub xyz: PathBuf,
    pub charge: i32,
    pub unpaired_electrons: u8,
    pub reference_energy: f64,
    pub energy_weight: f64,
    /// Optional reference gradient (Eh/bohr), one `[x, y, z]` row per atom.
    pub reference_gradient: Option<Vec<[f64; 3]>>,
    pub gradient_weight: f64,
}

/// One fitted parameter entry.
#[derive(Clone, Debug)]
pub struct FitParameter {
    pub name: String,
    pub index: usize,
    /// Central finite-difference step; 0 selects the automatic step
    /// `max(1e-4 * |value|, 1e-6)`.
    pub step: f64,
}

#[derive(Clone, Debug)]
pub struct FitOptions {
    pub max_iterations: usize,
    pub learning_rate: f64,
    /// Stop when the relative loss improvement falls below this value.
    pub loss_tolerance: f64,
}

impl Default for FitOptions {
    fn default() -> Self {
        Self {
            max_iterations: 20,
            learning_rate: 0.01,
            loss_tolerance: 1.0e-10,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct FitConfig {
    pub cases: Vec<FitCase>,
    pub parameters: Vec<FitParameter>,
    pub options: FitOptions,
}

/// Parse a `name[index]=value` (or `name=value`, index 0) override string.
pub fn parse_param_override(text: &str) -> Result<(String, usize, f64)> {
    let (target, value) = text.split_once('=').ok_or_else(|| {
        GxtbError::InvalidInput(format!(
            "parameter override '{text}' needs name[index]=value"
        ))
    })?;
    let value: f64 = value
        .trim()
        .parse()
        .map_err(|_| GxtbError::InvalidInput(format!("invalid override value in '{text}'")))?;
    let target = target.trim();
    if let Some((name, rest)) = target.split_once('[') {
        let index_text = rest
            .strip_suffix(']')
            .ok_or_else(|| GxtbError::InvalidInput(format!("unterminated index in '{text}'")))?;
        let index: usize = index_text
            .trim()
            .parse()
            .map_err(|_| GxtbError::InvalidInput(format!("invalid index in '{text}'")))?;
        Ok((name.to_string(), index, value))
    } else {
        Ok((target.to_string(), 0, value))
    }
}

fn parse_setting<T: std::str::FromStr>(
    key: &str,
    raw: Option<&str>,
    default: T,
    line: usize,
) -> Result<T> {
    match raw {
        Some(text) => text
            .parse()
            .map_err(|_| GxtbError::InvalidInput(format!("line {line}: invalid {key}='{text}'"))),
        None => Ok(default),
    }
}

fn validate_case(case: &FitCase) -> Result<()> {
    if !case.energy_weight.is_finite()
        || case.energy_weight < 0.0
        || !case.gradient_weight.is_finite()
        || case.gradient_weight < 0.0
        || !case.reference_energy.is_finite()
        || case
            .reference_gradient
            .iter()
            .flatten()
            .flatten()
            .any(|v| !v.is_finite())
    {
        return Err(GxtbError::InvalidInput(format!(
            "{}: fitting requires finite reference data and nonnegative finite weights",
            case.xyz.display()
        )));
    }
    if case.unpaired_electrons == u8::MAX {
        return Err(GxtbError::InvalidInput(
            "fit multiplicity exceeds the supported range".into(),
        ));
    }
    Ok(())
}

fn validate_fit(config: &FitConfig, store: &ParameterStore) -> Result<()> {
    let mut selected = std::collections::BTreeSet::new();
    for case in &config.cases {
        validate_case(case)?;
    }
    for parameter in &config.parameters {
        let name = store.resolve_name(&parameter.name)?;
        store.float_at(name, parameter.index)?;
        if !selected.insert((name, parameter.index)) {
            return Err(GxtbError::InvalidInput(format!(
                "duplicate fit parameter {name}[{}]",
                parameter.index
            )));
        }
        if !parameter.step.is_finite() || parameter.step < 0.0 {
            return Err(GxtbError::InvalidInput(format!(
                "invalid difference step for {name}[{}]",
                parameter.index
            )));
        }
    }
    Ok(())
}

/// Parse the fit configuration file. Lines are whitespace-separated with
/// `key=value` tokens:
///
/// ```text
/// # dataset (reference energy in Eh; gradient file optional, Eh/bohr)
/// case data/water.xyz ref_energy=-76.43250 charge=0 uhf=0 weight=1.0
/// case data/no2.xyz   ref_energy=-...      uhf=1 ref_gradient=refs/no2.grad grad_weight=0.1
/// # parameters (index=N, or all=true for every entry of the array)
/// param pa_increment index=5 step=1e-4
/// param d4srev_s8 index=0
/// # optimizer
/// option max_iterations=25 learning_rate=0.02
/// ```
pub fn parse_fit_config(path: &Path, store: &ParameterStore) -> Result<FitConfig> {
    let text = std::fs::read_to_string(path)
        .map_err(|err| GxtbError::InvalidInput(format!("cannot read {}: {err}", path.display())))?;
    let base = path.parent().unwrap_or_else(|| Path::new("."));
    let mut config = FitConfig::default();
    for (line_index, raw_line) in text.lines().enumerate() {
        let line_no = line_index + 1;
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut tokens = line.split_whitespace();
        let keyword = tokens.next().unwrap_or_default();
        let mut positional = Vec::new();
        let mut pairs = Vec::new();
        for token in tokens {
            match token.split_once('=') {
                Some((key, value)) => pairs.push((key.to_string(), value.to_string())),
                None => positional.push(token.to_string()),
            }
        }
        let get = |key: &str| -> Option<&str> {
            pairs
                .iter()
                .find(|(name, _)| name == key)
                .map(|(_, value)| value.as_str())
        };
        let parse_f64 = |key: &str, default: f64| -> Result<f64> {
            match get(key) {
                Some(value) => value.parse().map_err(|_| {
                    GxtbError::InvalidInput(format!(
                        "line {line_no}: invalid float for {key}='{value}'"
                    ))
                }),
                None => Ok(default),
            }
        };
        match keyword {
            "case" => {
                let xyz = positional
                    .first()
                    .cloned()
                    .or_else(|| get("xyz").map(str::to_string));
                let Some(xyz) = xyz else {
                    return Err(GxtbError::InvalidInput(format!(
                        "line {line_no}: case needs an xyz path"
                    )));
                };
                let Some(reference_energy) = get("ref_energy") else {
                    return Err(GxtbError::InvalidInput(format!(
                        "line {line_no}: case needs ref_energy=<Eh>"
                    )));
                };
                let reference_energy: f64 = reference_energy.parse().map_err(|_| {
                    GxtbError::InvalidInput(format!("line {line_no}: invalid ref_energy"))
                })?;
                let reference_gradient = match get("ref_gradient") {
                    Some(grad_path) => Some(read_reference_gradient(&base.join(grad_path))?),
                    None => None,
                };
                config.cases.push(FitCase {
                    xyz: base.join(xyz),
                    charge: parse_setting("charge", get("charge"), 0_i32, line_no)?,
                    unpaired_electrons: parse_setting("uhf", get("uhf"), 0_u8, line_no)?,
                    reference_energy,
                    energy_weight: parse_f64("weight", 1.0)?,
                    reference_gradient,
                    gradient_weight: parse_f64("grad_weight", 1.0)?,
                });
            }
            "param" => {
                let Some(name) = positional.first() else {
                    return Err(GxtbError::InvalidInput(format!(
                        "line {line_no}: param needs an array name"
                    )));
                };
                let step = parse_f64("step", 0.0)?;
                if parse_setting("all", get("all"), false, line_no)? {
                    if get("index").is_some() {
                        return Err(GxtbError::InvalidInput(format!(
                            "line {line_no}: index conflicts with all=true"
                        )));
                    }
                    let count = store.float_array(name)?.len();
                    for index in 0..count {
                        config.parameters.push(FitParameter {
                            name: name.clone(),
                            index,
                            step,
                        });
                    }
                } else {
                    let index = parse_setting("index", get("index"), 0_usize, line_no)?;
                    // Validate the entry exists (and is a float) up front.
                    store.float_at(name, index)?;
                    config.parameters.push(FitParameter {
                        name: name.clone(),
                        index,
                        step,
                    });
                }
            }
            "option" => {
                config.options.max_iterations = parse_setting(
                    "max_iterations",
                    get("max_iterations"),
                    config.options.max_iterations,
                    line_no,
                )?;
                config.options.learning_rate =
                    parse_f64("learning_rate", config.options.learning_rate)?;
                config.options.loss_tolerance =
                    parse_f64("loss_tolerance", config.options.loss_tolerance)?;
            }
            other => {
                return Err(GxtbError::InvalidInput(format!(
                    "line {line_no}: unknown keyword '{other}'"
                )));
            }
        }
    }
    if config.cases.is_empty() {
        return Err(GxtbError::InvalidInput(
            "fit config has no cases".to_string(),
        ));
    }
    if config.parameters.is_empty() {
        return Err(GxtbError::InvalidInput(
            "fit config has no parameters".to_string(),
        ));
    }
    validate_fit(&config, store)?;
    Ok(config)
}

/// Reference gradient file: one `x y z` (or `index x y z`) row per atom, Eh/bohr.
fn read_reference_gradient(path: &Path) -> Result<Vec<[f64; 3]>> {
    let text = std::fs::read_to_string(path)
        .map_err(|err| GxtbError::InvalidInput(format!("cannot read {}: {err}", path.display())))?;
    let mut rows = Vec::new();
    let mut indexed = None;
    for (line_no, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let fields: Vec<_> = line.split_whitespace().collect();
        let error = || {
            GxtbError::InvalidInput(format!(
                "{} line {}: expected three finite gradient components, optionally preceded by the consecutive 1-based atom index",
                path.display(),
                line_no + 1
            ))
        };
        let has_index = fields.len() == 4;
        if indexed
            .replace(has_index)
            .is_some_and(|prior| prior != has_index)
        {
            return Err(error());
        }
        let components = match fields.as_slice() {
            [x, y, z] => [x, y, z],
            [id, x, y, z] if id.parse::<usize>().ok() == Some(rows.len() + 1) => [x, y, z],
            _ => return Err(error()),
        };
        let mut row = [0.0; 3];
        for (dst, field) in row.iter_mut().zip(components) {
            *dst = field
                .parse::<f64>()
                .ok()
                .filter(|x| x.is_finite())
                .ok_or_else(error)?;
        }
        rows.push(row);
    }
    Ok(rows)
}

/// Weighted least-squares loss of the store over the dataset.
pub fn evaluate_loss(parameters: &ParameterStore, cases: &[FitCase]) -> Result<f64> {
    let mut loss = 0.0;
    let calculator = GxtbCalculator::new(parameters.clone());
    for case in cases {
        validate_case(case)?;
        let molecule = load_case_molecule(case)?;
        let mut options = GeneratedScfOptions::default();
        options.include_derivative_buffers = case.reference_gradient.is_some();
        let result = calculator.calculate_with_generated_scf(&molecule, options)?;
        let energy_error = result.energy.total() - case.reference_energy;
        loss += case.energy_weight * energy_error * energy_error;
        if let Some(reference) = &case.reference_gradient {
            if reference.len() != result.gradient.len() {
                return Err(GxtbError::InvalidInput(format!(
                    "reference gradient for {} has {} atoms, molecule has {}",
                    case.xyz.display(),
                    reference.len(),
                    result.gradient.len()
                )));
            }
            for (have, want) in result.gradient.iter().zip(reference.iter()) {
                for axis in 0..3 {
                    let delta = have[axis] - want[axis];
                    loss += case.gradient_weight * delta * delta;
                }
            }
        }
    }
    Ok(loss)
}

fn load_case_molecule(case: &FitCase) -> Result<Molecule> {
    let molecule = Molecule::from_xyz_file(&case.xyz, CoordinateUnit::Angstrom)?;
    let mut configured = Molecule::with_charge_and_multiplicity(
        molecule.atoms().to_vec(),
        case.charge,
        case.unpaired_electrons.checked_add(1).ok_or_else(|| {
            GxtbError::InvalidInput("fit multiplicity exceeds the supported range".into())
        })?,
    )?;
    configured.set_cell(molecule.cell().cloned());
    Ok(configured)
}

fn fd_step(parameter: &FitParameter, value: f64) -> f64 {
    if parameter.step > 0.0 {
        parameter.step
    } else {
        (1.0e-4 * value.abs()).max(1.0e-6)
    }
}

/// Central-difference loss gradient over the fitted parameters. Every +-h
/// evaluation is an independent dataset sweep, so they run in parallel.
pub fn finite_difference_gradient(
    parameters: &ParameterStore,
    config: &FitConfig,
) -> Result<Vec<f64>> {
    use rayon::prelude::*;
    config
        .parameters
        .par_iter()
        .map(|parameter| -> Result<f64> {
            let value = parameters.float_at(&parameter.name, parameter.index)?;
            let step = fd_step(parameter, value);
            let mut plus = parameters.clone();
            plus.set_float_at(&parameter.name, parameter.index, value + step)?;
            let mut minus = parameters.clone();
            minus.set_float_at(&parameter.name, parameter.index, value - step)?;
            let loss_plus = evaluate_loss(&plus, &config.cases)?;
            let loss_minus = evaluate_loss(&minus, &config.cases)?;
            Ok((loss_plus - loss_minus) / (2.0 * step))
        })
        .collect()
}

/// One optimization trajectory point.
#[derive(Clone, Debug)]
pub struct FitIteration {
    pub iteration: usize,
    pub loss: f64,
    pub gradient_norm: f64,
}

/// Adam optimization of the selected parameters. Returns the fitted store and
/// the loss trajectory (initial loss first).
pub fn run_fit(
    parameters: &ParameterStore,
    config: &FitConfig,
) -> Result<(ParameterStore, Vec<FitIteration>)> {
    validate_fit(config, parameters)?;
    let mut store = parameters.clone();
    let n = config.parameters.len();
    let mut first_moment = vec![0.0; n];
    let mut second_moment = vec![0.0; n];
    let beta1 = 0.9;
    let beta2 = 0.999;
    let epsilon = 1.0e-8;

    let mut history = Vec::new();
    let mut loss = evaluate_loss(&store, &config.cases)?;
    let mut gradient = finite_difference_gradient(&store, config)?;
    history.push(FitIteration {
        iteration: 0,
        loss,
        gradient_norm: gradient.iter().map(|g| g * g).sum::<f64>().sqrt(),
    });

    for iteration in 1..=config.options.max_iterations {
        for (slot, parameter) in config.parameters.iter().enumerate() {
            first_moment[slot] = beta1 * first_moment[slot] + (1.0 - beta1) * gradient[slot];
            second_moment[slot] =
                beta2 * second_moment[slot] + (1.0 - beta2) * gradient[slot] * gradient[slot];
            let m_hat = first_moment[slot] / (1.0 - beta1.powi(iteration as i32));
            let v_hat = second_moment[slot] / (1.0 - beta2.powi(iteration as i32));
            let value = store.float_at(&parameter.name, parameter.index)?;
            let update = config.options.learning_rate * m_hat / (v_hat.sqrt() + epsilon);
            store.set_float_at(&parameter.name, parameter.index, value - update)?;
        }
        let new_loss = evaluate_loss(&store, &config.cases)?;
        gradient = finite_difference_gradient(&store, config)?;
        let gradient_norm = gradient.iter().map(|g| g * g).sum::<f64>().sqrt();
        history.push(FitIteration {
            iteration,
            loss: new_loss,
            gradient_norm,
        });
        let improvement = (loss - new_loss).abs() / loss.abs().max(1.0e-300);
        loss = new_loss;
        if improvement < config.options.loss_tolerance {
            break;
        }
    }
    Ok((store, history))
}

/// Serialize the fitted entries as a standard parameter TSV
/// (`name\tkind\tindex0\tvalue`), applicable by dropping it into a parameter
/// directory as a later-sorted file (later files override earlier entries).
pub fn fitted_parameters_tsv(store: &ParameterStore, config: &FitConfig) -> Result<String> {
    let mut out = String::from("# fitted g-xTB parameters (name\tkind\tindex0\tvalue)\n");
    for parameter in &config.parameters {
        let value = store.float_at(&parameter.name, parameter.index)?;
        out.push_str(&format!(
            "{}\tfloat64\t{}\t{:.16e}\n",
            parameter.name, parameter.index, value
        ));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_param_override_accepts_indexed_and_plain_names() {
        let (name, index, value) = parse_param_override("pa_increment[5]=-1.25e0").unwrap();
        assert_eq!(name, "pa_increment");
        assert_eq!(index, 5);
        assert!((value + 1.25).abs() < 1.0e-15);

        let (name, index, value) = parse_param_override("d4srev_s8=0.5").unwrap();
        assert_eq!(name, "d4srev_s8");
        assert_eq!(index, 0);
        assert!((value - 0.5).abs() < 1.0e-15);

        assert!(parse_param_override("no_equals").is_err());
        assert!(parse_param_override("bad[index=1.0").is_err());
    }
}
