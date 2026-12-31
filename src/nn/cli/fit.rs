// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! `gxtb-rs-train fit`: training on stored electronic responses
//! ([`crate::nn::response_fit`]).

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

use serde::Deserialize;

use super::{Args, DataSection, ModelSection, ScfSection, architecture_of, mean_neighbours};
use crate::calculator::GxtbCalculator;
use crate::error::{GxtbError, Result};
use crate::integrals::GeneratedScfOptions;
use crate::nn::checkpoint::{self, CheckpointMetadata, keys};
use crate::nn::fit_state::FitState;
use crate::nn::model::NnModel;
use crate::nn::registry;
use crate::nn::response_fit::{
    FitOptions, FitScore, FitSet, ResponseStore, RowOptions, build_rows, fingerprint,
    fit_from, linearization_error, score,
};
use crate::nn::train::TrainingSet;
use crate::parameters::ParameterSource;

const KCAL: f64 = 627.509_474_063_1;

/// The commented template `init-fit` writes.
pub(super) const TEMPLATE: &str = include_str!("fit_template.toml");

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct FitConfig {
    data: DataSection,
    #[serde(default)]
    model: ModelSection,
    #[serde(default)]
    fit: FitSection,
    #[serde(default)]
    scf: ScfSection,
    output: FitOutput,
    #[serde(default)]
    parameters: Option<String>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct FitOutput {
    checkpoint: PathBuf,
    /// The response store; default `<checkpoint>.responses`.
    #[serde(default)]
    responses: Option<PathBuf>,
    /// Every row with its errors before and after, as CSV.
    #[serde(default)]
    report: Option<PathBuf>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct FitSection {
    epochs: Option<usize>,
    batch_rows: Option<usize>,
    learning_rate: Option<f64>,
    final_rate: Option<f64>,
    weight_decay: Option<f64>,
    clip_norm: Option<f64>,
    shift_penalty: Option<f64>,
    huber: Option<f64>,
    average_decay: Option<f64>,
    energy_floor_kcal: Option<f64>,
    energy_relative: Option<f64>,
    energy_cap_kcal: Option<f64>,
    force_scale: Option<f64>,
    force_directions: Option<usize>,
    force_step: Option<f64>,
    /// Seed of the directions; default `[model] seed`.
    force_seed: Option<u64>,
    force_weight: Option<f64>,
    subset_power: Option<f64>,
    /// Factors on the weight of the subsets whose name starts with the key.
    #[serde(default)]
    subset_weights: BTreeMap<String, f64>,
    /// Re-anchoring rounds after the first fit.
    rounds: Option<usize>,
    /// Epochs of each round.
    round_epochs: Option<usize>,
    /// Learning rate at the start of each round.
    round_rate: Option<f64>,
    report_every: Option<usize>,
    /// Structures for the final stored-against-real comparison.
    check_structures: Option<usize>,
    /// The classes that may shift; default all of them.
    classes: Option<Vec<String>>,
    #[serde(default)]
    bounds: BTreeMap<String, f64>,
}

impl FitSection {
    fn rows(&self, seed: u64) -> Result<RowOptions> {
        let d = RowOptions::default();
        let options = RowOptions {
            energy_floor: self.energy_floor_kcal.map_or(d.energy_floor, |v| v / KCAL),
            energy_relative: self.energy_relative.unwrap_or(d.energy_relative),
            energy_cap: self.energy_cap_kcal.map_or(d.energy_cap, |v| v / KCAL),
            force_scale: self.force_scale.unwrap_or(d.force_scale),
            force_directions: self.force_directions.unwrap_or(d.force_directions),
            force_step: self.force_step.unwrap_or(d.force_step),
            force_weight: self.force_weight.unwrap_or(d.force_weight),
            subset_power: self.subset_power.unwrap_or(d.subset_power),
            seed: self.force_seed.unwrap_or(seed),
        };
        for (name, value, zero) in [
            ("energy_floor_kcal", options.energy_floor, false),
            ("energy_relative", options.energy_relative, true),
            ("energy_cap_kcal", options.energy_cap, false),
            ("force_scale", options.force_scale, false),
            ("force_step", options.force_step, false),
            ("force_weight", options.force_weight, true),
        ] {
            if !value.is_finite() || value < 0.0 || (value == 0.0 && !zero) {
                return Err(GxtbError::InvalidInput(format!(
                    "[fit] {name} must be a {} number",
                    if zero { "non-negative" } else { "positive" }
                )));
            }
        }
        Ok(options)
    }

    fn options(&self, seed: u64) -> Result<FitOptions> {
        let d = FitOptions::default();
        let options = FitOptions {
            epochs: self.epochs.unwrap_or(d.epochs),
            batch_rows: self.batch_rows.unwrap_or(d.batch_rows),
            learning_rate: self.learning_rate.unwrap_or(d.learning_rate),
            final_rate: self.final_rate.unwrap_or(d.final_rate),
            weight_decay: self.weight_decay.unwrap_or(d.weight_decay),
            clip_norm: self.clip_norm.unwrap_or(d.clip_norm),
            shift_penalty: self.shift_penalty.unwrap_or(d.shift_penalty),
            huber: self.huber.unwrap_or(d.huber),
            average_decay: self.average_decay.unwrap_or(d.average_decay),
            classes: self.classes.clone(),
            seed,
        };
        for (name, value) in [
            ("learning_rate", options.learning_rate),
            ("final_rate", options.final_rate),
            ("weight_decay", options.weight_decay),
            ("clip_norm", options.clip_norm),
            ("shift_penalty", options.shift_penalty),
            ("huber", options.huber),
        ] {
            if !value.is_finite() || value < 0.0 {
                return Err(GxtbError::InvalidInput(format!(
                    "[fit] {name} must be a finite non-negative number"
                )));
            }
        }
        if !(0.0..1.0).contains(&options.average_decay) {
            return Err(GxtbError::InvalidInput(
                "[fit] average_decay must lie in [0, 1)".into(),
            ));
        }
        Ok(options)
    }
}

/// One line of the log.
fn describe(score: &FitScore) -> String {
    let mut line = format!(
        "energy MAD {:.3} kcal/mol, balanced {:.3}",
        score.energy_mad, score.balanced
    );
    if score.force_mad > 0.0 {
        line.push_str(&format!(", force MAD {:.3e} Eh/bohr", score.force_mad));
    }
    line
}

fn progress(what: &'static str) -> impl FnMut(usize, usize) {
    let started = Instant::now();
    let mut last = 0usize;
    move |done, total| {
        // At most twenty lines per pass.
        if done == total || done >= last + total.div_ceil(20) {
            last = done;
            println!(
                "gxtb-rs-train fit: {what} {done}/{total} structures, {:.0} s",
                started.elapsed().as_secs_f64()
            );
        }
    }
}

/// Every row of the sets with its error before (g-xTB) and after (the stored
/// responses at the model's shifts): kcal/mol for energies, Eh/bohr for the
/// directional forces.
fn write_report(path: &Path, sets: &[(&str, &FitSet)], model: &NnModel) -> Result<()> {
    let mut text = String::from("set,subset,row,atoms,reference,scale,gxtb_error,nn_error\n");
    for (name, set) in sets {
        let after = set.residuals(model)?;
        for ((row, before), after) in set.rows.iter().zip(set.baseline_residuals()).zip(after) {
            let unit = if row.force { 1.0 } else { KCAL };
            let atoms = row.terms.iter().map(|&(k, _)| set.molecules[k].len()).max();
            let quoted = |text: &str| text.replace([',', '"', '\n'], "_");
            text.push_str(&format!(
                "{name},{},{},{},{:.8},{:.8},{:.8},{:.8}\n",
                quoted(&set.subsets[row.subset]),
                quoted(&row.label),
                atoms.unwrap_or(0),
                unit * row.reference,
                unit * row.scale,
                unit * before,
                unit * after
            ));
        }
    }
    std::fs::write(path, text)
        .map_err(|e| GxtbError::InvalidInput(format!("cannot write {}: {e}", path.display())))
}

pub(super) fn command_fit(args: &[String]) -> Result<()> {
    let args = Args::parse(args, &["config", "resume"], &["continue"])?;
    let path = args.require("config")?;
    let text = std::fs::read_to_string(path)
        .map_err(|e| GxtbError::InvalidInput(format!("cannot read config {path}: {e}")))?;
    let config: FitConfig =
        toml::from_str(&text).map_err(|e| GxtbError::InvalidInput(format!("{path}: {e}")))?;
    if config.data.validation_fraction != 0.0 {
        return Err(GxtbError::InvalidInput(
            "fit takes a separate [data] validation_dataset, not validation_fraction: a random \
             split of reactions shares structures between the halves"
                .into(),
        ));
    }
    let bounds: Vec<(String, f64)> = config
        .fit
        .bounds
        .iter()
        .map(|(id, bound)| (id.clone(), *bound))
        .collect();
    for entry in &registry::install_bound_overrides(&bounds)? {
        println!(
            "bound override: {} {} -> {}",
            entry.id, entry.default, entry.configured
        );
    }
    let seed = config.model.seed.unwrap_or(2026);
    let rows = config.fit.rows(seed)?;
    let options = config.fit.options(seed)?;
    let architecture = architecture_of(&config.model)?;

    let store = ParameterSource::resolve(config.parameters.as_deref().map(Path::new))?.load()?;
    let identity = format!("{store:?}");
    let calculator = GxtbCalculator::new(store);
    let mut scf = GeneratedScfOptions::default();
    if let Some(v) = config.scf.energy_tolerance {
        scf.scf.energy_tolerance = v;
    }
    if let Some(v) = config.scf.density_tolerance {
        scf.scf.density_tolerance = v;
    }
    if let Some(v) = config.scf.max_cycles {
        scf.scf.max_cycles = v;
    }

    let train_data = config.data.dataset.load()?;
    let held_data = match &config.data.validation_dataset {
        Some(manifests) => Some(manifests.load()?),
        None => None,
    };
    let response_path = config
        .output
        .responses
        .clone()
        .unwrap_or_else(|| config.output.checkpoint.with_extension("responses"));
    let mut responses =
        ResponseStore::open(&response_path, ResponseStore::contract(&identity, &scf))?;
    println!(
        "gxtb-rs-train fit: response store {} ({} structures)",
        response_path.display(),
        responses.len()
    );
    let mut prepare = |data: &TrainingSet, name: &'static str| -> Result<FitSet> {
        let mut set = build_rows(data, &rows)?;
        let dropped =
            set.attach_baseline(&calculator, &mut responses, &scf, &mut progress(name))?;
        for (prefix, &factor) in &config.fit.subset_weights {
            if !(factor.is_finite() && factor >= 0.0) {
                return Err(GxtbError::InvalidInput(format!(
                    "[fit.subset_weights] {prefix} must be a finite non-negative number"
                )));
            }
            let touched = set.emphasize(prefix, factor);
            if touched == 0 && name == "training" {
                return Err(GxtbError::InvalidInput(format!(
                    "[fit.subset_weights] no training subset starts with '{prefix}'"
                )));
            }
        }
        set.balance(rows.subset_power);
        println!(
            "gxtb-rs-train fit: {name}: {} rows ({} force directions), {} structures; {dropped} \
             rows dropped (SCF not converged)",
            set.rows.len(),
            set.rows.iter().filter(|r| r.force).count(),
            set.molecules.len()
        );
        println!(
            "gxtb-rs-train fit: {name}: baseline g-xTB {}",
            describe(&score(&set, &set.baseline_residuals()))
        );
        Ok(set)
    };
    let mut train = prepare(&train_data, "training")?;
    let mut held = held_data
        .as_ref()
        .map(|data| prepare(data, "validation"))
        .transpose()?;

    let (mut model, mut metadata) = match args.get("resume") {
        Some(path) => {
            let (model, metadata) = checkpoint::load_with_metadata(path)?;
            println!(
                "gxtb-rs-train fit: weights from {path} ({} parameters)",
                model.parameter_count()
            );
            (model, metadata)
        }
        None => {
            let species = config
                .model
                .covered_elements
                .clone()
                .unwrap_or_else(|| train_data.elements());
            let mut architecture = architecture;
            if config.model.avg_neighbors.is_none() {
                architecture.avg_neighbors = mean_neighbours(&train_data, architecture.cutoff);
            }
            (
                NnModel::with_species(architecture, &species, seed)?,
                CheckpointMetadata::default(),
            )
        }
    };
    println!(
        "gxtb-rs-train fit: {} parameters, {} elements, {:?}",
        model.parameter_count(),
        model.covered_elements.len(),
        model.architecture
    );
    for key in ["adam.step", "training_contract", "final_loss"] {
        metadata.remove(key);
    }
    metadata.set(
        "objective",
        "stored electronic responses (gxtb-rs-train fit)",
    );
    metadata.set(keys::DATASET, &config.data.dataset.describe());
    metadata.set("fit_options", &format!("{options:?} {rows:?}"));

    let every = config.fit.report_every.unwrap_or(10).max(1);
    let rounds = config.fit.rounds.unwrap_or(1);
    let best_path = config.output.checkpoint.with_extension("best.gxnn");
    // A stopped run left its state after its last whole epoch.
    let state_path = config.output.checkpoint.with_extension("state");
    let contract = {
        let mut text = format!(
            "{options:?} {rows:?} {rounds} {:?} {:?} {:x} {:x}",
            config.fit.round_epochs,
            config.fit.round_rate,
            responses.identity(),
            train.fingerprint(),
        );
        for value in &model.parameters {
            text.push_str(&format!(" {:x}", value.to_bits()));
        }
        fingerprint(text.as_bytes())
    };
    let mut stopped = if args.flag("continue") {
        let state = FitState::load(&state_path, contract)?;
        match &state {
            Some(state) => println!(
                "gxtb-rs-train fit: going on after round {} epoch {}",
                state.round, state.progress.epoch
            ),
            None => println!(
                "gxtb-rs-train fit: no {}; from the start",
                state_path.display()
            ),
        }
        state
    } else {
        remove_state(&state_path)?;
        None
    };
    let mut anchors: Vec<Vec<f64>> = Vec::new();
    let mut epochs_done = 0usize;
    for round in 0..=rounds {
        let mut plan = options.clone();
        if round > 0 {
            plan.epochs = config
                .fit
                .round_epochs
                .unwrap_or(options.epochs.div_ceil(4));
            plan.learning_rate = config
                .fit
                .round_rate
                .unwrap_or(0.25 * options.learning_rate);
            plan.seed = seed.wrapping_add(round as u64);
            if let Some(weights) = stopped.as_ref().and_then(|s| s.anchors.get(round - 1)) {
                model.parameters.copy_from_slice(weights);
            }
            anchors.push(model.parameters.clone());
            let kept = train.reanchor(&calculator, &model, &scf, &mut progress("re-anchoring"))?;
            if let Some(held) = &mut held {
                held.reanchor(
                    &calculator,
                    &model,
                    &scf,
                    &mut progress("re-anchoring held-out"),
                )?;
            }
            println!(
                "gxtb-rs-train fit: round {round}: responses at the model's shifts ({kept} kept \
                 their previous response); training {}",
                describe(&score(&train, &train.residuals(&model)?))
            );
            if let Some(held) = &held {
                println!(
                    "gxtb-rs-train fit: round {round}: validation, real SCF {}",
                    describe(&score(held, &held.residuals(&model)?))
                );
            }
        }
        if stopped.as_ref().is_some_and(|state| state.round > round) {
            epochs_done += plan.epochs;
            continue;
        }
        // Scores of different anchors are not comparable; each round has its own best.
        let (mut best, progress) = stopped.take().map_or((f64::INFINITY, None), |state| {
            (state.best, Some(state.progress))
        });
        let started = Instant::now();
        fit_from(&train, &mut model, &plan, progress, &mut |report| {
            if report.epoch.is_multiple_of(every) || report.epoch == plan.epochs {
                let mut line = format!(
                    "gxtb-rs-train fit: round {round} epoch {:>4}: loss {:.5}, rate {:.2e}, {:.0} s",
                    report.epoch,
                    report.loss,
                    report.rate,
                    started.elapsed().as_secs_f64()
                );
                if let Some(held) = &held {
                    let now = score(held, &held.residuals(report.model)?);
                    line.push_str(&format!("; validation {}", describe(&now)));
                    let figure = now.balanced + rows.force_weight * now.force_mad / rows.force_scale;
                    if figure < best {
                        best = figure;
                        let mut metadata = metadata.clone();
                        metadata.set("fit_epochs", &(epochs_done + report.epoch).to_string());
                        checkpoint::save_with_metadata(report.model, &metadata, &best_path)?;
                    }
                }
                println!("{line}");
            }
            FitState {
                contract,
                round,
                best,
                anchors: anchors.clone(),
                progress: report.progress.clone(),
            }
            .save(&state_path)
        })?;
        epochs_done += plan.epochs;
        metadata.set("fit_epochs", &epochs_done.to_string());
        checkpoint::save_with_metadata(&model, &metadata, &config.output.checkpoint)?;
    }
    println!(
        "gxtb-rs-train fit: wrote {}",
        config.output.checkpoint.display()
    );

    if let Some(path) = &config.output.report {
        let mut sets = vec![("training", &train)];
        sets.extend(held.iter().map(|held| ("validation", held)));
        write_report(path, &sets, &model)?;
        println!("gxtb-rs-train fit: wrote {}", path.display());
    }

    if let Some(held) = &held {
        let last = score(held, &held.residuals(&model)?);
        let base = score(held, &held.baseline_residuals());
        println!("  validation subset                rows  g-xTB MAD   NN MAD (stored responses)");
        for ((name, n, now), (_, _, before)) in last.subsets.iter().zip(&base.subsets) {
            println!("  {name:<32} {n:>4}  {before:>9.4}  {now:>9.4}");
        }
        let count = config.fit.check_structures.unwrap_or(64);
        let used = held.used_structures();
        let stride = (used.len() / count.max(1)).max(1);
        let which: Vec<usize> = used.into_iter().step_by(stride).take(count).collect();
        let errors: Vec<f64> = linearization_error(&calculator, held, &model, &which, &scf)?
            .into_iter()
            .flatten()
            .collect();
        if !errors.is_empty() {
            let rms = (errors.iter().map(|e| e * e).sum::<f64>() / errors.len() as f64).sqrt();
            println!(
                "gxtb-rs-train fit: stored against real SCF energies: RMS {:.4} kcal/mol over {} \
                 held-out structures. Accuracy claims need `gxtb-rs-train eval`",
                KCAL * rms,
                errors.len()
            );
        }
    }
    remove_state(&state_path)
}

/// The state of a run that is finished, or that starts anew, is of no use.
fn remove_state(path: &Path) -> Result<()> {
    match std::fs::remove_file(path) {
        Err(error) if error.kind() != std::io::ErrorKind::NotFound => Err(
            GxtbError::InvalidInput(format!("cannot remove {}: {error}", path.display())),
        ),
        _ => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The template with its settings uncommented parses, and every numeric
    /// default it documents is the default.
    #[test]
    fn the_fit_template_documents_the_defaults() {
        let bare: FitConfig = toml::from_str(TEMPLATE).expect("the template");
        let defaults = (
            bare.fit.options(2026).expect("options"),
            bare.fit.rows(2026).expect("rows"),
        );
        assert_eq!(defaults, (FitOptions::default(), RowOptions::default()));

        let mut settings = 0;
        let uncommented: String = TEMPLATE
            .lines()
            .map(|line| {
                let candidate = line.strip_prefix("# ").unwrap_or(line);
                let is_setting = line.starts_with("# ")
                    && candidate.split_once(" = ").is_some_and(|(key, _)| {
                        key.chars().all(|c| c.is_ascii_lowercase() || c == '_')
                    });
                settings += usize::from(is_setting);
                format!("{}\n", if is_setting { candidate } else { line })
            })
            .collect();
        assert!(settings > 20, "{settings} settings");
        let full: FitConfig = toml::from_str(&uncommented).expect("every documented key");
        let mut options = full.fit.options(2026).expect("options");
        assert_eq!(options.classes.take().map(|c| c.len()), Some(3));
        let rows = full.fit.rows(2026).expect("rows");
        assert_eq!(options, defaults.0);
        assert!((rows.energy_floor - defaults.1.energy_floor).abs() < 1.0e-15);
        assert!((rows.energy_cap - defaults.1.energy_cap).abs() < 1.0e-15);
        assert_eq!(
            (
                rows.energy_relative,
                rows.force_scale,
                rows.force_directions,
                rows.force_step,
                rows.force_weight,
                rows.subset_power
            ),
            (
                defaults.1.energy_relative,
                defaults.1.force_scale,
                defaults.1.force_directions,
                defaults.1.force_step,
                defaults.1.force_weight,
                defaults.1.subset_power
            )
        );
        assert_eq!(full.fit.rounds, Some(1));
        assert_eq!(
            full.fit.round_epochs,
            Some(options.epochs.div_ceil(4)),
            "the documented default is a quarter of the epochs"
        );
        assert_eq!(full.fit.round_rate, Some(0.25 * options.learning_rate));
    }

    /// `fit` on the shipped example, from the file to a checkpoint that loads.
    #[test]
    fn a_short_fit_writes_a_checkpoint() {
        let directory = std::env::temp_dir().join(format!("gxtb-nn-fit-{}", std::process::id()));
        std::fs::create_dir_all(&directory).expect("scratch");
        let checkpoint = directory.join("model.gxnn");
        let config = directory.join("fit.toml");
        std::fs::write(
            &config,
            format!(
                "[data]\ndataset = \"data/nn-example/manifest.toml\"\n\
                 [model]\nchannels = 8\nlmax = 1\nhidden_lmax = 1\ncorrelation = 2\n\
                 radial_hidden = 8\nreadout_hidden = 8\n\
                 [fit]\nepochs = 2\nrounds = 1\nround_epochs = 1\n\
                 [output]\ncheckpoint = {:?}\nreport = {:?}\n",
                checkpoint.display().to_string(),
                directory.join("rows.csv").display().to_string()
            ),
        )
        .expect("config");
        command_fit(&["--config".into(), config.display().to_string()]).expect("fit");
        let (model, metadata) =
            checkpoint::load_with_metadata(checkpoint.to_str().expect("path")).expect("checkpoint");
        assert_eq!(model.architecture.channels, 8);
        assert_eq!(metadata.get("fit_epochs"), Some("3"));
        assert!(checkpoint.with_extension("responses").exists());
        let report = std::fs::read_to_string(directory.join("rows.csv")).expect("report");
        let mut lines = report.lines();
        assert_eq!(lines.next().expect("header").split(',').count(), 8);
        assert!(lines.clone().count() > 1);
        assert!(lines.all(|line| line.split(',').count() == 8));
        std::fs::remove_dir_all(&directory).expect("clean up");
    }
}
