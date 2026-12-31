// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! The `gxtb-rs-train` command line: everything about TRAINING and EVALUATING
//! an NN-xTB model.
//!
//! # Why this is a separate command
//!
//! `gxtb-rs` runs calculations. `gxtb-rs --nn model.gxnn` is INFERENCE and
//! stays there — loading a trained checkpoint is part of running a
//! calculation. Everything that produces a checkpoint is a different job with
//! a different shape: it reads datasets rather than one structure, it runs for
//! hours rather than seconds, it needs serde and TOML, and its failure modes
//! are about labels and convergence rather than about chemistry. Keeping the
//! two apart means the calculation binary does not grow a dataset parser and
//! the training binary can say what it needs to say.
//!
//! # The commands
//!
//! ```text
//! gxtb-rs-train init <path>                      write a commented template config
//! gxtb-rs-train train --config <config.toml>     train a model
//! gxtb-rs-train init-fit <path>                  write a template for `fit`
//! gxtb-rs-train fit   --config <fit.toml>        train on stored responses
//! gxtb-rs-train eval  --model <m.gxnn> --dataset <manifest>
//! gxtb-rs-train dataset check --dataset <manifest>
//! gxtb-rs-train dataset build frames    --extxyz <file>   --out <dir>
//! gxtb-rs-train dataset build frames    --xyz-dir <dir>   --energies <csv> --out <dir>
//! gxtb-rs-train dataset build reactions --xyz-dir <dir>   --reactions <csv> --out <dir> --subset <name>
//! gxtb-rs-train export --model <m.gxnn>   --out <weights.json>
//! gxtb-rs-train import --weights <w.json> --out <model.gxnn>
//! gxtb-rs-train compact --model <m.gxnn>  --out <small.gxnn>
//! gxtb-rs-train shifts --model <m.gxnn> <structure.xyz>
//! ```
//!
//! The full reference, with the config annotated field by field and a worked
//! end-to-end example, is `docs/nn-xtb.md`.

mod fit;

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use rayon::prelude::*;
use serde::Deserialize;

use crate::error::{GxtbError, Result};
use crate::integrals::GeneratedScfOptions;
use crate::molecule::{CoordinateUnit, Molecule};
use crate::nn::checkpoint::{self, CheckpointMetadata, keys};
use crate::nn::dataset::{self, EnergyUnit};
use crate::nn::metrics::{SubsetEnergies, wtmad2};
use crate::nn::model::{ANGSTROM_TO_BOHR, Architecture, NnModel};
use crate::nn::registry;
use crate::nn::train::{
    AdamDenominator, LossAveraging, Normalization, PlateauMonitor, TrainEmaOptions, TrainOptions,
    TrainingSet, evaluate_sample, is_convergence_failure,
};
use crate::nn::weights;
use crate::GxtbCalculator;
use crate::parameters::ParameterSource;

/// The usage block, printed for `--help` and for a malformed command line.
pub const USAGE: &str = "\
gxtb-rs-train -- train and evaluate NN-xTB parameter models

USAGE:
  gxtb-rs-train init <config.toml>
      Write a COMMENTED template config next to your dataset.

  gxtb-rs-train train --config <config.toml> [--resume <model.gxnn>]
      Train a model. --resume continues from an existing checkpoint
      (AdamW state is restored when present; legacy files are weights-only).
      To change batches, also supply BOTH original sizes:
      --resume-batch-frames <n> --resume-batch-reactions <n>.
      To change the objective while keeping weights and sampler positions:
      --resume <model.gxnn> --reset-optimizer (fresh AdamW and LR schedule).
      To change only learning-rate monitoring while retaining AdamW:
      --resume <model.gxnn> --resume-schedule-config <original-config.toml>.
      The original contract must authenticate; only schedule state is reset.
      To change only the learning rate while retaining weights and AdamW:
      --resume <model.gxnn> --resume-learning-rate-config <original-config.toml>.
      Set the new rate in the current config; the old contract must authenticate.
      Moments, update count and sampler remain exact; monitoring starts fresh.

  gxtb-rs-train init-fit <config.toml>
  gxtb-rs-train fit --config <config.toml> [--resume <model.gxnn>] [--continue]
      Train on STORED electronic responses: one SCF per structure (kept in a
      file and shared by every run), then network passes only. Re-anchoring
      rounds recompute the responses at the current model. For molecules;
      energies of reactions and force labels.
      --resume starts from the weights of another model. --continue goes on
      with a run that was stopped: the state after its last whole epoch is in
      a file beside the checkpoint (model.state), and the result has the bits
      of an uninterrupted run.
      Without such a file the run starts at the beginning.

  gxtb-rs-train eval --model <model.gxnn> --dataset <manifest.toml|frames.xyz>
                     [--params <dir>] [--scf-energy-tol <x>] [--report <rows.csv>]
      Evaluate a checkpoint: per-term MAD and, for a reaction dataset,
      WTMAD-2 against the baseline. --report writes the error of every
      reaction with the model and without it.

  gxtb-rs-train dataset check --dataset <manifest.toml|frames.xyz>
      Validate every structure, label, charge/multiplicity and reaction,
      and print per-subset N_i and |dE|_avg,i.

  gxtb-rs-train dataset build frames --extxyz <file> --out <dir> [--name <n>]
  gxtb-rs-train dataset build frames --xyz-dir <dir> --energies <csv>
                                     --out <dir> [--name <n>] [--unit <u>]
  gxtb-rs-train dataset build reactions --xyz-dir <dir> --reactions <csv>
                                     --out <dir> --subset <s> [--name <n>] [--unit <u>]
      Convert loose files into the manifest layout.

  gxtb-rs-train export --model <model.gxnn> --out <weights.json>
  gxtb-rs-train import --weights <weights.json> --out <model.gxnn>
      Weights out and in. The round trip is byte-identical.

  gxtb-rs-train compact --model <model.gxnn> --out <small.gxnn>
      The finished model with single-precision weights, half the file.

  gxtb-rs-train shifts --model <model.gxnn> <structure.xyz> [--params <dir>]
      Print the per-atom, per-class raw output x, the bounded shift B(x),
      the bound s and the saturation of every slot.

  --unit is `hartree` (default) or `kcal/mol`.
  Full reference: docs/nn-xtb.md
";

/// Run the CLI. Returns the process exit code.
pub fn main(args: &[String]) -> i32 {
    match run(args) {
        Ok(()) => 0,
        Err(error) => {
            eprintln!("error: {error}");
            1
        }
    }
}

fn run(args: &[String]) -> Result<()> {
    let Some(command) = args.first().map(String::as_str) else {
        print!("{USAGE}");
        return Ok(());
    };
    match command {
        "-h" | "--help" | "help" => {
            print!("{USAGE}");
            Ok(())
        }
        "-V" | "--version" | "version" => {
            println!("gxtb-rs-train {}", crate::VERSION);
            Ok(())
        }
        "init" => command_init(&args[1..], TEMPLATE_CONFIG, "train"),
        "init-fit" => command_init(&args[1..], fit::TEMPLATE, "fit"),
        "train" => command_train(&args[1..]),
        "fit" => fit::command_fit(&args[1..]),
        "eval" => command_eval(&args[1..]),
        "dataset" => command_dataset(&args[1..]),
        "export" => command_export(&args[1..]),
        "import" => command_import(&args[1..]),
        "compact" => command_compact(&args[1..]),
        "shifts" => command_shifts(&args[1..]),
        other => Err(GxtbError::InvalidInput(format!(
            "unknown command '{other}'\n\n{USAGE}"
        ))),
    }
}

// ---------------------------------------------------------------------------
// Argument helpers
// ---------------------------------------------------------------------------

/// A parsed `--flag value` argument list, plus the positional arguments.
#[derive(Debug)]
struct Args {
    flags: BTreeMap<String, String>,
    positional: Vec<String>,
}

impl Args {
    /// Parse, refusing a flag that is not in `known`.
    ///
    /// An unknown flag is an ERROR, not a warning: `--stpes 20` that is
    /// silently ignored runs the default number of steps and looks like it
    /// worked.
    fn parse(args: &[String], known: &[&str], boolean: &[&str]) -> Result<Self> {
        let mut flags = BTreeMap::new();
        let mut positional = Vec::new();
        let mut index = 0;
        while index < args.len() {
            let argument = &args[index];
            if let Some(name) = argument.strip_prefix("--") {
                if boolean.contains(&name) {
                    flags.insert(name.to_string(), "true".to_string());
                    index += 1;
                    continue;
                }
                if !known.contains(&name) {
                    return Err(GxtbError::InvalidInput(format!(
                        "unknown option '--{name}'; this command accepts {}",
                        known
                            .iter()
                            .chain(boolean.iter())
                            .map(|f| format!("--{f}"))
                            .collect::<Vec<_>>()
                            .join(", ")
                    )));
                }
                let value = args
                    .get(index + 1)
                    .ok_or_else(|| GxtbError::InvalidInput(format!("--{name} requires a value")))?;
                flags.insert(name.to_string(), value.clone());
                index += 2;
            } else {
                positional.push(argument.clone());
                index += 1;
            }
        }
        Ok(Self { flags, positional })
    }

    fn require(&self, name: &str) -> Result<&str> {
        self.flags
            .get(name)
            .map(String::as_str)
            .ok_or_else(|| GxtbError::InvalidInput(format!("--{name} is required")))
    }

    fn get(&self, name: &str) -> Option<&str> {
        self.flags.get(name).map(String::as_str)
    }

    fn flag(&self, name: &str) -> bool {
        self.flags.contains_key(name)
    }

    fn number(&self, name: &str) -> Result<Option<f64>> {
        match self.flags.get(name) {
            None => Ok(None),
            Some(text) => text
                .parse()
                .map(Some)
                .map_err(|_| GxtbError::InvalidInput(format!("--{name} '{text}' is not a number"))),
        }
    }
}

fn unit_of(args: &Args) -> Result<EnergyUnit> {
    match args.get("unit") {
        None => Ok(EnergyUnit::Hartree),
        Some("hartree") => Ok(EnergyUnit::Hartree),
        Some("kcal/mol") => Ok(EnergyUnit::KcalPerMole),
        Some(other) => Err(GxtbError::InvalidInput(format!(
            "--unit '{other}'; implemented: hartree, kcal/mol"
        ))),
    }
}

/// Load a dataset from either a manifest or a bare extended-XYZ file.
///
/// The extension decides: `.toml` is a manifest, anything else is extended
/// XYZ. Both spellings exist because a frame dataset does not need a manifest
/// to be useful, and a reaction dataset cannot be expressed without one.
fn load_dataset(path: &str) -> Result<TrainingSet> {
    let path = Path::new(path);
    if path.extension().and_then(|e| e.to_str()) == Some("toml") {
        dataset::load(path)
    } else {
        let samples = crate::nn::train::load_extxyz(path)?;
        Ok(TrainingSet::from_samples(
            path.display().to_string(),
            samples,
        ))
    }
}

// ---------------------------------------------------------------------------
// The config
// ---------------------------------------------------------------------------

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    data: DataSection,
    #[serde(default)]
    model: ModelSection,
    #[serde(default)]
    train: TrainSection,
    #[serde(default)]
    scf: ScfSection,
    output: OutputSection,
    /// Parameter directory for the baseline g-xTB model.
    #[serde(default)]
    parameters: Option<String>,
}


/// One manifest, or several trained as one set (`TrainingSet::merge`):
/// `dataset = "a/manifest.toml"` or `dataset = ["a/…", "b/…"]`.
#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
enum Manifests {
    One(PathBuf),
    Many(Vec<PathBuf>),
}

impl Manifests {
    fn paths(&self) -> Vec<PathBuf> {
        match self {
            Self::One(path) => vec![path.clone()],
            Self::Many(paths) => paths.clone(),
        }
    }

    fn describe(&self) -> String {
        self.paths()
            .iter()
            .map(|p| p.display().to_string())
            .collect::<Vec<_>>()
            .join(" + ")
    }

    /// The manifests loaded (and checked) and merged into one set.
    fn load(&self) -> Result<TrainingSet> {
        let paths = self.paths();
        if paths.len() == 1 {
            return load_dataset(&paths[0].display().to_string());
        }
        let mut sets = Vec::with_capacity(paths.len());
        for path in &paths {
            let set = load_dataset(&path.display().to_string())?;
            print!("{}", dataset::check(&set)?.render());
            sets.push(set);
        }
        TrainingSet::merge(self.describe(), sets)
    }
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct DataSection {
    dataset: Manifests,
    #[serde(default)]
    validation_dataset: Option<Manifests>,
    #[serde(default)]
    validation_fraction: f64,
}

#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct ModelSection {
    preset: Option<String>,
    layers: Option<usize>,
    lmax: Option<usize>,
    hidden_lmax: Option<usize>,
    correlation: Option<usize>,
    channels: Option<usize>,
    radial_basis: Option<usize>,
    cutoff_angstrom: Option<f64>,
    radial_hidden: Option<usize>,
    radial_depth: Option<usize>,
    readout_hidden: Option<usize>,
    avg_neighbors: Option<f64>,
    /// The global heads of paper Eq. 21 (default: on in every preset).
    global_heads: Option<bool>,
    /// The head that reads the SCF's charges and spin moments.
    density_head: Option<bool>,
    seed: Option<u64>,
    covered_elements: Option<Vec<u8>>,
    /// Start from a trained checkpoint grown into this `[model]` architecture
    /// (`NnModel::grow`: predictions preserved at the moment of growth).
    grow_from: Option<PathBuf>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct TrainSection {
    steps: Option<usize>,
    learning_rate: Option<f64>,
    weight_decay: Option<f64>,
    adam_denominator: Option<String>,
    clip_norm: Option<f64>,
    /// `"plateau"` (default) or `"constant"`.
    lr_schedule: Option<String>,
    lr_patience: Option<usize>,
    lr_factor: Option<f64>,
    lr_min: Option<f64>,
    lr_threshold: Option<f64>,
    stop_at_min_lr: Option<bool>,
    lr_monitor: Option<String>,
    lr_ema_span: Option<usize>,
    lr_ema_warmup: Option<usize>,
    lr_ema_cooldown: Option<usize>,
    classes: Option<Vec<String>>,
    losses: Option<Vec<String>>,
    energy_weight: Option<f64>,
    force_weight: Option<f64>,
    force_target: Option<String>,
    dipole_weight: Option<f64>,
    polarizability_weight: Option<f64>,
    magnetizability_weight: Option<f64>,
    reaction_weight: Option<f64>,
    normalization: Option<String>,
    loss_averaging: Option<String>,
    force_loss_scale: Option<f64>,
    reaction_loss_scale: Option<f64>,
    saturation_penalty: Option<f64>,
    saturation_warn: Option<f64>,
    report_every: Option<usize>,
    eval_every: Option<usize>,
    parallel_structures: Option<usize>,
    batch_frames: Option<usize>,
    batch_reactions: Option<usize>,
    /// Per-class bound overrides: `[train.bounds] hubbard = 0.2`.
    #[serde(default)]
    bounds: BTreeMap<String, f64>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct ScfSection {
    energy_tolerance: Option<f64>,
    density_tolerance: Option<f64>,
    max_cycles: Option<usize>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct OutputSection {
    checkpoint: PathBuf,
    /// Optional JSON weight export written alongside the checkpoint.
    #[serde(default)]
    weights: Option<PathBuf>,
}

/// The SCF energy tolerance at or below which the analytic adjoints are
/// trustworthy.
///
/// The analytic NN parameter adjoints / the analytic force-loss adjoint chains are evaluated AT the converged density, so the
/// density residual propagates linearly into `∂E/∂Δp`. At `1e-8` on a
/// molecule whose loss residuals are `1e-6` the adjoint is still dominated by
/// signal; much looser than that and the gradient is reading the SCF's
/// leftovers. Looser configurations are allowed — they are sometimes what a
/// first exploratory run wants — but they are NAMED, and the run is told to
/// turn on `--verify-gradient`.
const ADJOINT_SCF_TOLERANCE: f64 = 1.0e-8;

// ---------------------------------------------------------------------------
// init
// ---------------------------------------------------------------------------

fn command_init(args: &[String], template: &str, command: &str) -> Result<()> {
    let args = Args::parse(args, &[], &["force"])?;
    let path = args.positional.first().ok_or_else(|| {
        GxtbError::InvalidInput("init needs a path: `init train.toml`".to_string())
    })?;
    let path = Path::new(path);
    if path.exists() && !args.flag("force") {
        return Err(GxtbError::InvalidInput(format!(
            "{} already exists; pass --force to overwrite it",
            path.display()
        )));
    }
    std::fs::write(path, template)
        .map_err(|e| GxtbError::InvalidInput(format!("cannot write {}: {e}", path.display())))?;
    println!("wrote the template config to {}", path.display());
    println!("next:");
    println!("  1. point [data] dataset at your manifest.toml or frames.xyz");
    println!("  2. gxtb-rs-train dataset check --dataset <that path>");
    println!("  3. gxtb-rs-train {command} --config {}", path.display());
    Ok(())
}

/// The commented template `init` writes. Every field the loop reads appears
/// here with its unit and its default.
const TEMPLATE_CONFIG: &str = include_str!("cli_template.toml");

// ---------------------------------------------------------------------------
// train
// ---------------------------------------------------------------------------

/// A batch migration authenticates the old contract reconstructed with ONLY
/// the original batch sizes; changing any other numerical input still fails.
fn verify_resume_contract(
    metadata: &CheckpointMetadata,
    identity: &str,
    previous_identity: Option<&str>,
) -> Result<()> {
    if metadata.get("adam.step").is_none() {
        if previous_identity.is_some() {
            return Err(GxtbError::InvalidInput(
                "settings migration needs an optimizer-state checkpoint".into(),
            ));
        }
        return Ok(());
    }
    if metadata.get("training_contract") != Some(previous_identity.unwrap_or(identity)) {
        return Err(GxtbError::InvalidInput(
            "resume dataset or numerical settings differ from the checkpoint".into(),
        ));
    }
    Ok(())
}

/// Authenticate old optimizer settings while permitting only a monitoring
/// policy change. Data, parameters and SCF remain part of the original hash.
fn schedule_resume_options(
    current: &TrainOptions,
    previous: &TrainOptions,
) -> Result<TrainOptions> {
    let normalize = |options: &TrainOptions| {
        let mut options = options.clone();
        options.steps = 0;
        options.report_every = 0;
        options.parallel_structures = 0;
        options
    };
    let previous = normalize(previous);
    let mut comparison = normalize(current);
    comparison.lr_schedule = previous.lr_schedule.clone();
    comparison.lr_monitor = previous.lr_monitor.clone();
    if contract_options_text(&comparison) != contract_options_text(&previous) {
        return Err(GxtbError::InvalidInput("schedule migration may change only learning-rate monitoring; objective, optimizer and batches must agree".into()));
    }
    Ok(previous)
}

/// Reconstruct the authenticated original contract for a rate-only migration.
/// Monitoring, objective, optimizer representation and batches cannot change.
fn learning_rate_resume_options(
    current: &TrainOptions,
    previous: &TrainOptions,
) -> Result<TrainOptions> {
    let normalize = |options: &TrainOptions| {
        let mut options = options.clone();
        options.steps = 0;
        options.report_every = 0;
        options.parallel_structures = 0;
        options
    };
    let previous = normalize(previous);
    let mut comparison = normalize(current);
    comparison.learning_rate = previous.learning_rate;
    if contract_options_text(&comparison) != contract_options_text(&previous) {
        return Err(GxtbError::InvalidInput("learning-rate migration may change only learning_rate; objective, optimizer, monitoring and batches must agree".into()));
    }
    Ok(previous)
}

fn command_train(args: &[String]) -> Result<()> {
    let args = Args::parse(
        args,
        &[
            "config",
            "resume",
            "resume-batch-frames",
            "resume-batch-reactions",
            "resume-schedule-config",
            "resume-learning-rate-config",
        ],
        &["verify-gradient", "reset-optimizer"],
    )?;
    let reset_optimizer = args.flag("reset-optimizer");
    if reset_optimizer && args.get("resume").is_none() {
        return Err(GxtbError::InvalidInput(
            "--reset-optimizer requires --resume".into(),
        ));
    }
    let previous_batches = match (
        args.get("resume-batch-frames"),
        args.get("resume-batch-reactions"),
    ) {
        (None, None) => None,
        (Some(frames), Some(reactions)) if args.get("resume").is_some() => Some((
            frames
                .parse::<usize>()
                .map_err(|_| GxtbError::InvalidInput("invalid --resume-batch-frames".into()))?,
            reactions
                .parse::<usize>()
                .map_err(|_| GxtbError::InvalidInput("invalid --resume-batch-reactions".into()))?,
        )),
        _ => {
            return Err(GxtbError::InvalidInput(
                "batch changes require --resume and both original batch sizes".into(),
            ));
        }
    };
    if reset_optimizer && previous_batches.is_some() {
        return Err(GxtbError::InvalidInput(
            "--reset-optimizer cannot be combined with a batch-state migration".into(),
        ));
    }
    if args.get("resume-schedule-config").is_some()
        && (args.get("resume").is_none() || reset_optimizer || previous_batches.is_some())
    {
        return Err(GxtbError::InvalidInput("--resume-schedule-config requires --resume and cannot be combined with optimizer reset or batch migration".into()));
    }
    if args.get("resume-learning-rate-config").is_some()
        && (args.get("resume").is_none()
            || reset_optimizer
            || previous_batches.is_some()
            || args.get("resume-schedule-config").is_some())
    {
        return Err(GxtbError::InvalidInput("--resume-learning-rate-config requires --resume and cannot be combined with optimizer reset, batch or schedule migration".into()));
    }
    let config_path = PathBuf::from(args.require("config")?);
    let text = std::fs::read_to_string(&config_path).map_err(|e| {
        GxtbError::InvalidInput(format!("cannot read config {}: {e}", config_path.display()))
    })?;
    // `deny_unknown_fields` everywhere: a typo like `learning_rae` must be an
    // error, not a silently-defaulted hyperparameter that changes the run.
    let config: Config = toml::from_str(&text)
        .map_err(|e| GxtbError::InvalidInput(format!("{}: {e}", config_path.display())))?;

    if config.model.density_head == Some(true) {
        return Err(GxtbError::InvalidInput(
            "[model] density_head is trained by `gxtb-rs-train fit`; `train` has no gradient for it"
                .into(),
        ));
    }

    // Bound overrides are installed BEFORE anything reads the registry, so the
    // parameter lookups and every design §11 adjoint see the same table.
    let overrides: Vec<(String, f64)> = config
        .train
        .bounds
        .iter()
        .map(|(id, bound)| (id.clone(), *bound))
        .collect();
    let echo = registry::install_bound_overrides(&overrides)?;
    for entry in &echo {
        let class = registry::class(entry.id)?;
        println!(
            "bound override: {} {} -> {} ({}). The map stays C-infinity at any width; what \
             changes is how far the network may move the parameter, and the shipped bound \
             encodes a physical guard",
            entry.id, entry.default, entry.configured, class.bound_rationale
        );
    }

    let options = train_options(&config)?;
    let previous_schedule = args
        .get("resume-schedule-config")
        .map(|path| -> Result<TrainOptions> {
            let text = std::fs::read_to_string(path).map_err(|e| {
                GxtbError::InvalidInput(format!("cannot read original schedule config {path}: {e}"))
            })?;
            let previous: Config = toml::from_str(&text)
                .map_err(|e| GxtbError::InvalidInput(format!("{path}: {e}")))?;
            schedule_resume_options(&options, &train_options(&previous)?)
        })
        .transpose()?;
    let previous_rate = args
        .get("resume-learning-rate-config")
        .map(|path| -> Result<TrainOptions> {
            let text = std::fs::read_to_string(path).map_err(|e| {
                GxtbError::InvalidInput(format!(
                    "cannot read original learning-rate config {path}: {e}"
                ))
            })?;
            let previous: Config = toml::from_str(&text)
                .map_err(|e| GxtbError::InvalidInput(format!("{path}: {e}")))?;
            learning_rate_resume_options(&options, &train_options(&previous)?)
        })
        .transpose()?;
    let architecture = architecture_of(&config.model)?;
    let set = config.data.dataset.load()?;
    let report = dataset::check(&set)?;
    print!("{}", report.render());

    let seed = config.model.seed.unwrap_or(2026);
    // The legacy random reaction split shares structures. Independent
    // chemical groups must be partitioned externally and supplied separately.
    let (train_set, validation_set) = if let Some(manifests) = &config.data.validation_dataset {
        if config.data.validation_fraction != 0.0 {
            return Err(GxtbError::InvalidInput(
                "choose validation_dataset OR validation_fraction".into(),
            ));
        }
        let mut held = manifests.load()?;
        dataset::check(&held)?;
        let frames = |set: &TrainingSet| set.samples.iter().any(|sample| sample.is_labeled());
        if held.has_reactions() != set.has_reactions() || frames(&held) != frames(&set) {
            return Err(GxtbError::InvalidInput(
                "training and validation must carry the same kinds (reactions, frames)".into(),
            ));
        }
        // One WTMAD-2 basis for both, so the two losses weigh subsets alike.
        let mut train = set.clone();
        TrainingSet::share_weight_basis(&mut train, &mut held)?;
        (train, held)
    } else {
        set.split(config.data.validation_fraction, seed)
    };
    if set.has_reactions() && config.data.validation_dataset.is_some() {
        println!(
            "gxtb-rs-train: {} training reactions ({} structures) / {} validation reactions ({} structures), separate manifests",
            train_set.reactions.len(),
            train_set.samples.len(),
            validation_set.reactions.len(),
            validation_set.samples.len()
        );
    } else if set.has_reactions() {
        println!(
            "gxtb-rs-train: {} reactions training / {} holdout over {} shared structures, from {}",
            train_set.reactions.len(),
            validation_set.reactions.len(),
            train_set.samples.len(),
            config.data.dataset.describe()
        );
    } else {
        println!(
            "gxtb-rs-train: {} training / {} holdout structures from {}",
            train_set.samples.len(),
            validation_set.samples.len(),
            config.data.dataset.describe()
        );
    }
    let has_holdout = if set.has_reactions() {
        !validation_set.reactions.is_empty()
    } else {
        !validation_set.samples.is_empty()
    };
    if !has_holdout {
        println!(
            "gxtb-rs-train: NO HOLDOUT (validation_fraction = {}). The per-step reports will say \
             `holdout -`; there is no generalization signal in this run",
            config.data.validation_fraction
        );
    } else {
        println!(
            "gxtb-rs-train: holdout evaluated every {} step(s); each pass is one SCF per held-out \
             structure (plus the field CPHF solves when the polarizability term is on)",
            options.eval_every
        );
    }

    let store = ParameterSource::resolve(config.parameters.as_deref().map(Path::new))?.load()?;
    let parameter_identity = format!("{store:?}");
    let calculator = GxtbCalculator::new(store);
    let mut scf_options = GeneratedScfOptions::default();
    if let Some(v) = config.scf.energy_tolerance {
        scf_options.scf.energy_tolerance = v;
    }
    if let Some(v) = config.scf.density_tolerance {
        scf_options.scf.density_tolerance = v;
    }
    if let Some(v) = config.scf.max_cycles {
        scf_options.scf.max_cycles = v;
    }
    if scf_options.scf.energy_tolerance > ADJOINT_SCF_TOLERANCE {
        println!(
            "note: [scf] energy_tolerance = {:.1e} is looser than {:.0e}. The analytic NN parameter adjoints and the analytic force-loss \
             adjoints are evaluated AT the converged density, so the density residual propagates \
             into the gradient. Pass --verify-gradient to measure the analytic column against \
             the exact difference of the loss before spending the run",
            scf_options.scf.energy_tolerance, ADJOINT_SCF_TOLERANCE
        );
    }

    // The model: fresh, or resumed from a checkpoint.
    let (mut model, mut metadata) = match args.get("resume") {
        Some(path) => {
            let (model, metadata) = checkpoint::load_with_metadata(path)?;
            if model.architecture != architecture {
                println!(
                    "note: --resume overrides [model]; the checkpoint's architecture {:?} is \
                     what will be trained",
                    model.architecture
                );
            }
            println!(
                "gxtb-rs-train: loading {path} ({} parameters, metadata: {})",
                model.parameter_count(),
                metadata.summary()
            );
            (model, metadata)
        }
        None => {
            // Default coverage: exactly the elements the training set
            // contains. Claiming more would let the checkpoint speak for
            // elements it has never seen. The covered elements are also the
            // model's SPECIES — each gets its own row of the element-dependent
            // embedding, contraction and skip weights (MACE's z-table).
            let species = match &config.model.covered_elements {
                Some(elements) => elements.clone(),
                None => train_set.elements(),
            };
            if let Some(source_path) = &config.model.grow_from {
                // One rung up the nested ladder: the trained source becomes a
                // sub-model of the configured architecture, so the run starts
                // from the source's predictions rather than from zero.
                let (source, source_metadata) = checkpoint::load_with_metadata(source_path)?;
                let mut grown = source.grow(&architecture, &species, seed)?;
                // Growth keeps the source's coverage (a new species row is not
                // evidence of training). Only an EXPLICIT `covered_elements`
                // enables more outputs, knowingly changing those atoms' shifts.
                if let Some(elements) = &config.model.covered_elements {
                    let mut covered = elements.clone();
                    covered.sort_unstable();
                    covered.dedup();
                    grown.covered_elements = covered;
                }
                let uncovered: Vec<u8> = train_set
                    .elements()
                    .into_iter()
                    .filter(|z| !grown.covered_elements.contains(z))
                    .collect();
                println!(
                    "gxtb-rs-train: grown from {} ({} -> {} parameters, {} source steps); the \
                     grown model predicts what the source predicted",
                    source_path.display(),
                    source.parameter_count(),
                    grown.parameter_count(),
                    source_metadata.get(checkpoint::keys::STEPS).unwrap_or("0"),
                );
                if !uncovered.is_empty() {
                    println!(
                        "note: training-set elements {uncovered:?} are not covered by the grown \
                         model (the source did not cover them); their shifts stay zero unless \
                         [model] covered_elements lists them"
                    );
                }
                let mut metadata = CheckpointMetadata::default();
                metadata.set("grown_from", &source_path.display().to_string());
                (grown, metadata)
            } else {
                let mut architecture = architecture.clone();
                if config.model.avg_neighbors.is_none() {
                    // MACE's avg_num_neighbors: the mean neighbour count of the
                    // TRAINING structures within the cutoff, fixed at creation
                    // and carried by the checkpoint.
                    architecture.avg_neighbors = mean_neighbours(&train_set, architecture.cutoff);
                    println!(
                        "gxtb-rs-train: avg_neighbors = {:.4} (mean over the training structures)",
                        architecture.avg_neighbors
                    );
                }
                (
                    NnModel::with_species(architecture, &species, seed)?,
                    CheckpointMetadata::default(),
                )
            }
        }
    };

    let trained = options.trained_classes_for(&model)?;
    println!("gxtb-rs-train: training classes {trained:?}");
    // Which route each trained class's gradient column takes under THESE loss
    // weights (design §11 (analytic NN parameter adjoints)/the analytic force-loss adjoint), at the model's OWN parameter point on the
    // first structure: the routing depends on it, so reporting it from the
    // configuration alone would claim a route the run does not take.
    let probe_shifts = train_set
        .samples
        .first()
        .map(|sample| model.predict(&sample.molecule))
        .transpose()?;
    let (analytic, difference) = options.gradient_routes(&trained, probe_shifts.as_ref());
    println!("gxtb-rs-train: analytic gradient columns {analytic:?}");
    if difference.is_empty() {
        println!("gxtb-rs-train: no class needs the full-SCF difference");
    } else {
        println!(
            "gxtb-rs-train: full-SCF difference columns {difference:?} (2 SCF solves per SLOT of \
             each, per structure per step). A term without an analytic factor -- dipole, \
             polarizability, magnetizability -- puts every class here"
        );
    }
    println!(
        "gxtb-rs-train: objective {} | normalization {}",
        objective_summary(&options),
        options.normalization.name()
    );
    // Validate normalization before starting any expensive training columns.
    options.objective_options(&train_set)?;
    println!(
        "gxtb-rs-train: loss averaging {} | fixed force scale {:.6e} Eh/bohr | fixed energy scale {:.6e} Eh",
        options.loss_averaging.name(),
        options.force_loss_scale,
        options.reaction_loss_scale
    );
    println!(
        "gxtb-rs-train: Adam denominator {}",
        options.adam_denominator.name()
    );
    if options.loss_averaging == LossAveraging::ForceEnergyMean {
        let sum = options.force_weight + options.reaction_weight;
        println!(
            "gxtb-rs-train: normalized task coefficients force {:.6} energy {:.6}; physical predictions and labels are unchanged",
            options.force_weight / sum,
            options.reaction_weight / sum
        );
    }
    match &options.lr_schedule {
        Some(plan) => println!(
            "gxtb-rs-train: configured base learning rate {:.3e}, reduced on plateau of the {} loss (factor {}, \
             patience {} evaluations, relative threshold {:.1e}, minimum {:.1e}{}); gradient \
             clip {}",
            options.learning_rate,
            if matches!(options.lr_monitor, PlateauMonitor::TrainEma(_)) {
                "training EMA decay"
            } else if has_holdout {
                "HOLDOUT"
            } else {
                "training"
            },
            plan.factor,
            plan.patience,
            plan.threshold,
            plan.min_lr,
            if plan.stop_at_min_lr {
                ", stop at the minimum"
            } else {
                ""
            },
            options.clip_norm
        ),
        None => println!(
            "gxtb-rs-train: configured base learning rate {:.3e}, constant; gradient clip {}",
            options.learning_rate, options.clip_norm
        ),
    }

    if let PlateauMonitor::TrainEma(settings) = &options.lr_monitor {
        println!(
            "gxtb-rs-train: training EMA observes every complete step; span {}, warmup {}, lag {}, cooldown {}; threshold is relative loss decay across the lag; holdout reporting stays independent",
            settings.span, settings.warmup, settings.span, settings.cooldown
        );
    }

    if args.flag("verify-gradient") {
        let check = crate::nn::train::verify_gradient(
            &calculator,
            &train_set,
            &model,
            &scf_options,
            &options,
        )?;
        println!("{}", check.render());
    }

    let mut reset_state = None;
    if reset_optimizer {
        reset_state = Some(super::train::AdamW::reset_with_sampler(
            model.parameter_count(),
            &options,
            &metadata,
        )?);
        let parent_steps = metadata.get(keys::STEPS).unwrap_or("0").to_string();
        let parent_contract = metadata
            .get("training_contract")
            .unwrap_or("unknown")
            .to_string();
        let stale: Vec<String> = metadata
            .entries()
            .into_iter()
            .filter(|(key, _)| {
                key.starts_with("adam.")
                    || key.starts_with("plateau.")
                    || matches!(
                        *key,
                        "best_validation_loss" | "best_validation_step" | "final_loss" | "steps"
                    )
            })
            .map(|(key, _)| key.to_string())
            .collect();
        for key in stale {
            metadata.remove(&key);
        }
        metadata.set(
            "parent_checkpoint",
            args.get("resume").expect("validated resume"),
        );
        metadata.set("parent_steps", &parent_steps);
        metadata.set("parent_training_contract", &parent_contract);
        metadata.set(
            "optimizer_reset",
            "Explicit objective transition; weights and sampler positions retained",
        );
        println!(
            "gxtb-rs-train: optimizer reset after {parent_steps} parent updates; weights and sampler positions retained; old loss metrics discarded"
        );
    }
    let mut best_loss = metadata
        .get_number("best_validation_loss")
        .unwrap_or(f64::INFINITY);
    let best_path = config.output.checkpoint.with_extension("best.gxnn");
    // The run contract identifies parsed references as well as numerical
    // settings. Steps/report cadence may change across a resume.
    let mut contract_options = options.clone();
    contract_options.steps = 0;
    contract_options.report_every = 0;
    // An execution knob: the run's values do not depend on it.
    contract_options.parallel_structures = 0;
    let identity_for = |settings: &TrainOptions| {
        let settings = contract_options_text(settings);
        let contract = format!(
            "{parameter_identity}|{train_set:?}|{validation_set:?}|{settings}|{scf_options:?}|{seed}|{:?}",
            config.train.bounds
        );
        format!(
            "fnv1a64:{:016x}",
            contract
                .bytes()
                .fold(0xcbf29ce484222325u64, |h, b| (h ^ u64::from(b))
                    .wrapping_mul(0x100000001b3))
        )
    };
    let identity = identity_for(&contract_options);
    let previous_identity = previous_batches
        .map(|(frames, reactions)| {
            let mut old_options = contract_options.clone();
            old_options.batch_frames = frames;
            old_options.batch_reactions = reactions;
            identity_for(&old_options)
        })
        .or_else(|| {
            previous_schedule
                .as_ref()
                .or(previous_rate.as_ref())
                .map(identity_for)
        });
    if !reset_optimizer {
        verify_resume_contract(&metadata, &identity, previous_identity.as_deref())?;
    }
    if let Some((frames, reactions)) = previous_batches {
        // Legacy checkpoints encode the sampler position implicitly as
        // step * batch size. Migrate BEFORE restoring the optimizer.
        let step: usize = metadata
            .get("adam.step")
            .unwrap()
            .parse()
            .map_err(|_| GxtbError::InvalidInput("invalid AdamW step".into()))?;
        for (key, batch) in [("sampler.frames", frames), ("sampler.reactions", reactions)] {
            if metadata.get(key).is_none() {
                let position = step
                    .checked_mul(batch)
                    .ok_or_else(|| GxtbError::InvalidInput("sampler position overflow".into()))?;
                metadata.set(key, &position.to_string());
            }
        }
        println!(
            "gxtb-rs-train: resume batch change {frames}/{reactions} -> {}/{}; optimizer and sampler positions retained",
            options.batch_frames, options.batch_reactions
        );
    }
    metadata.set("training_contract", &identity);
    metadata.set("batch_frames", &options.batch_frames.to_string());
    metadata.set("batch_reactions", &options.batch_reactions.to_string());
    metadata.set("loss_averaging", options.loss_averaging.name());
    metadata.set_number("force_loss_scale", options.force_loss_scale);
    metadata.set_number("reaction_loss_scale", options.reaction_loss_scale);
    metadata.set_number("force_task_weight", options.force_weight);
    metadata.set_number("reaction_task_weight", options.reaction_weight);
    let mut optimizer = match reset_state {
        Some(fresh) => fresh,
        None => super::train::AdamW::restore(
            model.parameter_count(),
            previous_schedule
                .as_ref()
                .or(previous_rate.as_ref())
                .unwrap_or(&options),
            &metadata,
        )?,
    };
    if let Some(path) = args.get("resume-schedule-config") {
        optimizer.reset_schedule_state();
        metadata.set("scheduler_migrated_from", path);
        metadata.set(
            "scheduler_parent_contract",
            previous_identity
                .as_deref()
                .expect("authenticated original schedule"),
        );
        println!(
            "gxtb-rs-train: schedule migration authenticated; Adam moments, step, sampler and effective rate retained; monitoring history starts fresh"
        );
    }
    if let Some(path) = args.get("resume-learning-rate-config") {
        let from = optimizer.migrate_learning_rate(options.learning_rate)?;
        metadata.set("learning_rate_migrated_from", path);
        metadata.set(
            "learning_rate_parent_contract",
            previous_identity
                .as_deref()
                .expect("authenticated original learning rate"),
        );
        metadata.set_number("learning_rate_previous_effective", from);
        metadata.set_number("learning_rate_new_effective", options.learning_rate);
        println!(
            "gxtb-rs-train: learning-rate migration authenticated {from:.3e} -> {:.3e}; weights, Adam moments, step and sampler retained; monitoring history starts fresh",
            options.learning_rate
        );
    }
    println!(
        "gxtb-rs-train: effective learning rate {:.3e} after Adam initialization/restoration",
        optimizer.current_learning_rate()
    );
    metadata.remove("adam.first");
    metadata.remove("adam.second");
    let mut save_step = |current: &NnModel,
                         optimizer: &super::train::AdamW,
                         report: &super::train::StepReport|
     -> Result<()> {
        optimizer.store_summary(&mut metadata);
        metadata.set(keys::STEPS, &(report.step + 1).to_string());
        metadata.set_number(keys::FINAL_LOSS, report.loss);
        if let Some(validation) = &report.validation {
            if validation.loss.is_finite() && validation.loss < best_loss {
                best_loss = validation.loss;
                metadata.set_number("best_validation_loss", best_loss);
                metadata.set("best_validation_step", &report.step.to_string());
                save_training_checkpoint(current, optimizer, &metadata, &best_path)?;
            }
        }
        save_training_checkpoint(current, optimizer, &metadata, &config.output.checkpoint)
    };
    let reports = super::train::train_on_with_optimizer(
        &calculator,
        &train_set,
        has_holdout.then_some(&validation_set),
        &mut model,
        &scf_options,
        &options,
        &mut optimizer,
        &mut save_step,
    )?;
    if let (Some(first), Some(last)) = (reports.first(), reports.last()) {
        println!(
            "gxtb-rs-train: loss {:.6e} -> {:.6e} (weighted) over {} steps, a factor of {:.3}",
            first.loss,
            last.loss,
            reports.len(),
            if last.loss > 0.0 {
                first.loss / last.loss
            } else {
                f64::INFINITY
            }
        );
        println!("gxtb-rs-train: final per-term report");
        for term in &last.terms {
            println!(
                "  {:<16} MAD {:.6e} {:<10} contribution {:.6e} ({:.1}% of the loss)",
                term.name,
                term.mad,
                term.unit,
                term.contribution,
                100.0 * term.share
            );
        }
        println!("gxtb-rs-train: saturation at the end of the run");
        print!("{}", last.saturation.render());
        if last.saturation.is_saturated() {
            println!(
                "  WARNING: the run ENDED SATURATED -- {:.1}% of slots are past |u| > {:.2} and \
                 the worst is {:.3} ({}). Those heads have spent {:.1}% of their bound and their \
                 gradient is down to sech^2 = {:.3} of its value at the origin, so they have \
                 largely stopped learning. Widen that class in [train.bounds], or turn on \
                 [train] saturation_penalty",
                100.0 * last.saturation.fraction,
                last.saturation.warn,
                last.saturation.worst,
                last.saturation.worst_class,
                100.0 * last.saturation.worst.tanh(),
                1.0 - last.saturation.worst.tanh().powi(2)
            );
        } else {
            println!(
                "  no class is past |u| > {:.2}; the bounded map is still in its linear regime",
                last.saturation.warn
            );
        }
    }

    // The BEST holdout the run saw, and where. Recorded in the metadata so a
    // checkpoint says whether its last step was also its best one.
    let best = reports
        .iter()
        .filter_map(|report| report.validation.as_ref().map(|v| (v.loss, report.step)))
        .min_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    match (best, reports.last().and_then(|r| r.validation.as_ref())) {
        (Some((best_loss, best_step)), Some(last)) => {
            println!(
                "gxtb-rs-train: holdout {} | best {:.6e} at step {best_step}",
                last.summary(),
                best_loss
            );
            if best_step + 1 != reports.len() {
                println!(
                    "  Best validation checkpoint: {} (last-step checkpoint kept separately)",
                    best_path.display()
                );
            }
        }
        _ => {
            println!(
                "gxtb-rs-train: no holdout was evaluated, so this run carries no generalization \
                 signal"
            );
        }
    }

    if let Some(last) = reports.last() {
        metadata.set_number(keys::FINAL_LOSS, last.loss);
    }
    metadata.set(keys::NORMALIZATION, options.normalization.name());
    metadata.set(keys::DATASET, &config.data.dataset.describe());
    metadata.set(keys::OBJECTIVE, &objective_summary(&options));
    metadata.set(keys::VERSION, crate::VERSION);
    save_training_checkpoint(&model, &optimizer, &metadata, &config.output.checkpoint)?;
    println!(
        "gxtb-rs-train: checkpoint written to {} ({} parameters, {} covered elements)",
        config.output.checkpoint.display(),
        model.parameter_count(),
        model.covered_elements.len()
    );
    if let Some(path) = &config.output.weights {
        optimizer.store(&mut metadata);
        weights::export(&model, &metadata, path)?;
        println!("gxtb-rs-train: weights written to {}", path.display());
    }
    println!(
        "gxtb-rs-train: use it with `gxtb-rs --nn {} <structure.xyz>`",
        config.output.checkpoint.display()
    );
    Ok(())
}

fn save_training_checkpoint(
    model: &NnModel,
    optimizer: &super::train::AdamW,
    metadata: &CheckpointMetadata,
    path: &Path,
) -> Result<()> {
    let temporary = path.with_extension("gxnn.partial");
    optimizer.save_checkpoint(model, metadata, &temporary)?;
    std::fs::rename(&temporary, path)
        .map_err(|e| GxtbError::InvalidInput(format!("checkpoint rename {}: {e}", path.display())))
}

fn objective_summary(options: &TrainOptions) -> String {
    let mut terms = Vec::new();
    let force = match options.force_target {
        crate::nn::train::ForceTarget::Deployed => "deployed_force",
        crate::nn::train::ForceTarget::FixedShift => "fixed_shift_force",
    };
    for (name, weight) in [
        ("energy", options.energy_weight),
        (force, options.force_weight),
        ("dipole", options.dipole_weight),
        ("polarizability", options.polarizability_weight),
        ("magnetizability", options.magnetizability_weight),
        ("reaction", options.reaction_weight),
    ] {
        if weight > 0.0 {
            terms.push(format!("{name}={weight}"));
        }
    }
    terms.join(" ")
}

// Default settings retain the contract text of existing structure-mean runs.
// New objective settings remain explicit in the hash. The historical contract
// uses Debug text, so this omission preserves its established field order.
fn contract_options_text(options: &TrainOptions) -> String {
    let mut text = format!("{options:?}");
    if options.lr_monitor == PlateauMonitor::Auto {
        text = text.replacen("lr_monitor: Auto, ", "", 1);
    }
    if options.adam_denominator == AdamDenominator::Epsilon {
        text = text.replacen("adam_denominator: Epsilon, ", "", 1);
    }
    if options.loss_averaging == LossAveraging::StructureMean
        && options.force_loss_scale == 1.0
        && options.reaction_loss_scale == 1.0
    {
        text.replacen(
            "loss_averaging: StructureMean, force_loss_scale: 1.0, reaction_loss_scale: 1.0, ",
            "",
            1,
        )
    } else {
        text
    }
}

/// The mean number of neighbours within `cutoff` (bohr) per atom over the
/// structures of `set` (at least 1, so a set of isolated atoms still
/// normalizes to a finite sum).
fn mean_neighbours(set: &crate::nn::train::TrainingSet, cutoff: f64) -> f64 {
    let mut atoms = 0usize;
    let mut neighbours = 0usize;
    for sample in &set.samples {
        let positions: Vec<[f64; 3]> = sample
            .molecule
            .atoms()
            .iter()
            .map(|atom| atom.position)
            .collect();
        atoms += positions.len();
        for (i, a) in positions.iter().enumerate() {
            for (j, b) in positions.iter().enumerate() {
                let d2: f64 = (0..3).map(|axis| (a[axis] - b[axis]).powi(2)).sum();
                if i != j && d2 < cutoff * cutoff {
                    neighbours += 1;
                }
            }
        }
    }
    if atoms == 0 {
        return 1.0;
    }
    (neighbours as f64 / atoms as f64).max(1.0)
}

fn architecture_of(model: &ModelSection) -> Result<Architecture> {
    let mut architecture = match model.preset.as_deref() {
        Some(name) => Architecture::named(name)?,
        None => Architecture::lite(),
    };
    if let Some(v) = model.layers {
        architecture.layers = v;
    }
    if let Some(v) = model.lmax {
        let follows_lmax = architecture.hidden_lmax == architecture.lmax;
        architecture.lmax = v;
        if model.hidden_lmax.is_none() {
            architecture.hidden_lmax = if follows_lmax {
                v
            } else {
                architecture.hidden_lmax.min(v)
            };
        }
    }
    if let Some(v) = model.hidden_lmax {
        architecture.hidden_lmax = v;
    }
    if let Some(v) = model.correlation {
        architecture.correlation = v;
    }
    if let Some(v) = model.radial_depth {
        architecture.radial_depth = v;
    }
    if let Some(v) = model.avg_neighbors {
        architecture.avg_neighbors = v;
    }
    if let Some(v) = model.channels {
        architecture.channels = v;
    }
    if let Some(v) = model.radial_basis {
        architecture.radial_basis = v;
    }
    if let Some(v) = model.cutoff_angstrom {
        architecture.cutoff = v * ANGSTROM_TO_BOHR;
    }
    if let Some(v) = model.radial_hidden {
        architecture.radial_hidden = v;
    }
    if let Some(v) = model.readout_hidden {
        architecture.readout_hidden = v;
    }
    if let Some(v) = model.global_heads {
        architecture.global_heads = v;
    }
    if let Some(v) = model.density_head {
        architecture.density_head = v;
    }
    architecture.validate()?;
    Ok(architecture)
}

fn train_options(config: &Config) -> Result<TrainOptions> {
    // `losses` lists the enabled terms (default: energy only) at weight 1.0;
    // the explicit `*_weight` fields override. An unknown loss name is refused
    // loudly — the honest failure — rather than silently dropped.
    let mut weights = BTreeMap::new();
    // The `energy = 1.0` default applies only when the config says nothing at
    // all about the objective. A config that sets `reaction_weight = 1.0` and
    // no `losses` list has told us what it wants; silently adding an energy
    // term on top of it would demand an `energy=` tag on every structure of a
    // reaction dataset, which by construction has none.
    let explicit = [
        config.train.energy_weight,
        config.train.force_weight,
        config.train.dipole_weight,
        config.train.polarizability_weight,
        config.train.magnetizability_weight,
        config.train.reaction_weight,
    ]
    .iter()
    .any(Option::is_some);
    match &config.train.losses {
        None if !explicit => {
            weights.insert("energy", 1.0);
        }
        None => {}
        Some(losses) => {
            if losses.is_empty() {
                return Err(GxtbError::InvalidInput(
                    "losses = [] trains on nothing; list at least one of energy / force / \
                     dipole / polarizability / magnetizability / reaction, or drop the key"
                        .to_string(),
                ));
            }
            for loss in losses {
                let name = match loss.as_str() {
                    "energy" => "energy",
                    "force" | "forces" => "force",
                    "dipole" => "dipole",
                    "polarizability" => "polarizability",
                    "magnetizability" => "magnetizability",
                    "reaction" | "reactions" => "reaction",
                    other => {
                        return Err(GxtbError::InvalidInput(format!(
                            "unknown loss '{other}'; implemented: energy, force, dipole, \
                             polarizability, magnetizability, reaction"
                        )));
                    }
                };
                weights.insert(name, 1.0);
            }
        }
    }
    let defaults = TrainOptions::default();
    let pick = |name: &str, explicit: Option<f64>| -> f64 {
        explicit.unwrap_or_else(|| weights.get(name).copied().unwrap_or(0.0))
    };
    let schedule_keys = [
        ("lr_patience", config.train.lr_patience.is_some()),
        ("lr_factor", config.train.lr_factor.is_some()),
        ("lr_min", config.train.lr_min.is_some()),
        ("lr_threshold", config.train.lr_threshold.is_some()),
        ("stop_at_min_lr", config.train.stop_at_min_lr.is_some()),
    ];
    let lr_schedule = match config.train.lr_schedule.as_deref().unwrap_or("plateau") {
        "plateau" => {
            let base = defaults.lr_schedule.clone().unwrap_or_default();
            let plan = crate::nn::train::PlateauSchedule {
                factor: config.train.lr_factor.unwrap_or(base.factor),
                patience: config.train.lr_patience.unwrap_or(base.patience),
                threshold: config.train.lr_threshold.unwrap_or(base.threshold),
                min_lr: config.train.lr_min.unwrap_or(base.min_lr),
                stop_at_min_lr: config.train.stop_at_min_lr.unwrap_or(base.stop_at_min_lr),
            };
            plan.validate()?;
            Some(plan)
        }
        "constant" => {
            // A schedule parameter next to a constant rate is a contradiction,
            // not a no-op to ignore.
            if let Some((key, _)) = schedule_keys.iter().find(|(_, set)| *set) {
                return Err(GxtbError::InvalidInput(format!(
                    "[train] {key} is set but lr_schedule = \"constant\"; remove it or use \
                     lr_schedule = \"plateau\""
                )));
            }
            None
        }
        other => {
            return Err(GxtbError::InvalidInput(format!(
                "unknown lr_schedule '{other}'; implemented: plateau, constant"
            )));
        }
    };
    let ema_fields = config.train.lr_ema_span.is_some()
        || config.train.lr_ema_warmup.is_some()
        || config.train.lr_ema_cooldown.is_some();
    let lr_monitor = match config.train.lr_monitor.as_deref().unwrap_or("auto") {
        "auto" if !ema_fields => PlateauMonitor::Auto,
        "auto" => {
            return Err(GxtbError::InvalidInput(
                "lr_ema options require lr_monitor = \"train_ema\"".into(),
            ));
        }
        "train_ema" if lr_schedule.is_some() => {
            let defaults = TrainEmaOptions::default();
            let settings = TrainEmaOptions {
                span: config.train.lr_ema_span.unwrap_or(defaults.span),
                warmup: config.train.lr_ema_warmup.unwrap_or(defaults.warmup),
                cooldown: config.train.lr_ema_cooldown.unwrap_or(defaults.cooldown),
            };
            settings.validate()?;
            PlateauMonitor::TrainEma(settings)
        }
        "train_ema" => {
            return Err(GxtbError::InvalidInput(
                "train_ema monitoring requires lr_schedule = \"plateau\"".into(),
            ));
        }
        other => {
            return Err(GxtbError::InvalidInput(format!(
                "unknown lr_monitor '{other}'; implemented: auto, train_ema"
            )));
        }
    };
    Ok(TrainOptions {
        classes: config.train.classes.clone().unwrap_or_default(),
        steps: config.train.steps.unwrap_or(defaults.steps),
        learning_rate: config.train.learning_rate.unwrap_or(defaults.learning_rate),
        weight_decay: config.train.weight_decay.unwrap_or(defaults.weight_decay),
        adam_denominator: match &config.train.adam_denominator {
            Some(name) => AdamDenominator::parse(name)?,
            None => defaults.adam_denominator,
        },
        clip_norm: config.train.clip_norm.unwrap_or(defaults.clip_norm),
        lr_schedule,
        lr_monitor,
        seed: config.model.seed.unwrap_or(defaults.seed),
        adjoint_fraction: defaults.adjoint_fraction,
        energy_weight: pick("energy", config.train.energy_weight),
        force_weight: pick("force", config.train.force_weight),
        force_target: match &config.train.force_target {
            Some(name) => crate::nn::train::ForceTarget::parse(name)?,
            None => defaults.force_target,
        },
        dipole_weight: pick("dipole", config.train.dipole_weight),
        polarizability_weight: pick("polarizability", config.train.polarizability_weight),
        magnetizability_weight: pick("magnetizability", config.train.magnetizability_weight),
        reaction_weight: pick("reaction", config.train.reaction_weight),
        normalization: match &config.train.normalization {
            Some(name) => Normalization::parse(name)?,
            None => defaults.normalization,
        },
        loss_averaging: match &config.train.loss_averaging {
            Some(name) => LossAveraging::parse(name)?,
            None => defaults.loss_averaging,
        },
        force_loss_scale: config
            .train
            .force_loss_scale
            .unwrap_or(defaults.force_loss_scale),
        reaction_loss_scale: config
            .train
            .reaction_loss_scale
            .unwrap_or(defaults.reaction_loss_scale),
        saturation_penalty: config
            .train
            .saturation_penalty
            .unwrap_or(defaults.saturation_penalty),
        saturation_warn: config
            .train
            .saturation_warn
            .unwrap_or(defaults.saturation_warn),
        report_every: config.train.report_every.unwrap_or(defaults.report_every),
        eval_every: config.train.eval_every.unwrap_or(defaults.eval_every),
        batch_frames: config.train.batch_frames.unwrap_or(defaults.batch_frames),
        batch_reactions: config
            .train
            .batch_reactions
            .unwrap_or(defaults.batch_reactions),
        parallel_structures: config
            .train
            .parallel_structures
            .unwrap_or(defaults.parallel_structures),
    })
}

// ---------------------------------------------------------------------------
// eval
// ---------------------------------------------------------------------------

fn command_eval(args: &[String]) -> Result<()> {
    let args = Args::parse(
        args,
        &["model", "dataset", "params", "scf-energy-tol", "report"],
        &["baseline"],
    )?;
    let mut set = load_dataset(args.require("dataset")?)?;
    if args.get("report").is_some() && !set.has_reactions() {
        return Err(GxtbError::InvalidInput(
            "--report writes the rows of a reaction dataset; this one has none".into(),
        ));
    }
    let store = ParameterSource::resolve(args.get("params").map(Path::new))?.load()?;
    let calculator = GxtbCalculator::new(store);
    let mut scf_options = GeneratedScfOptions::default();
    if let Some(value) = args.number("scf-energy-tol")? {
        scf_options.scf.energy_tolerance = value;
    }
    let (model, metadata) = checkpoint::load_with_metadata(args.require("model")?)?;
    println!(
        "gxtb-rs-train eval: model {} ({} parameters, elements {:?}), metadata: {}",
        args.require("model")?,
        model.parameter_count(),
        model.covered_elements,
        metadata.summary()
    );
    let report = dataset::check(&set)?;
    print!("{}", report.render());

    // Every term the dataset can score, at weight 1, so `evaluate_sample`
    // computes what is present and nothing else.
    let mut options = TrainOptions {
        energy_weight: 0.0,
        force_weight: 0.0,
        dipole_weight: 0.0,
        polarizability_weight: 0.0,
        magnetizability_weight: 0.0,
        reaction_weight: 0.0,
        ..TrainOptions::default()
    };
    let all = |pick: fn(&crate::nn::train::Sample) -> bool| set.samples.iter().all(pick);
    if !set.has_reactions() && all(|s| s.energy.is_some()) {
        options.energy_weight = 1.0;
    }
    if all(|s| s.forces.is_some()) {
        options.force_weight = 1.0;
    }
    if all(|s| s.dipole.is_some()) {
        options.dipole_weight = 1.0;
    }
    if all(|s| s.polarizability.is_some()) {
        options.polarizability_weight = 1.0;
    }
    if all(|s| s.magnetizability.is_some()) {
        options.magnetizability_weight = 1.0;
    }

    let zeros = |sample: &crate::nn::train::Sample| {
        crate::nn::shifts::NnParameterShifts::zeros(
            sample.molecule.len(),
            crate::nn::model::SHELLS_PER_ATOM,
        )
    };
    // One structure per task; the sums below run in the order of the dataset.
    let evaluated: Vec<_> = set
        .samples
        .par_iter()
        .map(|sample| {
            crate::nn::train::evaluate_model_sample(
                &calculator,
                sample,
                &model,
                &scf_options,
                &options,
            )
            .and_then(|with_model| {
                let zero = zeros(sample);
                let baseline = evaluate_sample(&calculator, sample, &scf_options, &options, &zero)?;
                Ok((with_model, baseline))
            })
        })
        .collect();
    let mut energies_model = Vec::with_capacity(set.samples.len());
    let mut energies_baseline = Vec::with_capacity(set.samples.len());
    let mut model_terms: BTreeMap<&str, (usize, f64)> = BTreeMap::new();
    let mut baseline_terms: BTreeMap<&str, (usize, f64)> = BTreeMap::new();
    let mut failed = Vec::new();
    for (index, (sample, result)) in set.samples.iter().zip(evaluated).enumerate() {
        match result {
            Ok((with_model, baseline)) => {
                accumulate_terms(sample, &with_model, &options, &mut model_terms);
                accumulate_terms(sample, &baseline, &options, &mut baseline_terms);
                energies_model.push(with_model.energy);
                energies_baseline.push(baseline.energy);
            }
            Err(error) if is_convergence_failure(&error) => {
                println!("  LEFT OUT, not converged: {}", sample.label);
                failed.push(index);
                energies_model.push(f64::NAN);
                energies_baseline.push(f64::NAN);
            }
            Err(error) => return Err(error),
        }
    }
    if !failed.is_empty() {
        let dropped = leave_out(&mut set, &failed);
        println!(
            "  {} of {} structures did not converge; they and {} reactions are in no number below",
            failed.len(),
            set.samples.len(),
            dropped
        );
    }
    if let Some(path) = args.get("report") {
        write_reaction_report(Path::new(path), &set, &energies_model, &energies_baseline)?;
    }

    if model_terms.is_empty() {
        println!(
            "  per-structure references: none, so there is no per-term MAD. A reaction dataset \
             scores through WTMAD-2 below"
        );
    } else {
        println!("  per-term mean absolute deviation (model vs baseline g-xTB):");
    }
    for (name, unit) in [
        ("energy", "Eh/atom"),
        ("force", "Eh/bohr"),
        ("dipole", "a.u."),
        ("polarizability", "a.u."),
        ("magnetizability", "a.u."),
    ] {
        let Some((count, sum)) = model_terms.get(name) else {
            continue;
        };
        let (_, base_sum) = baseline_terms.get(name).copied().unwrap_or((0, 0.0));
        println!(
            "    {name:<16} {:.6e} {unit:<10} (baseline {:.6e}) over {count} structures",
            sum / *count as f64,
            base_sum / *count as f64
        );
    }

    if set.has_reactions() {
        for (label, energies) in [("model", &energies_model), ("baseline", &energies_baseline)] {
            let grouped = dataset::predicted_by_subset(&set, energies)?;
            let entries: Vec<SubsetEnergies<'_>> = grouped
                .iter()
                .filter(|(_, reference, _)| !reference.is_empty())
                .map(|(name, reference, predicted)| SubsetEnergies {
                    name: name.as_str(),
                    reference: reference.as_slice(),
                    predicted: Some(predicted.as_slice()),
                })
                .collect();
            let report = wtmad2(&entries)?;
            println!("  WTMAD-2, {label}:");
            print!("{}", report.render());
        }
    }
    Ok(())
}

/// Take out every reaction that needs one of the structures `failed`; how many.
fn leave_out(set: &mut TrainingSet, failed: &[usize]) -> usize {
    let before = set.reactions.len();
    set.reactions
        .retain(|r| r.terms.iter().all(|(k, _)| !failed.contains(k)));
    before - set.reactions.len()
}

/// One line per reaction: its errors with the model and without it, kcal/mol.
fn write_reaction_report(
    path: &Path,
    set: &TrainingSet,
    with_model: &[f64],
    baseline: &[f64],
) -> Result<()> {
    let quoted = |text: &str| text.replace([',', '"', '\n'], "_");
    let mut text = String::from("subset,row,atoms,reference,gxtb_error,nn_error\n");
    for reaction in &set.reactions {
        let error = |energies: &[f64]| {
            let sum: f64 = reaction
                .terms
                .iter()
                .map(|&(k, c)| f64::from(c) * energies[k])
                .sum();
            dataset::kcal(sum - reaction.reference)
        };
        let atoms = reaction
            .terms
            .iter()
            .map(|&(k, _)| set.samples[k].molecule.len())
            .max();
        text.push_str(&format!(
            "{},{},{},{:.8},{:.8},{:.8}\n",
            quoted(&set.subsets[reaction.subset].name),
            quoted(&reaction.label),
            atoms.unwrap_or(0),
            dataset::kcal(reaction.reference),
            error(baseline),
            error(with_model)
        ));
    }
    std::fs::write(path, text)
        .map_err(|e| GxtbError::InvalidInput(format!("cannot write {}: {e}", path.display())))
}

fn accumulate_terms(
    sample: &crate::nn::train::Sample,
    values: &crate::nn::train::SampleValues,
    options: &TrainOptions,
    into: &mut BTreeMap<&'static str, (usize, f64)>,
) {
    let atoms = sample.molecule.len() as f64;
    if options.energy_weight > 0.0
        && let Some(reference) = sample.energy
    {
        let entry = into.entry("energy").or_insert((0, 0.0));
        entry.0 += 1;
        entry.1 += ((values.energy - reference) / atoms).abs();
    }
    if options.force_weight > 0.0
        && let Some(reference) = &sample.forces
    {
        let mut sum = 0.0;
        for (atom, wanted) in reference.iter().enumerate() {
            for axis in 0..3 {
                sum += (-values.gradient[3 * atom + axis] - wanted[axis]).abs();
            }
        }
        let entry = into.entry("force").or_insert((0, 0.0));
        entry.0 += 1;
        entry.1 += sum / (3.0 * atoms);
    }
    // A periodic frame has no length-gauge dipole at all (`values.dipole` is
    // `None`), and the loss itself refuses that case by name; this residual
    // report skips it rather than inventing a zero.
    if options.dipole_weight > 0.0
        && let Some(reference) = sample.dipole
        && let Some(computed) = values.dipole
    {
        let mut sum = 0.0;
        for axis in 0..3 {
            let difference = computed[axis] - reference[axis];
            sum += difference * difference;
        }
        let entry = into.entry("dipole").or_insert((0, 0.0));
        entry.0 += 1;
        entry.1 += sum.sqrt();
    }
    for (name, computed, reference) in [
        (
            "polarizability",
            values.polarizability,
            sample.polarizability,
        ),
        (
            "magnetizability",
            values.magnetizability,
            sample.magnetizability,
        ),
    ] {
        if let (Some(computed), Some(reference)) = (computed, reference) {
            let mut sum = 0.0;
            for row in 0..3 {
                for column in 0..3 {
                    let difference = computed[row][column] - reference[row][column];
                    sum += difference * difference;
                }
            }
            let entry = into.entry(name).or_insert((0, 0.0));
            entry.0 += 1;
            entry.1 += sum.sqrt();
        }
    }
}

// ---------------------------------------------------------------------------
// dataset
// ---------------------------------------------------------------------------

fn command_dataset(args: &[String]) -> Result<()> {
    let Some(sub) = args.first().map(String::as_str) else {
        return Err(GxtbError::InvalidInput(
            "dataset needs a subcommand: check or build".to_string(),
        ));
    };
    match sub {
        "check" => {
            let args = Args::parse(&args[1..], &["dataset"], &[])?;
            let set = load_dataset(args.require("dataset")?)?;
            let report = dataset::check(&set)?;
            print!("{}", report.render());
            println!("dataset check: OK");
            Ok(())
        }
        "build" => command_dataset_build(&args[1..]),
        other => Err(GxtbError::InvalidInput(format!(
            "unknown dataset subcommand '{other}'; implemented: check, build"
        ))),
    }
}

fn command_dataset_build(args: &[String]) -> Result<()> {
    let Some(shape) = args.first().map(String::as_str) else {
        return Err(GxtbError::InvalidInput(
            "dataset build needs a shape: frames or reactions".to_string(),
        ));
    };
    match shape {
        "frames" => {
            let args = Args::parse(
                &args[1..],
                &["extxyz", "xyz-dir", "energies", "out", "name", "unit"],
                &[],
            )?;
            let out = args.require("out")?;
            let name = args.get("name").unwrap_or("dataset");
            let manifest = match (args.get("extxyz"), args.get("xyz-dir")) {
                (Some(file), None) => dataset::build_frames_from_extxyz(file, out, name)?,
                (None, Some(directory)) => {
                    let energies = args.require("energies").map_err(|_| {
                        GxtbError::InvalidInput(
                            "--xyz-dir needs --energies <csv> (`system,energy` rows); a \
                             directory of structures carries no references"
                                .to_string(),
                        )
                    })?;
                    dataset::build_frames_from_xyz_dir(
                        directory,
                        energies,
                        out,
                        name,
                        unit_of(&args)?,
                    )?
                }
                _ => {
                    return Err(GxtbError::InvalidInput(
                        "dataset build frames takes exactly one of --extxyz <file> and \
                         --xyz-dir <dir>"
                            .to_string(),
                    ));
                }
            };
            report_built(&manifest)
        }
        "reactions" => {
            let args = Args::parse(
                &args[1..],
                &["xyz-dir", "reactions", "out", "name", "subset", "unit"],
                &[],
            )?;
            let manifest = dataset::build_reactions(
                args.require("xyz-dir")?,
                args.require("reactions")?,
                args.require("out")?,
                args.get("name").unwrap_or("dataset"),
                args.require("subset")?,
                unit_of(&args)?,
            )?;
            report_built(&manifest)
        }
        other => Err(GxtbError::InvalidInput(format!(
            "unknown shape '{other}'; implemented: frames, reactions"
        ))),
    }
}

fn report_built(manifest: &Path) -> Result<()> {
    println!("wrote {}", manifest.display());
    // Built, then immediately validated: a builder that emits something the
    // loader cannot read is the failure this catches.
    let set = dataset::load(manifest)?;
    let report = dataset::check(&set)?;
    print!("{}", report.render());
    println!("dataset check: OK");
    Ok(())
}

// ---------------------------------------------------------------------------
// export / import / shifts
// ---------------------------------------------------------------------------

fn command_export(args: &[String]) -> Result<()> {
    let args = Args::parse(args, &["model", "out"], &[])?;
    let (model, metadata) = checkpoint::load_with_metadata(args.require("model")?)?;
    weights::export(&model, &metadata, args.require("out")?)?;
    println!(
        "wrote {} ({} parameters in {} named tensors, {} covered elements, metadata: {})",
        args.require("out")?,
        model.parameter_count(),
        model.tensor_layout().len(),
        model.covered_elements.len(),
        metadata.summary()
    );
    Ok(())
}

fn command_import(args: &[String]) -> Result<()> {
    let args = Args::parse(args, &["weights", "out"], &[])?;
    let (model, metadata) = weights::import(args.require("weights")?)?;
    checkpoint::save_with_metadata(&model, &metadata, args.require("out")?)?;
    println!(
        "wrote {} ({} parameters, {} covered elements, metadata: {})",
        args.require("out")?,
        model.parameter_count(),
        model.covered_elements.len(),
        metadata.summary()
    );
    Ok(())
}

fn command_compact(args: &[String]) -> Result<()> {
    let args = Args::parse(args, &["model", "out"], &[])?;
    let source = args.require("model")?;
    let target = args.require("out")?;
    let (model, metadata) = checkpoint::load_with_metadata(source)?;
    checkpoint::save_compact(&model, &metadata, target)?;
    let size = |path: &str| std::fs::metadata(path).map_or(0, |m| m.len());
    println!(
        "wrote {target}: {} parameters in single precision, {} bytes (was {})",
        model.parameter_count(),
        size(target),
        size(source)
    );
    Ok(())
}

fn command_shifts(args: &[String]) -> Result<()> {
    let args = Args::parse(args, &["model", "params"], &[])?;
    let path = args.positional.first().ok_or_else(|| {
        GxtbError::InvalidInput(
            "shifts needs a structure: `shifts --model m.gxnn water.xyz`".to_string(),
        )
    })?;
    let molecule = Molecule::from_xyz_file(path, CoordinateUnit::Angstrom)?;
    let (model, metadata) = checkpoint::load_with_metadata(args.require("model")?)?;
    let shifts = model.predict(&molecule)?;
    println!(
        "{} atoms from {path}; model metadata: {}",
        molecule.len(),
        metadata.summary()
    );
    println!(
        "  u = c*x/s is the tanh argument (c = {:.0e}); B(x) = s*tanh(u) is the shift, and \
         |B|/s = tanh(|u|) is the fraction of the bound spent",
        crate::nn::bound::INNER_SCALE
    );
    println!(
        "  {:<24} {:>5} {:>6}  {:>14} {:>14} {:>10} {:>9} {:>8}",
        "class", "atom", "shell", "raw x", "B(x)", "bound s", "u", "|B|/s"
    );
    for entry in registry::implemented_classes() {
        let Some(values) = shifts.raw(entry.id) else {
            continue;
        };
        for (slot, &x) in values.iter().enumerate() {
            // A GLOBAL class is one value per structure: its atom column is
            // `all` and its shell column the slot.
            let (atom, shell) = match entry.layout {
                crate::nn::registry::Layout::Atom => (Some(slot), None),
                crate::nn::registry::Layout::AtomShell => (
                    Some(slot / crate::nn::model::SHELLS_PER_ATOM),
                    Some(slot % crate::nn::model::SHELLS_PER_ATOM),
                ),
                crate::nn::registry::Layout::Global(_) => (None, Some(slot)),
            };
            if atom.is_some_and(|atom| atom >= molecule.len()) {
                continue;
            }
            let shift = crate::nn::bound::bounded_shift(x, entry.bound);
            let u = crate::nn::bound::INNER_SCALE * x / entry.bound;
            println!(
                "  {:<24} {:>5} {:>6}  {:>14.6e} {:>14.6e} {:>10.4} {:>9.4} {:>8.4}",
                entry.id,
                atom.map(|a| a.to_string())
                    .unwrap_or_else(|| "all".to_string()),
                shell
                    .map(|s| s.to_string())
                    .unwrap_or_else(|| "-".to_string()),
                x,
                shift,
                entry.bound,
                u,
                u.abs().tanh()
            );
        }
    }
    if model.has_density_head() {
        println!(
            "  density head: a correction of at most {} Eh per atom that depends on the charges \
             and spins of the SCF; run gxtb-rs --nn to see its value",
            crate::nn::density::DENSITY_BOUND
        );
    }
    let saturation =
        crate::nn::train::saturation_of(&shifts, crate::nn::train::DEFAULT_SATURATION_WARN);
    println!("  {}", saturation.summary());
    print!("{}", saturation.render());
    Ok(())
}

#[cfg(test)]
mod tests;
