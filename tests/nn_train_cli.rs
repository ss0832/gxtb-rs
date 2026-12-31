// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! `gxtb-rs-train`, every command, as a user runs it.
//!
//! The references of the data are the baseline's own values plus known offsets,
//! so what `eval` must print is known without asking the program.

use std::path::{Path, PathBuf};
use std::process::Command;

use gxtb_rs::calculator::GxtbCalculator;
use gxtb_rs::integrals::GeneratedScfOptions;
use gxtb_rs::molecule::{CoordinateUnit, Molecule};
use gxtb_rs::nn::{
    Architecture, NnModel, NnParameterShifts,
    checkpoint::{self, CheckpointMetadata},
    train::{Sample, SampleValues, TrainOptions, evaluate_sample},
};
use gxtb_rs::parameters::ParameterStore;

const KCAL: f64 = 627.509_474_063_1;
/// H₂ at two lengths, Å.
const LENGTHS: [f64; 2] = [0.70, 0.82];

struct Work(PathBuf);

impl Work {
    fn new(name: &str) -> Self {
        let path =
            std::env::temp_dir().join(format!("gxtb-train-cli-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir_all(&path).expect("directory");
        Self(path)
    }
    fn path(&self, name: &str) -> String {
        self.0.join(name).display().to_string()
    }
    fn write(&self, name: &str, text: &str) -> String {
        std::fs::write(self.0.join(name), text).expect("file");
        self.path(name)
    }
}

impl Drop for Work {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn run(args: &[&str]) -> (bool, String, String) {
    let output = Command::new(env!("CARGO_BIN_EXE_gxtb-rs-train"))
        .args(args)
        .output()
        .expect("process");
    (
        output.status.success(),
        String::from_utf8_lossy(&output.stdout).into_owned(),
        String::from_utf8_lossy(&output.stderr).into_owned(),
    )
}

fn succeeds(args: &[&str]) -> String {
    let (ok, out, err) = run(args);
    assert!(ok, "{args:?} failed:\n{out}\n{err}");
    out
}

/// The command must fail, and its message must name the cause.
fn refuses(args: &[&str], cause: &str) {
    let (ok, out, err) = run(args);
    assert!(!ok, "{args:?} was accepted:\n{out}");
    assert!(
        err.contains(cause),
        "{args:?}: the message does not name '{cause}':\n{err}"
    );
}

/// The deviation that `eval` prints for the term `label`.
fn number(text: &str, label: &str) -> f64 {
    text.split("per-term mean absolute deviation")
        .nth(1)
        .unwrap_or(text)
        .lines()
        .find_map(|line| line.trim_start().strip_prefix(label))
        .and_then(|rest| rest.split_whitespace().next())
        .and_then(|field| field.parse().ok())
        .unwrap_or_else(|| panic!("no '{label}' in\n{text}"))
}

fn xyz(length: f64) -> String {
    format!("2\ncharge=0 multiplicity=1\nH 0.0 0.0 0.0\nH 0.0 0.0 {length}\n")
}

fn baseline(length: f64) -> SampleValues {
    let molecule = Molecule::from_xyz_str(&xyz(length), CoordinateUnit::Angstrom).expect("H2");
    let options = TrainOptions {
        energy_weight: 1.0,
        force_weight: 1.0,
        dipole_weight: 1.0,
        polarizability_weight: 1.0,
        ..TrainOptions::default()
    };
    let zeros = NnParameterShifts::zeros(2, gxtb_rs::nn::model::SHELLS_PER_ATOM);
    let store = ParameterStore::from_path("data/parameters").expect("parameters");
    let mut scf = GeneratedScfOptions::default();
    scf.scf.energy_tolerance = 1.0e-10;
    evaluate_sample(
        &GxtbCalculator::new(store),
        &Sample {
            molecule,
            energy: Some(0.0),
            forces: Some(vec![[0.0; 3]; 2]),
            dipole: Some([0.0; 3]),
            polarizability: Some([[0.0; 3]; 3]),
            magnetizability: None,
            label: "H2".into(),
        },
        &scf,
        &options,
        &zeros,
    )
    .expect("baseline")
}

/// Frames whose references are off by 4 mEh in the energy, 1 mEh/bohr in every
/// force component, a dipole of length 0.05 and 0.3 on the diagonal of the
/// polarizability. `sign` turns the energy offset.
fn frames(properties: bool) -> String {
    let mut text = String::new();
    for length in LENGTHS {
        let b = baseline(length);
        let mut comment = format!("energy={:.12} charge=0 multiplicity=1", b.energy + 0.004);
        if properties {
            let d = b.dipole.expect("dipole");
            let a = b.polarizability.expect("polarizability");
            comment += &format!(
                " dipole=\"{} {} {}\" polarizability=\"{} {} {} {} {} {}\"",
                d[0] + 0.03,
                d[1] + 0.04,
                d[2],
                a[0][0] + 0.3,
                a[1][1] + 0.3,
                a[2][2] + 0.3,
                a[0][1],
                a[0][2],
                a[1][2]
            );
        }
        text += &format!("2\n{comment}\n");
        for atom in 0..2 {
            let f: Vec<String> = (0..3)
                .map(|k| format!("{:.12}", -b.gradient[3 * atom + k] + 0.001))
                .collect();
            text += &format!("H 0.0 0.0 {} {}\n", length * atom as f64, f.join(" "));
        }
    }
    text
}

/// A model that has not been trained: its heads are zero.
fn silent(work: &Work) -> String {
    let architecture = Architecture {
        channels: 4,
        layers: 1,
        hidden_lmax: 0,
        global_heads: false,
        ..Architecture::lite()
    };
    let model = NnModel::with_species(architecture, &[1], 3).expect("model");
    let path = work.path("silent.gxnn");
    checkpoint::save_with_metadata(&model, &CheckpointMetadata::default(), &path).expect("save");
    path
}

const TINY: &str =
    "[model]\nlayers = 1\nchannels = 4\nhidden_lmax = 0\nglobal_heads = false\nseed = 4\n";

fn config(work: &Work, name: &str, data: &str, train: &str, checkpoint: &str) -> String {
    work.write(
        name,
        &format!(
            "parameters = \"data/parameters\"\n[data]\n{data}\n{TINY}\n[train]\n{train}\n\
             [scf]\nenergy_tolerance = 1e-10\n[output]\ncheckpoint = \"{checkpoint}\"\n"
        ),
    )
}

#[test]
fn help_version_and_unknown_commands() {
    for flag in ["--help", "-h", "help"] {
        let text = succeeds(&[flag]);
        for command in [
            "init",
            "init-fit",
            "train",
            "fit",
            "eval",
            "dataset check",
            "dataset build",
            "export",
            "import",
            "compact",
            "shifts",
        ] {
            assert!(
                text.contains(&format!("gxtb-rs-train {command}")),
                "{command} is not in the help"
            );
        }
    }
    assert!(succeeds(&["--version"]).contains(env!("CARGO_PKG_VERSION")));
    refuses(&["trian"], "unknown command 'trian'");
    refuses(&["eval", "--modle", "x"], "unknown option '--modle'");
    refuses(&["eval", "--model"], "--model requires a value");
    refuses(&["eval", "--model", "x"], "--dataset is required");
}

#[test]
fn init_writes_a_template_and_does_not_overwrite_a_file() {
    let work = Work::new("init");
    for (command, next) in [("init", "train --config"), ("init-fit", "fit --config")] {
        let path = work.path(&format!("{command}.toml"));
        assert!(succeeds(&[command, &path]).contains(next));
        let template = std::fs::read_to_string(&path).expect("template");
        assert!(template.contains("[data]") && template.contains("[output]"));
        std::fs::write(&path, "mine").expect("write");
        refuses(&[command, &path], "already exists");
        assert_eq!(std::fs::read_to_string(&path).expect("file"), "mine");
        succeeds(&[command, &path, "--force"]);
        assert_eq!(std::fs::read_to_string(&path).expect("file"), template);
    }
    refuses(&["init"], "needs a path");
}

#[test]
fn frames_are_built_checked_and_scored_with_their_known_offsets() {
    let work = Work::new("frames");
    let source = work.write("all.xyz", &frames(true));
    let out = work.path("set");
    let text = succeeds(&[
        "dataset", "build", "frames", "--extxyz", &source, "--out", &out, "--name", "h2",
    ]);
    assert!(
        text.contains("2 structures") && text.contains("dataset check: OK"),
        "{text}"
    );
    let manifest = format!("{out}/manifest.toml");
    let model = silent(&work);
    // The manifest and the bare file hold the same data.
    for data in [&manifest, &source] {
        assert!(succeeds(&["dataset", "check", "--dataset", data]).contains("dataset check: OK"));
        let text = succeeds(&[
            "eval",
            "--model",
            &model,
            "--dataset",
            data,
            "--params",
            "data/parameters",
            "--scf-energy-tol",
            "1e-10",
        ]);
        for (term, expected) in [
            ("energy", 0.004 / 2.0),
            ("force", 0.001),
            ("dipole", 0.05),
            ("polarizability", 0.3 * 3f64.sqrt()),
        ] {
            let value = number(&text, term);
            assert!(
                (value - expected).abs() < 1e-3 * expected,
                "{term}: {value} instead of {expected}\n{text}"
            );
        }
        assert!(
            !text.contains("magnetizability"),
            "a term without references was scored:\n{text}"
        );
    }
}

#[test]
fn a_directory_of_structures_needs_an_energy_for_each() {
    let work = Work::new("directory");
    std::fs::create_dir(work.0.join("xyz")).expect("directory");
    let b = baseline(LENGTHS[0]).energy;
    work.write("xyz/a.xyz", &xyz(LENGTHS[0]));
    let (dir, out) = (work.path("xyz"), work.path("set"));
    let energies = work.write(
        "e.csv",
        &format!("system,energy\na,{:.10}\n", (b + 0.004) * KCAL),
    );
    let build = |extra: &[&str]| -> Vec<String> {
        [
            "dataset",
            "build",
            "frames",
            "--xyz-dir",
            &dir,
            "--out",
            &out,
        ]
        .iter()
        .chain(extra)
        .map(|s| s.to_string())
        .collect()
    };
    let call = |extra: &[&str]| -> Vec<String> { build(extra) };
    let args = call(&["--energies", &energies, "--unit", "kcal/mol"]);
    succeeds(&args.iter().map(String::as_str).collect::<Vec<_>>());
    let text = succeeds(&[
        "eval",
        "--model",
        &silent(&work),
        "--dataset",
        &format!("{out}/manifest.toml"),
        "--params",
        "data/parameters",
        "--scf-energy-tol",
        "1e-10",
    ]);
    assert!(
        (number(&text, "energy") - 0.002).abs() < 1e-6,
        "the unit was not converted:\n{text}"
    );

    for (extra, cause) in [
        (vec![], "--energies"),
        (vec!["--energies", energies.as_str(), "--unit", "eV"], "eV"),
    ] {
        let args = call(&extra);
        refuses(&args.iter().map(String::as_str).collect::<Vec<_>>(), cause);
    }
    work.write("xyz/b.xyz", &xyz(LENGTHS[1]));
    let args = call(&["--energies", &energies]);
    refuses(
        &args.iter().map(String::as_str).collect::<Vec<_>>(),
        "b.xyz has no row",
    );
    let both = work.path("x.xyz");
    let args = call(&["--extxyz", &both]);
    refuses(
        &args.iter().map(String::as_str).collect::<Vec<_>>(),
        "exactly one of",
    );
    refuses(&["dataset"], "check or build");
    refuses(&["dataset", "clean"], "unknown dataset subcommand");
    refuses(&["dataset", "build"], "frames or reactions");
    refuses(&["dataset", "build", "crystals"], "unknown shape");
}

#[test]
fn a_reaction_set_is_scored_by_its_deviation() {
    let work = Work::new("reactions");
    std::fs::create_dir(work.0.join("xyz")).expect("directory");
    for (name, length) in ["short", "long"].iter().zip(LENGTHS) {
        work.write(&format!("xyz/{name}.xyz"), &xyz(length));
    }
    let change = (baseline(LENGTHS[1]).energy - baseline(LENGTHS[0]).energy) * KCAL;
    let table = work.write("r.csv", &format!("short,-1,long,1,{:.8}\n", change + 1.0));
    let (dir, out) = (work.path("xyz"), work.path("set"));
    let build = [
        "dataset",
        "build",
        "reactions",
        "--xyz-dir",
        &dir,
        "--reactions",
        &table,
        "--out",
        &out,
        "--subset",
        "stretch",
        "--unit",
        "kcal/mol",
    ];
    assert!(succeeds(&build).contains("stretch"));
    let manifest = format!("{out}/manifest.toml");
    let text = succeeds(&[
        "eval",
        "--model",
        &silent(&work),
        "--dataset",
        &manifest,
        "--params",
        "data/parameters",
        "--scf-energy-tol",
        "1e-10",
    ]);
    // One subset: its weight is one, and WTMAD-2 is its mean absolute deviation.
    for label in ["model", "baseline"] {
        let part = text
            .split(&format!("WTMAD-2, {label}:"))
            .nth(1)
            .expect("report");
        let row = part
            .lines()
            .find(|l| l.trim_start().starts_with("stretch"))
            .expect("row");
        let fields: Vec<f64> = row
            .split_whitespace()
            .filter_map(|f| f.parse().ok())
            .collect();
        assert!((fields[1] - (change + 1.0).abs()).abs() < 1e-3, "{row}");
        assert!((fields[2] - 1.0).abs() < 1e-3, "{row}");
    }
    let missing = work.write("m.csv", "short,-1,gone,1,3.0\n");
    refuses(
        &[
            "dataset",
            "build",
            "reactions",
            "--xyz-dir",
            &dir,
            "--reactions",
            &missing,
            "--out",
            &out,
            "--subset",
            "s",
        ],
        "'gone'",
    );

    let model = work.path("r.gxnn");
    let path = config(
        &work,
        "r.toml",
        &format!("dataset = \"{manifest}\"\nvalidation_dataset = \"{manifest}\""),
        "steps = 2\nlosses = [\"reaction\"]\nnormalization = \"wtmad2\"",
        &model,
    );
    let text = succeeds(&["train", "--config", &path]);
    assert!(
        text.contains("1 training reactions") && text.contains("1 validation reactions"),
        "{text}"
    );
    assert!(Path::new(&model).exists());
}

#[test]
fn training_lowers_the_loss_and_a_run_in_two_parts_is_the_run_in_one() {
    let work = Work::new("train");
    let data = format!("dataset = \"{}\"", work.write("f.xyz", &frames(false)));
    let settings = |steps: usize| {
        format!(
            "steps = {steps}\nlearning_rate = 1e-2\nenergy_weight = 1.0\n\
                                           force_weight = 0.1\nforce_target = \"fixed_shift\"\nlr_schedule = \"constant\""
        )
    };
    let (whole, half, rest) = (
        work.path("whole.gxnn"),
        work.path("half.gxnn"),
        work.path("rest.gxnn"),
    );
    let text = succeeds(&[
        "train",
        "--config",
        &config(&work, "w.toml", &data, &settings(6), &whole),
    ]);
    let losses: Vec<f64> = text
        .lines()
        .find(|l| l.contains("(weighted) over 6 steps"))
        .expect("summary")
        .split_whitespace()
        .filter_map(|f| f.parse().ok())
        .collect();
    assert!(losses[1] < losses[0], "the loss rose: {losses:?}");
    assert!(text.contains("NO HOLDOUT"));

    // The force with the network's own coordinate dependence needs a wide final head.
    let deployed = settings(1).replace("force_target = \"fixed_shift\"\n", "");
    refuses(
        &[
            "train",
            "--config",
            &config(&work, "d.toml", &data, &deployed, &rest),
        ],
        "force_target = \"fixed_shift\"",
    );

    let first = config(&work, "h.toml", &data, &settings(3), &half);
    succeeds(&["train", "--config", &first]);
    let second = config(&work, "s.toml", &data, &settings(3), &rest);
    succeeds(&["train", "--config", &second, "--resume", &half]);
    let parameters = |path: &str| {
        checkpoint::load_with_metadata(path)
            .expect("model")
            .0
            .parameters
    };
    let largest = parameters(&whole)
        .iter()
        .zip(parameters(&rest))
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max);
    assert!(
        largest < 1e-9,
        "the run in two parts differs by {largest:e}"
    );

    // Another objective, other batches or another rate need the switch that names them.
    let other = config(
        &work,
        "o.toml",
        &data,
        &settings(1).replace("force_weight = 0.1", "force_weight = 0.5"),
        &rest,
    );
    refuses(
        &["train", "--config", &other, "--resume", &half],
        "differ from the checkpoint",
    );
    let text = succeeds(&[
        "train",
        "--config",
        &other,
        "--resume",
        &half,
        "--reset-optimizer",
    ]);
    assert!(
        text.contains("optimizer reset after 3 parent updates"),
        "{text}"
    );
    let faster = config(
        &work,
        "r.toml",
        &data,
        &settings(1).replace("1e-2", "2e-3"),
        &rest,
    );
    refuses(
        &["train", "--config", &faster, "--resume", &half],
        "differ from the checkpoint",
    );
    let text = succeeds(&[
        "train",
        "--config",
        &faster,
        "--resume",
        &half,
        "--resume-learning-rate-config",
        &first,
    ]);
    assert!(
        text.contains("learning-rate migration authenticated 1.000e-2 -> 2.000e-3"),
        "{text}"
    );
    refuses(
        &[
            "train",
            "--config",
            &other,
            "--resume",
            &half,
            "--resume-learning-rate-config",
            &first,
        ],
        "may change only learning_rate",
    );
    let plateau = config(
        &work,
        "p.toml",
        &data,
        &settings(1).replace("\"constant\"", "\"plateau\"\nlr_monitor = \"train_ema\""),
        &rest,
    );
    let text = succeeds(&[
        "train",
        "--config",
        &plateau,
        "--resume",
        &half,
        "--resume-schedule-config",
        &first,
    ]);
    assert!(text.contains("schedule migration authenticated"), "{text}");
    refuses(
        &[
            "train",
            "--config",
            &other,
            "--resume",
            &half,
            "--resume-schedule-config",
            &first,
        ],
        "may change only learning-rate monitoring",
    );
    let batches = config(
        &work,
        "b.toml",
        &data,
        &(settings(1) + "\nbatch_frames = 1"),
        &rest,
    );
    let text = succeeds(&[
        "train",
        "--config",
        &batches,
        "--resume",
        &half,
        "--resume-batch-frames",
        "0",
        "--resume-batch-reactions",
        "0",
    ]);
    assert!(text.contains("resume batch change 0/0 -> 1/0"), "{text}");
}

/// The losses that `train` prints, one per step.
fn step_losses(log: &str) -> Vec<f64> {
    log.lines()
        .filter_map(|line| line.strip_prefix("gxtb-rs-train step"))
        .filter_map(|line| {
            line.split("train loss")
                .nth(1)?
                .split_whitespace()
                .next()?
                .parse()
                .ok()
        })
        .collect()
}

#[test]
fn the_loss_falls_at_every_step_and_any_split_of_a_run_gives_the_same_steps() {
    let work = Work::new("steps");
    let data = format!("dataset = \"{}\"", work.write("f.xyz", &frames(false)));
    let run_steps = |steps: usize, out: &str, resume: Option<&str>| -> Vec<f64> {
        let settings = format!(
            "steps = {steps}\nlearning_rate = 1e-3\nenergy_weight = 1.0\nlr_schedule = \"constant\"\nreport_every = 1"
        );
        let path = config(&work, "c.toml", &data, &settings, out);
        let mut args = vec!["train", "--config", path.as_str()];
        if let Some(model) = resume {
            args.extend(["--resume", model]);
        }
        let (ok, out, err) = run(&args);
        assert!(ok, "{out}\n{err}");
        let losses = step_losses(&err);
        assert_eq!(losses.len(), steps, "one loss per step:\n{err}");
        losses
    };
    const STEPS: usize = 8;
    let (whole, first, second) = (
        work.path("whole.gxnn"),
        work.path("first.gxnn"),
        work.path("second.gxnn"),
    );
    let losses = run_steps(STEPS, &whole, None);
    for (step, pair) in losses.windows(2).enumerate() {
        assert!(
            pair[1] < pair[0],
            "the loss rose after step {step}: {losses:?}"
        );
    }
    let parameters = |path: &str| {
        checkpoint::load_with_metadata(path)
            .expect("model")
            .0
            .parameters
    };
    for split in 1..STEPS {
        let mut parts = run_steps(split, &first, None);
        parts.extend(run_steps(STEPS - split, &second, Some(&first)));
        for (step, (a, b)) in losses.iter().zip(&parts).enumerate() {
            assert!(
                (a - b).abs() <= 1e-6 * a,
                "split at {split}, step {step}: {b} and not {a}"
            );
        }
        let largest = parameters(&whole)
            .iter()
            .zip(parameters(&second))
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max);
        assert!(
            largest < 1e-9,
            "split at {split}: the weights differ by {largest:e}"
        );
    }
}

#[test]
fn a_run_goes_on_only_with_the_settings_it_was_started_with() {
    let work = Work::new("contract");
    let data = format!("dataset = \"{}\"", work.write("f.xyz", &frames(false)));
    let base = "steps = 1\nlearning_rate = 1e-3\nweight_decay = 1e-4\nclip_norm = 0.5\nenergy_weight = 1.0\nforce_weight = 0.1\n\
                force_target = \"fixed_shift\"\nlr_schedule = \"constant\"\nbatch_frames = 0\nbatch_reactions = 0\n\
                saturation_penalty = 0.0\nadam_denominator = \"epsilon\"\nclasses = [\"increment\", \"hubbard\"]\nreport_every = 5";
    let (model, out) = (work.path("m.gxnn"), work.path("o.gxnn"));
    succeeds(&[
        "train",
        "--config",
        &config(&work, "base.toml", &data, base, &model),
    ]);
    let resume = |train: &str, data: &str| {
        let path = config(&work, "next.toml", data, train, &out);
        run(&["train", "--config", &path, "--resume", &model])
    };
    let changed = |from: &str, to: &str| {
        assert!(base.contains(from), "the settings have no {from}");
        base.replace(from, to)
    };
    // What does not enter the numbers may change.
    for (from, to) in [
        ("steps = 1", "steps = 2"),
        ("report_every = 5", "report_every = 1"),
        ("report_every = 5", "parallel_structures = 1"),
    ] {
        let (ok, text, err) = resume(&changed(from, to), &data);
        assert!(ok, "{to} was refused:\n{text}\n{err}");
    }
    // Everything else needs the option that names it.
    let mut cases: Vec<(String, String)> = [
        ("learning_rate = 1e-3", "learning_rate = 2e-3"),
        ("weight_decay = 1e-4", "weight_decay = 2e-4"),
        ("clip_norm = 0.5", "clip_norm = 0.6"),
        ("energy_weight = 1.0", "energy_weight = 2.0"),
        ("force_weight = 0.1", "force_weight = 0.2"),
        ("batch_frames = 0", "batch_frames = 1"),
        ("batch_reactions = 0", "batch_reactions = 1"),
        ("saturation_penalty = 0.0", "saturation_penalty = 0.1"),
        (
            "adam_denominator = \"epsilon\"",
            "adam_denominator = \"log_rms\"",
        ),
        ("\"increment\", \"hubbard\"", "\"increment\""),
        ("lr_schedule = \"constant\"", "lr_schedule = \"plateau\""),
        ("report_every = 5", "[train.bounds]\nhubbard = 0.2"),
    ]
    .iter()
    .map(|(from, to)| (changed(from, to), data.clone()))
    .collect();
    let half: String = frames(false)
        .lines()
        .take(4)
        .map(|l| format!("{l}\n"))
        .collect();
    cases.push((
        base.to_string(),
        format!("dataset = \"{}\"", work.write("half.xyz", &half)),
    ));
    for (train, data) in &cases {
        let (ok, text, err) = resume(train, data);
        assert!(
            !ok,
            "accepted with other settings:\n{train}\n{data}\n{text}"
        );
        assert!(
            err.contains("differ from the checkpoint"),
            "{train}\n{data}\n{err}"
        );
    }
}

#[test]
fn a_run_from_other_weights_needs_new_electronic_structures_only_for_other_force_directions() {
    let work = Work::new("seeds");
    let data = work.write("f.xyz", &frames(false));
    let store = work.path("s.responses");
    let fit = |name: &str, model_seed: u64, force_seed: Option<u64>| {
        let model = work.path(&format!("{name}.gxnn"));
        let extra = force_seed.map_or(String::new(), |s| format!("force_seed = {s}\n"));
        let tiny = TINY.replace("seed = 4", &format!("seed = {model_seed}"));
        let path = work.write(&format!("{name}.toml"), &format!(
            "parameters = \"data/parameters\"\n[data]\ndataset = \"{data}\"\n{tiny}\n[fit]\nepochs = 2\n\
             rounds = 0\nforce_directions = 1\n{extra}[output]\ncheckpoint = \"{model}\"\nresponses = \"{store}\"\n"));
        succeeds(&["fit", "--config", &path]);
        let size = std::fs::metadata(&store).expect("store").len();
        (
            size,
            checkpoint::load_with_metadata(&model)
                .expect("model")
                .0
                .parameters,
        )
    };
    let (first, weights) = fit("a", 5, None);
    let (same, again) = fit("b", 5, Some(5));
    assert_eq!(
        (first, &weights),
        (same, &again),
        "the default is the seed of the model"
    );
    let mut size = first;
    for seed in [6, 7, 8] {
        let (kept, other) = fit("c", seed, Some(5));
        assert_eq!(
            kept, size,
            "seed {seed}: new structures although the directions are the same"
        );
        assert_ne!(
            other, weights,
            "seed {seed}: the initial weights did not change"
        );
        let (grown, _) = fit("d", 5, Some(seed));
        assert!(grown > size, "force_seed {seed} drew the same directions");
        size = grown;
        let (kept, _) = fit("e", seed, None);
        assert_eq!(
            kept, size,
            "seed {seed}: the directions do not follow the seed of the model"
        );
    }
}

#[test]
fn options_that_contradict_each_other_are_refused_before_any_calculation() {
    let work = Work::new("refusals");
    let data = format!("dataset = \"{}\"", work.write("f.xyz", &frames(false)));
    let model = work.path("m.gxnn");
    let plain = config(&work, "plain.toml", &data, "steps = 1", &model);
    for (args, cause) in [
        (vec!["--reset-optimizer"], "requires --resume"),
        (
            vec!["--resume-batch-frames", "2"],
            "both original batch sizes",
        ),
        (
            vec![
                "--resume",
                "m",
                "--resume-batch-frames",
                "x",
                "--resume-batch-reactions",
                "1",
            ],
            "invalid --resume-batch-frames",
        ),
        (
            vec![
                "--resume",
                "m",
                "--reset-optimizer",
                "--resume-batch-frames",
                "1",
                "--resume-batch-reactions",
                "1",
            ],
            "cannot be combined",
        ),
        (vec!["--resume-schedule-config", "x"], "requires --resume"),
        (
            vec!["--resume-learning-rate-config", "x"],
            "requires --resume",
        ),
    ] {
        let mut all = vec!["train", "--config", plain.as_str()];
        all.extend(args);
        refuses(&all, cause);
    }
    refuses(
        &["train", "--config", &work.path("none.toml")],
        "cannot read config",
    );
    for (train, cause) in [
        ("stpes = 3", "stpes"),
        ("losses = []", "trains on nothing"),
        ("losses = [\"stress\"]", "unknown loss 'stress'"),
        ("lr_schedule = \"cosine\"", "unknown lr_schedule"),
        (
            "lr_schedule = \"constant\"\nlr_patience = 3",
            "lr_patience is set",
        ),
        ("lr_ema_span = 4", "require lr_monitor"),
        (
            "lr_schedule = \"constant\"\nlr_monitor = \"train_ema\"",
            "train_ema",
        ),
        ("lr_monitor = \"moon\"", "moon"),
        ("force_target = \"moon\"", "moon"),
        ("normalization = \"moon\"", "moon"),
        ("loss_averaging = \"moon\"", "moon"),
        ("adam_denominator = \"moon\"", "moon"),
        ("classes = [\"moon\"]", "moon"),
        ("[train.bounds]\nmoon = 1.0", "moon"),
    ] {
        let path = config(&work, "bad.toml", &data, train, &model);
        refuses(&["train", "--config", &path], cause);
    }
    let both = config(
        &work,
        "both.toml",
        &format!("{data}\nvalidation_{data}\nvalidation_fraction = 0.5"),
        "steps = 1",
        &model,
    );
    refuses(
        &["train", "--config", &both],
        "validation_dataset OR validation_fraction",
    );
    assert!(
        !Path::new(&model).exists(),
        "a refused run wrote a checkpoint"
    );
}

#[test]
fn weights_go_out_and_in_and_a_compact_file_predicts_the_same() {
    let work = Work::new("weights");
    let data = format!(
        "dataset = \"{}\"\nvalidation_fraction = 0.5",
        work.write("f.xyz", &frames(true))
    );
    let model = work.path("m.gxnn");
    let mut path = config(
        &work,
        "t.toml",
        &data,
        "steps = 2\nenergy_weight = 1.0\ndipole_weight = 0.1\n\
                          polarizability_weight = 0.01\nclasses = [\"increment\", \"hubbard\"]\n[train.bounds]\nhubbard = 0.2",
        &model,
    );
    let text = std::fs::read_to_string(&path).expect("config")
        + &format!("weights = \"{}\"\n", work.path("run.json"));
    path = work.write("t.toml", &text);
    let text = succeeds(&["train", "--config", &path, "--verify-gradient"]);
    for expected in [
        "bound override: hubbard",
        "full-SCF difference columns",
        "1 training / 1 holdout",
        "holdout",
        "weights written",
    ] {
        assert!(text.contains(expected), "'{expected}' is not in\n{text}");
    }
    let (json, back, small) = (
        work.path("w.json"),
        work.path("back.gxnn"),
        work.path("small.gxnn"),
    );
    succeeds(&["export", "--model", &model, "--out", &json]);
    succeeds(&["import", "--weights", &json, "--out", &back]);
    let load = |path: &str| checkpoint::load_with_metadata(path).expect("model").0;
    assert_eq!(load(&model).parameters, load(&back).parameters);
    succeeds(&["compact", "--model", &model, "--out", &small]);
    let size = |path: &str| std::fs::metadata(path).expect("file").len();
    assert!(size(&small) < size(&model));

    let water = work.write("h2.xyz", &xyz(0.74));
    let shifts = |path: &str| -> Vec<(String, f64)> {
        succeeds(&[
            "shifts",
            "--model",
            path,
            "--params",
            "data/parameters",
            &water,
        ])
        .lines()
        .map(|l| l.split_whitespace().collect::<Vec<_>>())
        .filter(|f| f.len() == 8 && f[3].parse::<f64>().is_ok())
        .map(|f| (f[..3].join(" "), f[4].parse().expect("shift")))
        .collect()
    };
    let (full, single) = (shifts(&model), shifts(&small));
    assert!(full.iter().any(|(_, b)| *b != 0.0) && full.len() == single.len());
    for ((name, a), (_, b)) in full.iter().zip(&single) {
        assert!(
            (a - b).abs() <= 1e-5 * a.abs() + 1e-12,
            "{name}: {a} and {b}"
        );
    }
    refuses(&["shifts", "--model", &model], "needs a structure");

    // A larger network grown from this one starts from its predictions.
    let grown = work.path("g.gxnn");
    let text = std::fs::read_to_string(&path)
        .expect("config")
        .replace(
            "channels = 4",
            &format!("channels = 6\ngrow_from = \"{model}\""),
        )
        .replace(
            &format!("checkpoint = \"{model}\""),
            &format!("checkpoint = \"{grown}\""),
        )
        .replace("steps = 2", "steps = 1\nlearning_rate = 1e-12");
    let text = succeeds(&["train", "--config", &work.write("g.toml", &text)]);
    assert!(text.contains("grown from"), "{text}");
    for ((name, a), (_, b)) in full.iter().zip(&shifts(&grown)) {
        assert!(
            (a - b).abs() <= 1e-6 * a.abs() + 1e-10,
            "{name}: {a} and {b}"
        );
    }
}

#[test]
fn a_damaged_weights_file_is_refused_by_what_is_wrong_with_it() {
    let work = Work::new("json");
    let (model, json) = (silent(&work), work.path("w.json"));
    succeeds(&["export", "--model", &model, "--out", &json]);
    let good = std::fs::read_to_string(&json).expect("weights");
    let out = work.path("back.gxnn");
    let import = |text: &str, cause: &str| {
        let path = work.write("bad.json", text);
        refuses(&["import", "--weights", &path, "--out", &out], cause);
    };
    for (from, to, cause) in [
        (
            "\"layers\": 1",
            "\"layers\": 1.5",
            "not a non-negative integer",
        ),
        (
            "\"layers\": 1",
            "\"layers\": \"one\"",
            "must be a number, got a string",
        ),
        (
            "\"layers\": 1",
            "\"layers\": null",
            "must be a number, got null",
        ),
        (
            "\"layers\": 1",
            "\"layers\": 1, \"layers\": 1",
            "duplicate key 'layers'",
        ),
        (
            "\"global_heads\": false",
            "\"global_heads\": 0",
            "must be a boolean, got a number",
        ),
        (
            "\"species\": [1]",
            "\"species\": {}",
            "must be an array, got an object",
        ),
        (
            "\"species\": [1]",
            "\"species\": [1, 1]",
            "not ascending and unique",
        ),
        (
            "\"species\": [1]",
            "\"species\": [1, 300]",
            "not an atomic number",
        ),
        ("\"species\": [1]", "\"species\": [1, 8]", "parameters"),
        ("\"species\": [1]", "\"species\": [1", "expected"),
        (
            "\"id\": \"hubbard\"",
            "\"id\": \"hubbart\"",
            "class hubbart",
        ),
        ("\"channels\": 4", "\"channels\": 6", "parameters"),
        ("\"layers\": 1", "\"layers\": 1e999", "not a finite number"),
        ("\"layers\": 1", "\"layers\": -", "invalid number"),
        ("\"layers\": 1", "\"layers\": nul", "expected 'null'"),
        ("gxtb-rs-nn-weights", "gxtb\\qrs", "unknown escape"),
        ("gxtb-rs-nn-weights", "other", "other"),
    ] {
        assert!(good.contains(from), "the file has no {from}");
        import(&good.replacen(from, to, 1), cause);
    }
    // A renamed, a missing and a reshaped tensor.
    let name = good
        .split("\"tensors\"")
        .nth(1)
        .and_then(|t| t.split("\"name\": \"").nth(1))
        .and_then(|t| t.split('"').next())
        .expect("tensor name");
    import(
        &good.replacen(&format!("\"name\": \"{name}\""), "\"name\": \"other\"", 1),
        "tensor 'other'",
    );
    import(&good[..good.len() / 2], "expected");
    import("", "expected");
    refuses(
        &[
            "import",
            "--weights",
            &work.path("none.json"),
            "--out",
            &out,
        ],
        "cannot read weights",
    );
    refuses(
        &[
            "export",
            "--model",
            &model,
            "--out",
            &work.path("no/such/w.json"),
        ],
        "cannot write weights",
    );
    assert!(
        !Path::new(&out).exists(),
        "a damaged file left a model behind"
    );
    // Escapes are read as JSON defines them.
    let text = good.replacen(
        "\"metadata\": {",
        "\"metadata\": {\n    \"note\": \"a\\\"b\\\\c\\u0041\\n\\t\"",
        1,
    );
    let path = work.write("note.json", &text);
    succeeds(&["import", "--weights", &path, "--out", &out]);
    let metadata = checkpoint::load_with_metadata(&out).expect("model").1;
    assert_eq!(metadata.get("note"), Some("a\"b\\cA\n\t"));
}

#[test]
fn faulty_data_files_are_refused_with_their_place() {
    let work = Work::new("faulty");
    std::fs::create_dir_all(work.0.join("s")).expect("directory");
    work.write("s/a.xyz", &xyz(0.7));
    work.write("s/b.xyz", &xyz(0.8));
    work.write(
        "f.xyz",
        "2\nenergy=-1.1 charge=0 multiplicity=1\nH 0 0 0\nH 0 0 0.7\n",
    );
    let subset = "[[subset]]\nname = \"s\"\nstructures = \"s\"\nreactions = \"r.csv\"\n";
    let head = "[dataset]\nname = \"d\"\nkind = \"reaction\"\n";
    let check = |manifest: &str, cause: &str| {
        let path = work.write("m.toml", manifest);
        refuses(&["dataset", "check", "--dataset", &path], cause);
    };
    let whole = format!("{head}energy_unit = \"kcal/mol\"\n{subset}");
    work.write("r.csv", "# a comment\n\na,1,b,-1,2.0\n");
    let path = work.write("m.toml", &whole);
    assert!(succeeds(&["dataset", "check", "--dataset", &path]).contains("dataset check: OK"));
    for (row, cause) in [
        ("a,1,b,-1", "r.csv:1"),
        ("a,1,,-1,2.0", "empty system name"),
        ("a,1,b,x,2.0", "r.csv:1"),
        ("a,1,b,-1,NaN", "not finite"),
        ("a,1,c,-1,2.0", "c"),
        ("# nothing", "no reactions"),
    ] {
        work.write("r.csv", &format!("{row}\n"));
        check(&whole, cause);
    }
    work.write("r.csv", "a,1,b,-1,2.0\n");
    check(&whole.replace("kcal/mol", "eV"), "unknown energy_unit 'ev'");
    check(
        &whole.replace("\"reaction\"", "\"crystal\""),
        "unknown dataset kind 'crystal'",
    );
    check(&format!("{whole}{subset}"), "duplicate subset name 's'");
    check(head, "at least one [[subset]]");
    check(
        "[dataset]\nname = \"d\"\nkind = \"frame\"\n",
        "needs a `frames",
    );
    check("[dataset\n", "m.toml");
    refuses(
        &["dataset", "check", "--dataset", &work.path("none.toml")],
        "cannot read dataset manifest",
    );

    let (dir, out) = (work.path("s"), work.path("set"));
    for (table, cause) in [
        ("a,-1.1\nb,x\n", "e.csv:2"),
        ("a,-1.1\nb,inf\n", "e.csv:2"),
        ("a,-1.1\na,-1.2\nb,-1.0\n", "'a' appears twice"),
        ("a,-1.1,3\n", "got 3 fields"),
    ] {
        let energies = work.write("e.csv", table);
        refuses(
            &[
                "dataset",
                "build",
                "frames",
                "--xyz-dir",
                &dir,
                "--energies",
                &energies,
                "--out",
                &out,
            ],
            cause,
        );
    }
    std::fs::create_dir(work.0.join("empty")).expect("directory");
    let energies = work.write("e.csv", "a,-1.1\n");
    refuses(
        &[
            "dataset",
            "build",
            "frames",
            "--xyz-dir",
            &work.path("empty"),
            "--energies",
            &energies,
            "--out",
            &out,
        ],
        "no .xyz files",
    );
}

#[test]
fn fit_reports_every_row_and_goes_on_from_a_file() {
    let work = Work::new("fit");
    std::fs::create_dir(work.0.join("s")).expect("directory");
    for (name, length) in [("a", 0.70), ("b", 0.76), ("c", 0.82), ("d", 0.90)] {
        work.write(&format!("s/{name}.xyz"), &xyz(length));
    }
    let change = |x: f64, y: f64| (baseline(y).energy - baseline(x).energy) * KCAL;
    work.write(
        "r.csv",
        &format!(
            "a,-1,b,1,{:.8}\na,-1,c,1,{:.8}\n",
            change(0.70, 0.76) + 1.0,
            change(0.70, 0.82) + 2.0
        ),
    );
    work.write(
        "v.csv",
        &format!("a,-1,d,1,{:.8}\n", change(0.70, 0.90) + 3.0),
    );
    let manifest = |name: &str, table: &str| {
        work.write(name, &format!("[dataset]\nname = \"d\"\nkind = \"reaction\"\nenergy_unit = \"kcal/mol\"\n\
                                   [[subset]]\nname = \"stretch\"\nstructures = \"s\"\nreactions = \"{table}\"\n"))
    };
    let (train, held) = (manifest("t.toml", "r.csv"), manifest("h.toml", "v.csv"));
    let model = work.path("m.gxnn");
    let report = work.path("report.csv");
    let write = |extra: &str| {
        work.write("fit.toml", &format!(
            "parameters = \"data/parameters\"\n[data]\ndataset = \"{train}\"\nvalidation_dataset = \"{held}\"\n{TINY}\n\
             [fit]\nepochs = 30\nrounds = 1\nreport_every = 10\n{extra}\n[scf]\nenergy_tolerance = 1e-10\n\
             density_tolerance = 1e-9\nmax_cycles = 300\n[output]\ncheckpoint = \"{model}\"\nreport = \"{report}\"\n"))
    };
    let text = succeeds(&["fit", "--config", &write("learning_rate = 0.02")]);
    for expected in ["round 1", "validation", "stretch"] {
        assert!(text.contains(expected), "'{expected}' is not in\n{text}");
    }
    // The baseline misses each reference by the offset that was put in.
    let rows = |set: &str| -> Vec<(f64, f64)> {
        std::fs::read_to_string(&report)
            .expect("report")
            .lines()
            .map(|l| l.split(',').map(str::to_string).collect::<Vec<_>>())
            .filter(|f| f[0] == set)
            .map(|f| {
                (
                    f[6].parse().expect("g-xTB error"),
                    f[7].parse().expect("NN error"),
                )
            })
            .collect()
    };
    let header = std::fs::read_to_string(&report)
        .expect("report")
        .lines()
        .next()
        .expect("header")
        .to_string();
    let training = rows("training");
    assert_eq!(training.len(), 2, "{header}");
    for ((before, after), offset) in training.iter().zip([1.0, 2.0]) {
        assert!(
            (before.abs() - offset).abs() < 1e-3,
            "the baseline error is {before}, not {offset} ({header})"
        );
        assert!(
            after.abs() < 0.5 * offset,
            "the fit left {after} of {offset}"
        );
    }
    assert!((rows("validation")[0].0.abs() - 3.0).abs() < 1e-3);

    // Going on from the file starts where it ended.
    let text = succeeds(&[
        "fit",
        "--config",
        &write("learning_rate = 1e-12"),
        "--resume",
        &model,
    ]);
    assert!(text.contains("weights from"), "{text}");
    for (a, b) in training.iter().zip(rows("training")) {
        assert!((a.1 - b.1).abs() < 0.05, "{a:?} became {b:?}");
    }
    for (extra, cause) in [
        ("learning_rate = -1.0", "learning_rate must be"),
        ("average_decay = 1.0", "average_decay"),
        ("force_step = 0.0", "force_step"),
        ("epohcs = 3", "epohcs"),
        ("[fit.subset_weights]\nmoon = 2.0", "starts with 'moon'"),
        ("[fit.subset_weights]\nstretch = -2.0", "stretch must be"),
    ] {
        refuses(&["fit", "--config", &write(extra)], cause);
    }
}

/// Killed in the first fit or in a later round, `--continue` ends with the
/// bytes of the run that was left alone.
#[test]
fn a_killed_fit_continues_to_the_same_model() {
    let work = Work::new("fit-continue");
    std::fs::create_dir(work.0.join("s")).expect("directory");
    for (name, length) in [("a", 0.70), ("b", 0.76), ("c", 0.82)] {
        work.write(&format!("s/{name}.xyz"), &xyz(length));
    }
    work.write("r.csv", "a,-1,b,1,3.0\na,-1,c,1,8.0\n");
    let data = work.write(
        "t.toml",
        "[dataset]\nname = \"d\"\nkind = \"reaction\"\nenergy_unit = \"kcal/mol\"\n\
         [[subset]]\nname = \"stretch\"\nstructures = \"s\"\nreactions = \"r.csv\"\n",
    );
    let config = |name: &str, rate: f64| {
        let model = work.path(&format!("{name}.gxnn"));
        let text = format!(
            "parameters = \"data/parameters\"\n[data]\ndataset = \"{data}\"\nvalidation_dataset = \"{data}\"\n\
             {TINY}\n[fit]\nepochs = 400\nrounds = 2\nround_epochs = 400\nreport_every = 50\n\
             learning_rate = {rate}\n[scf]\nenergy_tolerance = 1e-10\ndensity_tolerance = 1e-9\n\
             [output]\ncheckpoint = \"{model}\"\nresponses = \"{}\"\n",
            work.path("shared.responses")
        );
        (work.write(&format!("{name}.toml"), &text), model)
    };
    let (whole, whole_model) = config("whole", 0.01);
    succeeds(&["fit", "--config", &whole]);
    let expected = std::fs::read(&whole_model).expect("model");
    let expected_best = std::fs::read(work.path("whole.best.gxnn")).expect("best model");
    assert!(!work.0.join("whole.state").exists());

    for round in 0..=2_u64 {
        let name = format!("killed{round}");
        let (path, model) = config(&name, 0.01);
        let state = work.0.join(format!("{name}.state"));
        let mut child = std::process::Command::new(env!("CARGO_BIN_EXE_gxtb-rs-train"))
            .args(["fit", "--config", &path])
            .stdout(std::process::Stdio::null())
            .spawn()
            .expect("started");
        // The round and the epoch are the first words after 8 + 16 bytes.
        let word = |bytes: &[u8], k: usize| {
            u64::from_le_bytes(bytes[24 + 8 * k..32 + 8 * k].try_into().expect("word"))
        };
        loop {
            if let Ok(bytes) = std::fs::read(&state) {
                if word(&bytes, 0) == round && word(&bytes, 1) >= 60 {
                    break;
                }
            }
            assert!(child.try_wait().expect("status").is_none(), "it ended before the kill");
        }
        child.kill().expect("killed");
        child.wait().expect("ended");
        assert!(!std::path::Path::new(&model).exists() || round > 0);
        if round == 1 {
            // Other settings do not take this state.
            let (other, _) = config(&name, 0.02);
            refuses(&["fit", "--config", &other, "--continue"], "other data, options");
            config(&name, 0.01);
        }
        if round == 2 {
            // Nor do other initial weights or other data.
            let other = ["fit", "--config", &path, "--resume", &whole_model, "--continue"];
            refuses(&other, "other data, options");
            work.write("r.csv", "a,-1,b,1,3.0\na,-1,c,1,8.1\n");
            refuses(&["fit", "--config", &path, "--continue"], "other data, options");
            work.write("r.csv", "a,-1,b,1,3.0\na,-1,c,1,8.0\n");
        }
        let text = succeeds(&["fit", "--config", &path, "--continue"]);
        assert!(text.contains(&format!("going on after round {round} epoch")), "{text}");
        assert_eq!(std::fs::read(&model).expect("model"), expected, "killed in round {round}");
        let best = std::fs::read(work.path(&format!("{name}.best.gxnn"))).expect("best model");
        assert_eq!(best, expected_best, "best model, killed in round {round}");
        assert!(!state.exists());
    }
    // With nothing to go on from, the run starts at the beginning.
    let text = succeeds(&["fit", "--config", &whole, "--continue"]);
    assert!(text.contains("from the start"), "{text}");
    assert_eq!(std::fs::read(&whole_model).expect("model"), expected);
}

/// `eval --report` writes the error of every reaction, with the model and
/// without it. The expected errors come from energies computed here.
#[test]
fn every_reaction_is_reported_with_the_model_and_without_it() {
    let work = Work::new("report");
    std::fs::create_dir(work.0.join("xyz")).expect("directory");
    let lengths = [0.70, 0.82, 0.95];
    for (k, &length) in lengths.iter().enumerate() {
        work.write(&format!("xyz/h{k}.xyz"), &xyz(length));
    }
    let table = work.write("r.csv", "h0,-1,h1,1,5.0\nh1,-2,h2,1,h0,1,-7.0\n");
    let (dir, out) = (work.path("xyz"), work.path("set"));
    let build = "dataset build reactions --subset stretch --unit kcal/mol";
    let mut args: Vec<&str> = build.split(' ').collect();
    args.extend(["--xyz-dir", &dir, "--reactions", &table, "--out", &out]);
    succeeds(&args);

    let calculator = GxtbCalculator::new(
        ParameterStore::from_path("data/parameters").expect("parameters"),
    );
    let mut options = GeneratedScfOptions::default();
    options.scf.energy_tolerance = 1e-10;
    let errors = |model: &NnModel| {
        let energy = |&length: &f64| {
            let path = work.write("one.xyz", &xyz(length));
            let h2 = Molecule::from_xyz_file(path, CoordinateUnit::Angstrom).expect("H2");
            gxtb_rs::nn::consistent_energy(&calculator, model, &h2, &options).expect("energy")
        };
        let e: Vec<f64> = lengths.iter().map(energy).collect();
        [
            KCAL * (e[1] - e[0]) - 5.0,
            KCAL * (e[2] + e[0] - 2.0 * e[1]) + 7.0,
        ]
    };
    // One model with weights that are not zero, and one that changes nothing.
    let quiet = checkpoint::load(silent(&work)).expect("model");
    let mut loud = quiet.clone();
    let mut rng = gxtb_rs::nn::layers::SplitMix64::new(5);
    for weight in &mut loud.parameters {
        *weight += 3.0 * rng.next_symmetric();
    }
    let plain = errors(&quiet);
    for (name, model) in [("quiet", &quiet), ("loud", &loud)] {
        let expected = errors(model);
        assert_eq!(name == "loud", (expected[0] - plain[0]).abs() > 1e-3);
        assert_eq!(name == "loud", (expected[1] - plain[1]).abs() > 1e-3);
        let file = work.path("m.gxnn");
        checkpoint::save(model, &file).expect("save");
        let (report, manifest) = (work.path("rows.csv"), format!("{out}/manifest.toml"));
        let mut args = vec!["eval", "--model", &file, "--dataset", &manifest];
        args.extend(["--params", "data/parameters", "--scf-energy-tol", "1e-10"]);
        args.extend(["--report", &report]);
        succeeds(&args);
        let text = std::fs::read_to_string(&report).expect("report");
        let mut lines = text.lines();
        let header = lines.next().expect("header");
        assert_eq!(header, "subset,row,atoms,reference,gxtb_error,nn_error");
        let rows: Vec<Vec<&str>> = lines.map(|line| line.split(',').collect()).collect();
        assert_eq!(rows.len(), 2);
        for (k, row) in rows.iter().enumerate() {
            let value = |column: usize| row[column].parse::<f64>().expect("number");
            assert_eq!((row[0], row[2]), ("stretch", "2"));
            assert!((value(3) - [5.0, -7.0][k]).abs() < 1e-6, "{row:?}");
            assert!((value(4) - plain[k]).abs() < 1e-5, "{name} {row:?} {plain:?}");
            assert!(
                (value(5) - expected[k]).abs() < 1e-5,
                "{name} {row:?} {expected:?}"
            );
        }
    }

    let frames = work.write("f.xyz", &frames(false));
    let (file, report) = (work.path("m.gxnn"), work.path("none.csv"));
    let args = ["eval", "--model", &file, "--dataset", &frames, "--report", &report];
    refuses(&args, "this one has none");
}
