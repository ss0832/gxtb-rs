// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Gates for the `gxtb-rs-train` command line.

use super::*;

fn scratch(name: &str) -> PathBuf {
    let directory = std::env::temp_dir().join("gxtb_nn_cli").join(name);
    let _ = std::fs::remove_dir_all(&directory);
    std::fs::create_dir_all(&directory).expect("scratch directory");
    directory
}

/// The template `init` writes PARSES, and it parses into the settings its
/// comments claim.
///
/// A template that does not load is the worst possible first contact with a
/// tool: the user follows the documented first step and gets a parse error.
#[test]
fn the_template_config_parses_and_says_what_it_does() {
    let config: Config = toml::from_str(TEMPLATE_CONFIG).expect("the template must parse");
    let options = train_options(&config).expect("options");
    assert_eq!(config.parameters, None);
    let explicit_parameters = TEMPLATE_CONFIG.replace(
        "# parameters = \"data/parameters\"",
        "parameters = \"data/parameters\"",
    );
    let explicit: Config = toml::from_str(&explicit_parameters).expect("external parameter setting");
    assert_eq!(explicit.parameters.as_deref(), Some("data/parameters"));
    assert_eq!(
        config.data.dataset.paths(),
        vec![PathBuf::from("data/nn-example/manifest.toml")],
        "the template points at the shipped example so the documented first run works"
    );
    // A list of manifests is the same key (the corpus runs train reactions
    // and force frames together).
    let listed: Config = toml::from_str(
        "[data]\ndataset = [\"a/manifest.toml\", \"b/manifest.toml\"]\n\
         [output]\ncheckpoint = \"m.gxnn\"\n",
    )
    .expect("a manifest list parses");
    assert_eq!(listed.data.dataset.paths().len(), 2);
    assert_eq!(
        listed.data.dataset.describe(),
        "a/manifest.toml + b/manifest.toml"
    );
    assert_eq!(options.steps, 20);
    assert_eq!(options.reaction_weight, 1.0);
    assert_eq!(options.energy_weight, 0.0);
    assert_eq!(options.normalization, Normalization::Wtmad2);
    assert_eq!(options.saturation_penalty, 0.0);
    assert!((options.saturation_warn - 0.9).abs() <= 1.0e-15);
    assert_eq!(options.eval_every, 1);
    // The NN-xTB training defaults (reduce-on-plateau, clip 0.5).
    assert_eq!(options.clip_norm, 0.5);
    assert_eq!(
        options.lr_schedule,
        Some(crate::nn::train::PlateauSchedule::default())
    );
    assert!(
        config.data.validation_fraction > 0.0,
        "the template must demonstrate a HOLDOUT; a template that trains with no \
         generalization signal teaches the wrong first run"
    );
    architecture_of(&config.model).expect("the template architecture must validate");
    // Every commented-out key in the template must be a key the schema knows,
    // or the comment is advice that does not work.
    for line in TEMPLATE_CONFIG.lines() {
        let trimmed = line.trim();
        let Some(body) = trimmed.strip_prefix("# ") else {
            continue;
        };
        let body = body.trim();
        // A commented-out table header is a section, not a key.
        if body.starts_with("dataset = ") || body.starts_with('[') {
            continue;
        }
        // A commented-out SETTING is a line that would parse as TOML on its
        // own; prose that happens to contain " = " does not.
        if toml::from_str::<toml::Value>(body).is_err() {
            continue;
        }
        let key = body.split(" = ").next().expect("split").trim();
        assert!(
            TEMPLATE_KEYS.contains(&key),
            "the template suggests `{key} = ...` but the schema has no such key"
        );
    }
}

/// Every key the template suggests in a comment.
const TEMPLATE_KEYS: &[&str] = &[
    "parameters",
    "layers",
    "lmax",
    "hidden_lmax",
    "correlation",
    "channels",
    "radial_basis",
    "cutoff_angstrom",
    "radial_hidden",
    "radial_depth",
    "readout_hidden",
    "avg_neighbors",
    "covered_elements",
    "grow_from",
    "classes",
    "losses",
    "weights",
    "hubbard",
    "h0_selfenergy",
    "force_loss_scale",
    "reaction_loss_scale",
    "lr_monitor",
    "lr_ema_span",
    "lr_ema_warmup",
    "lr_ema_cooldown",
    "lr_patience",
    "lr_threshold",
];

/// An unknown config key is an ERROR.
///
/// `learning_rae = 1e-2` that is silently ignored runs at the default rate and
/// looks like it worked.
#[test]
fn an_unknown_config_key_is_refused() {
    let text = "[data]\ndataset = \"x.xyz\"\n[train]\nlearning_rae = 1e-2\n\
                [output]\ncheckpoint = \"m.gxnn\"\n";
    let error = toml::from_str::<Config>(text)
        .expect_err("must refuse")
        .to_string();
    assert!(error.contains("learning_rae"), "{error}");
}

/// An unknown command-line flag is an ERROR, and the message lists the ones
/// that exist.
#[test]
fn an_unknown_flag_is_refused_with_the_alternatives() {
    let args: Vec<String> = ["--modle", "m.gxnn"]
        .iter()
        .map(|s| s.to_string())
        .collect();
    let error = Args::parse(&args, &["model", "out"], &[])
        .expect_err("must refuse")
        .to_string();
    assert!(
        error.contains("--modle") && error.contains("--model"),
        "{error}"
    );
    // A flag with no value is also an error rather than an empty string.
    let args: Vec<String> = vec!["--model".to_string()];
    assert!(Args::parse(&args, &["model"], &[]).is_err());
    // Boolean flags take no value.
    let args: Vec<String> = vec!["--verify-gradient".to_string()];
    let parsed = Args::parse(&args, &[], &["verify-gradient"]).expect("parse");
    assert!(parsed.flag("verify-gradient"));
}

/// `init` writes a file that `init` refuses to overwrite without `--force`.
#[test]
fn init_writes_a_template_and_will_not_clobber_it() {
    let directory = scratch("init");
    let path = directory.join("train.toml");
    let args = vec![path.display().to_string()];
    command_init(&args, TEMPLATE_CONFIG, "train").expect("init");
    assert!(path.exists());
    let error = command_init(&args, TEMPLATE_CONFIG, "train").expect_err("must refuse").to_string();
    assert!(error.contains("--force"), "{error}");
    let forced = vec![path.display().to_string(), "--force".to_string()];
    command_init(&forced, TEMPLATE_CONFIG, "train").expect("forced init");
    // And what it wrote is what the template test just validated.
    let written = std::fs::read_to_string(&path).expect("read");
    assert_eq!(written, TEMPLATE_CONFIG);
}

/// `dataset check` on the SHIPPED example runs through the CLI entry point.
#[test]
fn dataset_check_runs_on_the_shipped_example() {
    let args: Vec<String> = ["check", "--dataset", "data/nn-example/manifest.toml"]
        .iter()
        .map(|s| s.to_string())
        .collect();
    command_dataset(&args).expect("dataset check");
}

/// `export` then `import` through the CLI, and the files are identical.
#[test]
fn export_and_import_round_trip_through_the_cli() {
    let directory = scratch("weights");
    let first = directory.join("model.gxnn");
    let json = directory.join("weights.json");
    let second = directory.join("round.gxnn");
    let json_again = directory.join("weights2.json");

    let mut model = NnModel::new(Architecture::lite(), 5).expect("model");
    let mut rng = crate::nn::layers::SplitMix64::new(77);
    for slot in model.parameters.iter_mut() {
        *slot = rng.next_symmetric();
    }
    model.covered_elements = vec![1, 8];
    let mut metadata = CheckpointMetadata::default();
    metadata.set(keys::STEPS, "20");
    metadata.set(keys::NORMALIZATION, "wtmad2");
    checkpoint::save_with_metadata(&model, &metadata, &first).expect("save");

    let export_args: Vec<String> = vec![
        "--model".to_string(),
        first.display().to_string(),
        "--out".to_string(),
        json.display().to_string(),
    ];
    command_export(&export_args).expect("export");
    let import_args: Vec<String> = vec![
        "--weights".to_string(),
        json.display().to_string(),
        "--out".to_string(),
        second.display().to_string(),
    ];
    command_import(&import_args).expect("import");
    let export_again: Vec<String> = vec![
        "--model".to_string(),
        second.display().to_string(),
        "--out".to_string(),
        json_again.display().to_string(),
    ];
    command_export(&export_again).expect("re-export");

    assert_eq!(
        std::fs::read(&json).expect("read"),
        std::fs::read(&json_again).expect("read"),
        "export -> import -> export is not byte-identical through the CLI"
    );
    assert_eq!(
        std::fs::read(&first).expect("read"),
        std::fs::read(&second).expect("read"),
        "the checkpoint changed across the JSON round trip"
    );
}

/// `shifts` prints a table for every class, and runs on a fresh model.
#[test]
fn shifts_prints_the_per_slot_table() {
    let directory = scratch("shifts");
    let path = directory.join("model.gxnn");
    let mut model = NnModel::new(Architecture::lite(), 3).expect("model");
    let mut rng = crate::nn::layers::SplitMix64::new(9);
    for slot in model.parameters.iter_mut() {
        *slot = rng.next_symmetric();
    }
    model.covered_elements = vec![1, 8];
    checkpoint::save(&model, &path).expect("save");
    let args: Vec<String> = vec![
        "--model".to_string(),
        path.display().to_string(),
        "data/water.xyz".to_string(),
    ];
    command_shifts(&args).expect("shifts");
}

/// The usage text names every command the dispatcher accepts, and the
/// dispatcher accepts every command the usage text names.
#[test]
fn the_usage_text_and_the_dispatcher_agree() {
    for command in [
        "init", "train", "init-fit", "fit", "eval", "dataset", "export", "import", "compact",
        "shifts",
    ] {
        assert!(
            USAGE.contains(command),
            "the usage text does not mention '{command}'"
        );
        // Dispatched with no arguments: it must fail on a MISSING ARGUMENT,
        // not on an unknown command.
        let args = vec![command.to_string()];
        let error = run(&args).err().map(|e| e.to_string()).unwrap_or_default();
        assert!(
            !error.contains("unknown command"),
            "'{command}' is in the usage text but the dispatcher does not know it"
        );
    }
    let error = run(&["nonsense".to_string()])
        .expect_err("must refuse")
        .to_string();
    assert!(error.contains("unknown command"), "{error}");
}

/// A structure without a converged energy takes its reactions out, wherever it
/// stands in them, and no other.
#[test]
fn a_failed_structure_takes_its_reactions_out() {
    let reaction = |label: &str, terms: &[usize]| crate::nn::train::Reaction {
        label: label.into(),
        subset: 0,
        terms: terms.iter().map(|&k| (k, 1)).collect(),
        reference: 0.0,
    };
    let set = || TrainingSet {
        reactions: vec![
            reaction("a", &[0, 1]),
            reaction("b", &[1, 2, 3]),
            reaction("c", &[3]),
            reaction("d", &[4, 0]),
        ],
        ..TrainingSet::default()
    };
    for (failed, left) in [
        (&[][..], "abcd"),
        (&[0][..], "bc"),
        (&[3][..], "ad"),
        (&[2, 4][..], "ac"),
        (&[0, 3][..], ""),
    ] {
        let mut set = set();
        assert_eq!(leave_out(&mut set, failed), 4 - left.len());
        let labels: String = set.reactions.iter().map(|r| r.label.as_str()).collect();
        assert_eq!(labels, left, "{failed:?}");
    }
}

/// User-facing capacity overrides apply independently of the preset.
#[test]
fn unified_capacity_is_configurable() {
    let mut config: Config =
        toml::from_str(include_str!("../cli_template.toml")).expect("template");
    config.model.preset = Some("unified".into());
    let base = architecture_of(&config.model).unwrap();
    assert_eq!((base.layers, base.channels, base.lmax), (4, 256, 3));
    assert_eq!(base.readout_hidden, 128);
    config.model.layers = Some(6);
    config.model.channels = Some(12);
    config.model.lmax = Some(1);
    let changed = architecture_of(&config.model).unwrap();
    assert_eq!((changed.layers, changed.channels, changed.lmax), (6, 12, 1));
    assert_eq!(changed.hidden_lmax, 1);
    let model = NnModel::with_species(changed, &[1, 8], 19).unwrap();
    assert!(
        model
            .predict(
                &crate::molecule::Molecule::new(
                    vec![
                        crate::molecule::Atom {
                            atomic_number: 1,
                            position: [0.0, 0.0, 0.0]
                        },
                        crate::molecule::Atom {
                            atomic_number: 1,
                            position: [1.4, 0.0, 0.0]
                        },
                    ],
                    0
                )
                .unwrap()
            )
            .is_ok()
    );
    config.model.lmax = Some(4);
    assert!(
        architecture_of(&config.model)
            .unwrap_err()
            .to_string()
            .contains("lmax")
    );
    config.model.lmax = Some(0);
    config.model.layers = Some(0);
    assert!(
        architecture_of(&config.model)
            .unwrap_err()
            .to_string()
            .contains("layers")
    );
}

#[test]
fn batch_migration_checks_the_original_contract() {
    let mut metadata = CheckpointMetadata::default();
    metadata.set("adam.step", "19");
    metadata.set("training_contract", "old-data-and-batches");
    assert!(verify_resume_contract(&metadata, "new-batches", None).is_err());
    verify_resume_contract(&metadata, "new-batches", Some("old-data-and-batches")).unwrap();
    assert!(
        verify_resume_contract(
            &metadata,
            "new-batches",
            Some("changed-data-or-lr-with-old-batches")
        )
        .is_err()
    );
    let legacy = CheckpointMetadata::default();
    assert!(verify_resume_contract(&legacy, "new-batches", Some("old-data-and-batches")).is_err());
    verify_resume_contract(&legacy, "new-batches", None).unwrap();
    for args in [
        vec!["--resume-batch-frames", "8"],
        vec![
            "--resume-batch-frames",
            "8",
            "--resume-batch-reactions",
            "16",
        ],
    ] {
        let args: Vec<String> = args.into_iter().map(String::from).collect();
        assert!(
            command_train(&args)
                .unwrap_err()
                .to_string()
                .contains("batch changes require")
        );
    }
}

#[test]
fn task_balancing_options_are_explicit_and_optimizer_reset_requires_resume() {
    let text = "[data]\ndataset = \"x.xyz\"\n[train]\nforce_weight = 1.0\nreaction_weight = 1.0\nloss_averaging = \"force_energy_mean\"\nforce_loss_scale = 0.02\nreaction_loss_scale = 0.01\n[output]\ncheckpoint = \"m.gxnn\"\n";
    let config: Config = toml::from_str(text).unwrap();
    let options = train_options(&config).unwrap();
    assert_eq!(options.loss_averaging, LossAveraging::ForceEnergyMean);
    assert_eq!(
        (options.force_loss_scale, options.reaction_loss_scale),
        (0.02, 0.01)
    );
    assert!(contract_options_text(&options).contains("ForceEnergyMean"));
    let defaults = TrainOptions::default();
    let legacy = contract_options_text(&defaults);
    assert!(!legacy.contains("loss_averaging") && !legacy.contains("loss_scale"));
    assert_eq!(
        legacy,
        format!("{defaults:?}")
            .replace(
                "loss_averaging: StructureMean, force_loss_scale: 1.0, reaction_loss_scale: 1.0, ",
                ""
            )
            .replace("adam_denominator: Epsilon, ", "")
            .replace("lr_monitor: Auto, ", "")
    );
    assert!(LossAveraging::parse("typo").is_err());
    let args = vec!["--reset-optimizer".to_string()];
    assert!(
        command_train(&args)
            .unwrap_err()
            .to_string()
            .contains("requires --resume")
    );
    let args = [
        "--resume",
        "m.gxnn",
        "--reset-optimizer",
        "--resume-batch-frames",
        "16",
        "--resume-batch-reactions",
        "32",
    ]
    .map(String::from);
    assert!(
        command_train(&args)
            .unwrap_err()
            .to_string()
            .contains("cannot be combined")
    );
    let mut config = config;
    config.train.adam_denominator = Some("log_rms".into());
    let log_options = train_options(&config).unwrap();
    assert_eq!(log_options.adam_denominator, AdamDenominator::LogRms);
    assert!(contract_options_text(&log_options).contains("LogRms"));
    assert!(AdamDenominator::parse("typo").is_err());
}

#[test]
fn training_ema_settings_and_schedule_migration_are_explicit() {
    let text = "[data]\ndataset = \"x.xyz\"\n[train]\nlr_monitor = \"train_ema\"\nlr_patience = 30\nlr_threshold = 0.005\nstop_at_min_lr = false\n[output]\ncheckpoint = \"m.gxnn\"\n";
    let mut config: Config = toml::from_str(text).unwrap();
    let current = train_options(&config).unwrap();
    assert_eq!(
        current.lr_monitor,
        PlateauMonitor::TrainEma(TrainEmaOptions::default())
    );
    let previous = TrainOptions::default();
    let authenticated = schedule_resume_options(&current, &previous).unwrap();
    let expected = TrainOptions {
        steps: 0,
        report_every: 0,
        parallel_structures: 0,
        ..previous.clone()
    };
    assert_eq!(
        contract_options_text(&authenticated),
        contract_options_text(&expected)
    );
    let unrelated = TrainOptions {
        force_weight: 1.0,
        ..current.clone()
    };
    assert!(schedule_resume_options(&unrelated, &previous).is_err());
    let unrelated = TrainOptions {
        learning_rate: 0.02,
        ..current.clone()
    };
    assert!(schedule_resume_options(&unrelated, &previous).is_err());
    assert!(contract_options_text(&current).contains("TrainEma"));
    assert!(!contract_options_text(&previous).contains("lr_monitor"));
    config.train.lr_schedule = Some("constant".into());
    assert!(train_options(&config).is_err());
    config.train.lr_schedule = Some("plateau".into());
    config.train.lr_ema_span = Some(1);
    assert!(train_options(&config).is_err());
    config.train.lr_ema_span = Some(30);
    config.train.lr_monitor = Some("auto".into());
    assert!(train_options(&config).is_err());
    let args = ["--resume-schedule-config", "old.toml"].map(String::from);
    assert!(
        command_train(&args)
            .unwrap_err()
            .to_string()
            .contains("requires --resume")
    );
}

#[test]
fn learning_rate_migration_authenticates_only_the_original_rate() {
    let previous = TrainOptions::default();
    let current = TrainOptions {
        learning_rate: 5e-4,
        steps: 1370,
        ..previous.clone()
    };
    let authenticated = learning_rate_resume_options(&current, &previous).unwrap();
    let expected = TrainOptions {
        steps: 0,
        report_every: 0,
        parallel_structures: 0,
        ..previous.clone()
    };
    assert_eq!(
        contract_options_text(&authenticated),
        contract_options_text(&expected)
    );
    for unrelated in [
        TrainOptions {
            force_weight: previous.force_weight + 1.0,
            ..current.clone()
        },
        TrainOptions {
            batch_frames: previous.batch_frames + 1,
            ..current.clone()
        },
        TrainOptions {
            weight_decay: previous.weight_decay + 0.01,
            ..current.clone()
        },
        TrainOptions {
            adam_denominator: AdamDenominator::LogRms,
            ..current.clone()
        },
        TrainOptions {
            lr_monitor: PlateauMonitor::TrainEma(TrainEmaOptions::default()),
            ..current.clone()
        },
    ] {
        assert!(learning_rate_resume_options(&unrelated, &previous).is_err());
    }
    let mut metadata = CheckpointMetadata::default();
    metadata.set("adam.step", "133");
    metadata.set("training_contract", "original-data-and-rate");
    verify_resume_contract(&metadata, "new-rate", Some("original-data-and-rate")).unwrap();
    assert!(verify_resume_contract(&metadata, "new-rate", Some("modified-data-or-scf")).is_err());
    assert!(
        verify_resume_contract(
            &CheckpointMetadata::default(),
            "new-rate",
            Some("original-data-and-rate")
        )
        .is_err()
    );
    for raw in [
        vec!["--resume-learning-rate-config", "old.toml"],
        vec![
            "--resume",
            "model.gxnn",
            "--resume-learning-rate-config",
            "old.toml",
            "--reset-optimizer",
        ],
        vec![
            "--resume",
            "model.gxnn",
            "--resume-learning-rate-config",
            "old.toml",
            "--resume-schedule-config",
            "old.toml",
        ],
    ] {
        let args = raw.into_iter().map(String::from).collect::<Vec<_>>();
        assert!(
            command_train(&args)
                .unwrap_err()
                .to_string()
                .contains("requires --resume")
        );
    }
}
