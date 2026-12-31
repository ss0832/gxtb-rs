// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! The task-oriented command layer of the CLI: a short overview, a
//! per-command reference, the complete flag list behind `--help-all`,
//! required-flag checks before any input is read, and the guarantee that a
//! file named like a command is still a file.
//!
//! Usage text goes to STDERR, the stream `print_usage` has always used (the
//! CLI matrix reads it there); the streams are captured separately here so
//! that a move to the other stream would be noticed rather than absorbed.
use std::process::Command;

/// `(success, stdout, stderr)`.
fn run(args: &[&str]) -> (bool, String, String) {
    let output = Command::new(env!("CARGO_BIN_EXE_gxtb-rs"))
        .args(args)
        .output()
        .expect("CLI process");
    (
        output.status.success(),
        String::from_utf8_lossy(&output.stdout).into_owned(),
        String::from_utf8_lossy(&output.stderr).into_owned(),
    )
}

#[test]
fn help_is_short_and_command_specific() {
    let (success, _, overview) = run(&["--help"]);
    assert!(success);
    assert!(
        overview.contains("Commands:"),
        "the overview must be on stderr, like every usage text of this CLI"
    );
    assert!(overview.lines().count() < 40);
    let (success, _, help) = run(&["optimize", "--help"]);
    assert!(success);
    assert!(help.contains("--opt-output"));
    assert!(!help.contains("--born-charges"));
    let (success, _, full) = run(&["--help-all"]);
    assert!(success);
    assert!(full.contains("--born-charges"));
    assert!(
        full.contains("--cpcmx-mode"),
        "the full reference lists every flag"
    );
    assert_eq!(run(&["help", "optimize"]).2, help);
    // MRSF-g-xTB and RO-g-xTB have commands of their own, so their flags are
    // reachable without --help-all.
    let (success, _, roks) = run(&["roks", "--help"]);
    assert!(success);
    assert!(roks.contains("--roks-hessian"), "{roks}");
    let (success, _, mrsf) = run(&["mrsf", "--help"]);
    assert!(success);
    assert!(
        mrsf.contains("--mrsf-hessian") && mrsf.contains("--multiplicity 3"),
        "{mrsf}"
    );
}

#[test]
fn required_command_configuration_is_reported_before_reading_input() {
    let (success, stdout, stderr) = run(&["excited", "absent.xyz"]);
    assert!(!success);
    assert!((stdout + &stderr).contains("requires an excited-state or molecular Curie request"));
    let (success, stdout, stderr) = run(&["phonons", "absent.xyz"]);
    assert!(!success);
    assert!((stdout + &stderr).contains("requires --phonons"));
    let (success, stdout, stderr) = run(&["mrsf", "absent.xyz"]);
    assert!(!success);
    assert!((stdout + &stderr).contains("requires --mrsf"));
    for flag in ["--td-full", "--td-triplet", "--td-triplets"] {
        let (success, _, stderr) = run(&[flag, "absent.xyz"]);
        assert!(!success);
        assert!(stderr.contains("require --td N"), "{stderr}");
    }
}

#[test]
fn hessian_command_executes_and_saves_the_hessian() {
    let dir = std::env::temp_dir().join(format!("gxtb-hessian-command-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let xyz = dir.join("h2.xyz");
    let hessian = dir.join("hessian.dat");
    std::fs::write(&xyz, "2\n\nH 0 0 0\nH 0 0 0.74\n").unwrap();
    let (ok, stdout, stderr) = run(&[
        "hessian",
        xyz.to_str().unwrap(),
        "--hessian-save",
        hessian.to_str().unwrap(),
    ]);
    assert!(ok, "{stdout}\n{stderr}");
    assert!(stdout.contains("analytic Hessian"), "{stdout}");
    let data = std::fs::read_to_string(hessian).unwrap();
    assert_eq!(data.lines().filter(|s| !s.starts_with('#')).count(), 6);
    assert!(stdout.contains("quadrupole_au ="));
    assert!(stdout.contains("octupole_au ="));
    assert!(stdout.contains("hexadecapole_au ="));
    assert!(!stdout.contains("multipole_au ="));
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn optimize_writes_default_trajectory_and_unrestricted_spin() {
    let dir = std::env::temp_dir().join(format!("gxtb-opt-command-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let xyz = dir.join("h.xyz");
    std::fs::write(&xyz, "1\n\nH 0 0 0\n").unwrap();
    let (ok, stdout, stderr) = run(&[
        "optimize",
        xyz.to_str().unwrap(),
        "--uhf",
        "1",
        "--multipole-rank",
        "5",
    ]);
    assert!(ok, "{stdout}\n{stderr}");
    assert!(xyz.with_extension("traj.xyz").exists());
    assert!(xyz.with_extension("opt.xyz").exists());
    assert!(stdout.contains("<S**2> = 0.7500000000"), "{stdout}");
    assert!(stdout.contains("multipole_au ="));
    let (ok, _, stderr) = run(&[xyz.to_str().unwrap(), "--pbc", "T", "T", "T"]);
    assert!(!ok);
    assert!(stderr.contains("no Lattice="), "{stderr}");
    std::fs::remove_dir_all(dir).unwrap();
}

/// A word that names an existing file is an input, not a command.
#[test]
fn a_file_named_like_a_command_is_still_an_input() {
    let directory = std::env::temp_dir().join(format!("gxtb-cli-commands-{}", std::process::id()));
    std::fs::create_dir_all(&directory).expect("scratch directory");
    let path = directory.join("energy");
    std::fs::write(&path, "1\n\nH 0 0 0\n").expect("write the one-atom file");
    let (_, stdout, stderr) = run(&[path.to_str().expect("utf-8 path")]);
    let combined = stdout + &stderr;
    assert!(
        !combined.contains("Commands:"),
        "an existing file must not be read as the command overview: {combined}"
    );
    assert!(
        !combined.contains("No such file") && !combined.contains("could not read"),
        "the file named like a command was not opened: {combined}"
    );
    let _ = std::fs::remove_dir_all(&directory);
}

/// `--stab-follow` runs the descent BEFORE the properties and computes them on
/// the stabilized reference, following INTERNAL channels only (the stability
/// of the CP equations of the class that was requested). Stretched H2:
/// - restricted: the RHF is unstable towards UHF (an EXTERNAL channel), which
///   is reported and NOT followed -- the class is never switched, so the total
///   is the RHF one;
/// - `--unrestricted` (the class chosen explicitly): the spin-symmetric UHF is
///   a saddle of the UHF energy, the internal channel descends, and every
///   property is on the lower broken-symmetry reference. Before the
///   report printed the pre-descent energy beside a "stabilized" verdict.
#[test]
fn stab_follow_computes_the_properties_on_the_stabilized_reference() {
    let dir = std::env::temp_dir().join(format!("gxtb-stab-follow-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let xyz = dir.join("h2_stretched.xyz");
    std::fs::write(&xyz, "2\n\nH 0 0 0\nH 0 0 3.0\n").unwrap();
    let total = |stdout: &str| -> f64 {
        stdout
            .lines()
            .find_map(|line| line.strip_prefix("total = "))
            .and_then(|value| value.trim().parse().ok())
            .expect("a total line")
    };
    let path = xyz.to_str().unwrap();
    let (ok, plain, stderr) = run(&[path]);
    assert!(ok, "{plain}\n{stderr}");
    let rhf = total(&plain);

    let (ok, restricted, stderr) = run(&["--stab-follow", path]);
    assert!(ok, "{restricted}\n{stderr}");
    assert!(
        restricted.contains("NOT followed") && !restricted.contains("taken before any property"),
        "the external RHF -> UHF instability must be reported, not followed: {restricted}"
    );
    assert!(
        (total(&restricted) - rhf).abs() <= 1.0e-10,
        "--stab-follow switched the reference class: {} vs RHF {rhf}",
        total(&restricted)
    );

    let (ok, followed, stderr) = run(&["--unrestricted", "--stab-follow", path]);
    assert!(ok, "{followed}\n{stderr}");
    assert!(
        followed.contains("taken before any property")
            && followed.contains("inside the unrestricted"),
        "{followed}"
    );
    let stabilized = total(&followed);
    assert!(
        stabilized < rhf - 1.0e-4,
        "the reported total must be the stabilized broken-symmetry one: {stabilized} vs RHF {rhf}"
    );
    let (ok, _, stderr) = run(&["--stab-max-descents", "2", path]);
    assert!(
        !ok && stderr.contains("configures --stab-follow"),
        "{stderr}"
    );
    std::fs::remove_dir_all(dir).unwrap();
}

/// A property that builds its OWN Born-von-Karman torus (its N1 N2 N3) samples
/// the Brillouin zone through it; with a non-trivial --kpoints the cell would
/// be replicated twice and the result run through a k-split engine built for
/// another torus (0.4.1). Refused by name, before any SCF.
#[test]
fn a_property_with_its_own_torus_refuses_a_k_grid() {
    let dir = std::env::temp_dir().join(format!("gxtb-kpoints-torus-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("box.xyz");
    std::fs::write(
        &path,
        "2\nLattice=\"7.0 0.0 0.0 0.0 7.1 0.0 0.0 0.0 7.2\" pbc=\"T T T\"\nH 0 0 0\nH 0 0 0.74\n",
    )
    .unwrap();
    let path = path.to_str().unwrap();
    for (flag, grid) in [
        ("--phonons", ["1", "1", "1"]),
        ("--dielectric-tensor", ["1", "1", "1"]),
    ] {
        let (ok, stdout, stderr) = run(&[
            "--kpoints",
            "2",
            "1",
            "1",
            flag,
            grid[0],
            grid[1],
            grid[2],
            path,
        ]);
        assert!(!ok, "{flag} with --kpoints 2 1 1 must be refused: {stdout}");
        assert!(
            stderr.contains("builds its own Born-von-Karman torus"),
            "{stderr}"
        );
        assert!(
            !stdout.lines().any(|line| line.starts_with("total = ")),
            "refused AFTER an SCF: {stdout}"
        );
    }
    std::fs::remove_dir_all(dir).unwrap();
}

/// `--nn bundled` is the model in `data/nn`: the same energy as by its path,
/// and another one than plain g-xTB.
#[test]
fn nn_bundled_is_the_model_that_ships() {
    let total = |args: &[&str]| -> f64 {
        let (ok, stdout, stderr) = run(args);
        assert!(ok, "{args:?}: {stderr}");
        let line = stdout.lines().find(|line| line.starts_with("total = "));
        let value = line.and_then(|line| line.split_whitespace().nth(2));
        value.expect("total").parse().expect("number")
    };
    let bundled = total(&["--nn", "bundled", "data/water.xyz"]);
    let by_path = total(&["--nn", "data/nn/nn-xtb.gxnn", "data/water.xyz"]);
    let plain = total(&["data/water.xyz"]);
    assert_eq!(bundled, by_path);
    assert!((bundled - plain).abs() > 1e-5, "{bundled} {plain}");
}

/// `--nn` names the elements that the model was not trained on, and says what
/// becomes of them and of the atoms beside them; a structure it knows gets no
/// such line.
#[test]
fn an_untrained_element_is_said_on_the_command_line() {
    let model = "tests/fixtures/nn/density-v008.gxnn";
    let path = std::env::temp_dir().join(format!("gxtb-hof-{}.xyz", std::process::id()));
    let atoms = "3\n\nO 0.0 0.03 0.01\nH 0.76 0.05 0.59\nF -1.05 -0.29 0.98\n";
    std::fs::write(&path, atoms).expect("structure");
    let (ok, stdout, stderr) = run(&["--nn", model, path.to_str().expect("path")]);
    std::fs::remove_file(&path).expect("removed");
    assert!(ok, "{stderr}");
    let line = stdout
        .lines()
        .find(|line| line.starts_with("nn: warning"))
        .unwrap_or_else(|| panic!("no warning in {stdout}"));
    assert!(
        line.contains("1 of 3 atoms") && line.contains("(F)"),
        "{line}"
    );
    assert!(line.contains("as if these were absent"), "{line}");
    let (ok, stdout, stderr) = run(&["--nn", model, "data/water.xyz"]);
    assert!(ok, "{stderr}");
    assert!(!stdout.contains("nn: warning"), "{stdout}");
}

/// A result with a model that no test compares says that it is likely to be
/// wrong, where it applies and nowhere else.
#[test]
fn an_unverified_result_with_a_model_says_so() {
    let model = "tests/fixtures/nn/density-v008.gxnn";
    let field = ["--efield", "0.001,0.0,0.002"];
    for (asked, in_field, with_model, warned) in [
        (&["--spin-susceptibility"][..], false, true, true),
        (&["--spin-susceptibility"][..], false, false, false),
        (&["--polarizability"][..], false, true, false),
        (&["--polarizability"][..], true, true, false),
        (&["--beta"][..], false, true, false),
        (&["--beta"][..], true, true, true),
    ] {
        let mut args = asked.to_vec();
        if in_field {
            args.extend(field);
        }
        if with_model {
            args.extend(["--nn", model]);
        }
        args.push("data/water.xyz");
        let (ok, stdout, stderr) = run(&args);
        assert!(ok, "{args:?}: {stderr}");
        let lines: Vec<&str> = stdout
            .lines()
            .filter(|line| line.starts_with("WARNING [nn-xtb]"))
            .collect();
        assert_eq!(lines.len(), usize::from(warned), "{args:?}: {lines:?}");
        assert!(
            lines.iter().all(|line| line.contains("likely to be wrong")),
            "{lines:?}"
        );
    }
}

/// The bundled model as the ground state of the excitations and of the
/// polarizability with diffuse functions: it changes the values, the spin and
/// the method are kept, and one line, not two, says that the pair of a network
/// and these functions is likely wrong.
#[test]
fn the_bundled_model_with_diffuse_functions_says_so_once() {
    let numbers = |stdout: &str, title: &str, rows: usize, columns: std::ops::Range<usize>| {
        let table = stdout.split_once(title).expect("table").1;
        let rows: Vec<Vec<f64>> = table
            .lines()
            .skip(1)
            .take(rows)
            .map(|line| {
                let words: Vec<&str> = line.split_whitespace().collect();
                words[columns.clone()]
                    .iter()
                    .map(|word| word.parse().expect("number"))
                    .collect()
            })
            .collect();
        rows.concat()
    };
    for asked in [
        &["--td", "3"][..],
        &["--td", "3", "--td-full"],
        &["--td", "3", "--td-triplet"],
        &["--td", "3", "--time-odd-exchange"],
        &["--polarizability"],
    ] {
        let values = |model: Option<&str>| -> Vec<f64> {
            let mut args = asked.to_vec();
            args.push("--diffuse");
            if let Some(model) = model {
                args.extend(["--nn", model]);
            }
            args.push("data/water.xyz");
            let (ok, stdout, stderr) = run(&args);
            assert!(ok, "{args:?}: {stderr}");
            let network = |line: &&str| {
                line.starts_with("WARNING") && (line.contains("network") || line.contains("NN-xTB"))
            };
            assert_eq!(
                stdout.lines().filter(network).count(),
                usize::from(model.is_some()),
                "{args:?}: {stdout}"
            );
            let found = if asked[0] == "--td" {
                numbers(&stdout, "dominant (d: added orbital)", 3, 1..2)
            } else {
                numbers(&stdout, "static dipole polarizability with diffuse functions", 3, 0..3)
            };
            found
        };
        let (plain, bundled) = (values(None), values(Some("bundled")));
        assert_eq!(plain.len(), bundled.len(), "{asked:?}");
        let moved = plain
            .iter()
            .zip(&bundled)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max);
        assert!(
            moved > 1.0e-4 && moved < 0.5,
            "{asked:?}: {plain:?} {bundled:?}"
        );
        assert_eq!(bundled, values(Some("data/nn/nn-xtb.gxnn")), "{asked:?}");
    }
}

/// `--nn` runs a model with a density head without a further option: it says
/// so, prints the energy of the head as a term of its own, and the terms still
/// add up to the total. The ion's value differs from the molecule's.
#[test]
fn a_model_that_reads_charges_reports_its_term() {
    let model = "tests/fixtures/nn/density-v008.gxnn";
    let value = |stdout: &str, name: &str| -> f64 {
        stdout
            .lines()
            .find_map(|line| line.strip_prefix(&format!("{name} = ")))
            .unwrap_or_else(|| panic!("no `{name}` in {stdout}"))
            .split_whitespace()
            .next()
            .unwrap()
            .parse()
            .unwrap()
    };
    let mut terms = Vec::new();
    for state in [&[][..], &["--charge", "1", "--uhf", "1"][..]] {
        let mut args = vec!["--nn", model, "data/water.xyz"];
        args.extend_from_slice(state);
        let (ok, stdout, stderr) = run(&args);
        assert!(ok, "{stderr}");
        assert!(stdout.contains("nn: density head active"), "{stdout}");
        assert!(value(&stdout, "total").is_finite());
        terms.push(value(&stdout, "nn_density"));
    }
    assert!((terms[0] - terms[1]).abs() > 1.0e-4, "{terms:?}");
    let (ok, stdout, stderr) = run(&["data/water.xyz"]);
    assert!(ok, "{stderr}");
    assert!(!stdout.contains("nn_density"), "plain g-xTB has no such term");
}
