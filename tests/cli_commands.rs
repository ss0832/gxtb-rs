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

/// No NN-xTB weights are bundled since 0.4.7. The old `--nn bundled`
/// selector names the removal and the remedy, and fails before any SCF.
#[test]
fn nn_bundled_reports_that_no_weights_are_bundled() {
    let (ok, stdout, stderr) = run(&["--nn", "bundled", "data/water.xyz"]);
    assert!(!ok, "`--nn bundled` must fail: {stdout}");
    assert!(stderr.contains("no NN-xTB weights are bundled"), "{stderr}");
    assert!(stderr.contains("GXNN checkpoint"), "{stderr}");
    assert!(
        !stdout.lines().any(|line| line.starts_with("total = ")),
        "refused AFTER an SCF: {stdout}"
    );
}
