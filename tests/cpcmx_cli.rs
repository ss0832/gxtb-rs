// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! The post-SCF CPCM-X mode on the command line: what each option prints,
//! which printed values belong to the total energy, and which are named as
//! properties of the conductor density.
use std::path::PathBuf;
use std::process::Command;

const WATER: &str = "3\nbohr\nO 0.03 0.07 -0.143\nH 0.08 1.489 1.136\nH -0.04 -1.43 1.10\n";
const AMIDOGEN: &str = "3\nbohr\nN 0.03 0.07 -0.143\nH 0.08 1.489 1.136\nH -0.04 -1.43 1.10\n";
const NOTE: &str = "MODEL [CPCM-X post-SCF] evaluated on the conductor density";

/// Writes `text` under a name of its own test and runs the binary on it.
fn run(name: &str, text: &str, args: &[&str]) -> (bool, String, String) {
    let path = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("cpcmx-cli-{name}.xyz"));
    std::fs::write(&path, text).expect("structure file");
    let output = Command::new(env!("CARGO_BIN_EXE_gxtb-rs"))
        .arg(&path)
        .args(["--bohr", "--cpcmx", "water"])
        .args(args)
        .env("GXTB_PARAMS", "data/parameters")
        .env("RAYON_NUM_THREADS", "2")
        .output()
        .expect("CLI process");
    (
        output.status.success(),
        String::from_utf8_lossy(&output.stdout).into_owned(),
        String::from_utf8_lossy(&output.stderr).into_owned(),
    )
}

fn succeed(name: &str, text: &str, args: &[&str]) -> String {
    let (success, out, err) = run(name, text, args);
    assert!(success, "{args:?}\n{out}\n{err}");
    assert!(!out.contains("NaN") && !out.contains("not available"), "{args:?}\n{out}");
    out
}

/// The numbers of the first line that contains `key`, from the key on.
fn numbers(out: &str, key: &str) -> Vec<f64> {
    let line = out.lines().find(|line| line.contains(key));
    let line = line.unwrap_or_else(|| panic!("no line with {key} in\n{out}"));
    line[line.find(key).unwrap() + key.len()..]
        .split_whitespace()
        .filter_map(|word| word.parse().ok())
        .collect()
}

fn distance(left: &[f64], right: &[f64]) -> f64 {
    assert_eq!(left.len(), right.len());
    left.iter().zip(right).fold(0.0, |m, (a, b)| m.max((a - b).abs()))
}

/// `dipole_au` is the field derivative of `total`. The higher moments stay
/// with the conductor density, and the report says so.
#[test]
fn the_printed_dipole_differentiates_the_printed_energy() {
    let tight = ["--scf-energy-tol", "1e-12", "--scf-density-tol", "1e-10"];
    let post = |extra: &[&str]| {
        let args = [&["--cpcmx-mode", "post-scf"], &tight[..], extra].concat();
        succeed("dipole", WATER, &args)
    };
    let here = post(&[]);
    let dipole = numbers(&here, "dipole_au =");
    assert!(here.contains("multipole_density = conductor SCF"));
    let energy = |field: &str| numbers(&post(&["--efield", field]), "\ntotal =".trim_start())[0];
    let slope = -(energy("0,0,0.001") - energy("0,0,-0.001")) / 0.002;
    // Printed digits: 1e-12 Eh over 2e-3 au, and the h² term of the quotient.
    assert!((dipole[2] - slope).abs() < 1.0e-5, "{} against {slope}", dipole[2]);
    let consistent = succeed("dipole", WATER, &tight);
    assert!(!consistent.contains("multipole_density"));
}

/// Conductor properties carry the note in the post-SCF mode, each option by
/// name; the options with a complete derivative do not.
#[test]
fn conductor_properties_are_named() {
    let post = ["--cpcmx-mode", "post-scf"];
    let named = succeed("named", WATER, &[&post[..], &["--orbitals", "--optical-activity", "0.05"]].concat());
    let line = named.lines().find(|line| line.starts_with(NOTE)).expect("the note");
    assert!(line.contains("--orbitals, --optical-activity"), "{line}");
    let complete = succeed("complete", WATER, &[&post[..], &["--polarizability", "--magnetizability"]].concat());
    assert!(!complete.contains(NOTE));
    let consistent = succeed("consistent", WATER, &["--orbitals"]);
    assert!(!consistent.contains(NOTE));
}

/// Through first order in the restoring free energy the two modes agree.
#[test]
fn magnetic_responses_follow_the_scf_mode() {
    let args = ["--magnetizability", "--nmr-shielding"];
    let mode = |mode: &str| {
        let out = succeed(mode, WATER, &[&["--cpcmx-mode", mode], &args[..]].concat());
        let chi = numbers(&out, "isotropic:")[0];
        let oxygen = out.lines().find(|line| line.trim_start().starts_with("0   O")).expect("O row");
        let sigma: f64 = oxygen.split_whitespace().nth(2).unwrap().parse().unwrap();
        (chi, sigma)
    };
    let (post, consistent, conductor) = (mode("post-scf"), mode("scf"), mode("electrostatic"));
    assert!((post.1 - consistent.1).abs() < 0.3 * (conductor.1 - consistent.1).abs());
    assert!((post.0 - consistent.0).abs() < 0.3 * (conductor.0 - consistent.0).abs());
}

#[test]
fn infrared_intensities_come_from_the_analytic_hessian() {
    let post = succeed("ir", WATER, &["--cpcmx-mode", "post-scf", "--ir"]);
    let electrostatic = succeed("ir", WATER, &["--cpcmx-mode", "electrostatic", "--ir"]);
    let bands = |out: &str| -> Vec<f64> {
        out.lines()
            .filter_map(|line| {
                let row: Vec<f64> = line.split_whitespace().map_while(|w| w.parse().ok()).collect();
                (row.len() >= 3 && row[1] > 1000.0).then(|| row[2])
            })
            .take(3)
            .collect()
    };
    assert!(post.contains("analytic Hessian"));
    assert_eq!(bands(&post).len(), 3);
    assert!(distance(&bands(&post), &bands(&electrostatic)) > 1.0e-1);
}

/// Every reference with a Hessian prints one, and the electric responses run
/// at a frequency.
#[test]
fn open_shell_references_and_driven_fields_run() {
    let post = ["--cpcmx-mode", "post-scf"];
    let doublet = ["--multiplicity", "2"];
    fn with<'a>(first: &[&'a str], extra: &[&'a str]) -> Vec<&'a str> {
        [first, extra].concat()
    }
    std::thread::scope(|scope| {
        scope.spawn(|| succeed("roks", AMIDOGEN, &with(&with(&post, &doublet), &["--roks", "--roks-hessian"])));
        scope.spawn(|| succeed("gks", AMIDOGEN, &with(&with(&post, &doublet), &["--gks-hessian"])));
        scope.spawn(|| {
            let out = succeed("driven", WATER, &with(&post, &["--alpha-omega", "0.05", "--beta", "--beta-process", "shg", "--beta-omega", "0.03"]));
            assert!(out.contains("tensor beta"));
        });
    });
}

#[test]
fn unusable_requests_are_refused_by_name() {
    for (name, args, reason) in [
        ("mode", &["--cpcmx-mode", "later"][..], "later"),
        ("both", &["--alpb", "water"][..], "--alpb"),
    ] {
        let (success, _, err) = run(name, WATER, args);
        assert!(!success && err.contains(reason), "{args:?}: {err}");
        assert!(!err.contains("panicked"));
    }
}
