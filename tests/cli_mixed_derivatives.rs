// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! `--mixed-derivatives` (v0.6.0): the CLI reaches the mixed engine through
//! `response::slot_spec`, prints the value the library returns for the same
//! request, and refuses malformed slot text before any SCF.

use std::process::Command;

use gxtb_rs::molecule::{Atom, BOHR_PER_ANGSTROM, Molecule};
use gxtb_rs::response::cubic_force::AnalyticCubicOptions;
use gxtb_rs::response::quartic_force::AnalyticQuarticOptions;
use gxtb_rs::response::slot_spec::{mixed_derivatives, parse_request};
use gxtb_rs::{GeneratedScfOptions, GxtbCalculator, ParameterStore};

fn h2_file() -> std::path::PathBuf {
    let path = std::env::temp_dir().join(format!("gxtb-mixed-{}.xyz", std::process::id()));
    std::fs::write(&path, "2\n\nH 0 0 0\nH 0 0 0.74\n").expect("write H2");
    path
}

/// The printed value is the library's for the same request (to the printed
/// precision, 11 significant figures).
#[test]
fn the_cli_prints_the_library_value() {
    let path = h2_file();
    let output = Command::new(env!("CARGO_BIN_EXE_gxtb-rs"))
        .env(
            "GXTB_PARAMS",
            concat!(env!("CARGO_MANIFEST_DIR"), "/data/parameters"),
        )
        .args(["--mixed-derivatives", "c2,c2,c5"])
        .arg(&path)
        .output()
        .expect("run gxtb-rs");
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    let line = stdout
        .lines()
        .find(|l| l.trim_start().starts_with("[c2 c2 c5]"))
        .unwrap_or_else(|| panic!("no value line in:\n{stdout}"));
    let printed: f64 = line
        .split_whitespace()
        .last()
        .unwrap()
        .parse()
        .expect("a number");
    let atoms = vec![
        Atom {
            atomic_number: 1,
            position: [0.0; 3],
        },
        Atom {
            atomic_number: 1,
            position: [0.0, 0.0, 0.74 * BOHR_PER_ANGSTROM],
        },
    ];
    let molecule = Molecule::new(atoms, 0).expect("H2");
    let calc =
        GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"));
    let request = parse_request("c2,c2,c5", 2, None).expect("request");
    let direct = mixed_derivatives(
        &calc,
        &molecule,
        &GeneratedScfOptions::default(),
        &AnalyticCubicOptions::default(),
        &AnalyticQuarticOptions::default(),
        &request,
    )
    .expect("library value");
    assert!(direct.values[0].abs() > 1e-2, "vacuous");
    assert!(
        (printed - direct.values[0]).abs() <= 1e-9 * direct.values[0].abs(),
        "CLI {printed:e} vs library {:e}",
        direct.values[0]
    );
    let _ = std::fs::remove_file(path);
}

/// Malformed text is refused before the SCF (no SCF output is printed).
#[test]
fn the_cli_refuses_bad_slot_text_before_the_scf() {
    let path = h2_file();
    for bad in ["c2,c2", "c2,c2,c5;c2,c2,c5,c5", "c2,c2,e6", "c2,c2,x1"] {
        let output = Command::new(env!("CARGO_BIN_EXE_gxtb-rs"))
            .env(
                "GXTB_PARAMS",
                concat!(env!("CARGO_MANIFEST_DIR"), "/data/parameters"),
            )
            .args(["--mixed-derivatives", bad])
            .arg(&path)
            .output()
            .expect("run gxtb-rs");
        assert!(!output.status.success(), "{bad:?} was accepted");
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(
            !stdout.contains("homo_lumo_gap"),
            "{bad:?}: the SCF ran first:\n{stdout}"
        );
    }
    let output = Command::new(env!("CARGO_BIN_EXE_gxtb-rs"))
        .env(
            "GXTB_PARAMS",
            concat!(env!("CARGO_MANIFEST_DIR"), "/data/parameters"),
        )
        .arg("--mixed-derivatives")
        .output()
        .expect("run gxtb-rs");
    assert!(!output.status.success(), "a missing value was accepted");
    let _ = std::fs::remove_file(path);
}

/// On an open-shell cell the CLI carries two strain slots per tuple at third
/// order, prints the warning that names the strains not compared with
/// differences, and only for those, and refuses a third strain slot.
#[test]
fn the_cli_carries_two_strains_on_an_open_shell_cell_and_names_uncompared_ones() {
    let path =
        std::env::temp_dir().join(format!("gxtb-mixed-cell-{}.xyz", std::process::id()));
    std::fs::write(
        &path,
        "1\nLattice=\"3.4 0.1 0.0 0.0 3.5 0.1 0.1 0.0 3.6\" pbc=\"T T T\"\nH 0.10 0.05 0.00\n",
    )
    .expect("write the H cell");
    let run = |tuples: &str| {
        let output = Command::new(env!("CARGO_BIN_EXE_gxtb-rs"))
            .env(
                "GXTB_PARAMS",
                concat!(env!("CARGO_MANIFEST_DIR"), "/data/parameters"),
            )
            .args(["--uhf", "1", "--mixed-derivatives", tuples])
            .arg(&path)
            .output()
            .expect("run gxtb-rs");
        let text = String::from_utf8_lossy(&output.stdout).into_owned()
            + &String::from_utf8_lossy(&output.stderr);
        (output.status.success(), text)
    };
    let (ok, text) = run("c0,e0,e4;c0,e3,e5;c0,c1,e0");
    assert!(ok && text.contains("[c0 e0 e4]"), "{text}");
    assert!(!text.contains("have not been compared"), "{text}");
    let (ok, text) = run("c0,c1,e4");
    assert!(ok && text.contains("[c0 c1 e4]"), "{text}");
    assert!(text.contains("RESULT MAY BE WRONG") && text.contains("strain slots e4"), "{text}");
    let (ok, text) = run("e0,e1,e2");
    assert!(!ok && text.contains("3 STRAIN slot(s)"), "{text}");
    let _ = std::fs::remove_file(path);
}
