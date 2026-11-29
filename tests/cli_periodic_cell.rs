// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! CLI-level regression guard for the periodic-cell / charge-multiplicity
//! interaction bug: passing `--charge` or `--multiplicity` on a periodic
//! (extended-XYZ `Lattice=`) input used to silently REBUILD the molecule
//! WITHOUT its cell. That made a plain periodic single point return the
//! MOLECULAR (isolated) energy with no error, and made `--kpoints` /
//! `--stress` / `--cell-opt` wrongly error with "requires a periodic input".
//! The fix (src/main.rs) preserves the cell across the override rebuild.
//! These tests spawn the actual compiled binary so they cover the exact
//! CLI path where the bug lived.

use std::io::Write;
use std::process::Command;

fn binary() -> &'static str {
    env!("CARGO_BIN_EXE_gxtb-rs")
}

/// Write a tiny closed-shell periodic input (single He atom in a box) to a
/// unique temp file and return its path.
fn write_periodic_he(tag: &str) -> std::path::PathBuf {
    let mut path = std::env::temp_dir();
    path.push(format!(
        "gxtb_cli_periodic_{tag}_{}.xyz",
        std::process::id()
    ));
    let mut file = std::fs::File::create(&path).expect("create temp xyz");
    writeln!(
        file,
        "1\nLattice=\"5.0 0.0 0.0 0.0 5.0 0.0 0.0 0.0 5.0\" pbc=\"T T T\"\nHe 0.0 0.0 0.0"
    )
    .expect("write temp xyz");
    path
}

#[test]
fn charge_override_preserves_periodic_cell() {
    let xyz = write_periodic_he("charge");
    let output = Command::new(binary())
        .args(["--params", "data/parameters", "--charge", "0"])
        .arg(&xyz)
        .output()
        .expect("run gxtb-rs");
    let stdout = String::from_utf8_lossy(&output.stdout);
    let _ = std::fs::remove_file(&xyz);
    assert!(
        output.status.success(),
        "binary failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    // The whole point: a charge override must NOT strip the lattice.
    assert!(
        stdout.contains("periodic = true"),
        "charge override dropped the periodic cell; stdout:\n{stdout}"
    );
}

#[test]
fn multiplicity_override_keeps_kpoints_periodic() {
    let xyz = write_periodic_he("kpoints");
    let output = Command::new(binary())
        .args([
            "--params",
            "data/parameters",
            "--multiplicity",
            "1",
            "--kpoints",
            "1",
            "1",
            "1",
        ])
        .arg(&xyz)
        .output()
        .expect("run gxtb-rs");
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    let _ = std::fs::remove_file(&xyz);
    // Before the fix this produced: "--kpoints requires a periodic input".
    assert!(
        !stderr.contains("requires a periodic input"),
        "multiplicity override + --kpoints wrongly lost the cell; stderr:\n{stderr}"
    );
    assert!(output.status.success(), "binary failed: {stderr}");
    assert!(
        stdout.contains("kpoints:") || stdout.contains("periodic = true"),
        "expected a periodic k-point run; stdout:\n{stdout}"
    );
}
