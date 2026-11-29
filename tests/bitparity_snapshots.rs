// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Bit-parity snapshot harness (the foundation work).
//!
//! The v0.4.0 refactors (charge/density stage split, mixer traits, parallel
//! Fock assembly) claim BIT-IDENTICAL default behaviour. This harness pins
//! that claim: it serializes the converged density and Fock matrices (with
//! spin blocks for UHF) and the atomic charges of five fixtures as f64 bit
//! patterns and compares against the recorded baselines.
//!
//! Two-tier comparison (libm implementations differ across OS/CPU, so raw
//! bit equality only holds on the environment that wrote the baseline):
//!  - `GXTB_BITPARITY=strict`  — byte-equal against the baseline. Run this
//!    on the pinned development environment before/after every refactor
//!    commit; any differing bit is a hard failure.
//!  - default (tolerant)       — mixed criterion |dx| <= 1e-10 + 1e-10*|x|
//!    per value, energy-like sums to relative 1e-10. Passes across
//!    environments; catches real regressions, tolerates libm drift.
//!  - `GXTB_BITPARITY=regen`   — rewrite the baselines from this
//!    environment (use once on the pinned environment, commit the result).
//!
//! Baselines live in `tests/bitparity/<fixture>.hex`: one f64 per line as a
//! 16-digit lowercase hex of the IEEE-754 bit pattern (diffable, exact).

use gxtb_rs::molecule::{Atom, CoordinateUnit, Molecule};
use gxtb_rs::periodic::Lattice;
use gxtb_rs::scf::{generalized_symmetric_eigen, spin_density_from_orbitals};
use gxtb_rs::{GeneratedScfOptions, GxtbCalculator, ParameterStore};
use std::fmt::Write as _;
use std::path::PathBuf;

fn baseline_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("bitparity")
}

fn water() -> Molecule {
    Molecule::new(
        vec![
            Atom {
                atomic_number: 8,
                position: [0.0, 0.0, -0.143225],
            },
            Atom {
                atomic_number: 1,
                position: [0.0, 1.489554, 1.136548],
            },
            Atom {
                atomic_number: 1,
                position: [0.0, -1.489554, 1.136548],
            },
        ],
        0,
    )
    .expect("water")
}

/// Cobaltocene (19-electron d7 sandwich, doublet): the open-shell UHF
/// fixture. The parity-case file carries no multiplicity metadata, so it is
/// rebuilt with multiplicity 2 explicitly.
fn cobaltocene() -> Molecule {
    let loaded = Molecule::from_xyz_file(
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("validation/oracle/parity_cases/metallocenes/cobaltocene.xyz"),
        CoordinateUnit::Angstrom,
    )
    .expect("cobaltocene xyz");
    Molecule::with_charge_and_multiplicity(loaded.atoms().to_vec(), 0, 2).expect("doublet")
}

/// Compact Γ-point periodic fixture: water in a 10-bohr cube (the same
/// crystal the PBC force/stress gates use).
fn water_crystal() -> Molecule {
    let l = 10.0;
    water().with_cell(Lattice::new([[l, 0.0, 0.0], [0.0, l, 0.0], [0.0, 0.0, l]]).expect("cell"))
}

/// [2,1,1] k-point fixture: the BvK supercell of the compact crystal with
/// the matching k-grid (the same replicate-then-fold flow the CLI/Python
/// paths use).
fn water_kpoint_supercell() -> (Molecule, [usize; 3]) {
    let grid = [2usize, 1, 1];
    let molecule = gxtb_rs::periodic::supercell(&water_crystal(), grid).expect("supercell");
    (molecule, grid)
}

/// Collect the converged-state signature of one fixture as a flat f64 list.
fn snapshot(fixture: &str) -> Vec<f64> {
    let store = ParameterStore::from_path("data/parameters").expect("parameters");
    let calculator = GxtbCalculator::new(store);
    let mut options = GeneratedScfOptions::default();
    let molecule = match fixture {
        "water_rhf" => water(),
        // The legacy-mixer pin: keeps the pre-v0.4.0 Fock-difference-DIIS
        // trajectory bit-exact even though the closed-shell DEFAULT is now
        // the ADIIS→CDIIS hybrid.
        "water_rhf_legacy" => {
            options.scf.mixer = Some(gxtb_rs::accel::MixerKind::Legacy);
            water()
        }
        "cobaltocene_uhf" => cobaltocene(),
        "water_crystal_gamma" => water_crystal(),
        "water_kpoint_211" => {
            let (molecule, grid) = water_kpoint_supercell();
            options.kpoint_grid = Some(grid);
            molecule
        }
        other => panic!("unknown fixture {other}"),
    };
    let density_tolerance = options.scf.density_tolerance;
    let generated = calculator
        .generate_scf_state(&molecule, options)
        .expect("SCF");
    assert!(generated.scf.converged, "unconverged fixture {fixture}");
    let state = &generated.electronic_state;
    if fixture == "cobaltocene_uhf" {
        let overlap = state.overlap.as_ref().expect("SCF overlap");
        for (spin, density, fock, electrons) in [
            ("alpha", &state.alpha_density, &state.alpha_fock, 30),
            ("beta", &state.beta_density, &state.beta_fock, 29),
        ] {
            let density = density.as_ref().expect("spin density");
            let fock = fock.as_ref().expect("physical spin Fock");
            let density_times_overlap = density.mul(overlap).expect("density times overlap");
            let count: f64 = (0..overlap.nrows())
                .map(|i| density_times_overlap[(i, i)])
                .sum();
            assert!((count - electrons as f64).abs() < 1e-9, "{spin} count {count}");
            let eigen = generalized_symmetric_eigen(fock, overlap).expect("physical eigensolve");
            let rebuilt = spin_density_from_orbitals(&eigen.vectors, electrons)
                .expect("canonical spin density");
            let defect = density.sub(&rebuilt).expect("spin density defect").max_abs();
            assert!(defect <= density_tolerance, "{spin} density defect {defect:e}");
        }
    }

    let mut values = Vec::new();
    if let Some(charges) = &state.atomic_charges {
        values.extend_from_slice(charges);
    }
    for matrix in [
        &state.density,
        &state.alpha_density,
        &state.beta_density,
        &state.fock,
        &state.alpha_fock,
        &state.beta_fock,
    ]
    .into_iter()
    .flatten()
    {
        for row in 0..matrix.nrows() {
            for col in 0..matrix.ncols() {
                values.push(matrix[(row, col)]);
            }
        }
    }
    assert!(
        !values.is_empty(),
        "fixture {fixture} produced an empty snapshot"
    );
    values
}

fn encode(values: &[f64]) -> String {
    let mut text = String::with_capacity(values.len() * 17);
    for value in values {
        writeln!(text, "{:016x}", value.to_bits()).expect("write");
    }
    text
}

fn decode(text: &str) -> Vec<f64> {
    text.lines()
        .filter(|line| !line.trim().is_empty())
        .map(|line| f64::from_bits(u64::from_str_radix(line.trim(), 16).expect("hex f64")))
        .collect()
}

fn check_fixture(fixture: &str) {
    let mode = std::env::var("GXTB_BITPARITY").unwrap_or_default();
    let path = baseline_dir().join(format!("{fixture}.hex"));
    let current = snapshot(fixture);

    if mode == "regen" || !path.exists() {
        assert!(
            mode == "regen",
            "no baseline at {} — run once with GXTB_BITPARITY=regen on the pinned \
             environment and commit tests/bitparity/",
            path.display()
        );
        std::fs::create_dir_all(baseline_dir()).expect("mkdir");
        std::fs::write(&path, encode(&current)).expect("write baseline");
        return;
    }

    let baseline = decode(&std::fs::read_to_string(&path).expect("read baseline"));
    assert_eq!(
        baseline.len(),
        current.len(),
        "{fixture}: snapshot length changed ({} -> {}) — the state layout itself differs",
        baseline.len(),
        current.len()
    );

    if mode == "strict" {
        for (index, (expected, actual)) in baseline.iter().zip(&current).enumerate() {
            assert!(
                expected.to_bits() == actual.to_bits(),
                "{fixture}: bit mismatch at value {index}: {expected:e} ({:016x}) -> {actual:e} ({:016x})",
                expected.to_bits(),
                actual.to_bits()
            );
        }
    } else {
        for (index, (expected, actual)) in baseline.iter().zip(&current).enumerate() {
            let tolerance = 1.0e-10 + 1.0e-10 * expected.abs();
            assert!(
                (expected - actual).abs() <= tolerance,
                "{fixture}: value {index} drifted beyond the cross-environment band: \
                 {expected:.17e} -> {actual:.17e}"
            );
        }
    }
}

#[test]
fn bitparity_water_rhf() {
    check_fixture("water_rhf");
}

#[test]
fn bitparity_water_rhf_legacy_mixer() {
    check_fixture("water_rhf_legacy");
}

#[test]
fn bitparity_cobaltocene_uhf() {
    check_fixture("cobaltocene_uhf");
}

#[test]
fn bitparity_water_crystal_gamma() {
    check_fixture("water_crystal_gamma");
}

#[test]
fn bitparity_water_kpoint_211() {
    check_fixture("water_kpoint_211");
}
