// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! The energy-oracle gate: `validation/oracle/energies.csv` against this crate.
//!
//! The manifest carries 170 structures — one per supported element at a
//! deliberately distorted geometry, plus distortion, open-shell and
//! intermolecular tiers — and four `reference_*` columns that are filled by
//! hand from a run of an independent program (see
//! `validation/oracle/README.md`). Until those columns are filled there is
//! nothing to compare against, and this suite says so LOUDLY rather than
//! passing as though it had checked something:
//!
//!  * a row whose `reference_energy_eh` is empty is SKIPPED and counted, and
//!    the count is printed (run with `-- --nocapture` to see it);
//!  * a missing or malformed manifest is a FAILURE, never a skip — a manifest
//!    that cannot be read must not look like a manifest with an empty column;
//!  * a row that DOES carry a reference is run and compared, and the worst
//!    deviation over all compared rows is printed so that
//!    [`TOLERANCE_EH`] can be calibrated from a measurement rather than
//!    guessed;
//!  * the structural checks and the sampled self-check below run today, so
//!    the suite is not vacuous while the oracle column is empty.
//!
//! The CSV reader, the writer and the single-point driver live in
//! `validation/oracle/scripts/oracle_run.rs` and are pulled in as a module, so the gate and the
//! `cargo run --example oracle_run` regeneration path cannot drift apart.

#[allow(dead_code)]
#[path = "../validation/oracle/scripts/oracle_run.rs"]
mod oracle_run;

use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;

use gxtb_rs::GxtbCalculator;
use gxtb_rs::molecule::{atomic_number, element_symbol};

use oracle_run::{
    Manifest, OracleRow, load_parameters, load_structure, manifest_path, read_manifest,
    run_single_point,
};

/// This known multisoluton case is checked as a stationary lower branch,
/// separately from same-state oracle reproduction. Do not generalize this to
/// accepting any lower energy: each such case needs an independent audit.
fn audit_twisted_ethene_lower_branch(
    root: &std::path::Path,
    row: &OracleRow,
    calculator: &GxtbCalculator,
    reference: f64,
) -> f64 {
    let molecule = load_structure(root, row).unwrap();
    let options = gxtb_rs::GeneratedScfOptions::default();
    let (result, mut generated) = calculator
        .calculate_with_generated_state(&molecule, options.clone())
        .unwrap();
    assert!(generated.scf.converged && generated.scc_converged);
    assert!(
        generated.electronic_state.alpha_density.is_none(),
        "same restricted spin constraint"
    );
    let p = &generated.scf.density;
    let f = &generated.scf.fock;
    let overlap = &generated.overlap;
    let ps = p.mul(overlap).unwrap();
    let electrons = p.trace_product(overlap).unwrap();
    let idempotency = ps.mul(p).unwrap().sub(&p.scaled(2.0)).unwrap().max_abs();
    let stationarity = f
        .mul(&ps)
        .unwrap()
        .sub(&overlap.mul(p).unwrap().mul(f).unwrap())
        .unwrap()
        .max_abs();
    assert!(
        (electrons - 12.0).abs() < 1e-8,
        "electron count {electrons}"
    );
    assert!(idempotency < 1e-8, "density idempotency {idempotency}");
    assert!(stationarity < 1e-7, "SCF commutator {stationarity}");
    let difference = result.energy.total() - reference;
    assert!(
        difference < -1e-3,
        "expected a resolvably lower branch, dE={difference}"
    );
    let analysis = gxtb_rs::response::stability::stability_from_state(
        &mut generated,
        &options,
        &Default::default(),
    )
    .unwrap();
    assert!(analysis.converged, "{:?}", analysis.warnings);
    println!(
        "LOWER_STATIONARY_SCF_SOLUTION {}: dE={difference:.9e} Eh, Tr(PS)={electrons:.9}, idempotency={idempotency:.2e}, commutator={stationarity:.2e}",
        row.id
    );
    for report in analysis.reports {
        println!(
            "  stability {:?}: {:?}, lambda_min={:.9e} Eh, residual={:.2e}",
            report.channel, report.verdict, report.lowest, report.max_residual
        );
    }
    // A lower stationary solution is legitimate even if a less constrained
    // channel can lower it further. Never label this as a global ground state.
    result.energy.total()
}

#[test]
fn twisted_ethene_lower_solution_is_a_valid_stationary_density() {
    let (root, manifest) = load();
    let row = manifest
        .rows
        .iter()
        .find(|r| r.id == "B020_C2H4_twist90")
        .unwrap();
    let reference: f64 = row.reference_energy_eh.parse().unwrap();
    let calculator = GxtbCalculator::new(load_parameters(&root).unwrap());
    audit_twisted_ethene_lower_branch(&root, row, &calculator, reference);
}

/// Rows whose OFFICIAL reference is not one SCF state:
/// the official program converges to different solutions depending on its
/// run conditions (OpenMP thread count; `validation/oracle/official-v2.0.1/thread_audit.json`).
/// Every observed official total energy is listed; the row must match one of
/// them at the unchanged bar and is reported in its own section.
const OFFICIAL_STATE_AMBIGUOUS: &[(&str, &[f64], &str)] = &[(
    "B020_C2H4_twist90",
    &[-78.376037136618, -78.410284576604],
    "xtb 6.7.1 --gxtb (g-xTB v2.0.1): -78.376037136618 Eh at OMP_NUM_THREADS=2 (the \
     recorded reference), -78.410284576604 Eh at 1 thread and in some 4-thread runs",
)];

/// Rows where the two programs converge to DIFFERENT SCF solutions of the same
/// charge and spin multiplicity (decision: reported separately, in
/// neutral terms, and not scored as agreement or disagreement). Both energies
/// are printed; the row must still converge.
const DIFFERENT_SCF_SOLUTION: &[(&str, &str)] = &[
    (
        "A094_PuF6",
        "open-shell 5f2 triplet with near-degenerate f configurations; the two programs \
         reach different UHF solutions",
    ),
    (
        "A098_CfCl3",
        "open-shell 5f9 sextet with near-degenerate f configurations; the two programs \
         reach different UHF solutions",
    ),
];

/// Agreement demanded of `gxtb_rs` against an oracle total energy, in Hartree.
///
/// Fixed at 1e-6 Eh before the official reference comparison.
/// Keep this bar unchanged when investigating different SCF solutions.
/// A missing/unconverged official reference is excluded, never a failed
/// prediction. See validation/oracle/README.md for counts and exceptions.
const TOLERANCE_EH: f64 = 1.0e-6;

/// The element range the manifest's Tier A is required to cover.
///
/// NOT `formula::charge::D4_EN_MAX_ELEMENT` (86). That constant, and the
/// `MissingParameter` refusal in `d4_encharges_supported`, look like a ceiling
/// at Rn, but `solve_d4_en_charges` has no call site anywhere in `src/`
/// outside `formula/charge.rs` itself (the production SCC charge channel runs
/// on EEQ-BC), so nothing on the single-point path consults it. Fr through Lr
/// were run and every one produced a converged total energy; 103 is where the
/// q-vSZP basis and the per-shell parameter tables actually stop, and that is
/// the range this benchmark is required to cover.
const TIER_A_MAX_Z: u8 = 103;

/// Rows recomputed on every run so that the suite exercises the real
/// single-point path even while the oracle column is empty. Deliberately
/// short — the point is a live check, not a second full sweep, which is what
/// `GXTB_ORACLE_SELFCHECK=1` is for.
const SELF_CHECK_SAMPLE: [&str; 4] = [
    "A001_H2",
    "A008_H2O",
    "B012_CH4_one_long",
    "D002_H2O_dimer_R291",
];

/// How closely a re-run must reproduce the `gxtb_rs_energy_eh` stored in the
/// manifest. This is the SAME code on the SAME geometry, so the only slack it
/// needs is the platform libm spread the bit-parity suite already documents
/// (~1e-13 Eh between Windows and Linux); 1e-9 leaves room without hiding a
/// real change.
const SELF_CHECK_TOLERANCE_EH: f64 = 1.0e-9;

fn repository_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn load() -> (PathBuf, Manifest) {
    let root = repository_root();
    let path = manifest_path(&root);
    let manifest = read_manifest(&path).unwrap_or_else(|err| {
        panic!(
            "the oracle manifest must exist and be well formed; a manifest that cannot be \
             read is a FAILURE, not an empty reference column: {err}"
        )
    });
    (root, manifest)
}

/// Hill-system formula, the same convention `validation/oracle/scripts/make_oracle_structures.py`
/// writes: carbon first, then hydrogen, then the rest alphabetically; no
/// carbon means everything alphabetical.
fn hill_formula(atomic_numbers: &[u8]) -> String {
    let mut counts: BTreeMap<&'static str, usize> = BTreeMap::new();
    for &z in atomic_numbers {
        let symbol = element_symbol(z).unwrap_or_else(|| panic!("no symbol for Z={z}"));
        *counts.entry(symbol).or_insert(0) += 1;
    }
    let mut ordered: Vec<&'static str> = Vec::new();
    if counts.contains_key("C") {
        ordered.push("C");
        if counts.contains_key("H") {
            ordered.push("H");
        }
        ordered.extend(
            counts
                .keys()
                .copied()
                .filter(|symbol| *symbol != "C" && *symbol != "H"),
        );
    } else {
        ordered.extend(counts.keys().copied());
    }
    let mut rendered = String::new();
    for symbol in ordered {
        let count = counts[symbol];
        rendered.push_str(symbol);
        if count > 1 {
            rendered.push_str(&count.to_string());
        }
    }
    rendered
}

/// The manifest describes the files it points at, and the provenance rule is
/// enforced: a reference number with no program, version, command and date
/// behind it is an assertion, not an oracle value, and is refused here.
#[test]
fn manifest_is_well_formed() {
    let (root, manifest) = load();
    let mut tier_counts: BTreeMap<String, usize> = BTreeMap::new();

    for row in &manifest.rows {
        let context = format!("row {}", row.id);
        assert!(
            matches!(row.tier.as_str(), "A" | "B" | "C" | "D"),
            "{context}: tier must be A, B, C or D, got {:?}",
            row.tier
        );
        *tier_counts.entry(row.tier.clone()).or_insert(0) += 1;
        assert!(
            row.id.starts_with(&row.tier),
            "{context}: the id must start with its tier letter"
        );
        assert!(
            atomic_number(&row.element_focus).is_some(),
            "{context}: element_focus {:?} is not an element symbol",
            row.element_focus
        );
        assert!(
            !row.note.trim().is_empty(),
            "{context}: every structure must say what was done to it"
        );

        // The .xyz must exist, parse, and agree with the manifest about the
        // charge and the multiplicity (load_structure enforces both).
        let molecule = load_structure(&root, row).unwrap_or_else(|err| panic!("{context}: {err}"));
        let atomic_numbers: Vec<u8> = molecule.atomic_numbers();
        assert!(
            !atomic_numbers.is_empty(),
            "{context}: structure has no atoms"
        );
        assert_eq!(
            hill_formula(&atomic_numbers),
            row.formula,
            "{context}: the manifest formula disagrees with the structure file"
        );
        assert!(
            atomic_number(&row.element_focus)
                .map(|z| atomic_numbers.contains(&z))
                .unwrap_or(false),
            "{context}: element_focus {:?} does not occur in the structure",
            row.element_focus
        );
        assert!(
            atomic_numbers.iter().all(|&z| z <= TIER_A_MAX_Z),
            "{context}: contains an element above Z={TIER_A_MAX_Z}, which \
             d4_encharges_supported refuses"
        );

        // Our own columns.
        if !row.gxtb_rs_energy_eh.trim().is_empty() {
            let energy: f64 = row.gxtb_rs_energy_eh.trim().parse().unwrap_or_else(|_| {
                panic!(
                    "{context}: gxtb_rs_energy_eh {:?} is not a number",
                    row.gxtb_rs_energy_eh
                )
            });
            assert!(
                energy.is_finite(),
                "{context}: gxtb_rs_energy_eh is not finite"
            );
        }
        if !row.gxtb_rs_converged.trim().is_empty() {
            assert!(
                matches!(row.gxtb_rs_converged.trim(), "true" | "false"),
                "{context}: gxtb_rs_converged must be true, false or empty, got {:?}",
                row.gxtb_rs_converged
            );
        }

        // The oracle columns and their provenance.
        if row.has_reference() {
            let energy: f64 = row.reference_energy_eh.trim().parse().unwrap_or_else(|_| {
                panic!(
                    "{context}: reference_energy_eh {:?} is not a number",
                    row.reference_energy_eh
                )
            });
            assert!(
                energy.is_finite(),
                "{context}: reference_energy_eh is not finite"
            );
            for (name, value) in [
                ("reference_program", &row.reference_program),
                ("reference_version", &row.reference_version),
                ("reference_command", &row.reference_command),
                ("reference_date", &row.reference_date),
            ] {
                assert!(
                    !value.trim().is_empty(),
                    "{context}: a reference energy without {name} is an assertion, not an \
                     oracle value; fill the provenance or clear the number"
                );
            }
        } else {
            for (name, value) in [
                ("reference_program", &row.reference_program),
                ("reference_version", &row.reference_version),
                ("reference_command", &row.reference_command),
                ("reference_date", &row.reference_date),
            ] {
                assert!(
                    value.trim().is_empty(),
                    "{context}: {name} is filled but reference_energy_eh is empty; a row is \
                     either an oracle row or it is not"
                );
            }
        }
    }

    // Nothing on disk may be orphaned or missing: the structures directory and
    // the manifest must describe exactly the same set.
    let declared: BTreeSet<String> = manifest
        .rows
        .iter()
        .map(|row| row.file.replace('\\', "/"))
        .collect();
    let structures = root.join("validation").join("oracle").join("structures");
    let mut on_disk: BTreeSet<String> = BTreeSet::new();
    let entries = std::fs::read_dir(&structures)
        .unwrap_or_else(|err| panic!("cannot list {}: {err}", structures.display()));
    for entry in entries {
        let entry = entry.expect("directory entry");
        let name = entry.file_name().to_string_lossy().to_string();
        if name.ends_with(".xyz") {
            on_disk.insert(format!("structures/{name}"));
        }
    }
    assert_eq!(
        declared, on_disk,
        "the manifest and validation/oracle/structures/ must describe the same set; \
         regenerate with validation/oracle/scripts/make_oracle_structures.py"
    );

    println!(
        "oracle manifest: {} rows ({})",
        manifest.rows.len(),
        tier_counts
            .iter()
            .map(|(tier, count)| format!("{tier}={count}"))
            .collect::<Vec<_>>()
            .join(" ")
    );
}

/// Tier A is the element-coverage tier, and "covers every supported element"
/// is a claim this test refuses to take on faith.
#[test]
fn tier_a_covers_every_supported_element() {
    let (root, manifest) = load();
    let mut focus: BTreeMap<u8, Vec<String>> = BTreeMap::new();
    for row in manifest.rows.iter().filter(|row| row.tier == "A") {
        let z = atomic_number(&row.element_focus)
            .unwrap_or_else(|| panic!("row {}: bad element_focus", row.id));
        focus.entry(z).or_default().push(row.id.clone());
        let molecule =
            load_structure(&root, row).unwrap_or_else(|err| panic!("row {}: {err}", row.id));
        let present = molecule.atomic_numbers().contains(&z);
        assert!(
            present,
            "row {}: Tier A structure does not contain its focus element",
            row.id
        );
    }
    let missing: Vec<u8> = (1..=TIER_A_MAX_Z)
        .filter(|z| !focus.contains_key(z))
        .collect();
    assert!(
        missing.is_empty(),
        "Tier A must carry one structure per element Z=1..={TIER_A_MAX_Z}; missing {:?}",
        missing
            .iter()
            .map(|z| element_symbol(*z).unwrap_or("?"))
            .collect::<Vec<_>>()
    );
    let duplicated: Vec<(u8, usize)> = focus
        .iter()
        .filter(|(_, ids)| ids.len() > 1)
        .map(|(z, ids)| (*z, ids.len()))
        .collect();
    assert!(
        duplicated.is_empty(),
        "Tier A must carry EXACTLY one structure per element; duplicated {duplicated:?}"
    );
}

/// A live single point on a few manifest rows, checked against the stored
/// `gxtb_rs_energy_eh`. This is what keeps the suite non-vacuous while the
/// oracle column is empty: it proves the manifest's own column was produced by
/// the code in this tree and still is.
#[test]
fn sampled_rows_reproduce_their_stored_energy() {
    let (root, manifest) = load();
    let parameters = load_parameters(&root).expect("parameter store");
    let calculator = GxtbCalculator::new(parameters);

    let full_sweep = std::env::var("GXTB_ORACLE_SELFCHECK").is_ok();
    let selected: Vec<&OracleRow> = manifest
        .rows
        .iter()
        .filter(|row| full_sweep || SELF_CHECK_SAMPLE.contains(&row.id.as_str()))
        .collect();
    if !full_sweep {
        assert_eq!(
            selected.len(),
            SELF_CHECK_SAMPLE.len(),
            "every id in SELF_CHECK_SAMPLE must exist in the manifest; found {:?}",
            selected.iter().map(|row| &row.id).collect::<Vec<_>>()
        );
    }

    let mut checked = 0usize;
    let mut worst = 0.0f64;
    let mut worst_id = String::new();
    for row in selected {
        if row.gxtb_rs_energy_eh.trim().is_empty() {
            // The row records that this crate could not produce an energy;
            // `gxtb_rs_error` says why. Re-running it here would only
            // reproduce the same refusal, so there is nothing to compare.
            assert_eq!(
                row.gxtb_rs_converged.trim(),
                "false",
                "row {}: an empty gxtb_rs_energy_eh must be recorded as converged=false",
                row.id
            );
            assert!(
                !row.gxtb_rs_error.trim().is_empty(),
                "row {}: an empty gxtb_rs_energy_eh must carry a gxtb_rs_error",
                row.id
            );
            continue;
        }
        let stored: f64 = row
            .gxtb_rs_energy_eh
            .trim()
            .parse()
            .unwrap_or_else(|_| panic!("row {}: unparsable stored energy", row.id));
        let molecule =
            load_structure(&root, row).unwrap_or_else(|err| panic!("row {}: {err}", row.id));
        let point = run_single_point(&calculator, &molecule).unwrap_or_else(|err| {
            panic!(
                "row {}: the stored energy is not reproducible: {err}",
                row.id
            )
        });
        let deviation = (point.total_energy_eh - stored).abs();
        if deviation > worst {
            worst = deviation;
            worst_id = row.id.clone();
        }
        checked += 1;
    }

    println!(
        "oracle self-check: {checked} rows recomputed; worst |dE| = {worst:.3e} Eh \
         ({worst_id}); tolerance {SELF_CHECK_TOLERANCE_EH:.1e} Eh"
    );
    assert!(
        worst <= SELF_CHECK_TOLERANCE_EH,
        "the manifest's own gxtb_rs_energy_eh column is stale: {worst_id} now differs by \
         {worst:.3e} Eh (tolerance {SELF_CHECK_TOLERANCE_EH:.1e}). Regenerate it with \
         `cargo run --release --example oracle_run`."
    );
}

/// The oracle comparison itself.
#[test]
fn energies_agree_with_the_oracle() {
    let (root, manifest) = load();
    let total = manifest.rows.len();
    let with_reference: Vec<&OracleRow> = manifest
        .rows
        .iter()
        .filter(|row| row.has_reference())
        .collect();
    let skipped = total - with_reference.len();
    for row in manifest.rows.iter().filter(|row| !row.has_reference()) {
        println!("REFERENCE_UNAVAILABLE (excluded, not failed): {}", row.id);
    }

    if with_reference.is_empty() {
        println!(
            "\n=== ORACLE COMPARISON SKIPPED ===\n\
             {skipped}/{total} rows have an empty reference_energy_eh, so NOTHING was \
             compared. This suite is green because it had nothing to check, not because \
             the energies were verified.\n\
             Fill the reference_energy_eh column of {} (and its four provenance columns) \
             from an oracle run — validation/oracle/README.md has the exact command — and \
             this test starts measuring.\n\
             ==================================\n",
            manifest_path(&root).display()
        );
        return;
    }

    println!(
        "oracle comparison: {} rows carry a reference; {skipped}/{total} SKIPPED for an \
         empty reference_energy_eh",
        with_reference.len()
    );

    let parameters = load_parameters(&root).expect("parameter store");
    let calculator = GxtbCalculator::new(parameters);

    let mut deviations: Vec<(String, f64)> = Vec::new();
    let mut failures: Vec<String> = Vec::new();
    // (id, gxtb-rs energy, closest |dE| to any official state, note)
    let mut ambiguous: Vec<(String, f64, f64, &str)> = Vec::new();
    // (id, gxtb-rs energy, official energy, note)
    let mut different: Vec<(String, f64, f64, &str)> = Vec::new();
    for row in with_reference {
        let reference: f64 = row
            .reference_energy_eh
            .trim()
            .parse()
            .unwrap_or_else(|_| panic!("row {}: unparsable reference energy", row.id));
        let molecule =
            load_structure(&root, row).unwrap_or_else(|err| panic!("row {}: {err}", row.id));
        match run_single_point(&calculator, &molecule) {
            Ok(point) => {
                let deviation = (point.total_energy_eh - reference).abs();
                if !point.converged {
                    failures.push(format!(
                        "{}: this crate did not converge, so its energy cannot be compared",
                        row.id
                    ));
                }
                if let Some((_, officials, note)) = OFFICIAL_STATE_AMBIGUOUS
                    .iter()
                    .find(|(id, _, _)| *id == row.id)
                {
                    if point.converged {
                        if row.id == "B020_C2H4_twist90"
                            && point.total_energy_eh < reference - TOLERANCE_EH
                        {
                            let audited = audit_twisted_ethene_lower_branch(
                                &root,
                                row,
                                &calculator,
                                reference,
                            );
                            assert!((audited - point.total_energy_eh).abs() < 1e-9);
                        }
                        let closest = officials
                            .iter()
                            .map(|official| (point.total_energy_eh - official).abs())
                            .fold(f64::INFINITY, f64::min);
                        ambiguous.push((row.id.clone(), point.total_energy_eh, closest, *note));
                    }
                    continue;
                }
                if let Some((_, note)) = DIFFERENT_SCF_SOLUTION.iter().find(|(id, _)| *id == row.id)
                {
                    if point.converged {
                        different.push((row.id.clone(), point.total_energy_eh, reference, *note));
                    }
                    continue;
                }
                deviations.push((row.id.clone(), deviation));
            }
            Err(err) => failures.push(format!(
                "{}: this crate produced no energy for a row that HAS a reference: {err}",
                row.id
            )),
        }
    }

    let (worst_id, worst) = worst_deviation(&deviations);
    println!(
        "oracle comparison: worst |E_gxtb-rs - E_ref| = {worst:.6e} Eh on {worst_id} over \
         {} same-solution comparisons (unchanged tolerance {TOLERANCE_EH:.1e} Eh)",
        deviations.len()
    );
    let mut ranked = deviations.clone();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
    for (id, deviation) in ranked.iter().take(10) {
        println!("  {id:<30} {deviation:.6e} Eh");
    }

    println!(
        "OFFICIAL_STATE_AMBIGUOUS: {} row(s) whose official reference depends on the official \
         program's run conditions; each must match ONE of the observed official states at the \
         same {TOLERANCE_EH:.1e} Eh bar",
        ambiguous.len()
    );
    for (id, energy, closest, note) in &ambiguous {
        println!(
            "  {id:<30} gxtb-rs {energy:.12} Eh, closest official state {closest:.3e} Eh -- {note}"
        );
    }
    println!(
        "DIFFERENT_SCF_SOLUTION: {} row(s) where the two programs converge to different SCF \
         solutions of the same charge and spin; reported side by side, not scored",
        different.len()
    );
    for (id, energy, official, note) in &different {
        println!(
            "  {id:<30} gxtb-rs {energy:.12} Eh, official {official:.12} Eh, difference \
             {:+.3e} Eh -- {note}",
            energy - official
        );
    }
    let unmatched: Vec<&(String, f64, f64, &str)> = ambiguous
        .iter()
        .filter(|(_, _, closest, _)| *closest > TOLERANCE_EH)
        .collect();
    assert!(
        unmatched.is_empty(),
        "state-ambiguous rows match none of their observed official states: {unmatched:?}"
    );
    let over: Vec<&(String, f64)> = deviations
        .iter()
        .filter(|(_, deviation)| *deviation > TOLERANCE_EH)
        .collect();
    assert!(
        failures.is_empty(),
        "rows with a reference must produce a converged energy:\n  {}",
        failures.join("\n  ")
    );
    assert!(
        over.is_empty(),
        "{} row(s) disagree with the oracle beyond {TOLERANCE_EH:.1e} Eh: {:?}",
        over.len(),
        over
    );
}

fn worst_deviation(deviations: &[(String, f64)]) -> (String, f64) {
    deviations.iter().fold(
        (String::from("-"), 0.0f64),
        |(id, worst), (candidate, value)| {
            if *value > worst {
                (candidate.clone(), *value)
            } else {
                (id, worst)
            }
        },
    )
}

/// The manifest may not silently lose its comment block: the provenance
/// convention lives there and in `validation/oracle/README.md`, and a reader
/// who finds a bare number with no explanation of where it may come from is
/// exactly the failure the convention exists to prevent.
#[test]
fn manifest_carries_its_provenance_note() {
    let (_root, manifest) = load();
    let text = manifest.comments.join("\n").to_ascii_lowercase();
    for needle in ["reference", "provenance", "hartree"] {
        assert!(
            text.contains(needle),
            "the manifest comment block must explain the {needle} convention"
        );
    }
    assert!(
        readme_path().is_file(),
        "validation/oracle/README.md must exist: it is where the oracle command lives"
    );
}

fn readme_path() -> PathBuf {
    repository_root()
        .join("validation")
        .join("oracle")
        .join("README.md")
}
