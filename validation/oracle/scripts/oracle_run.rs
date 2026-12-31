// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Fill (or re-fill) the `gxtb_rs_*` columns of `validation/oracle/energies.csv`.
//!
//! The manifest and the structures under `validation/oracle/structures/` are
//! produced by `validation/oracle/scripts/make_oracle_structures.py`. This binary owns exactly
//! two of the CSV's columns — `gxtb_rs_energy_eh` and `gxtb_rs_converged`,
//! plus the diagnostic `gxtb_rs_error` — and copies every other field through
//! unchanged. In particular it NEVER writes the four `reference_*` columns:
//! those hold values from an independent program and can only be filled by
//! hand from a run of that program (see `validation/oracle/README.md`).
//!
//! ```text
//! cargo run --release --example oracle_run
//! cargo run --release --example oracle_run -- --filter A0   # a subset
//! cargo run --release --example oracle_run -- --dry-run     # compute, do not write
//! ```
//!
//! The module is also pulled in by `tests/oracle_energies.rs`, which is where
//! the comparison against the reference column lives; keeping the CSV reader,
//! the writer and the single-point driver here means the gate and the
//! regeneration path cannot drift apart.

use std::collections::BTreeSet;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use gxtb_rs::{CoordinateUnit, GeneratedScfOptions, GxtbCalculator, Molecule, ParameterStore};

/// The manifest columns, in file order. The reader refuses a header that is
/// not exactly this, so a hand edit that drops or reorders a column is a hard
/// error rather than a silently shifted field.
pub const COLUMNS: [&str; 16] = [
    "id",
    "file",
    "formula",
    "charge",
    "multiplicity",
    "tier",
    "element_focus",
    "note",
    "gxtb_rs_energy_eh",
    "gxtb_rs_converged",
    "gxtb_rs_error",
    "reference_energy_eh",
    "reference_program",
    "reference_version",
    "reference_command",
    "reference_date",
];

/// One manifest row.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OracleRow {
    pub id: String,
    pub file: String,
    pub formula: String,
    pub charge: String,
    pub multiplicity: String,
    pub tier: String,
    pub element_focus: String,
    pub note: String,
    pub gxtb_rs_energy_eh: String,
    pub gxtb_rs_converged: String,
    pub gxtb_rs_error: String,
    pub reference_energy_eh: String,
    pub reference_program: String,
    pub reference_version: String,
    pub reference_command: String,
    pub reference_date: String,
}

impl OracleRow {
    fn from_fields(fields: &[String]) -> Self {
        let get = |index: usize| fields[index].clone();
        Self {
            id: get(0),
            file: get(1),
            formula: get(2),
            charge: get(3),
            multiplicity: get(4),
            tier: get(5),
            element_focus: get(6),
            note: get(7),
            gxtb_rs_energy_eh: get(8),
            gxtb_rs_converged: get(9),
            gxtb_rs_error: get(10),
            reference_energy_eh: get(11),
            reference_program: get(12),
            reference_version: get(13),
            reference_command: get(14),
            reference_date: get(15),
        }
    }

    fn fields(&self) -> [&str; 16] {
        [
            &self.id,
            &self.file,
            &self.formula,
            &self.charge,
            &self.multiplicity,
            &self.tier,
            &self.element_focus,
            &self.note,
            &self.gxtb_rs_energy_eh,
            &self.gxtb_rs_converged,
            &self.gxtb_rs_error,
            &self.reference_energy_eh,
            &self.reference_program,
            &self.reference_version,
            &self.reference_command,
            &self.reference_date,
        ]
    }

    /// Does this row carry an oracle value to compare against?
    pub fn has_reference(&self) -> bool {
        !self.reference_energy_eh.trim().is_empty()
    }
}

/// The parsed manifest: the leading `#` comment block (preserved verbatim on
/// write) and the rows.
#[derive(Clone, Debug)]
pub struct Manifest {
    pub comments: Vec<String>,
    pub rows: Vec<OracleRow>,
}

pub fn oracle_dir(root: &Path) -> PathBuf {
    root.join("validation").join("oracle")
}

pub fn manifest_path(root: &Path) -> PathBuf {
    oracle_dir(root).join("energies.csv")
}

/// Split one CSV line, honouring RFC4180 double quoting (`""` is a literal
/// quote inside a quoted field). Returns `Err` for an unterminated quote,
/// which is the one malformation a naive `split(',')` would swallow.
pub fn split_csv_line(line: &str) -> Result<Vec<String>, String> {
    let mut fields = Vec::new();
    let mut current = String::new();
    let mut quoted = false;
    let mut chars = line.chars().peekable();
    while let Some(ch) = chars.next() {
        if quoted {
            if ch == '"' {
                if chars.peek() == Some(&'"') {
                    current.push('"');
                    chars.next();
                } else {
                    quoted = false;
                }
            } else {
                current.push(ch);
            }
        } else if ch == '"' {
            quoted = true;
        } else if ch == ',' {
            fields.push(std::mem::take(&mut current));
        } else {
            current.push(ch);
        }
    }
    if quoted {
        return Err(format!("unterminated quoted field in CSV line: {line}"));
    }
    fields.push(current);
    Ok(fields)
}

fn csv_escape(value: &str) -> String {
    if value.contains(',') || value.contains('"') || value.contains('\n') {
        format!("\"{}\"", value.replace('"', "\"\""))
    } else {
        value.to_string()
    }
}

/// Read and STRUCTURALLY VALIDATE the manifest.
///
/// Every failure here is a hard error rather than a skipped row: a manifest
/// that cannot be read is indistinguishable, to a downstream gate, from a
/// manifest whose reference column happens to be empty, and those two must
/// not produce the same (green) outcome.
pub fn read_manifest(path: &Path) -> Result<Manifest, String> {
    let text = std::fs::read_to_string(path)
        .map_err(|err| format!("cannot read manifest {}: {err}", path.display()))?;
    let mut comments = Vec::new();
    let mut header: Option<Vec<String>> = None;
    let mut rows = Vec::new();
    let mut seen: BTreeSet<String> = BTreeSet::new();

    for (index, line) in text.lines().enumerate() {
        let number = index + 1;
        if line.trim().is_empty() {
            continue;
        }
        if line.starts_with('#') {
            if header.is_some() {
                return Err(format!(
                    "{}:{number}: comment line after the header; the comment block must \
                     precede the column names",
                    path.display()
                ));
            }
            comments.push(line.to_string());
            continue;
        }
        let fields =
            split_csv_line(line).map_err(|err| format!("{}:{number}: {err}", path.display()))?;
        match &header {
            None => {
                if fields != COLUMNS.iter().map(|c| c.to_string()).collect::<Vec<_>>() {
                    return Err(format!(
                        "{}:{number}: header must be exactly {:?}, got {fields:?}",
                        path.display(),
                        COLUMNS
                    ));
                }
                header = Some(fields);
            }
            Some(_) => {
                if fields.len() != COLUMNS.len() {
                    return Err(format!(
                        "{}:{number}: expected {} fields, got {}",
                        path.display(),
                        COLUMNS.len(),
                        fields.len()
                    ));
                }
                let row = OracleRow::from_fields(&fields);
                if row.id.trim().is_empty() {
                    return Err(format!("{}:{number}: empty id", path.display()));
                }
                if !seen.insert(row.id.clone()) {
                    return Err(format!(
                        "{}:{number}: duplicate id {}",
                        path.display(),
                        row.id
                    ));
                }
                rows.push(row);
            }
        }
    }

    if header.is_none() {
        return Err(format!("{}: no header line", path.display()));
    }
    if rows.is_empty() {
        return Err(format!("{}: manifest has no rows", path.display()));
    }
    Ok(Manifest { comments, rows })
}

pub fn write_manifest(path: &Path, manifest: &Manifest) -> Result<(), String> {
    let mut out = String::new();
    for comment in &manifest.comments {
        out.push_str(comment);
        out.push('\n');
    }
    out.push_str(&COLUMNS.join(","));
    out.push('\n');
    for row in &manifest.rows {
        let line: Vec<String> = row.fields().iter().map(|field| csv_escape(field)).collect();
        out.push_str(&line.join(","));
        out.push('\n');
    }
    std::fs::write(path, out).map_err(|err| format!("cannot write {}: {err}", path.display()))
}

/// What a single-point run of this crate produced for one row.
#[derive(Clone, Copy, Debug)]
pub struct SinglePoint {
    pub total_energy_eh: f64,
    pub converged: bool,
}

/// Load a row's structure and check it against the manifest's own metadata.
///
/// The manifest and the `.xyz` file each declare a charge and a multiplicity.
/// They are generated together, so a disagreement means one of them was hand
/// edited — and an oracle comparison against the wrong spin state is not a
/// weaker test, it is a meaningless one.
pub fn load_structure(root: &Path, row: &OracleRow) -> Result<Molecule, String> {
    let path = oracle_dir(root).join(&row.file);
    if !path.is_file() {
        return Err(format!("structure file {} is missing", path.display()));
    }
    let molecule = Molecule::from_xyz_file(&path, CoordinateUnit::Angstrom)
        .map_err(|err| format!("{}: {err}", path.display()))?;
    let charge: i32 = row.charge.trim().parse().map_err(|_| {
        format!(
            "{}: manifest charge {:?} is not an integer",
            row.id, row.charge
        )
    })?;
    let multiplicity: u8 = row.multiplicity.trim().parse().map_err(|_| {
        format!(
            "{}: manifest multiplicity {:?} is not a small positive integer",
            row.id, row.multiplicity
        )
    })?;
    if molecule.total_charge() != charge {
        return Err(format!(
            "{}: manifest charge {charge} disagrees with the xyz comment ({})",
            row.id,
            molecule.total_charge()
        ));
    }
    if molecule.spin_multiplicity() != multiplicity {
        return Err(format!(
            "{}: manifest multiplicity {multiplicity} disagrees with the xyz comment ({})",
            row.id,
            molecule.spin_multiplicity()
        ));
    }
    Ok(molecule)
}

/// Run one production single point (default `GeneratedScfOptions`, gas phase,
/// no external field), returning the total energy in Hartree.
pub fn run_single_point(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
) -> Result<SinglePoint, String> {
    // Same state as the reference program: the SCF's own state is kept.
    // The default settling of a degenerate shell reaches a lower state for
    // some f-block molecules (NdCl3, PmCl3, DyCl3, FmCl3), which the
    // reference program does not; comparing that state would compare two
    // different solutions.
    let options = GeneratedScfOptions {
        settle_degenerate_shell: false,
        ..GeneratedScfOptions::default()
    };
    let (result, state) = calculator
        .calculate_with_generated_state(molecule, options)
        .map_err(|err| err.to_string())?;
    let energy = result.energy.total();
    if !energy.is_finite() {
        return Err(format!("total energy is not finite: {energy}"));
    }
    Ok(SinglePoint {
        total_energy_eh: energy,
        converged: state.scf.converged && state.scc_converged,
    })
}

pub fn load_parameters(root: &Path) -> Result<ParameterStore, String> {
    let path = root.join("data").join("parameters");
    ParameterStore::from_path(&path).map_err(|err| format!("{}: {err}", path.display()))
}

// --------------------------------------------------------------------------
// binary
// --------------------------------------------------------------------------

struct Options {
    root: PathBuf,
    filter: Option<String>,
    dry_run: bool,
}

fn parse_args() -> Result<Options, String> {
    let mut options = Options {
        root: PathBuf::from(env!("CARGO_MANIFEST_DIR")),
        filter: None,
        dry_run: false,
    };
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--root" => {
                let value = args.next().ok_or("--root requires a path")?;
                options.root = PathBuf::from(value);
            }
            "--filter" => {
                let value = args.next().ok_or("--filter requires a prefix")?;
                options.filter = Some(value);
            }
            "--dry-run" => options.dry_run = true,
            "-h" | "--help" => {
                println!(
                    "usage: oracle_run [--root <repo>] [--filter <id prefix>] [--dry-run]\n\
                     \n\
                     Recomputes the gxtb_rs_* columns of validation/oracle/energies.csv.\n\
                     The reference_* columns are never touched."
                );
                std::process::exit(0);
            }
            other => return Err(format!("unknown argument {other}")),
        }
    }
    Ok(options)
}

fn main() {
    let options = match parse_args() {
        Ok(options) => options,
        Err(err) => {
            eprintln!("oracle_run: {err}");
            std::process::exit(2);
        }
    };
    let path = manifest_path(&options.root);
    let mut manifest = match read_manifest(&path) {
        Ok(manifest) => manifest,
        Err(err) => {
            eprintln!("oracle_run: {err}");
            std::process::exit(2);
        }
    };
    let parameters = match load_parameters(&options.root) {
        Ok(parameters) => parameters,
        Err(err) => {
            eprintln!("oracle_run: {err}");
            std::process::exit(2);
        }
    };
    let calculator = GxtbCalculator::new(parameters);

    let mut attempted = 0usize;
    let mut succeeded = 0usize;
    let mut failures: Vec<(String, String)> = Vec::new();
    let total = manifest.rows.len();
    for (index, row) in manifest.rows.iter_mut().enumerate() {
        if let Some(prefix) = &options.filter
            && !row.id.starts_with(prefix)
        {
            continue;
        }
        attempted += 1;
        let started = std::time::Instant::now();
        let outcome = load_structure(&options.root, row)
            .and_then(|molecule| run_single_point(&calculator, &molecule));
        let elapsed = started.elapsed().as_secs_f64();
        match outcome {
            Ok(point) => {
                succeeded += 1;
                let mut rendered = String::new();
                let _ = write!(rendered, "{:.12}", point.total_energy_eh);
                row.gxtb_rs_energy_eh = rendered;
                row.gxtb_rs_converged = point.converged.to_string();
                row.gxtb_rs_error = String::new();
                println!(
                    "[{:>3}/{total}] {:<28} E = {:>20.12} Eh  converged={}  {elapsed:.2}s",
                    index + 1,
                    row.id,
                    point.total_energy_eh,
                    point.converged
                );
            }
            Err(err) => {
                let flat = err.replace('\n', " ");
                row.gxtb_rs_energy_eh = String::new();
                row.gxtb_rs_converged = "false".to_string();
                row.gxtb_rs_error = flat.clone();
                failures.push((row.id.clone(), flat.clone()));
                println!(
                    "[{:>3}/{total}] {:<28} FAILED  {elapsed:.2}s  {flat}",
                    index + 1,
                    row.id
                );
            }
        }
    }

    println!("\n{succeeded}/{attempted} structures produced a total energy");
    if !failures.is_empty() {
        println!("{} did not:", failures.len());
        for (id, err) in &failures {
            println!("  {id}: {err}");
        }
    }
    let with_reference = manifest
        .rows
        .iter()
        .filter(|row| row.has_reference())
        .count();
    println!(
        "{with_reference}/{total} rows carry a reference_energy_eh; \
         {} still await an oracle value",
        total - with_reference
    );

    if options.dry_run {
        println!("--dry-run: {} left unchanged", path.display());
        return;
    }
    if let Err(err) = write_manifest(&path, &manifest) {
        eprintln!("oracle_run: {err}");
        std::process::exit(2);
    }
    println!("wrote {}", path.display());
}
